"""Offline zero-shot pretrained-prior cache builder for PriFT (prift_prob & prift_mass).

Reads exact ``prompt_zs_ids`` and ``target_ids`` from an existing ``cache_sets.py`` cache
(e.g., ``data_cache/sets_<MODEL>_n20000.pt``) so the 20k training examples, ordering, and
tokenization match Stage-1 SFT / DFT / Set-NLL / Set-KD bit-for-bit.

Faithful to ``wang-kee/PriFT`` (``verl/verl/trainer/prift_weights.py``):
  - ``prift_prob[t] = p_ref(y_t^* | x_zs, y_{<t}^*)`` (stored as ``float32``)
  - ``prift_mass[t] = u_t = sum_{v : l_v < l_{y_t^*}} p_ref(v) + p_ref(y_t^*)``
    (computed via logit-level strict ``<`` comparison + explicit ``scatter_`` inclusion of
    ``y_t^*``, summed in ``float32``, and stored as ``float32`` so near-0.5 boundaries never
    flip under ``float16`` rounding and unique argmax tokens strictly receive ``u_t == 1.0``).
"""

from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.train import DTYPE_MAP, resolve_dtype


def _get_backbone(model: Any) -> Any | None:
    """Return the transformer backbone emitting ``last_hidden_state`` (Llama/Qwen3/Gemma3)."""
    base = getattr(model, "base_model", None)
    if base is not None and base is not model:
        return base
    inner = getattr(model, "model", None)
    if inner is not None and inner is not model:
        return inner
    return None


def _get_final_logit_softcapping(model: Any) -> float | None:
    """Read top-level ``config.final_logit_softcapping`` (matching HF ``forward`` exactly)."""
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    cap = getattr(cfg, "final_logit_softcapping", None)
    if cap is None or isinstance(cap, bool):
        return None
    cap_f = float(cap)
    return cap_f if math.isfinite(cap_f) and cap_f > 0.0 else None


def _supports_backbone_lm_head_split(model: Any) -> bool:
    if hasattr(model, "peft_config"):
        return False
    cfg = getattr(model, "config", None)
    logit_scale = getattr(cfg, "logit_scale", None) if cfg is not None else None
    if (
        logit_scale is not None
        and not isinstance(logit_scale, bool)
        and not math.isclose(float(logit_scale), 1.0, rel_tol=1e-6, abs_tol=1e-6)
    ):
        return False
    backbone = _get_backbone(model)
    if backbone is None:
        return False
    get_out = getattr(model, "get_output_embeddings", None)
    return callable(get_out) and get_out() is not None


def _model_tag_from_id(model_id: str) -> str:
    clean = str(model_id).rstrip("/\\")
    return Path(clean).name if ("/" in clean or "\\" in clean) else clean


def compute_prift_stats_from_logits(
    logits: torch.Tensor,
    targets: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact ``(prift_prob, prift_mass)`` in ``float32`` for flattened ``[N, V]`` logits.

    Matches ``wang-kee/PriFT`` (``verl/verl/trainer/prift_weights.py:58-87``):
      - ``prift_prob = p_ref(y_t^*)``
      - ``prift_mass = lower_mass_t + p_ref(y_t^*)``
        where ``lower_mass_t = sum_{v : l_v < l_{y_t^*}} p_ref(v)``.

    Comparisons are performed in ``float32`` logit space (preventing ``exp()`` underflow from
    collapsing distinct negative logits), and ``targets`` is explicitly forced ``True`` via
    ``scatter_`` so gather rounding can never exclude ``y_t^*`` from its own cumulative mass
    (guaranteeing unique argmax tokens strictly get ``prift_mass == 1.0``).
    """
    if logits.ndim != 2:
        raise ValueError(f"Expected 2D logits [N, V], got {tuple(logits.shape)}.")
    if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
        raise ValueError(
            f"Expected 1D targets of length {logits.shape[0]}, got {tuple(targets.shape)}."
        )
    n_tok, vocab_size = logits.shape
    if n_tok == 0:
        empty = torch.empty((0,), dtype=torch.float32, device=logits.device)
        return empty, empty.clone()

    tgt = targets.to(device=logits.device, dtype=torch.long)
    if bool((tgt < 0).any().item()) or bool((tgt >= vocab_size).any().item()):
        raise ValueError(
            f"Target IDs out of vocab range [0, {vocab_size}): "
            f"min={int(tgt.min().item())}, max={int(tgt.max().item())}."
        )

    logits_f = logits.float()
    if bool((torch.isnan(logits_f) | torch.isposinf(logits_f)).any().item()):
        raise ValueError("Non-finite logits (NaN or +Inf) detected in compute_prift_stats_from_logits.")

    tgt_idx = tgt.unsqueeze(-1)  # [N, 1]
    target_logit = logits_f.gather(-1, tgt_idx)  # [N, 1]

    probs = torch.softmax(logits_f, dim=-1)  # [N, V] float32
    prift_prob = probs.gather(-1, tgt_idx).squeeze(-1)  # [N]

    # Strict '<' in logit space matches wang-kee/PriFT's lower_mass (excludes tied competitors),
    # and explicit scatter_ of True at tgt_idx guarantees y_t^* is always included.
    mask = logits_f < target_logit
    mask.scatter_(-1, tgt_idx, True)
    # Track unique strict argmax rows before zeroing excluded entries so large-vocab fp32
    # summation undershoot (e.g. 0.9999986 over V=151,936) never breaks u_t == 1.0.
    all_included = mask.all(dim=-1)
    # In-place mask inversion + masked_fill_ avoids allocating a second [N, V] float32 buffer.
    mask.logical_not_()
    probs.masked_fill_(mask, 0.0)
    prift_mass = probs.sum(dim=-1)
    prift_mass = torch.where(
        all_included,
        torch.ones_like(prift_mass),
        prift_mass.clamp(min=0.0, max=1.0),
    )
    if not bool(torch.isfinite(prift_prob).all().item()) or not bool(torch.isfinite(prift_mass).all().item()):
        raise ValueError("Non-finite PriFT probability or mass computed (e.g. all -Inf logits row).")
    return prift_prob, prift_mass


@torch.inference_mode()
def score_prift_batch(
    model: torch.nn.Module,
    prompt_ids_list: Sequence[torch.Tensor],
    target_ids_list: Sequence[torch.Tensor],
    *,
    pad_token_id: int,
    device: torch.device | str = "cpu",
    lm_head_chunk_tokens: int = 256,
) -> list[tuple[torch.Tensor, torch.Tensor]]:
    """Score a batch of ``(prompt_zs_ids, target_ids)`` with a frozen zero-shot base model.

    Returns one ``(prift_prob, prift_mass)`` pair of CPU ``float32`` 1D tensors per example,
    each matching ``target_ids.numel()``. Uses backbone + chunked ``lm_head`` when available
    so peak logit memory stays O(chunk_tokens * V) even on 262k-vocab Gemma-3.
    """
    if len(prompt_ids_list) != len(target_ids_list):
        raise ValueError("prompt_ids_list and target_ids_list must have equal length.")
    if not prompt_ids_list:
        return []
    if lm_head_chunk_tokens < 1:
        raise ValueError(f"lm_head_chunk_tokens must be >= 1, got {lm_head_chunk_tokens}.")

    device = torch.device(device)
    bsz = len(prompt_ids_list)
    p_lens: list[int] = []
    t_lens: list[int] = []
    seqs: list[torch.Tensor] = []
    for idx, (p_ids, t_ids) in enumerate(zip(prompt_ids_list, target_ids_list)):
        if p_ids.ndim != 1 or p_ids.numel() < 1:
            raise ValueError(f"Example {idx}: prompt_zs_ids must be a non-empty 1D tensor.")
        if t_ids.ndim != 1:
            raise ValueError(f"Example {idx}: target_ids must be a 1D tensor.")
        p_l = p_ids.to(dtype=torch.long)
        t_l = t_ids.to(dtype=torch.long)
        p_lens.append(int(p_l.numel()))
        t_lens.append(int(t_l.numel()))
        seqs.append(torch.cat([p_l, t_l], dim=0))

    max_len = max(int(s.numel()) for s in seqs)
    input_ids = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    target_mask = torch.zeros((bsz, max_len), dtype=torch.bool)

    for b, (seq, p_len, t_len) in enumerate(zip(seqs, p_lens, t_lens)):
        s_len = p_len + t_len
        input_ids[b, :s_len] = seq
        attention_mask[b, :s_len] = 1
        if t_len > 0:
            target_mask[b, p_len:s_len] = True

    shift_mask = target_mask[:, 1:]  # [B, L-1]
    shift_targets = input_ids[:, 1:]  # [B, L-1]
    flat_idx = shift_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)

    if flat_idx.numel() == 0:
        return [
            (torch.empty((0,), dtype=torch.float32), torch.empty((0,), dtype=torch.float32))
            for _ in range(bsz)
        ]

    input_ids_dev = input_ids.to(device, non_blocking=True)
    attention_mask_dev = attention_mask.to(device, non_blocking=True)
    flat_idx_dev = flat_idx.to(device, non_blocking=True)
    y_sel_dev = shift_targets.reshape(-1).index_select(0, flat_idx).to(device, non_blocking=True)

    prob_chunks: list[torch.Tensor] = []
    mass_chunks: list[torch.Tensor] = []

    if _supports_backbone_lm_head_split(model):
        backbone = _get_backbone(model)
        assert backbone is not None
        lm_head = model.get_output_embeddings()
        softcap = _get_final_logit_softcapping(model)

        backbone_out = backbone(
            input_ids=input_ids_dev,
            attention_mask=attention_mask_dev,
            use_cache=False,
        )
        hidden = backbone_out.last_hidden_state  # [B, L, H]
        h_sel = hidden[:, :-1, :].reshape(-1, hidden.shape[-1]).index_select(0, flat_idx_dev)
        del backbone_out, hidden

        n_sel = int(y_sel_dev.numel())
        for start in range(0, n_sel, lm_head_chunk_tokens):
            end = min(start + lm_head_chunk_tokens, n_sel)
            logits_c = lm_head(h_sel[start:end])
            if softcap is not None:
                logits_c = torch.tanh(logits_c.float() / softcap) * softcap
            p_c, u_c = compute_prift_stats_from_logits(logits_c, y_sel_dev[start:end])
            prob_chunks.append(p_c.cpu())
            mass_chunks.append(u_c.cpu())
            del logits_c, p_c, u_c
        del h_sel
    else:
        outputs = model(
            input_ids=input_ids_dev,
            attention_mask=attention_mask_dev,
            use_cache=False,
        )
        logits_flat = outputs.logits[:, :-1, :].reshape(-1, outputs.logits.shape[-1])
        z_sel = logits_flat.index_select(0, flat_idx_dev)
        del outputs, logits_flat

        n_sel = int(y_sel_dev.numel())
        for start in range(0, n_sel, lm_head_chunk_tokens):
            end = min(start + lm_head_chunk_tokens, n_sel)
            p_c, u_c = compute_prift_stats_from_logits(z_sel[start:end], y_sel_dev[start:end])
            prob_chunks.append(p_c.cpu())
            mass_chunks.append(u_c.cpu())
            del p_c, u_c
        del z_sel

    del input_ids_dev, attention_mask_dev, flat_idx_dev, y_sel_dev

    all_probs = torch.cat(prob_chunks, dim=0)
    all_masses = torch.cat(mass_chunks, dim=0)

    # Split back per example in original batch order (flat_idx is strictly row-major).
    split_probs = torch.split(all_probs, t_lens, dim=0)
    split_masses = torch.split(all_masses, t_lens, dim=0)
    return [(p.clone(), u.clone()) for p, u in zip(split_probs, split_masses)]


def build_prift_cache(
    model: torch.nn.Module,
    source_records: Sequence[Mapping[str, Any]],
    *,
    pad_token_id: int,
    eos_token_id: int | None,
    device: torch.device | str = "cpu",
    batch_size: int = 4,
    lm_head_chunk_tokens: int = 256,
    tau_diagnostic: float = 0.5,
    log_every_examples: int = 1000,
) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any]]:
    """Compute float32 ``prift_prob`` & ``prift_mass`` for every record in ``source_records``.

    Sorts by total sequence length during inference to minimize padding waste, then restores
    exact original record order. Computes full corpus diagnostics including EOS survival rate
    and 0-shot ``prift_prob`` vs. 4-shot ``q0_probs`` correlation/gap when ``q0_probs`` exists.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if (
        isinstance(tau_diagnostic, bool)
        or not math.isfinite(float(tau_diagnostic))
        or not (0.0 <= float(tau_diagnostic) <= 1.0)
    ):
        raise ValueError(f"tau_diagnostic must be in [0, 1], got {tau_diagnostic!r}.")
    tau_diag = float(tau_diagnostic)

    model.eval()
    n_records = len(source_records)
    if n_records == 0:
        return [], {
            "total_target_tokens": 0,
            "tau_diagnostic": tau_diag,
            "mean_p_ref": 0.0,
            "mean_u_ref": 0.0,
            "frac_u_ge_05": 0.0,
            "frac_u_ge_tau": 0.0,
            "frac_p_lt_005": 0.0,
            "eos_count": 0,
            "eos_mean_p_ref": 0.0,
            "eos_mean_u_ref": 0.0,
            "eos_frac_u_ge_05": 0.0,
            "eos_frac_u_ge_tau": 0.0,
            "has_q0_comparison": False,
        }

    # Sort indices by total sequence length (prompt + target) for fast padded batching.
    order = sorted(
        range(n_records),
        key=lambda i: int(source_records[i]["prompt_zs_ids"].numel())
        + int(source_records[i]["target_ids"].numel()),
    )

    out_records: list[dict[str, torch.Tensor] | None] = [None] * n_records

    # Streaming float64 accumulators for exact diagnostics across millions of tokens.
    total_tokens = 0
    sum_p = 0.0
    sum_u = 0.0
    count_u_ge_05 = 0
    count_u_ge_tau = 0
    count_p_lt_005 = 0

    eos_count = 0
    eos_sum_p = 0.0
    eos_sum_u = 0.0
    eos_count_u_ge_05 = 0
    eos_count_u_ge_tau = 0

    # 0-shot vs 4-shot q0_probs comparison accumulators (Chan's parallel Welford merge in float64)
    q0_tokens = 0
    mean_p0 = 0.0
    mean_q4 = 0.0
    m2_p0 = 0.0
    m2_q4 = 0.0
    c_pq = 0.0
    sum_abs_gap = 0.0
    sum_signed_gap = 0.0

    t0 = time.time()
    processed = 0
    next_log = log_every_examples if log_every_examples > 0 else n_records + 1

    for start in range(0, n_records, batch_size):
        batch_indices = order[start : start + batch_size]
        p_batch = [source_records[i]["prompt_zs_ids"] for i in batch_indices]
        t_batch = [source_records[i]["target_ids"] for i in batch_indices]

        scored = score_prift_batch(
            model=model,
            prompt_ids_list=p_batch,
            target_ids_list=t_batch,
            pad_token_id=pad_token_id,
            device=device,
            lm_head_chunk_tokens=lm_head_chunk_tokens,
        )

        for orig_idx, (p_ref, u_ref) in zip(batch_indices, scored):
            src = source_records[orig_idx]
            p_ids = src["prompt_zs_ids"].to(dtype=torch.long).cpu()
            t_ids = src["target_ids"].to(dtype=torch.long).cpu()
            p_f32 = p_ref.to(dtype=torch.float32).cpu()
            u_f32 = u_ref.to(dtype=torch.float32).cpu()

            rec_out: dict[str, torch.Tensor] = {
                "prompt_zs_ids": p_ids,
                "target_ids": t_ids,
                "prift_prob": p_f32,
                "prift_mass": u_f32,
            }
            q0_raw = src.get("q0_probs")
            if isinstance(q0_raw, torch.Tensor):
                rec_out["q0_probs"] = q0_raw.cpu()
                n_q_b = int(t_ids.numel())
                if q0_raw.ndim == 1 and q0_raw.numel() == n_q_b and n_q_b > 0:
                    p_d = p_f32.double()
                    q_d = q0_raw.to(dtype=torch.float64, device="cpu")
                    if bool(torch.isfinite(q_d).all().item()):
                        mean_p_b = float(p_d.mean().item())
                        mean_q_b = float(q_d.mean().item())
                        dp_b = p_d - mean_p_b
                        dq_b = q_d - mean_q_b
                        m2_p_b = float((dp_b * dp_b).sum().item())
                        m2_q_b = float((dq_b * dq_b).sum().item())
                        c_pq_b = float((dp_b * dq_b).sum().item())

                        if q0_tokens == 0:
                            q0_tokens = n_q_b
                            mean_p0 = mean_p_b
                            mean_q4 = mean_q_b
                            m2_p0 = m2_p_b
                            m2_q4 = m2_q_b
                            c_pq = c_pq_b
                        else:
                            n_new = q0_tokens + n_q_b
                            delta_p = mean_p_b - mean_p0
                            delta_q = mean_q_b - mean_q4
                            scale = (q0_tokens * n_q_b) / float(n_new)
                            mean_p0 += delta_p * (n_q_b / float(n_new))
                            mean_q4 += delta_q * (n_q_b / float(n_new))
                            m2_p0 += m2_p_b + delta_p * delta_p * scale
                            m2_q4 += m2_q_b + delta_q * delta_q * scale
                            c_pq += c_pq_b + delta_p * delta_q * scale
                            q0_tokens = n_new

                        sum_abs_gap += float((p_d - q_d).abs().sum().item())
                        sum_signed_gap += float((q_d - p_d).sum().item())

            out_records[orig_idx] = rec_out

            n_t = int(t_ids.numel())
            if n_t > 0:
                total_tokens += n_t
                sum_p += float(p_f32.double().sum().item())
                sum_u += float(u_f32.double().sum().item())
                count_u_ge_05 += int((u_f32 >= 0.5).sum().item())
                count_u_ge_tau += int((u_f32 >= tau_diag).sum().item())
                count_p_lt_005 += int((p_f32 < 0.05).sum().item())

                if eos_token_id is not None:
                    eos_mask = t_ids == int(eos_token_id)
                    n_eos = int(eos_mask.sum().item())
                    if n_eos > 0:
                        eos_p = p_f32[eos_mask]
                        eos_u = u_f32[eos_mask]
                        eos_count += n_eos
                        eos_sum_p += float(eos_p.double().sum().item())
                        eos_sum_u += float(eos_u.double().sum().item())
                        eos_count_u_ge_05 += int((eos_u >= 0.5).sum().item())
                        eos_count_u_ge_tau += int((eos_u >= tau_diag).sum().item())

        processed += len(batch_indices)
        if processed >= next_log or processed == n_records:
            elapsed = max(time.time() - t0, 1e-6)
            rate = processed / elapsed
            print(
                f"[cache_prift] {processed}/{n_records} examples ({rate:.1f} ex/s) "
                f"mean_p_ref={sum_p / max(total_tokens, 1):.4f} "
                f"u>={tau_diag:g}={100.0 * count_u_ge_tau / max(total_tokens, 1):.2f}% "
                f"eos_u>={tau_diag:g}={100.0 * eos_count_u_ge_tau / max(eos_count, 1):.2f}%",
                flush=True,
            )
            while next_log <= processed:
                next_log += log_every_examples

    final_records = [r for r in out_records if r is not None]
    assert len(final_records) == n_records

    denom = max(total_tokens, 1)
    eos_denom = max(eos_count, 1)
    diagnostics: dict[str, Any] = {
        "total_target_tokens": total_tokens,
        "tau_diagnostic": tau_diag,
        "mean_p_ref": sum_p / float(denom),
        "mean_u_ref": sum_u / float(denom),
        "frac_u_ge_05": float(count_u_ge_05) / float(denom),
        "frac_u_ge_tau": float(count_u_ge_tau) / float(denom),
        "frac_p_lt_005": float(count_p_lt_005) / float(denom),
        "eos_count": eos_count,
        "eos_mean_p_ref": eos_sum_p / float(eos_denom) if eos_count > 0 else 0.0,
        "eos_mean_u_ref": eos_sum_u / float(eos_denom) if eos_count > 0 else 0.0,
        "eos_frac_u_ge_05": float(eos_count_u_ge_05) / float(eos_denom) if eos_count > 0 else 0.0,
        "eos_frac_u_ge_tau": float(eos_count_u_ge_tau) / float(eos_denom) if eos_count > 0 else 0.0,
        "has_q0_comparison": q0_tokens > 0,
    }
    if q0_tokens > 0:
        n_q = float(q0_tokens)
        denom_r = math.sqrt(max(m2_p0, 0.0) * max(m2_q4, 0.0))
        pearson_r = max(-1.0, min(1.0, c_pq / denom_r)) if denom_r > 1e-18 else 0.0
        diagnostics.update(
            {
                "q0_compared_tokens": q0_tokens,
                "mean_q0_4shot": mean_q4,
                "mean_abs_gap_0shot_vs_4shot": sum_abs_gap / n_q,
                "mean_signed_gap_4shot_minus_0shot": sum_signed_gap / n_q,
                "pearson_r_0shot_vs_4shot": pearson_r,
            }
        )

    return final_records, diagnostics


def _atomic_torch_save(payload: Any, output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = output_path.with_name(f".{output_path.name}.{os.getpid()}.tmp")
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, output_path)
    except BaseException:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                pass
        raise


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build offline float32 PriFT prior-support cache (prift_prob & prift_mass) from an existing sets cache."
    )
    parser.add_argument("--cache_path", type=str, required=True, help="Existing sets_<MODEL>_n20000.pt cache.")
    parser.add_argument("--model_id", type=str, default=None, help="Override HF model ID (defaults to cache metadata).")
    parser.add_argument("--output_path", type=str, default=None, help="Output .pt path (defaults to data_cache/prift_<MODEL>_n<N>.pt).")
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--lm_head_chunk_tokens", type=int, default=256)
    parser.add_argument("--tau", type=float, default=0.5, help="Diagnostic threshold for u_t >= tau summary.")
    parser.add_argument("--max_examples", type=int, default=-1, help="Optional slice for fast smoke tests.")
    parser.add_argument("--log_every", type=int, default=1000)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=sorted(DTYPE_MAP.keys()),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    if args.max_examples == 0 or args.max_examples < -1:
        raise ValueError(
            f"--max_examples must be -1 (all) or >= 1, got {args.max_examples}."
        )
    if args.batch_size < 1:
        raise ValueError(f"--batch_size must be >= 1, got {args.batch_size}.")
    if args.lm_head_chunk_tokens < 1:
        raise ValueError(
            f"--lm_head_chunk_tokens must be >= 1, got {args.lm_head_chunk_tokens}."
        )
    if not math.isfinite(float(args.tau)) or not (0.0 <= float(args.tau) <= 1.0):
        raise ValueError(f"--tau must be a finite float in [0.0, 1.0], got {args.tau!r}.")
    src_path = Path(args.cache_path)
    print(f"[cache_prift] Loading source cache {src_path} ...", flush=True)
    payload = torch.load(src_path, map_location="cpu", weights_only=False)
    src_records = payload["records"]
    src_meta = dict(payload.get("metadata") or {})

    if args.max_examples > 0:
        src_records = src_records[: args.max_examples]

    model_id = args.model_id or src_meta.get("model_id")
    if not isinstance(model_id, str) or not model_id:
        raise ValueError("Could not determine model_id from cache metadata; pass --model_id explicitly.")

    model_tag = _model_tag_from_id(model_id)
    if args.output_path:
        out_path = Path(args.output_path)
    else:
        if args.max_examples > 0:
            n_tag = args.max_examples
        else:
            raw_n = src_meta.get("n_samples_requested")
            if raw_n is None:
                raw_n = src_meta.get("max_train_samples")
            n_tag = int(raw_n) if raw_n is not None else len(src_records)
        out_path = Path("data_cache") / f"prift_{model_tag}_n{n_tag}.pt"

    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    print(f"[cache_prift] Loading {model_id} on {device} ({dtype}) for {len(src_records)} examples ...", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(model_id, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        trust_remote_code=True,
    )
    model.to(device)
    model.eval()

    eos_token_id = (
        int(tokenizer.eos_token_id)
        if getattr(tokenizer, "eos_token_id", None) is not None
        else src_meta.get("eos_token_id")
    )

    records_out, diagnostics = build_prift_cache(
        model=model,
        source_records=src_records,
        pad_token_id=int(tokenizer.pad_token_id),
        eos_token_id=int(eos_token_id) if eos_token_id is not None else None,
        device=device,
        batch_size=args.batch_size,
        lm_head_chunk_tokens=args.lm_head_chunk_tokens,
        tau_diagnostic=args.tau,
        log_every_examples=args.log_every,
    )

    out_meta = {
        **src_meta,
        "model_id": model_id,
        "source_cache_path": str(src_path),
        "cache_type": "prift",
        "prift_dtype": "float32",
        "forward_dtype": str(dtype),
        "num_records": len(records_out),
        "eos_token_id": int(eos_token_id) if eos_token_id is not None else None,
        "diagnostics": diagnostics,
    }
    _atomic_torch_save({"metadata": out_meta, "records": records_out}, out_path)

    print(f"\n[cache_prift] Saved float32 PriFT cache to {out_path}", flush=True)
    print(f"[cache_prift] Diagnostics ({model_tag}):", flush=True)
    print(json.dumps(diagnostics, indent=2), flush=True)


if __name__ == "__main__":
    main()
