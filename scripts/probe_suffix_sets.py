"""Zero-heuristic Bayesian suffix-compatibility diagnostic probe for cached Token Set-NLL sets.

Evaluates how compatible each prefix-admitted alternative token ``u in A_t`` is with
the upcoming gold continuation ``y_{t+1 : t+W_t}^*`` under the frozen 4-shot base model:

    delta_logp(u, j) = log P_fs(y_{t+j}^* | x_fs, y_{<t}^*, u, y_{t+1:t+j-1}^*)
                     - log P_fs(y_{t+j}^* | x_fs, y_{<=t+j-1}^*)

Stores per-offset ``delta_logp`` (``float16``, shape ``[num_branches, W]``) in a compact
sidecar ``raw_suffix_deltas_<model>_n<N>_w<W>.pt`` so any sub-window ``W' <= W`` and any
Bayesian posterior or hard likelihood-ratio filter can be swept offline on CPU in seconds
(``--from_raw_deltas``) and emitted as drop-in ``fs_blind`` ``.pt`` caches compatible with
``scripts/analyze_token_sets.py``, ``scripts/calibrate_gates.py``, ``scripts/inspect_cache.py``,
and ``scripts/train.py``.
"""

from __future__ import annotations

import argparse
import inspect
import json
import math
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.analyze_token_sets import analyze_cache_source
from scripts.cache_sets import _clone_prefix_cache_for_batch, resolve_dtype
from scripts.calibrate_gates import _resolve_force_singleton_ids, sweep_gate_grid
from scripts.summarize_runs import _atomic_write_text
from src.data import load_math_exemplars
from src.formatting import build_few_shot_prefix
from src.sets import materialize_token_sets

DTYPE_CHOICES: tuple[str, ...] = ("bfloat16", "float16", "float32")
DEFAULT_TAU_ABS: float = 0.05
DEFAULT_TAU_REL: float = 0.25
DEFAULT_K_MAX: int = 8
DEFAULT_LOG_LAMBDA_CLAMP_MAX: float = 10.0
MAX_SAFE_LOG_LAMBDA_CLAMP: float = 700.0


def _atomic_torch_save(payload: Any, target_path: Path) -> None:
    """Write a PyTorch artifact atomically via a sibling temp file + ``os.replace``."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent),
        prefix=f".{target_path.name}.",
        suffix=".tmp",
    )
    os.close(fd)
    tmp_path = Path(tmp_name)
    try:
        torch.save(payload, tmp_path)
        os.replace(tmp_path, target_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def _json_safe_float(val: Any) -> float | None:
    if val is None:
        return None
    f = float(val)
    return f if math.isfinite(f) else None


def _fmt_opt_float(val: Any, fmt: str = ".5f") -> str:
    safe = _json_safe_float(val)
    return format(safe, fmt) if safe is not None else "n/a"


def _get_text_config(model: Any) -> Any:
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    if hasattr(cfg, "get_text_config"):
        return cfg.get_text_config()
    return getattr(cfg, "text_config", cfg)


def _attention_mask_mode(model: Any) -> tuple[str, int | None]:
    """Return ``(mask_mode, sliding_window)`` where ``mask_mode`` is ``'full'``, ``'uniform_sliding'``, or ``'hybrid_dict'``."""
    text_cfg = _get_text_config(model)
    if text_cfg is None:
        return "full", None
    sliding_window = getattr(text_cfg, "sliding_window", None)
    if sliding_window is None or int(sliding_window) <= 0:
        return "full", None
    layer_types = getattr(text_cfg, "layer_types", None)
    if layer_types is not None:
        if "sliding_attention" in layer_types:
            return "hybrid_dict", int(sliding_window)
        return "full", None
    if getattr(text_cfg, "use_sliding_window", True):
        return "uniform_sliding", int(sliding_window)
    return "full", None


def _has_hybrid_sliding_window(model: Any) -> tuple[bool, int | None]:
    """Return ``(uses_sliding_window, sliding_window_size)`` for sliding-window models."""
    mode, sw = _attention_mask_mode(model)
    return (mode in ("hybrid_dict", "uniform_sliding")), sw


def _get_backbone(model: Any) -> Any | None:
    """Return the underlying transformer backbone (never ``model`` itself)."""
    base = getattr(model, "base_model", None)
    if base is not None and base is not model:
        return base
    inner = getattr(model, "model", None)
    if inner is not None and inner is not model:
        return inner
    return None


def _can_defer_lm_head(model: Any) -> bool:
    """Return True if backbone hidden states can be projected directly via ``lm_head``."""
    if hasattr(model, "peft_config"):
        return False
    text_cfg = _get_text_config(model)
    if text_cfg is not None:
        if getattr(text_cfg, "final_logit_softcapping", None) is not None:
            return False
        logit_scale = getattr(text_cfg, "logit_scale", None)
        if logit_scale is not None and float(logit_scale) != 1.0:
            return False
    return (
        _get_backbone(model) is not None
        and callable(getattr(model, "get_output_embeddings", None))
        and model.get_output_embeddings() is not None
    )


def _get_model_dtype(model: Any) -> torch.dtype:
    for param in model.parameters():
        if param.is_floating_point():
            return param.dtype
    return torch.float32


def _model_tag_from_id(model_id: str) -> str:
    clean = str(model_id).rstrip("/\\")
    return Path(clean).name if ("/" in clean or "\\" in clean) else clean


def _decode_without_space_cleanup(tokenizer: Any, token_ids: Sequence[int]) -> str:
    """Decode ``token_ids`` without stripping spaces before punctuation (Llama-3 BPE parity)."""
    decode_fn = tokenizer.decode
    try:
        sig = inspect.signature(decode_fn)
        accepts_cleanup = "clean_up_tokenization_spaces" in sig.parameters or any(
            p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
        )
    except (TypeError, ValueError):
        accepts_cleanup = True

    if accepts_cleanup:
        return str(
            decode_fn(
                list(token_ids),
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )
        )
    return str(decode_fn(list(token_ids), skip_special_tokens=False))


def reconstruct_fs_prompt_ids(
    prompt_zs_ids: Sequence[int],
    fs_prefix_str: str,
    tokenizer: Any,
) -> list[int]:
    """Reconstruct exact 4-shot ``fs_blind`` prompt token IDs matching ``scripts/cache_sets.py``."""
    zs_list = [int(x) for x in prompt_zs_ids]
    if not fs_prefix_str:
        return zs_list

    bos_id = getattr(tokenizer, "bos_token_id", None)
    body_ids = zs_list
    if bos_id is not None and zs_list and zs_list[0] == int(bos_id):
        empty_enc = list(tokenizer.encode("", add_special_tokens=True))
        if empty_enc and empty_enc[0] == int(bos_id):
            body_ids = zs_list[1:]

    prompt_zs_text = _decode_without_space_cleanup(tokenizer, body_ids)
    return list(tokenizer.encode(f"{fs_prefix_str}{prompt_zs_text}", add_special_tokens=True))


def collect_example_branches(
    record: Mapping[str, Any],
    *,
    window: int,
    tau_abs: float = DEFAULT_TAU_ABS,
    tau_rel: float = DEFAULT_TAU_REL,
    k_max: int = DEFAULT_K_MAX,
    force_singleton_ids: Sequence[int] | None = None,
) -> list[tuple[int, int, int, int]]:
    """Collect active ``fs_blind`` non-singleton branches ``(t, col_idx, alt_id, W_t)`` for ``t < T - 1``."""
    if window < 1:
        raise ValueError(f"window must be >= 1, got {window}.")

    target_ids = record["target_ids"]
    t_len = int(target_ids.numel())
    if t_len <= 1:
        return []

    fs_blind = record["fs_blind"]
    alt_ids = fs_blind["alt_ids"]
    alt_scores = fs_blind["alt_scores"]
    max_score = fs_blind["max_score"]

    s_ids = materialize_token_sets(
        target_ids=target_ids,
        alt_ids=alt_ids,
        alt_scores=alt_scores,
        max_score=max_score,
        tau_abs=tau_abs,
        tau_rel=tau_rel,
        k_max=k_max,
        assume_unique=False,
        force_singleton_ids=force_singleton_ids,
    )

    s_ids_list = s_ids.tolist()
    alt_ids_list = alt_ids.tolist()
    alt_scores_list = alt_scores.float().tolist()

    branches: list[tuple[int, int, int, int]] = []
    for t in range(t_len - 1):
        admitted_alts = [int(x) for x in s_ids_list[t][1:] if int(x) >= 0]
        if not admitted_alts:
            continue
        w_t = min(window, t_len - 1 - t)
        # Map each admitted token ID to its highest-scoring column in alt_ids[t].
        best_col_by_id: dict[int, tuple[float, int]] = {}
        for c_idx, (cand_id, cand_sc) in enumerate(zip(alt_ids_list[t], alt_scores_list[t])):
            cid = int(cand_id)
            if cid < 0:
                continue
            sc = float(cand_sc)
            prev = best_col_by_id.get(cid)
            if prev is None or sc > prev[0]:
                best_col_by_id[cid] = (sc, c_idx)

        for alt_id in admitted_alts:
            entry = best_col_by_id.get(alt_id)
            if entry is None:
                raise RuntimeError(
                    f"Admitted alt_id={alt_id} at pos t={t} missing from fs_blind['alt_ids']."
                )
            branches.append((t, entry[1], alt_id, w_t))

    return branches


@torch.inference_mode()
def _compute_chunked_target_logprobs(
    repr_rows: torch.Tensor,
    target_token_ids: torch.Tensor,
    *,
    lm_head: Any | None,
    chunk_size: int = 256,
) -> torch.Tensor:
    """Compute ``log P(target_token_ids[i])`` without materializing full ``[M, V]`` float32 logits."""
    n_rows = int(repr_rows.shape[0])
    if n_rows == 0:
        return torch.empty((0,), dtype=torch.float32, device=repr_rows.device)
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

    out = torch.empty((n_rows,), dtype=torch.float32, device=repr_rows.device)
    for start in range(0, n_rows, chunk_size):
        end = min(start + chunk_size, n_rows)
        sub = repr_rows[start:end]
        logits_f32 = lm_head(sub).float() if lm_head is not None else sub.float()
        tgt = target_token_ids[start:end]
        lse = torch.logsumexp(logits_f32, dim=-1)
        tgt_logit = logits_f32.gather(dim=-1, index=tgt.unsqueeze(-1)).squeeze(-1)
        out[start:end] = tgt_logit - lse
        del logits_f32, lse, tgt_logit
    return out


def _format_4d_mask(mask_bool_4d: torch.Tensor, *, additive_dtype: torch.dtype | None) -> torch.Tensor:
    if additive_dtype is None:
        return mask_bool_4d
    min_val = torch.finfo(additive_dtype).min
    zero = torch.tensor(0.0, dtype=additive_dtype, device=mask_bool_4d.device)
    neg_inf = torch.tensor(min_val, dtype=additive_dtype, device=mask_bool_4d.device)
    return torch.where(mask_bool_4d, zero, neg_inf)


def _build_packed_tree_inputs(
    x_fs: Sequence[int],
    y_star: Sequence[int],
    branches: Sequence[tuple[int, int, int, int]],
    *,
    device: torch.device,
    mask_mode: str = "full",
    sliding_window: int | None = None,
    additive_dtype: torch.dtype | None = None,
) -> tuple[
    torch.Tensor,
    torch.Tensor,
    torch.Tensor | dict[str, torch.Tensor],
    list[tuple[int, int, int]],
]:
    """Pack ``[x_fs, y_star, branches...]`` with explicit RoPE ``position_ids`` and 4D tree mask.

    Returns ``(input_ids [1, L_tot], position_ids [1, L_tot], attention_mask, branch_spans)``
    where each entry in ``branch_spans`` is ``(offset, t, w_t)``.
    """
    p_len = len(x_fs)
    t_len = len(y_star)
    l_base = p_len + t_len
    l_br = sum(w_t for _, _, _, w_t in branches)
    l_tot = l_base + l_br

    input_list: list[int] = list(x_fs) + list(y_star)
    pos_list: list[int] = list(range(l_base))
    branch_id_list: list[int] = [-1] * l_base
    branch_cut_list: list[int] = [0] * l_base

    branch_spans: list[tuple[int, int, int]] = []
    cur_off = l_base
    for b_idx, (t, _col_idx, alt_id, w_t) in enumerate(branches):
        branch_spans.append((cur_off, t, w_t))
        input_list.append(int(alt_id))
        for k in range(1, w_t):
            input_list.append(int(y_star[t + k]))
        pos_list.extend(range(p_len + t, p_len + t + w_t))
        branch_id_list.extend([b_idx] * w_t)
        branch_cut_list.extend([p_len + t] * w_t)
        cur_off += w_t

    assert len(input_list) == l_tot
    input_ids = torch.tensor([input_list], dtype=torch.long, device=device)
    position_ids = torch.tensor([pos_list], dtype=torch.long, device=device)

    idx = torch.arange(l_tot, dtype=torch.int32, device=device)
    branch_id = torch.tensor(branch_id_list, dtype=torch.int32, device=device)
    branch_cut = torch.tensor(branch_cut_list, dtype=torch.int32, device=device)

    is_base_q = (branch_id == -1).unsqueeze(1)
    is_base_k = (branch_id == -1).unsqueeze(0)

    q_ge_k = idx.unsqueeze(1) >= idx.unsqueeze(0)
    full_mask_2d = is_base_q & is_base_k & q_ge_k
    full_mask_2d |= (~is_base_q) & is_base_k & (idx.unsqueeze(0) < branch_cut.unsqueeze(1))
    full_mask_2d |= (~is_base_q) & (branch_id.unsqueeze(1) == branch_id.unsqueeze(0)) & q_ge_k
    del idx, branch_id, branch_cut, is_base_q, is_base_k, q_ge_k

    if mask_mode in ("hybrid_dict", "uniform_sliding"):
        if sliding_window is None or int(sliding_window) <= 0:
            raise ValueError(f"mask_mode={mask_mode!r} requires sliding_window > 0.")
        pos_i32 = position_ids[0].to(dtype=torch.int32)
        pos_diff = pos_i32.unsqueeze(1) - pos_i32.unsqueeze(0)
        sliding_mask_2d = full_mask_2d & (pos_diff >= 0) & (pos_diff < int(sliding_window))
        del pos_i32, pos_diff

        sliding_mask_4d = _format_4d_mask(
            sliding_mask_2d.unsqueeze(0).unsqueeze(0),
            additive_dtype=additive_dtype,
        )
        del sliding_mask_2d
        if mask_mode == "hybrid_dict":
            full_mask_4d = _format_4d_mask(
                full_mask_2d.unsqueeze(0).unsqueeze(0),
                additive_dtype=additive_dtype,
            )
            del full_mask_2d
            attn_mask: torch.Tensor | dict[str, torch.Tensor] = {
                "full_attention": full_mask_4d,
                "sliding_attention": sliding_mask_4d,
            }
        else:
            del full_mask_2d
            attn_mask = sliding_mask_4d
    else:
        attn_mask = _format_4d_mask(
            full_mask_2d.unsqueeze(0).unsqueeze(0),
            additive_dtype=additive_dtype,
        )
        del full_mask_2d

    return input_ids, position_ids, attn_mask, branch_spans


@torch.inference_mode()
def score_example_packed_tree(
    model: Any,
    x_fs: Sequence[int],
    y_star: Sequence[int],
    branches: Sequence[tuple[int, int, int, int]],
    *,
    window: int,
    device: torch.device,
    max_packed_branch_tokens: int = 2560,
    vocab_chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Score gold log-probs and all branch per-step log-probs via packed tree attention.

    Returns ``(gold_tok_logp [T], branch_alt_logp [B, W], delta_logp [B, W])`` in ``float32``
    on CPU (zero-padded past ``W_t``).
    """
    p_len = len(x_fs)
    t_len = len(y_star)
    n_branches = len(branches)
    if p_len < 1:
        raise ValueError(f"Expected non-empty x_fs prompt, got length {p_len}.")
    if max_packed_branch_tokens < 1:
        raise ValueError(f"max_packed_branch_tokens must be >= 1, got {max_packed_branch_tokens}.")

    text_cfg = _get_text_config(model)
    attn_impl = getattr(text_cfg, "_attn_implementation", None) if text_cfg is not None else None
    if attn_impl in ("flash_attention_2", "flash_attention_3"):
        raise ValueError(
            f"Packed tree attention requires SDPA or eager attention, not {attn_impl!r}."
        )
    additive_dtype = _get_model_dtype(model) if attn_impl == "eager" else None

    mask_mode, sliding_window = _attention_mask_mode(model)
    defer_lm_head = _can_defer_lm_head(model)
    runner = _get_backbone(model) if defer_lm_head else model
    lm_head = model.get_output_embeddings() if defer_lm_head else None

    # Partition branches into chunks whose total branch tokens fit within max_packed_branch_tokens.
    chunks: list[list[tuple[int, tuple[int, int, int, int]]]] = []
    if n_branches == 0:
        chunks.append([])
    else:
        cur_chunk: list[tuple[int, tuple[int, int, int, int]]] = []
        cur_toks = 0
        for b_idx, br in enumerate(branches):
            w_t = br[3]
            if cur_chunk and cur_toks + w_t > max_packed_branch_tokens:
                chunks.append(cur_chunk)
                cur_chunk = []
                cur_toks = 0
            cur_chunk.append((b_idx, br))
            cur_toks += w_t
        if cur_chunk:
            chunks.append(cur_chunk)

    gold_tok_logp: torch.Tensor | None = None
    branch_alt_logp = torch.zeros((n_branches, window), dtype=torch.float32)

    for chunk_idx, indexed_chunk in enumerate(chunks):
        chunk_branches = [br for _, br in indexed_chunk]
        input_ids, position_ids, attn_mask, branch_spans = _build_packed_tree_inputs(
            x_fs=x_fs,
            y_star=y_star,
            branches=chunk_branches,
            device=device,
            mask_mode=mask_mode,
            sliding_window=sliding_window,
            additive_dtype=additive_dtype,
        )
        outputs = runner(
            input_ids=input_ids,
            attention_mask=attn_mask,
            position_ids=position_ids,
            use_cache=False,
        )
        seq_repr = outputs.last_hidden_state[0] if defer_lm_head else outputs.logits[0]

        query_indices: list[int] = []
        target_toks: list[int] = []

        include_gold = (chunk_idx == 0) and (t_len > 0)
        if include_gold:
            # Position (P - 1 + m) predicts y_star[m] for m = 0 .. T - 1.
            query_indices.extend(range(p_len - 1, p_len - 1 + t_len))
            target_toks.extend(int(tok) for tok in y_star)

        for off, t, w_t in branch_spans:
            # Branch slot off + k predicts y_star[t + k + 1] for k = 0 .. w_t - 1.
            query_indices.extend(range(off, off + w_t))
            target_toks.extend(int(y_star[t + k + 1]) for k in range(w_t))

        if query_indices:
            q_idx_t = torch.tensor(query_indices, dtype=torch.long, device=device)
            tgt_t = torch.tensor(target_toks, dtype=torch.long, device=device)
            gathered_repr = seq_repr.index_select(0, q_idx_t).contiguous()
            # Release full sequence activations and masks BEFORE chunked lm_head projection.
            del outputs, seq_repr, input_ids, position_ids, attn_mask, q_idx_t

            logps = _compute_chunked_target_logprobs(
                gathered_repr,
                tgt_t,
                lm_head=lm_head,
                chunk_size=vocab_chunk_size,
            ).cpu()
            del gathered_repr, tgt_t

            cursor = 0
            if include_gold:
                gold_tok_logp = logps[:t_len].clone()
                cursor = t_len

            for (b_idx, _br), (_off, _t, w_t) in zip(indexed_chunk, branch_spans):
                branch_alt_logp[b_idx, :w_t] = logps[cursor : cursor + w_t]
                cursor += w_t
            assert cursor == int(logps.numel())
            del logps
        else:
            del outputs, seq_repr, input_ids, position_ids, attn_mask

    if gold_tok_logp is None:
        gold_tok_logp = torch.empty((0,), dtype=torch.float32)

    delta_logp = torch.zeros((n_branches, window), dtype=torch.float32)
    for b_idx, (t, _col_idx, _alt_id, w_t) in enumerate(branches):
        delta_logp[b_idx, :w_t] = branch_alt_logp[b_idx, :w_t] - gold_tok_logp[t + 1 : t + 1 + w_t]

    return gold_tok_logp, branch_alt_logp, delta_logp


@torch.inference_mode()
def score_example_chunked_kv_fallback(
    model: Any,
    x_fs: Sequence[int],
    y_star: Sequence[int],
    branches: Sequence[tuple[int, int, int, int]],
    *,
    window: int,
    pad_token_id: int,
    device: torch.device,
    batch_size: int = 8,
    vocab_chunk_size: int = 256,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Fallback scorer that reuses the shared ``x_fs`` prompt KV cache over batched branches."""
    p_len = len(x_fs)
    t_len = len(y_star)
    n_branches = len(branches)
    if p_len < 1:
        raise ValueError(f"Expected non-empty x_fs prompt, got length {p_len}.")
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")

    defer_lm_head = _can_defer_lm_head(model)
    runner = _get_backbone(model) if defer_lm_head else model
    lm_head = model.get_output_embeddings() if defer_lm_head else None

    # Cache x_fs[:-1] once so x_fs[-1] always starts the suffix pass and predicts y_star[0].
    prefix_len = p_len - 1
    prefix_pkv: DynamicCache | None = None
    if prefix_len > 0:
        pref_tensor = torch.tensor([list(x_fs[:prefix_len])], dtype=torch.long, device=device)
        pref_out = runner(input_ids=pref_tensor, use_cache=True)
        prefix_pkv = pref_out.past_key_values
        del pref_out, pref_tensor

    # 1. Score gold target sequence [x_fs[-1], y_star[0..T-2]] -> predicts y_star[0..T-1].
    if t_len > 0:
        gold_suffix = [int(x_fs[-1])] + [int(tok) for tok in y_star[:-1]]
        gold_in = torch.tensor([gold_suffix], dtype=torch.long, device=device)
        if prefix_pkv is not None and prefix_len > 0:
            gold_pos = torch.arange(prefix_len, prefix_len + t_len, dtype=torch.long, device=device).unsqueeze(0)
            gold_mask = torch.ones((1, prefix_len + t_len), dtype=torch.long, device=device)
            gold_pkv = _clone_prefix_cache_for_batch(prefix_pkv, 1)
            gold_out = runner(
                input_ids=gold_in,
                attention_mask=gold_mask,
                position_ids=gold_pos,
                past_key_values=gold_pkv,
                use_cache=True,
            )
            del gold_pkv, gold_pos, gold_mask
        else:
            gold_out = runner(input_ids=gold_in, use_cache=False)
        gold_repr = (
            gold_out.last_hidden_state[0].contiguous()
            if defer_lm_head
            else gold_out.logits[0].contiguous()
        )
        # Drop gold_out (including its mutated past_key_values) before lm_head projection.
        del gold_out, gold_in
        gold_tgt = torch.tensor([int(tok) for tok in y_star], dtype=torch.long, device=device)
        gold_tok_logp = _compute_chunked_target_logprobs(
            gold_repr,
            gold_tgt,
            lm_head=lm_head,
            chunk_size=vocab_chunk_size,
        ).cpu()
        del gold_repr, gold_tgt
    else:
        gold_tok_logp = torch.empty((0,), dtype=torch.float32)

    branch_alt_logp = torch.zeros((n_branches, window), dtype=torch.float32)
    if n_branches == 0:
        del prefix_pkv
        return gold_tok_logp, branch_alt_logp, torch.zeros((0, window), dtype=torch.float32)

    # Sort branches by suffix length (1 + t + w_t) to minimize right padding inside each batch.
    order = sorted(range(n_branches), key=lambda idx: branches[idx][0] + branches[idx][3])

    for start in range(0, n_branches, batch_size):
        batch_indices = order[start : start + batch_size]
        bsz = len(batch_indices)
        suffix_seqs: list[list[int]] = []
        for b_idx in batch_indices:
            t, _col_idx, alt_id, w_t = branches[b_idx]
            seq = [int(x_fs[-1])] + [int(tok) for tok in y_star[:t]] + [int(alt_id)]
            seq.extend(int(y_star[t + k]) for k in range(1, w_t))
            suffix_seqs.append(seq)

        max_suf_len = max(len(s) for s in suffix_seqs)
        in_ids = torch.full((bsz, max_suf_len), int(pad_token_id), dtype=torch.long, device=device)
        attn_mask = torch.zeros((bsz, prefix_len + max_suf_len), dtype=torch.long, device=device)
        if prefix_len > 0:
            attn_mask[:, :prefix_len] = 1
        for r, seq in enumerate(suffix_seqs):
            s_len = len(seq)
            in_ids[r, :s_len] = torch.tensor(seq, dtype=torch.long, device=device)
            attn_mask[r, prefix_len : prefix_len + s_len] = 1

        if prefix_pkv is not None and prefix_len > 0:
            pos_ids = (
                torch.arange(prefix_len, prefix_len + max_suf_len, dtype=torch.long, device=device)
                .unsqueeze(0)
                .expand(bsz, -1)
            )
            batched_pkv = _clone_prefix_cache_for_batch(prefix_pkv, bsz)
            out = runner(
                input_ids=in_ids,
                attention_mask=attn_mask,
                position_ids=pos_ids,
                past_key_values=batched_pkv,
                use_cache=True,
            )
            del batched_pkv, pos_ids
        else:
            out = runner(input_ids=in_ids, attention_mask=attn_mask, use_cache=False)

        seq_repr = out.last_hidden_state if defer_lm_head else out.logits
        row_slices: list[torch.Tensor] = []
        tgt_list: list[int] = []
        for r, b_idx in enumerate(batch_indices):
            t, _col_idx, _alt_id, w_t = branches[b_idx]
            # Branch tokens sit at suffix positions [1 + t .. 1 + t + w_t - 1].
            row_slices.append(seq_repr[r, 1 + t : 1 + t + w_t, :])
            tgt_list.extend(int(y_star[t + k + 1]) for k in range(w_t))

        cat_repr = torch.cat(row_slices, dim=0).contiguous()
        # Release `out` (and its expanded `past_key_values`) BEFORE lm_head chunk projection!
        del out, seq_repr, row_slices, in_ids, attn_mask

        cat_tgt = torch.tensor(tgt_list, dtype=torch.long, device=device)
        logps = _compute_chunked_target_logprobs(
            cat_repr,
            cat_tgt,
            lm_head=lm_head,
            chunk_size=vocab_chunk_size,
        ).cpu()
        del cat_repr, cat_tgt

        cursor = 0
        for b_idx in batch_indices:
            w_t = branches[b_idx][3]
            branch_alt_logp[b_idx, :w_t] = logps[cursor : cursor + w_t]
            cursor += w_t
        del logps

    del prefix_pkv
    delta_logp = torch.zeros((n_branches, window), dtype=torch.float32)
    for b_idx, (t, _col_idx, _alt_id, w_t) in enumerate(branches):
        delta_logp[b_idx, :w_t] = branch_alt_logp[b_idx, :w_t] - gold_tok_logp[t + 1 : t + 1 + w_t]

    return gold_tok_logp, branch_alt_logp, delta_logp


@torch.inference_mode()
def score_single_branch_standalone(
    model: Any,
    x_fs: Sequence[int],
    y_star: Sequence[int],
    *,
    t: int,
    alt_id: int,
    w_t: int,
    device: torch.device,
    vocab_chunk_size: int = 256,
) -> torch.Tensor:
    """Naive reference: standalone full-sequence forward ``model(cat([x_fs, y_{<t}^*, u, y_{t+1:t+W_t-1}^*]))``."""
    p_len = len(x_fs)
    full_seq = (
        [int(x) for x in x_fs]
        + [int(tok) for tok in y_star[:t]]
        + [int(alt_id)]
        + [int(y_star[t + k]) for k in range(1, w_t)]
    )
    in_ids = torch.tensor([full_seq], dtype=torch.long, device=device)
    defer_lm_head = _can_defer_lm_head(model)
    runner = _get_backbone(model) if defer_lm_head else model
    lm_head = model.get_output_embeddings() if defer_lm_head else None

    outputs = runner(input_ids=in_ids, use_cache=False)
    seq_repr = outputs.last_hidden_state[0] if defer_lm_head else outputs.logits[0]
    # Positions [P + t .. P + t + w_t - 1] predict y_star[t + 1 .. t + w_t].
    branch_repr = seq_repr[p_len + t : p_len + t + w_t, :].clone()
    del outputs, seq_repr, in_ids

    tgt = torch.tensor([int(y_star[t + k + 1]) for k in range(w_t)], dtype=torch.long, device=device)
    logp = _compute_chunked_target_logprobs(
        branch_repr,
        tgt,
        lm_head=lm_head,
        chunk_size=vocab_chunk_size,
    ).cpu()
    del branch_repr, tgt
    return logp


@torch.inference_mode()
def score_gold_standalone(
    model: Any,
    x_fs: Sequence[int],
    y_star: Sequence[int],
    *,
    device: torch.device,
    vocab_chunk_size: int = 256,
) -> torch.Tensor:
    """Naive reference: standalone gold forward ``model(cat([x_fs, y^*]))``."""
    p_len = len(x_fs)
    t_len = len(y_star)
    if t_len == 0:
        return torch.empty((0,), dtype=torch.float32)

    full_seq = [int(x) for x in x_fs] + [int(tok) for tok in y_star]
    in_ids = torch.tensor([full_seq], dtype=torch.long, device=device)
    defer_lm_head = _can_defer_lm_head(model)
    runner = _get_backbone(model) if defer_lm_head else model
    lm_head = model.get_output_embeddings() if defer_lm_head else None

    outputs = runner(input_ids=in_ids, use_cache=False)
    seq_repr = outputs.last_hidden_state[0] if defer_lm_head else outputs.logits[0]
    gold_repr = seq_repr[p_len - 1 : p_len - 1 + t_len, :].clone()
    del outputs, seq_repr, in_ids

    tgt = torch.tensor([int(tok) for tok in y_star], dtype=torch.long, device=device)
    logp = _compute_chunked_target_logprobs(
        gold_repr,
        tgt,
        lm_head=lm_head,
        chunk_size=vocab_chunk_size,
    ).cpu()
    del gold_repr, tgt
    return logp


def _select_parity_example_idx(
    example_x_fs: Sequence[Sequence[int]],
    example_branches: Sequence[Sequence[tuple[int, int, int, int]]],
    *,
    sliding_window: int | None,
) -> int | None:
    """Pick an example for startup parity, preferring one whose branches cross ``sliding_window``."""
    candidates: list[tuple[int, int]] = []
    for ei, (x_fs, branches) in enumerate(zip(example_x_fs, example_branches)):
        if not branches:
            continue
        max_end_pos = len(x_fs) + max(t + w_t for t, _c, _u, w_t in branches)
        candidates.append((ei, max_end_pos))
    if not candidates:
        return None
    if sliding_window is not None:
        for ei, max_end_pos in candidates:
            if max_end_pos > int(sliding_window):
                return ei
        return max(candidates, key=lambda pair: pair[1])[0]
    # For full-attention models, prefer an example with pos(t) > 1024 if Example 0 doesn't reach it.
    first_ei, first_pos = candidates[0]
    if first_pos > 1024:
        return first_ei
    for ei, max_end_pos in candidates:
        if max_end_pos > 1024:
            return ei
    return first_ei


def _pick_parity_branch_indices(
    branches: Sequence[tuple[int, int, int, int]],
    *,
    p_len: int,
    n_pick: int = 4,
) -> list[int]:
    """Select up to ``n_pick`` spread-out branches, always including the latest ``pos(t) = p_len + t``."""
    n = len(branches)
    if n <= n_pick:
        return list(range(n))
    sorted_idx = sorted(range(n), key=lambda i: (p_len + branches[i][0], branches[i][1]))
    chosen = [
        sorted_idx[0],
        sorted_idx[n // 3],
        sorted_idx[(2 * n) // 3],
        sorted_idx[-1],
    ]
    dedup = list(dict.fromkeys(chosen))
    for idx in sorted_idx:
        if len(dedup) >= n_pick:
            break
        if idx not in dedup:
            dedup.append(idx)
    return dedup[:n_pick]


@torch.inference_mode()
def run_startup_parity_check(
    model: Any,
    x_fs: Sequence[int],
    record: Mapping[str, Any],
    branches: Sequence[tuple[int, int, int, int]],
    *,
    window: int,
    pad_token_id: int,
    device: torch.device,
    parity_tol: float = 5e-2,
    q0_recon_tol: float = 0.15,
    q0_recon_mean_tol: float = 2e-2,
    max_packed_branch_tokens: int = 2560,
    fallback_batch_size: int = 8,
    vocab_chunk_size: int = 256,
    force_fallback: bool = False,
) -> tuple[str, float, float | None]:
    """Verify fast scorer against standalone full-sequence forward passes on 4 branches + gold pass.

    Checks per-offset branch log-probs, summed branch log-probs, gold log-probs, and (when
    ``record['q0_probs']`` is present) 4-shot prompt reconstruction parity ``|exp(gold) - q0|``.
    Automatically switches to ``chunked_kv_fallback`` (re-verifying parity) if packed tree
    attention diverges beyond ``parity_tol``.
    """
    y_star = [int(x) for x in record["target_ids"].tolist()]
    p_len = len(x_fs)
    pick_indices = _pick_parity_branch_indices(branches, p_len=p_len, n_pick=4)

    gold_ref = score_gold_standalone(
        model,
        x_fs,
        y_star,
        device=device,
        vocab_chunk_size=vocab_chunk_size,
    )

    q0_raw = record.get("q0_probs")
    q0_recon_diff: float | None = None
    if isinstance(q0_raw, torch.Tensor) and q0_raw.numel() == gold_ref.numel() and q0_raw.numel() > 0:
        gold_p = torch.exp(gold_ref)
        q0_f = q0_raw.float()
        abs_diffs = (gold_p - q0_f).abs()
        q0_recon_diff = float(abs_diffs.max().item())
        q0_recon_mean = float(abs_diffs.mean().item())
        worst_pos = int(abs_diffs.argmax().item())
        print(
            f"[probe:q0_recon] mean_abs_diff={q0_recon_mean:.6f} (tol={q0_recon_mean_tol}) "
            f"max_abs_diff={q0_recon_diff:.6f} (tol={q0_recon_tol}) "
            f"at pos={worst_pos}/{len(y_star)} "
            f"(gold_p={float(gold_p[worst_pos].item()):.4f} vs q0={float(q0_f[worst_pos].item()):.4f})",
            flush=True,
        )
        if (
            not math.isfinite(q0_recon_diff)
            or not math.isfinite(q0_recon_mean)
            or q0_recon_mean >= q0_recon_mean_tol
            or q0_recon_diff >= q0_recon_tol
        ):
            raise RuntimeError(
                f"4-shot prompt reconstruction parity failed: "
                f"mean |exp(gold_logp) - q0_probs| = {q0_recon_mean:.6f} (tol={q0_recon_mean_tol}), "
                f"max = {q0_recon_diff:.6f} (tol={q0_recon_tol}) at pos={worst_pos}/{len(y_star)}. "
                f"Verify exemplars and tokenizer decode."
            )

    ref_logps: list[torch.Tensor] = []
    picked_positions: list[int] = []
    for b_idx in pick_indices:
        t, _col_idx, alt_id, w_t = branches[b_idx]
        picked_positions.append(p_len + t)
        ref_logps.append(
            score_single_branch_standalone(
                model,
                x_fs,
                y_star,
                t=t,
                alt_id=alt_id,
                w_t=w_t,
                device=device,
                vocab_chunk_size=vocab_chunk_size,
            )
        )

    def _compute_parity_diffs(
        gold_logp: torch.Tensor,
        branch_alt_logp: torch.Tensor,
    ) -> tuple[float, float, float]:
        gold_err = (
            float((gold_logp - gold_ref).abs().max().item()) if gold_ref.numel() > 0 else 0.0
        )
        sum_errs: list[float] = []
        elem_errs: list[float] = []
        for b_idx, ref_lp in zip(pick_indices, ref_logps):
            w_t = branches[b_idx][3]
            cand = branch_alt_logp[b_idx, :w_t]
            sum_errs.append(abs(float(cand.sum().item()) - float(ref_lp.sum().item())))
            elem_errs.append(float((cand - ref_lp).abs().max().item()))
        # Python max() ignores NaN when a finite value comes first; check finiteness explicitly.
        if (
            not math.isfinite(gold_err)
            or any(not math.isfinite(v) for v in sum_errs)
            or any(not math.isfinite(v) for v in elem_errs)
        ):
            return float("nan"), float("nan"), gold_err
        max_sum_err = max(sum_errs) if sum_errs else 0.0
        max_elem_err = max(elem_errs) if elem_errs else 0.0
        return max(max_sum_err, max_elem_err, gold_err), max_sum_err, gold_err

    if not force_fallback:
        try:
            gold_logp, branch_alt_logp, _ = score_example_packed_tree(
                model=model,
                x_fs=x_fs,
                y_star=y_star,
                branches=branches,
                window=window,
                device=device,
                max_packed_branch_tokens=max_packed_branch_tokens,
                vocab_chunk_size=vocab_chunk_size,
            )
            max_diff, sum_diff, gold_diff = _compute_parity_diffs(gold_logp, branch_alt_logp)
            print(
                f"[probe:parity] packed_tree max_abs_diff={max_diff:.6f} "
                f"(sum_diff={sum_diff:.6f}, gold_diff={gold_diff:.6f}, tol={parity_tol}, "
                f"branch_pos={picked_positions}, q0_recon_diff={_fmt_opt_float(q0_recon_diff, '.6f')})",
                flush=True,
            )
            if math.isfinite(max_diff) and max_diff < parity_tol:
                return "packed_tree", max_diff, q0_recon_diff
            print(
                f"[probe:parity] WARNING: packed_tree max_abs_diff={max_diff:.6f} >= {parity_tol}; "
                f"switching to chunked_kv_fallback.",
                file=sys.stderr,
                flush=True,
            )
        except Exception as exc:
            print(
                f"[probe:parity] WARNING: packed_tree failed ({exc}); "
                f"switching to chunked_kv_fallback.",
                file=sys.stderr,
                flush=True,
            )

    gold_logp_fb, branch_alt_logp_fb, _ = score_example_chunked_kv_fallback(
        model=model,
        x_fs=x_fs,
        y_star=y_star,
        branches=branches,
        window=window,
        pad_token_id=pad_token_id,
        device=device,
        batch_size=fallback_batch_size,
        vocab_chunk_size=vocab_chunk_size,
    )
    fb_max_diff, fb_sum_diff, fb_gold_diff = _compute_parity_diffs(gold_logp_fb, branch_alt_logp_fb)
    print(
        f"[probe:parity] chunked_kv_fallback max_abs_diff={fb_max_diff:.6f} "
        f"(sum_diff={fb_sum_diff:.6f}, gold_diff={fb_gold_diff:.6f}, tol={parity_tol}, "
        f"branch_pos={picked_positions}, q0_recon_diff={_fmt_opt_float(q0_recon_diff, '.6f')})",
        flush=True,
    )
    if not math.isfinite(fb_max_diff) or fb_max_diff >= parity_tol:
        raise RuntimeError(
            f"chunked_kv_fallback parity check failed: max_abs_diff={fb_max_diff:.6f} >= {parity_tol}."
        )
    return "chunked_kv_fallback", fb_max_diff, q0_recon_diff


def _format_gamma_tag(gamma: float) -> str:
    if gamma < 0.0 or not math.isfinite(gamma):
        raise ValueError(f"gamma must be finite and >= 0.0, got {gamma!r}.")
    scaled = gamma * 100.0
    if 0.0 <= gamma < 10.0 and abs(scaled - round(scaled)) < 1e-6:
        return f"g{int(round(scaled)):03d}"
    return "g" + f"{gamma:.10g}".replace(".", "p").replace("-", "m")


def apply_suffix_rule(
    base_records: Sequence[Mapping[str, Any]],
    raw_deltas: Mapping[str, Any],
    *,
    rule: str,
    window_sub: int,
    gamma: float | None = None,
    log_lambda_clamp_max: float = DEFAULT_LOG_LAMBDA_CLAMP_MAX,
) -> list[dict[str, Any]]:
    """Apply either ``bayes`` or ``filter`` suffix rule on CPU to produce drop-in ``fs_blind`` records."""
    if rule not in ("bayes", "filter"):
        raise ValueError(f"Unsupported rule {rule!r}; expected 'bayes' or 'filter'.")
    if (
        isinstance(log_lambda_clamp_max, bool)
        or not math.isfinite(float(log_lambda_clamp_max))
        or float(log_lambda_clamp_max) > MAX_SAFE_LOG_LAMBDA_CLAMP
    ):
        raise ValueError(
            f"log_lambda_clamp_max must be finite and <= {MAX_SAFE_LOG_LAMBDA_CLAMP}, "
            f"got {log_lambda_clamp_max!r}."
        )
    if rule == "filter":
        if gamma is None or isinstance(gamma, bool) or not math.isfinite(float(gamma)) or float(gamma) < 0.0:
            raise ValueError(f"filter rule requires finite gamma >= 0.0, got {gamma!r}.")

    delta_logp = raw_deltas["delta_logp"]
    if delta_logp.ndim != 2:
        raise ValueError(f"Expected delta_logp 2D tensor [B, W], got shape {tuple(delta_logp.shape)}.")
    n_branches = int(delta_logp.shape[0])
    max_w = int(delta_logp.shape[1])
    if window_sub < 1 or window_sub > max_w:
        raise ValueError(f"window_sub={window_sub} must lie in [1, {max_w}].")

    for req_key in ("example_idx", "token_pos", "col_idx", "alt_token_id"):
        arr = raw_deltas[req_key]
        if arr.ndim != 1 or int(arr.shape[0]) != n_branches:
            raise ValueError(
                f"raw_deltas[{req_key!r}] shape {tuple(arr.shape)} does not match "
                f"delta_logp row count {n_branches}."
            )

    sub_deltas = delta_logp[:, :window_sub].to(dtype=torch.float64)
    if n_branches > 0 and not bool(torch.isfinite(sub_deltas).all().item()):
        raise ValueError("raw_deltas['delta_logp'] contains non-finite (NaN/Inf) entries.")

    ex_idx_arr = raw_deltas["example_idx"].tolist()
    tok_pos_arr = raw_deltas["token_pos"].tolist()
    col_idx_arr = raw_deltas["col_idx"].tolist()
    alt_id_arr = raw_deltas["alt_token_id"].tolist()

    if n_branches > 0:
        # delta_logp is zero-padded past W_t, so slicing [:window_sub] sums min(window_sub, W_t) terms.
        log_lambda_all = sub_deltas.sum(dim=-1)
        log_lambda_clamped = torch.clamp(log_lambda_all, max=float(log_lambda_clamp_max))
        lambda_all = torch.exp(log_lambda_clamped).tolist()
    else:
        lambda_all = []

    # Group evaluated branches by (example_idx -> token_pos -> list of (col_idx, alt_id, lambda_val)).
    by_example: dict[int, dict[int, list[tuple[int, int, float]]]] = {}
    seen_pos_col: set[tuple[int, int, int]] = set()
    seen_pos_aid: set[tuple[int, int, int]] = set()
    for b_idx in range(n_branches):
        ei = int(ex_idx_arr[b_idx])
        if ei < 0 or ei >= len(base_records):
            raise ValueError(
                f"raw_deltas branch {b_idx} references example_idx={ei}, "
                f"but base_records has only {len(base_records)} entries."
            )
        tp = int(tok_pos_arr[b_idx])
        ci = int(col_idx_arr[b_idx])
        aid = int(alt_id_arr[b_idx])
        if ci < 0:
            raise ValueError(f"raw_deltas branch {b_idx} has negative col_idx={ci}.")
        if (ei, tp, ci) in seen_pos_col:
            raise ValueError(f"Duplicate raw_deltas entry for (example={ei}, pos={tp}, col={ci}).")
        if (ei, tp, aid) in seen_pos_aid:
            raise ValueError(f"Duplicate raw_deltas entry for (example={ei}, pos={tp}, alt_id={aid}).")
        seen_pos_col.add((ei, tp, ci))
        seen_pos_aid.add((ei, tp, aid))
        by_example.setdefault(ei, {}).setdefault(tp, []).append((ci, aid, float(lambda_all[b_idx])))

    out_records: list[dict[str, Any]] = []
    for ei, rec in enumerate(base_records):
        src_blind = rec["fs_blind"]
        alt_ids = src_blind["alt_ids"]
        alt_scores = src_blind["alt_scores"]
        max_score = src_blind["max_score"]
        q0_probs = rec["q0_probs"]
        t_len = int(rec["target_ids"].numel())
        k_alt = int(alt_ids.shape[1])

        if (
            not bool(torch.isfinite(q0_probs).all().item())
            or not bool(torch.isfinite(alt_scores).all().item())
            or not bool(torch.isfinite(max_score).all().item())
        ):
            raise ValueError(f"Record {ei} contains non-finite q0_probs/alt_scores/max_score.")

        ex_map = by_example.get(ei, {})

        if rule == "bayes":
            new_q0_f64 = q0_probs.to(dtype=torch.float64).clone()
            # Preserve untouched rows (e.g. t == T - 1 or singletons); zero sub-threshold slots on evaluated rows only.
            new_alt_scores_f64 = alt_scores.to(dtype=torch.float64).clone()
            new_max_f64 = max_score.to(dtype=torch.float64).clone()

            for tp, entries in ex_map.items():
                if tp < 0 or tp >= t_len:
                    raise ValueError(f"Example {ei} branch token_pos={tp} out of range [0, {t_len - 1}].")
                p_y = max(0.0, float(q0_probs[tp].item()))
                p_alts: list[float] = []
                lams: list[float] = []
                cols: list[int] = []
                for ci, aid, lam in entries:
                    if ci >= k_alt:
                        raise ValueError(
                            f"Example {ei} pos={tp} col_idx={ci} out of bounds for k_alt={k_alt}."
                        )
                    cached_aid = int(alt_ids[tp, ci].item())
                    if cached_aid != aid:
                        raise ValueError(
                            f"Branch token mismatch at ex={ei}, pos={tp}, col={ci}: "
                            f"raw_deltas has alt_id={aid}, cache has {cached_aid}."
                        )
                    p_u = max(0.0, float(alt_scores[tp, ci].item()))
                    p_alts.append(p_u)
                    lams.append(lam)
                    cols.append(ci)

                r_t = max(0.0, 1.0 - p_y - sum(p_alts))
                unnorm_y = p_y * 1.0
                unnorm_alts = [p_u * lam_u for p_u, lam_u in zip(p_alts, lams)]
                z_t = unnorm_y + sum(unnorm_alts) + r_t

                if z_t > 0.0 and math.isfinite(z_t):
                    post_y = unnorm_y / z_t
                    post_alts = [u_val / z_t for u_val in unnorm_alts]
                else:
                    post_y = p_y
                    post_alts = [0.0 for _ in unnorm_alts]

                # Zero all un-evaluated sub-threshold slots on this evaluated row so they cannot re-enter.
                new_alt_scores_f64[tp].zero_()
                new_q0_f64[tp] = post_y
                max_post = post_y
                for ci, post_u in zip(cols, post_alts):
                    new_alt_scores_f64[tp, ci] = post_u
                    if post_u > max_post:
                        max_post = post_u
                new_max_f64[tp] = max_post

            new_q0 = new_q0_f64.clamp(0.0, 1.0).to(dtype=torch.float16)
            new_alt_scores = new_alt_scores_f64.clamp(0.0, 1.0).to(dtype=torch.float16)
            new_max_score = new_max_f64.clamp(0.0, 1.0).to(dtype=torch.float16)
        else:
            assert gamma is not None
            gamma_f = float(gamma)
            new_q0 = q0_probs.clone()
            new_alt_scores = alt_scores.clone()
            new_max_score = max_score.clone()

            for tp, entries in ex_map.items():
                if tp < 0 or tp >= t_len:
                    raise ValueError(f"Example {ei} branch token_pos={tp} out of range [0, {t_len - 1}].")
                for ci, aid, lam in entries:
                    if ci >= k_alt:
                        raise ValueError(
                            f"Example {ei} pos={tp} col_idx={ci} out of bounds for k_alt={k_alt}."
                        )
                    cached_aid = int(alt_ids[tp, ci].item())
                    if cached_aid != aid:
                        raise ValueError(
                            f"Branch token mismatch at ex={ei}, pos={tp}, col={ci}: "
                            f"raw_deltas has alt_id={aid}, cache has {cached_aid}."
                        )
                    if lam < gamma_f:
                        # Zero every column matching aid on row tp (handles duplicate alt_ids cleanly).
                        new_alt_scores[tp, alt_ids[tp] == aid] = 0.0

        assert torch.isfinite(new_q0).all(), f"Non-finite q0_probs in example {ei} ({rule})."
        assert torch.isfinite(new_alt_scores).all(), f"Non-finite alt_scores in example {ei} ({rule})."
        assert torch.isfinite(new_max_score).all(), f"Non-finite max_score in example {ei} ({rule})."

        # Strip un-smoothed fs_priv / fs_overlap keys so readers never mix posterior q0_probs with
        # stale prefix-only fs_overlap / fs_priv alternatives.
        new_rec = {
            k: v
            for k, v in rec.items()
            if k not in ("fs_priv", "fs_overlap", "fs_blind", "q0_probs")
        }
        new_rec["q0_probs"] = new_q0
        new_rec["fs_blind"] = {
            **src_blind,
            "alt_ids": alt_ids.clone(),
            "alt_scores": new_alt_scores,
            "max_score": new_max_score,
        }
        out_records.append(new_rec)

    return out_records


def _default_sweep_specs(max_window: int) -> list[dict[str, Any]]:
    """Build standard variant sweep specs: ``bayes_w4``, ``bayes_w8``, ``filter_w8_g010``, ``filter_w8_g025``."""
    specs: list[dict[str, Any]] = []
    if max_window >= 4:
        specs.append({"name": "bayes_w4", "rule": "bayes", "window_sub": 4, "gamma": None})
    if max_window >= 8:
        specs.append({"name": "bayes_w8", "rule": "bayes", "window_sub": 8, "gamma": None})
        specs.append({"name": "filter_w8_g010", "rule": "filter", "window_sub": 8, "gamma": 0.10})
        specs.append({"name": "filter_w8_g025", "rule": "filter", "window_sub": 8, "gamma": 0.25})
    else:
        if max_window != 4:
            specs.append(
                {
                    "name": f"bayes_w{max_window}",
                    "rule": "bayes",
                    "window_sub": max_window,
                    "gamma": None,
                }
            )
        specs.append(
            {
                "name": f"filter_w{max_window}_g010",
                "rule": "filter",
                "window_sub": max_window,
                "gamma": 0.10,
            }
        )
        specs.append(
            {
                "name": f"filter_w{max_window}_g025",
                "rule": "filter",
                "window_sub": max_window,
                "gamma": 0.25,
            }
        )
    return specs


def evaluate_variant_metrics(
    records: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    tau_abs: float,
    tau_rel: float,
    k_max: int,
    force_singleton_ids: Sequence[int] | None,
    top_pairs: int = 15,
    _shared_cache: tuple[dict[int, str], dict[int, int]] | None = None,
) -> dict[str, Any]:
    """Compute gate calibration metrics (``tau_y=0.0, 0.05``) + token category breakdown."""
    if not records:
        return {
            "total_tokens": 0,
            "singleton_frac": 0.0,
            "mean_set_size": 0.0,
            "gold_dom_open_ty000": 0.0,
            "gold_dom_open_ty005": 0.0,
            "singleton_frac_ty005": 0.0,
            "support_gated_ty005": 0.0,
            "number_nonsing_rate": 0.0,
            "num_to_num_rate": 0.0,
            "math_op_nonsing_rate": 0.0,
            "discourse_func_nonsing_rate": 0.0,
            "prose_word_nonsing_rate": 0.0,
            "top_pairs": [],
        }

    grid = sweep_gate_grid(
        records,
        set_source="fs_blind",
        tau_abs=tau_abs,
        tau_rel=tau_rel,
        k_max=k_max,
        tau_y_values=(0.0, 0.05),
        alpha_y_values=(0.0,),
        force_singleton_ids=force_singleton_ids,
    )
    by_ty = {round(float(r["tau_y"]), 4): r for r in grid}
    row_000 = by_ty[0.0]
    row_005 = by_ty[0.05]

    cat = analyze_cache_source(
        records,
        tokenizer=tokenizer,
        set_source="fs_blind",
        tau_abs=tau_abs,
        tau_rel=tau_rel,
        k_max=k_max,
        top_pairs=top_pairs,
        force_singleton_ids=force_singleton_ids,
        _shared_cache=_shared_cache,
    )
    by_y = cat["by_y_category"]
    return {
        "total_tokens": int(row_000["total_tokens"]),
        "singleton_frac": float(row_000["singleton_frac"]),
        "mean_set_size": float(row_000["mean_set_size"]),
        "gold_dom_open_ty000": float(row_000["gold_dominated_open_frac"]),
        "gold_dom_open_ty005": float(row_005["gold_dominated_open_frac"]),
        "singleton_frac_ty005": float(row_005["singleton_frac"]),
        "support_gated_ty005": float(row_005["support_gated_frac"]),
        "number_nonsing_rate": float(by_y["number"]["non_singleton_rate"]),
        "num_to_num_rate": float(cat["number_to_number_per_num_token"]),
        "math_op_nonsing_rate": float(by_y["math_op"]["non_singleton_rate"]),
        "discourse_func_nonsing_rate": float(by_y["discourse_func"]["non_singleton_rate"]),
        "prose_word_nonsing_rate": float(by_y["prose_word"]["non_singleton_rate"]),
        "top_pairs": cat["top_pairs"],
    }


def format_probe_comparison_markdown(
    *,
    model_tag: str,
    n_examples: int,
    window: int,
    tau_abs: float,
    tau_rel: float,
    k_max: int,
    variant_metrics: Mapping[str, Mapping[str, Any]],
    raw_meta: Mapping[str, Any] | None = None,
    eos_forced: bool = True,
) -> str:
    """Render compact comparison table and top-15 substitutions across suffix probe variants."""
    lines = [
        f"# Suffix Compatibility Probe: {model_tag}",
        "",
        (
            f"- Examples: `{n_examples}` | Window: `W={window}` | "
            f"`tau_abs={tau_abs}`, `tau_rel={tau_rel}`, `k_max={k_max}`"
        ),
    ]
    if raw_meta:
        lines.append(
            f"- Scorer: `{raw_meta.get('scorer_mode', 'unknown')}` | "
            f"Branches: `{int(raw_meta.get('num_branches', 0)):,}` | "
            f"Parity `max_abs_diff={_fmt_opt_float(raw_meta.get('parity_max_abs_diff'))}` | "
            f"`q0` recon diff=`{_fmt_opt_float(raw_meta.get('q0_recon_max_abs_diff'))}`"
        )
    eos_note = "EOS forced singleton" if eos_forced else "no forced singletons"
    lines.extend(
        [
            "",
            f"## Variant Comparison (`fs_blind`, {eos_note})",
            "",
            (
                "| Variant | Sing % | Mean |S| | GoldDom (ty=0) | GoldDom (ty=.05) | "
                "Num NS % | Num->Num % | Op NS % | Disc NS % | Prose NS % |"
            ),
            "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for name, m in variant_metrics.items():
        lines.append(
            f"| `{name}` | "
            f"{100.0 * m['singleton_frac']:.2f}% | "
            f"{m['mean_set_size']:.3f} | "
            f"{100.0 * m['gold_dom_open_ty000']:.2f}% | "
            f"{100.0 * m['gold_dom_open_ty005']:.2f}% | "
            f"{100.0 * m['number_nonsing_rate']:.2f}% | "
            f"{100.0 * m['num_to_num_rate']:.2f}% | "
            f"{100.0 * m['math_op_nonsing_rate']:.2f}% | "
            f"{100.0 * m['discourse_func_nonsing_rate']:.2f}% | "
            f"{100.0 * m['prose_word_nonsing_rate']:.2f}% |"
        )

    for name, m in variant_metrics.items():
        pairs = m.get("top_pairs") or []
        if not pairs:
            continue
        lines.extend(
            [
                "",
                f"### Top-{len(pairs)} Substitutions: `{name}`",
                "",
                "| Rank | y_star (cat) | admitted alt (cat) | Count | Share of Alts |",
                "| ---: | --- | --- | ---: | ---: |",
            ]
        )
        for rank, pair in enumerate(pairs, start=1):
            y_str = repr(pair["y_star"]).replace("|", "\\|")
            a_str = repr(pair["alt"]).replace("|", "\\|")
            lines.append(
                f"| {rank} | `{y_str}` ({pair['y_cat']}) | `{a_str}` ({pair['alt_cat']}) | "
                f"{pair['count']:,} | {100.0 * pair['share_of_alts']:.2f}% |"
            )

    return "\n".join(lines) + "\n"


def _compute_mean_q0(records: Sequence[Mapping[str, Any]]) -> float:
    total_toks = 0
    total_sum = 0.0
    for rec in records:
        q0 = rec.get("q0_probs")
        if isinstance(q0, torch.Tensor) and q0.numel() > 0:
            total_toks += int(q0.numel())
            total_sum += float(q0.to(dtype=torch.float64).sum().item())
    return total_sum / float(total_toks) if total_toks > 0 else 0.0


def run_cpu_sweep_and_save(
    *,
    base_records: Sequence[Mapping[str, Any]],
    base_meta: Mapping[str, Any],
    raw_deltas: Mapping[str, Any],
    tokenizer: Any,
    output_dir: Path,
    model_tag: str,
    tau_abs: float,
    tau_rel: float,
    k_max: int,
    force_singleton_ids: Sequence[int] | None,
    top_pairs: int = 15,
    sweep_specs: Sequence[Mapping[str, Any]] | None = None,
    save_variant_caches: bool = True,
    markdown_out: Path | None = None,
    json_out: Path | None = None,
) -> tuple[dict[str, dict[str, Any]], str]:
    """Run CPU post-processing sweep over ``raw_deltas``, emit drop-in ``.pt`` files and report."""
    output_dir.mkdir(parents=True, exist_ok=True)
    n_examples = len(base_records)
    raw_meta = raw_deltas.get("metadata", {})
    max_window = int(raw_deltas["delta_logp"].shape[1])
    specs = list(sweep_specs) if sweep_specs is not None else _default_sweep_specs(max_window)

    shared_cat_cache: tuple[dict[int, str], dict[int, int]] = ({}, {})
    variant_metrics: dict[str, dict[str, Any]] = {}

    variant_metrics["prefix_base"] = evaluate_variant_metrics(
        base_records,
        tokenizer=tokenizer,
        tau_abs=tau_abs,
        tau_rel=tau_rel,
        k_max=k_max,
        force_singleton_ids=force_singleton_ids,
        top_pairs=top_pairs,
        _shared_cache=shared_cat_cache,
    )

    for spec in specs:
        v_name = str(spec["name"])
        rule = str(spec["rule"])
        w_sub = int(spec["window_sub"])
        gamma = spec.get("gamma")

        v_records = apply_suffix_rule(
            base_records,
            raw_deltas,
            rule=rule,
            window_sub=w_sub,
            gamma=gamma,
        )
        if save_variant_caches:
            out_pt = output_dir / f"sets_{model_tag}_n{n_examples}_{v_name}.pt"
            v_payload = {
                "metadata": {
                    **dict(base_meta),
                    "n_examples_saved": n_examples,
                    "mean_q0": _compute_mean_q0(v_records),
                    "probe_variant": v_name,
                    "suffix_rule": rule,
                    "suffix_window": w_sub,
                    "suffix_gamma": gamma,
                    "suffix_tau_abs": float(tau_abs),
                    "suffix_tau_rel": float(tau_rel),
                    "suffix_k_max": int(k_max),
                    "available_sources": ["fs_blind"],
                },
                "records": v_records,
            }
            _atomic_torch_save(v_payload, out_pt)
            print(f"[probe:cpu] Wrote drop-in cache {out_pt}", flush=True)

        variant_metrics[v_name] = evaluate_variant_metrics(
            v_records,
            tokenizer=tokenizer,
            tau_abs=tau_abs,
            tau_rel=tau_rel,
            k_max=k_max,
            force_singleton_ids=force_singleton_ids,
            top_pairs=top_pairs,
            _shared_cache=shared_cat_cache,
        )
        del v_records

    md = format_probe_comparison_markdown(
        model_tag=model_tag,
        n_examples=n_examples,
        window=max_window,
        tau_abs=tau_abs,
        tau_rel=tau_rel,
        k_max=k_max,
        variant_metrics=variant_metrics,
        raw_meta=raw_meta,
        eos_forced=bool(force_singleton_ids),
    )
    print(md, flush=True)

    json_raw_meta = {
        k: (_json_safe_float(v) if isinstance(v, float) else v)
        for k, v in dict(raw_meta).items()
    }
    md_path = markdown_out or (output_dir / f"suffix_probe_{model_tag}_n{n_examples}.md")
    js_path = json_out or (output_dir / f"suffix_probe_{model_tag}_n{n_examples}.json")
    _atomic_write_text(md_path, md)
    _atomic_write_text(
        js_path,
        json.dumps(
            {
                "model_tag": model_tag,
                "n_examples": n_examples,
                "window": max_window,
                "tau_abs": float(tau_abs),
                "tau_rel": float(tau_rel),
                "k_max": int(k_max),
                "raw_metadata": json_raw_meta,
                "variants": variant_metrics,
            },
            indent=2,
            allow_nan=False,
        ),
    )
    return variant_metrics, md


def _parse_sweep_specs(raw_specs: Sequence[str] | None, max_window: int) -> list[dict[str, Any]]:
    if max_window < 1:
        raise ValueError(f"max_window must be >= 1, got {max_window}.")
    if not raw_specs:
        return _default_sweep_specs(max_window)
    parsed: list[dict[str, Any]] = []
    seen_names: set[str] = set()
    for item in raw_specs:
        token = item.strip()
        if not token:
            continue
        if token.startswith("bayes:"):
            w_sub = int(token.split(":", 1)[1])
            if w_sub < 1 or w_sub > max_window:
                raise ValueError(
                    f"sweep_spec {token!r} has W={w_sub} outside valid range [1, {max_window}]."
                )
            name = f"bayes_w{w_sub}"
            spec: dict[str, Any] = {
                "name": name,
                "rule": "bayes",
                "window_sub": w_sub,
                "gamma": None,
            }
        elif token.startswith("filter:"):
            parts = token.split(":")
            if len(parts) != 3:
                raise ValueError(f"Expected filter:<W_sub>:<gamma>, got {token!r}.")
            w_sub = int(parts[1])
            gamma = float(parts[2])
            if w_sub < 1 or w_sub > max_window:
                raise ValueError(
                    f"sweep_spec {token!r} has W={w_sub} outside valid range [1, {max_window}]."
                )
            if not math.isfinite(gamma) or gamma < 0.0:
                raise ValueError(f"sweep_spec {token!r} requires finite gamma >= 0.0, got {gamma!r}.")
            name = f"filter_w{w_sub}_{_format_gamma_tag(gamma)}"
            spec = {
                "name": name,
                "rule": "filter",
                "window_sub": w_sub,
                "gamma": gamma,
            }
        else:
            raise ValueError(
                f"Unsupported --sweep_spec entry {token!r}; use 'bayes:<W>' or 'filter:<W>:<gamma>'."
            )
        if name in seen_names:
            raise ValueError(f"Duplicate --sweep_spec variant name {name!r}.")
        seen_names.add(name)
        parsed.append(spec)

    if not parsed:
        return _default_sweep_specs(max_window)
    return parsed


def _resolve_baseline_path(
    *,
    raw_path: Path,
    raw_meta: Mapping[str, Any],
    cli_baseline_slice: str | None,
    cli_cache_path: str | None,
) -> Path:
    """Resolve baseline slice path robustly across CWD changes and explicit CLI overrides."""
    if cli_baseline_slice:
        p = Path(cli_baseline_slice)
        if not p.is_file():
            raise FileNotFoundError(f"--baseline_slice not found: {p}")
        return p
    if cli_cache_path:
        p = Path(cli_cache_path)
        if not p.is_file():
            raise FileNotFoundError(f"--cache_path not found: {p}")
        return p

    candidates: list[Path] = []
    stored_base = raw_meta.get("baseline_slice_path")
    if stored_base:
        p_stored = Path(str(stored_base))
        candidates.append(p_stored)
        candidates.append(raw_path.parent / p_stored.name)

    model_tag = raw_meta.get("model_tag")
    num_ex = raw_meta.get("num_examples")
    if model_tag and num_ex:
        candidates.append(raw_path.parent / f"sets_{model_tag}_n{int(num_ex)}_prefix_base.pt")

    stored_src = raw_meta.get("source_cache_path")
    if stored_src:
        p_src = Path(str(stored_src))
        candidates.append(p_src)
        candidates.append(raw_path.parent / p_src.name)

    for cand in candidates:
        if cand.is_file():
            return cand

    raise FileNotFoundError(
        "Could not locate baseline slice .pt file; pass --baseline_slice or --cache_path explicitly."
    )


def _validate_cache_capacity(records: Sequence[Mapping[str, Any]], *, k_max: int) -> None:
    if k_max < 1:
        raise ValueError(f"k_max must be >= 1, got {k_max}.")
    if not records:
        raise ValueError("Cache contains 0 records; cannot run suffix probe.")
    first_blind = records[0].get("fs_blind")
    if not isinstance(first_blind, Mapping) or "alt_ids" not in first_blind:
        raise ValueError("Record 0 is missing required 'fs_blind' candidate dict.")
    cached_k_alt = int(first_blind["alt_ids"].shape[1])
    if k_max > cached_k_alt + 1:
        raise ValueError(
            f"Requested k_max={k_max} exceeds cached candidate capacity "
            f"k_alt + 1 = {cached_k_alt + 1} (cached k_alt={cached_k_alt})."
        )


def _load_exemplars_from_metadata(meta: Mapping[str, Any]) -> list[dict[str, str]]:
    n_exemplars = int(meta.get("n_exemplars", 4))
    if n_exemplars == 0:
        return []
    raw_indices = meta.get("exemplar_indices")
    indices: list[int] | None = None
    if (
        isinstance(raw_indices, Sequence)
        and not isinstance(raw_indices, (str, bytes))
        and raw_indices
        and all(x is not None for x in raw_indices)
    ):
        indices = [int(x) for x in raw_indices]
    return load_math_exemplars(n_exemplars=n_exemplars, indices=indices)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Zero-heuristic Bayesian suffix-compatibility diagnostic probe."
    )
    parser.add_argument(
        "--cache_path",
        type=str,
        default=None,
        help="Input .pt cache from scripts/cache_sets.py (required unless --from_raw_deltas is set).",
    )
    parser.add_argument(
        "--model",
        type=str,
        default=None,
        help="HF model ID/path (defaults to metadata['model_id'] in cache).",
    )
    parser.add_argument("--num_examples", type=int, default=500)
    parser.add_argument("--window", type=int, default=8)
    parser.add_argument(
        "--tau_abs",
        type=float,
        default=None,
        help="Absolute candidate threshold (default: 0.05 in GPU mode, or raw_deltas metadata in CPU mode).",
    )
    parser.add_argument(
        "--tau_rel",
        type=float,
        default=None,
        help="Relative candidate threshold (default: 0.25 in GPU mode, or raw_deltas metadata in CPU mode).",
    )
    parser.add_argument(
        "--k_max",
        type=int,
        default=None,
        help="Maximum set size |S_t| (default: 8 in GPU mode, or raw_deltas metadata in CPU mode).",
    )
    parser.add_argument("--output_dir", type=str, default="results/suffix_probe")
    parser.add_argument(
        "--from_raw_deltas",
        type=str,
        default=None,
        help="Pure-CPU sweep mode: load existing raw_suffix_deltas_*.pt instead of running GPU scoring.",
    )
    parser.add_argument(
        "--baseline_slice",
        type=str,
        default=None,
        help="Optional baseline slice .pt for --from_raw_deltas (auto-inferred if omitted).",
    )
    parser.add_argument(
        "--sweep_spec",
        action="append",
        default=None,
        help="Optional custom sweep rule(s): 'bayes:<W>' or 'filter:<W>:<gamma>' (repeatable).",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=list(DTYPE_CHOICES),
    )
    parser.add_argument("--max_packed_branch_tokens", type=int, default=2560)
    parser.add_argument("--fallback_batch_size", type=int, default=8)
    parser.add_argument("--vocab_chunk_size", type=int, default=256)
    parser.add_argument("--parity_tol", type=float, default=5e-2)
    parser.add_argument("--q0_recon_tol", type=float, default=0.15)
    parser.add_argument("--q0_recon_mean_tol", type=float, default=2e-2)
    parser.add_argument("--force_fallback", action="store_true")
    parser.add_argument("--top_pairs", type=int, default=15)
    parser.add_argument("--log_every", type=int, default=25)
    parser.add_argument("--markdown_out", type=str, default=None)
    parser.add_argument("--json_out", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Pure-CPU post-processing sweep mode.
    if args.from_raw_deltas:
        raw_path = Path(args.from_raw_deltas)
        print(f"[probe:cpu] Loading raw deltas from {raw_path} ...", flush=True)
        raw_deltas = torch.load(raw_path, map_location="cpu", weights_only=False)
        raw_meta = raw_deltas.get("metadata", {})

        baseline_path = _resolve_baseline_path(
            raw_path=raw_path,
            raw_meta=raw_meta,
            cli_baseline_slice=args.baseline_slice,
            cli_cache_path=args.cache_path,
        )
        print(f"[probe:cpu] Loading baseline slice from {baseline_path} ...", flush=True)
        base_payload = torch.load(baseline_path, map_location="cpu", weights_only=False)
        base_meta = base_payload.get("metadata", {})
        all_base_records = base_payload["records"]
        n_expected = int(raw_meta.get("num_examples", len(all_base_records)))
        if len(all_base_records) < n_expected:
            raise ValueError(
                f"Baseline slice {baseline_path} has only {len(all_base_records)} records, "
                f"fewer than raw_deltas metadata num_examples={n_expected}."
            )
        base_records = all_base_records[:n_expected]

        raw_tau_abs = float(raw_meta.get("tau_abs", DEFAULT_TAU_ABS))
        raw_tau_rel = float(raw_meta.get("tau_rel", DEFAULT_TAU_REL))
        raw_k_max = int(raw_meta.get("k_max", DEFAULT_K_MAX))

        tau_abs = raw_tau_abs if args.tau_abs is None else float(args.tau_abs)
        tau_rel = raw_tau_rel if args.tau_rel is None else float(args.tau_rel)
        k_max = raw_k_max if args.k_max is None else int(args.k_max)

        if not math.isfinite(tau_abs) or tau_abs < 0.0:
            raise ValueError(f"--tau_abs must be finite and >= 0.0, got {tau_abs!r}.")
        if not math.isfinite(tau_rel) or tau_rel < 0.0:
            raise ValueError(f"--tau_rel must be finite and >= 0.0, got {tau_rel!r}.")

        # Reject looser overrides than the GPU collection thresholds (those candidates have no deltas).
        if tau_abs < raw_tau_abs - 1e-12:
            raise ValueError(
                f"--tau_abs={tau_abs} is looser than raw_deltas collection tau_abs={raw_tau_abs}; "
                f"re-run GPU scoring to evaluate lower-probability alternatives."
            )
        if tau_rel < raw_tau_rel - 1e-12:
            raise ValueError(
                f"--tau_rel={tau_rel} is looser than raw_deltas collection tau_rel={raw_tau_rel}; "
                f"re-run GPU scoring to evaluate lower-probability alternatives."
            )
        if k_max > raw_k_max:
            raise ValueError(
                f"--k_max={k_max} exceeds raw_deltas collection k_max={raw_k_max}; "
                f"re-run GPU scoring to evaluate larger candidate sets."
            )

        _validate_cache_capacity(base_records, k_max=k_max)
        max_w = int(raw_deltas["delta_logp"].shape[1])
        sweep_specs = _parse_sweep_specs(args.sweep_spec, max_w)

        model_id = args.model or raw_meta.get("model_id") or base_meta.get("model_id")
        if not model_id:
            raise ValueError("Could not determine model_id; pass --model explicitly.")
        model_tag = str(raw_meta.get("model_tag") or _model_tag_from_id(model_id))
        tokenizer = AutoTokenizer.from_pretrained(model_id)
        forced_ids = _resolve_force_singleton_ids(base_meta, tokenizer=tokenizer)

        run_cpu_sweep_and_save(
            base_records=base_records,
            base_meta=base_meta,
            raw_deltas=raw_deltas,
            tokenizer=tokenizer,
            output_dir=output_dir,
            model_tag=model_tag,
            tau_abs=tau_abs,
            tau_rel=tau_rel,
            k_max=k_max,
            force_singleton_ids=forced_ids,
            top_pairs=args.top_pairs,
            sweep_specs=sweep_specs,
            markdown_out=Path(args.markdown_out) if args.markdown_out else None,
            json_out=Path(args.json_out) if args.json_out else None,
        )
        return

    # Full GPU scoring + automatic CPU post-processing mode.
    if not args.cache_path:
        raise ValueError("--cache_path is required unless --from_raw_deltas is specified.")
    if args.num_examples < 1:
        raise ValueError(f"--num_examples must be >= 1, got {args.num_examples}.")
    if args.window < 1:
        raise ValueError(f"--window must be >= 1, got {args.window}.")

    tau_abs = DEFAULT_TAU_ABS if args.tau_abs is None else float(args.tau_abs)
    tau_rel = DEFAULT_TAU_REL if args.tau_rel is None else float(args.tau_rel)
    k_max = DEFAULT_K_MAX if args.k_max is None else int(args.k_max)
    if not math.isfinite(tau_abs) or tau_abs < 0.0:
        raise ValueError(f"--tau_abs must be finite and >= 0.0, got {tau_abs!r}.")
    if not math.isfinite(tau_rel) or tau_rel < 0.0:
        raise ValueError(f"--tau_rel must be finite and >= 0.0, got {tau_rel!r}.")

    # Validate sweep specs up-front BEFORE loading the GPU model.
    sweep_specs = _parse_sweep_specs(args.sweep_spec, int(args.window))

    cache_path = Path(args.cache_path)
    print(f"[probe] Loading cache {cache_path} ...", flush=True)
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    cache_meta = payload.get("metadata", {})
    all_records = payload["records"]
    if not all_records:
        raise ValueError(f"Cache {cache_path} contains 0 records.")
    n_examples = min(int(args.num_examples), len(all_records))
    base_records = all_records[:n_examples]
    del all_records, payload

    _validate_cache_capacity(base_records, k_max=k_max)

    model_id = args.model or cache_meta.get("model_id")
    if not model_id:
        raise ValueError("Model ID not found in cache metadata; pass --model explicitly.")
    model_tag = _model_tag_from_id(model_id)

    # 1. Write unmodified N-record baseline slice atomically.
    baseline_slice_path = output_dir / f"sets_{model_tag}_n{n_examples}_prefix_base.pt"
    baseline_payload = {
        "metadata": {
            **dict(cache_meta),
            "model_id": model_id,
            "n_examples_saved": n_examples,
            "mean_q0": _compute_mean_q0(base_records),
            "sliced_from": str(cache_path),
            "probe_variant": "prefix_base",
        },
        "records": base_records,
    }
    _atomic_torch_save(baseline_payload, baseline_slice_path)
    print(
        f"[probe] Saved unmodified {n_examples}-example baseline slice to {baseline_slice_path}",
        flush=True,
    )

    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    print(
        f"[probe] Loading tokenizer & model={model_id} on {device} ({dtype}, attn=sdpa) ...",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    if tokenizer.pad_token_id is None:
        raise ValueError("Tokenizer must define pad_token_id or eos_token_id.")
    pad_token_id = int(tokenizer.pad_token_id)

    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        torch_dtype=dtype,
        attn_implementation="sdpa",
    )
    model.to(device)
    model.eval()

    forced_ids = _resolve_force_singleton_ids(cache_meta, tokenizer=tokenizer)
    exemplars = _load_exemplars_from_metadata(cache_meta)
    fs_prefix_str = build_few_shot_prefix(exemplars)

    # Pre-collect branches and reconstruct 4-shot blind prompts for all N examples.
    example_x_fs: list[list[int]] = []
    example_branches: list[list[tuple[int, int, int, int]]] = []
    for rec in base_records:
        x_fs = reconstruct_fs_prompt_ids(
            rec["prompt_zs_ids"].tolist(),
            fs_prefix_str=fs_prefix_str,
            tokenizer=tokenizer,
        )
        branches = collect_example_branches(
            rec,
            window=args.window,
            tau_abs=tau_abs,
            tau_rel=tau_rel,
            k_max=k_max,
            force_singleton_ids=forced_ids,
        )
        example_x_fs.append(x_fs)
        example_branches.append(branches)

    total_branches = sum(len(b) for b in example_branches)
    print(
        f"[probe] Collected {total_branches:,} active non-singleton branches across "
        f"{n_examples} examples (W={args.window}, tau_abs={tau_abs}, "
        f"tau_rel={tau_rel}, k_max={k_max})",
        flush=True,
    )

    # 2. Mandatory startup parity self-test (preferring an example crossing sliding_window / pos > 1024).
    _, sw_val = _has_hybrid_sliding_window(model)
    parity_ex_idx = _select_parity_example_idx(
        example_x_fs,
        example_branches,
        sliding_window=sw_val,
    )
    scorer_mode = "chunked_kv_fallback" if args.force_fallback else "packed_tree"
    parity_diff = 0.0
    q0_recon_diff: float | None = None
    if parity_ex_idx is not None:
        scorer_mode, parity_diff, q0_recon_diff = run_startup_parity_check(
            model=model,
            x_fs=example_x_fs[parity_ex_idx],
            record=base_records[parity_ex_idx],
            branches=example_branches[parity_ex_idx],
            window=args.window,
            pad_token_id=pad_token_id,
            device=device,
            parity_tol=args.parity_tol,
            q0_recon_tol=args.q0_recon_tol,
            q0_recon_mean_tol=args.q0_recon_mean_tol,
            max_packed_branch_tokens=args.max_packed_branch_tokens,
            fallback_batch_size=args.fallback_batch_size,
            vocab_chunk_size=args.vocab_chunk_size,
            force_fallback=args.force_fallback,
        )

    # 3. Score all N examples and collect raw per-offset deltas.
    ex_idx_chunks: list[torch.Tensor] = []
    tok_pos_chunks: list[torch.Tensor] = []
    col_idx_chunks: list[torch.Tensor] = []
    alt_id_chunks: list[torch.Tensor] = []
    suf_len_chunks: list[torch.Tensor] = []
    delta_chunks: list[torch.Tensor] = []

    t0 = time.time()
    scored_branches = 0
    for ei, (rec, x_fs, branches) in enumerate(zip(base_records, example_x_fs, example_branches)):
        if branches:
            y_star = [int(x) for x in rec["target_ids"].tolist()]
            if scorer_mode == "packed_tree":
                _, _, delta_f32 = score_example_packed_tree(
                    model=model,
                    x_fs=x_fs,
                    y_star=y_star,
                    branches=branches,
                    window=args.window,
                    device=device,
                    max_packed_branch_tokens=args.max_packed_branch_tokens,
                    vocab_chunk_size=args.vocab_chunk_size,
                )
            else:
                _, _, delta_f32 = score_example_chunked_kv_fallback(
                    model=model,
                    x_fs=x_fs,
                    y_star=y_star,
                    branches=branches,
                    window=args.window,
                    pad_token_id=pad_token_id,
                    device=device,
                    batch_size=args.fallback_batch_size,
                    vocab_chunk_size=args.vocab_chunk_size,
                )

            assert torch.isfinite(delta_f32).all(), f"Non-finite delta_logp on example {ei}."
            delta_f16 = delta_f32.clamp(-65500.0, 65500.0).to(dtype=torch.float16)

            n_b = len(branches)
            ex_idx_chunks.append(torch.full((n_b,), ei, dtype=torch.int32))
            tok_pos_chunks.append(torch.tensor([b[0] for b in branches], dtype=torch.int32))
            col_idx_chunks.append(torch.tensor([b[1] for b in branches], dtype=torch.int16))
            alt_id_chunks.append(torch.tensor([b[2] for b in branches], dtype=torch.int32))
            suf_len_chunks.append(torch.tensor([b[3] for b in branches], dtype=torch.int16))
            delta_chunks.append(delta_f16)
            scored_branches += n_b

        if args.log_every > 0 and ((ei + 1) % args.log_every == 0 or (ei + 1) == n_examples):
            elapsed = time.time() - t0
            rate = (ei + 1) / max(elapsed, 1e-6)
            print(
                f"[probe:{scorer_mode}] {ei + 1}/{n_examples} examples "
                f"({rate:.2f} ex/s, branches={scored_branches:,}/{total_branches:,})",
                flush=True,
            )

    if delta_chunks:
        raw_ex_idx = torch.cat(ex_idx_chunks, dim=0)
        raw_tok_pos = torch.cat(tok_pos_chunks, dim=0)
        raw_col_idx = torch.cat(col_idx_chunks, dim=0)
        raw_alt_id = torch.cat(alt_id_chunks, dim=0)
        raw_suf_len = torch.cat(suf_len_chunks, dim=0)
        raw_delta_logp = torch.cat(delta_chunks, dim=0)
    else:
        raw_ex_idx = torch.empty((0,), dtype=torch.int32)
        raw_tok_pos = torch.empty((0,), dtype=torch.int32)
        raw_col_idx = torch.empty((0,), dtype=torch.int16)
        raw_alt_id = torch.empty((0,), dtype=torch.int32)
        raw_suf_len = torch.empty((0,), dtype=torch.int16)
        raw_delta_logp = torch.empty((0, args.window), dtype=torch.float16)

    raw_deltas_path = output_dir / f"raw_suffix_deltas_{model_tag}_n{n_examples}_w{args.window}.pt"
    raw_deltas_payload = {
        "metadata": {
            "model_id": model_id,
            "model_tag": model_tag,
            "source_cache_path": str(cache_path),
            "baseline_slice_path": str(baseline_slice_path),
            "num_examples": n_examples,
            "window": int(args.window),
            "tau_abs": float(tau_abs),
            "tau_rel": float(tau_rel),
            "k_max": int(k_max),
            "force_singleton_ids": forced_ids,
            "scorer_mode": scorer_mode,
            "parity_max_abs_diff": _json_safe_float(parity_diff),
            "q0_recon_max_abs_diff": _json_safe_float(q0_recon_diff),
            "num_branches": int(raw_delta_logp.shape[0]),
        },
        "example_idx": raw_ex_idx,
        "token_pos": raw_tok_pos,
        "col_idx": raw_col_idx,
        "alt_token_id": raw_alt_id,
        "suffix_len": raw_suf_len,
        "delta_logp": raw_delta_logp,
    }
    _atomic_torch_save(raw_deltas_payload, raw_deltas_path)
    print(f"[probe] Saved raw suffix deltas to {raw_deltas_path}", flush=True)

    # Release GPU model memory before CPU sweep & report generation.
    del model
    if device.type == "cuda":
        torch.cuda.empty_cache()

    run_cpu_sweep_and_save(
        base_records=base_records,
        base_meta=baseline_payload["metadata"],
        raw_deltas=raw_deltas_payload,
        tokenizer=tokenizer,
        output_dir=output_dir,
        model_tag=model_tag,
        tau_abs=tau_abs,
        tau_rel=tau_rel,
        k_max=k_max,
        force_singleton_ids=forced_ids,
        top_pairs=args.top_pairs,
        sweep_specs=sweep_specs,
        markdown_out=Path(args.markdown_out) if args.markdown_out else None,
        json_out=Path(args.json_out) if args.json_out else None,
    )


if __name__ == "__main__":
    main()
