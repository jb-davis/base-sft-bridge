"""Offline candidate token set cacher for Token Set-NLL (blind, privileged, overlap)."""

from __future__ import annotations

import argparse
import copy
import os
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer, DynamicCache

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import extract_last_boxed, load_math_exemplars, load_numinamath_train
from src.formatting import (
    build_few_shot_prefix,
    build_privileged_prefix,
    format_privileged_prompt_suffix,
    format_prompt_suffix,
    format_zero_shot_prompt,
    tokenize_pair,
)
from src.sets import materialize_token_sets

SOURCE_NAMES: tuple[str, ...] = ("fs_blind", "fs_priv", "fs_overlap")

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {dtype_name!r}; choose from {sorted(DTYPE_MAP)}.")
    dtype = DTYPE_MAP[dtype_name]
    if device.type == "cpu" and dtype == torch.float16:
        return torch.float32
    return dtype


def _clone_prefix_cache_for_batch(prefix_pkv: DynamicCache, batch_size: int) -> DynamicCache:
    """Clone a single-sequence prefix cache expanded to ``batch_size``.

    Preserves ``DynamicSlidingWindowLayer`` state and ``cumulative_length`` via
    ``deepcopy`` + ``batch_repeat_interleave`` when supported.
    """
    if hasattr(prefix_pkv, "batch_repeat_interleave"):
        cache = copy.deepcopy(prefix_pkv)
        if batch_size != 1:
            cache.batch_repeat_interleave(batch_size)
        return cache

    cache = DynamicCache()
    if hasattr(prefix_pkv, "layers"):
        for layer_idx, layer in enumerate(prefix_pkv.layers):
            k = layer.keys.expand(batch_size, -1, -1, -1).contiguous()
            v = layer.values.expand(batch_size, -1, -1, -1).contiguous()
            cache.update(k, v, layer_idx)
    else:
        for layer_idx in range(len(prefix_pkv)):
            k, v = prefix_pkv[layer_idx]
            cache.update(
                k.expand(batch_size, -1, -1, -1).contiguous(),
                v.expand(batch_size, -1, -1, -1).contiguous(),
                layer_idx,
            )
    return cache


def _longest_common_prefix_len(
    prefix_ids: Sequence[int],
    sequences: Sequence[Sequence[int]],
    prompt_lens: Sequence[int],
) -> int:
    """Compute the largest prefix length shared identically by all sequences.

    Strictly capped at ``min(prompt_lens) - 1`` so the last prompt token predicting
    ``target_ids[0]`` always lies inside the suffix forward pass.
    """
    if not prefix_ids or not sequences:
        return 0
    limit = min(len(prefix_ids), min(prompt_lens) - 1)
    if limit <= 0:
        return 0
    prefix_list = list(prefix_ids[:limit])
    matched = limit
    for seq in sequences:
        if seq[:matched] == prefix_list[:matched]:
            continue
        for i in range(matched):
            if seq[i] != prefix_list[i]:
                matched = i
                break
        if matched == 0:
            break
    return matched


def _can_defer_lm_head(model: Any) -> bool:
    """Return True if backbone hidden states can be projected directly via ``lm_head``.

    Returns False for PEFT wrappers or models with post-``lm_head`` logit transforms
    such as ``final_logit_softcapping`` (Gemma2) or non-unit ``logit_scale`` (Cohere).
    """
    if hasattr(model, "peft_config"):
        return False
    config = getattr(model, "config", None)
    if config is not None:
        if getattr(config, "final_logit_softcapping", None) is not None:
            return False
        logit_scale = getattr(config, "logit_scale", None)
        if logit_scale is not None and float(logit_scale) != 1.0:
            return False
    return (
        hasattr(model, "base_model")
        and callable(getattr(model, "get_output_embeddings", None))
        and model.get_output_embeddings() is not None
    )


@torch.inference_mode()
def _forward_with_prefix_cache(
    model: Any,
    batch_full_seqs: Sequence[Sequence[int]],
    batch_prompt_lens: Sequence[int],
    batch_target_lens: Sequence[int],
    prefix_pkv: DynamicCache | None,
    prefix_len: int,
    pad_token_id: int,
    device: torch.device,
) -> tuple[list[torch.Tensor], bool]:
    """Run one batched forward pass reusing ``prefix_pkv`` and slice target positions.

    When ``model.base_model`` and ``model.get_output_embeddings()`` are available,
    runs only the transformer backbone and slices ``[t_len, H]`` hidden states so
    ``lm_head`` is never projected over prompt/padding tokens (returning
    ``is_hidden=True``). Otherwise falls back to full ``model(...)`` target logits
    (returning ``is_hidden=False``).
    """
    batch_size = len(batch_full_seqs)
    suffix_seqs = [seq[prefix_len:] for seq in batch_full_seqs]
    max_suf_len = max(len(s) for s in suffix_seqs)

    input_ids = torch.full(
        (batch_size, max_suf_len),
        int(pad_token_id),
        dtype=torch.long,
        device=device,
    )
    attention_mask = torch.zeros(
        (batch_size, prefix_len + max_suf_len),
        dtype=torch.long,
        device=device,
    )
    if prefix_len > 0:
        attention_mask[:, :prefix_len] = 1

    for b, suf in enumerate(suffix_seqs):
        s_len = len(suf)
        input_ids[b, :s_len] = torch.tensor(suf, dtype=torch.long, device=device)
        attention_mask[b, prefix_len : prefix_len + s_len] = 1

    defer_lm_head = _can_defer_lm_head(model)
    runner = model.base_model if defer_lm_head else model

    if prefix_pkv is not None and prefix_len > 0:
        position_ids = (
            torch.arange(prefix_len, prefix_len + max_suf_len, dtype=torch.long, device=device)
            .unsqueeze(0)
            .expand(batch_size, -1)
        )
        batched_pkv = _clone_prefix_cache_for_batch(prefix_pkv, batch_size)
        outputs = runner(
            input_ids=input_ids,
            attention_mask=attention_mask,
            position_ids=position_ids,
            past_key_values=batched_pkv,
            use_cache=True,
        )
    else:
        outputs = runner(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )

    seq_repr = outputs.last_hidden_state if defer_lm_head else outputs.logits
    sliced_rows: list[torch.Tensor] = []
    for b in range(batch_size):
        local_prompt_len = batch_prompt_lens[b] - prefix_len
        t_len = batch_target_lens[b]
        assert local_prompt_len >= 1, (
            f"Expected local_prompt_len >= 1 after prefix_len={prefix_len}, got {local_prompt_len}"
        )
        # Position (local_prompt_len - 1 + j) predicts target_ids[j].
        row_slice = seq_repr[
            b, local_prompt_len - 1 : local_prompt_len - 1 + t_len, :
        ].contiguous()
        sliced_rows.append(row_slice)

    return sliced_rows, defer_lm_head


def extract_source_candidates(
    scores: torch.Tensor,
    target_ids: torch.Tensor,
    k_alt: int = 7,
) -> dict[str, torch.Tensor]:
    """Extract per-step ``max_score`` and top-``k_alt`` non-reference candidates.

    Performs a single non-mutating ``topk(k_alt + 1)`` over the vocabulary (no
    ``[T, V]`` clone): ``max_score`` is the true vocab max (including ``y_star``),
    and ``y_star`` is filtered out on the tiny ``[T, k_alt + 1]`` result so it can
    never appear in ``alt_ids``.
    """
    if k_alt < 0:
        raise ValueError(f"k_alt must be >= 0, got {k_alt}.")
    if scores.ndim != 2:
        raise ValueError(f"Expected scores shape [T, V], got {tuple(scores.shape)}.")
    t_len, vocab_size = scores.shape
    if target_ids.shape != (t_len,):
        raise ValueError(
            f"Expected target_ids shape ({t_len},), got {tuple(target_ids.shape)}."
        )
    if vocab_size < 1:
        raise ValueError(f"Expected vocab_size >= 1, got {vocab_size}.")
    if t_len > 0 and ((target_ids < 0).any() or (target_ids >= vocab_size).any()):
        raise ValueError(
            f"target_ids must be in [0, {vocab_size - 1}], got range "
            f"[{int(target_ids.min().item())}, {int(target_ids.max().item())}]."
        )
    if not torch.isfinite(scores).all():
        raise ValueError("Non-finite score values encountered in extract_source_candidates.")

    k_query = min(k_alt + 1, vocab_size)
    top_vals, top_ids = torch.topk(scores, k=k_query, dim=-1, largest=True, sorted=True)
    max_score = top_vals[:, 0]

    eff_k = min(k_alt, max(vocab_size - 1, 0))
    if eff_k > 0:
        not_y_star = top_ids != target_ids.unsqueeze(-1)
        # Stable argsort moves y_star (False=0) to the end while keeping non-y_star
        # tokens in descending score order.
        order = torch.argsort(
            not_y_star.to(dtype=torch.int8),
            dim=-1,
            descending=True,
            stable=True,
        )[:, :eff_k]
        alt_ids = torch.gather(top_ids, dim=-1, index=order)
        alt_scores = torch.gather(top_vals, dim=-1, index=order)
    else:
        alt_ids = torch.empty((t_len, 0), dtype=torch.long, device=scores.device)
        alt_scores = torch.empty((t_len, 0), dtype=scores.dtype, device=scores.device)

    if eff_k < k_alt:
        pad_n = k_alt - eff_k
        alt_scores = torch.cat(
            [alt_scores, torch.zeros((t_len, pad_n), dtype=scores.dtype, device=scores.device)],
            dim=-1,
        )
        alt_ids = torch.cat(
            [alt_ids, torch.full((t_len, pad_n), -1, dtype=torch.long, device=scores.device)],
            dim=-1,
        )

    assert not (alt_ids == target_ids.unsqueeze(-1)).any(), "y_star leaked into alt_ids!"
    max_score_fp16 = max_score.to(dtype=torch.float16).cpu()
    alt_scores_fp16 = alt_scores.to(dtype=torch.float16).cpu()
    assert torch.isfinite(max_score_fp16).all(), "Non-finite max_score after float16 cast."
    assert torch.isfinite(alt_scores_fp16).all(), "Non-finite alt_scores after float16 cast."
    return {
        "max_score": max_score_fp16,
        "alt_ids": alt_ids.to(dtype=torch.int32).cpu(),
        "alt_scores": alt_scores_fp16,
    }


def _decode_token(tokenizer: Any, token_id: int) -> str:
    if hasattr(tokenizer, "decode"):
        return repr(tokenizer.decode([int(token_id)], skip_special_tokens=False))
    return str(int(token_id))


def summarize_and_inspect_cache(
    records: Sequence[Mapping[str, Any]],
    tokenizer: Any | None = None,
    *,
    tau_abs: float = 0.05,
    tau_rel: float = 0.25,
    k_max: int = 8,
    inspect_n: int = 5,
) -> dict[str, dict[str, float]]:
    """Compute ``singleton_frac`` and ``mean_set_size`` across all 3 sources and print samples."""
    diagnostics: dict[str, dict[str, float]] = {}

    if not records:
        for src in SOURCE_NAMES:
            diagnostics[src] = {
                "singleton_frac": 0.0,
                "mean_set_size": 0.0,
                "total_tokens": 0.0,
            }
            print(
                f"[cache_sets] source={src:10s} singleton_frac=0.0000 "
                f"mean_set_size=0.0000 (0 tokens)",
                flush=True,
            )
        return diagnostics

    all_target_ids = torch.cat([rec["target_ids"] for rec in records], dim=0)
    lengths = [int(rec["target_ids"].numel()) for rec in records]
    offsets: list[int] = []
    running = 0
    for length in lengths:
        offsets.append(running)
        running += length

    for src in SOURCE_NAMES:
        all_alt_ids = torch.cat([rec[src]["alt_ids"] for rec in records], dim=0)
        all_alt_scores = torch.cat([rec[src]["alt_scores"] for rec in records], dim=0)
        all_max_score = torch.cat([rec[src]["max_score"] for rec in records], dim=0)

        # Single vectorized materialization across all tokens for this source.
        all_s_ids = materialize_token_sets(
            target_ids=all_target_ids,
            alt_ids=all_alt_ids,
            alt_scores=all_alt_scores,
            max_score=all_max_score,
            tau_abs=tau_abs,
            tau_rel=tau_rel,
            k_max=k_max,
            assume_unique=True,
        )
        sizes = (all_s_ids >= 0).sum(dim=-1)
        total_tokens = int(sizes.numel())
        total_singletons = int((sizes == 1).sum().item())
        total_set_size = int(sizes.sum().item())

        denom = max(total_tokens, 1)
        diagnostics[src] = {
            "singleton_frac": float(total_singletons) / float(denom),
            "mean_set_size": float(total_set_size) / float(denom),
            "total_tokens": float(total_tokens),
        }

        print(
            f"[cache_sets] source={src:10s} "
            f"singleton_frac={diagnostics[src]['singleton_frac']:.4f} "
            f"mean_set_size={diagnostics[src]['mean_set_size']:.4f} "
            f"(tau_abs={tau_abs}, tau_rel={tau_rel}, k_max={k_max})",
            flush=True,
        )

        if inspect_n > 0:
            non_sing_flat = torch.nonzero(sizes > 1, as_tuple=False).flatten()[:inspect_n].tolist()
            if not non_sing_flat:
                print(f"  [inspect:{src}] (no non-singleton sets found)", flush=True)
            else:
                ex_cursor = 0
                for flat_pos in non_sing_flat:
                    while (
                        ex_cursor + 1 < len(offsets)
                        and offsets[ex_cursor + 1] <= flat_pos
                    ):
                        ex_cursor += 1
                    local_pos = flat_pos - offsets[ex_cursor]
                    row = all_s_ids[flat_pos].tolist()
                    y_id = int(row[0])
                    alt_list = [int(tid) for tid in row[1:] if tid >= 0]
                    y_str = _decode_token(tokenizer, y_id) if tokenizer is not None else str(y_id)
                    alt_strs = [
                        _decode_token(tokenizer, tid) if tokenizer is not None else str(tid)
                        for tid in alt_list
                    ]
                    print(
                        f"  [inspect:{src}] ex={ex_cursor} pos={local_pos} "
                        f"y_star={y_str} admitted_alts={alt_strs}",
                        flush=True,
                    )

    return diagnostics


def _resolve_example_answer(ex: Mapping[str, str], orig_idx: int) -> str:
    """Resolve verified final answer from ``ex['answer']``, falling back to ``extract_last_boxed``."""
    raw_ans = ex.get("answer")
    if isinstance(raw_ans, str) and raw_ans.strip():
        return raw_ans.strip()

    reasoning = ex.get("reasoning")
    if isinstance(reasoning, str) and reasoning.strip():
        boxed = extract_last_boxed(reasoning)
        if boxed:
            return boxed

    target_text = ex.get("target_text", "")
    if isinstance(target_text, str) and target_text.strip():
        boxed = extract_last_boxed(target_text)
        if boxed:
            return boxed

    raise ValueError(
        f"Example {orig_idx} has no verified final answer for privileged prompting."
    )


@torch.inference_mode()
def build_set_cache(
    model: Any,
    tokenizer: Any,
    examples: Sequence[Mapping[str, str]],
    exemplars: Sequence[Mapping[str, str]],
    *,
    max_target_tokens: int = 1024,
    max_fs_seq_len: int = 4096,
    batch_size: int = 4,
    k_alt: int = 7,
    tau_abs: float = 0.05,
    tau_rel: float = 0.25,
    k_max: int = 8,
    inspect_n: int = 5,
    device: torch.device | str = "cpu",
    log_every: int = 500,
) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    """Build candidate token set cache across ``fs_blind``, ``fs_priv``, and ``fs_overlap``.

    Reuses cached ``past_key_values`` for the static 4-exemplar prefix in both blind
    and privileged modes, projects ``lm_head`` only on target positions one row at a
    time, and asserts ``zs_target_ids == fs_target_ids == priv_target_ids`` on every row.
    """
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}.")
    if k_alt < 0:
        raise ValueError(f"k_alt must be >= 0, got {k_alt}.")
    if k_max < 1:
        raise ValueError(f"k_max must be >= 1, got {k_max}.")

    device = torch.device(device)
    model.eval()

    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    if pad_token_id is None:
        raise ValueError("Tokenizer must define pad_token_id or eos_token_id.")

    fs_prefix_str = build_few_shot_prefix(exemplars)
    priv_prefix_str = build_privileged_prefix(exemplars)

    prepared: list[dict[str, Any]] = []
    n_skipped_target_len = 0
    n_skipped_fs_len = 0

    for orig_idx, ex in enumerate(examples):
        question = ex["question"]
        target_text = ex["target_text"]
        answer = _resolve_example_answer(ex, orig_idx)

        prompt_zs = format_zero_shot_prompt(question)
        prompt_fs = f"{fs_prefix_str}{format_prompt_suffix(question)}"
        prompt_priv = f"{priv_prefix_str}{format_privileged_prompt_suffix(question, answer)}"

        tok_zs = tokenize_pair(tokenizer, prompt_zs, target_text)
        tok_fs = tokenize_pair(tokenizer, prompt_fs, target_text)
        tok_priv = tokenize_pair(tokenizer, prompt_priv, target_text)

        zs_prompt_len = tok_zs["prompt_len"]
        fs_prompt_len = tok_fs["prompt_len"]
        priv_prompt_len = tok_priv["prompt_len"]

        zs_target_ids = tok_zs["input_ids"][zs_prompt_len:]
        fs_target_ids = tok_fs["input_ids"][fs_prompt_len:]
        priv_target_ids = tok_priv["input_ids"][priv_prompt_len:]

        assert zs_target_ids == fs_target_ids == priv_target_ids, (
            f"Target token mismatch on row {orig_idx}: "
            f"len(zs)={len(zs_target_ids)}, len(fs)={len(fs_target_ids)}, "
            f"len(priv)={len(priv_target_ids)}"
        )

        if len(zs_target_ids) > max_target_tokens:
            n_skipped_target_len += 1
            continue
        if (
            len(tok_fs["input_ids"]) > max_fs_seq_len
            or len(tok_priv["input_ids"]) > max_fs_seq_len
        ):
            n_skipped_fs_len += 1
            continue

        prepared.append(
            {
                "orig_idx": orig_idx,
                "prompt_zs_ids": tok_zs["input_ids"][:zs_prompt_len],
                "target_ids": zs_target_ids,
                "fs_input_ids": tok_fs["input_ids"],
                "fs_prompt_len": fs_prompt_len,
                "priv_input_ids": tok_priv["input_ids"],
                "priv_prompt_len": priv_prompt_len,
            }
        )

    # Pre-encode static exemplar prefix KV caches once per mode (backbone only when available).
    fs_prefix_pkv: DynamicCache | None = None
    fs_prefix_len = 0
    priv_prefix_pkv: DynamicCache | None = None
    priv_prefix_len = 0
    prefix_runner = model.base_model if _can_defer_lm_head(model) else model

    if prepared and exemplars:
        fs_prefix_ids = list(tokenizer.encode(fs_prefix_str, add_special_tokens=True))
        fs_prefix_len = _longest_common_prefix_len(
            fs_prefix_ids,
            [item["fs_input_ids"] for item in prepared],
            [item["fs_prompt_len"] for item in prepared],
        )
        if fs_prefix_len > 0:
            fs_pref_tensor = torch.tensor(
                [fs_prefix_ids[:fs_prefix_len]], dtype=torch.long, device=device
            )
            fs_prefix_pkv = prefix_runner(
                input_ids=fs_pref_tensor, use_cache=True
            ).past_key_values

        priv_prefix_ids = list(tokenizer.encode(priv_prefix_str, add_special_tokens=True))
        priv_prefix_len = _longest_common_prefix_len(
            priv_prefix_ids,
            [item["priv_input_ids"] for item in prepared],
            [item["priv_prompt_len"] for item in prepared],
        )
        if priv_prefix_len > 0:
            priv_pref_tensor = torch.tensor(
                [priv_prefix_ids[:priv_prefix_len]], dtype=torch.long, device=device
            )
            priv_prefix_pkv = prefix_runner(
                input_ids=priv_pref_tensor, use_cache=True
            ).past_key_values

    # Sort by suffix sequence length for minimal padding, then restore original order.
    order = sorted(
        range(len(prepared)),
        key=lambda i: max(
            len(prepared[i]["fs_input_ids"]) - fs_prefix_len,
            len(prepared[i]["priv_input_ids"]) - priv_prefix_len,
        ),
    )
    records_by_pos: list[dict[str, Any] | None] = [None] * len(prepared)

    lm_head = model.get_output_embeddings() if _can_defer_lm_head(model) else None
    total_target_tokens = 0
    total_q0_sum = 0.0
    processed = 0
    t0 = time.time()

    for start in range(0, len(order), batch_size):
        batch_positions = order[start : start + batch_size]
        batch_items = [prepared[pos] for pos in batch_positions]
        batch_target_lens = [len(item["target_ids"]) for item in batch_items]

        # 1. 4-shot answer-blind forward pass reusing static blind prefix KV cache.
        fs_rows, fs_is_hidden = _forward_with_prefix_cache(
            model=model,
            batch_full_seqs=[item["fs_input_ids"] for item in batch_items],
            batch_prompt_lens=[item["fs_prompt_len"] for item in batch_items],
            batch_target_lens=batch_target_lens,
            prefix_pkv=fs_prefix_pkv,
            prefix_len=fs_prefix_len,
            pad_token_id=int(pad_token_id),
            device=device,
        )

        # 2. 4-shot answer-privileged forward pass reusing static privileged prefix KV cache.
        priv_rows, priv_is_hidden = _forward_with_prefix_cache(
            model=model,
            batch_full_seqs=[item["priv_input_ids"] for item in batch_items],
            batch_prompt_lens=[item["priv_prompt_len"] for item in batch_items],
            batch_target_lens=batch_target_lens,
            prefix_pkv=priv_prefix_pkv,
            prefix_len=priv_prefix_len,
            pad_token_id=int(pad_token_id),
            device=device,
        )

        for pos, item, fs_row, priv_row in zip(batch_positions, batch_items, fs_rows, priv_rows):
            target_ids = item["target_ids"]
            t_len = len(target_ids)
            target_tensor = torch.tensor(target_ids, dtype=torch.long, device=device)

            # Project lm_head one row at a time when deferred, then float32 softmax.
            fs_logits_row = lm_head(fs_row) if (fs_is_hidden and lm_head is not None) else fs_row
            p_fs = F.softmax(fs_logits_row.float(), dim=-1)
            del fs_logits_row

            priv_logits_row = (
                lm_head(priv_row) if (priv_is_hidden and lm_head is not None) else priv_row
            )
            p_priv = F.softmax(priv_logits_row.float(), dim=-1)
            del priv_logits_row

            row_idx = torch.arange(t_len, device=device)
            q0_fp32 = p_fs[row_idx, target_tensor]
            q0_fp16 = q0_fp32.to(dtype=torch.float16).cpu()
            assert torch.isfinite(q0_fp16).all(), f"Non-finite q0_probs on row {item['orig_idx']}"
            total_q0_sum += float(q0_fp32.sum().item())

            fs_blind_data = extract_source_candidates(p_fs, target_tensor, k_alt=k_alt)
            fs_priv_data = extract_source_candidates(p_priv, target_tensor, k_alt=k_alt)

            # In-place minimum reuses p_fs buffer and frees p_priv immediately.
            torch.minimum(p_fs, p_priv, out=p_fs)
            del p_priv
            fs_overlap_data = extract_source_candidates(p_fs, target_tensor, k_alt=k_alt)
            del p_fs

            records_by_pos[pos] = {
                "prompt_zs_ids": torch.tensor(item["prompt_zs_ids"], dtype=torch.int32),
                "target_ids": torch.tensor(target_ids, dtype=torch.int32),
                "q0_probs": q0_fp16,
                "fs_blind": fs_blind_data,
                "fs_priv": fs_priv_data,
                "fs_overlap": fs_overlap_data,
            }
            total_target_tokens += t_len

        del fs_rows, priv_rows
        processed += len(batch_items)
        if log_every > 0 and (processed % log_every < batch_size or processed == len(order)):
            elapsed = time.time() - t0
            rate = processed / max(elapsed, 1e-6)
            mean_q0 = total_q0_sum / max(total_target_tokens, 1)
            print(
                f"[cache_sets] {processed}/{len(order)} examples "
                f"({rate:.1f} ex/s, mean_q0={mean_q0:.4f})",
                flush=True,
            )

    del prepared, order, fs_prefix_pkv, priv_prefix_pkv
    records = [rec for rec in records_by_pos if rec is not None]
    diagnostics = summarize_and_inspect_cache(
        records=records,
        tokenizer=tokenizer,
        tau_abs=tau_abs,
        tau_rel=tau_rel,
        k_max=k_max,
        inspect_n=inspect_n,
    )
    stats = {
        "n_input_examples": len(examples),
        "n_examples_saved": len(records),
        "n_skipped_target_len": n_skipped_target_len,
        "n_skipped_fs_len": n_skipped_fs_len,
        "total_target_tokens": total_target_tokens,
        "mean_q0": total_q0_sum / max(total_target_tokens, 1),
        "fs_prefix_cached_tokens": fs_prefix_len,
        "priv_prefix_cached_tokens": priv_prefix_len,
        "k_alt": k_alt,
        "tau_abs": tau_abs,
        "tau_rel": tau_rel,
        "k_max": k_max,
        "diagnostics": diagnostics,
    }
    return records, stats


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Precompute candidate token sets (fs_blind, fs_priv, fs_overlap) for Token Set-NLL."
        )
    )
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--output_path", type=str, default="data_cache/numinamath_sets_20k.pt")
    parser.add_argument("--n_samples", type=int, default=20000)
    parser.add_argument("--max_chars", type=int, default=3500)
    parser.add_argument("--max_target_tokens", type=int, default=1024)
    parser.add_argument("--max_fs_seq_len", type=int, default=4096)
    parser.add_argument("--n_exemplars", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument("--k_alt", type=int, default=7)
    parser.add_argument("--tau_abs", type=float, default=0.05)
    parser.add_argument("--tau_rel", type=float, default=0.25)
    parser.add_argument("--k_max", type=int, default=8)
    parser.add_argument("--inspect_n", type=int, default=5)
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
    parser.add_argument("--log_every", type=int, default=500)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype, device)

    print(
        f"[cache_sets] Loading tokenizer & model={args.model_id} on {device} ({dtype})",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype)
    model.to(device)
    model.eval()

    print(
        f"[cache_sets] Loading {args.n_exemplars} math exemplars and "
        f"{args.n_samples} decontaminated NuminaMath-CoT examples (seed={args.seed})",
        flush=True,
    )
    exemplars = load_math_exemplars(n_exemplars=args.n_exemplars)
    examples = load_numinamath_train(
        n_samples=args.n_samples,
        max_chars=args.max_chars,
        seed=args.seed,
        exemplars=exemplars,
    )

    records, stats = build_set_cache(
        model=model,
        tokenizer=tokenizer,
        examples=examples,
        exemplars=exemplars,
        max_target_tokens=args.max_target_tokens,
        max_fs_seq_len=args.max_fs_seq_len,
        batch_size=args.batch_size,
        k_alt=args.k_alt,
        tau_abs=args.tau_abs,
        tau_rel=args.tau_rel,
        k_max=args.k_max,
        inspect_n=args.inspect_n,
        device=device,
        log_every=args.log_every,
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "model_id": args.model_id,
            "n_samples_requested": args.n_samples,
            "max_chars": args.max_chars,
            "max_target_tokens": args.max_target_tokens,
            "max_fs_seq_len": args.max_fs_seq_len,
            "n_exemplars": args.n_exemplars,
            "seed": args.seed,
            "eos_token_id": int(tokenizer.eos_token_id),
            "exemplar_indices": [ex.get("dataset_index") for ex in exemplars],
            **stats,
        },
        "records": records,
    }
    torch.save(payload, output_path)
    print(f"[cache_sets] Saved {len(records)} cached set records to {output_path}", flush=True)


if __name__ == "__main__":
    main()
