"""Full-parameter bfloat16 AdamW trainer for SFT, DFT, DFT-Bridge, Set-NLL, and Norm-SFT."""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.losses import (
    VALID_LOSS_MODES,
    VALID_SET_LOSS_MODES,
    compute_set_loss,
    compute_weighted_sft_loss,
)
from src.sets import materialize_token_sets

ALL_TRAIN_MODES: tuple[str, ...] = ("sft", "dft", "dft_bridge", "set_nll", "norm_sft")
assert set(ALL_TRAIN_MODES) == (VALID_LOSS_MODES | VALID_SET_LOSS_MODES)
SET_SOURCES: tuple[str, ...] = ("fs_blind", "fs_priv", "fs_overlap")

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {dtype_name!r}; choose from {sorted(DTYPE_MAP)}.")
    dtype = DTYPE_MAP[dtype_name]
    if device.type == "cpu" and dtype == torch.float16:
        return torch.float32
    return dtype


def _validate_base_record_tensors(rec: Mapping[str, Any], idx: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Validate required 1D ``prompt_zs_ids`` (non-empty) and ``target_ids`` tensors."""
    if "prompt_zs_ids" not in rec or "target_ids" not in rec:
        raise ValueError(
            f"Record {idx} is missing required 'prompt_zs_ids' or 'target_ids'."
        )
    p_ids = rec["prompt_zs_ids"]
    t_ids = rec["target_ids"]
    if not isinstance(p_ids, torch.Tensor) or p_ids.ndim != 1 or p_ids.numel() < 1:
        raise ValueError(
            f"Record {idx} prompt_zs_ids must be a non-empty 1D tensor, "
            f"got {type(p_ids).__name__} with shape {getattr(p_ids, 'shape', None)}."
        )
    if not isinstance(t_ids, torch.Tensor) or t_ids.ndim != 1:
        raise ValueError(
            f"Record {idx} target_ids must be a 1D tensor, "
            f"got {type(t_ids).__name__} with shape {getattr(t_ids, 'shape', None)}."
        )
    return p_ids, t_ids


def prepare_training_records(
    records: Sequence[Mapping[str, Any]],
    *,
    mode: str,
    set_source: str = "fs_overlap",
    tau_abs: float = 0.05,
    tau_rel: float = 0.25,
    k_max: int = 8,
    chunk_size: int = 512,
    force_singleton_ids: Sequence[int] | None = None,
) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any] | None]:
    """Validate cache schema for ``mode`` and materialize per-example ``target_s_ids`` once.

    Supports both ``scripts/cache_sets.py`` and legacy ``scripts/cache_q0.py`` caches:
    - ``set_nll`` / ``norm_sft``: requires ``set_source`` candidate dicts (or pre-materialized
      ``target_s_ids`` matching ``k_max``), materializes ``[T_target, k_max]`` ``int32`` sets
      in bounded chunks (``chunk_size`` records at a time) to keep peak CPU RAM low, and
      returns global set diagnostics (``set_source``, ``tau_abs``, ``tau_rel``, ``k_max``,
      ``mean_set_size``, ``singleton_frac``).
    - ``dft_bridge``: requires ``q0_probs`` on every record.
    - ``sft`` / ``dft``: accepts either cache format (preserving ``q0_probs`` when present
      uniformly on all records).
    """
    if mode not in ALL_TRAIN_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; choose from {list(ALL_TRAIN_MODES)}.")

    if mode in VALID_SET_LOSS_MODES:
        if set_source not in SET_SOURCES:
            raise ValueError(
                f"Unsupported set_source {set_source!r}; choose from {list(SET_SOURCES)}."
            )
        if k_max < 1:
            raise ValueError(f"k_max must be >= 1, got {k_max}.")
        if chunk_size < 1:
            raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")

        if not records:
            return [], {
                "set_source": set_source,
                "tau_abs": float(tau_abs),
                "tau_rel": float(tau_rel),
                "k_max": int(k_max),
                "mean_set_size": 0.0,
                "singleton_frac": 0.0,
                "total_target_tokens": 0,
            }

        has_any_pre = any("target_s_ids" in rec for rec in records)
        has_all_raw = all(
            set_source in rec and isinstance(rec[set_source], Mapping) for rec in records
        )

        # Use pre-materialized target_s_ids only when raw source dicts are absent and
        # all records supply valid target_s_ids matching k_max.
        if has_any_pre and not has_all_raw:
            prepared_pre: list[dict[str, torch.Tensor]] = []
            total_tokens = 0
            total_size = 0
            total_singletons = 0
            for idx, rec in enumerate(records):
                p_ids, t_ids = _validate_base_record_tensors(rec, idx)
                s_raw = rec.get("target_s_ids")
                if not isinstance(s_raw, torch.Tensor):
                    raise ValueError(
                        f"Record {idx} is missing a valid Tensor for 'target_s_ids'."
                    )
                s_ids = s_raw.to(dtype=torch.int32)
                if s_ids.ndim != 2 or s_ids.shape[0] != t_ids.numel():
                    raise ValueError(
                        f"Record {idx} target_s_ids shape {tuple(s_ids.shape)} does not match "
                        f"target_ids length {t_ids.numel()}."
                    )
                if s_ids.shape[1] < 1:
                    raise ValueError(
                        f"Record {idx} target_s_ids must have width >= 1, got {s_ids.shape[1]}."
                    )
                if s_ids.shape[1] != k_max:
                    raise ValueError(
                        f"Record {idx} pre-materialized target_s_ids width {s_ids.shape[1]} "
                        f"does not match requested k_max={k_max}."
                    )
                sizes = (s_ids >= 0).sum(dim=-1)
                total_tokens += int(sizes.numel())
                total_size += int(sizes.sum().item())
                total_singletons += int((sizes == 1).sum().item())
                prepared_pre.append(
                    {
                        "prompt_zs_ids": p_ids,
                        "target_ids": t_ids,
                        "target_s_ids": s_ids,
                    }
                )
            denom = max(total_tokens, 1)
            return prepared_pre, {
                "set_source": set_source,
                "tau_abs": float(tau_abs),
                "tau_rel": float(tau_rel),
                "k_max": int(k_max),
                "mean_set_size": float(total_size) / float(denom),
                "singleton_frac": float(total_singletons) / float(denom),
                "total_target_tokens": total_tokens,
            }

        # Validate every record's raw source schema and materialize in bounded chunks
        # so transient scratch stays small (~100 MB instead of multi-GB at 20k records).
        prepared_set: list[dict[str, torch.Tensor]] = []
        total_tokens = 0
        total_size = 0
        total_singletons = 0
        expected_k_alt: int | None = None

        for start in range(0, len(records), chunk_size):
            chunk = records[start : start + chunk_size]
            chunk_p_ids: list[torch.Tensor] = []
            chunk_t_ids: list[torch.Tensor] = []
            chunk_alt_ids: list[torch.Tensor] = []
            chunk_alt_scores: list[torch.Tensor] = []
            chunk_max_score: list[torch.Tensor] = []
            chunk_lengths: list[int] = []

            for offset, rec in enumerate(chunk):
                idx = start + offset
                p_ids, t_ids = _validate_base_record_tensors(rec, idx)
                if set_source not in rec or not isinstance(rec[set_source], Mapping):
                    raise ValueError(
                        f"Mode {mode!r} requires candidate sets for source {set_source!r}, "
                        f"but record {idx} is missing {set_source!r} "
                        f"(did you pass a cache_q0.py file instead of a cache_sets.py file?)."
                    )
                src_block = rec[set_source]
                for req_key in ("alt_ids", "alt_scores", "max_score"):
                    if req_key not in src_block or not isinstance(src_block[req_key], torch.Tensor):
                        raise ValueError(
                            f"Record {idx}[{set_source!r}] is missing required tensor {req_key!r}."
                        )

                t_len = int(t_ids.numel())
                alt_ids = src_block["alt_ids"]
                alt_scores = src_block["alt_scores"]
                max_score = src_block["max_score"]

                if alt_ids.ndim != 2 or alt_ids.shape[0] != t_len:
                    raise ValueError(
                        f"Record {idx}[{set_source!r}]['alt_ids'] shape {tuple(alt_ids.shape)} "
                        f"does not match target_ids length {t_len}."
                    )
                if alt_scores.shape != alt_ids.shape:
                    raise ValueError(
                        f"Record {idx}[{set_source!r}]['alt_scores'] shape "
                        f"{tuple(alt_scores.shape)} does not match alt_ids shape "
                        f"{tuple(alt_ids.shape)}."
                    )
                if max_score.ndim != 1 or max_score.numel() != t_len:
                    raise ValueError(
                        f"Record {idx}[{set_source!r}]['max_score'] shape "
                        f"{tuple(max_score.shape)} does not match target_ids length {t_len}."
                    )
                cur_k_alt = int(alt_ids.shape[1])
                if expected_k_alt is None:
                    expected_k_alt = cur_k_alt
                    if k_max > expected_k_alt + 1:
                        raise ValueError(
                            f"Requested k_max={k_max} exceeds cached candidate capacity "
                            f"k_alt + 1 = {expected_k_alt + 1} (record {idx}[{set_source!r}] has "
                            f"k_alt={expected_k_alt}). Re-run cache_sets.py with --k_alt >= {k_max - 1} "
                            f"or reduce --k_max."
                        )
                elif cur_k_alt != expected_k_alt:
                    raise ValueError(
                        f"Record {idx}[{set_source!r}] k_alt={cur_k_alt} does not match "
                        f"earlier k_alt={expected_k_alt}."
                    )

                chunk_p_ids.append(p_ids)
                chunk_t_ids.append(t_ids)
                chunk_alt_ids.append(alt_ids)
                chunk_alt_scores.append(alt_scores)
                chunk_max_score.append(max_score)
                chunk_lengths.append(t_len)

            chunk_s_ids = materialize_token_sets(
                target_ids=torch.cat(chunk_t_ids, dim=0),
                alt_ids=torch.cat(chunk_alt_ids, dim=0),
                alt_scores=torch.cat(chunk_alt_scores, dim=0),
                max_score=torch.cat(chunk_max_score, dim=0),
                tau_abs=tau_abs,
                tau_rel=tau_rel,
                k_max=k_max,
                force_singleton_ids=force_singleton_ids,
            )
            sizes = (chunk_s_ids >= 0).sum(dim=-1)
            total_tokens += int(sizes.numel())
            total_size += int(sizes.sum().item())
            total_singletons += int((sizes == 1).sum().item())

            for p_ids, t_ids, s_ids_i in zip(
                chunk_p_ids, chunk_t_ids, torch.split(chunk_s_ids, chunk_lengths, dim=0)
            ):
                prepared_set.append(
                    {
                        "prompt_zs_ids": p_ids,
                        "target_ids": t_ids,
                        "target_s_ids": s_ids_i.clone(),
                    }
                )
            del chunk_s_ids, sizes

        denom = max(total_tokens, 1)
        set_diagnostics = {
            "set_source": set_source,
            "tau_abs": float(tau_abs),
            "tau_rel": float(tau_rel),
            "k_max": int(k_max),
            "force_singleton_ids": sorted(
                {int(x) for x in (force_singleton_ids or []) if int(x) >= 0}
            ),
            "mean_set_size": float(total_size) / float(denom),
            "singleton_frac": float(total_singletons) / float(denom),
            "total_target_tokens": total_tokens,
        }
        return prepared_set, set_diagnostics

    # Weighted SFT / DFT / DFT-Bridge modes
    all_have_q0 = bool(records) and all(rec.get("q0_probs") is not None for rec in records)
    prepared_weighted: list[dict[str, torch.Tensor]] = []
    for idx, rec in enumerate(records):
        p_ids, t_ids = _validate_base_record_tensors(rec, idx)
        q0 = rec.get("q0_probs")
        if mode == "dft_bridge" and q0 is None:
            raise ValueError(
                f"Mode 'dft_bridge' requires 'q0_probs' on every cached record, "
                f"but record {idx} is missing 'q0_probs'."
            )
        item: dict[str, torch.Tensor] = {
            "prompt_zs_ids": p_ids,
            "target_ids": t_ids,
        }
        if all_have_q0 and q0 is not None:
            if not isinstance(q0, torch.Tensor) or q0.ndim != 1 or q0.numel() != t_ids.numel():
                raise ValueError(
                    f"Record {idx} q0_probs shape {getattr(q0, 'shape', None)} does not match "
                    f"target_ids length {t_ids.numel()}."
                )
            item["q0_probs"] = q0
        prepared_weighted.append(item)

    return prepared_weighted, None


def collate_cached_batch(
    records: Sequence[Mapping[str, Any]],
    pad_token_id: int,
) -> dict[str, torch.Tensor | None]:
    """Collate cached records into right-padded tensors aligned 1-to-1 with ``labels``.

    Supports:
    - Weighted/legacy records with ``prompt_zs_ids``, ``target_ids``, and optional ``q0_probs``.
    - Set-NLL records with ``prompt_zs_ids``, ``target_ids``, and ``target_s_ids``
      (producing ``s_ids`` of shape ``[B, L_max, k_max]`` ``int32`` filled with ``-1`` on
      prompt and right-padding positions).
    """
    batch_size = len(records)
    if batch_size == 0:
        raise ValueError("collate_cached_batch requires at least one record.")

    q0_flags = [rec.get("q0_probs") is not None for rec in records]
    set_flags = [rec.get("target_s_ids") is not None for rec in records]
    if any(q0_flags) and not all(q0_flags):
        raise ValueError(
            "Mixed batch schema: some records include 'q0_probs' while others omit it."
        )
    if any(set_flags) and not all(set_flags):
        raise ValueError(
            "Mixed batch schema: some records include 'target_s_ids' while others omit it."
        )
    has_q0 = all(q0_flags)
    has_sets = all(set_flags)

    parsed: list[
        tuple[torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None, int, int]
    ] = []
    max_len = 0
    k_max: int | None = None

    for idx, rec in enumerate(records):
        prompt_ids, target_ids = _validate_base_record_tensors(rec, idx)
        prompt_ids = prompt_ids.to(dtype=torch.long)
        target_ids = target_ids.to(dtype=torch.long)
        p_len = int(prompt_ids.numel())
        t_len = int(target_ids.numel())

        q0_target: torch.Tensor | None = None
        if has_q0:
            q0_target = rec["q0_probs"].to(dtype=torch.float32)
            if q0_target.ndim != 1 or q0_target.numel() != t_len:
                raise ValueError(
                    f"Mismatched target_ids ({t_len}) and q0_probs shape {tuple(q0_target.shape)}."
                )

        target_s_ids: torch.Tensor | None = None
        if has_sets:
            target_s_ids = rec["target_s_ids"].to(dtype=torch.int32)
            if target_s_ids.ndim != 2 or target_s_ids.shape[0] != t_len or target_s_ids.shape[1] < 1:
                raise ValueError(
                    f"Mismatched target_ids ({t_len}) and target_s_ids shape "
                    f"{tuple(target_s_ids.shape)}."
                )
            cur_k = int(target_s_ids.shape[1])
            if k_max is None:
                k_max = cur_k
            elif cur_k != k_max:
                raise ValueError(
                    f"Inconsistent k_max in batch: expected {k_max}, got {cur_k}."
                )

        seq_len = p_len + t_len
        parsed.append((prompt_ids, target_ids, q0_target, target_s_ids, p_len, seq_len))
        if seq_len > max_len:
            max_len = seq_len

    batch_input_ids = torch.full((batch_size, max_len), int(pad_token_id), dtype=torch.long)
    batch_attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    batch_labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
    batch_q0 = torch.zeros((batch_size, max_len), dtype=torch.float32) if has_q0 else None
    batch_s_ids = (
        torch.full((batch_size, max_len, k_max), -1, dtype=torch.int32)
        if (has_sets and k_max is not None)
        else None
    )

    for b, (p_ids, t_ids, q0_t, t_s_ids, p_len, seq_len) in enumerate(parsed):
        batch_input_ids[b, :p_len] = p_ids
        batch_input_ids[b, p_len:seq_len] = t_ids
        batch_attention_mask[b, :seq_len] = 1
        batch_labels[b, p_len:seq_len] = t_ids
        if batch_q0 is not None and q0_t is not None:
            batch_q0[b, p_len:seq_len] = q0_t
        if batch_s_ids is not None and t_s_ids is not None:
            batch_s_ids[b, p_len:seq_len, :] = t_s_ids

    out: dict[str, torch.Tensor | None] = {
        "input_ids": batch_input_ids,
        "attention_mask": batch_attention_mask,
        "labels": batch_labels,
        "q0_probs": batch_q0,
    }
    if batch_s_ids is not None:
        out["s_ids"] = batch_s_ids
    return out


def cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    """Linear warmup from 0 -> 1 followed by cosine decay 1 -> 0."""
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(total_steps - warmup_steps, 1)
    progress = min(max(step - warmup_steps, 0) / float(decay_steps), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Create full-parameter AdamW with weight decay disabled on biases and norms."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name.lower() or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)


def train_loop(
    model: torch.nn.Module,
    records: Sequence[Mapping[str, Any]],
    *,
    pad_token_id: int,
    mode: str,
    output_dir: Path,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    global_batch_size: int = 64,
    micro_batch_size: int = 4,
    epochs: int = 2,
    warmup_ratio: float = 0.05,
    seed: int = 42,
    log_every: int = 10,
    max_steps: int = -1,
    gradient_checkpointing: bool = True,
    device: torch.device | str = "cpu",
    tokenizer: Any | None = None,
    save_final: bool = True,
    set_source: str = "fs_overlap",
    tau_abs: float = 0.05,
    tau_rel: float = 0.25,
    k_max: int = 8,
    _precomputed_set_diagnostics: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run deterministic full-parameter training over cached records."""
    if mode not in ALL_TRAIN_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; choose from {list(ALL_TRAIN_MODES)}.")
    if micro_batch_size < 1 or global_batch_size < 1:
        raise ValueError(
            f"micro_batch_size ({micro_batch_size}) and global_batch_size "
            f"({global_batch_size}) must both be >= 1."
        )
    if global_batch_size % micro_batch_size != 0:
        raise ValueError(
            f"global_batch_size ({global_batch_size}) must be divisible by "
            f"micro_batch_size ({micro_batch_size})."
        )
    if len(records) < global_batch_size:
        raise ValueError(
            f"Dataset has {len(records)} examples, fewer than global_batch_size={global_batch_size}."
        )

    is_set_mode = mode in VALID_SET_LOSS_MODES
    if _precomputed_set_diagnostics is not None and is_set_mode:
        prepared_records = list(records)
        set_diagnostics: dict[str, Any] | None = dict(_precomputed_set_diagnostics)
    elif _precomputed_set_diagnostics is not None and not is_set_mode:
        raise ValueError("_precomputed_set_diagnostics is only valid for set loss modes.")
    else:
        loop_singleton_ids: list[int] | None = None
        if tokenizer is not None:
            cand_ids = [
                getattr(tokenizer, "eos_token_id", None),
                *(getattr(tokenizer, "all_special_ids", None) or []),
            ]
            loop_singleton_ids = sorted(
                {int(x) for x in cand_ids if x is not None and int(x) >= 0}
            )
        prepared_records, set_diagnostics = prepare_training_records(
            records,
            mode=mode,
            set_source=set_source,
            tau_abs=tau_abs,
            tau_rel=tau_rel,
            k_max=k_max,
            force_singleton_ids=loop_singleton_ids,
        )

    if set_diagnostics is not None:
        print(
            f"[train:{mode}] Materialized sets: source={set_diagnostics['set_source']} "
            f"tau_abs={set_diagnostics['tau_abs']} tau_rel={set_diagnostics['tau_rel']} "
            f"k_max={set_diagnostics['k_max']} "
            f"mean_set_size={set_diagnostics['mean_set_size']:.4f} "
            f"singleton_frac={set_diagnostics['singleton_frac']:.4f}",
            flush=True,
        )

    set_seed(seed)
    device = torch.device(device)
    model.to(device)
    if hasattr(model, "config"):
        model.config.use_cache = False
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.train()

    grad_accum_steps = global_batch_size // micro_batch_size
    steps_per_epoch = len(prepared_records) // global_batch_size
    total_steps = steps_per_epoch * epochs
    if max_steps > 0:
        total_steps = min(total_steps, max_steps)
    warmup_steps = (
        max(1, int(total_steps * warmup_ratio))
        if warmup_ratio > 0 and total_steps > 1
        else 0
    )

    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)

    output_dir.mkdir(parents=True, exist_ok=True)
    set_diag_path = output_dir / "set_diagnostics.json"
    if set_diagnostics is not None:
        with set_diag_path.open("w", encoding="utf-8") as fh:
            json.dump(set_diagnostics, fh, indent=2)
    elif set_diag_path.exists():
        set_diag_path.unlink()

    metrics_path = output_dir / "metrics.jsonl"
    legacy_metrics_path = output_dir / "train_metrics.jsonl"
    for p in (metrics_path, legacy_metrics_path):
        if p.exists():
            p.unlink()

    telemetry_rows: list[dict[str, Any]] = []
    global_step = 0

    for epoch in range(epochs):
        if global_step >= total_steps:
            break

        gen = torch.Generator()
        gen.manual_seed(seed + epoch)
        perm = torch.randperm(len(prepared_records), generator=gen).tolist()

        for step_idx in range(steps_per_epoch):
            if global_step >= total_steps:
                break

            step_start = time.time()
            batch_start = step_idx * global_batch_size
            step_indices = perm[batch_start : batch_start + global_batch_size]

            # Build micro-batches and compute exact total supervised target tokens across
            # the full global batch so gradient accumulation matches a single global batch.
            micro_batches: list[dict[str, torch.Tensor | None]] = []
            micro_token_counts: list[int] = []
            for mb_idx in range(grad_accum_steps):
                mb_slice = step_indices[
                    mb_idx * micro_batch_size : (mb_idx + 1) * micro_batch_size
                ]
                mb = collate_cached_batch(
                    [prepared_records[i] for i in mb_slice],
                    pad_token_id=pad_token_id,
                )
                assert mb["labels"] is not None
                n_tok = int((mb["labels"][:, 1:] != -100).sum().item())
                micro_batches.append(mb)
                micro_token_counts.append(n_tok)

            raw_step_tokens = sum(micro_token_counts)
            step_total_tokens = max(raw_step_tokens, 1)
            optimizer.zero_grad(set_to_none=True)

            # Accumulate loss on-device to avoid a backward-draining CUDA sync per micro-batch.
            agg_loss_t = torch.zeros((), dtype=torch.float32, device=device)
            if is_set_mode:
                agg_metrics = {
                    "nll_unweighted": 0.0,
                    "mean_M_t": 0.0,
                    "mean_p_ystar": 0.0,
                    "alt_mass_share": 0.0,
                    "mean_set_size": 0.0,
                    "singleton_frac": 0.0,
                }
            else:
                agg_metrics = {
                    "nll_unweighted": 0.0,
                    "mean_p_zs": 0.0,
                    "mean_q0": 0.0,
                    "mean_weight": 0.0,
                    "frac_weight_lt_005": 0.0,
                }

            for mb, mb_tokens in zip(micro_batches, micro_token_counts):
                if mb_tokens == 0:
                    continue
                assert mb["input_ids"] is not None
                assert mb["attention_mask"] is not None
                assert mb["labels"] is not None

                input_ids = mb["input_ids"].to(device, non_blocking=True)
                attention_mask = mb["attention_mask"].to(device, non_blocking=True)
                labels = mb["labels"].to(device, non_blocking=True)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )

                if is_set_mode:
                    assert mb.get("s_ids") is not None
                    s_ids = mb["s_ids"].to(device, non_blocking=True)
                    mb_loss, mb_metrics = compute_set_loss(
                        logits=outputs.logits,
                        labels=labels,
                        s_ids=s_ids,
                        mode=mode,
                    )
                    del s_ids
                else:
                    q0_tensor = mb["q0_probs"]
                    q0_probs = (
                        q0_tensor.to(device, non_blocking=True)
                        if q0_tensor is not None
                        else None
                    )
                    mb_loss, mb_metrics = compute_weighted_sft_loss(
                        logits=outputs.logits,
                        labels=labels,
                        q0_probs=q0_probs,
                        mode=mode,
                    )
                    del q0_probs

                token_weight = float(mb_tokens) / float(step_total_tokens)
                agg_loss_t = agg_loss_t + mb_loss.detach().float() * token_weight
                (mb_loss * token_weight).backward()
                # Release full-vocab logits immediately before next forward / optimizer.step().
                del outputs, mb_loss, input_ids, attention_mask, labels

                for k in agg_metrics:
                    agg_metrics[k] += mb_metrics[k] * token_weight

            lr_mult = cosine_lr_multiplier(global_step, total_steps, warmup_steps)
            current_lr = lr * lr_mult
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            if raw_step_tokens > 0:
                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item()
                )
                optimizer.step()
            else:
                grad_norm = 0.0

            global_step += 1
            step_time = time.time() - step_start

            should_log = (
                global_step == 1
                or global_step == total_steps
                or (log_every > 0 and global_step % log_every == 0)
            )
            if should_log:
                agg_loss = float(agg_loss_t.item())
                row = {
                    "step": global_step,
                    "epoch": round(epoch + (step_idx + 1) / float(steps_per_epoch), 4),
                    "mode": mode,
                    "lr": current_lr,
                    "loss": agg_loss,
                    **agg_metrics,
                    "grad_norm": grad_norm,
                    "tokens": raw_step_tokens,
                    "step_time_sec": round(step_time, 3),
                }
                telemetry_rows.append(row)
                serialized = json.dumps(row) + "\n"
                with metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(serialized)
                with legacy_metrics_path.open("a", encoding="utf-8") as fh:
                    fh.write(serialized)
                if is_set_mode:
                    print(
                        f"[train:{mode}] step={global_step}/{total_steps} "
                        f"epoch={row['epoch']:.2f} lr={current_lr:.2e} "
                        f"loss={agg_loss:.4f} nll={agg_metrics['nll_unweighted']:.4f} "
                        f"M_t={agg_metrics['mean_M_t']:.3f} p_y={agg_metrics['mean_p_ystar']:.3f} "
                        f"alt_share={agg_metrics['alt_mass_share']:.3f} "
                        f"|S|={agg_metrics['mean_set_size']:.2f} "
                        f"sing={agg_metrics['singleton_frac']:.3f} "
                        f"gnorm={grad_norm:.2f} ({step_time:.2f}s)",
                        flush=True,
                    )
                else:
                    print(
                        f"[train:{mode}] step={global_step}/{total_steps} "
                        f"epoch={row['epoch']:.2f} lr={current_lr:.2e} "
                        f"loss={agg_loss:.4f} nll={agg_metrics['nll_unweighted']:.4f} "
                        f"p_zs={agg_metrics['mean_p_zs']:.3f} q0={agg_metrics['mean_q0']:.3f} "
                        f"w={agg_metrics['mean_weight']:.3f} "
                        f"w<0.05={agg_metrics['frac_weight_lt_005']:.3f} "
                        f"gnorm={grad_norm:.2f} ({step_time:.2f}s)",
                        flush=True,
                    )

    if save_final:
        final_dir = output_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(model, "save_pretrained"):
            model.save_pretrained(final_dir)
        else:
            torch.save(model.state_dict(), final_dir / "model.pt")
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(final_dir)
        model_id_hint = getattr(getattr(model, "config", None), "_name_or_path", None)
        if isinstance(model_id_hint, str) and model_id_hint:
            _copy_multimodal_processor_files(model_id_hint, final_dir)
        print(f"[train:{mode}] Saved final checkpoint to {final_dir}", flush=True)

    return telemetry_rows


def _copy_multimodal_processor_files(model_id: str, final_dir: Path) -> None:
    """Copy processor JSONs for VLM-wrapped base models (e.g. Gemma-3) for offline vLLM."""
    filenames = (
        "preprocessor_config.json",
        "processor_config.json",
        "image_processor_config.json",
    )
    src_dir = Path(model_id)
    if src_dir.is_dir():
        for fname in filenames:
            src_file = src_dir / fname
            if src_file.is_file() and not (final_dir / fname).exists():
                shutil.copy2(src_file, final_dir / fname)
        return

    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        return

    for fname in filenames:
        dst_file = final_dir / fname
        if dst_file.exists():
            continue
        try:
            cached = hf_hub_download(repo_id=model_id, filename=fname, local_files_only=True)
            if cached and Path(cached).is_file():
                shutil.copy2(cached, dst_file)
        except Exception:
            continue


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Full-parameter bfloat16 trainer for SFT, DFT, DFT-Bridge, Set-NLL, and Norm-SFT."
        )
    )
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--cache_path", type=str, required=True)
    parser.add_argument("--mode", type=str, required=True, choices=list(ALL_TRAIN_MODES))
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--set_source", type=str, default="fs_overlap", choices=list(SET_SOURCES))
    parser.add_argument("--tau_abs", type=float, default=0.05)
    parser.add_argument("--tau_rel", type=float, default=0.25)
    parser.add_argument("--k_max", type=int, default=8)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--global_batch_size", type=int, default=64)
    parser.add_argument("--micro_batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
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
        choices=sorted(DTYPE_MAP.keys()),
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype, device)

    print(
        f"[train:{args.mode}] Loading cache from {args.cache_path}",
        flush=True,
    )
    payload = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    raw_records = payload["records"]
    cache_meta = payload.get("metadata", {})
    print(
        f"[train:{args.mode}] Loaded {len(raw_records)} cached records "
        f"(cache model={cache_meta.get('model_id')}, mean_q0={cache_meta.get('mean_q0')})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    # Force EOS and special control tokens to strict singletons so 4-shot exemplar
    # separators (e.g. "\n\n---\n\n") can never suppress <eos> during Set-NLL training.
    force_singleton_ids = sorted(
        {
            int(x)
            for x in [
                cache_meta.get("eos_token_id"),
                getattr(tokenizer, "eos_token_id", None),
                *(getattr(tokenizer, "all_special_ids", None) or []),
            ]
            if x is not None and int(x) >= 0
        }
    )

    prepared_records, set_diagnostics = prepare_training_records(
        raw_records,
        mode=args.mode,
        set_source=args.set_source,
        tau_abs=args.tau_abs,
        tau_rel=args.tau_rel,
        k_max=args.k_max,
        force_singleton_ids=force_singleton_ids,
    )
    del raw_records, payload

    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_payload: dict[str, Any] = {
        **vars(args),
        "resolved_dtype": str(dtype),
        "n_records": len(prepared_records),
        "cache_metadata": cache_meta,
    }
    if set_diagnostics is not None:
        config_payload["set_diagnostics"] = set_diagnostics
    with (output_dir / "train_config.json").open("w", encoding="utf-8") as fh:
        json.dump(config_payload, fh, indent=2)

    train_loop(
        model=model,
        records=prepared_records,
        pad_token_id=int(tokenizer.pad_token_id),
        mode=args.mode,
        output_dir=output_dir,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        global_batch_size=args.global_batch_size,
        micro_batch_size=args.micro_batch_size,
        epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
        log_every=args.log_every,
        max_steps=args.max_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        device=device,
        tokenizer=tokenizer,
        save_final=True,
        set_source=args.set_source,
        tau_abs=args.tau_abs,
        tau_rel=args.tau_rel,
        k_max=args.k_max,
        _precomputed_set_diagnostics=set_diagnostics,
    )


if __name__ == "__main__":
    main()
