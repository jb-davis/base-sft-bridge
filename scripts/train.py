"""Full-parameter bfloat16 AdamW trainer for SFT, DFT, DFT-Bridge, PriFT, ASFT, Set-NLL, Set-KD, and Norm-SFT."""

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
    VALID_REF_LOSS_MODES,
    VALID_SET_LOSS_MODES,
    compute_asft_loss,
    compute_asft_token_losses,
    compute_set_loss,
    compute_weighted_sft_loss,
)
from src.sets import materialize_token_sets_with_stats

ALL_TRAIN_MODES: tuple[str, ...] = (
    "sft",
    "dft",
    "dft_bridge",
    "prift_prob",
    "prift_mass",
    "asft",
    "set_nll",
    "set_kd",
    "norm_sft",
)
assert set(ALL_TRAIN_MODES) == (VALID_LOSS_MODES | VALID_SET_LOSS_MODES | VALID_REF_LOSS_MODES)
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
    tau_y: float = 0.0,
    alpha_y: float = 0.0,
    chunk_size: int = 512,
    force_singleton_ids: Sequence[int] | None = None,
) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any] | None]:
    """Validate cache schema for ``mode`` and materialize per-example ``target_s_ids`` once.

    Supports both ``scripts/cache_sets.py`` and legacy ``scripts/cache_q0.py`` caches:
    - ``set_nll`` / ``set_kd`` / ``norm_sft``: requires ``set_source`` candidate dicts (or
      pre-materialized ``target_s_ids`` matching ``k_max``, plus ``target_s_weights`` for
      ``set_kd``), materializes ``[T_target, k_max]`` ``int32`` sets (and ``bfloat16``
      teacher weights for ``set_kd``) in bounded chunks to keep peak CPU RAM low, and
      returns global set & gating diagnostics.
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
        if isinstance(tau_y, bool) or not math.isfinite(float(tau_y)) or not (0.0 <= float(tau_y) <= 1.0):
            raise ValueError(f"tau_y must be a finite float in [0.0, 1.0], got {tau_y!r}.")
        if isinstance(alpha_y, bool) or not math.isfinite(float(alpha_y)) or float(alpha_y) < 0.0:
            raise ValueError(f"alpha_y must be a finite float >= 0.0, got {alpha_y!r}.")

        forced_clean = sorted({int(x) for x in (force_singleton_ids or []) if int(x) >= 0})

        if not records:
            return [], {
                "set_source": set_source,
                "tau_abs": float(tau_abs),
                "tau_rel": float(tau_rel),
                "k_max": int(k_max),
                "tau_y": float(tau_y),
                "alpha_y": float(alpha_y),
                "force_singleton_ids": forced_clean,
                "mean_set_size": 0.0,
                "singleton_frac": 0.0,
                "support_gated_frac": 0.0,
                "dominance_gated_frac": 0.0,
                "any_gated_frac": 0.0,
                "gold_dominated_open_frac": 0.0,
                "eos_forced_frac": 0.0,
                "total_target_tokens": 0,
            }

        has_any_pre = any("target_s_ids" in rec for rec in records)
        has_all_raw = all(
            set_source in rec and isinstance(rec[set_source], Mapping) for rec in records
        )

        # Use pre-materialized target_s_ids only when raw source dicts are absent and
        # all records supply valid target_s_ids matching k_max.
        if has_any_pre and not has_all_raw:
            if float(tau_y) > 0.0 or float(alpha_y) > 0.0:
                raise ValueError(
                    "Cannot apply tau_y/alpha_y gating to pre-materialized target_s_ids "
                    "without raw candidate source dicts and q0_probs."
                )
            forced_tensor = (
                torch.tensor(forced_clean, dtype=torch.int32) if forced_clean else None
            )
            prepared_pre: list[dict[str, torch.Tensor]] = []
            total_tokens = 0
            total_size = 0
            total_singletons = 0
            total_eos_forced = 0
            total_open = 0
            total_gold_dom_open = 0
            for idx, rec in enumerate(records):
                p_ids, t_ids = _validate_base_record_tensors(rec, idx)
                s_raw = rec.get("target_s_ids")
                if not isinstance(s_raw, torch.Tensor):
                    raise ValueError(
                        f"Record {idx} is missing a valid Tensor for 'target_s_ids'."
                    )
                s_ids = s_raw.to(dtype=torch.int32).clone()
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
                is_forced: torch.Tensor | None = None
                if forced_tensor is not None:
                    is_forced = torch.isin(
                        t_ids.to(device=s_ids.device, dtype=torch.int32),
                        forced_tensor.to(device=s_ids.device),
                    )
                    total_eos_forced += int(is_forced.sum().item())
                    if s_ids.shape[1] > 1 and bool(is_forced.any().item()):
                        s_ids[is_forced, 1:] = -1

                item_pre: dict[str, torch.Tensor] = {
                    "prompt_zs_ids": p_ids,
                    "target_ids": t_ids,
                    "target_s_ids": s_ids,
                }
                if mode == "set_kd":
                    w_raw = rec.get("target_s_weights")
                    if (
                        not isinstance(w_raw, torch.Tensor)
                        or not w_raw.is_floating_point()
                        or w_raw.shape != s_ids.shape
                    ):
                        raise ValueError(
                            f"Mode 'set_kd' with pre-materialized records requires floating-point "
                            f"'target_s_weights' matching shape {tuple(s_ids.shape)} on record {idx}."
                        )
                    w_bf16 = w_raw.to(dtype=torch.bfloat16).clone()
                    if is_forced is not None and bool(is_forced.any().item()):
                        w_bf16[is_forced] = 0.0
                        w_bf16[is_forced, 0] = 1.0
                    item_pre["target_s_weights"] = w_bf16
                    if s_ids.shape[1] > 1:
                        open_mask = (s_ids >= 0).sum(dim=-1) > 1
                        total_open += int(open_mask.sum().item())
                        w_f = w_bf16.float()
                        alt_max_w = torch.where(
                            s_ids[:, 1:] >= 0, w_f[:, 1:], torch.zeros_like(w_f[:, 1:])
                        ).amax(dim=-1)
                        total_gold_dom_open += int((open_mask & (w_f[:, 0] < alt_max_w)).sum().item())

                sizes = (s_ids >= 0).sum(dim=-1)
                total_tokens += int(sizes.numel())
                total_size += int(sizes.sum().item())
                total_singletons += int((sizes == 1).sum().item())
                prepared_pre.append(item_pre)
            denom = max(total_tokens, 1)
            return prepared_pre, {
                "set_source": set_source,
                "tau_abs": float(tau_abs),
                "tau_rel": float(tau_rel),
                "k_max": int(k_max),
                "tau_y": float(tau_y),
                "alpha_y": float(alpha_y),
                "force_singleton_ids": forced_clean,
                "mean_set_size": float(total_size) / float(denom),
                "singleton_frac": float(total_singletons) / float(denom),
                "support_gated_frac": 0.0,
                "dominance_gated_frac": 0.0,
                "any_gated_frac": 0.0,
                "gold_dominated_open_frac": (
                    float(total_gold_dom_open) / float(total_open) if total_open > 0 else 0.0
                ),
                "eos_forced_frac": float(total_eos_forced) / float(denom),
                "total_target_tokens": total_tokens,
            }

        # Validate every record's raw source schema and materialize in bounded chunks
        # so transient scratch stays small (~100 MB instead of multi-GB at 20k records).
        require_q0 = (float(tau_y) > 0.0) or (float(alpha_y) > 0.0) or (mode == "set_kd")
        if set_source == "fs_priv":
            all_have_priv_y = all(
                isinstance(rec.get("fs_priv"), Mapping)
                and isinstance(rec["fs_priv"].get("y_score"), torch.Tensor)
                for rec in records
            )
            if require_q0 and not all_have_priv_y:
                raise ValueError(
                    "set_source='fs_priv' cannot be used with mode='set_kd' or tau_y/alpha_y > 0 "
                    "because cached 'q0_probs' stores p_fs_blind(y*), not p_fs_priv(y*). "
                    "Use set_source='fs_blind' (exact) or 'fs_overlap' (conservative shrinkage), "
                    "or cache fs_priv['y_score']."
                )
            use_y_scores = all_have_priv_y
        else:
            all_have_q0 = all(rec.get("q0_probs") is not None for rec in records)
            use_y_scores = require_q0 or all_have_q0

        prepared_set: list[dict[str, torch.Tensor]] = []
        total_tokens = 0
        total_size = 0
        total_singletons = 0
        total_eos_forced = 0
        total_support_gated = 0
        total_dominance_gated = 0
        total_any_gated = 0
        total_open = 0
        total_gold_dom_open = 0
        expected_k_alt: int | None = None

        for start in range(0, len(records), chunk_size):
            chunk = records[start : start + chunk_size]
            chunk_p_ids: list[torch.Tensor] = []
            chunk_t_ids: list[torch.Tensor] = []
            chunk_q0: list[torch.Tensor] = []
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
                if use_y_scores:
                    y_raw = src_block.get("y_score") if set_source == "fs_priv" else rec.get("q0_probs")
                    y_field = f"{set_source}['y_score']" if set_source == "fs_priv" else "'q0_probs'"
                    if not isinstance(y_raw, torch.Tensor) or y_raw.ndim != 1 or y_raw.numel() != t_len:
                        raise ValueError(
                            f"Mode {mode!r} (tau_y={tau_y}, alpha_y={alpha_y}) requires valid 1D "
                            f"{y_field} matching target_ids length {t_len} on record {idx}, "
                            f"got {type(y_raw).__name__} with shape {getattr(y_raw, 'shape', None)}."
                        )
                    chunk_q0.append(y_raw)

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

            chunk_s_ids, chunk_s_weights, chunk_stats = materialize_token_sets_with_stats(
                target_ids=torch.cat(chunk_t_ids, dim=0),
                alt_ids=torch.cat(chunk_alt_ids, dim=0),
                alt_scores=torch.cat(chunk_alt_scores, dim=0),
                max_score=torch.cat(chunk_max_score, dim=0),
                tau_abs=tau_abs,
                tau_rel=tau_rel,
                k_max=k_max,
                force_singleton_ids=forced_clean,
                y_scores=torch.cat(chunk_q0, dim=0) if use_y_scores else None,
                tau_y=tau_y,
                alpha_y=alpha_y,
                return_weights=(mode == "set_kd"),
            )
            total_tokens += chunk_stats["total_tokens"]
            total_size += chunk_stats["total_size"]
            total_singletons += chunk_stats["total_singletons"]
            total_eos_forced += chunk_stats["eos_forced_count"]
            total_support_gated += chunk_stats["support_gated_count"]
            total_dominance_gated += chunk_stats["dominance_gated_count"]
            total_any_gated += chunk_stats["any_gated_count"]
            total_open += chunk_stats["open_count"]
            total_gold_dom_open += chunk_stats["gold_dominated_open_count"]

            split_s_ids = torch.split(chunk_s_ids, chunk_lengths, dim=0)
            if mode == "set_kd":
                assert chunk_s_weights is not None
                split_s_weights = torch.split(
                    chunk_s_weights.to(dtype=torch.bfloat16), chunk_lengths, dim=0
                )
                for p_ids, t_ids, s_ids_i, s_w_i in zip(
                    chunk_p_ids, chunk_t_ids, split_s_ids, split_s_weights
                ):
                    prepared_set.append(
                        {
                            "prompt_zs_ids": p_ids,
                            "target_ids": t_ids,
                            "target_s_ids": s_ids_i.clone(),
                            "target_s_weights": s_w_i.clone(),
                        }
                    )
            else:
                for p_ids, t_ids, s_ids_i in zip(chunk_p_ids, chunk_t_ids, split_s_ids):
                    prepared_set.append(
                        {
                            "prompt_zs_ids": p_ids,
                            "target_ids": t_ids,
                            "target_s_ids": s_ids_i.clone(),
                        }
                    )
            del chunk_s_ids, chunk_s_weights

        denom = max(total_tokens, 1)
        set_diagnostics = {
            "set_source": set_source,
            "tau_abs": float(tau_abs),
            "tau_rel": float(tau_rel),
            "k_max": int(k_max),
            "tau_y": float(tau_y),
            "alpha_y": float(alpha_y),
            "force_singleton_ids": forced_clean,
            "mean_set_size": float(total_size) / float(denom),
            "singleton_frac": float(total_singletons) / float(denom),
            "support_gated_frac": float(total_support_gated) / float(denom),
            "dominance_gated_frac": float(total_dominance_gated) / float(denom),
            "any_gated_frac": float(total_any_gated) / float(denom),
            "gold_dominated_open_frac": (
                float(total_gold_dom_open) / float(total_open) if total_open > 0 else 0.0
            ),
            "eos_forced_frac": float(total_eos_forced) / float(denom),
            "total_target_tokens": total_tokens,
        }
        return prepared_set, set_diagnostics

    # Weighted SFT / DFT / DFT-Bridge / PriFT modes
    all_have_q0 = bool(records) and all(rec.get("q0_probs") is not None for rec in records)
    prift_key = mode if mode in {"prift_prob", "prift_mass"} else None
    prepared_weighted: list[dict[str, Any]] = []
    for idx, rec in enumerate(records):
        p_ids, t_ids = _validate_base_record_tensors(rec, idx)
        q0 = rec.get("q0_probs")
        if mode == "dft_bridge" and q0 is None:
            raise ValueError(
                f"Mode 'dft_bridge' requires 'q0_probs' on every cached record, "
                f"but record {idx} is missing 'q0_probs'."
            )
        item: dict[str, Any] = {
            "prompt_zs_ids": p_ids,
            "target_ids": t_ids,
        }
        if prift_key is not None:
            pr_raw = rec.get(prift_key)
            if (
                not isinstance(pr_raw, torch.Tensor)
                or not pr_raw.is_floating_point()
                or pr_raw.ndim != 1
                or pr_raw.numel() != t_ids.numel()
            ):
                raise ValueError(
                    f"Mode {mode!r} requires 1D floating-point {prift_key!r} matching "
                    f"target_ids length {t_ids.numel()} on record {idx}, "
                    f"got {type(pr_raw).__name__} with shape {getattr(pr_raw, 'shape', None)} "
                    f"(build it first with scripts/cache_prift.py)."
                )
            pr_f32 = pr_raw.to(dtype=torch.float32)
            if not bool(torch.isfinite(pr_f32).all().item()):
                raise ValueError(f"Record {idx} contains non-finite values in {prift_key!r}.")
            if bool(((pr_f32 < 0.0) | (pr_f32 > 1.0)).any().item()):
                raise ValueError(
                    f"Record {idx} contains out-of-range values in {prift_key!r} (expected [0.0, 1.0])."
                )
            item["prift_scores"] = pr_f32
            item["prift_mode"] = mode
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
    prift_flags = [rec.get("prift_scores") is not None for rec in records]
    set_flags = [rec.get("target_s_ids") is not None for rec in records]
    weight_flags = [rec.get("target_s_weights") is not None for rec in records]
    if any(q0_flags) and not all(q0_flags):
        raise ValueError(
            "Mixed batch schema: some records include 'q0_probs' while others omit it."
        )
    if any(prift_flags) and not all(prift_flags):
        raise ValueError(
            "Mixed batch schema: some records include 'prift_scores' while others omit it."
        )
    if any(set_flags) and not all(set_flags):
        raise ValueError(
            "Mixed batch schema: some records include 'target_s_ids' while others omit it."
        )
    if any(weight_flags) and not all(weight_flags):
        raise ValueError(
            "Mixed batch schema: some records include 'target_s_weights' while others omit it."
        )
    has_q0 = all(q0_flags)
    has_prift = all(prift_flags)
    has_sets = all(set_flags)
    has_weights = all(weight_flags)
    if has_weights and not has_sets:
        raise ValueError(
            "Invalid batch schema: records include 'target_s_weights' without 'target_s_ids'."
        )

    parsed: list[
        tuple[
            torch.Tensor,
            torch.Tensor,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            torch.Tensor | None,
            int,
            int,
        ]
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

        prift_target: torch.Tensor | None = None
        if has_prift:
            pr_rec = rec["prift_scores"]
            if not isinstance(pr_rec, torch.Tensor) or not pr_rec.is_floating_point():
                raise ValueError(
                    f"Expected floating-point 'prift_scores' on record {idx}, "
                    f"got {type(pr_rec).__name__} ({getattr(pr_rec, 'dtype', None)})."
                )
            prift_target = pr_rec.to(dtype=torch.float32)
            if prift_target.ndim != 1 or prift_target.numel() != t_len:
                raise ValueError(
                    f"Mismatched target_ids ({t_len}) and prift_scores shape "
                    f"{tuple(prift_target.shape)}."
                )

        target_s_ids: torch.Tensor | None = None
        target_s_weights: torch.Tensor | None = None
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
            if has_weights:
                w_rec = rec["target_s_weights"]
                if not isinstance(w_rec, torch.Tensor) or not w_rec.is_floating_point():
                    raise ValueError(
                        f"Expected floating-point 'target_s_weights' on record {idx}, "
                        f"got {type(w_rec).__name__} ({getattr(w_rec, 'dtype', None)})."
                    )
                target_s_weights = w_rec.to(dtype=torch.bfloat16)
                if target_s_weights.shape != target_s_ids.shape:
                    raise ValueError(
                        f"Mismatched target_s_ids {tuple(target_s_ids.shape)} and "
                        f"target_s_weights shape {tuple(target_s_weights.shape)}."
                    )

        seq_len = p_len + t_len
        parsed.append(
            (
                prompt_ids,
                target_ids,
                q0_target,
                prift_target,
                target_s_ids,
                target_s_weights,
                p_len,
                seq_len,
            )
        )
        if seq_len > max_len:
            max_len = seq_len

    batch_input_ids = torch.full((batch_size, max_len), int(pad_token_id), dtype=torch.long)
    batch_attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    batch_labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
    batch_q0 = torch.zeros((batch_size, max_len), dtype=torch.float32) if has_q0 else None
    batch_prift = torch.zeros((batch_size, max_len), dtype=torch.float32) if has_prift else None
    batch_s_ids = (
        torch.full((batch_size, max_len, k_max), -1, dtype=torch.int32)
        if (has_sets and k_max is not None)
        else None
    )
    batch_s_weights = (
        torch.zeros((batch_size, max_len, k_max), dtype=torch.bfloat16)
        if (has_weights and k_max is not None)
        else None
    )

    for b, (p_ids, t_ids, q0_t, pr_t, t_s_ids, t_s_weights, p_len, seq_len) in enumerate(parsed):
        batch_input_ids[b, :p_len] = p_ids
        batch_input_ids[b, p_len:seq_len] = t_ids
        batch_attention_mask[b, :seq_len] = 1
        batch_labels[b, p_len:seq_len] = t_ids
        if batch_q0 is not None and q0_t is not None:
            batch_q0[b, p_len:seq_len] = q0_t
        if batch_prift is not None and pr_t is not None:
            batch_prift[b, p_len:seq_len] = pr_t
        if batch_s_ids is not None and t_s_ids is not None:
            batch_s_ids[b, p_len:seq_len, :] = t_s_ids
        if batch_s_weights is not None and t_s_weights is not None:
            batch_s_weights[b, p_len:seq_len, :] = t_s_weights

    out: dict[str, torch.Tensor | None] = {
        "input_ids": batch_input_ids,
        "attention_mask": batch_attention_mask,
        "labels": batch_labels,
        "q0_probs": batch_q0,
    }
    if batch_prift is not None:
        out["prift_scores"] = batch_prift
    if batch_s_ids is not None:
        out["s_ids"] = batch_s_ids
    if batch_s_weights is not None:
        out["s_weights"] = batch_s_weights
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


def _get_backbone(model: Any) -> Any | None:
    """Return the inner transformer backbone emitting ``last_hidden_state`` (bypassing ``lm_head``)."""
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
    """Return True iff backbone + chunked ``lm_head`` matches full ``model.forward()`` exactly."""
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


def _canonicalize_device(dev: torch.device) -> torch.device:
    """Resolve bare ``cuda`` to ``cuda:<current_device>`` so device equality is exact."""
    if dev.type == "cuda" and dev.index is None and torch.cuda.is_available():
        return torch.device("cuda", torch.cuda.current_device())
    return dev


def _resolve_ref_device(ref_device: torch.device | str | None, device: torch.device) -> torch.device:
    """Resolve and validate frozen reference model device: ``auto`` uses a second GPU when available."""
    dev = _canonicalize_device(device)
    if ref_device is None or (isinstance(ref_device, str) and ref_device.strip().lower() == "auto"):
        if dev.type == "cuda" and torch.cuda.device_count() >= 2:
            cur_idx = dev.index if dev.index is not None else 0
            alt_idx = 1 if cur_idx == 0 else 0
            return torch.device("cuda", alt_idx)
        return dev
    try:
        resolved = _canonicalize_device(torch.device(ref_device))
    except (RuntimeError, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid --ref_device {ref_device!r}: {exc}") from exc
    if resolved.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError(f"Requested CUDA --ref_device {ref_device!r}, but CUDA is unavailable.")
        if resolved.index is not None and not (0 <= resolved.index < torch.cuda.device_count()):
            raise ValueError(
                f"Requested --ref_device {ref_device!r} out of range for "
                f"{torch.cuda.device_count()} visible CUDA device(s)."
            )
    return resolved


def _compute_and_backward_asft_microbatch(
    *,
    model: torch.nn.Module,
    ref_model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    labels: torch.Tensor,
    step_total_tokens: int,
    kl_weight: float,
    chunk_tokens: int,
    device: torch.device,
    ref_device: torch.device,
    q0_probs: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Run exact ASFT forward + backward for one microbatch with global-batch token scaling.

    When both ``model`` and ``ref_model`` expose a clean ``backbone`` + ``lm_head`` split
    (Llama, Qwen3, Gemma-3 causal & VLM), invokes the inner backbones directly (bypassing
    full-sequence ``lm_head`` materialization completely), shifts hidden states & labels
    before filtering to valid target tokens, and loops over ``chunk_tokens`` slices so peak
    logit memory stays O(chunk_tokens * V) and cross-GPU transfers only move ``[chunk, V]``
    in native dtype with zero per-chunk host syncs.
    Falls back to full-logits :func:`compute_asft_loss` for PEFT or non-split models.
    """
    device = _canonicalize_device(device)
    ref_device = _canonicalize_device(ref_device)
    shift_labels = labels[:, 1:]
    valid_mask = shift_labels != -100
    flat_idx = valid_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)
    n_valid = int(flat_idx.numel())
    if n_valid == 0:
        return torch.zeros((), dtype=torch.float32, device=device), {
            "dft_loss": 0.0,
            "kl_div": 0.0,
            "nll_unweighted": 0.0,
            "mean_p_zs": 0.0,
            "mean_q0": 0.0,
            "mean_weight": 0.0,
            "frac_weight_lt_005": 0.0,
        }

    mean_q0_val = 0.0
    if q0_probs is not None:
        with torch.no_grad():
            q0_sel = q0_probs[:, 1:].reshape(-1).index_select(0, flat_idx.to(q0_probs.device))
            mean_q0_val = float(q0_sel.float().mean().item())

    inv_global = 1.0 / float(max(step_total_tokens, 1))
    if _supports_backbone_lm_head_split(model) and _supports_backbone_lm_head_split(ref_model):
        stu_backbone = _get_backbone(model)
        ref_backbone = _get_backbone(ref_model)
        assert stu_backbone is not None and ref_backbone is not None
        stu_lm_head = model.get_output_embeddings()
        ref_lm_head = ref_model.get_output_embeddings()
        stu_softcap = _get_final_logit_softcapping(model)
        ref_softcap = _get_final_logit_softcapping(ref_model)

        y_sel = shift_labels.reshape(-1).index_select(0, flat_idx)
        # Validate target bounds once per microbatch (not per chunk).
        lm_w = getattr(stu_lm_head, "weight", None)
        vocab_size_hint = int(lm_w.shape[0]) if isinstance(lm_w, torch.Tensor) and lm_w.ndim == 2 else None
        if vocab_size_hint is not None:
            if bool(((y_sel < 0) | (y_sel >= vocab_size_hint)).any().item()):
                raise ValueError(
                    f"Target IDs out of vocab range [0, {vocab_size_hint}): "
                    f"min={int(y_sel.min().item())}, max={int(y_sel.max().item())}."
                )

        # 1) Student backbone forward (bypasses full-sequence lm_head completely)
        stu_out = stu_backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        stu_hidden = stu_out.last_hidden_state  # [B, L, H]
        # Causal shift BEFORE filtering to valid target tokens
        h_stu_sel = stu_hidden[:, :-1, :].reshape(-1, stu_hidden.shape[-1]).index_select(0, flat_idx)
        del stu_out, stu_hidden

        # 2) Frozen reference backbone forward on ref_device (also bypasses full-sequence lm_head)
        with torch.no_grad():
            if ref_device == device:
                ref_ids, ref_mask, ref_flat_idx = input_ids, attention_mask, flat_idx
            else:
                ref_ids = input_ids.to(ref_device, non_blocking=True)
                ref_mask = attention_mask.to(ref_device, non_blocking=True)
                ref_flat_idx = flat_idx.to(ref_device, non_blocking=True)
            ref_out = ref_backbone(
                input_ids=ref_ids,
                attention_mask=ref_mask,
                use_cache=False,
            )
            ref_hidden = ref_out.last_hidden_state  # [B, L, H_ref]
            h_ref_sel = (
                ref_hidden[:, :-1, :].reshape(-1, ref_hidden.shape[-1]).index_select(0, ref_flat_idx)
            )
            del ref_out, ref_hidden
            if ref_device != device:
                del ref_ids, ref_mask, ref_flat_idx

        grad_h_stu = torch.empty_like(h_stu_sel)

        loss_sum_t = torch.zeros((), dtype=torch.float32, device=device)
        dft_sum_t = torch.zeros((), dtype=torch.float32, device=device)
        kl_sum_t = torch.zeros((), dtype=torch.float32, device=device)
        nll_sum_t = torch.zeros((), dtype=torch.float32, device=device)
        p_zs_sum_t = torch.zeros((), dtype=torch.float32, device=device)
        w_lt_005_sum_t = torch.zeros((), dtype=torch.float32, device=device)

        # 3) Chunked lm_head + exact float32 forward KL backward (O(chunk_tokens * V), zero per-chunk syncs)
        for start in range(0, n_valid, chunk_tokens):
            end = min(start + chunk_tokens, n_valid)
            h_c = h_stu_sel[start:end].detach().requires_grad_(True)
            stu_logits_c = stu_lm_head(h_c)
            if stu_softcap is not None:
                stu_logits_c = torch.tanh(stu_logits_c.float() / stu_softcap) * stu_softcap

            with torch.no_grad():
                ref_logits_c = ref_lm_head(h_ref_sel[start:end])
                # Transfer native dtype (e.g. bfloat16) across PCIe before any float32 softcap cast.
                if ref_device != device:
                    ref_logits_c = ref_logits_c.to(device, non_blocking=True)
                if ref_softcap is not None:
                    ref_logits_c = torch.tanh(ref_logits_c.float() / ref_softcap) * ref_softcap

            tok_losses, c_sums = compute_asft_token_losses(
                stu_logits_c,
                ref_logits_c,
                y_sel[start:end],
                kl_weight=kl_weight,
                validate_inputs=False,
            )
            chunk_sum = tok_losses.sum()
            scaled_chunk = chunk_sum * inv_global
            scaled_chunk.backward()

            assert h_c.grad is not None
            grad_h_stu[start:end] = h_c.grad

            loss_sum_t = loss_sum_t + chunk_sum.detach().float()
            dft_sum_t = dft_sum_t + c_sums["dft_sum"].float()
            kl_sum_t = kl_sum_t + c_sums["kl_sum"].float()
            nll_sum_t = nll_sum_t + c_sums["nll_sum"].float()
            p_zs_sum_t = p_zs_sum_t + c_sums["p_zs_sum"].float()
            w_lt_005_sum_t = w_lt_005_sum_t + c_sums["w_lt_005_sum"].float()

            del h_c, stu_logits_c, ref_logits_c, tok_losses, chunk_sum, scaled_chunk, c_sums

        del h_ref_sel, y_sel
        if h_stu_sel.requires_grad:
            h_stu_sel.backward(grad_h_stu)
        del h_stu_sel, grad_h_stu

        denom = float(n_valid)
        vals = torch.stack(
            [loss_sum_t, dft_sum_t, kl_sum_t, nll_sum_t, p_zs_sum_t, w_lt_005_sum_t]
        ).tolist()
        if not math.isfinite(float(vals[0])):
            raise ValueError("Non-finite ASFT loss detected in chunked microbatch.")
        metrics = {
            "dft_loss": float(vals[1]) / denom,
            "kl_div": float(vals[2]) / denom,
            "nll_unweighted": float(vals[3]) / denom,
            "mean_p_zs": float(vals[4]) / denom,
            "mean_q0": mean_q0_val,
            "mean_weight": float(vals[4]) / denom,
            "frac_weight_lt_005": float(vals[5]) / denom,
        }
        return loss_sum_t * inv_global, metrics

    # Fallback path for PEFT or custom models without a standard backbone/lm_head split
    outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    with torch.no_grad():
        if ref_device == device:
            ref_out = ref_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
            ref_logits = ref_out.logits
        else:
            ref_out = ref_model(
                input_ids=input_ids.to(ref_device, non_blocking=True),
                attention_mask=attention_mask.to(ref_device, non_blocking=True),
                use_cache=False,
            )
            ref_logits = ref_out.logits.to(device, non_blocking=True)
    mb_loss, metrics = compute_asft_loss(
        logits=outputs.logits,
        ref_logits=ref_logits,
        labels=labels,
        kl_weight=kl_weight,
    )
    metrics["mean_q0"] = mean_q0_val
    token_weight = float(n_valid) * inv_global
    if mb_loss.requires_grad:
        (mb_loss * token_weight).backward()
    scaled_loss_t = mb_loss.detach().float() * token_weight
    del outputs, ref_out, ref_logits, mb_loss
    return scaled_loss_t, metrics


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
    tau_y: float = 0.0,
    alpha_y: float = 0.0,
    prift_tau: float = 0.5,
    asft_kl_weight: float = 0.05,
    asft_chunk_tokens: int = 256,
    ref_model: torch.nn.Module | None = None,
    ref_device: torch.device | str | None = None,
    precomputed_set_diagnostics: Mapping[str, Any] | None = None,
    _precomputed_set_diagnostics: Mapping[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run deterministic full-parameter training over cached records."""
    if mode not in ALL_TRAIN_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; choose from {list(ALL_TRAIN_MODES)}.")
    if (
        isinstance(prift_tau, bool)
        or not math.isfinite(float(prift_tau))
        or not (0.0 <= float(prift_tau) <= 1.0)
    ):
        raise ValueError(f"prift_tau must be a finite float in [0.0, 1.0], got {prift_tau!r}.")
    if (
        isinstance(asft_kl_weight, bool)
        or not math.isfinite(float(asft_kl_weight))
        or float(asft_kl_weight) < 0.0
    ):
        raise ValueError(
            f"asft_kl_weight must be a finite float >= 0.0, got {asft_kl_weight!r}."
        )
    if isinstance(asft_chunk_tokens, bool) or int(asft_chunk_tokens) < 1:
        raise ValueError(f"asft_chunk_tokens must be >= 1, got {asft_chunk_tokens!r}.")
    if mode == "asft":
        if ref_model is None:
            raise ValueError("mode='asft' requires a frozen ref_model.")
        if ref_model is model:
            raise ValueError("ref_model must be a separate frozen copy, not the trainable model itself.")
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
    effective_precomp = (
        precomputed_set_diagnostics
        if precomputed_set_diagnostics is not None
        else _precomputed_set_diagnostics
    )
    if effective_precomp is not None and is_set_mode:
        prepared_records = list(records)
        set_diagnostics: dict[str, Any] | None = dict(effective_precomp)
    elif effective_precomp is not None and not is_set_mode:
        raise ValueError("precomputed_set_diagnostics is only valid for set loss modes.")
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
        # If records already contain pre-prepared 'prift_scores', verify mode & tensor invariants.
        has_any_prift_scores = any(r.get("prift_scores") is not None for r in records)
        if mode in {"prift_prob", "prift_mass"} and has_any_prift_scores:
            if not all(r.get("prift_scores") is not None for r in records):
                raise ValueError(
                    "Mixed PriFT record schema: some records include 'prift_scores' while others omit it."
                )
            all_have_q0_pre = all(r.get("q0_probs") is not None for r in records)
            validated_pre: list[dict[str, Any]] = []
            for idx, r in enumerate(records):
                rec_mode = r.get("prift_mode")
                if rec_mode is not None and rec_mode != mode:
                    raise ValueError(
                        f"Record {idx} was prepared for mode={rec_mode!r}, cannot pass to mode={mode!r}."
                    )
                p_ids, t_ids = _validate_base_record_tensors(r, idx)
                pr_raw = r["prift_scores"]
                if (
                    not isinstance(pr_raw, torch.Tensor)
                    or not pr_raw.is_floating_point()
                    or pr_raw.ndim != 1
                    or pr_raw.numel() != t_ids.numel()
                ):
                    raise ValueError(
                        f"Pre-prepared record {idx} requires 1D floating-point 'prift_scores' matching "
                        f"target_ids length {t_ids.numel()}, got {type(pr_raw).__name__} "
                        f"({getattr(pr_raw, 'dtype', None)}, shape={getattr(pr_raw, 'shape', None)})."
                    )
                pr_f32 = pr_raw.to(dtype=torch.float32)
                if not bool(torch.isfinite(pr_f32).all().item()):
                    raise ValueError(f"Pre-prepared record {idx} contains non-finite 'prift_scores'.")
                if bool(((pr_f32 < 0.0) | (pr_f32 > 1.0)).any().item()):
                    raise ValueError(
                        f"Pre-prepared record {idx} contains out-of-range 'prift_scores' (expected [0.0, 1.0])."
                    )
                out_item: dict[str, Any] = {
                    "prompt_zs_ids": p_ids,
                    "target_ids": t_ids,
                    "prift_scores": pr_f32,
                    "prift_mode": mode,
                }
                if all_have_q0_pre:
                    q0 = r["q0_probs"]
                    if not isinstance(q0, torch.Tensor) or q0.ndim != 1 or q0.numel() != t_ids.numel():
                        raise ValueError(
                            f"Pre-prepared record {idx} q0_probs shape {getattr(q0, 'shape', None)} "
                            f"does not match target_ids length {t_ids.numel()}."
                        )
                    out_item["q0_probs"] = q0
                validated_pre.append(out_item)
            prepared_records = validated_pre
            set_diagnostics = None
        else:
            prepared_records, set_diagnostics = prepare_training_records(
                records,
                mode=mode,
                set_source=set_source,
                tau_abs=tau_abs,
                tau_rel=tau_rel,
                k_max=k_max,
                tau_y=tau_y,
                alpha_y=alpha_y,
                force_singleton_ids=loop_singleton_ids,
            )

    if set_diagnostics is not None:
        print(
            f"[train:{mode}] Materialized sets: source={set_diagnostics['set_source']} "
            f"tau_abs={set_diagnostics['tau_abs']} tau_rel={set_diagnostics['tau_rel']} "
            f"k_max={set_diagnostics['k_max']} "
            f"tau_y={set_diagnostics.get('tau_y', 0.0)} alpha_y={set_diagnostics.get('alpha_y', 0.0)} "
            f"mean_set_size={set_diagnostics['mean_set_size']:.4f} "
            f"singleton_frac={set_diagnostics['singleton_frac']:.4f} "
            f"sup_gate={set_diagnostics.get('support_gated_frac', 0.0):.4f} "
            f"dom_gate={set_diagnostics.get('dominance_gated_frac', 0.0):.4f} "
            f"gold_dom_open={set_diagnostics.get('gold_dominated_open_frac', 0.0):.4f} "
            f"eos_forced={set_diagnostics.get('eos_forced_frac', 0.0):.4f}",
            flush=True,
        )

    set_seed(seed)
    device = _canonicalize_device(torch.device(device))
    model.to(device)
    if hasattr(model, "config"):
        model.config.use_cache = False
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.train()

    resolved_ref_device: torch.device | None = None
    if mode == "asft":
        assert ref_model is not None
        resolved_ref_device = _resolve_ref_device(ref_device, device)
        ref_model.to(resolved_ref_device)
        if hasattr(ref_model, "config"):
            ref_model.config.use_cache = False
        ref_model.eval()
        for param in ref_model.parameters():
            param.requires_grad_(False)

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
                if mode == "set_kd":
                    agg_metrics["kl_set"] = 0.0
                    agg_metrics["mean_q_entropy"] = 0.0
            else:
                agg_metrics = {
                    "nll_unweighted": 0.0,
                    "mean_p_zs": 0.0,
                    "mean_q0": 0.0,
                    "mean_weight": 0.0,
                    "frac_weight_lt_005": 0.0,
                }
                if mode == "asft":
                    agg_metrics["dft_loss"] = 0.0
                    agg_metrics["kl_div"] = 0.0

            for mb, mb_tokens in zip(micro_batches, micro_token_counts):
                if mb_tokens == 0:
                    continue
                assert mb["input_ids"] is not None
                assert mb["attention_mask"] is not None
                assert mb["labels"] is not None

                input_ids = mb["input_ids"].to(device, non_blocking=True)
                attention_mask = mb["attention_mask"].to(device, non_blocking=True)
                labels = mb["labels"].to(device, non_blocking=True)
                token_weight = float(mb_tokens) / float(step_total_tokens)

                if mode == "asft":
                    assert ref_model is not None and resolved_ref_device is not None
                    scaled_mb_loss_t, mb_metrics = _compute_and_backward_asft_microbatch(
                        model=model,
                        ref_model=ref_model,
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        labels=labels,
                        step_total_tokens=step_total_tokens,
                        kl_weight=float(asft_kl_weight),
                        chunk_tokens=int(asft_chunk_tokens),
                        device=device,
                        ref_device=resolved_ref_device,
                        q0_probs=mb.get("q0_probs"),
                    )
                    agg_loss_t = agg_loss_t + scaled_mb_loss_t
                    del scaled_mb_loss_t, input_ids, attention_mask, labels
                else:
                    outputs = model(
                        input_ids=input_ids,
                        attention_mask=attention_mask,
                        use_cache=False,
                    )

                    if is_set_mode:
                        assert mb.get("s_ids") is not None
                        s_ids = mb["s_ids"].to(device, non_blocking=True)
                        s_weights_cpu = mb.get("s_weights")
                        s_weights = (
                            s_weights_cpu.to(device, non_blocking=True)
                            if s_weights_cpu is not None
                            else None
                        )
                        mb_loss, mb_metrics = compute_set_loss(
                            logits=outputs.logits,
                            labels=labels,
                            s_ids=s_ids,
                            mode=mode,
                            s_weights=s_weights,
                        )
                        del s_ids, s_weights
                    else:
                        q0_tensor = mb["q0_probs"]
                        q0_probs = (
                            q0_tensor.to(device, non_blocking=True)
                            if q0_tensor is not None
                            else None
                        )
                        prift_tensor = mb.get("prift_scores")
                        prift_scores = (
                            prift_tensor.to(device, non_blocking=True)
                            if prift_tensor is not None
                            else None
                        )
                        mb_loss, mb_metrics = compute_weighted_sft_loss(
                            logits=outputs.logits,
                            labels=labels,
                            q0_probs=q0_probs,
                            mode=mode,
                            prift_scores=prift_scores,
                            prift_tau=prift_tau,
                        )
                        del q0_probs, prift_scores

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
                    kd_extra = (
                        f" kl={agg_metrics['kl_set']:.4f} H_q={agg_metrics['mean_q_entropy']:.3f}"
                        if mode == "set_kd"
                        else ""
                    )
                    print(
                        f"[train:{mode}] step={global_step}/{total_steps} "
                        f"epoch={row['epoch']:.2f} lr={current_lr:.2e} "
                        f"loss={agg_loss:.4f}{kd_extra} nll={agg_metrics['nll_unweighted']:.4f} "
                        f"M_t={agg_metrics['mean_M_t']:.3f} p_y={agg_metrics['mean_p_ystar']:.3f} "
                        f"alt_share={agg_metrics['alt_mass_share']:.3f} "
                        f"|S|={agg_metrics['mean_set_size']:.2f} "
                        f"sing={agg_metrics['singleton_frac']:.3f} "
                        f"gnorm={grad_norm:.2f} ({step_time:.2f}s)",
                        flush=True,
                    )
                else:
                    asft_extra = (
                        f" dft={agg_metrics['dft_loss']:.4f} kl={agg_metrics['kl_div']:.4f}"
                        if mode == "asft"
                        else ""
                    )
                    print(
                        f"[train:{mode}] step={global_step}/{total_steps} "
                        f"epoch={row['epoch']:.2f} lr={current_lr:.2e} "
                        f"loss={agg_loss:.4f}{asft_extra} nll={agg_metrics['nll_unweighted']:.4f} "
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
            "Full-parameter bfloat16 trainer for SFT, DFT, DFT-Bridge, PriFT, ASFT, Set-NLL, Set-KD, and Norm-SFT."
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
    parser.add_argument("--tau_y", type=float, default=0.0)
    parser.add_argument("--alpha_y", type=float, default=0.0)
    parser.add_argument("--prift_tau", type=float, default=0.5)
    parser.add_argument("--asft_kl_weight", type=float, default=0.05)
    parser.add_argument("--asft_chunk_tokens", type=int, default=256)
    parser.add_argument("--ref_device", type=str, default="auto")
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
    if (
        isinstance(args.prift_tau, bool)
        or not math.isfinite(float(args.prift_tau))
        or not (0.0 <= float(args.prift_tau) <= 1.0)
    ):
        raise ValueError(f"--prift_tau must be a finite float in [0.0, 1.0], got {args.prift_tau!r}.")
    if (
        isinstance(args.asft_kl_weight, bool)
        or not math.isfinite(float(args.asft_kl_weight))
        or float(args.asft_kl_weight) < 0.0
    ):
        raise ValueError(
            f"--asft_kl_weight must be a finite float >= 0.0, got {args.asft_kl_weight!r}."
        )
    if int(args.asft_chunk_tokens) < 1:
        raise ValueError(
            f"--asft_chunk_tokens must be >= 1, got {args.asft_chunk_tokens!r}."
        )
    device = _canonicalize_device(torch.device(args.device))
    dtype = resolve_dtype(args.dtype, device)
    resolved_ref_device: torch.device | None = (
        _resolve_ref_device(args.ref_device, device) if args.mode == "asft" else None
    )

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
        tau_y=args.tau_y,
        alpha_y=args.alpha_y,
        force_singleton_ids=force_singleton_ids,
    )
    del raw_records, payload

    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype)
    ref_model: torch.nn.Module | None = None
    if args.mode == "asft":
        assert resolved_ref_device is not None
        print(
            f"[train:asft] Loading frozen reference model {args.model_id} on {resolved_ref_device} "
            f"({dtype}, kl_weight={args.asft_kl_weight}, chunk_tokens={args.asft_chunk_tokens})",
            flush=True,
        )
        ref_model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    config_payload: dict[str, Any] = {
        **vars(args),
        "resolved_dtype": str(dtype),
        "resolved_ref_device": str(resolved_ref_device) if resolved_ref_device is not None else None,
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
        tau_y=args.tau_y,
        alpha_y=args.alpha_y,
        prift_tau=args.prift_tau,
        asft_kl_weight=args.asft_kl_weight,
        asft_chunk_tokens=args.asft_chunk_tokens,
        ref_model=ref_model,
        ref_device=resolved_ref_device,
        precomputed_set_diagnostics=set_diagnostics,
    )


if __name__ == "__main__":
    main()
