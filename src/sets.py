"""Pure-PyTorch candidate token set materialization and diagnostics."""

from __future__ import annotations

from typing import Sequence

import torch


def materialize_token_sets(
    target_ids: torch.Tensor,
    alt_ids: torch.Tensor,
    alt_scores: torch.Tensor,
    max_score: torch.Tensor,
    tau_abs: float = 0.05,
    tau_rel: float = 0.25,
    k_max: int = 8,
    assume_unique: bool = False,
    force_singleton_ids: Sequence[int] | None = None,
) -> torch.Tensor:
    """Materialize padded candidate token sets ``s_ids`` of shape ``[..., k_max]`` (``int32``).

    Column ``0`` is always the reference token ``y_star`` (``target_ids``).
    Columns ``1..k_max-1`` contain distinct non-reference alternatives from ``alt_ids``
    that satisfy ``alt_scores >= max(tau_abs, tau_rel * max_score)`` (with ``-1`` padding).
    If any position has ``target_ids < 0`` (e.g., ``-100`` padding), the entire row is ``-1``.
    If ``force_singleton_ids`` is given (e.g., ``[eos_token_id]``), any position where
    ``y_star`` is in ``force_singleton_ids`` admits zero alternatives so termination/control
    tokens always receive exact SFT supervision.
    """
    if k_max < 1:
        raise ValueError(f"k_max must be >= 1, got {k_max}.")
    if alt_ids.ndim != target_ids.ndim + 1 or alt_ids.shape[:-1] != target_ids.shape:
        raise ValueError(
            f"Expected alt_ids shape (*target_ids.shape, K_alt)={(*target_ids.shape, 'K_alt')}, "
            f"got {tuple(alt_ids.shape)}."
        )
    if alt_scores.shape != alt_ids.shape:
        raise ValueError(
            f"Expected alt_scores shape {tuple(alt_ids.shape)}, got {tuple(alt_scores.shape)}."
        )
    if max_score.shape != target_ids.shape:
        raise ValueError(
            f"Expected max_score shape {tuple(target_ids.shape)}, got {tuple(max_score.shape)}."
        )

    device = target_ids.device
    base_shape = target_ids.shape
    y_star = target_ids.to(device=device, dtype=torch.int32)
    valid_pos = y_star >= 0

    col0 = torch.where(valid_pos, y_star, torch.full_like(y_star, -1)).unsqueeze(-1)
    n_alt_slots = k_max - 1
    if n_alt_slots == 0:
        return col0

    alt_ids_i32 = alt_ids.to(device=device, dtype=torch.int32)
    scores_f = alt_scores.to(device=device, dtype=torch.float32)
    max_f = max_score.to(device=device, dtype=torch.float32).unsqueeze(-1)

    threshold = torch.clamp(max_f * float(tau_rel), min=float(tau_abs))

    # Defense-in-depth: never allow y_star or negative IDs in columns 1:,
    # and enforce both absolute and relative score thresholds.
    allow_alts = valid_pos
    if force_singleton_ids:
        forced_vals = sorted({int(x) for x in force_singleton_ids if int(x) >= 0})
        if forced_vals:
            forced_tensor = torch.tensor(forced_vals, device=device, dtype=torch.int32)
            is_forced = torch.isin(y_star, forced_tensor)
            allow_alts = allow_alts & (~is_forced)

    admitted = (
        allow_alts.unsqueeze(-1)
        & (alt_ids_i32 >= 0)
        & (alt_ids_i32 != y_star.unsqueeze(-1))
        & (scores_f >= threshold)
    )

    # Sort admitted alternatives to the front in descending score order so columns 1..m
    # are tightly packed and unused slots are -1 padded.
    sort_key = torch.where(admitted, scores_f, torch.full_like(scores_f, float("-inf")))
    order = torch.argsort(sort_key, dim=-1, descending=True, stable=True)

    sorted_ids = torch.gather(alt_ids_i32, dim=-1, index=order)
    sorted_admitted = torch.gather(admitted, dim=-1, index=order)
    filtered_ids = torch.where(
        sorted_admitted,
        sorted_ids,
        torch.full_like(sorted_ids, -1),
    )

    # Branchless deduplication within alt_ids (no host-device .any() sync on GPU).
    k_alt = filtered_ids.shape[-1]
    if not assume_unique and k_alt > 1:
        eq_matrix = (filtered_ids.unsqueeze(-1) == filtered_ids.unsqueeze(-2)) & (
            filtered_ids.unsqueeze(-1) >= 0
        )
        strict_lower = torch.tril(
            torch.ones((k_alt, k_alt), dtype=torch.bool, device=device),
            diagonal=-1,
        )
        is_dup = (eq_matrix & strict_lower).any(dim=-1)
        filtered_ids = torch.where(
            is_dup,
            torch.full_like(filtered_ids, -1),
            filtered_ids,
        )
        still_valid = filtered_ids >= 0
        repack_order = torch.argsort(
            still_valid.to(dtype=torch.int8),
            dim=-1,
            descending=True,
            stable=True,
        )
        filtered_ids = torch.gather(filtered_ids, dim=-1, index=repack_order)

    if k_alt >= n_alt_slots:
        alt_cols = filtered_ids[..., :n_alt_slots]
    else:
        pad = torch.full(
            (*base_shape, n_alt_slots - k_alt),
            -1,
            dtype=torch.int32,
            device=device,
        )
        alt_cols = torch.cat([filtered_ids, pad], dim=-1)

    return torch.cat([col0, alt_cols], dim=-1)
