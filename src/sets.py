"""Pure-PyTorch candidate token set materialization, gating, and diagnostics."""

from __future__ import annotations

import math
from typing import Sequence

import torch


def _validate_gate_params(
    *,
    tau_y: float,
    alpha_y: float,
    return_weights: bool,
    y_scores: torch.Tensor | None,
    target_shape: torch.Size,
) -> None:
    if isinstance(tau_y, bool) or not math.isfinite(float(tau_y)) or not (0.0 <= float(tau_y) <= 1.0):
        raise ValueError(f"tau_y must be a finite float in [0.0, 1.0], got {tau_y!r}.")
    if isinstance(alpha_y, bool) or not math.isfinite(float(alpha_y)) or float(alpha_y) < 0.0:
        raise ValueError(f"alpha_y must be a finite float >= 0.0, got {alpha_y!r}.")
    if (float(tau_y) > 0.0 or float(alpha_y) > 0.0 or return_weights) and y_scores is None:
        raise ValueError(
            "y_scores must be provided when tau_y > 0.0, alpha_y > 0.0, or return_weights=True."
        )
    if y_scores is not None and y_scores.shape != target_shape:
        raise ValueError(
            f"Expected y_scores shape {tuple(target_shape)}, got {tuple(y_scores.shape)}."
        )


def _materialize_sets_internal(
    target_ids: torch.Tensor,
    alt_ids: torch.Tensor,
    alt_scores: torch.Tensor,
    max_score: torch.Tensor,
    *,
    tau_abs: float = 0.05,
    tau_rel: float = 0.25,
    k_max: int = 8,
    assume_unique: bool = False,
    force_singleton_ids: Sequence[int] | None = None,
    y_scores: torch.Tensor | None = None,
    tau_y: float = 0.0,
    alpha_y: float = 0.0,
    return_weights: bool = False,
    return_stats: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, int] | None]:
    """Core set materialization with post-admission gating and optional weights/stats."""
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
    _validate_gate_params(
        tau_y=tau_y,
        alpha_y=alpha_y,
        return_weights=return_weights,
        y_scores=y_scores,
        target_shape=target_ids.shape,
    )

    device = target_ids.device
    base_shape = target_ids.shape
    y_star = target_ids.to(device=device, dtype=torch.int32)
    valid_pos = y_star >= 0

    y_f: torch.Tensor | None = None
    if y_scores is not None:
        y_f = y_scores.to(device=device, dtype=torch.float32)
        if bool((valid_pos & (~torch.isfinite(y_f) | (y_f < 0.0))).any().item()):
            raise ValueError("y_scores must be finite and non-negative on all valid target positions.")

    is_forced = torch.zeros(base_shape, dtype=torch.bool, device=device)
    if force_singleton_ids:
        forced_vals = sorted({int(x) for x in force_singleton_ids if int(x) >= 0})
        if forced_vals:
            forced_tensor = torch.tensor(forced_vals, device=device, dtype=torch.int32)
            is_forced = valid_pos & torch.isin(y_star, forced_tensor)

    col0 = torch.where(valid_pos, y_star, torch.full_like(y_star, -1)).unsqueeze(-1)
    n_alt_slots = k_max - 1
    if n_alt_slots == 0:
        s_ids = col0
        s_weights: torch.Tensor | None = None
        if return_weights:
            s_weights = torch.where(
                valid_pos,
                torch.ones(base_shape, dtype=torch.float32, device=device),
                torch.zeros(base_shape, dtype=torch.float32, device=device),
            ).unsqueeze(-1)
        stats: dict[str, int] | None = None
        if return_stats:
            n_valid = int(valid_pos.sum().item())
            stats = {
                "total_tokens": n_valid,
                "total_size": n_valid,
                "total_singletons": n_valid,
                "eos_forced_count": int(is_forced.sum().item()),
                "support_gated_count": 0,
                "dominance_gated_count": 0,
                "any_gated_count": 0,
                "open_count": 0,
                "gold_dominated_open_count": 0,
            }
        return s_ids, s_weights, stats

    alt_ids_i32 = alt_ids.to(device=device, dtype=torch.int32)
    scores_f = alt_scores.to(device=device, dtype=torch.float32)
    max_f = max_score.to(device=device, dtype=torch.float32).unsqueeze(-1)

    threshold = torch.clamp(max_f * float(tau_rel), min=float(tau_abs))

    # Step 1: Apply force_singleton_ids, y_star dedup, and tau_abs/tau_rel admission first.
    allow_alts = valid_pos & (~is_forced)
    if bool((allow_alts & (~torch.isfinite(max_f.squeeze(-1)))).any().item()):
        raise ValueError("max_score must be finite on all valid non-forced positions.")

    cand_alt_mask = allow_alts.unsqueeze(-1) & (alt_ids_i32 >= 0) & (alt_ids_i32 != y_star.unsqueeze(-1))
    if bool((cand_alt_mask & torch.isnan(scores_f)).any().item()):
        raise ValueError("alt_scores must not contain NaN on valid candidate alternatives.")

    admitted = cand_alt_mask & (scores_f >= threshold)

    if (float(alpha_y) > 0.0 or return_weights) and bool(
        (admitted & (~torch.isfinite(scores_f) | (scores_f < 0.0))).any().item()
    ):
        raise ValueError("alt_scores must be finite and non-negative on all admitted alternatives.")

    # Sort admitted alternatives to the front in descending score order so columns 1..m
    # are tightly packed and unused slots are -1 padded.
    sort_key = torch.where(admitted, scores_f, torch.full_like(scores_f, float("-inf")))
    order = torch.argsort(sort_key, dim=-1, descending=True, stable=True)

    sorted_ids = torch.gather(alt_ids_i32, dim=-1, index=order)
    sorted_scores = torch.gather(scores_f, dim=-1, index=order)
    sorted_admitted = torch.gather(admitted, dim=-1, index=order)
    filtered_ids = torch.where(
        sorted_admitted,
        sorted_ids,
        torch.full_like(sorted_ids, -1),
    )
    filtered_scores = torch.where(
        sorted_admitted,
        sorted_scores,
        torch.zeros_like(sorted_scores),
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
        filtered_scores = torch.where(
            is_dup,
            torch.zeros_like(filtered_scores),
            filtered_scores,
        )
        still_valid = filtered_ids >= 0
        repack_order = torch.argsort(
            still_valid.to(dtype=torch.int8),
            dim=-1,
            descending=True,
            stable=True,
        )
        filtered_ids = torch.gather(filtered_ids, dim=-1, index=repack_order)
        filtered_scores = torch.gather(filtered_scores, dim=-1, index=repack_order)

    # Truncate/pad to k_max - 1 BEFORE post-admission dominance gating.
    if k_alt >= n_alt_slots:
        alt_cols = filtered_ids[..., :n_alt_slots]
        alt_score_cols = filtered_scores[..., :n_alt_slots]
    else:
        pad_n = n_alt_slots - k_alt
        id_pad = torch.full((*base_shape, pad_n), -1, dtype=torch.int32, device=device)
        sc_pad = torch.zeros((*base_shape, pad_n), dtype=torch.float32, device=device)
        alt_cols = torch.cat([filtered_ids, id_pad], dim=-1)
        alt_score_cols = torch.cat([filtered_scores, sc_pad], dim=-1)

    # Step 2: Compute m_t^alt strictly over admitted non-gold alternatives in A_t.
    alt_valid = alt_cols >= 0
    raw_open = valid_pos & alt_valid.any(dim=-1)
    m_alt = torch.where(alt_valid, alt_score_cols, torch.zeros_like(alt_score_cols)).amax(dim=-1)

    # Step 3: Apply absolute support floor (tau_y) and post-admission relative dominance floor (alpha_y).
    support_gated = torch.zeros(base_shape, dtype=torch.bool, device=device)
    dominance_gated = torch.zeros(base_shape, dtype=torch.bool, device=device)
    if float(tau_y) > 0.0:
        assert y_f is not None
        support_gated = raw_open & (y_f < float(tau_y))
    if float(alpha_y) > 0.0:
        assert y_f is not None
        dominance_gated = raw_open & (y_f < float(alpha_y) * m_alt)

    any_gated = support_gated | dominance_gated
    if float(tau_y) > 0.0 or float(alpha_y) > 0.0:
        keep_alts = (~any_gated).unsqueeze(-1)
        alt_cols = torch.where(keep_alts, alt_cols, torch.full_like(alt_cols, -1))
        alt_score_cols = torch.where(keep_alts, alt_score_cols, torch.zeros_like(alt_score_cols))
        alt_valid = alt_cols >= 0

    s_ids = torch.cat([col0, alt_cols], dim=-1)

    s_weights = None
    if return_weights:
        assert y_f is not None
        w_y = torch.where(valid_pos, y_f, torch.zeros_like(y_f)).unsqueeze(-1)
        w_alts = torch.where(alt_valid, alt_score_cols, torch.zeros_like(alt_score_cols))
        raw_w = torch.cat([w_y, w_alts], dim=-1)

        final_open = valid_pos & alt_valid.any(dim=-1)
        # Normalize in float64 so subnormal float32 values (1e-45..1e-38) and large sums
        # (>3.4e38) remain exact on the probability simplex without underflow or overflow.
        raw_w_f64 = raw_w.to(dtype=torch.float64)
        denom_f64 = raw_w_f64.sum(dim=-1)
        use_one_hot = valid_pos & ((~final_open) | (denom_f64 <= 0.0))

        safe_denom_f64 = torch.where(denom_f64 > 0.0, denom_f64, torch.ones_like(denom_f64))
        norm_w = (raw_w_f64 / safe_denom_f64.unsqueeze(-1)).to(dtype=torch.float32)
        one_hot = torch.zeros_like(raw_w)
        one_hot[..., 0] = 1.0

        s_weights = torch.where(use_one_hot.unsqueeze(-1), one_hot, norm_w)
        s_weights = torch.where(valid_pos.unsqueeze(-1), s_weights, torch.zeros_like(s_weights))
        s_weights = torch.where(s_ids >= 0, s_weights, torch.zeros_like(s_weights))

    stats = None
    if return_stats:
        final_open = valid_pos & alt_valid.any(dim=-1)
        sizes = (s_ids >= 0).sum(dim=-1)
        n_valid = int(valid_pos.sum().item())
        gold_dom_open = 0
        if y_f is not None:
            gold_dom_open = int((final_open & (y_f < m_alt)).sum().item())
        stats = {
            "total_tokens": n_valid,
            "total_size": int(torch.where(valid_pos, sizes, torch.zeros_like(sizes)).sum().item()),
            "total_singletons": int((valid_pos & (sizes == 1)).sum().item()),
            "eos_forced_count": int(is_forced.sum().item()),
            "support_gated_count": int(support_gated.sum().item()),
            "dominance_gated_count": int(dominance_gated.sum().item()),
            "any_gated_count": int(any_gated.sum().item()),
            "open_count": int(final_open.sum().item()),
            "gold_dominated_open_count": gold_dom_open,
        }

    return s_ids, s_weights, stats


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
    y_scores: torch.Tensor | None = None,
    tau_y: float = 0.0,
    alpha_y: float = 0.0,
    return_weights: bool = False,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Materialize padded candidate token sets ``s_ids`` of shape ``[..., k_max]`` (``int32``).

    Column ``0`` is always the reference token ``y_star`` (``target_ids``).
    Columns ``1..k_max-1`` contain distinct non-reference alternatives from ``alt_ids``
    that satisfy ``alt_scores >= max(tau_abs, tau_rel * max_score)`` (with ``-1`` padding).
    If any position has ``target_ids < 0`` (e.g., ``-100`` padding), the entire row is ``-1``.
    If ``force_singleton_ids`` is given (e.g., ``[eos_token_id]``), any position where
    ``y_star`` is in ``force_singleton_ids`` admits zero alternatives so termination/control
    tokens always receive exact SFT supervision.

    **Post-admission gating order of operations:**
    1. Apply ``force_singleton_ids``, ``y_star`` deduplication, ``tau_abs`` / ``tau_rel``
       admission, and ``k_max - 1`` truncation first to form candidate alternatives ``A_t``.
    2. Compute ``m_t^alt = max_{u in A_t} w_t(u)`` strictly over admitted non-gold
       alternatives (``0.0`` when ``A_t`` is empty), so sub-threshold tail entries or
       duplicate ``y_star`` entries cannot trigger false gating.
    3. Collapse any position failing ``y_scores >= tau_y`` (when ``tau_y > 0``) or
       ``y_scores >= alpha_y * m_t^alt`` (when ``alpha_y > 0``) to the singleton ``{y_star}``.

    **Frozen teacher weights (``return_weights=True``):**
    Returns ``(s_ids, s_weights)`` where ``s_weights`` (``float32``, shape ``[..., k_max]``)
    is ``q_t(u) = w_t(u) / sum_{v in S_t} w_t(v)`` with ``w_t(y_star) = y_scores`` and
    ``w_t(u) = alt_scores(u)`` for admitted ``u != y_star``. Singletons and zero-sum
    underflow rows receive ``[1.0, 0.0, ...]``; padding slots (``s_ids == -1``) receive ``0.0``.

    Note on cache sources: for ``fs_blind``, both ``y_scores`` (``q0_probs``) and
    ``alt_scores`` come from ``p_fs_blind``. For ``fs_overlap``, ``y_scores = q0_probs``
    (``p_fs_blind(y_star)``) while ``alt_scores = min(p_blind, p_priv)`` — yielding a
    conservative shrinkage toward ``y_star`` whenever an alternative's probability drops
    under answer-privileged conditioning.
    """
    s_ids, s_weights, _ = _materialize_sets_internal(
        target_ids=target_ids,
        alt_ids=alt_ids,
        alt_scores=alt_scores,
        max_score=max_score,
        tau_abs=tau_abs,
        tau_rel=tau_rel,
        k_max=k_max,
        assume_unique=assume_unique,
        force_singleton_ids=force_singleton_ids,
        y_scores=y_scores,
        tau_y=tau_y,
        alpha_y=alpha_y,
        return_weights=return_weights,
        return_stats=False,
    )
    if return_weights:
        assert s_weights is not None
        return s_ids, s_weights
    return s_ids


def materialize_token_sets_with_stats(
    target_ids: torch.Tensor,
    alt_ids: torch.Tensor,
    alt_scores: torch.Tensor,
    max_score: torch.Tensor,
    *,
    tau_abs: float = 0.05,
    tau_rel: float = 0.25,
    k_max: int = 8,
    assume_unique: bool = False,
    force_singleton_ids: Sequence[int] | None = None,
    y_scores: torch.Tensor | None = None,
    tau_y: float = 0.0,
    alpha_y: float = 0.0,
    return_weights: bool = False,
) -> tuple[torch.Tensor, torch.Tensor | None, dict[str, int]]:
    """Materialize sets (and optional weights) alongside exact per-chunk gating counters."""
    s_ids, s_weights, stats = _materialize_sets_internal(
        target_ids=target_ids,
        alt_ids=alt_ids,
        alt_scores=alt_scores,
        max_score=max_score,
        tau_abs=tau_abs,
        tau_rel=tau_rel,
        k_max=k_max,
        assume_unique=assume_unique,
        force_singleton_ids=force_singleton_ids,
        y_scores=y_scores,
        tau_y=tau_y,
        alpha_y=alpha_y,
        return_weights=return_weights,
        return_stats=True,
    )
    assert stats is not None
    return s_ids, s_weights, stats
