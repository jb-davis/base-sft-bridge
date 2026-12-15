"""Weighted SFT/DFT/DFT-Bridge and Token Set-NLL / Norm-Matched SFT losses."""

from __future__ import annotations

import torch
import torch.nn.functional as F

from src.sets import materialize_token_sets

VALID_LOSS_MODES = frozenset({"sft", "dft", "dft_bridge"})
VALID_SET_LOSS_MODES = frozenset({"set_nll", "norm_sft"})


def compute_weighted_sft_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    q0_probs: torch.Tensor | None,
    mode: str,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute token-count-normalized weighted cross-entropy loss.

    Supports three weighting modes using next-token causal shift:
    - ``"sft"``:        ``w_t = 1``
    - ``"dft"``:        ``w_t = stop_grad(p_zs_t)``
    - ``"dft_bridge"``: ``w_t = stop_grad(p_zs_t + (1 - p_zs_t) * q0_t)``

    Loss is normalized strictly by the count of supervised target tokens
    (``mask.sum().clamp(min=1)``), never by ``w.sum()``.
    """
    if mode not in VALID_LOSS_MODES:
        raise ValueError(f"Unsupported loss mode {mode!r}; expected one of {sorted(VALID_LOSS_MODES)}.")
    if logits.ndim != 3:
        raise ValueError(f"Expected logits with shape (B, T, V), got {tuple(logits.shape)}.")
    if labels.shape != logits.shape[:2]:
        raise ValueError(
            f"Expected labels with shape {tuple(logits.shape[:2])}, got {tuple(labels.shape)}."
        )
    if mode == "dft_bridge" and q0_probs is None:
        raise ValueError("q0_probs must be provided when mode='dft_bridge'.")
    if q0_probs is not None and q0_probs.shape != labels.shape:
        raise ValueError(
            f"Expected q0_probs with shape {tuple(labels.shape)}, got {tuple(q0_probs.shape)}."
        )

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = shift_labels != -100

    safe_labels = shift_labels.masked_fill(~mask, 0)
    log_probs = F.log_softmax(shift_logits.float(), dim=-1)
    token_logp = log_probs.gather(-1, safe_labels.unsqueeze(-1)).squeeze(-1)

    p_zs = token_logp.exp().detach()

    shift_q0: torch.Tensor | None = None
    if q0_probs is not None:
        shift_q0 = q0_probs[:, 1:].to(device=p_zs.device, dtype=p_zs.dtype).detach()

    if mode == "sft":
        w = torch.ones_like(p_zs)
    elif mode == "dft":
        w = p_zs
    else:  # mode == "dft_bridge"
        assert shift_q0 is not None
        w = p_zs + (1.0 - p_zs) * shift_q0

    w = w.detach()

    mask_f = mask.to(dtype=token_logp.dtype)
    n_tokens = mask_f.sum().clamp(min=1.0)
    loss = -(w * token_logp * mask_f).sum() / n_tokens

    with torch.no_grad():
        nll_unweighted = (-(token_logp * mask_f).sum() / n_tokens).item()
        mean_p_zs = ((p_zs * mask_f).sum() / n_tokens).item()
        mean_q0 = ((shift_q0 * mask_f).sum() / n_tokens).item() if shift_q0 is not None else 0.0
        mean_weight = ((w * mask_f).sum() / n_tokens).item()
        frac_weight_lt_005 = (
            ((w < 0.05) & mask).to(dtype=token_logp.dtype).sum() / n_tokens
        ).item()

    metrics = {
        "nll_unweighted": float(nll_unweighted),
        "mean_p_zs": float(mean_p_zs),
        "mean_q0": float(mean_q0),
        "mean_weight": float(mean_weight),
        "frac_weight_lt_005": float(frac_weight_lt_005),
    }
    return loss, metrics


def compute_set_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    s_ids: torch.Tensor,
    mode: str = "set_nll",
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Token Set-NLL or Norm-Matched SFT loss over candidate token sets.

    Uses the exact same next-token shift (``logits[:, :-1]``, ``labels[:, 1:]``,
    ``s_ids[:, 1:]``) and valid-token normalization (``mask.sum().clamp(min=1)``)
    as :func:`compute_weighted_sft_loss`.

    Valid positions are flattened BEFORE calling ``logsumexp`` in ``float32`` so
    ``-100`` prompt/pad rows with all ``-1`` set entries never produce ``-inf * 0 = NaN``
    gradients.

    Modes:
    - ``"set_nll"``:  ``-log sum_{u in S_t} p_t(u)``
    - ``"norm_sft"``: ``-stop_grad((1 - M_t) / max(1 - p_t(y*_t), 1e-8)) * log p_t(y*_t)``
    """
    if mode not in VALID_SET_LOSS_MODES:
        raise ValueError(
            f"Unsupported set loss mode {mode!r}; expected one of {sorted(VALID_SET_LOSS_MODES)}."
        )
    if logits.ndim != 3:
        raise ValueError(f"Expected logits with shape (B, T, V), got {tuple(logits.shape)}.")
    if labels.shape != logits.shape[:2]:
        raise ValueError(
            f"Expected labels with shape {tuple(logits.shape[:2])}, got {tuple(labels.shape)}."
        )
    if s_ids.ndim != 3 or s_ids.shape[:2] != labels.shape:
        raise ValueError(
            f"Expected s_ids with shape (*labels.shape, K)={(*labels.shape, 'K')}, "
            f"got {tuple(s_ids.shape)}."
        )
    if s_ids.shape[-1] < 1:
        raise ValueError(f"Expected s_ids last dimension >= 1, got {s_ids.shape[-1]}.")

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    shift_s_ids = s_ids[:, 1:, :]

    valid_mask = shift_labels != -100
    n_valid = int(valid_mask.sum().item())

    if n_valid == 0:
        zero_loss = shift_logits.float().sum() * 0.0
        return zero_loss, {
            "loss": 0.0,
            "nll_unweighted": 0.0,
            "mean_M_t": 0.0,
            "mean_p_ystar": 0.0,
            "alt_mass_share": 0.0,
            "mean_set_size": 0.0,
            "singleton_frac": 0.0,
        }

    # Flatten strictly to valid positions in float32 before logsumexp to prevent NaN grads.
    valid_logits = shift_logits[valid_mask].float()
    valid_labels = shift_labels[valid_mask].long()
    if bool((valid_labels < 0).any().item()):
        raise ValueError(
            "Invalid negative token ID (other than -100) encountered in labels."
        )

    valid_s_ids = shift_s_ids[valid_mask.to(shift_s_ids.device)].to(
        device=valid_logits.device,
        dtype=torch.long,
    )

    if not torch.equal(valid_s_ids[:, 0], valid_labels):
        raise ValueError(
            "Invariant violated: valid_s_ids[:, 0] must match valid_labels at every valid token."
        )

    if valid_s_ids.shape[-1] > 1:
        sorted_s = valid_s_ids.sort(dim=-1).values
        has_dup = ((sorted_s[:, 1:] == sorted_s[:, :-1]) & (sorted_s[:, 1:] >= 0)).any()
        if bool(has_dup.item()):
            raise ValueError(
                "Invariant violated: valid_s_ids contains duplicate non-negative token IDs in a row."
            )

    log_probs = F.log_softmax(valid_logits, dim=-1)
    safe_s_ids = valid_s_ids.clamp(min=0)
    gathered_logp = log_probs.gather(-1, safe_s_ids)
    masked_logp = gathered_logp.masked_fill(valid_s_ids < 0, float("-inf"))

    log_m_t = torch.logsumexp(masked_logp, dim=-1)
    log_p_y = gathered_logp[:, 0]
    set_sizes = (valid_s_ids >= 0).sum(dim=-1)

    if mode == "set_nll":
        per_token_loss = -log_m_t
    else:  # mode == "norm_sft"
        m_t_det = log_m_t.exp().detach()
        p_y_det = log_p_y.exp().detach()
        w_norm = ((1.0 - m_t_det) / (1.0 - p_y_det).clamp(min=1e-8)).clamp(min=0.0)
        w_norm = torch.where(set_sizes == 1, torch.ones_like(w_norm), w_norm).detach()
        per_token_loss = -w_norm * log_p_y

    loss = per_token_loss.sum() / float(max(n_valid, 1))

    with torch.no_grad():
        m_t = log_m_t.exp()
        p_y = log_p_y.exp()
        set_sizes_f = set_sizes.float()
        # Exact log-space alt mass share: (M_t - p_y) / M_t = 1 - exp(log_p_y - log_m_t)
        alt_mass_share_t = (
            -torch.expm1((log_p_y - log_m_t).clamp(max=0.0))
        ).clamp(min=0.0, max=1.0)
        vals = torch.stack(
            [
                loss.detach(),
                (-log_p_y).mean(),
                m_t.mean(),
                p_y.mean(),
                alt_mass_share_t.mean(),
                set_sizes_f.mean(),
                (set_sizes == 1).float().mean(),
            ]
        ).tolist()
        metrics = {
            "loss": float(vals[0]),
            "nll_unweighted": float(vals[1]),
            "mean_M_t": float(vals[2]),
            "mean_p_ystar": float(vals[3]),
            "alt_mass_share": float(vals[4]),
            "mean_set_size": float(vals[5]),
            "singleton_frac": float(vals[6]),
        }

    return loss, metrics


__all__ = [
    "VALID_LOSS_MODES",
    "VALID_SET_LOSS_MODES",
    "compute_weighted_sft_loss",
    "compute_set_loss",
    "materialize_token_sets",
]
