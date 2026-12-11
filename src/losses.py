"""Weighted SFT, DFT, and DFT-Bridge token-level loss functions."""

from __future__ import annotations

import torch
import torch.nn.functional as F

VALID_LOSS_MODES = frozenset({"sft", "dft", "dft_bridge"})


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
