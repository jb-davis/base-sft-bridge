"""Weighted SFT/DFT/DFT-Bridge and Token Set-NLL / Set-KD / Norm-Matched SFT losses."""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F

from src.sets import materialize_token_sets

VALID_LOSS_MODES = frozenset({"sft", "dft", "dft_bridge", "prift_prob", "prift_mass"})
VALID_SET_LOSS_MODES = frozenset({"set_nll", "norm_sft", "set_kd"})
VALID_REF_LOSS_MODES = frozenset({"asft"})


def compute_weighted_sft_loss(
    logits: torch.Tensor,
    labels: torch.Tensor,
    q0_probs: torch.Tensor | None,
    mode: str,
    *,
    prift_scores: torch.Tensor | None = None,
    prift_tau: float = 0.5,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute token-count-normalized weighted cross-entropy loss.

    Supports five weighting modes using next-token causal shift:
    - ``"sft"``:        ``w_t = 1``
    - ``"dft"``:        ``w_t = stop_grad(p_zs_t)``
    - ``"dft_bridge"``: ``w_t = stop_grad(p_zs_t + (1 - p_zs_t) * q0_t)``
    - ``"prift_prob"``: ``w_t = p_ref(y*_t)`` (frozen 0-shot base prob, Wang et al.)
    - ``"prift_mass"``: ``w_t = 1[u_t >= prift_tau]`` (frozen 0-shot cumulative mass, Wang et al.)

    Loss is normalized strictly by the count of supervised target tokens
    (``mask.sum().clamp(min=1)``), never by ``w.sum()`` — matching both DFT and
    ``wang-kee/PriFT`` (``fsdp_dft_trainer.py:594``) identically.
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
    if mode in {"prift_prob", "prift_mass"} and prift_scores is None:
        raise ValueError(f"prift_scores must be provided when mode={mode!r}.")
    if prift_scores is not None:
        if not prift_scores.is_floating_point():
            raise ValueError(
                f"Expected floating-point prift_scores, got dtype={prift_scores.dtype}."
            )
        if prift_scores.shape != labels.shape:
            raise ValueError(
                f"Expected prift_scores with shape {tuple(labels.shape)}, got {tuple(prift_scores.shape)}."
            )
    if isinstance(prift_tau, bool) or not math.isfinite(float(prift_tau)) or not (0.0 <= float(prift_tau) <= 1.0):
        raise ValueError(f"prift_tau must be a finite float in [0.0, 1.0], got {prift_tau!r}.")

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

    shift_prift: torch.Tensor | None = None
    if prift_scores is not None:
        shift_prift = prift_scores[:, 1:].to(device=p_zs.device, dtype=torch.float32).detach()
        if bool((mask & ~torch.isfinite(shift_prift)).any().item()):
            raise ValueError("Non-finite value detected in prift_scores on a supervised token.")
        if bool((mask & ((shift_prift < 0.0) | (shift_prift > 1.0))).any().item()):
            raise ValueError(
                "Out-of-range value detected in prift_scores on a supervised token; expected [0.0, 1.0]."
            )

    if mode == "sft":
        w = torch.ones_like(p_zs)
    elif mode == "dft":
        w = p_zs
    elif mode == "dft_bridge":
        assert shift_q0 is not None
        w = p_zs + (1.0 - p_zs) * shift_q0
    elif mode == "prift_prob":
        assert shift_prift is not None
        w = shift_prift
    else:  # mode == "prift_mass"
        assert shift_prift is not None
        w = (shift_prift >= float(prift_tau)).to(dtype=token_logp.dtype)

    w = torch.where(mask, w, torch.zeros_like(w)).detach()

    mask_f = mask.to(dtype=token_logp.dtype)
    n_tokens = mask_f.sum().clamp(min=1.0)
    loss = -torch.where(mask, w * token_logp, torch.zeros_like(token_logp)).sum() / n_tokens

    with torch.no_grad():
        nll_unweighted = (
            -torch.where(mask, token_logp, torch.zeros_like(token_logp)).sum() / n_tokens
        ).item()
        mean_p_zs = (torch.where(mask, p_zs, torch.zeros_like(p_zs)).sum() / n_tokens).item()
        mean_q0 = (
            (torch.where(mask, shift_q0, torch.zeros_like(shift_q0)).sum() / n_tokens).item()
            if shift_q0 is not None
            else 0.0
        )
        mean_weight = (w.sum() / n_tokens).item()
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
    s_weights: torch.Tensor | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute Token Set-NLL, Truncated Set-KD, or Norm-Matched SFT loss over candidate sets.

    Uses the exact same next-token shift (``logits[:, :-1]``, ``labels[:, 1:]``,
    ``s_ids[:, 1:]``, ``s_weights[:, 1:]``) and valid-token normalization
    (``mask.sum().clamp(min=1)``) as :func:`compute_weighted_sft_loss`.

    Valid positions are flattened BEFORE calling ``logsumexp`` in ``float32`` so
    ``-100`` prompt/pad rows with all ``-1`` set entries never produce ``-inf * 0 = NaN``
    gradients.

    Modes:
    - ``"set_nll"``:  ``-log sum_{u in S_t} p_t(u)``
    - ``"set_kd"``:   ``-sum_{u in S_t} q_t(u) log p_t(u)`` with frozen teacher weights ``q_t``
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
    if mode == "set_kd":
        if s_weights is None:
            raise ValueError("s_weights must be provided when mode='set_kd'.")
        if not s_weights.is_floating_point():
            raise ValueError(
                f"Expected floating-point s_weights for mode='set_kd', got dtype={s_weights.dtype}."
            )
        if s_weights.shape != s_ids.shape:
            raise ValueError(
                f"Expected s_weights with shape {tuple(s_ids.shape)}, got {tuple(s_weights.shape)}."
            )
    elif s_weights is not None:
        raise ValueError(
            f"s_weights is only supported when mode='set_kd', got mode={mode!r}."
        )

    shift_logits = logits[:, :-1, :]
    shift_labels = labels[:, 1:]
    shift_s_ids = s_ids[:, 1:, :]

    valid_mask = shift_labels != -100
    n_valid = int(valid_mask.sum().item())

    if n_valid == 0:
        zero_loss = shift_logits.float().sum() * 0.0
        zero_metrics: dict[str, float] = {
            "loss": 0.0,
            "nll_unweighted": 0.0,
            "mean_M_t": 0.0,
            "mean_p_ystar": 0.0,
            "alt_mass_share": 0.0,
            "mean_set_size": 0.0,
            "singleton_frac": 0.0,
        }
        if mode == "set_kd":
            zero_metrics["kl_set"] = 0.0
            zero_metrics["mean_q_entropy"] = 0.0
        return zero_loss, zero_metrics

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
    log_p_y = gathered_logp[:, 0]
    set_sizes = (valid_s_ids >= 0).sum(dim=-1)

    w_norm_kd: torch.Tensor | None = None
    if mode == "set_nll":
        masked_logp = gathered_logp.masked_fill(valid_s_ids < 0, float("-inf"))
        log_m_t = torch.logsumexp(masked_logp, dim=-1)
        per_token_loss = -log_m_t
    elif mode == "set_kd":
        assert s_weights is not None
        shift_s_weights = s_weights[:, 1:, :]
        valid_w_raw = (
            shift_s_weights[valid_mask.to(shift_s_weights.device)]
            .to(device=valid_logits.device, dtype=torch.float32)
            .detach()
        )
        pad_slots = valid_s_ids < 0
        row_sums = valid_w_raw.sum(dim=-1)
        bad_nonfinite, bad_neg, bad_pad, bad_sum = torch.stack(
            [
                ~torch.isfinite(valid_w_raw).all(),
                (valid_w_raw < 0.0).any(),
                (pad_slots & (valid_w_raw != 0.0)).any(),
                ((row_sums - 1.0).abs() > 2e-2).any(),
            ]
        ).tolist()
        if bad_nonfinite:
            raise ValueError("s_weights contains non-finite values on valid target tokens.")
        if bad_neg:
            raise ValueError("s_weights contains negative values on valid target tokens.")
        if bad_pad:
            raise ValueError("s_weights must be 0.0 on all padded (-1) candidate slots.")
        if bad_sum:
            raise ValueError(
                "s_weights rows on valid target tokens must sum to 1.0 within atol=2e-2."
            )
        w_norm_kd = valid_w_raw / row_sums.unsqueeze(-1).clamp_min(1e-12)
        w_norm_kd = torch.where(valid_s_ids >= 0, w_norm_kd, torch.zeros_like(w_norm_kd))

        active = (valid_s_ids >= 0) & (w_norm_kd > 0.0)
        per_token_loss = -torch.where(
            active,
            w_norm_kd * gathered_logp,
            torch.zeros_like(gathered_logp),
        ).sum(dim=-1)
        with torch.no_grad():
            masked_logp_det = gathered_logp.detach().masked_fill(pad_slots, float("-inf"))
            log_m_t = torch.logsumexp(masked_logp_det, dim=-1)
    else:  # mode == "norm_sft"
        with torch.no_grad():
            masked_logp_det = gathered_logp.detach().masked_fill(valid_s_ids < 0, float("-inf"))
            log_m_t = torch.logsumexp(masked_logp_det, dim=-1)
            m_t_det = log_m_t.exp()
            p_y_det = log_p_y.detach().exp()
            w_norm = ((1.0 - m_t_det) / (1.0 - p_y_det).clamp(min=1e-8)).clamp(min=0.0)
            w_norm = torch.where(set_sizes == 1, torch.ones_like(w_norm), w_norm)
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
        stat_tensors = [
            loss.detach(),
            (-log_p_y).mean(),
            m_t.mean(),
            p_y.mean(),
            alt_mass_share_t.mean(),
            set_sizes_f.mean(),
            (set_sizes == 1).float().mean(),
        ]
        if mode == "set_kd":
            assert w_norm_kd is not None
            q_entropy_t = torch.special.entr(w_norm_kd).sum(dim=-1)
            kl_set_t = (per_token_loss.detach() - q_entropy_t).clamp(min=0.0)
            stat_tensors.extend([kl_set_t.mean(), q_entropy_t.mean()])

        vals = torch.stack(stat_tensors).tolist()
        metrics: dict[str, float] = {
            "loss": float(vals[0]),
            "nll_unweighted": float(vals[1]),
            "mean_M_t": float(vals[2]),
            "mean_p_ystar": float(vals[3]),
            "alt_mass_share": float(vals[4]),
            "mean_set_size": float(vals[5]),
            "singleton_frac": float(vals[6]),
        }
        if mode == "set_kd":
            metrics["kl_set"] = float(vals[7])
            metrics["mean_q_entropy"] = float(vals[8])

    return loss, metrics


def compute_asft_token_losses(
    logits: torch.Tensor,
    ref_logits: torch.Tensor,
    targets: torch.Tensor,
    kl_weight: float = 0.05,
    *,
    validate_inputs: bool = True,
) -> tuple[torch.Tensor, dict[str, torch.Tensor]]:
    """Compute per-token exact ASFT loss on flattened valid target tokens ``[N, V]``.

    Matches ``zhuchichi56/ASFT`` (ICLR 2026, ``verl/verl/trainer/fsdp_sft_trainer.py:528-548``
    and ``train_v2.py:157-188``) verbatim:
      ``l_t = stop_grad(p_theta(y*_t)) * (-log p_theta(y*_t)) + lambda * D_KL(p_ref || p_theta)``
    where ``D_KL(p_ref || p_theta)`` is exact full-vocabulary forward KL computed in ``float32``
    via ``F.kl_div(log_p_theta, log_p_ref, reduction="none", log_target=True).sum(dim=-1)``.

    When ``validate_inputs=False`` (used inside hot chunk loops after caller validates target
    bounds once per microbatch and checks final loss finiteness once per microbatch), executes
    with zero host-device syncs so cross-GPU transfers stay fully overlapped.
    """
    if isinstance(kl_weight, bool) or not math.isfinite(float(kl_weight)) or float(kl_weight) < 0.0:
        raise ValueError(f"kl_weight must be a finite float >= 0.0, got {kl_weight!r}.")
    if logits.ndim != 2 or ref_logits.ndim != 2:
        raise ValueError(
            f"Expected 2D logits and ref_logits [N, V], got {tuple(logits.shape)} and {tuple(ref_logits.shape)}."
        )
    if logits.shape != ref_logits.shape:
        raise ValueError(
            f"Shape mismatch between logits {tuple(logits.shape)} and ref_logits {tuple(ref_logits.shape)}."
        )
    if targets.ndim != 1 or targets.shape[0] != logits.shape[0]:
        raise ValueError(
            f"Expected 1D targets of length {logits.shape[0]}, got {tuple(targets.shape)}."
        )

    n_tok, vocab_size = logits.shape
    if n_tok == 0:
        zero_vec = logits.reshape(-1)[:0].float().sum().expand(0)
        zero_s = torch.zeros((), dtype=torch.float32, device=logits.device)
        return zero_vec, {
            "dft_sum": zero_s,
            "kl_sum": zero_s,
            "nll_sum": zero_s,
            "p_zs_sum": zero_s,
            "w_lt_005_sum": zero_s,
        }

    tgt = targets.to(device=logits.device, dtype=torch.long)
    stu_f = logits.float()
    # Move ref_logits in its native dtype (e.g. bfloat16) before upcasting to float32.
    ref_detached = ref_logits.detach()
    if ref_detached.device != stu_f.device:
        ref_detached = ref_detached.to(device=stu_f.device, non_blocking=True)
    ref_f = ref_detached.float()

    if validate_inputs:
        bad_flags = torch.stack(
            [
                (tgt < 0).any() | (tgt >= vocab_size).any(),
                ~torch.isfinite(stu_f).all(),
                ~torch.isfinite(ref_f).all(),
            ]
        ).tolist()
        if bad_flags[0]:
            raise ValueError(
                f"Target IDs out of vocab range [0, {vocab_size}): "
                f"min={int(tgt.min().item())}, max={int(tgt.max().item())}."
            )
        if bad_flags[1]:
            raise ValueError("Non-finite values detected in student logits for ASFT loss.")
        if bad_flags[2]:
            raise ValueError("Non-finite values detected in reference logits for ASFT loss.")

    log_q = F.log_softmax(stu_f, dim=-1)
    token_logp = log_q.gather(-1, tgt.unsqueeze(-1)).squeeze(-1)
    nll = -token_logp
    p_zs = token_logp.exp().detach()
    dft_tok = p_zs * nll

    kl_w = float(kl_weight)
    if kl_w == 0.0:
        with torch.no_grad():
            ref_log_p = F.log_softmax(ref_f, dim=-1)
            kl_tok = F.kl_div(log_q.detach(), ref_log_p, reduction="none", log_target=True).sum(dim=-1)
        total_tok = dft_tok
    else:
        ref_log_p = F.log_softmax(ref_f, dim=-1)
        kl_tok = F.kl_div(log_q, ref_log_p, reduction="none", log_target=True).sum(dim=-1)
        total_tok = dft_tok + kl_w * kl_tok

    sums = {
        "dft_sum": dft_tok.detach().sum(),
        "kl_sum": kl_tok.detach().sum(),
        "nll_sum": nll.detach().sum(),
        "p_zs_sum": p_zs.sum(),
        "w_lt_005_sum": (p_zs < 0.05).float().sum(),
    }
    return total_tok, sums


def compute_asft_loss(
    logits: torch.Tensor,
    ref_logits: torch.Tensor,
    labels: torch.Tensor,
    *,
    kl_weight: float = 0.05,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute exact full-sequence ASFT loss normalized by supervised target token count.

    Applies causal shift (``logits[:, :-1]``, ``ref_logits[:, :-1]``, ``labels[:, 1:]``),
    filters to supervised target tokens (``labels != -100``), and delegates to
    :func:`compute_asft_token_losses`.
    """
    if isinstance(kl_weight, bool) or not math.isfinite(float(kl_weight)) or float(kl_weight) < 0.0:
        raise ValueError(f"kl_weight must be a finite float >= 0.0, got {kl_weight!r}.")
    if logits.ndim != 3 or ref_logits.ndim != 3:
        raise ValueError(
            f"Expected 3D logits and ref_logits (B, T, V), got {tuple(logits.shape)} and {tuple(ref_logits.shape)}."
        )
    if logits.shape != ref_logits.shape:
        raise ValueError(
            f"Shape mismatch between logits {tuple(logits.shape)} and ref_logits {tuple(ref_logits.shape)}."
        )
    if labels.shape != logits.shape[:2]:
        raise ValueError(
            f"Expected labels with shape {tuple(logits.shape[:2])}, got {tuple(labels.shape)}."
        )

    shift_labels = labels[:, 1:]
    mask = shift_labels != -100
    n_valid = int(mask.sum().item())
    if n_valid == 0:
        # Slice empty view so masked NaN/Inf never poison 0.0, preserve float32 + grad_fn.
        zero_loss = logits.reshape(-1)[:0].float().sum()
        return zero_loss, {
            "dft_loss": 0.0,
            "kl_div": 0.0,
            "nll_unweighted": 0.0,
            "mean_p_zs": 0.0,
            "mean_q0": 0.0,
            "mean_weight": 0.0,
            "frac_weight_lt_005": 0.0,
        }

    flat_mask = mask.reshape(-1)
    vocab_size = logits.shape[-1]
    stu_sel = logits[:, :-1, :].reshape(-1, vocab_size)[flat_mask]
    ref_sel = ref_logits[:, :-1, :].reshape(-1, vocab_size)[flat_mask]
    tgt_sel = shift_labels.reshape(-1)[flat_mask]

    tok_losses, sums = compute_asft_token_losses(
        stu_sel, ref_sel, tgt_sel, kl_weight=kl_weight
    )
    denom = float(n_valid)
    loss = tok_losses.sum() / denom
    with torch.no_grad():
        vals = torch.stack(
            [
                sums["dft_sum"],
                sums["kl_sum"],
                sums["nll_sum"],
                sums["p_zs_sum"],
                sums["w_lt_005_sum"],
            ]
        ).tolist()
    metrics = {
        "dft_loss": float(vals[0]) / denom,
        "kl_div": float(vals[1]) / denom,
        "nll_unweighted": float(vals[2]) / denom,
        "mean_p_zs": float(vals[3]) / denom,
        "mean_q0": 0.0,
        "mean_weight": float(vals[3]) / denom,
        "frac_weight_lt_005": float(vals[4]) / denom,
    }
    return loss, metrics


__all__ = [
    "VALID_LOSS_MODES",
    "VALID_SET_LOSS_MODES",
    "VALID_REF_LOSS_MODES",
    "compute_weighted_sft_loss",
    "compute_set_loss",
    "compute_asft_token_losses",
    "compute_asft_loss",
    "materialize_token_sets",
]
