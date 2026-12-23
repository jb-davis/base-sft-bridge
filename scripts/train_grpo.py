"""2-GPU Stage-2 Dr. GRPO / GRPO trainer (GPU 0 = vLLM rollouts, GPU 1 = PyTorch bf16 trainer).

Designed to run inside the existing ``base_sft_bridge.sif`` container (PyTorch, Transformers,
vLLM, Datasets, math-verify) with zero extra dependencies:
  - GPU 0 runs an isolated vLLM rollout worker subprocess (default ``--num_generations 16``).
  - GPU 1 runs full-parameter ``bfloat16`` training using a memory-safe per-tensor FP32-compute
    AdamW with unbiased IEEE-754 stochastic rounding (``StochasticBF16AdamW``) so ``lr=1e-6``
    never stalls on bf16 half-ULP truncation while fitting 8B models in ~60 GiB VRAM (no
    ``foreach=True`` +15 GiB transient spike).
  - Updated weights stream from GPU 1 to GPU 0 over loopback TCP into vLLM's ``collective_rpc``
    (zero disk I/O, single-tensor host buffer, automatic ``reset_prefix_cache()``), verified via
    tight probe checksums over dense always-updated projections (``o_proj`` / ``down_proj``)
    with automatic ``disk_reload`` fallback.
  - Rewards use strict ``\\boxed{...}`` verification from ``src/eval_utils.py`` (no wasted
    lenient parsing on unboxed rollouts) on decontaminated, Stage-1-disjoint
    ``AI-MO/NuminaMath-CoT`` prompts (default ``--prompt_offset 100000``, ``--data_seed 42``).
"""

from __future__ import annotations

import argparse
import gc
import hmac
import itertools
import json
import math
import multiprocessing as mp
import os
import random
import secrets
import shutil
import socket
import struct
import sys
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Callable, Iterable, Iterator, Mapping, Sequence

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.eval_benchmarks import (
    _ensure_local_multimodal_processor_files,
    shutdown_vllm_engine,
)
from scripts.summarize_runs import _atomic_write_text
from scripts.train import (
    DTYPE_MAP,
    _copy_multimodal_processor_files,
    cosine_lr_multiplier,
    resolve_dtype,
    set_seed,
)
from src.data import extract_last_boxed, load_numinamath_train
from src.eval_utils import _parse_math_expression, verify_math_answer
from src.formatting import format_zero_shot_prompt

STR_TO_DTYPE: dict[str, torch.dtype] = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
    "float64": torch.float64,
    "int64": torch.int64,
    "int32": torch.int32,
    "int16": torch.int16,
    "int8": torch.int8,
    "uint8": torch.uint8,
    "bool": torch.bool,
}
DTYPE_TO_STR: dict[torch.dtype, str] = {v: k for k, v in STR_TO_DTYPE.items()}

# Dense, unfused, non-offset projections touched on every token across Llama/Qwen3/Gemma3 (TP=1).
_PROBE_DENSE_SUFFIXES: tuple[str, ...] = ("o_proj.weight", "down_proj.weight")
_PROBE_FALLBACK_SUFFIX = "embed_tokens.weight"
_PROBE_SLICE_ELEMS = 1024
_VLM_WEIGHT_PREFIXES: tuple[str, ...] = (
    "model.vision_tower.",
    "vision_tower.",
    "model.multi_modal_projector.",
    "multi_modal_projector.",
    "model.language_model.",
    "language_model.",
)
_VLM_SKIP_PREFIXES: tuple[str, ...] = (
    "model.vision_tower.",
    "vision_tower.",
    "model.multi_modal_projector.",
    "multi_modal_projector.",
)

_TCP_HEADER_FMT = "<IIQ"
_TCP_HEADER_SIZE = struct.calcsize(_TCP_HEADER_FMT)
_TCP_U64_FMT = "<Q"
_TCP_U64_SIZE = struct.calcsize(_TCP_U64_FMT)
_TCP_AUTH_LEN = 32
_LOG_RATIO_CLAMP = 20.0
_STAGE1_MAX_SOLUTION_CHARS = 3500


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _is_finite_float(value: Any) -> bool:
    return not isinstance(value, bool) and math.isfinite(float(value))


# ---------------------------------------------------------------------------
# Unbiased IEEE-754 stochastic rounding & memory-safe BF16 AdamW
# ---------------------------------------------------------------------------


def stochastic_round_to_bf16(
    x: torch.Tensor,
    *,
    out: torch.Tensor | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Unbiased IEEE-754 stochastic rounding from ``float32`` to ``bfloat16``.

    Mutates its temporary random-bit buffer in-place (and writes directly into ``out`` when
    provided) so peak transient overhead is only ``~5 bytes/element`` (instead of ``15 bytes/element``).
    Preserves exact ``0.0``, ``-0.0``, and non-finite values.
    """
    x_f32 = x if (x.dtype == torch.float32 and x.is_contiguous()) else x.float().contiguous()
    bits = x_f32.view(torch.int32)
    rand_bits = torch.randint(
        0,
        1 << 16,
        x_f32.shape,
        device=x_f32.device,
        dtype=torch.int32,
        generator=generator,
    )
    finite = torch.isfinite(x_f32)
    rand_bits.add_(bits).bitwise_and_(-1 << 16)
    torch.where(finite, rand_bits, bits, out=rand_bits)
    del finite
    rounded_f32 = rand_bits.view(torch.float32)
    if out is not None:
        if out.dtype != torch.bfloat16 or out.shape != x_f32.shape:
            raise ValueError(
                f"out must be bfloat16 with shape {tuple(x_f32.shape)}, "
                f"got {out.dtype} {tuple(out.shape)}."
            )
        out.copy_(rounded_f32)
        return out
    return rounded_f32.to(dtype=torch.bfloat16)


class StochasticBF16AdamW(torch.optim.Optimizer):
    """Chunked FP32-compute AdamW with unbiased stochastic rounding for ``bfloat16`` params.

    - Zero extra persistent VRAM vs plain ``bfloat16`` AdamW (``~60 GiB`` on 8B models:
      15 GiB weights + 15 GiB grads + 15 GiB ``exp_avg`` + 15 GiB ``exp_avg_sq``).
    - Processes ``bfloat16`` tensors in flat chunks of ``<= chunk_elems`` (default 32M elements),
      freeing dead intermediates immediately and rounding in-place via ``out=`` so peak transient
      VRAM stays ``<= ~0.5 GiB`` even for 500M+ element vocab/``lm_head`` matrices.
    - For ``float32`` / ``float64`` params, performs exact standard decoupled AdamW in native precision.
    """

    def __init__(
        self,
        params: Iterable[Any],
        lr: float = 1e-6,
        betas: tuple[float, float] = (0.9, 0.999),
        eps: float = 1e-8,
        weight_decay: float = 0.0,
        chunk_elems: int = 33_554_432,
    ) -> None:
        if not _is_finite_float(lr) or float(lr) < 0.0:
            raise ValueError(f"Invalid lr: {lr!r}")
        if not _is_finite_float(eps) or float(eps) <= 0.0:
            raise ValueError(f"Invalid eps: {eps!r}")
        if not _is_finite_float(weight_decay) or float(weight_decay) < 0.0:
            raise ValueError(f"Invalid weight_decay: {weight_decay!r}")
        if not _is_strict_int(chunk_elems) or chunk_elems < 1:
            raise ValueError(f"Invalid chunk_elems: {chunk_elems!r}")
        b1, b2 = float(betas[0]), float(betas[1])
        if not (0.0 <= b1 < 1.0) or not (0.0 <= b2 < 1.0):
            raise ValueError(f"Invalid betas: {betas!r}")
        defaults = {
            "lr": float(lr),
            "betas": (b1, b2),
            "eps": float(eps),
            "weight_decay": float(weight_decay),
            "chunk_elems": int(chunk_elems),
        }
        super().__init__(params, defaults)

    @torch.no_grad()
    def step(self, closure: Callable[[], Any] | None = None) -> Any:
        loss = None
        if closure is not None:
            with torch.enable_grad():
                loss = closure()

        for group in self.param_groups:
            lr = float(group["lr"])
            beta1, beta2 = group["betas"]
            eps = float(group["eps"])
            wd = float(group["weight_decay"])
            chunk_elems = int(group["chunk_elems"])

            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad
                if grad.is_sparse:
                    raise RuntimeError("StochasticBF16AdamW does not support sparse gradients.")

                state = self.state[p]
                if len(state) == 0:
                    state["step"] = 0
                    state["exp_avg"] = torch.zeros_like(p)
                    state["exp_avg_sq"] = torch.zeros_like(p)

                state["step"] += 1
                step_num = int(state["step"])
                bc1 = 1.0 - (beta1 ** step_num)
                bc2 = 1.0 - (beta2 ** step_num)
                step_size = lr / bc1
                inv_sqrt_bc2 = 1.0 / math.sqrt(bc2)

                if p.dtype == torch.bfloat16:
                    p_flat = p.reshape(-1)
                    g_flat = grad.reshape(-1)
                    m_flat = state["exp_avg"].reshape(-1)
                    v_flat = state["exp_avg_sq"].reshape(-1)
                    numel = int(p_flat.numel())
                    for start in range(0, numel, chunk_elems):
                        end = min(start + chunk_elems, numel)
                        p_s = p_flat[start:end]
                        g_s = g_flat[start:end]
                        m_s = m_flat[start:end]
                        v_s = v_flat[start:end]

                        g_f32 = g_s.float()
                        m_f32 = m_s.float()
                        m_f32.mul_(beta1).add_(g_f32, alpha=1.0 - beta1)

                        v_f32 = v_s.float()
                        v_f32.mul_(beta2).addcmul_(g_f32, g_f32, value=1.0 - beta2)
                        del g_f32

                        v_f32.clamp_(min=0.0)
                        stochastic_round_to_bf16(v_f32, out=v_s)

                        # Reuse v_f32 in-place as Adam denominator (zero extra 4E buffer).
                        v_f32.sqrt_().mul_(inv_sqrt_bc2).add_(eps)

                        p_f32 = p_s.float()
                        if wd != 0.0:
                            p_f32.mul_(1.0 - lr * wd)
                        p_f32.addcdiv_(m_f32, v_f32, value=-step_size)
                        del v_f32

                        stochastic_round_to_bf16(p_f32, out=p_s)
                        del p_f32
                        stochastic_round_to_bf16(m_f32, out=m_s)
                        del m_f32
                else:
                    exp_avg = state["exp_avg"]
                    exp_avg_sq = state["exp_avg_sq"]
                    exp_avg.mul_(beta1).add_(grad, alpha=1.0 - beta1)
                    exp_avg_sq.mul_(beta2).addcmul_(grad, grad, value=1.0 - beta2)
                    if wd != 0.0:
                        p.mul_(1.0 - lr * wd)
                    denom = exp_avg_sq.sqrt().mul_(inv_sqrt_bc2).add_(eps)
                    p.addcdiv_(exp_avg, denom, value=-step_size)

        return loss


def build_grpo_optimizer(
    model: torch.nn.Module,
    *,
    lr: float = 1e-6,
    weight_decay: float = 0.0,
) -> StochasticBF16AdamW:
    """Build decoupled weight-decay ``StochasticBF16AdamW`` matching Stage-1 param grouping."""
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
        {"params": decay_params, "weight_decay": float(weight_decay)},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return StochasticBF16AdamW(param_groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)


# ---------------------------------------------------------------------------
# Backbone / lm_head introspection & memory-safe chunked response log-probs
# ---------------------------------------------------------------------------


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
    """Read top-level ``config.final_logit_softcapping`` (matching HF ``forward`` exactly).

    Note: ``Gemma3ForCausalLM.forward`` applies ``self.config.final_logit_softcapping``,
    whereas ``Gemma3ForConditionalGeneration.forward`` does NOT apply ``text_config`` softcapping
    after ``lm_head``. Checking only top-level ``model.config`` preserves exact parity for both.
    """
    cfg = getattr(model, "config", None)
    if cfg is None:
        return None
    cap = getattr(cfg, "final_logit_softcapping", None)
    if cap is None or isinstance(cap, bool):
        return None
    cap_f = float(cap)
    return cap_f if math.isfinite(cap_f) and cap_f > 0.0 else None


def _supports_backbone_lm_head_split(model: Any) -> bool:
    backbone = _get_backbone(model)
    if backbone is None:
        return False
    get_out = getattr(model, "get_output_embeddings", None)
    if not callable(get_out) or get_out() is None:
        return False
    return True


def _chunk_logprob_and_entropy(
    hidden_chunk: torch.Tensor,
    target_chunk: torch.Tensor,
    lm_head: torch.nn.Module,
    softcap: float | None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-token log-prob (with grad) and detached entropy for one hidden chunk."""
    logits = lm_head(hidden_chunk)
    logits_f = logits.float()
    if softcap is not None:
        logits_f = torch.tanh(logits_f / softcap) * softcap
    log_probs = -F.cross_entropy(logits_f, target_chunk, reduction="none")
    with torch.no_grad():
        z = logits_f.detach()
        log_z = torch.logsumexp(z, dim=-1)
        probs = torch.exp(z - log_z.unsqueeze(-1))
        entropy = (log_z - (probs * z).sum(dim=-1)).clamp(min=0.0)
    return log_probs, entropy


def compute_response_logprobs_and_entropy(
    model: torch.nn.Module,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    response_mask: torch.Tensor,
    *,
    chunk_tokens: int = 256,
    checkpoint_lm_head: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute exact per-token response log-probs and detached entropies without full ``[B, L, V]`` logits."""
    if not _is_strict_int(chunk_tokens) or chunk_tokens < 1:
        raise ValueError(f"chunk_tokens must be an integer >= 1, got {chunk_tokens!r}.")
    if input_ids.ndim != 2 or attention_mask.shape != input_ids.shape or response_mask.shape != input_ids.shape:
        raise ValueError(
            f"Expected matching 2D tensors; got input_ids={tuple(input_ids.shape)}, "
            f"attention_mask={tuple(attention_mask.shape)}, response_mask={tuple(response_mask.shape)}."
        )
    bsz, seq_len = input_ids.shape
    device = input_ids.device
    if seq_len < 2:
        zeros = torch.zeros((bsz, 0), dtype=torch.float32, device=device)
        return zeros, zeros.detach()

    shift_mask = response_mask[:, 1:].to(dtype=torch.bool)
    shift_targets = input_ids[:, 1:].to(dtype=torch.long)
    flat_idx = shift_mask.reshape(-1).nonzero(as_tuple=False).squeeze(-1)

    if flat_idx.numel() == 0:
        zeros = torch.zeros((bsz, seq_len - 1), dtype=torch.float32, device=device)
        return zeros, zeros.detach()

    if _supports_backbone_lm_head_split(model):
        backbone = _get_backbone(model)
        assert backbone is not None
        lm_head = model.get_output_embeddings()
        softcap = _get_final_logit_softcapping(model)

        backbone_out = backbone(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        hidden = backbone_out.last_hidden_state  # [B, L, H]
        shift_hidden = hidden[:, :-1, :].reshape(-1, hidden.shape[-1])
        h_sel = shift_hidden.index_select(0, flat_idx)
        y_sel = shift_targets.reshape(-1).index_select(0, flat_idx)
        del backbone_out, hidden, shift_hidden

        use_ckpt = bool(checkpoint_lm_head and torch.is_grad_enabled() and h_sel.requires_grad)
        logp_chunks: list[torch.Tensor] = []
        ent_chunks: list[torch.Tensor] = []
        n_sel = int(y_sel.numel())
        for start in range(0, n_sel, chunk_tokens):
            end = min(start + chunk_tokens, n_sel)
            h_c = h_sel[start:end]
            y_c = y_sel[start:end]
            if use_ckpt:
                lp_c, ent_c = torch.utils.checkpoint.checkpoint(
                    _chunk_logprob_and_entropy,
                    h_c,
                    y_c,
                    lm_head,
                    softcap,
                    use_reentrant=False,
                )
            else:
                lp_c, ent_c = _chunk_logprob_and_entropy(h_c, y_c, lm_head, softcap)
            logp_chunks.append(lp_c)
            ent_chunks.append(ent_c.detach())

        logp_sel = torch.cat(logp_chunks, dim=0)
        ent_sel = torch.cat(ent_chunks, dim=0)
    else:
        outputs = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
            use_cache=False,
        )
        logits = outputs.logits[:, :-1, :].reshape(-1, outputs.logits.shape[-1])
        z_sel = logits.index_select(0, flat_idx)
        y_sel = shift_targets.reshape(-1).index_select(0, flat_idx)
        del outputs, logits

        logp_chunks = []
        ent_chunks = []
        n_sel = int(y_sel.numel())
        for start in range(0, n_sel, chunk_tokens):
            end = min(start + chunk_tokens, n_sel)
            z_c = z_sel[start:end].float()
            y_c = y_sel[start:end]
            lp_c = -F.cross_entropy(z_c, y_c, reduction="none")
            with torch.no_grad():
                zd = z_c.detach()
                log_z = torch.logsumexp(zd, dim=-1)
                probs = torch.exp(zd - log_z.unsqueeze(-1))
                ent_c = (log_z - (probs * zd).sum(dim=-1)).clamp(min=0.0)
            logp_chunks.append(lp_c)
            ent_chunks.append(ent_c)

        logp_sel = torch.cat(logp_chunks, dim=0)
        ent_sel = torch.cat(ent_chunks, dim=0)

    out_logp = torch.zeros((bsz * (seq_len - 1),), dtype=torch.float32, device=device)
    out_logp = out_logp.index_copy(0, flat_idx, logp_sel)
    out_ent = torch.zeros((bsz * (seq_len - 1),), dtype=torch.float32, device=device)
    out_ent = out_ent.index_copy(0, flat_idx, ent_sel.detach())
    return out_logp.view(bsz, seq_len - 1), out_ent.view(bsz, seq_len - 1).detach()


# ---------------------------------------------------------------------------
# Pure Dr. GRPO / GRPO math (advantages, batching, clipped surrogate + k3 KL)
# ---------------------------------------------------------------------------


def compute_group_advantages(
    rewards: Sequence[float],
    group_size: int,
    *,
    adv_norm: str = "none",
    eps: float = 1e-8,
) -> list[float]:
    """Compute per-rollout group-relative advantages.

    - ``adv_norm="none"`` (Dr. GRPO default): ``A_i = r_i - mean(r_group)``.
    - ``adv_norm="std"`` (classic GRPO): ``A_i = (r_i - mean(r_group)) / (std(r_group) + eps)``.
    Constant (all-equal) groups always receive exact ``0.0`` advantage.
    """
    if not _is_strict_int(group_size) or group_size < 1:
        raise ValueError(f"group_size must be an integer >= 1, got {group_size!r}.")
    if adv_norm not in {"none", "std"}:
        raise ValueError(f"adv_norm must be 'none' or 'std', got {adv_norm!r}.")
    if len(rewards) % group_size != 0:
        raise ValueError(
            f"len(rewards) ({len(rewards)}) must be divisible by group_size ({group_size})."
        )
    if not _is_finite_float(eps) or float(eps) <= 0.0:
        raise ValueError(f"eps must be finite and > 0, got {eps!r}.")

    advantages: list[float] = []
    for start in range(0, len(rewards), group_size):
        grp = [float(r) for r in rewards[start : start + group_size]]
        for idx, val in enumerate(grp):
            if not math.isfinite(val):
                raise ValueError(f"Non-finite reward {val!r} at index {start + idx}.")
        if all(val == grp[0] for val in grp):
            advantages.extend([0.0] * group_size)
            continue
        mean_r = sum(grp) / float(group_size)
        if adv_norm == "none":
            advantages.extend([val - mean_r for val in grp])
        else:
            var = sum((val - mean_r) ** 2 for val in grp) / float(group_size)
            std = math.sqrt(var)
            if std <= eps:
                advantages.extend([0.0] * group_size)
            else:
                denom = std + float(eps)
                advantages.extend([(val - mean_r) / denom for val in grp])
    return advantages


def compute_grpo_token_loss(
    new_logp: torch.Tensor,
    old_logp: torch.Tensor,
    advantages: torch.Tensor,
    resp_mask: torch.Tensor,
    *,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.2,
    kl_beta: float = 0.0,
    ref_logp: torch.Tensor | None = None,
    loss_norm_denom: float | None = None,
) -> tuple[torch.Tensor, dict[str, float]]:
    """Compute clipped GRPO/Dr. GRPO policy gradient loss + optional Schulman k3 KL penalty.

    Masks out non-response entries via ``torch.where`` *before* arithmetic so any ``-inf`` or
    ``NaN`` on masked-out prompt/padding positions can never poison forward values or gradients.
    """
    if new_logp.ndim != 2 or old_logp.shape != new_logp.shape or resp_mask.shape != new_logp.shape:
        raise ValueError(
            f"Expected matching 2D tensors; got new_logp={tuple(new_logp.shape)}, "
            f"old_logp={tuple(old_logp.shape)}, resp_mask={tuple(resp_mask.shape)}."
        )
    if advantages.ndim != 1 or advantages.shape[0] != new_logp.shape[0]:
        raise ValueError(
            f"advantages shape {tuple(advantages.shape)} must match batch size {new_logp.shape[0]}."
        )
    if not _is_finite_float(clip_eps_low) or float(clip_eps_low) <= 0.0:
        raise ValueError(f"clip_eps_low must be finite and > 0, got {clip_eps_low!r}.")
    if not _is_finite_float(clip_eps_high) or float(clip_eps_high) <= 0.0:
        raise ValueError(f"clip_eps_high must be finite and > 0, got {clip_eps_high!r}.")
    if not _is_finite_float(kl_beta) or float(kl_beta) < 0.0:
        raise ValueError(f"kl_beta must be finite and >= 0, got {kl_beta!r}.")
    if loss_norm_denom is not None and (not _is_finite_float(loss_norm_denom) or float(loss_norm_denom) <= 0.0):
        raise ValueError(f"loss_norm_denom must be finite and > 0, got {loss_norm_denom!r}.")
    if float(kl_beta) > 0.0:
        if ref_logp is None or ref_logp.shape != new_logp.shape:
            raise ValueError("ref_logp matching new_logp shape is required when kl_beta > 0.")

    mask_b = resp_mask.to(dtype=torch.bool)
    zeros = torch.zeros_like(new_logp, dtype=torch.float32)

    # Mask inputs first so inf/nan in masked-out positions never leak into loss, grads, or stats.
    safe_new = torch.where(mask_b, new_logp.float(), zeros)
    safe_old = torch.where(mask_b, old_logp.detach().float(), zeros)
    adv_f = advantages.detach().float().unsqueeze(-1)  # [B, 1]

    raw_log_ratio = safe_new - safe_old
    log_ratio = raw_log_ratio.clamp(min=-_LOG_RATIO_CLAMP, max=_LOG_RATIO_CLAMP)
    ratio = torch.exp(log_ratio)

    low = max(0.0, 1.0 - float(clip_eps_low))
    high = 1.0 + float(clip_eps_high)
    unclipped = ratio * adv_f
    clipped = torch.clamp(ratio, min=low, max=high) * adv_f
    pg_per_tok = torch.where(mask_b, -torch.minimum(unclipped, clipped), zeros)
    pg_sum = pg_per_tok.sum()

    if float(kl_beta) > 0.0:
        assert ref_logp is not None
        safe_ref = torch.where(mask_b, ref_logp.detach().float(), zeros)
        ref_diff = (safe_ref - safe_new).clamp(min=-_LOG_RATIO_CLAMP, max=_LOG_RATIO_CLAMP)
        kl_per_tok = torch.where(mask_b, torch.exp(ref_diff) - ref_diff - 1.0, zeros)
        kl_sum = kl_per_tok.sum()
        total_sum = pg_sum + float(kl_beta) * kl_sum
    else:
        kl_sum = torch.zeros((), dtype=torch.float32, device=new_logp.device)
        total_sum = pg_sum

    resp_tok_count = int(mask_b.sum().item())
    denom = float(loss_norm_denom) if loss_norm_denom is not None else float(max(resp_tok_count, 1))
    loss = total_sum / denom

    with torch.no_grad():
        active_clipped = mask_b & (
            ((adv_f > 0.0) & (ratio > high)) | ((adv_f < 0.0) & (ratio < low))
        )
        clip_count = int(active_clipped.sum().item())
        approx_kl_per_tok = torch.where(mask_b, 0.5 * (raw_log_ratio ** 2), zeros)
        approx_kl_sum = float(approx_kl_per_tok.sum().item())

    stats = {
        "pg_sum": float(pg_sum.detach().item()),
        "kl_sum": float(kl_sum.detach().item()),
        "approx_kl_sum": approx_kl_sum,
        "clip_count": float(clip_count),
        "resp_tokens": float(resp_tok_count),
    }
    return loss, stats


def trim_response_token_ids(
    token_ids: Sequence[int],
    *,
    eos_token_id: int | None,
    pad_token_id: int | None,
    max_new_tokens: int,
) -> tuple[list[int], bool]:
    """Keep generated token IDs up to and including the first EOS, stripping padding.

    Note: ``eos_token_id`` is checked before ``pad_token_id`` so models with
    ``pad_token_id == eos_token_id`` (e.g., Llama-3.1) properly keep the terminating EOS token.
    """
    out: list[int] = []
    hit_eos = False
    for raw_tid in token_ids[:max_new_tokens]:
        tid = int(raw_tid)
        if eos_token_id is not None and tid == int(eos_token_id):
            out.append(tid)
            hit_eos = True
            break
        if pad_token_id is not None and tid == int(pad_token_id):
            break
        out.append(tid)
    return out, hit_eos


def collate_rollout_microbatch(
    prompt_ids_list: Sequence[Sequence[int]],
    response_ids_list: Sequence[Sequence[int]],
    *,
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    """Right-pad ``(prompt_ids + response_ids)`` into a micro-batch with ``response_mask``."""
    if len(prompt_ids_list) != len(response_ids_list):
        raise ValueError("prompt_ids_list and response_ids_list must have equal length.")
    if not prompt_ids_list:
        raise ValueError("Cannot collate an empty rollout micro-batch.")

    seqs: list[list[int]] = []
    prompt_lens: list[int] = []
    for p_ids, r_ids in zip(prompt_ids_list, response_ids_list):
        if len(p_ids) < 1:
            raise ValueError("Every prompt must contain at least 1 token.")
        seqs.append([int(x) for x in p_ids] + [int(x) for x in r_ids])
        prompt_lens.append(len(p_ids))

    bsz = len(seqs)
    max_len = max(len(s) for s in seqs)

    input_ids = torch.full((bsz, max_len), int(pad_token_id), dtype=torch.long)
    attention_mask = torch.zeros((bsz, max_len), dtype=torch.long)
    response_mask = torch.zeros((bsz, max_len), dtype=torch.bool)

    for i, (seq, p_len) in enumerate(zip(seqs, prompt_lens)):
        seq_len = len(seq)
        input_ids[i, :seq_len] = torch.tensor(seq, dtype=torch.long)
        attention_mask[i, :seq_len] = 1
        if seq_len > p_len:
            response_mask[i, p_len:seq_len] = True

    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "response_mask": response_mask,
    }


# ---------------------------------------------------------------------------
# Weight-sync protocol (loopback TCP streaming into vLLM collective_rpc)
# ---------------------------------------------------------------------------


def compute_model_probe_checksum(
    named_params: Iterable[tuple[str, torch.Tensor]],
) -> float:
    """Compute a deterministic float64 probe checksum over dense always-updated projections.

    Probes the first 1024 elements of every ``o_proj.weight`` and ``down_proj.weight`` tensor
    (excluding vision tower weights), because those projections are never QKV/MLP-fused in
    vLLM (TP=1), never have a ``+1`` RMSNorm offset, and receive dense gradients on every token
    across Llama, Qwen3, and Gemma3 (unlike ``embed_tokens[0]``, which is ``<pad>`` on Gemma-3).
    Falls back to ``embed_tokens.weight`` or the first floating parameter for toy models.
    """
    dense_matched: list[tuple[str, torch.Tensor]] = []
    embed_matched: list[tuple[str, torch.Tensor]] = []
    fallback: list[tuple[str, torch.Tensor]] = []

    for name, param in named_params:
        if not isinstance(param, torch.Tensor) or not param.is_floating_point():
            continue
        if name.startswith(_VLM_SKIP_PREFIXES):
            continue
        if name.endswith(_PROBE_DENSE_SUFFIXES):
            dense_matched.append((name, param))
        elif name.endswith(_PROBE_FALLBACK_SUFFIX):
            embed_matched.append((name, param))
        elif not fallback:
            fallback.append((name, param))

    chosen = dense_matched or embed_matched or fallback
    if not chosen:
        return 0.0

    # Sort canonically by stripped suffix so HF vs vLLM naming differences produce identical order.
    def _canon_key(item: tuple[str, torch.Tensor]) -> str:
        n = item[0]
        if n.startswith("model.language_model."):
            n = "model." + n[len("model.language_model.") :]
        elif n.startswith("language_model."):
            n = n[len("language_model.") :]
        return n

    total = 0.0
    for _, param in sorted(chosen, key=_canon_key):
        sl = param.detach().reshape(-1)[:_PROBE_SLICE_ELEMS].to(dtype=torch.float64, device="cpu")
        total += float(sl.sum().item())
    return total


def _recv_exact(sock: socket.socket, nbytes: int) -> bytearray:
    buf = bytearray(nbytes)
    view = memoryview(buf)
    received = 0
    while received < nbytes:
        n = sock.recv_into(view[received:])
        if n == 0:
            raise ConnectionError(
                f"Unexpected EOF on weight-sync socket after {received}/{nbytes} bytes."
            )
        received += n
    return buf


def stream_weights_tcp_server(
    named_params: Iterable[tuple[str, torch.Tensor]],
    auth_token: str,
    *,
    listen_sock: socket.socket,
    timeout_sec: float = 120.0,
    stop_event: threading.Event | None = None,
) -> int:
    """Serve ``(name, tensor)`` pairs sequentially over a pre-bound loopback TCP socket."""
    deadline = time.monotonic() + float(timeout_sec)
    listen_sock.settimeout(0.25)
    conn: socket.socket | None = None
    while conn is None:
        if stop_event is not None and stop_event.is_set():
            raise ConnectionAbortedError("Weight-sync TCP server aborted before client connected.")
        if time.monotonic() > deadline:
            raise TimeoutError(
                f"Timed out after {timeout_sec}s waiting for weight-sync client connection."
            )
        try:
            conn, _ = listen_sock.accept()
        except socket.timeout:
            continue

    sent_count = 0
    with conn:
        conn.settimeout(timeout_sec)
        client_token = bytes(_recv_exact(conn, _TCP_AUTH_LEN)).decode("ascii", errors="strict")
        if not hmac.compare_digest(client_token, auth_token):
            raise PermissionError("Weight-sync TCP auth token mismatch.")

        for name, param in named_params:
            if not isinstance(param, torch.Tensor):
                continue
            cpu_t = param.detach().to(device="cpu", non_blocking=False).contiguous()
            dtype_str = DTYPE_TO_STR.get(cpu_t.dtype)
            if dtype_str is None:
                cpu_t = cpu_t.to(dtype=torch.float32).contiguous()
                dtype_str = "float32"
            shape = tuple(int(d) for d in cpu_t.shape)
            raw_view = memoryview(cpu_t.reshape(-1).view(torch.uint8).numpy())
            nbytes = int(raw_view.nbytes)
            name_b = name.encode("utf-8")
            dtype_b = dtype_str.encode("ascii")

            header = struct.pack(_TCP_HEADER_FMT, len(name_b), len(dtype_b), len(shape))
            conn.sendall(header)
            conn.sendall(name_b)
            conn.sendall(dtype_b)
            if shape:
                conn.sendall(struct.pack(f"<{len(shape)}Q", *shape))
            conn.sendall(struct.pack(_TCP_U64_FMT, nbytes))
            if nbytes > 0:
                conn.sendall(raw_view)
            sent_count += 1
            raw_view.release()
            del cpu_t

        conn.sendall(struct.pack(_TCP_HEADER_FMT, 0, 0, 0))
    return sent_count


def iter_weights_tcp_client(
    host: str,
    port: int,
    auth_token: str,
    *,
    timeout_sec: float = 120.0,
) -> Iterator[tuple[str, torch.Tensor]]:
    """Yield ``(name, cpu_tensor)`` pairs streamed from ``stream_weights_tcp_server``."""
    sock = socket.create_connection((host, int(port)), timeout=timeout_sec)
    try:
        sock.settimeout(timeout_sec)
        token_b = auth_token.encode("ascii")
        if len(token_b) != _TCP_AUTH_LEN:
            raise ValueError(f"auth_token must be {_TCP_AUTH_LEN} ASCII bytes.")
        sock.sendall(token_b)

        while True:
            hdr = _recv_exact(sock, _TCP_HEADER_SIZE)
            name_len, dtype_len, ndim = struct.unpack(_TCP_HEADER_FMT, hdr)
            if name_len == 0 and dtype_len == 0 and ndim == 0:
                break
            name = bytes(_recv_exact(sock, name_len)).decode("utf-8")
            dtype_str = bytes(_recv_exact(sock, dtype_len)).decode("ascii")
            dtype = STR_TO_DTYPE[dtype_str]
            if ndim > 0:
                shape_bytes = _recv_exact(sock, ndim * _TCP_U64_SIZE)
                shape = struct.unpack(f"<{ndim}Q", shape_bytes)
            else:
                shape = ()
            (nbytes,) = struct.unpack(_TCP_U64_FMT, _recv_exact(sock, _TCP_U64_SIZE))
            if nbytes > 0:
                payload = _recv_exact(sock, nbytes)
                tensor = torch.frombuffer(payload, dtype=torch.uint8).view(dtype).reshape(shape)
            else:
                tensor = torch.empty(shape, dtype=dtype)
            yield name, tensor
    finally:
        sock.close()


def _adapt_vlm_key_for_causal(name: str) -> str | None:
    """Map HF VLM parameter names (both ``transformers>=4.52`` and legacy) to causal-LM names."""
    if name.startswith(_VLM_SKIP_PREFIXES):
        return None
    if name.startswith("model.language_model."):
        return "model." + name[len("model.language_model.") :]
    if name.startswith("language_model."):
        return name[len("language_model.") :]
    return name


def _load_stream_into_vllm_model(
    vllm_model: Any,
    weight_stream: Iterator[tuple[str, torch.Tensor]],
) -> int:
    """Adapt HF parameter names (including Gemma-3 ``model.language_model.*`` VLM names) and load.

    Returns the exact number of weights reported loaded by vLLM (``0`` if vLLM returns an
    empty collection, never silently masking a zero-match load failure).
    """
    try:
        first_item = next(weight_stream)
    except StopIteration:
        return 0

    first_name = first_item[0]
    full_stream = itertools.chain([first_item], weight_stream)

    has_lm_sub = hasattr(vllm_model, "language_model") and hasattr(
        getattr(vllm_model, "language_model"), "load_weights"
    )
    stream_is_vlm = first_name.startswith(_VLM_WEIGHT_PREFIXES)

    if has_lm_sub and stream_is_vlm:
        # Both HF and vLLM are VLM wrappers (e.g., Gemma3ForConditionalGeneration):
        # route directly to top-level vllm_model.load_weights so its hf_to_vllm_mapper runs.
        target_model = vllm_model
        adapted_stream: Iterator[tuple[str, torch.Tensor]] = full_stream
    elif has_lm_sub and not stream_is_vlm:
        # Causal-only HF weights -> vLLM VLM wrapper: load into its language_model submodule.
        target_model = vllm_model.language_model
        adapted_stream = full_stream
    elif not has_lm_sub and stream_is_vlm:
        # VLM HF weights -> plain causal vLLM model: skip vision/projector and strip VLM prefix.
        target_model = vllm_model

        def _strip_vlm(
            it: Iterator[tuple[str, torch.Tensor]],
        ) -> Iterator[tuple[str, torch.Tensor]]:
            for name, tensor in it:
                mapped = _adapt_vlm_key_for_causal(name)
                if mapped is not None:
                    yield mapped, tensor

        adapted_stream = _strip_vlm(full_stream)
    else:
        target_model = vllm_model
        adapted_stream = full_stream

    streamed_count = 0

    def _counting_stream(
        it: Iterator[tuple[str, torch.Tensor]],
    ) -> Iterator[tuple[str, torch.Tensor]]:
        nonlocal streamed_count
        for name, tensor in it:
            streamed_count += 1
            yield name, tensor

    try:
        loaded = target_model.load_weights(_counting_stream(adapted_stream))
    finally:
        for _ in weight_stream:
            pass

    if isinstance(loaded, (set, list, tuple)):
        return len(loaded)
    return streamed_count


class VllmWeightSyncExtension:
    """vLLM ``worker_extension_cls`` mixin for in-place GPU 1 -> GPU 0 weight streaming."""

    def sync_weights_from_tcp(
        self,
        host: str,
        port: int,
        auth_token: str,
    ) -> dict[str, Any]:
        vllm_model = self.model_runner.model
        stream = iter_weights_tcp_client(host, int(port), auth_token)
        loaded_count = _load_stream_into_vllm_model(vllm_model, stream)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        checksum = compute_model_probe_checksum(vllm_model.named_parameters())
        return {"loaded_count": int(loaded_count), "checksum": float(checksum)}

    def get_weight_checksum(self) -> float:
        vllm_model = self.model_runner.model
        return float(compute_model_probe_checksum(vllm_model.named_parameters()))


# ---------------------------------------------------------------------------
# Rollout backends (2-GPU vLLM subprocess + pure-CPU/local HF backend)
# ---------------------------------------------------------------------------


def parse_gpu_split(
    rollout_gpu_index: int = 0,
    train_gpu_index: int = 1,
    cuda_visible_devices: str | None = None,
) -> tuple[str, int]:
    """Resolve ``(rollout_cuda_visible_str, train_cuda_local_idx)`` for 2-GPU GRPO."""
    if not _is_strict_int(rollout_gpu_index) or rollout_gpu_index < 0:
        raise ValueError(f"rollout_gpu_index must be >= 0, got {rollout_gpu_index!r}.")
    if not _is_strict_int(train_gpu_index) or train_gpu_index < 0:
        raise ValueError(f"train_gpu_index must be >= 0, got {train_gpu_index!r}.")
    if rollout_gpu_index == train_gpu_index:
        raise ValueError(
            f"rollout_gpu_index ({rollout_gpu_index}) and train_gpu_index ({train_gpu_index}) "
            "must be distinct for 2-GPU GRPO."
        )

    raw_env = (
        os.environ.get("CUDA_VISIBLE_DEVICES")
        if cuda_visible_devices is None
        else cuda_visible_devices
    )
    if raw_env is not None and raw_env.strip():
        tokens = [tok.strip() for tok in raw_env.split(",") if tok.strip()]
        needed = max(rollout_gpu_index, train_gpu_index) + 1
        if len(tokens) < needed:
            raise RuntimeError(
                f"2-GPU GRPO requires at least {needed} GPUs, but CUDA_VISIBLE_DEVICES={raw_env!r} "
                f"only exposes {len(tokens)} GPU(s)."
            )
        return tokens[rollout_gpu_index], train_gpu_index

    n_gpus = torch.cuda.device_count() if torch.cuda.is_available() else 0
    needed = max(rollout_gpu_index, train_gpu_index) + 1
    if n_gpus < needed:
        raise RuntimeError(
            f"2-GPU GRPO requires at least {needed} CUDA GPUs, found {n_gpus}."
        )
    return str(rollout_gpu_index), train_gpu_index


def _vllm_worker_main(conn: Any, cfg: Mapping[str, Any]) -> None:
    """Isolated GPU-0 worker process owning the vLLM engine."""
    llm: Any = None
    has_extension = False
    try:
        model_path = str(cfg["model_path"])
        dtype = str(cfg["dtype"])
        gpu_mem_util = float(cfg["gpu_memory_utilization"])
        max_model_len = cfg.get("max_model_len")
        want_rpc = str(cfg.get("weight_sync_mode", "auto")) != "disk_reload"

        _ensure_local_multimodal_processor_files(model_path)

        from vllm import LLM, SamplingParams

        def _build_llm(path: str, with_ext: bool) -> Any:
            kwargs: dict[str, Any] = {
                "model": path,
                "tokenizer": path,
                "dtype": dtype,
                "tensor_parallel_size": 1,
                "gpu_memory_utilization": gpu_mem_util,
                "trust_remote_code": True,
            }
            if max_model_len is not None:
                kwargs["max_model_len"] = int(max_model_len)
            if with_ext:
                kwargs["worker_extension_cls"] = "scripts.train_grpo.VllmWeightSyncExtension"
            return LLM(**kwargs)

        if want_rpc:
            try:
                llm = _build_llm(model_path, with_ext=True)
                has_extension = True
            except Exception as exc:
                if str(cfg.get("weight_sync_mode", "auto")) == "tcp_rpc":
                    raise
                print(
                    f"[grpo:vllm] worker_extension_cls init failed ({exc!r}); "
                    "falling back to disk_reload mode.",
                    flush=True,
                )
                shutdown_vllm_engine(None)
                llm = _build_llm(model_path, with_ext=False)
                has_extension = False
        else:
            llm = _build_llm(model_path, with_ext=False)
            has_extension = False

        engine_max_model_len = getattr(
            getattr(getattr(llm, "llm_engine", None), "model_config", None),
            "max_model_len",
            None,
        )
        conn.send(
            {
                "ok": True,
                "has_extension": has_extension,
                "engine_max_model_len": int(engine_max_model_len)
                if _is_strict_int(engine_max_model_len)
                else None,
            }
        )

        while True:
            msg = conn.recv()
            cmd = msg.get("cmd")
            if cmd == "shutdown":
                conn.send({"ok": True})
                break

            if cmd == "generate":
                prompt_ids_list: list[list[int]] = msg["prompt_ids_list"]
                n_samples = int(msg["n_samples"])
                temperature = float(msg["temperature"])
                top_p = float(msg["top_p"])
                max_new_tokens = int(msg["max_new_tokens"])
                seed = msg.get("seed")

                prompt_inputs = [{"prompt_token_ids": ids} for ids in prompt_ids_list]
                if _is_strict_int(engine_max_model_len) and int(engine_max_model_len) > 0:
                    sp_list = []
                    for p_idx, ids in enumerate(prompt_ids_list):
                        remaining = int(engine_max_model_len) - len(ids)
                        if remaining < 1:
                            raise ValueError(
                                f"Prompt {p_idx} length {len(ids)} >= max_model_len={engine_max_model_len}."
                            )
                        sp_list.append(
                            SamplingParams(
                                n=n_samples,
                                temperature=temperature,
                                top_p=top_p,
                                max_tokens=min(max_new_tokens, remaining),
                                seed=seed,
                                skip_special_tokens=False,
                            )
                        )
                    sampling_arg: Any = sp_list
                else:
                    sampling_arg = SamplingParams(
                        n=n_samples,
                        temperature=temperature,
                        top_p=top_p,
                        max_tokens=max_new_tokens,
                        seed=seed,
                        skip_special_tokens=False,
                    )

                req_outs = llm.generate(prompt_inputs, sampling_arg, use_tqdm=False)
                generations: list[list[list[int]]] = []
                for req in req_outs:
                    cands: list[list[int]] = []
                    for cand in req.outputs:
                        cands.append([int(t) for t in cand.token_ids])
                    generations.append(cands)
                conn.send({"ok": True, "generations": generations})

            elif cmd == "sync_tcp":
                if not has_extension:
                    conn.send({"ok": False, "error": "worker_extension_cls is not active."})
                    continue
                try:
                    rpc_res = llm.collective_rpc(
                        "sync_weights_from_tcp",
                        args=(str(msg["host"]), int(msg["port"]), str(msg["auth_token"])),
                    )
                    if hasattr(llm, "reset_prefix_cache"):
                        reset_ok = llm.reset_prefix_cache()
                        if reset_ok is False:
                            conn.send(
                                {
                                    "ok": False,
                                    "error": "llm.reset_prefix_cache() returned False; stale KV cache risk.",
                                }
                            )
                            continue
                    first_res = rpc_res[0] if isinstance(rpc_res, list) and rpc_res else rpc_res
                    conn.send({"ok": True, "result": first_res})
                except Exception as exc:
                    conn.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

            elif cmd == "checksum":
                if not has_extension:
                    conn.send({"ok": False, "error": "worker_extension_cls is not active."})
                    continue
                try:
                    rpc_res = llm.collective_rpc("get_weight_checksum")
                    val = rpc_res[0] if isinstance(rpc_res, list) and rpc_res else rpc_res
                    conn.send({"ok": True, "checksum": float(val)})
                except Exception as exc:
                    conn.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})

            elif cmd == "sync_dir":
                sync_dir = str(msg["sync_dir"])
                _ensure_local_multimodal_processor_files(sync_dir)
                shutdown_vllm_engine(llm)
                llm = None
                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
                llm = _build_llm(sync_dir, with_ext=False)
                has_extension = False
                engine_max_model_len = getattr(
                    getattr(getattr(llm, "llm_engine", None), "model_config", None),
                    "max_model_len",
                    None,
                )
                conn.send({"ok": True})

            else:
                conn.send({"ok": False, "error": f"Unknown worker command: {cmd!r}"})
    except Exception as exc:
        try:
            conn.send({"ok": False, "error": f"{type(exc).__name__}: {exc}"})
        except Exception:
            pass
    finally:
        if llm is not None:
            shutdown_vllm_engine(llm)
            llm = None
        try:
            conn.close()
        except Exception:
            pass


class VllmSubprocessRolloutBackend:
    """Manages an isolated GPU-0 vLLM worker subprocess with TCP RPC + disk fallback sync."""

    def __init__(
        self,
        model_path: str,
        *,
        rollout_cuda_visible: str,
        dtype: str = "bfloat16",
        gpu_memory_utilization: float = 0.88,
        max_model_len: int | None = None,
        weight_sync_mode: str = "auto",
        sync_tmp_root: Path | None = None,
        base_model_hint: str | None = None,
    ) -> None:
        if weight_sync_mode not in {"auto", "tcp_rpc", "disk_reload"}:
            raise ValueError(f"Unsupported weight_sync_mode: {weight_sync_mode!r}")
        self.model_path = str(model_path)
        self.weight_sync_mode = weight_sync_mode
        self.active_sync_mode = weight_sync_mode
        self.base_model_hint = base_model_hint or str(model_path)
        self._sync_dir = Path(
            tempfile.mkdtemp(
                prefix="grpo_sync_",
                dir=str(sync_tmp_root) if sync_tmp_root is not None else None,
            )
        )
        self._closed = False
        self._proc: Any = None
        self._conn: Any = None

        ctx = mp.get_context("spawn")
        parent_conn, child_conn = ctx.Pipe()
        self._conn = parent_conn

        worker_cfg = {
            "model_path": self.model_path,
            "dtype": dtype,
            "gpu_memory_utilization": float(gpu_memory_utilization),
            "max_model_len": max_model_len,
            "weight_sync_mode": weight_sync_mode,
        }

        prev_cvd = os.environ.get("CUDA_VISIBLE_DEVICES")
        prev_pypath = os.environ.get("PYTHONPATH")
        try:
            os.environ["CUDA_VISIBLE_DEVICES"] = str(rollout_cuda_visible)
            repo_str = str(REPO_ROOT)
            os.environ["PYTHONPATH"] = (
                f"{repo_str}{os.pathsep}{prev_pypath}" if prev_pypath else repo_str
            )
            self._proc = ctx.Process(
                target=_vllm_worker_main,
                args=(child_conn, worker_cfg),
                daemon=False,
            )
            self._proc.start()
        except BaseException:
            child_conn.close()
            self.close()
            raise
        finally:
            if prev_cvd is None:
                os.environ.pop("CUDA_VISIBLE_DEVICES", None)
            else:
                os.environ["CUDA_VISIBLE_DEVICES"] = prev_cvd
            if prev_pypath is None:
                os.environ.pop("PYTHONPATH", None)
            else:
                os.environ["PYTHONPATH"] = prev_pypath
        child_conn.close()

        try:
            init_reply = self._conn.recv()
        except BaseException:
            self.close()
            raise
        if not init_reply.get("ok"):
            self.close()
            raise RuntimeError(f"vLLM rollout worker failed to start: {init_reply.get('error')}")
        self.has_extension = bool(init_reply.get("has_extension", False))
        self.engine_max_model_len = init_reply.get("engine_max_model_len")
        if self.has_extension and weight_sync_mode in {"auto", "tcp_rpc"}:
            self.active_sync_mode = "tcp_rpc"
        else:
            self.active_sync_mode = "disk_reload"

    def generate(
        self,
        prompt_ids_list: Sequence[Sequence[int]],
        *,
        n_samples: int,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        seed: int | None = None,
    ) -> list[list[list[int]]]:
        self._conn.send(
            {
                "cmd": "generate",
                "prompt_ids_list": [[int(t) for t in ids] for ids in prompt_ids_list],
                "n_samples": int(n_samples),
                "temperature": float(temperature),
                "top_p": float(top_p),
                "max_new_tokens": int(max_new_tokens),
                "seed": seed,
            }
        )
        reply = self._conn.recv()
        if not reply.get("ok"):
            raise RuntimeError(f"vLLM generation failed: {reply.get('error')}")
        return reply["generations"]

    def _sync_via_tcp(self, model: torch.nn.Module) -> dict[str, Any]:
        # Synchronize the trainer GPU before handing off tensors to the TCP thread and bind the
        # thread to the trainer's CUDA device so it never initializes a stray context on GPU 0.
        train_cuda_idx: int | None = None
        for p in model.parameters():
            if p.device.type == "cuda":
                train_cuda_idx = p.device.index
                torch.cuda.synchronize(p.device)
                break

        auth_token = secrets.token_hex(_TCP_AUTH_LEN // 2)
        listen_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        listen_sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        listen_sock.bind(("127.0.0.1", 0))
        host, port = listen_sock.getsockname()
        listen_sock.listen(1)

        stop_event = threading.Event()
        server_err: list[BaseException] = []
        sent_box: list[int] = [0]

        def _serve() -> None:
            try:
                if train_cuda_idx is not None:
                    torch.cuda.set_device(train_cuda_idx)
                sent_box[0] = stream_weights_tcp_server(
                    model.named_parameters(),
                    auth_token,
                    listen_sock=listen_sock,
                    stop_event=stop_event,
                )
            except BaseException as exc:
                server_err.append(exc)
            finally:
                try:
                    listen_sock.close()
                except Exception:
                    pass

        thread = threading.Thread(target=_serve, daemon=True)
        thread.start()

        reply: dict[str, Any] | None = None
        try:
            self._conn.send(
                {
                    "cmd": "sync_tcp",
                    "host": host,
                    "port": int(port),
                    "auth_token": auth_token,
                }
            )
            reply = self._conn.recv()
        finally:
            if reply is None or not reply.get("ok"):
                # Wake accept() loop immediately (< 0.25s) instead of waiting 120s.
                stop_event.set()
                try:
                    listen_sock.close()
                except Exception:
                    pass
                thread.join(timeout=5.0)
            else:
                thread.join(timeout=130.0)
                if thread.is_alive():
                    stop_event.set()
                    try:
                        listen_sock.close()
                    except Exception:
                        pass

        if reply is None or not reply.get("ok"):
            err_msg = reply.get("error") if isinstance(reply, dict) else "worker pipe closed"
            raise RuntimeError(f"vLLM TCP weight sync failed: {err_msg}")
        if thread.is_alive():
            raise RuntimeError("Weight-sync TCP server thread timed out.")
        if server_err:
            raise RuntimeError(f"Weight-sync TCP server error: {server_err[0]!r}") from server_err[0]
        result = dict(reply.get("result") or {})
        result["sent_count"] = sent_box[0]
        return result

    def _sync_via_disk(self, model: torch.nn.Module, tokenizer: Any) -> dict[str, Any]:
        target_dir = self._sync_dir / "latest"
        tmp_dir = self._sync_dir / "staging"
        if tmp_dir.exists():
            shutil.rmtree(tmp_dir)
        tmp_dir.mkdir(parents=True, exist_ok=True)
        save_grpo_checkpoint(model, tokenizer, tmp_dir, base_model_hint=self.base_model_hint)
        if target_dir.exists():
            shutil.rmtree(target_dir)
        tmp_dir.rename(target_dir)

        self._conn.send({"cmd": "sync_dir", "sync_dir": str(target_dir)})
        reply = self._conn.recv()
        if not reply.get("ok"):
            raise RuntimeError(f"vLLM disk_reload sync failed: {reply.get('error')}")
        return {"loaded_count": -1, "checksum": None}

    def sync_weights(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        *,
        verify_checksum: bool = True,
        checksum_tol: float = 1e-5,
    ) -> dict[str, Any]:
        if self.active_sync_mode == "tcp_rpc":
            trainer_checksum = compute_model_probe_checksum(model.named_parameters())
            try:
                res = self._sync_via_tcp(model)
                loaded_count = int(res.get("loaded_count", 0))
                vllm_checksum = float(res.get("checksum", float("nan")))
                if loaded_count <= 0 or not math.isfinite(vllm_checksum):
                    raise RuntimeError(
                        f"Invalid TCP sync result: loaded_count={loaded_count}, checksum={vllm_checksum}."
                    )
                if verify_checksum and abs(vllm_checksum - trainer_checksum) > checksum_tol:
                    raise RuntimeError(
                        f"Weight-sync checksum mismatch: vllm={vllm_checksum:.8f} vs "
                        f"trainer={trainer_checksum:.8f} (tol={checksum_tol})."
                    )
                res["trainer_checksum"] = trainer_checksum
                res["mode"] = "tcp_rpc"
                return res
            except Exception as exc:
                if self.weight_sync_mode == "tcp_rpc":
                    raise
                print(
                    f"[grpo:sync] tcp_rpc sync failed ({exc!r}); switching to disk_reload fallback.",
                    flush=True,
                )
                self.active_sync_mode = "disk_reload"

        res = self._sync_via_disk(model, tokenizer)
        res["mode"] = "disk_reload"
        return res

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            if self._proc is not None and self._proc.is_alive() and self._conn is not None:
                self._conn.send({"cmd": "shutdown"})
                if self._conn.poll(30.0):
                    self._conn.recv()
        except Exception:
            pass
        try:
            if self._conn is not None:
                self._conn.close()
        except Exception:
            pass
        try:
            if self._proc is not None:
                self._proc.join(timeout=30.0)
                if self._proc.is_alive():
                    self._proc.terminate()
                    self._proc.join(timeout=10.0)
        except Exception:
            pass
        shutil.rmtree(self._sync_dir, ignore_errors=True)


class LocalHFRolloutBackend:
    """In-process Hugging Face rollout backend for CPU/single-device tests and debugging."""

    def __init__(
        self,
        rollout_model: torch.nn.Module,
        tokenizer: Any,
        *,
        device: torch.device | str = "cpu",
        engine_max_model_len: int | None = None,
    ) -> None:
        self.model = rollout_model
        self.tokenizer = tokenizer
        self.device = torch.device(device)
        self.engine_max_model_len = engine_max_model_len
        self.model.to(self.device)
        self.model.eval()
        self.active_sync_mode = "local_hf"
        self.sync_calls = 0

    @torch.inference_mode()
    def generate(
        self,
        prompt_ids_list: Sequence[Sequence[int]],
        *,
        n_samples: int,
        temperature: float,
        top_p: float,
        max_new_tokens: int,
        seed: int | None = None,
    ) -> list[list[list[int]]]:
        if seed is not None:
            torch.manual_seed(int(seed))
        pad_id = int(self.tokenizer.pad_token_id)
        eos_id = int(self.tokenizer.eos_token_id)
        do_sample = temperature > 0.0
        self.model.eval()

        all_gens: list[list[list[int]]] = []
        for p_ids in prompt_ids_list:
            prompt_t = torch.tensor([list(p_ids)], dtype=torch.long, device=self.device)
            prompt_t = prompt_t.repeat(int(n_samples), 1)
            attn_t = torch.ones_like(prompt_t)
            gen_kwargs: dict[str, Any] = {
                "max_new_tokens": int(max_new_tokens),
                "do_sample": do_sample,
                "pad_token_id": pad_id,
                "eos_token_id": eos_id,
                "use_cache": True,
            }
            if do_sample:
                gen_kwargs["temperature"] = float(temperature)
                gen_kwargs["top_p"] = float(top_p)
            out_ids = self.model.generate(
                input_ids=prompt_t,
                attention_mask=attn_t,
                **gen_kwargs,
            )
            p_len = len(p_ids)
            cands = [out_ids[i, p_len:].tolist() for i in range(int(n_samples))]
            all_gens.append(cands)
        return all_gens

    def sync_weights(
        self,
        model: torch.nn.Module,
        tokenizer: Any,
        *,
        verify_checksum: bool = True,
        checksum_tol: float = 1e-5,
    ) -> dict[str, Any]:
        del tokenizer
        state = {k: v.detach().to(self.device) for k, v in model.state_dict().items()}
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.sync_calls += 1
        trainer_cs = compute_model_probe_checksum(model.named_parameters())
        rollout_cs = compute_model_probe_checksum(self.model.named_parameters())
        if verify_checksum and abs(rollout_cs - trainer_cs) > checksum_tol:
            raise RuntimeError(
                f"LocalHF sync checksum mismatch: {rollout_cs:.8f} vs {trainer_cs:.8f}."
            )
        return {
            "mode": "local_hf",
            "loaded_count": len(state),
            "checksum": rollout_cs,
            "trainer_checksum": trainer_cs,
        }

    def close(self) -> None:
        return None


# ---------------------------------------------------------------------------
# Prompt loading, strict-only reward grading, checkpointing, and GRPO loop
# ---------------------------------------------------------------------------


def load_grpo_prompts(
    *,
    num_prompts: int = 8192,
    prompt_offset: int = 100000,
    max_prompt_chars: int = 3500,
    data_seed: int = 42,
) -> list[dict[str, Any]]:
    """Load strictly decontaminated, Stage-1-disjoint ``NuminaMath-CoT`` prompts with parsed golds.

    Passes fixed ``max_chars=3500`` and ``data_seed`` to ``load_numinamath_train`` so ``prompt_offset``
    aligns identically with Stage-1's dataset stream, then filters ``len(problem) <= max_prompt_chars``
    and verifiable ``gold_parsed`` afterwards.
    """
    if not _is_strict_int(max_prompt_chars) or max_prompt_chars < 1:
        raise ValueError(f"max_prompt_chars must be an integer >= 1, got {max_prompt_chars!r}.")
    raw = load_numinamath_train(
        n_samples=num_prompts,
        max_chars=_STAGE1_MAX_SOLUTION_CHARS,
        seed=data_seed,
        offset=prompt_offset,
    )
    prompts: list[dict[str, Any]] = []
    skipped_unparseable = 0
    skipped_long_prompt = 0
    for row in raw:
        question = str(row["question"]).strip()
        if len(question) > max_prompt_chars:
            skipped_long_prompt += 1
            continue
        gold = str(row["answer"]).strip()
        gold_parsed = _parse_math_expression(gold, is_extracted_expr=True)
        if not gold_parsed:
            skipped_unparseable += 1
            continue
        prompts.append(
            {
                "question": question,
                "prompt_text": format_zero_shot_prompt(question),
                "gold": gold,
                "gold_parsed": gold_parsed,
                "source": str(row.get("source", "")),
            }
        )
    if skipped_unparseable > 0 or skipped_long_prompt > 0:
        print(
            f"[grpo:data] Filtered {skipped_long_prompt} long prompts (>{max_prompt_chars} chars) "
            f"and {skipped_unparseable} unparseable golds; kept {len(prompts)} prompts "
            f"(offset={prompt_offset}, data_seed={data_seed}).",
            flush=True,
        )
    return prompts


def grade_rollout_group(
    responses: Sequence[str],
    gold: str,
    *,
    gold_parsed: Sequence[Any] | None = None,
    format_reward: float = 0.0,
) -> tuple[list[float], list[bool], list[bool]]:
    """Grade one prompt's ``G`` completions using strict ``\\boxed{...}`` verification only.

    Avoids running full-text lenient ``math_verify.parse`` on unboxed 1024-token completions
    (preventing 5s+5s per-rollout timeout spikes on weak/base models).
    """
    if gold_parsed is None:
        gold_parsed = _parse_math_expression(gold, is_extracted_expr=True) if gold.strip() else []
    strict_cache: dict[str, bool] = {}

    rewards: list[float] = []
    strict_flags: list[bool] = []
    boxed_flags: list[bool] = []
    for text in responses:
        boxed_pred = extract_last_boxed(text)
        is_boxed = boxed_pred is not None
        if is_boxed:
            assert boxed_pred is not None
            if boxed_pred in strict_cache:
                is_correct = strict_cache[boxed_pred]
            else:
                is_correct = verify_math_answer(
                    boxed_pred,
                    gold,
                    is_extracted_expr=True,
                    gold_parsed=gold_parsed,
                )
                strict_cache[boxed_pred] = is_correct
        else:
            is_correct = False

        r = (1.0 if is_correct else 0.0) + (float(format_reward) if is_boxed else 0.0)
        rewards.append(r)
        strict_flags.append(is_correct)
        boxed_flags.append(is_boxed)
    return rewards, strict_flags, boxed_flags


def save_grpo_checkpoint(
    model: torch.nn.Module,
    tokenizer: Any | None,
    ckpt_dir: Path,
    *,
    base_model_hint: str | None = None,
    saved_use_cache: bool | None = True,
) -> None:
    """Save HF model + tokenizer + multimodal processor files, restoring ``config.use_cache``."""
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    cfg = getattr(model, "config", None)
    had_use_cache = cfg is not None and hasattr(cfg, "use_cache")
    prev_use_cache = getattr(cfg, "use_cache", None) if had_use_cache else None
    try:
        if had_use_cache and saved_use_cache is not None:
            cfg.use_cache = saved_use_cache
        if hasattr(model, "save_pretrained"):
            model.save_pretrained(ckpt_dir)
        else:
            torch.save(model.state_dict(), ckpt_dir / "model.pt")
    finally:
        if had_use_cache:
            cfg.use_cache = prev_use_cache

    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(ckpt_dir)
    hint = base_model_hint or getattr(cfg, "_name_or_path", None)
    if isinstance(hint, str) and hint:
        _copy_multimodal_processor_files(hint, ckpt_dir)


def _decode_for_grading(tokenizer: Any, token_ids: Sequence[int]) -> str:
    return str(tokenizer.decode(list(token_ids), skip_special_tokens=True))


def grpo_train_loop(
    model: torch.nn.Module,
    tokenizer: Any,
    prompts: Sequence[Mapping[str, Any]],
    rollout_backend: Any,
    *,
    output_dir: Path,
    num_generations: int = 16,
    prompts_per_step: int = 16,
    max_steps: int = 200,
    ppo_epochs: int = 1,
    micro_batch_size: int = 2,
    max_new_tokens: int = 1024,
    temperature: float = 1.0,
    top_p: float = 1.0,
    lr: float = 1e-6,
    weight_decay: float = 0.0,
    warmup_ratio: float = 0.05,
    max_grad_norm: float = 1.0,
    clip_eps_low: float = 0.2,
    clip_eps_high: float = 0.2,
    adv_norm: str = "none",
    kl_beta: float = 0.0,
    ref_model: torch.nn.Module | None = None,
    format_reward: float = 0.0,
    lm_head_chunk_tokens: int = 256,
    gradient_checkpointing: bool = True,
    seed: int = 42,
    log_every: int = 1,
    save_every: int = 100,
    save_final: bool = True,
    device: torch.device | str = "cpu",
    base_model_hint: str | None = None,
    reward_fn: Callable[[Sequence[str], Mapping[str, Any]], tuple[list[float], list[bool], list[bool]]]
    | None = None,
) -> list[dict[str, Any]]:
    """Run the synchronous Dr. GRPO / GRPO RLVR training loop."""
    if not _is_strict_int(num_generations) or num_generations < 2:
        raise ValueError(f"num_generations must be an integer >= 2, got {num_generations!r}.")
    if not _is_strict_int(prompts_per_step) or prompts_per_step < 1:
        raise ValueError(f"prompts_per_step must be an integer >= 1, got {prompts_per_step!r}.")
    if not _is_strict_int(max_steps) or max_steps < 1:
        raise ValueError(f"max_steps must be an integer >= 1, got {max_steps!r}.")
    if not _is_strict_int(ppo_epochs) or ppo_epochs < 1:
        raise ValueError(f"ppo_epochs must be an integer >= 1, got {ppo_epochs!r}.")
    if not _is_strict_int(micro_batch_size) or micro_batch_size < 1:
        raise ValueError(f"micro_batch_size must be an integer >= 1, got {micro_batch_size!r}.")
    if not _is_strict_int(max_new_tokens) or max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be an integer >= 1, got {max_new_tokens!r}.")
    if not _is_strict_int(lm_head_chunk_tokens) or lm_head_chunk_tokens < 1:
        raise ValueError(f"lm_head_chunk_tokens must be an integer >= 1, got {lm_head_chunk_tokens!r}.")
    if not _is_strict_int(save_every) or save_every < 0:
        raise ValueError(f"save_every must be an integer >= 0, got {save_every!r}.")
    if not _is_strict_int(log_every) or log_every < 0:
        raise ValueError(f"log_every must be an integer >= 0, got {log_every!r}.")
    if not prompts:
        raise ValueError("prompts must be non-empty.")
    if not _is_finite_float(temperature) or float(temperature) <= 0.0:
        raise ValueError(f"temperature must be finite and > 0 for GRPO sampling, got {temperature!r}.")
    if not _is_finite_float(top_p) or not (0.0 < float(top_p) <= 1.0):
        raise ValueError(f"top_p must be finite and in (0, 1], got {top_p!r}.")
    if not _is_finite_float(lr) or float(lr) <= 0.0:
        raise ValueError(f"lr must be finite and > 0, got {lr!r}.")
    if not _is_finite_float(weight_decay) or float(weight_decay) < 0.0:
        raise ValueError(f"weight_decay must be finite and >= 0, got {weight_decay!r}.")
    if not _is_finite_float(warmup_ratio) or not (0.0 <= float(warmup_ratio) <= 1.0):
        raise ValueError(f"warmup_ratio must be finite and in [0, 1], got {warmup_ratio!r}.")
    if not _is_finite_float(max_grad_norm) or float(max_grad_norm) <= 0.0:
        raise ValueError(f"max_grad_norm must be finite and > 0, got {max_grad_norm!r}.")
    if not _is_finite_float(clip_eps_low) or float(clip_eps_low) <= 0.0:
        raise ValueError(f"clip_eps_low must be finite and > 0, got {clip_eps_low!r}.")
    if not _is_finite_float(clip_eps_high) or float(clip_eps_high) <= 0.0:
        raise ValueError(f"clip_eps_high must be finite and > 0, got {clip_eps_high!r}.")
    if not _is_finite_float(kl_beta) or float(kl_beta) < 0.0:
        raise ValueError(f"kl_beta must be finite and >= 0, got {kl_beta!r}.")
    if not _is_finite_float(format_reward):
        raise ValueError(f"format_reward must be finite, got {format_reward!r}.")
    if float(kl_beta) > 0.0 and ref_model is None:
        raise ValueError("ref_model must be provided when kl_beta > 0.")
    if tokenizer.pad_token_id is None:
        raise ValueError("tokenizer.pad_token_id must be set.")

    set_seed(seed)
    device = torch.device(device)
    model.to(device)
    orig_use_cache: bool | None = None
    if hasattr(model, "config") and hasattr(model.config, "use_cache"):
        orig_use_cache = bool(model.config.use_cache)
        model.config.use_cache = False
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.train()

    # Keep ref_model on CPU between steps so 8B + kl_beta > 0 never OOMs an 80 GB A100.
    if ref_model is not None:
        ref_model.to("cpu")
        if hasattr(ref_model, "config"):
            ref_model.config.use_cache = False
        ref_model.eval()
        for p in ref_model.parameters():
            p.requires_grad_(False)

    pad_token_id = int(tokenizer.pad_token_id)
    eos_token_id = (
        int(tokenizer.eos_token_id) if getattr(tokenizer, "eos_token_id", None) is not None else None
    )

    optimizer = build_grpo_optimizer(model, lr=lr, weight_decay=weight_decay)
    warmup_steps = (
        max(1, int(max_steps * warmup_ratio))
        if warmup_ratio > 0 and max_steps > 1
        else 0
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = output_dir / "grpo_metrics.jsonl"
    if metrics_path.exists():
        metrics_path.unlink()
    # Clean stale intermediate checkpoints from aborted runs so EVAL_INTERMEDIATE never sees them.
    for stale_ckpt in output_dir.glob("step_*"):
        if stale_ckpt.is_dir():
            shutil.rmtree(stale_ckpt)

    # Pre-tokenize prompts and filter any exceeding rollout engine max_model_len upfront.
    engine_max_len = getattr(rollout_backend, "engine_max_model_len", None)
    max_prompt_tokens: int | None = None
    if _is_strict_int(engine_max_len) and int(engine_max_len) > 0:
        max_prompt_tokens = max(1, int(engine_max_len) - max_new_tokens)

    filtered_prompts: list[Mapping[str, Any]] = []
    encoded_prompts: list[list[int]] = []
    skipped_too_long_tok = 0
    for item in prompts:
        p_ids = list(tokenizer.encode(str(item["prompt_text"]), add_special_tokens=True))
        if not p_ids:
            continue
        if max_prompt_tokens is not None and len(p_ids) > max_prompt_tokens:
            skipped_too_long_tok += 1
            continue
        filtered_prompts.append(item)
        encoded_prompts.append(p_ids)

    if skipped_too_long_tok > 0:
        print(
            f"[grpo:data] Filtered {skipped_too_long_tok} prompts exceeding "
            f"max_prompt_tokens={max_prompt_tokens} (engine_max_model_len={engine_max_len}); "
            f"{len(filtered_prompts)} prompts remaining.",
            flush=True,
        )
    if not filtered_prompts:
        raise ValueError(
            f"No prompts remain after token-length filtering (max_prompt_tokens={max_prompt_tokens})."
        )

    # Mandatory startup weight-sync parity verification before step 1.
    t_sync0 = time.time()
    init_sync = rollout_backend.sync_weights(model, tokenizer, verify_checksum=True)
    print(
        f"[grpo:init] Startup weight sync verified: mode={init_sync.get('mode')} "
        f"loaded={init_sync.get('loaded_count')} checksum={init_sync.get('checksum')} "
        f"({time.time() - t_sync0:.2f}s)",
        flush=True,
    )

    n_prompts = len(filtered_prompts)
    prompt_order: list[int] = []
    epoch_cursor = 0
    order_pos = 0

    def _next_prompt_indices(k: int) -> list[int]:
        nonlocal prompt_order, epoch_cursor, order_pos
        picked: list[int] = []
        while len(picked) < k:
            if order_pos >= len(prompt_order):
                rng = random.Random(seed + epoch_cursor * 10007)
                prompt_order = list(range(n_prompts))
                rng.shuffle(prompt_order)
                epoch_cursor += 1
                order_pos = 0
            take = min(k - len(picked), len(prompt_order) - order_pos)
            picked.extend(prompt_order[order_pos : order_pos + take])
            order_pos += take
        return picked

    telemetry_rows: list[dict[str, Any]] = []
    verified_first_update_sync = False

    for step in range(1, max_steps + 1):
        step_t0 = time.time()
        batch_indices = _next_prompt_indices(prompts_per_step)
        batch_prompt_ids = [encoded_prompts[idx] for idx in batch_indices]

        # 1) Rollout generation on GPU 0 (vLLM)
        rollout_t0 = time.time()
        raw_generations = rollout_backend.generate(
            batch_prompt_ids,
            n_samples=num_generations,
            temperature=temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            seed=seed + step * 1009,
        )
        rollout_sec = time.time() - rollout_t0

        if len(raw_generations) != len(batch_indices):
            raise RuntimeError(
                f"Rollout backend returned {len(raw_generations)} prompt groups, "
                f"expected {len(batch_indices)}."
            )

        # 2) Trim response IDs (keeping EOS), decode, and grade exact binary rewards
        flat_prompt_ids: list[list[int]] = []
        flat_resp_ids: list[list[int]] = []
        flat_rewards: list[float] = []
        flat_strict: list[bool] = []
        flat_boxed: list[bool] = []
        flat_hit_eos: list[bool] = []
        group_correct_counts: list[int] = []
        group_informative_flags: list[bool] = []

        for p_local_idx, (prompt_idx, raw_cands) in enumerate(zip(batch_indices, raw_generations)):
            if len(raw_cands) != num_generations:
                raise RuntimeError(
                    f"Prompt {p_local_idx} returned {len(raw_cands)} rollouts, expected {num_generations}."
                )
            p_ids = batch_prompt_ids[p_local_idx]
            cleaned_ids_grp: list[list[int]] = []
            decoded_grp: list[str] = []
            for raw_ids in raw_cands:
                c_ids, hit_eos = trim_response_token_ids(
                    raw_ids,
                    eos_token_id=eos_token_id,
                    pad_token_id=pad_token_id,
                    max_new_tokens=max_new_tokens,
                )
                cleaned_ids_grp.append(c_ids)
                flat_hit_eos.append(hit_eos)
                decoded_grp.append(_decode_for_grading(tokenizer, c_ids))

            item = filtered_prompts[prompt_idx]
            if reward_fn is not None:
                grp_rewards, grp_strict, grp_boxed = reward_fn(decoded_grp, item)
            else:
                grp_rewards, grp_strict, grp_boxed = grade_rollout_group(
                    decoded_grp,
                    str(item["gold"]),
                    gold_parsed=item.get("gold_parsed"),
                    format_reward=format_reward,
                )

            flat_prompt_ids.extend([p_ids] * num_generations)
            flat_resp_ids.extend(cleaned_ids_grp)
            flat_rewards.extend(grp_rewards)
            flat_strict.extend(grp_strict)
            flat_boxed.extend(grp_boxed)
            group_correct_counts.append(sum(1 for ok in grp_strict if ok))
            group_informative_flags.append(not all(r == grp_rewards[0] for r in grp_rewards))

        # 3) Group-relative advantages (Dr. GRPO default: mean-centered, no std division)
        flat_advantages = compute_group_advantages(
            flat_rewards,
            group_size=num_generations,
            adv_norm=adv_norm,
        )

        total_rollouts = len(flat_resp_ids)
        total_groups = len(group_correct_counts)
        mean_reward = sum(flat_rewards) / float(total_rollouts)
        strict_acc = sum(1.0 for x in flat_strict if x) / float(total_rollouts)
        boxed_rate = sum(1.0 for x in flat_boxed if x) / float(total_rollouts)
        pass_at_g = sum(1.0 for c in group_correct_counts if c > 0) / float(total_groups)
        frac_all_zero = sum(1.0 for c in group_correct_counts if c == 0) / float(total_groups)
        frac_all_one = (
            sum(1.0 for c in group_correct_counts if c == num_generations) / float(total_groups)
        )
        frac_informative = sum(1.0 for inf in group_informative_flags if inf) / float(total_groups)
        resp_lens = [len(r) for r in flat_resp_ids]
        mean_resp_len = sum(resp_lens) / float(total_rollouts)
        frac_truncated = sum(1.0 for hit in flat_hit_eos if not hit) / float(total_rollouts)

        # Active rollouts: skip zero-advantage rollouts when kl_beta == 0 (mathematically exact
        # because Dr. GRPO normalizes by constant total_rollouts * max_new_tokens).
        active_indices = [
            i
            for i in range(total_rollouts)
            if len(flat_resp_ids[i]) > 0
            and (float(kl_beta) > 0.0 or flat_advantages[i] != 0.0)
        ]

        loss_norm_denom = float(total_rollouts * max_new_tokens)

        lr_mult = cosine_lr_multiplier(step - 1, max_steps, warmup_steps)
        current_lr = lr * lr_mult
        for group in optimizer.param_groups:
            group["lr"] = current_lr

        train_t0 = time.time()
        sync_sec = 0.0
        skipped_zero_adv = len(active_indices) == 0

        agg_pg_sum = 0.0
        agg_kl_sum = 0.0
        agg_approx_kl_sum = 0.0
        agg_ent_sum = 0.0
        agg_clip_count = 0.0
        agg_resp_tokens = 0.0
        grad_norm = 0.0

        if not skipped_zero_adv:
            active_indices.sort(key=lambda idx: len(flat_prompt_ids[idx]) + len(flat_resp_ids[idx]))
            mb_index_slices: list[list[int]] = [
                active_indices[s : s + micro_batch_size]
                for s in range(0, len(active_indices), micro_batch_size)
            ]

            need_cached_old_logp = ppo_epochs > 1
            cached_old_logps: list[torch.Tensor] = []
            cached_ref_logps: list[torch.Tensor] = []

            # Free any prior grads before temporarily moving ref_model onto GPU 1.
            optimizer.zero_grad(set_to_none=True)

            if need_cached_old_logp:
                model.eval()
                try:
                    with torch.no_grad():
                        for mb_idx_slice in mb_index_slices:
                            mb = collate_rollout_microbatch(
                                [flat_prompt_ids[i] for i in mb_idx_slice],
                                [flat_resp_ids[i] for i in mb_idx_slice],
                                pad_token_id=pad_token_id,
                            )
                            mb_ids = mb["input_ids"].to(device, non_blocking=True)
                            mb_attn = mb["attention_mask"].to(device, non_blocking=True)
                            mb_rmask = mb["response_mask"].to(device, non_blocking=True)
                            old_lp, _ = compute_response_logprobs_and_entropy(
                                model,
                                mb_ids,
                                mb_attn,
                                mb_rmask,
                                chunk_tokens=lm_head_chunk_tokens,
                                checkpoint_lm_head=False,
                            )
                            cached_old_logps.append(old_lp.detach().cpu())
                            del mb_ids, mb_attn, mb_rmask
                finally:
                    model.train()

            if float(kl_beta) > 0.0:
                assert ref_model is not None
                ref_model.to(device)
                try:
                    with torch.no_grad():
                        for mb_idx_slice in mb_index_slices:
                            mb = collate_rollout_microbatch(
                                [flat_prompt_ids[i] for i in mb_idx_slice],
                                [flat_resp_ids[i] for i in mb_idx_slice],
                                pad_token_id=pad_token_id,
                            )
                            mb_ids = mb["input_ids"].to(device, non_blocking=True)
                            mb_attn = mb["attention_mask"].to(device, non_blocking=True)
                            mb_rmask = mb["response_mask"].to(device, non_blocking=True)
                            ref_lp, _ = compute_response_logprobs_and_entropy(
                                ref_model,
                                mb_ids,
                                mb_attn,
                                mb_rmask,
                                chunk_tokens=lm_head_chunk_tokens,
                                checkpoint_lm_head=False,
                            )
                            cached_ref_logps.append(ref_lp.detach().cpu())
                            del mb_ids, mb_attn, mb_rmask
                finally:
                    ref_model.to("cpu")
                    if device.type == "cuda":
                        torch.cuda.empty_cache()

            prev_trainer_checksum = (
                compute_model_probe_checksum(model.named_parameters())
                if not verified_first_update_sync
                else None
            )

            for _ppo_ep in range(ppo_epochs):
                optimizer.zero_grad(set_to_none=True)
                ep_pg_sum = 0.0
                ep_kl_sum = 0.0
                ep_approx_kl_sum = 0.0
                ep_ent_sum = 0.0
                ep_clip_count = 0.0
                ep_resp_tokens = 0.0

                for mb_pos, mb_idx_slice in enumerate(mb_index_slices):
                    mb = collate_rollout_microbatch(
                        [flat_prompt_ids[i] for i in mb_idx_slice],
                        [flat_resp_ids[i] for i in mb_idx_slice],
                        pad_token_id=pad_token_id,
                    )
                    mb_ids = mb["input_ids"].to(device, non_blocking=True)
                    mb_attn = mb["attention_mask"].to(device, non_blocking=True)
                    mb_rmask = mb["response_mask"].to(device, non_blocking=True)
                    mb_adv = torch.tensor(
                        [flat_advantages[i] for i in mb_idx_slice],
                        dtype=torch.float32,
                        device=device,
                    )

                    new_lp, ent_t = compute_response_logprobs_and_entropy(
                        model,
                        mb_ids,
                        mb_attn,
                        mb_rmask,
                        chunk_tokens=lm_head_chunk_tokens,
                        checkpoint_lm_head=gradient_checkpointing,
                    )
                    old_lp = (
                        cached_old_logps[mb_pos].to(device, non_blocking=True)
                        if need_cached_old_logp
                        else new_lp.detach()
                    )
                    ref_lp = (
                        cached_ref_logps[mb_pos].to(device, non_blocking=True)
                        if float(kl_beta) > 0.0
                        else None
                    )
                    shift_rmask = mb_rmask[:, 1:]

                    mb_loss, mb_stats = compute_grpo_token_loss(
                        new_logp=new_lp,
                        old_logp=old_lp,
                        advantages=mb_adv,
                        resp_mask=shift_rmask,
                        clip_eps_low=clip_eps_low,
                        clip_eps_high=clip_eps_high,
                        kl_beta=kl_beta,
                        ref_logp=ref_lp,
                        loss_norm_denom=loss_norm_denom,
                    )
                    mb_loss.backward()

                    ep_pg_sum += mb_stats["pg_sum"]
                    ep_kl_sum += mb_stats["kl_sum"]
                    ep_approx_kl_sum += mb_stats["approx_kl_sum"]
                    ep_clip_count += mb_stats["clip_count"]
                    ep_resp_tokens += mb_stats["resp_tokens"]
                    ep_ent_sum += float((ent_t * shift_rmask.to(dtype=torch.float32)).sum().item())

                    del mb_ids, mb_attn, mb_rmask, mb_adv, new_lp, ent_t, old_lp, ref_lp, mb_loss

                grad_norm = float(
                    torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item()
                )
                if not math.isfinite(grad_norm):
                    raise RuntimeError(f"Non-finite grad_norm={grad_norm!r} at GRPO step {step}.")
                optimizer.step()
                optimizer.zero_grad(set_to_none=True)

                agg_pg_sum = ep_pg_sum
                agg_kl_sum = ep_kl_sum
                agg_approx_kl_sum = ep_approx_kl_sum
                agg_ent_sum = ep_ent_sum
                agg_clip_count = ep_clip_count
                agg_resp_tokens = ep_resp_tokens

            train_sec = time.time() - train_t0

            # 4) Sync updated GPU 1 policy weights -> GPU 0 rollout engine
            sync_t0 = time.time()
            verify_now = not verified_first_update_sync
            sync_res = rollout_backend.sync_weights(
                model, tokenizer, verify_checksum=verify_now
            )
            sync_sec = time.time() - sync_t0
            if verify_now and sync_res.get("mode") in {"tcp_rpc", "local_hf"}:
                trainer_after = sync_res.get("trainer_checksum")
                vllm_after = sync_res.get("checksum")
                if (
                    prev_trainer_checksum is not None
                    and trainer_after is not None
                    and abs(float(trainer_after) - float(prev_trainer_checksum)) > 0.0
                ):
                    verified_first_update_sync = True
                    print(
                        f"[grpo:sync] Post-step-{step} weight movement sync verified: "
                        f"vllm={vllm_after:.8f} trainer={trainer_after:.8f} "
                        f"(delta={float(trainer_after) - float(prev_trainer_checksum):+.3e}, "
                        f"{sync_sec:.2f}s)",
                        flush=True,
                    )
        else:
            train_sec = time.time() - train_t0

        tok_denom = max(agg_resp_tokens, 1.0)
        pg_loss_val = agg_pg_sum / loss_norm_denom
        kl_loss_val = agg_kl_sum / loss_norm_denom
        total_loss_val = pg_loss_val + float(kl_beta) * kl_loss_val
        mean_entropy = agg_ent_sum / tok_denom if agg_resp_tokens > 0 else 0.0
        mean_approx_kl = agg_approx_kl_sum / tok_denom if agg_resp_tokens > 0 else 0.0
        clip_frac = agg_clip_count / tok_denom if agg_resp_tokens > 0 else 0.0
        step_sec = time.time() - step_t0

        row: dict[str, Any] = {
            "step": step,
            "lr": current_lr,
            "loss": total_loss_val,
            "pg_loss": pg_loss_val,
            "kl_loss": kl_loss_val,
            "mean_reward": mean_reward,
            "strict_acc": strict_acc,
            "boxed_rate": boxed_rate,
            "pass_at_g": pass_at_g,
            "frac_all_zero": frac_all_zero,
            "frac_all_one": frac_all_one,
            "frac_informative": frac_informative,
            "active_rollouts": len(active_indices),
            "mean_resp_len": mean_resp_len,
            "frac_truncated": frac_truncated,
            "entropy": mean_entropy,
            "approx_kl": mean_approx_kl,
            "clip_frac": clip_frac,
            "grad_norm": grad_norm,
            "skipped_zero_adv": skipped_zero_adv,
            "rollout_sec": round(rollout_sec, 3),
            "train_sec": round(train_sec, 3),
            "sync_sec": round(sync_sec, 3),
            "step_sec": round(step_sec, 3),
        }
        telemetry_rows.append(row)
        with metrics_path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, allow_nan=False) + "\n")

        if step == 1 or step == max_steps or (log_every > 0 and step % log_every == 0):
            print(
                f"[grpo] step={step}/{max_steps} lr={current_lr:.2e} "
                f"acc={100*strict_acc:.1f}% pass@{num_generations}={100*pass_at_g:.1f}% "
                f"boxed={100*boxed_rate:.1f}% info={100*frac_informative:.1f}% "
                f"len={mean_resp_len:.0f} trunc={100*frac_truncated:.1f}% "
                f"H={mean_entropy:.3f} clip={100*clip_frac:.1f}% gnorm={grad_norm:.2f} "
                f"t=({rollout_sec:.1f}r+{train_sec:.1f}t+{sync_sec:.1f}s={step_sec:.1f}s)",
                flush=True,
            )

        if save_every > 0 and step % save_every == 0 and (step < max_steps or not save_final):
            ckpt_dir = output_dir / f"step_{step}"
            save_grpo_checkpoint(
                model,
                tokenizer,
                ckpt_dir,
                base_model_hint=base_model_hint,
                saved_use_cache=True if orig_use_cache is None else orig_use_cache,
            )
            print(f"[grpo] Saved intermediate checkpoint to {ckpt_dir}", flush=True)

    if save_final:
        final_dir = output_dir / "final"
        save_grpo_checkpoint(
            model,
            tokenizer,
            final_dir,
            base_model_hint=base_model_hint,
            saved_use_cache=True if orig_use_cache is None else orig_use_cache,
        )
        print(f"[grpo] Saved final checkpoint to {final_dir}", flush=True)

    return telemetry_rows


def _resolve_base_model_hint(model_path: str) -> str:
    """Resolve the upstream HF model ID (needed for Gemma-3 processor backfill on local Stage-1 ckpts)."""
    p = Path(model_path)
    if p.is_dir():
        for cand in (p / "train_config.json", p.parent / "train_config.json"):
            if cand.is_file():
                try:
                    cfg = json.loads(cand.read_text(encoding="utf-8"))
                    mid = cfg.get("model_id")
                    if isinstance(mid, str) and mid:
                        return mid
                except Exception:
                    pass
    return model_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="2-GPU Stage-2 Dr. GRPO / GRPO trainer (GPU 0 = vLLM rollouts, GPU 1 = PyTorch trainer)."
    )
    parser.add_argument("--model_path", type=str, required=True, help="Initial HF checkpoint or model ID.")
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--num_generations", type=int, default=16, help="Rollouts per prompt (G).")
    parser.add_argument("--prompts_per_step", type=int, default=16, help="Unique prompts per GRPO step.")
    parser.add_argument("--max_steps", type=int, default=200)
    parser.add_argument("--ppo_epochs", type=int, default=1)
    parser.add_argument("--micro_batch_size", type=int, default=2)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument("--temperature", type=float, default=1.0)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--lr", type=float, default=1e-6)
    parser.add_argument("--weight_decay", type=float, default=0.0)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--clip_eps", type=float, default=0.2, help="Lower PPO/GRPO clip epsilon.")
    parser.add_argument(
        "--clip_eps_high",
        type=float,
        default=None,
        help="Upper PPO/GRPO clip epsilon (defaults to --clip_eps; e.g., 0.28 for DAPO clip-higher).",
    )
    parser.add_argument(
        "--adv_norm",
        type=str,
        default="none",
        choices=("none", "std"),
        help="'none' = Dr. GRPO mean-centered advantages (default); 'std' = classic GRPO.",
    )
    parser.add_argument("--kl_beta", type=float, default=0.0)
    parser.add_argument("--format_reward", type=float, default=0.0)
    parser.add_argument("--lm_head_chunk_tokens", type=int, default=256)
    parser.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
    parser.add_argument("--num_prompts", type=int, default=8192)
    parser.add_argument(
        "--prompt_offset",
        type=int,
        default=100000,
        help="Skip first N decontaminated NuminaMath-CoT rows (default 100000, disjoint from Stage-1).",
    )
    parser.add_argument(
        "--data_seed",
        type=int,
        default=42,
        help="Dataset shuffle seed matching Stage-1 (kept separate from RL --seed to preserve disjointness).",
    )
    parser.add_argument("--max_prompt_chars", type=int, default=3500)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=1)
    parser.add_argument("--save_every", type=int, default=100)
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=sorted(DTYPE_MAP.keys()),
    )
    parser.add_argument(
        "--rollout_backend",
        type=str,
        default="vllm",
        choices=("vllm", "hf"),
    )
    parser.add_argument("--rollout_gpu", type=int, default=0)
    parser.add_argument("--train_gpu", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.88)
    parser.add_argument("--max_model_len", type=int, default=4096)
    parser.add_argument(
        "--weight_sync_mode",
        type=str,
        default="auto",
        choices=("auto", "tcp_rpc", "disk_reload"),
    )
    parser.add_argument(
        "--sync_tmp_root",
        type=str,
        default=None,
        help="Optional fast node-local dir (e.g., $JOB_TMP) for disk_reload fallback staging.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    clip_eps_high = float(args.clip_eps if args.clip_eps_high is None else args.clip_eps_high)
    base_model_hint = _resolve_base_model_hint(args.model_path)

    print(
        f"[grpo] Loading Stage-2 prompts from AI-MO/NuminaMath-CoT "
        f"(offset={args.prompt_offset}, num_prompts={args.num_prompts}, data_seed={args.data_seed}) ...",
        flush=True,
    )
    prompts = load_grpo_prompts(
        num_prompts=args.num_prompts,
        prompt_offset=args.prompt_offset,
        max_prompt_chars=args.max_prompt_chars,
        data_seed=args.data_seed,
    )
    if not prompts:
        raise ValueError(
            f"Loaded 0 verifiable prompts (prompt_offset={args.prompt_offset}, "
            f"num_prompts={args.num_prompts}, max_prompt_chars={args.max_prompt_chars})."
        )
    print(f"[grpo] Loaded {len(prompts)} verifiable Stage-2 prompts.", flush=True)

    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    rollout_backend: Any = None
    ref_model: torch.nn.Module | None = None
    try:
        if args.rollout_backend == "vllm":
            rollout_cvd, train_local_idx = parse_gpu_split(
                rollout_gpu_index=args.rollout_gpu,
                train_gpu_index=args.train_gpu,
            )
            sync_root = Path(args.sync_tmp_root) if args.sync_tmp_root else None
            if sync_root is None and os.environ.get("JOB_TMP"):
                sync_root = Path(os.environ["JOB_TMP"])

            print(
                f"[grpo] Spawning isolated vLLM rollout worker on GPU {rollout_cvd} "
                f"(sync_mode={args.weight_sync_mode}, mem_util={args.gpu_memory_utilization}) ...",
                flush=True,
            )
            # Spawn GPU-0 vLLM BEFORE initializing any CUDA context in the trainer process.
            rollout_backend = VllmSubprocessRolloutBackend(
                model_path=args.model_path,
                rollout_cuda_visible=rollout_cvd,
                dtype=args.dtype,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                weight_sync_mode=args.weight_sync_mode,
                sync_tmp_root=sync_root,
                base_model_hint=base_model_hint,
            )
            train_device = torch.device(f"cuda:{train_local_idx}")
            torch.cuda.set_device(train_device)
        else:
            train_device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

        dtype = resolve_dtype(args.dtype, train_device)
        print(
            f"[grpo] Loading policy model {args.model_path} on {train_device} ({dtype}) ...",
            flush=True,
        )
        model = AutoModelForCausalLM.from_pretrained(
            args.model_path,
            torch_dtype=dtype,
            trust_remote_code=True,
        )
        if args.kl_beta > 0.0:
            print(
                f"[grpo] Loading frozen reference model (kl_beta={args.kl_beta}, CPU-offloaded between steps) ...",
                flush=True,
            )
            ref_model = AutoModelForCausalLM.from_pretrained(
                args.model_path,
                torch_dtype=dtype,
                trust_remote_code=True,
            )

        if args.rollout_backend == "hf":
            rollout_model = AutoModelForCausalLM.from_pretrained(
                args.model_path,
                torch_dtype=dtype,
                trust_remote_code=True,
            )
            rollout_backend = LocalHFRolloutBackend(
                rollout_model,
                tokenizer,
                device=train_device,
                engine_max_model_len=args.max_model_len,
            )

        output_dir = Path(args.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)
        cfg_payload = {
            **vars(args),
            "clip_eps_high": clip_eps_high,
            "model_id": base_model_hint,
            "resolved_dtype": str(dtype),
            "train_device": str(train_device),
            "active_sync_mode": getattr(rollout_backend, "active_sync_mode", "unknown"),
            "n_verifiable_prompts": len(prompts),
        }
        _atomic_write_text(output_dir / "grpo_config.json", json.dumps(cfg_payload, indent=2))
        _atomic_write_text(
            output_dir / "train_config.json",
            json.dumps({"model_id": base_model_hint, "mode": "grpo", **cfg_payload}, indent=2),
        )

        grpo_train_loop(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            rollout_backend=rollout_backend,
            output_dir=output_dir,
            num_generations=args.num_generations,
            prompts_per_step=args.prompts_per_step,
            max_steps=args.max_steps,
            ppo_epochs=args.ppo_epochs,
            micro_batch_size=args.micro_batch_size,
            max_new_tokens=args.max_new_tokens,
            temperature=args.temperature,
            top_p=args.top_p,
            lr=args.lr,
            weight_decay=args.weight_decay,
            warmup_ratio=args.warmup_ratio,
            max_grad_norm=args.max_grad_norm,
            clip_eps_low=args.clip_eps,
            clip_eps_high=clip_eps_high,
            adv_norm=args.adv_norm,
            kl_beta=args.kl_beta,
            ref_model=ref_model,
            format_reward=args.format_reward,
            lm_head_chunk_tokens=args.lm_head_chunk_tokens,
            gradient_checkpointing=args.gradient_checkpointing,
            seed=args.seed,
            log_every=args.log_every,
            save_every=args.save_every,
            save_final=True,
            device=train_device,
            base_model_hint=base_model_hint,
        )
    finally:
        if rollout_backend is not None:
            rollout_backend.close()
        if ref_model is not None:
            del ref_model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
