"""Unit tests for support/dominance gating, Truncated Set-KD, and gate calibration."""

from __future__ import annotations

import json
import math
import re
import subprocess
import sys
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from scripts import calibrate_gates, summarize_runs, train
from scripts.cache_sets import build_set_cache
from src.formatting import format_target
from src.losses import compute_set_loss, compute_weighted_sft_loss
from src.sets import materialize_token_sets, materialize_token_sets_with_stats


class _TinyByteTokenizer:
    pad_token_id = 0
    bos_token_id = 1
    eos_token_id = 2
    all_special_ids = [0, 1, 2]
    pad_token = "<pad>"
    eos_token = "<eos>"

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [3 + (b % 120) for b in text.encode("utf-8")]
        if add_special_tokens:
            ids = [self.bos_token_id] + ids
        return ids

    def decode(self, ids: list[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        for i in ids:
            ii = int(i)
            if ii in (0, 1, 2):
                if not skip_special_tokens:
                    out.append(f"<sp:{ii}>")
            else:
                out.append(chr(32 + ((ii - 3) % 90)))
        return "".join(out)

    def save_pretrained(self, out_dir: Path) -> None:
        Path(out_dir).mkdir(parents=True, exist_ok=True)
        (Path(out_dir) / "tokenizer_config.json").write_text("{}", encoding="utf-8")


def _make_tiny_qwen3(seed: int = 123, vocab_size: int = 128) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=512,
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
    )
    return Qwen3ForCausalLM(cfg)


def test_set_kd_exact_logit_gradient_and_kl_decomposition_identity() -> None:
    """Verify dL/dz = p - q on S_t (+p outside) and kl_set == set_nll + KL(q || p_cond)."""
    torch.manual_seed(7)
    B, T, V, K = 2, 6, 20, 4
    logits = torch.randn((B, T, V), dtype=torch.float32, requires_grad=True)
    labels = torch.full((B, T), -100, dtype=torch.long)
    s_ids = torch.full((B, T, K), -1, dtype=torch.int32)
    s_weights = torch.zeros((B, T, K), dtype=torch.float32)

    rows_spec = [
        (0, 2, [3, 7, 11, -1], [0.50, 0.35, 0.15, 0.0]),
        (0, 3, [4, -1, -1, -1], [1.0, 0.0, 0.0, 0.0]),
        (0, 4, [5, 1, 9, 15], [0.20, 0.40, 0.25, 0.15]),
        (0, 5, [6, 12, -1, -1], [0.70, 0.30, 0.0, 0.0]),
        (1, 3, [8, 2, 14, -1], [0.10, 0.60, 0.30, 0.0]),
        (1, 4, [9, -1, -1, -1], [1.0, 0.0, 0.0, 0.0]),
    ]
    for b, t, ids_row, w_row in rows_spec:
        labels[b, t] = ids_row[0]
        s_ids[b, t] = torch.tensor(ids_row, dtype=torch.int32)
        s_weights[b, t] = torch.tensor(w_row, dtype=torch.float32)

    loss_kd, m_kd = compute_set_loss(logits, labels, s_ids, mode="set_kd", s_weights=s_weights)
    grad_actual = torch.autograd.grad(loss_kd, logits)[0]

    probs = F.softmax(logits[:, :-1, :].detach(), dim=-1)
    q_full = torch.zeros_like(probs)
    n_valid = len(rows_spec)
    for b, t, ids_row, w_row in rows_spec:
        for tid, wv in zip(ids_row, w_row):
            if tid >= 0:
                q_full[b, t - 1, tid] = wv

    grad_expected = torch.zeros_like(logits)
    for b, t, _, _ in rows_spec:
        grad_expected[b, t - 1] = (probs[b, t - 1] - q_full[b, t - 1]) / float(n_valid)
    assert torch.allclose(grad_actual, grad_expected, atol=1e-6, rtol=1e-5)

    # Exact KL decomposition identity: kl_set == set_nll + KL(q_t || p_theta_cond_on_S).
    loss_nll, _ = compute_set_loss(logits.detach(), labels, s_ids, mode="set_nll")
    cond_kls: list[float] = []
    for b, t, ids_row, w_row in rows_spec:
        valid_ids = [tid for tid in ids_row if tid >= 0]
        q_vec = torch.tensor([w for tid, w in zip(ids_row, w_row) if tid >= 0], dtype=torch.float32)
        p_sub = probs[b, t - 1, valid_ids]
        p_cond = p_sub / p_sub.sum()
        kl_cond = float((q_vec * (q_vec.clamp_min(1e-30).log() - p_cond.clamp_min(1e-30).log())).sum().item())
        cond_kls.append(kl_cond)
    mean_cond_kl = sum(cond_kls) / float(len(cond_kls))
    assert m_kd["kl_set"] == pytest.approx(float(loss_nll.item()) + mean_cond_kl, abs=1e-5, rel=1e-5)


def test_singleton_equivalence_set_kd_set_nll_sft_with_gating_and_eos() -> None:
    """When tau_y, alpha_y, or force_singleton_ids collapses sets to singletons, set_kd == set_nll == sft."""
    torch.manual_seed(19)
    B, T, V = 1, 5, 24
    eos_id = 2
    target_ids = torch.tensor([[5, 6, 7, eos_id]], dtype=torch.int32)
    alt_ids = torch.tensor([[[10, 11], [12, 13], [14, 15], [16, 17]]], dtype=torch.int32)
    alt_scores = torch.tensor([[[0.50, 0.20], [0.60, 0.10], [0.01, 0.01], [0.95, 0.02]]], dtype=torch.float32)
    max_score = torch.tensor([[0.50, 0.60, 0.90, 0.95]], dtype=torch.float32)
    y_scores = torch.tensor([[0.04, 0.15, 0.90, 0.01]], dtype=torch.float32)

    s_ids_t, s_w_t, stats = materialize_token_sets_with_stats(
        target_ids=target_ids,
        alt_ids=alt_ids,
        alt_scores=alt_scores,
        max_score=max_score,
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=3,
        force_singleton_ids=[eos_id],
        y_scores=y_scores,
        tau_y=0.10,
        alpha_y=0.50,
        return_weights=True,
    )
    assert s_w_t is not None
    assert (s_ids_t[..., 1:] == -1).all()
    assert torch.equal(s_w_t[..., 0], torch.ones((1, 4)))
    assert (s_w_t[..., 1:] == 0.0).all()
    assert stats["eos_forced_count"] == 1
    assert stats["support_gated_count"] == 1
    assert stats["dominance_gated_count"] == 2
    assert stats["any_gated_count"] == 2  # union deduplication across pos 0 & pos 1
    assert stats["open_count"] == 0

    labels = torch.cat([torch.tensor([[-100]], dtype=torch.long), target_ids.long()], dim=1)
    s_ids = torch.cat([torch.full((1, 1, 3), -1, dtype=torch.int32), s_ids_t], dim=1)
    s_weights = torch.cat([torch.zeros((1, 1, 3), dtype=torch.bfloat16), s_w_t.to(torch.bfloat16)], dim=1)

    logits = torch.randn((B, T, V), dtype=torch.float32)
    l1 = logits.clone().requires_grad_(True)
    l2 = logits.clone().requires_grad_(True)
    l3 = logits.clone().requires_grad_(True)

    loss_sft, _ = compute_weighted_sft_loss(l1, labels, None, mode="sft")
    loss_nll, _ = compute_set_loss(l2, labels, s_ids, mode="set_nll")
    loss_kd, m_kd = compute_set_loss(l3, labels, s_ids, mode="set_kd", s_weights=s_weights)

    g_sft = torch.autograd.grad(loss_sft, l1)[0]
    g_nll = torch.autograd.grad(loss_nll, l2)[0]
    g_kd = torch.autograd.grad(loss_kd, l3)[0]

    assert torch.allclose(loss_kd, loss_sft, atol=1e-6, rtol=1e-5)
    assert torch.allclose(loss_kd, loss_nll, atol=1e-6, rtol=1e-5)
    assert torch.allclose(g_kd, g_sft, atol=1e-6, rtol=1e-5)
    assert torch.allclose(g_kd, g_nll, atol=1e-6, rtol=1e-5)
    assert m_kd["mean_q_entropy"] == pytest.approx(0.0, abs=1e-6)
    assert m_kd["kl_set"] == pytest.approx(float(loss_sft.item()), abs=1e-5)


def test_bfloat16_roundtrip_32_slots_tiny_gold_subnormal_overflow_and_detach() -> None:
    """Verify bf16 32-slot renorm, tiny gold survival, subnormal/overflow float64 norm, and s_weights detach."""
    torch.manual_seed(33)
    K, V = 32, 48
    target_ids = torch.tensor([0], dtype=torch.int32)
    alt_ids = torch.arange(1, K, dtype=torch.int32).unsqueeze(0)
    raw_alts = torch.linspace(0.50, 0.05, steps=K - 1, dtype=torch.float32)
    alt_scores = raw_alts.unsqueeze(0)
    max_score = torch.tensor([0.50], dtype=torch.float32)
    y_scores = torch.tensor([1e-8], dtype=torch.float32)

    s_ids_1d, s_w_fp32 = materialize_token_sets(
        target_ids=target_ids,
        alt_ids=alt_ids,
        alt_scores=alt_scores,
        max_score=max_score,
        tau_abs=0.01,
        tau_rel=0.01,
        k_max=K,
        y_scores=y_scores,
        tau_y=0.0,
        return_weights=True,
    )
    s_w_bf16 = s_w_fp32.to(dtype=torch.bfloat16)
    assert float(s_w_bf16[0, 0].item()) > 0.0

    labels = torch.tensor([[-100, 0]], dtype=torch.long)
    s_ids = torch.cat([torch.full((1, 1, K), -1, dtype=torch.int32), s_ids_1d.unsqueeze(0)], dim=1)
    w_fp32_batched = torch.cat([torch.zeros((1, 1, K), dtype=torch.float32), s_w_fp32.unsqueeze(0)], dim=1)
    w_bf16_batched = torch.cat([torch.zeros((1, 1, K), dtype=torch.bfloat16), s_w_bf16.unsqueeze(0)], dim=1)

    logits_base = torch.zeros((1, 2, V), dtype=torch.float32)
    logits_base[0, 0, 0] = -25.0

    l_fp32 = logits_base.clone().requires_grad_(True)
    l_bf16 = logits_base.clone().requires_grad_(True)

    loss_fp32, m_fp32 = compute_set_loss(l_fp32, labels, s_ids, mode="set_kd", s_weights=w_fp32_batched)
    loss_bf16, m_bf16 = compute_set_loss(l_bf16, labels, s_ids, mode="set_kd", s_weights=w_bf16_batched)

    g_fp32 = torch.autograd.grad(loss_fp32, l_fp32)[0]
    g_bf16 = torch.autograd.grad(loss_bf16, l_bf16)[0]

    assert math.isfinite(float(loss_bf16.item())) and math.isfinite(m_bf16["kl_set"])
    assert g_bf16[0, 0, 0].item() < 0.0  # strictly positive upward push on tiny gold token
    assert torch.allclose(g_bf16, g_fp32, atol=5e-3, rtol=2e-2)
    assert m_bf16["mean_q_entropy"] == pytest.approx(m_fp32["mean_q_entropy"], abs=5e-2)

    # Direct bfloat16 logits in compute_set_loss(mode="set_kd") -> float32 loss, bfloat16 grad.
    l_bf_in = logits_base.to(dtype=torch.bfloat16).detach().requires_grad_(True)
    loss_bf_in, _ = compute_set_loss(l_bf_in, labels, s_ids, mode="set_kd", s_weights=w_bf16_batched)
    assert loss_bf_in.dtype == torch.float32
    g_bf_in = torch.autograd.grad(loss_bf_in, l_bf_in)[0]
    assert g_bf_in.dtype == torch.bfloat16 and torch.isfinite(g_bf_in).all()

    # Reviewer 1 S1: Subnormal (1e-40) and float32-sum-overflow (2e38) normalize cleanly to [0.5, 0.5].
    for val in (1e-40, 2e38):
        s_i, s_w = materialize_token_sets(
            target_ids=torch.tensor([3], dtype=torch.int32),
            alt_ids=torch.tensor([[4]], dtype=torch.int32),
            alt_scores=torch.tensor([[val]], dtype=torch.float32),
            max_score=torch.tensor([val], dtype=torch.float32),
            tau_abs=0.0,
            tau_rel=0.0,
            k_max=2,
            y_scores=torch.tensor([val], dtype=torch.float32),
            return_weights=True,
        )
        assert s_w[0].tolist() == pytest.approx([0.5, 0.5], abs=1e-6)
        l_ex = torch.randn((1, 2, 8), requires_grad=True)
        lbl_ex = torch.tensor([[-100, 3]], dtype=torch.long)
        sid_ex = torch.cat([torch.full((1, 1, 2), -1, dtype=torch.int32), s_i.unsqueeze(0)], dim=1)
        sw_ex = torch.cat([torch.zeros((1, 1, 2), dtype=torch.float32), s_w.unsqueeze(0)], dim=1)
        loss_ex, _ = compute_set_loss(l_ex, lbl_ex, sid_ex, mode="set_kd", s_weights=sw_ex)
        assert torch.isfinite(loss_ex) and torch.isfinite(torch.autograd.grad(loss_ex, l_ex)[0]).all()

    # Reviewer 1 S2: s_weights must be detached (no grad leak and no NaN grad under extreme logits).
    l_ext = torch.tensor([[[-3e38, 3e38, 0.0, 0.0], [0.0] * 4]], dtype=torch.float32, requires_grad=True)
    w_req = torch.tensor([[[0.0, 0.0], [0.0, 1.0]]], dtype=torch.float32, requires_grad=True)
    loss_ext, _ = compute_set_loss(
        l_ext,
        torch.tensor([[-100, 0]], dtype=torch.long),
        torch.tensor([[[-1, -1], [0, 1]]], dtype=torch.int32),
        mode="set_kd",
        s_weights=w_req,
    )
    loss_ext.backward()
    assert w_req.grad is None
    assert l_ext.grad is not None and torch.isfinite(l_ext.grad).all()


def test_alpha_y_post_admission_order_and_sets_boundary_cases() -> None:
    """Verify post-admission alpha_y order, exact boundaries, k_max=1, k_alt=0, empty, dedup, and NaN guards."""
    target_ids = torch.tensor([5, 6, 7], dtype=torch.int32)
    alt_ids = torch.tensor([[5, 10, 11], [11, 12, 13], [12, 13, 14]], dtype=torch.int32)
    alt_scores = torch.tensor([[0.90, 0.20, 0.01], [0.20, 0.01, 0.01], [0.60, 0.01, 0.01]], dtype=torch.float32)
    max_score = torch.tensor([0.20, 0.90, 0.60], dtype=torch.float32)
    y_scores = torch.tensor([0.15, 0.05, 0.20], dtype=torch.float32)

    s_ids, s_weights, stats = materialize_token_sets_with_stats(
        target_ids=target_ids,
        alt_ids=alt_ids,
        alt_scores=alt_scores,
        max_score=max_score,
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=3,
        y_scores=y_scores,
        tau_y=0.0,
        alpha_y=0.50,
        return_weights=True,
    )
    assert s_weights is not None
    assert s_ids[0].tolist() == [5, 10, -1]
    assert s_weights[0].tolist() == pytest.approx([0.15 / 0.35, 0.20 / 0.35, 0.0], abs=1e-6)
    assert s_ids[1].tolist() == [6, -1, -1]
    assert s_weights[1].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    assert s_ids[2].tolist() == [7, -1, -1]
    assert s_weights[2].tolist() == pytest.approx([1.0, 0.0, 0.0], abs=1e-6)
    assert stats["dominance_gated_count"] == 1
    assert stats["open_count"] == 1
    assert stats["gold_dominated_open_count"] == 1

    # Exact boundary equality: y_scores == tau_y and y_scores == alpha_y * m_alt stay OPEN.
    s_eq, w_eq = materialize_token_sets(
        target_ids=torch.tensor([3], dtype=torch.int32),
        alt_ids=torch.tensor([[4]], dtype=torch.int32),
        alt_scores=torch.tensor([[0.40]], dtype=torch.float32),
        max_score=torch.tensor([0.40], dtype=torch.float32),
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=2,
        y_scores=torch.tensor([0.20], dtype=torch.float32),
        tau_y=0.20,
        alpha_y=0.50,
        return_weights=True,
    )
    assert s_eq[0].tolist() == [3, 4]
    assert w_eq[0].tolist() == pytest.approx([1.0 / 3.0, 2.0 / 3.0], abs=1e-6)

    # Duplicate alt_ids with assume_unique=False + return_weights=True keeps max score once.
    s_dup, w_dup = materialize_token_sets(
        target_ids=torch.tensor([3], dtype=torch.int32),
        alt_ids=torch.tensor([[9, 9]], dtype=torch.int32),
        alt_scores=torch.tensor([[0.40, 0.20]], dtype=torch.float32),
        max_score=torch.tensor([0.40], dtype=torch.float32),
        k_max=3,
        assume_unique=False,
        y_scores=torch.tensor([0.40], dtype=torch.float32),
        return_weights=True,
    )
    assert s_dup[0].tolist() == [3, 9, -1]
    assert w_dup[0].tolist() == pytest.approx([0.5, 0.5, 0.0], abs=1e-6)

    # k_max=1, k_alt=0, and empty target_ids all behave cleanly.
    s_k1, w_k1, st_k1 = materialize_token_sets_with_stats(
        target_ids=torch.tensor([3, -100], dtype=torch.int32),
        alt_ids=torch.tensor([[4], [5]], dtype=torch.int32),
        alt_scores=torch.tensor([[0.5], [0.5]], dtype=torch.float32),
        max_score=torch.tensor([0.5, 0.5], dtype=torch.float32),
        k_max=1,
        y_scores=torch.tensor([0.5, 0.0], dtype=torch.float32),
        tau_y=0.1,
        alpha_y=0.5,
        return_weights=True,
    )
    assert s_k1.tolist() == [[3], [-1]] and w_k1 is not None and w_k1.tolist() == [[1.0], [0.0]]
    assert st_k1["total_tokens"] == 1 and st_k1["total_singletons"] == 1

    s_k0, w_k0 = materialize_token_sets(
        target_ids=torch.tensor([3], dtype=torch.int32),
        alt_ids=torch.empty((1, 0), dtype=torch.int32),
        alt_scores=torch.empty((1, 0), dtype=torch.float32),
        max_score=torch.tensor([0.5], dtype=torch.float32),
        k_max=3,
        y_scores=torch.tensor([0.5], dtype=torch.float32),
        return_weights=True,
    )
    assert s_k0.tolist() == [[3, -1, -1]] and w_k0.tolist() == [[1.0, 0.0, 0.0]]

    s_emp, w_emp, st_emp = materialize_token_sets_with_stats(
        target_ids=torch.empty((0,), dtype=torch.int32),
        alt_ids=torch.empty((0, 2), dtype=torch.int32),
        alt_scores=torch.empty((0, 2), dtype=torch.float32),
        max_score=torch.empty((0,), dtype=torch.float32),
        k_max=3,
        y_scores=torch.empty((0,), dtype=torch.float32),
        return_weights=True,
    )
    assert s_emp.shape == (0, 3) and w_emp is not None and w_emp.shape == (0, 3)
    assert st_emp["total_tokens"] == 0

    # Reviewer 1 M2: NaN in alt_scores or max_score must raise ValueError.
    with pytest.raises(ValueError, match="NaN"):
        materialize_token_sets(
            torch.tensor([3], dtype=torch.int32),
            torch.tensor([[4, 5]], dtype=torch.int32),
            torch.tensor([[float("nan"), 0.5]]),
            torch.tensor([0.5]),
            y_scores=torch.tensor([0.5]),
            return_weights=True,
        )
    with pytest.raises(ValueError, match="max_score"):
        materialize_token_sets(
            torch.tensor([3], dtype=torch.int32),
            torch.tensor([[4, 5]], dtype=torch.int32),
            torch.tensor([[0.6, 0.5]]),
            torch.tensor([float("nan")]),
            y_scores=torch.tensor([0.5]),
            return_weights=True,
        )


def test_zero_weight_valid_slot_underflow_all_pad_and_validation_guards() -> None:
    """Zero-weight valid slot, denom=0 underflow, all-pad batches, and all validation guards."""
    s_ids_u, s_w_u = materialize_token_sets(
        target_ids=torch.tensor([3], dtype=torch.int32),
        alt_ids=torch.tensor([[4]], dtype=torch.int32),
        alt_scores=torch.tensor([[0.0]], dtype=torch.float32),
        max_score=torch.tensor([0.0], dtype=torch.float32),
        tau_abs=0.0,
        tau_rel=0.0,
        k_max=2,
        y_scores=torch.tensor([0.0], dtype=torch.float32),
        return_weights=True,
    )
    assert s_ids_u[0].tolist() == [3, 4] and s_w_u[0].tolist() == pytest.approx([1.0, 0.0])

    logits = torch.tensor([[[0.0, 0.0, 0.0, -1e4, 2.0, 0.0], [0.0] * 6]], dtype=torch.float32, requires_grad=True)
    labels = torch.tensor([[-100, 3]], dtype=torch.long)
    s_ids = torch.tensor([[[-1, -1], [3, 4]]], dtype=torch.int32)
    s_weights = torch.tensor([[[0.0, 0.0], [0.0, 1.0]]], dtype=torch.float32)

    loss, metrics = compute_set_loss(logits, labels, s_ids, mode="set_kd", s_weights=s_weights)
    grad = torch.autograd.grad(loss, logits)[0]
    assert torch.isfinite(loss) and torch.isfinite(grad).all()
    assert math.isfinite(metrics["kl_set"]) and metrics["kl_set"] >= 0.0
    assert metrics["mean_q_entropy"] == pytest.approx(0.0, abs=1e-6)

    # All-(-100) and T==1 batches with mode="set_kd" return zero loss + kl_set/mean_q_entropy=0.0.
    zero_loss, zero_m = compute_set_loss(
        logits.detach(),
        torch.full((1, 2), -100, dtype=torch.long),
        torch.full((1, 2, 2), -1, dtype=torch.int32),
        mode="set_kd",
        s_weights=torch.zeros((1, 2, 2), dtype=torch.float32),
    )
    assert float(zero_loss.item()) == 0.0 and zero_m["kl_set"] == 0.0 and zero_m["mean_q_entropy"] == 0.0

    t1_loss, t1_m = compute_set_loss(
        torch.randn((1, 1, 6)),
        torch.tensor([[3]], dtype=torch.long),
        torch.tensor([[[3, -1]]], dtype=torch.int32),
        mode="set_kd",
        s_weights=torch.tensor([[[1.0, 0.0]]], dtype=torch.float32),
    )
    assert float(t1_loss.item()) == 0.0 and t1_m["kl_set"] == 0.0 and t1_m["mean_q_entropy"] == 0.0

    # Validation guards (including M3 dtype/mode checks & NaN/negative/pad/sum checks).
    with pytest.raises(ValueError, match="s_weights must be provided"):
        compute_set_loss(logits.detach(), labels, s_ids, mode="set_kd")
    with pytest.raises(ValueError, match="floating-point"):
        compute_set_loss(logits.detach(), labels, s_ids, mode="set_kd", s_weights=s_ids)
    with pytest.raises(ValueError, match="only supported when mode='set_kd'"):
        compute_set_loss(logits.detach(), labels, s_ids, mode="set_nll", s_weights=s_weights)
    with pytest.raises(ValueError, match="non-finite"):
        compute_set_loss(
            logits.detach(), labels, s_ids, mode="set_kd",
            s_weights=torch.tensor([[[0.0, 0.0], [float("nan"), 1.0]]]),
        )
    with pytest.raises(ValueError, match="padded"):
        compute_set_loss(
            logits.detach(), labels, torch.tensor([[[-1, -1], [3, -1]]], dtype=torch.int32),
            mode="set_kd", s_weights=torch.tensor([[[0.0, 0.0], [0.5, 0.5]]]),
        )
    with pytest.raises(ValueError, match="sum to 1.0"):
        compute_set_loss(
            logits.detach(), labels, s_ids, mode="set_kd",
            s_weights=torch.tensor([[[0.0, 0.0], [0.4, 0.4]]]),
        )
    with pytest.raises(ValueError, match="negative"):
        compute_set_loss(
            logits.detach(), labels, s_ids, mode="set_kd",
            s_weights=torch.tensor([[[0.0, 0.0], [-0.1, 1.1]]]),
        )
    for bad_ty, bad_ay in ((1.5, 0.0), (True, 0.0), (0.0, -0.1), (0.0, False)):
        with pytest.raises(ValueError):
            materialize_token_sets(
                torch.tensor([3]), torch.tensor([[4]]), torch.tensor([[0.5]]), torch.tensor([0.5]),
                y_scores=torch.tensor([0.5]), tau_y=bad_ty, alpha_y=bad_ay,  # type: ignore[arg-type]
            )
    with pytest.raises(ValueError, match="y_scores"):
        materialize_token_sets(
            torch.tensor([3]), torch.tensor([[4]]), torch.tensor([[0.5]]), torch.tensor([0.5]),
            tau_y=0.1,
        )


def test_prepare_and_collate_set_kd_fs_priv_guard_pre_materialized_eos_and_errors() -> None:
    """Reviewer 2 S1, S2, M5, M6: fs_priv guard, pre-materialized EOS enforcement, and schema errors."""
    # 1. Reviewer 2 S1: fs_priv without y_score must fail loudly for set_kd or gating.
    rec_priv = {
        "prompt_zs_ids": torch.tensor([1], dtype=torch.int32),
        "target_ids": torch.tensor([10], dtype=torch.int32),
        "q0_probs": torch.tensor([0.05], dtype=torch.float16),
        "fs_priv": {
            "alt_ids": torch.tensor([[20, 21]], dtype=torch.int32),
            "alt_scores": torch.tensor([[0.35, 0.01]], dtype=torch.float16),
            "max_score": torch.tensor([0.60], dtype=torch.float16),
        },
    }
    with pytest.raises(ValueError, match="fs_priv.*p_fs_priv"):
        train.prepare_training_records([rec_priv], mode="set_kd", set_source="fs_priv", k_max=3)
    with pytest.raises(ValueError, match="fs_priv.*p_fs_priv"):
        train.prepare_training_records([rec_priv], mode="set_nll", set_source="fs_priv", k_max=3, alpha_y=0.5)

    # When fs_priv provides explicit y_score, it uses p_priv(y*) = 0.60 cleanly!
    rec_priv_ok = {
        **rec_priv,
        "fs_priv": {**rec_priv["fs_priv"], "y_score": torch.tensor([0.60], dtype=torch.float16)},
    }
    prep_priv, diag_priv = train.prepare_training_records(
        [rec_priv_ok], mode="set_kd", set_source="fs_priv", k_max=3, alpha_y=0.5
    )
    assert prep_priv[0]["target_s_ids"][0].tolist() == [10, 20, -1]
    assert prep_priv[0]["target_s_weights"][0].float().tolist() == pytest.approx(
        [0.60 / 0.95, 0.35 / 0.95, 0.0], abs=5e-3
    )
    assert diag_priv is not None and diag_priv["dominance_gated_frac"] == 0.0

    # 2. Reviewer 2 S2: pre-materialized target_s_ids MUST enforce force_singleton_ids + report eos_forced_frac.
    pre_eos = {
        "prompt_zs_ids": torch.tensor([1], dtype=torch.int32),
        "target_ids": torch.tensor([10, 2], dtype=torch.int32),
        "target_s_ids": torch.tensor([[10, 11, -1], [2, 30, -1]], dtype=torch.int32),
        "target_s_weights": torch.tensor([[0.6, 0.4, 0.0], [0.1, 0.9, 0.0]], dtype=torch.bfloat16),
    }
    for m in ("set_nll", "set_kd"):
        prep_p, diag_p = train.prepare_training_records(
            [pre_eos], mode=m, set_source="fs_blind", k_max=3, force_singleton_ids=[2]
        )
        assert prep_p[0]["target_s_ids"].tolist() == [[10, 11, -1], [2, -1, -1]]
        assert diag_p is not None and diag_p["eos_forced_frac"] == pytest.approx(0.5)
        if m == "set_kd":
            assert prep_p[0]["target_s_weights"][1].float().tolist() == pytest.approx([1.0, 0.0, 0.0])

    # Pre-materialized error branches: missing target_s_weights for set_kd, tau_y > 0 rejected.
    with pytest.raises(ValueError, match="target_s_weights"):
        train.prepare_training_records(
            [{k: v for k, v in pre_eos.items() if k != "target_s_weights"}],
            mode="set_kd",
            k_max=3,
        )
    with pytest.raises(ValueError, match="pre-materialized"):
        train.prepare_training_records([pre_eos], mode="set_kd", k_max=3, tau_y=0.05)

    # Empty records + missing q0_probs + mixed target_s_weights collation errors.
    emp_prep, emp_diag = train.prepare_training_records([], mode="set_kd", set_source="fs_blind", tau_y=0.05)
    assert emp_prep == [] and emp_diag is not None and emp_diag["any_gated_frac"] == 0.0

    rec_no_q0 = {
        "prompt_zs_ids": torch.tensor([1], dtype=torch.int32),
        "target_ids": torch.tensor([10], dtype=torch.int32),
        "fs_blind": {
            "alt_ids": torch.tensor([[20, 21]], dtype=torch.int32),
            "alt_scores": torch.tensor([[0.35, 0.01]], dtype=torch.float16),
            "max_score": torch.tensor([0.60], dtype=torch.float16),
        },
    }
    with pytest.raises(ValueError, match="q0_probs"):
        train.prepare_training_records([rec_no_q0], mode="set_kd", set_source="fs_blind", k_max=3)

    with pytest.raises(ValueError, match="Mixed batch schema.*target_s_weights"):
        train.collate_cached_batch(
            [pre_eos, {k: v for k, v in pre_eos.items() if k != "target_s_weights"}],
            pad_token_id=0,
        )
    with pytest.raises(ValueError, match="without 'target_s_ids'"):
        train.collate_cached_batch(
            [{k: v for k, v in pre_eos.items() if k != "target_s_ids"}],
            pad_token_id=0,
        )


def test_set_kd_grad_accum_bf16_train_main_and_nondegenerate_diagnostics(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Reviewer 2 M1 + M5: non-degenerate multi-token Set-KD grad-accum, bf16, precomputed handoff, main()."""
    tokenizer = _TinyByteTokenizer()
    base_model = _make_tiny_qwen3(seed=101)
    exemplars = [{"question": "Compute 1+1.", "reasoning": "1+1=2.", "answer": "2"}]
    examples = [
        {
            "question": f"Compute {i}+2.",
            "target_text": format_target(f"{i}+2={i + 2}.", str(i + 2)),
            "answer": str(i + 2),
        }
        for i in range(4)
    ]
    records, _ = build_set_cache(
        model=base_model,
        tokenizer=tokenizer,
        examples=examples,
        exemplars=exemplars,
        k_alt=7,
        max_target_tokens=128,
        max_fs_seq_len=512,
        batch_size=2,
        device="cpu",
        log_every=0,
    )
    # Perturb q0_probs and alt_scores across positions so open sets, support-gated, dominance-gated,
    # and gold-dominated open tokens ALL coexist (non-degenerate Set-KD test!).
    for rec in records:
        t_len = int(rec["target_ids"].numel())
        q0 = torch.full((t_len,), 0.45, dtype=torch.float16)
        alt_sc = rec["fs_blind"]["alt_scores"].float().clone()
        max_sc = rec["fs_blind"]["max_score"].float().clone()
        # Keep non-EOS positions diverse:
        # pos 0..3: strong open sets (y=0.45, alt0=0.40) -> open, not gated
        # pos 4..7: gold-dominated open sets (y=0.25, alt0=0.55) -> open under tau_y=0.10, alpha_y=0.40 (0.25 >= 0.22)
        # pos 8..11: dominance-gated only (y=0.15 >= tau_y=0.10, but 0.15 < 0.40*0.60=0.24)
        # pos 12..15: support-gated (y=0.04 < tau_y=0.10, alt0=0.60)
        alt_sc[:4, 0], alt_sc[:4, 1], max_sc[:4] = 0.40, 0.10, 0.45
        q0[4:8], alt_sc[4:8, 0], max_sc[4:8] = 0.25, 0.55, 0.55
        q0[8:12], alt_sc[8:12, 0], max_sc[8:12] = 0.15, 0.60, 0.60
        q0[12:16], alt_sc[12:16, 0], max_sc[12:16] = 0.04, 0.60, 0.60
        rec["q0_probs"] = q0
        rec["fs_blind"]["alt_scores"] = alt_sc.to(dtype=torch.float16)
        rec["fs_blind"]["max_score"] = max_sc.to(dtype=torch.float16)

    cache_path = tmp_path / "mini_sets.pt"
    torch.save({"metadata": {"model_id": "tiny-mock", "eos_token_id": 2}, "records": records}, cache_path)

    # 1. Exact grad-accum parity (micro=2 vs micro=4) on genuinely multi-token Set-KD!
    m_acc = _make_tiny_qwen3(seed=303)
    m_full = _make_tiny_qwen3(seed=303)
    rows_acc = train.train_loop(
        model=m_acc,
        records=records,
        pad_token_id=tokenizer.pad_token_id,
        mode="set_kd",
        output_dir=tmp_path / "kd_acc",
        lr=1e-3,
        global_batch_size=4,
        micro_batch_size=2,
        epochs=1,
        seed=42,
        log_every=1,
        gradient_checkpointing=False,
        device="cpu",
        tokenizer=tokenizer,
        save_final=False,
        set_source="fs_blind",
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=6,
        tau_y=0.10,
        alpha_y=0.40,
    )
    rows_full = train.train_loop(
        model=m_full,
        records=records,
        pad_token_id=tokenizer.pad_token_id,
        mode="set_kd",
        output_dir=tmp_path / "kd_full",
        lr=1e-3,
        global_batch_size=4,
        micro_batch_size=4,
        epochs=1,
        seed=42,
        log_every=1,
        gradient_checkpointing=False,
        device="cpu",
        tokenizer=tokenizer,
        save_final=False,
        set_source="fs_blind",
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=6,
        tau_y=0.10,
        alpha_y=0.40,
    )
    assert rows_acc[0]["mean_q_entropy"] > 0.05
    assert rows_acc[0]["kl_set"] < rows_acc[0]["loss"]
    assert rows_acc[0]["kl_set"] == pytest.approx(rows_full[0]["kl_set"], rel=1e-5, abs=1e-5)
    assert rows_acc[0]["mean_q_entropy"] == pytest.approx(rows_full[0]["mean_q_entropy"], rel=1e-5, abs=1e-5)
    for k, v_a in m_acc.state_dict().items():
        assert torch.allclose(v_a, m_full.state_dict()[k], atol=1e-5, rtol=1e-5), k

    # 2. Public prepare_training_records -> train_loop(precomputed_set_diagnostics=...) handoff (M5)
    prep_pub, diag_pub = train.prepare_training_records(
        records,
        mode="set_kd",
        set_source="fs_blind",
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=6,
        tau_y=0.10,
        alpha_y=0.40,
        force_singleton_ids=[0, 1, 2],
    )
    assert diag_pub is not None
    assert diag_pub["mean_set_size"] > 1.1
    assert 0.0 < diag_pub["singleton_frac"] < 1.0
    assert diag_pub["support_gated_frac"] > 0.0
    assert diag_pub["dominance_gated_frac"] > 0.0
    assert diag_pub["gold_dominated_open_frac"] > 0.0
    assert diag_pub["eos_forced_frac"] > 0.0

    m_pub = _make_tiny_qwen3(seed=303)
    rows_pub = train.train_loop(
        model=m_pub,
        records=prep_pub,
        pad_token_id=tokenizer.pad_token_id,
        mode="set_kd",
        output_dir=tmp_path / "kd_pub",
        lr=1e-3,
        global_batch_size=4,
        micro_batch_size=4,
        epochs=1,
        seed=42,
        log_every=1,
        gradient_checkpointing=False,
        device="cpu",
        tokenizer=tokenizer,
        save_final=False,
        precomputed_set_diagnostics=diag_pub,
    )
    assert rows_pub[0]["loss"] == pytest.approx(rows_full[0]["loss"], abs=1e-6)

    # 3. bfloat16 stability on multi-token Set-KD
    bf_model = _make_tiny_qwen3(seed=404).to(dtype=torch.bfloat16)
    bf_rows = train.train_loop(
        model=bf_model,
        records=records,
        pad_token_id=tokenizer.pad_token_id,
        mode="set_kd",
        output_dir=tmp_path / "kd_bf16",
        lr=5e-3,
        global_batch_size=4,
        micro_batch_size=2,
        epochs=1,
        max_steps=1,
        seed=42,
        log_every=1,
        gradient_checkpointing=True,
        device="cpu",
        tokenizer=tokenizer,
        save_final=False,
        set_source="fs_blind",
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=6,
        tau_y=0.10,
        alpha_y=0.40,
    )
    assert math.isfinite(bf_rows[0]["loss"]) and bf_rows[0]["mean_q_entropy"] > 0.05
    assert math.isfinite(bf_rows[0]["kl_set"]) and math.isfinite(bf_rows[0]["grad_norm"])

    # 4. End-to-end scripts.train.main() with --mode set_kd --tau_y --alpha_y
    monkeypatch.setattr(train.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **kw: tokenizer))
    monkeypatch.setattr(
        train.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(lambda *a, **kw: _make_tiny_qwen3(seed=505)),
    )
    out_dir = tmp_path / "main_kd"
    train.main(
        [
            "--model_id", "tiny-mock",
            "--cache_path", str(cache_path),
            "--mode", "set_kd",
            "--output_dir", str(out_dir),
            "--set_source", "fs_blind",
            "--tau_abs", "0.05",
            "--tau_rel", "0.25",
            "--k_max", "6",
            "--tau_y", "0.10",
            "--alpha_y", "0.40",
            "--global_batch_size", "4",
            "--micro_batch_size", "2",
            "--epochs", "1",
            "--max_steps", "1",
            "--log_every", "1",
            "--device", "cpu",
            "--dtype", "float32",
        ]
    )
    cfg = json.loads((out_dir / "train_config.json").read_text(encoding="utf-8"))
    diag = json.loads((out_dir / "set_diagnostics.json").read_text(encoding="utf-8"))
    assert cfg["set_diagnostics"] == diag
    assert diag["mean_set_size"] > 1.1 and diag["support_gated_frac"] > 0.0 and diag["dominance_gated_frac"] > 0.0
    assert (out_dir / "metrics.jsonl").read_text(encoding="utf-8") == (
        out_dir / "train_metrics.jsonl"
    ).read_text(encoding="utf-8")
    metric_row = json.loads((out_dir / "metrics.jsonl").read_text(encoding="utf-8").strip())
    assert metric_row["mean_q_entropy"] > 0.05 and metric_row["kl_set"] < metric_row["loss"]


def test_run_arm_resume_guard_arm_sorting_and_calibrate_gates_parity(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """Verify run_arm.sh mismatch guard, summarize_runs sorting/fields, and calibrate_gates parity."""
    repo_root = Path(__file__).resolve().parent.parent
    arm_script = (repo_root / "scripts" / "run_arm.sh").read_text(encoding="utf-8")
    assert "set_kd_fs_blind|set_kd_fs_overlap" in arm_script
    assert "set_kd_fs_priv" not in arm_script
    assert "--tau_y" in arm_script and "--alpha_y" in arm_script
    assert "\r\n" not in (repo_root / "scripts" / "run_arm.sh").read_bytes().decode("utf-8")

    # Reviewer 2 M4 + Fix-diff M1/M2: Execute the exact embedded train_config.json check snippet from run_arm.sh!
    m = re.search(
        r'"\$\{PYTHON_BIN\}" - \\\n[^\n]*"\$\{arm_dir\}/train_config\.json"[^\n]*\n[^\n]*\n[^\n]*<<\'PY\'[^\n]*\n(.*?)\nPY',
        arm_script,
        flags=re.DOTALL,
    )
    assert m is not None
    snippet = m.group(1)
    cfg_file = tmp_path / "train_config.json"
    base_cfg = {
        "model_id": "Qwen/Qwen3-4B-Base",
        "mode": "set_nll",
        "set_source": "fs_blind",
        "tau_abs": 0.05,
        "tau_rel": 0.25,
        "k_max": 8,
        "tau_y": 0.0,
        "alpha_y": 0.0,
        "lr": 2e-5,
        "epochs": 2,
        "global_batch_size": 64,
        "seed": 42,
    }
    cfg_file.write_text(json.dumps(base_cfg), encoding="utf-8")

    def _run_cfg_check(*args: str) -> int:
        return subprocess.run(
            [sys.executable, "-c", snippet, str(cfg_file), *args],
            capture_output=True,
            text=True,
        ).returncode

    # Exact match -> 0; tau_y mismatch -> 2.
    assert _run_cfg_check("set_nll", "fs_blind", "0.05", "0.25", "8", "0.0", "0.0", "0.5", "0.05", "2e-5", "2", "64", "42", "Qwen/Qwen3-4B-Base") == 0
    assert _run_cfg_check("set_nll", "fs_blind", "0.05", "0.25", "8", "0.05", "0.0", "0.5", "0.05", "2e-5", "2", "64", "42", "Qwen/Qwen3-4B-Base") == 2

    # Fix-diff M2: Gentler-SFT LR / EPOCHS / SEED mismatch -> 2 (never silently reuse stale sft checkpoint!).
    cfg_file.write_text(json.dumps({**base_cfg, "mode": "sft"}), encoding="utf-8")
    assert _run_cfg_check("sft", "", "0.05", "0.25", "8", "0.0", "0.0", "0.5", "0.05", "2e-5", "2", "64", "42", "Qwen/Qwen3-4B-Base") == 0
    assert _run_cfg_check("sft", "", "0.05", "0.25", "8", "0.0", "0.0", "0.5", "0.05", "1e-5", "2", "64", "42", "Qwen/Qwen3-4B-Base") == 2
    assert _run_cfg_check("sft", "", "0.05", "0.25", "8", "0.0", "0.0", "0.5", "0.05", "2e-5", "1", "64", "42", "Qwen/Qwen3-4B-Base") == 2

    # PriFT prift_mass prift_tau match / mismatch / null guard -> 0 / 2 / 2; prift_prob match -> 0.
    cfg_file.write_text(json.dumps({**base_cfg, "mode": "prift_mass", "prift_tau": 0.5}), encoding="utf-8")
    assert _run_cfg_check("prift_mass", "", "0.05", "0.25", "8", "0.0", "0.0", "0.5", "0.05", "2e-5", "2", "64", "42", "Qwen/Qwen3-4B-Base") == 0
    assert _run_cfg_check("prift_mass", "", "0.05", "0.25", "8", "0.0", "0.0", "0.4", "0.05", "2e-5", "2", "64", "42", "Qwen/Qwen3-4B-Base") == 2
    cfg_file.write_text(json.dumps({**base_cfg, "mode": "prift_mass", "prift_tau": None}), encoding="utf-8")
    assert _run_cfg_check("prift_mass", "", "0.05", "0.25", "8", "0.0", "0.0", "0.5", "0.05", "2e-5", "2", "64", "42", "Qwen/Qwen3-4B-Base") == 2
    cfg_file.write_text(json.dumps({**base_cfg, "mode": "prift_prob", "prift_tau": 0.5}), encoding="utf-8")
    assert _run_cfg_check("prift_prob", "", "0.05", "0.25", "8", "0.0", "0.0", "0.5", "0.05", "2e-5", "2", "64", "42", "Qwen/Qwen3-4B-Base") == 0

    # ASFT asft_kl_weight match / mismatch / null guard -> 0 / 2 / 2.
    cfg_file.write_text(json.dumps({**base_cfg, "mode": "asft", "asft_kl_weight": 0.05}), encoding="utf-8")
    assert _run_cfg_check("asft", "", "0.05", "0.25", "8", "0.0", "0.0", "0.5", "0.05", "2e-5", "2", "64", "42", "Qwen/Qwen3-4B-Base") == 0
    assert _run_cfg_check("asft", "", "0.05", "0.25", "8", "0.0", "0.0", "0.5", "0.10", "2e-5", "2", "64", "42", "Qwen/Qwen3-4B-Base") == 2
    cfg_file.write_text(json.dumps({**base_cfg, "mode": "asft", "asft_kl_weight": None}), encoding="utf-8")
    assert _run_cfg_check("asft", "", "0.05", "0.25", "8", "0.0", "0.0", "0.5", "0.05", "2e-5", "2", "64", "42", "Qwen/Qwen3-4B-Base") == 2

    # Fix-diff M1: Malformed/non-dict or null numeric train_config.json must exit 2 (never rc=1 overwrite!).
    cfg_file.write_text("[]", encoding="utf-8")
    assert _run_cfg_check("set_nll", "fs_blind", "0.05", "0.25", "8", "0.0", "0.0", "0.5", "0.05", "2e-5", "2", "64", "42", "Qwen/Qwen3-4B-Base") == 2
    cfg_file.write_text(
        json.dumps({"mode": "set_nll", "set_source": "fs_blind", "k_max": None, "tau_y": None}),
        encoding="utf-8",
    )
    assert _run_cfg_check("set_nll", "fs_blind", "0.05", "0.25", "8", "0.0", "0.0", "0.5", "0.05", "2e-5", "2", "64", "42", "Qwen/Qwen3-4B-Base") == 2

    # Fix-diff M3: Verify summarize_runs.collect_arm_records extracts all 9 new set_kd/gating fields.
    sum_root = tmp_path / "sum_root"
    arm_dir = sum_root / "set_kd_fs_blind_ty005"
    arm_dir.mkdir(parents=True)
    (arm_dir / "train_config.json").write_text(
        json.dumps({"mode": "set_kd", "set_source": "fs_blind", "tau_y": 0.05, "alpha_y": 0.25, "k_max": 8}),
        encoding="utf-8",
    )
    (arm_dir / "set_diagnostics.json").write_text(
        json.dumps(
            {
                "set_source": "fs_blind",
                "tau_abs": 0.05,
                "tau_rel": 0.25,
                "tau_y": 0.05,
                "alpha_y": 0.25,
                "k_max": 8,
                "mean_set_size": 1.32,
                "singleton_frac": 0.81,
                "support_gated_frac": 0.08,
                "dominance_gated_frac": 0.04,
                "any_gated_frac": 0.09,
                "gold_dominated_open_frac": 0.12,
                "eos_forced_frac": 0.005,
            }
        ),
        encoding="utf-8",
    )
    (arm_dir / "metrics.jsonl").write_text(
        json.dumps({"step": 100, "loss": 0.22, "alt_mass_share": 0.11, "kl_set": 0.04, "mean_q_entropy": 0.18}) + "\n",
        encoding="utf-8",
    )
    collected = summarize_runs.collect_arm_records(sum_root)
    td = collected["arms"][0]["train_diagnostics"]
    assert td["tau_y"] == pytest.approx(0.05)
    assert td["alpha_y"] == pytest.approx(0.25)
    assert td["support_gated_frac"] == pytest.approx(0.08)
    assert td["dominance_gated_frac"] == pytest.approx(0.04)
    assert td["any_gated_frac"] == pytest.approx(0.09)
    assert td["gold_dominated_open_frac"] == pytest.approx(0.12)
    assert td["eos_forced_frac"] == pytest.approx(0.005)
    assert td["final_kl_set"] == pytest.approx(0.04)
    assert td["final_q_entropy"] == pytest.approx(0.18)

    # Arm ordering: set_nll < set_kd < norm_sft, and blind < priv < overlap within norm_sft.
    arms = [
        "norm_sft_fs_overlap",
        "norm_sft_fs_blind",
        "set_kd_fs_blind_ty005",
        "set_kd_fs_blind",
        "set_nll_fs_blind",
        "dft",
        "sft",
        "base_0shot",
    ]
    ordered = sorted(arms, key=summarize_runs._arm_sort_key)
    assert ordered.index("set_nll_fs_blind") < ordered.index("set_kd_fs_blind")
    assert ordered.index("set_kd_fs_blind") < ordered.index("set_kd_fs_blind_ty005")
    assert ordered.index("set_kd_fs_blind_ty005") < ordered.index("norm_sft_fs_blind")
    assert ordered.index("norm_sft_fs_blind") < ordered.index("norm_sft_fs_overlap")

    # Reviewer 2 M2 + M3 + M6: calibrate_gates parity, duplicate alt_ids, duplicate grid, error guards.
    rec_dup = {
        "prompt_zs_ids": torch.tensor([1, 2], dtype=torch.int32),
        "target_ids": torch.tensor([10, 11, 2], dtype=torch.int32),
        "q0_probs": torch.tensor([0.05, 0.80, 0.01], dtype=torch.float16),
        "fs_blind": {
            # Duplicate alt_id=20 at pos 0 with scores [0.60, 0.15] tests dedup parity + max-score lookup!
            "alt_ids": torch.tensor([[20, 20], [22, 23], [24, 25]], dtype=torch.int32),
            "alt_scores": torch.tensor([[0.60, 0.15], [0.10, 0.02], [0.95, 0.01]], dtype=torch.float16),
            "max_score": torch.tensor([0.60, 0.80, 0.95], dtype=torch.float16),
        },
    }
    # Capacity guard: k_max=8 > k_alt+1=3 must fail loudly.
    with pytest.raises(ValueError, match="exceeds cached candidate capacity"):
        calibrate_gates.sweep_gate_grid([rec_dup], set_source="fs_blind", k_max=8)
    with pytest.raises(ValueError, match="chunk_size"):
        calibrate_gates.sweep_gate_grid([rec_dup], set_source="fs_blind", k_max=3, chunk_size=-1)
    with pytest.raises(ValueError, match="band_low"):
        calibrate_gates.collect_transition_band_samples(
            [rec_dup], set_source="fs_blind", k_max=3, band_low=0.20, band_high=0.02
        )

    # Exact parity against train.prepare_training_records AND duplicate grid dedup!
    rows_cal = calibrate_gates.sweep_gate_grid(
        [rec_dup],
        set_source="fs_blind",
        k_max=3,
        tau_y_values=[0.0, 0.0, 0.10],
        alpha_y_values=[0.0],
        force_singleton_ids=[2],
    )
    assert len(rows_cal) == 2  # deduplicated 0.0!
    _, diag_t0 = train.prepare_training_records(
        [rec_dup], mode="set_kd", set_source="fs_blind", k_max=3, tau_y=0.0, force_singleton_ids=[2]
    )
    _, diag_t1 = train.prepare_training_records(
        [rec_dup], mode="set_kd", set_source="fs_blind", k_max=3, tau_y=0.10, force_singleton_ids=[2]
    )
    assert diag_t0 is not None and diag_t1 is not None
    assert rows_cal[0]["total_tokens"] == 3
    assert rows_cal[0]["mean_set_size"] == pytest.approx(diag_t0["mean_set_size"])
    assert rows_cal[0]["singleton_frac"] == pytest.approx(diag_t0["singleton_frac"])
    assert rows_cal[0]["eos_forced_frac"] == pytest.approx(diag_t0["eos_forced_frac"])
    assert rows_cal[0]["gold_dominated_open_frac"] == pytest.approx(diag_t0["gold_dominated_open_frac"])
    assert rows_cal[1]["support_gated_frac"] == pytest.approx(diag_t1["support_gated_frac"])
    assert rows_cal[1]["mean_set_size"] == pytest.approx(diag_t1["mean_set_size"])

    # Fix-diff M3: calibrate_gates fs_priv guard (rejects without y_score; exact parity with y_score).
    rec_priv_no_y = {
        "prompt_zs_ids": torch.tensor([1], dtype=torch.int32),
        "target_ids": torch.tensor([10], dtype=torch.int32),
        "q0_probs": torch.tensor([0.05], dtype=torch.float16),
        "fs_priv": {
            "alt_ids": torch.tensor([[20, 21]], dtype=torch.int32),
            "alt_scores": torch.tensor([[0.35, 0.01]], dtype=torch.float16),
            "max_score": torch.tensor([0.60], dtype=torch.float16),
        },
    }
    with pytest.raises(ValueError, match="fs_priv.*p_fs_priv"):
        calibrate_gates.sweep_gate_grid([rec_priv_no_y], set_source="fs_priv", k_max=3)

    rec_priv_with_y = {
        **rec_priv_no_y,
        "fs_priv": {**rec_priv_no_y["fs_priv"], "y_score": torch.tensor([0.60], dtype=torch.float16)},
    }
    cal_priv = calibrate_gates.sweep_gate_grid(
        [rec_priv_with_y], set_source="fs_priv", k_max=3, tau_y_values=[0.0], alpha_y_values=[0.5]
    )
    _, train_priv_diag = train.prepare_training_records(
        [rec_priv_with_y], mode="set_kd", set_source="fs_priv", k_max=3, tau_y=0.0, alpha_y=0.5
    )
    assert train_priv_diag is not None
    assert cal_priv[0]["mean_set_size"] == pytest.approx(train_priv_diag["mean_set_size"])
    assert cal_priv[0]["dominance_gated_frac"] == pytest.approx(train_priv_diag["dominance_gated_frac"])

    # Transition band keeps max score (0.60) on duplicate alt_id=20 instead of overwritten 0.15!
    band = calibrate_gates.collect_transition_band_samples(
        [rec_dup],
        tokenizer=_TinyByteTokenizer(),
        set_source="fs_blind",
        k_max=3,
        band_low=0.02,
        band_high=0.10,
        band_min_alt=0.30,
        force_singleton_ids=[2],
    )
    assert len(band) == 1
    assert band[0]["token_pos"] == 0 and band[0]["max_alt"] == pytest.approx(0.60, abs=1e-2)

    # Full CLI test
    cache_file = tmp_path / "cal_cache.pt"
    torch.save({"metadata": {"model_id": "fake/Model-4B", "eos_token_id": 2}, "records": [rec_dup]}, cache_file)
    md_out = tmp_path / "cal.md"
    js_out = tmp_path / "cal.json"

    import transformers as _tf

    monkeypatch.setattr(_tf.AutoTokenizer, "from_pretrained", staticmethod(lambda *a, **kw: _TinyByteTokenizer()))
    calibrate_gates.main(
        [
            "--cache_paths", str(cache_file),
            "--set_source", "fs_blind",
            "--tau_y_grid", "0.0,0.05,0.10",
            "--alpha_y_grid", "0.0,0.25",
            "--k_max", "3",
            "--inspect_band", "5",
            "--markdown_out", str(md_out),
            "--json_out", str(js_out),
        ]
    )
    out = capsys.readouterr().out
    assert "# Gate Calibration Sweep" in out and "Transition Band Samples" in out
    assert md_out.is_file() and js_out.is_file()
    data = json.loads(js_out.read_text(encoding="utf-8"))
    assert data[0]["grid"][0]["total_tokens"] == 3
    assert data[0]["grid"][0]["mean_set_size"] == pytest.approx(4.0 / 3.0)
