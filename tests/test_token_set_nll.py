"""CPU unit tests for Token Set-NLL materialization, losses, gradients, and set cacher."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from scripts.cache_sets import (
    SOURCE_NAMES,
    _can_defer_lm_head,
    _forward_with_prefix_cache,
    build_set_cache,
    extract_source_candidates,
    summarize_and_inspect_cache,
)
from scripts.train import (
    collate_cached_batch,
    main as train_main,
    parse_args as train_parse_args,
    prepare_training_records,
    train_loop,
)
from src.formatting import (
    format_few_shot_prompt,
    format_privileged_prompt,
    format_target,
    tokenize_pair,
)
from src.losses import compute_set_loss, compute_weighted_sft_loss
from src.sets import materialize_token_sets


class _TinyByteTokenizer:
    """Minimal byte-level tokenizer supporting encode/decode for offline CPU smoke tests."""

    eos_token_id = 1
    pad_token_id = 0
    bos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [3 + (b % 250) for b in text.encode("utf-8")]
        if add_special_tokens:
            return [self.bos_token_id] + ids
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        out: list[str] = []
        for tid in token_ids:
            if skip_special_tokens and tid in (
                self.eos_token_id,
                self.pad_token_id,
                self.bos_token_id,
            ):
                continue
            if tid >= 3:
                ch_code = tid - 3
                out.append(chr(ch_code) if 32 <= ch_code < 127 else f"<{tid}>")
            else:
                out.append(f"<sp:{tid}>")
        return "".join(out)


def _make_tiny_qwen3(
    seed: int = 0,
    *,
    attn_implementation: str = "eager",
    use_sliding_window: bool = False,
    sliding_window: int | None = None,
    max_window_layers: int = 2,
) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=1024,
        eos_token_id=1,
        pad_token_id=0,
        bos_token_id=2,
        use_sliding_window=use_sliding_window,
        sliding_window=sliding_window,
        max_window_layers=max_window_layers,
        _attn_implementation=attn_implementation,
    )
    return Qwen3ForCausalLM(config)


def test_materialize_token_sets_thresholds_and_no_duplication():
    # Row 0: max_score=0.80 -> threshold = max(0.05, 0.25 * 0.80) = 0.20 (tau_rel binds)
    #   alts: id 10 (y_star duplicate, 0.50 -> MUST be excluded),
    #         id 11 (0.25 >= 0.20 -> kept),
    #         id 12 (0.20 >= 0.20 -> kept),
    #         id 13 (0.19 < 0.20 -> rejected),
    #         id 11 (duplicate alt, 0.22 -> MUST be excluded)
    # Row 1: max_score=0.12 -> threshold = max(0.05, 0.25 * 0.12) = 0.05 (tau_abs binds)
    #   alts: id 21 (0.06 >= 0.05 -> kept),
    #         id 22 (0.049 < 0.05 -> rejected), ...
    # Row 2: singleton (no alt meets threshold)
    target_ids = torch.tensor([10, 20, 30], dtype=torch.int32)
    max_score = torch.tensor([0.80, 0.12, 0.90], dtype=torch.float16)
    alt_ids = torch.tensor(
        [
            [10, 11, 12, 13, 11, 14, 15],
            [21, 22, 23, 24, 25, 26, 27],
            [31, 32, 33, 34, 35, 36, 37],
        ],
        dtype=torch.int32,
    )
    alt_scores = torch.tensor(
        [
            [0.50, 0.25, 0.20, 0.19, 0.22, 0.01, 0.01],
            [0.06, 0.049, 0.04, 0.03, 0.02, 0.01, 0.005],
            [0.10, 0.05, 0.02, 0.01, 0.01, 0.01, 0.01],
        ],
        dtype=torch.float16,
    )

    s_ids = materialize_token_sets(
        target_ids=target_ids,
        alt_ids=alt_ids,
        alt_scores=alt_scores,
        max_score=max_score,
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=8,
    )
    assert s_ids.dtype == torch.int32
    assert s_ids.shape == (3, 8)
    assert torch.equal(s_ids[:, 0], target_ids)

    assert s_ids[0].tolist() == [10, 11, 12, -1, -1, -1, -1, -1]
    assert s_ids[1].tolist() == [20, 21, -1, -1, -1, -1, -1, -1]
    assert s_ids[2].tolist() == [30, -1, -1, -1, -1, -1, -1, -1]
    assert not (s_ids[:, 1:] == target_ids.unsqueeze(-1)).any()

    # Truncation when k_max < admitted alts + 1
    s_small = materialize_token_sets(
        target_ids=target_ids,
        alt_ids=alt_ids,
        alt_scores=alt_scores,
        max_score=max_score,
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=2,
    )
    assert s_small.shape == (3, 2)
    assert s_small[0].tolist() == [10, 11]

    # k_max == 1 fast path
    s_k1 = materialize_token_sets(target_ids, alt_ids, alt_scores, max_score, k_max=1)
    assert s_k1.shape == (3, 1)
    assert torch.equal(s_k1[:, 0], target_ids)

    # k_alt < k_max - 1 padding path (k_alt=3, k_max=8) and k_alt=0
    s_short_alt = materialize_token_sets(
        target_ids,
        alt_ids[:, :3],
        alt_scores[:, :3],
        max_score,
        k_max=8,
    )
    assert s_short_alt.shape == (3, 8)
    assert s_short_alt[0].tolist() == [10, 11, 12, -1, -1, -1, -1, -1]

    s_zero_alt = materialize_token_sets(
        target_ids,
        torch.empty((3, 0), dtype=torch.int32),
        torch.empty((3, 0), dtype=torch.float16),
        max_score,
        k_max=4,
    )
    assert s_zero_alt.shape == (3, 4)
    assert s_zero_alt[0].tolist() == [10, -1, -1, -1]

    # Negative -1 entries inside alt_ids are rejected; assume_unique=True agrees on unique input
    uniq_alt_ids = torch.tensor([[11, -1, 12]], dtype=torch.int32)
    uniq_alt_scores = torch.tensor([[0.25, 0.90, 0.21]], dtype=torch.float16)
    s_u_false = materialize_token_sets(
        torch.tensor([10], dtype=torch.int32),
        uniq_alt_ids,
        uniq_alt_scores,
        torch.tensor([0.80], dtype=torch.float16),
        k_max=5,
        assume_unique=False,
    )
    s_u_true = materialize_token_sets(
        torch.tensor([10], dtype=torch.int32),
        uniq_alt_ids,
        uniq_alt_scores,
        torch.tensor([0.80], dtype=torch.float16),
        k_max=5,
        assume_unique=True,
    )
    assert s_u_false[0].tolist() == [10, 11, 12, -1, -1]
    assert torch.equal(s_u_false, s_u_true)

    # Negative score domain works because rejected sort sentinel is -inf (not -1.0):
    # threshold = max(-3.0, 2.0 * -1.0) = -2.0; -5.0 (rejected) precedes -2.0 (admitted).
    s_neg = materialize_token_sets(
        torch.tensor([10], dtype=torch.int32),
        torch.tensor([[12, 11]], dtype=torch.int32),
        torch.tensor([[-5.0, -2.0]], dtype=torch.float32),
        torch.tensor([-1.0], dtype=torch.float32),
        tau_abs=-3.0,
        tau_rel=2.0,
        k_max=4,
    )
    assert s_neg[0].tolist() == [10, 11, -1, -1]

    # Batched 2D [B, T] shape support + -100 padded positions
    b_target = torch.tensor([[-100, 10, 20]], dtype=torch.int32)
    b_max = torch.tensor([[0.0, 0.80, 0.12]], dtype=torch.float16)
    b_alt_ids = torch.stack([alt_ids[2], alt_ids[0], alt_ids[1]], dim=0).unsqueeze(0)
    b_alt_scores = torch.stack([alt_scores[2], alt_scores[0], alt_scores[1]], dim=0).unsqueeze(0)
    b_s_ids = materialize_token_sets(b_target, b_alt_ids, b_alt_scores, b_max, k_max=5)
    assert b_s_ids.shape == (1, 3, 5)
    assert b_s_ids[0, 0].tolist() == [-1, -1, -1, -1, -1]
    assert b_s_ids[0, 1].tolist() == [10, 11, 12, -1, -1]
    assert b_s_ids[0, 2].tolist() == [20, 21, -1, -1, -1]

    # Validation guards
    with pytest.raises(ValueError, match="k_max"):
        materialize_token_sets(target_ids, alt_ids, alt_scores, max_score, k_max=0)
    with pytest.raises(ValueError, match="alt_ids"):
        materialize_token_sets(target_ids, alt_ids[:2], alt_scores[:2], max_score)
    with pytest.raises(ValueError, match="alt_scores"):
        materialize_token_sets(target_ids, alt_ids, alt_scores[:, :3], max_score)
    with pytest.raises(ValueError, match="max_score"):
        materialize_token_sets(target_ids, alt_ids, alt_scores, max_score[:2])


def test_extract_source_candidates_parity_and_validation():
    # Cover: y_star at rank 0, middle rank, absent from top k+1, boundary ties
    scores = torch.tensor(
        [
            [0.50, 0.20, 0.15, 0.10, 0.05],  # y_star=0 (rank 0)
            [0.10, 0.40, 0.25, 0.15, 0.10],  # y_star=2 (rank 1)
            [0.01, 0.35, 0.30, 0.20, 0.14],  # y_star=0 (rank 4, outside top k+1=4)
            [0.25, 0.25, 0.25, 0.25, 0.00],  # ties across boundary, y_star=1
        ],
        dtype=torch.float32,
    )
    scores_snapshot = scores.clone()
    target_ids = torch.tensor([0, 2, 0, 1], dtype=torch.long)

    out = extract_source_candidates(scores, target_ids, k_alt=3)
    # Input tensor must not be mutated
    assert torch.equal(scores, scores_snapshot)

    # Compare against explicit masked reference
    ref_max = scores.max(dim=-1).values.to(torch.float16)
    masked = scores.clone()
    masked[torch.arange(4), target_ids] = float("-inf")
    ref_vals, ref_ids = torch.topk(masked, k=3, dim=-1, largest=True, sorted=True)

    assert torch.equal(out["max_score"], ref_max)
    assert torch.equal(out["alt_scores"], ref_vals.to(torch.float16))
    assert not (out["alt_ids"] == target_ids.to(torch.int32).unsqueeze(-1)).any()
    # Non-tied rows 0..2 must match alt_ids identically
    assert torch.equal(out["alt_ids"][:3], ref_ids[:3].to(torch.int32))
    # Tied row 3 must contain 3 distinct non-y_star ids with score 0.25
    assert set(out["alt_ids"][3].tolist()) == {0, 2, 3}

    # Padding when vocab_size - 1 < k_alt
    tiny_scores = torch.tensor([[0.6, 0.4]], dtype=torch.float32)
    tiny_out = extract_source_candidates(tiny_scores, torch.tensor([0]), k_alt=4)
    assert tiny_out["alt_ids"][0].tolist() == [1, -1, -1, -1]
    assert tiny_out["alt_scores"][0].tolist() == pytest.approx([0.4, 0.0, 0.0, 0.0], abs=1e-3)

    # vocab_size == 1 and k_alt == 0
    v1_out = extract_source_candidates(torch.tensor([[1.0]]), torch.tensor([0]), k_alt=2)
    assert v1_out["alt_ids"][0].tolist() == [-1, -1]
    assert v1_out["max_score"].item() == pytest.approx(1.0)
    k0_out = extract_source_candidates(scores, target_ids, k_alt=0)
    assert k0_out["alt_ids"].shape == (4, 0)
    assert k0_out["alt_scores"].shape == (4, 0)

    # Validation errors
    with pytest.raises(ValueError, match="k_alt"):
        extract_source_candidates(scores, target_ids, k_alt=-1)
    with pytest.raises(ValueError, match="target_ids"):
        extract_source_candidates(scores, torch.tensor([-1, 0, 0, 0]), k_alt=2)
    with pytest.raises(ValueError, match="target_ids"):
        extract_source_candidates(scores, torch.tensor([0, 5, 0, 0]), k_alt=2)
    bad_scores = scores.clone()
    bad_scores[1, 3] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        extract_source_candidates(bad_scores, target_ids, k_alt=2)


def test_singleton_equivalence_between_set_nll_norm_sft_and_sft():
    torch.manual_seed(17)
    bsz, seq_len, vocab, k_max = 2, 10, 64, 8
    logits_base = torch.randn(bsz, seq_len, vocab)

    labels = torch.tensor(
        [
            [-100, -100, -100, 5, 12, 23, 34, 1, -100, -100],
            [-100, -100, 7, 14, 21, 28, 35, 42, 49, 1],
        ],
        dtype=torch.long,
    )
    s_ids = torch.full((bsz, seq_len, k_max), -1, dtype=torch.int32)
    valid = labels != -100
    s_ids[:, :, 0] = torch.where(
        valid, labels.to(torch.int32), torch.full_like(labels, -1, dtype=torch.int32)
    )

    # 1. Logit-level loss and gradient equivalence
    l_sft_in = logits_base.clone().requires_grad_(True)
    loss_sft, _ = compute_weighted_sft_loss(l_sft_in, labels, q0_probs=None, mode="sft")
    grad_sft = torch.autograd.grad(loss_sft, l_sft_in)[0]

    l_set_in = logits_base.clone().requires_grad_(True)
    loss_set, m_set = compute_set_loss(l_set_in, labels, s_ids, mode="set_nll")
    grad_set = torch.autograd.grad(loss_set, l_set_in)[0]

    l_norm_in = logits_base.clone().requires_grad_(True)
    loss_norm, m_norm = compute_set_loss(l_norm_in, labels, s_ids, mode="norm_sft")
    grad_norm = torch.autograd.grad(loss_norm, l_norm_in)[0]

    assert torch.isfinite(loss_set) and torch.isfinite(loss_norm)
    assert torch.isfinite(grad_set).all() and torch.isfinite(grad_norm).all()
    assert torch.allclose(loss_set, loss_sft, atol=1e-6, rtol=1e-5)
    assert torch.allclose(loss_norm, loss_sft, atol=1e-6, rtol=1e-5)
    assert torch.allclose(grad_set, grad_sft, atol=1e-6, rtol=1e-5)
    assert torch.allclose(grad_norm, grad_sft, atol=1e-6, rtol=1e-5)

    assert m_set["singleton_frac"] == pytest.approx(1.0)
    assert m_set["mean_set_size"] == pytest.approx(1.0)
    assert m_set["alt_mass_share"] == pytest.approx(0.0, abs=1e-6)
    assert m_norm["singleton_frac"] == pytest.approx(1.0)
    assert m_norm["mean_set_size"] == pytest.approx(1.0)

    # 2. Extreme-confidence singletons (margins +22 where 1-p_y < 1e-8 and +50):
    #    both set_nll and norm_sft stay finite and match SFT gradients strictly (atol=0.0).
    for margin in (22.0, 50.0):
        hi_logits = torch.zeros(1, 3, 16)
        hi_logits[0, 0, 4] = margin
        hi_logits[0, 1, 7] = margin
        hi_labels = torch.tensor([[-100, 4, 7]], dtype=torch.long)
        hi_s_ids = torch.tensor([[[-1, -1], [4, -1], [7, -1]]], dtype=torch.int32)

        z_sft = hi_logits.clone().requires_grad_(True)
        loss_sft_hi, _ = compute_weighted_sft_loss(z_sft, hi_labels, None, mode="sft")
        grad_sft_hi = torch.autograd.grad(loss_sft_hi, z_sft)[0]

        for mode in ("set_nll", "norm_sft"):
            z = hi_logits.clone().requires_grad_(True)
            loss_hi, _ = compute_set_loss(z, hi_labels, hi_s_ids, mode=mode)
            grad_hi = torch.autograd.grad(loss_hi, z)[0]
            assert torch.isfinite(loss_hi) and torch.isfinite(grad_hi).all()
            assert torch.allclose(loss_hi, loss_sft_hi, rtol=1e-5, atol=0.0)
            assert torch.allclose(grad_hi, grad_sft_hi, rtol=1e-5, atol=0.0)

    # 3. Parameter-level gradient equivalence through tiny Qwen3ForCausalLM
    input_ids = torch.randint(3, 250, (2, 10), dtype=torch.long)
    qwen_labels = input_ids.clone()
    qwen_labels[:, :4] = -100
    qwen_labels[0, 8:] = -100
    qwen_s_ids = torch.full((2, 10, k_max), -1, dtype=torch.int32)
    q_valid = qwen_labels != -100
    qwen_s_ids[:, :, 0] = torch.where(
        q_valid,
        qwen_labels.to(torch.int32),
        torch.full_like(qwen_labels, -1, dtype=torch.int32),
    )

    param_grads: dict[str, list[torch.Tensor]] = {}
    for mode in ("sft", "set_nll", "norm_sft"):
        model = _make_tiny_qwen3(seed=33)
        model.zero_grad(set_to_none=True)
        out = model(input_ids=input_ids, use_cache=False)
        if mode == "sft":
            loss, _ = compute_weighted_sft_loss(out.logits, qwen_labels, None, mode="sft")
        else:
            loss, _ = compute_set_loss(out.logits, qwen_labels, qwen_s_ids, mode=mode)
        loss.backward()
        grads = [p.grad.detach().clone() for p in model.parameters() if p.grad is not None]
        assert all(torch.isfinite(g).all() for g in grads)
        param_grads[mode] = grads

    for g_sft, g_set, g_norm in zip(
        param_grads["sft"], param_grads["set_nll"], param_grads["norm_sft"]
    ):
        assert torch.allclose(g_set, g_sft, atol=1e-5, rtol=1e-5)
        assert torch.allclose(g_norm, g_sft, atol=1e-5, rtol=1e-5)

    # 4. Degenerate all -100 batch produces finite zero loss & zero grads (both modes)
    all_pad_labels = torch.full((2, 6), -100, dtype=torch.long)
    all_pad_s_ids = torch.full((2, 6, k_max), -1, dtype=torch.int32)
    for mode in ("set_nll", "norm_sft"):
        z_in = torch.randn(2, 6, vocab, requires_grad=True)
        z_loss, _ = compute_set_loss(z_in, all_pad_labels, all_pad_s_ids, mode=mode)
        z_grad = torch.autograd.grad(z_loss, z_in)[0]
        assert z_loss.item() == 0.0
        assert torch.isfinite(z_grad).all() and (z_grad == 0.0).all()


def test_norm_matching_sign_reversal_and_logspace_alt_mass_share():
    torch.manual_seed(42)
    bsz, seq_len, vocab, k_max = 2, 7, 40, 6
    logits_base = torch.randn(bsz, seq_len, vocab)

    labels = torch.tensor(
        [
            [-100, -100, -100, 3, 8, 15, 22],
            [-100, -100, 4, 9, 16, 23, -100],
        ],
        dtype=torch.long,
    )
    s_ids = torch.full((bsz, seq_len, k_max), -1, dtype=torch.int32)
    multi_sets = {
        (0, 3): [3, 5, 7],
        (0, 4): [8, 10, 12, 14],
        (0, 5): [15, 17],
        (0, 6): [22, 24, 26],
        (1, 2): [4, 6, 11],
        (1, 3): [9, 13, 18, 19],
        (1, 4): [16, 20],
        (1, 5): [23, 25, 27],
    }
    for (b, t), toks in multi_sets.items():
        s_ids[b, t, : len(toks)] = torch.tensor(toks, dtype=torch.int32)

    n_valid = int((labels[:, 1:] != -100).sum().item())
    assert n_valid == len(multi_sets)

    z_set = logits_base.clone().requires_grad_(True)
    loss_set, m_set = compute_set_loss(z_set, labels, s_ids, mode="set_nll")
    grad_sum_set = torch.autograd.grad(loss_set * n_valid, z_set)[0]

    z_norm = logits_base.clone().requires_grad_(True)
    loss_norm, m_norm = compute_set_loss(z_norm, labels, s_ids, mode="norm_sft")
    grad_sum_norm = torch.autograd.grad(loss_norm * n_valid, z_norm)[0]

    probs = F.softmax(logits_base.float(), dim=-1)
    expected_m_vals: list[float] = []
    expected_p_vals: list[float] = []
    expected_alt_shares: list[float] = []

    for (b, t), toks in multi_sets.items():
        logit_pos = t - 1
        g_set = grad_sum_set[b, logit_pos]
        g_norm = grad_sum_norm[b, logit_pos]

        p_t = probs[b, logit_pos]
        m_t = p_t[toks].sum().item()
        p_y = p_t[toks[0]].item()
        expected_m_vals.append(m_t)
        expected_p_vals.append(p_y)
        expected_alt_shares.append((m_t - p_y) / m_t)
        expected_l1 = 2.0 * (1.0 - m_t)

        # 1. Exact L1 norm-matching invariant: ||dL_set/dz_t||_1 == ||dL_norm/dz_t||_1 == 2*(1 - M_t)
        assert g_set.abs().sum().item() == pytest.approx(expected_l1, rel=1e-5, abs=1e-5)
        assert g_norm.abs().sum().item() == pytest.approx(expected_l1, rel=1e-5, abs=1e-5)
        assert g_set.abs().sum().item() == pytest.approx(
            g_norm.abs().sum().item(), rel=1e-5, abs=1e-5
        )

        # 2. Sign-reversal invariant for every accepted alternative u in S_t \ {y_star}
        y_star = toks[0]
        assert g_set[y_star].item() < 0.0
        assert g_norm[y_star].item() < 0.0
        for u in toks[1:]:
            assert g_set[u].item() < 0.0
            assert g_norm[u].item() > 0.0

    # Exact deterministic telemetry assertions
    for metrics in (m_set, m_norm):
        assert metrics["singleton_frac"] == pytest.approx(0.0)
        assert metrics["mean_set_size"] == pytest.approx(3.0)
        assert metrics["mean_M_t"] == pytest.approx(sum(expected_m_vals) / n_valid, rel=1e-5)
        assert metrics["mean_p_ystar"] == pytest.approx(sum(expected_p_vals) / n_valid, rel=1e-5)
        assert metrics["alt_mass_share"] == pytest.approx(
            sum(expected_alt_shares) / n_valid, rel=1e-5
        )

    # Low-probability log-space accuracy for alt_mass_share (M_t << 1e-8)
    low_logits = torch.tensor(
        [[[-70.0, -68.0, 0.0, 0.0], [0.0, 0.0, 0.0, 0.0]]],
        dtype=torch.float32,
        requires_grad=True,
    )
    low_labels = torch.tensor([[-100, 0]], dtype=torch.long)
    low_s_ids = torch.tensor([[[-1, -1], [0, 1]]], dtype=torch.int32)
    low_loss, low_metrics = compute_set_loss(low_logits, low_labels, low_s_ids, mode="set_nll")
    low_grad = torch.autograd.grad(low_loss, low_logits)[0]
    assert torch.isfinite(low_loss) and torch.isfinite(low_grad).all()
    assert low_metrics["alt_mass_share"] == pytest.approx(
        1.0 / (1.0 + math.exp(-2.0)), rel=1e-5
    )


def test_compute_set_loss_bfloat16_and_validation_errors():
    torch.manual_seed(9)
    logits_bf16 = torch.randn(2, 6, 32, dtype=torch.bfloat16, requires_grad=True)
    labels = torch.tensor(
        [[-100, -100, 2, 5, 9, 1], [-100, 3, 7, 11, -100, -100]],
        dtype=torch.long,
    )
    s_ids = torch.full((2, 6, 4), -1, dtype=torch.int32)
    for b in range(2):
        for t in range(6):
            if labels[b, t].item() != -100:
                y = int(labels[b, t].item())
                s_ids[b, t, 0] = y
                s_ids[b, t, 1] = (y + 1) % 32

    for mode in ("set_nll", "norm_sft"):
        z = logits_bf16.detach().clone().requires_grad_(True)
        loss, metrics = compute_set_loss(z, labels, s_ids, mode=mode)
        grad = torch.autograd.grad(loss, z)[0]
        assert loss.dtype == torch.float32 and torch.isfinite(loss)
        assert grad.dtype == torch.bfloat16 and torch.isfinite(grad).all()
        assert metrics["mean_set_size"] == pytest.approx(2.0)

        # All -100 batch in bfloat16
        z_pad = torch.randn(2, 4, 32, dtype=torch.bfloat16, requires_grad=True)
        l_pad, _ = compute_set_loss(
            z_pad,
            torch.full((2, 4), -100, dtype=torch.long),
            torch.full((2, 4, 4), -1, dtype=torch.int32),
            mode=mode,
        )
        g_pad = torch.autograd.grad(l_pad, z_pad)[0]
        assert l_pad.item() == 0.0 and torch.isfinite(g_pad).all()

    # Duplicate y_star in col 1 -> ValueError
    dup_ystar_s_ids = s_ids.clone()
    dup_ystar_s_ids[0, 2, 1] = dup_ystar_s_ids[0, 2, 0]
    for mode in ("set_nll", "norm_sft"):
        with pytest.raises(ValueError, match="duplicate"):
            compute_set_loss(logits_bf16.float(), labels, dup_ystar_s_ids, mode=mode)

    # Duplicate non-reference alt in cols 1 & 2 -> ValueError
    dup_alt_s_ids = s_ids.clone()
    dup_alt_s_ids[0, 2, 2] = dup_alt_s_ids[0, 2, 1]
    for mode in ("set_nll", "norm_sft"):
        with pytest.raises(ValueError, match="duplicate"):
            compute_set_loss(logits_bf16.float(), labels, dup_alt_s_ids, mode=mode)

    # Col-0 label mismatch -> ValueError
    bad_col0 = s_ids.clone()
    bad_col0[0, 2, 0] = 0
    with pytest.raises(ValueError, match="valid_s_ids"):
        compute_set_loss(logits_bf16.float(), labels, bad_col0, mode="set_nll")

    # Negative non--100 label -> ValueError
    neg_labels = labels.clone()
    neg_labels[0, 2] = -1
    neg_s_ids = s_ids.clone()
    neg_s_ids[0, 2, 0] = -1
    with pytest.raises(ValueError, match="negative token ID"):
        compute_set_loss(logits_bf16.float(), neg_labels, neg_s_ids, mode="set_nll")

    # Invalid mode and shape errors
    with pytest.raises(ValueError, match="Unsupported set loss mode"):
        compute_set_loss(logits_bf16.float(), labels, s_ids, mode="sft")
    with pytest.raises(ValueError, match="logits"):
        compute_set_loss(logits_bf16[0].float(), labels, s_ids, mode="set_nll")
    with pytest.raises(ValueError, match="labels"):
        compute_set_loss(logits_bf16.float(), labels[:, :3], s_ids, mode="set_nll")
    with pytest.raises(ValueError, match="s_ids"):
        compute_set_loss(logits_bf16.float(), labels, s_ids[:, :, 0], mode="set_nll")
    with pytest.raises(ValueError, match="last dimension"):
        compute_set_loss(
            logits_bf16.float(),
            labels,
            torch.empty((2, 6, 0), dtype=torch.int32),
            mode="set_nll",
        )


@pytest.mark.parametrize("attn_impl", ["eager", "sdpa"])
def test_cache_sets_tiny_qwen3_smoke_and_prefix_kv_equivalence(
    attn_impl: str, tmp_path: Path, capsys
):
    tokenizer = _TinyByteTokenizer()
    model = _make_tiny_qwen3(seed=123, attn_implementation=attn_impl).eval()

    exemplars = [
        {
            "question": "Compute 2 + 3.",
            "reasoning": "Add 2 and 3 to get 5.",
            "answer": "5",
        },
        {
            "question": "Compute 4 * 2.",
            "reasoning": "Multiply 4 by 2 to get 8.",
            "answer": "8",
        },
    ]
    # 5 intentionally non-monotonic, widely varying lengths to exercise length-sorting,
    # original-order restoration, and right-padding within uneven batches (batch_size=3).
    examples = [
        {
            "question": "Find the sum of 10, 20, 30, and 40 step by step.",
            "reasoning": "10 + 20 = 30, then 30 + 30 = 60, and finally 60 + 40 = 100.",
            "answer": "100",
        },
        {
            "question": "1+1?",
            "reasoning": "2.",
            "answer": "2",
        },
        {
            "question": "Compute 7 * 8.",
            "reasoning": "Seven times eight equals fifty-six, so 56.",
            "answer": "56",
        },
        {
            "question": "Evaluate 9 - 4 carefully.",
            "reasoning": "Subtracting four from nine yields 5.",
            "answer": "5",
        },
        {
            "question": "What is 12 + 15 + 18 + 21 + 24?",
            "reasoning": "This is an arithmetic progression with 5 terms averaging 18, so 5 * 18 = 90.",
            "answer": "90",
        },
    ]
    for ex in examples:
        ex["target_text"] = format_target(ex["reasoning"], ex["answer"])

    records, stats = build_set_cache(
        model=model,
        tokenizer=tokenizer,
        examples=examples,
        exemplars=exemplars,
        max_target_tokens=256,
        max_fs_seq_len=1024,
        batch_size=3,
        k_alt=7,
        tau_abs=0.002,
        tau_rel=0.25,
        k_max=8,
        inspect_n=3,
        device="cpu",
        log_every=0,
    )

    assert len(records) == 5
    assert stats["n_examples_saved"] == 5
    assert stats["fs_prefix_cached_tokens"] > 0
    assert stats["priv_prefix_cached_tokens"] > 0
    assert 0.0 < stats["mean_q0"] < 1.0
    for src in SOURCE_NAMES:
        assert src in stats["diagnostics"]
        assert 0.0 <= stats["diagnostics"][src]["singleton_frac"] <= 1.0
        assert stats["diagnostics"][src]["mean_set_size"] >= 1.0

    captured = capsys.readouterr().out
    for src in SOURCE_NAMES:
        assert f"source={src}" in captured
        assert f"[inspect:{src}]" in captured

    # Verify _forward_with_prefix_cache defers lm_head (returns hidden states [t_len, 64])
    tok_sample = tokenize_pair(
        tokenizer, format_few_shot_prompt(examples[0]["question"], exemplars), examples[0]["target_text"]
    )
    rows_hidden, is_hidden = _forward_with_prefix_cache(
        model=model,
        batch_full_seqs=[tok_sample["input_ids"]],
        batch_prompt_lens=[tok_sample["prompt_len"]],
        batch_target_lens=[len(tok_sample["input_ids"]) - tok_sample["prompt_len"]],
        prefix_pkv=None,
        prefix_len=0,
        pad_token_id=tokenizer.pad_token_id,
        device=torch.device("cpu"),
    )
    assert is_hidden is True
    assert rows_hidden[0].shape[-1] == model.config.hidden_size

    # Verify preserved input order, shapes, dtypes, and full uncached reference parity
    # for q0_probs, max_score, alt_ids, AND alt_scores across all 3 sources.
    with torch.inference_mode():
        for ex, rec in zip(examples, records):
            tok_fs = tokenize_pair(
                tokenizer, format_few_shot_prompt(ex["question"], exemplars), ex["target_text"]
            )
            tok_priv = tokenize_pair(
                tokenizer,
                format_privileged_prompt(ex["question"], ex["answer"], exemplars),
                ex["target_text"],
            )
            expected_target = tok_fs["input_ids"][tok_fs["prompt_len"] :]
            assert rec["target_ids"].tolist() == expected_target

            t_len = len(expected_target)
            target_tensor = torch.tensor(expected_target, dtype=torch.long)

            ref_fs_logits = model(
                input_ids=torch.tensor([tok_fs["input_ids"]], dtype=torch.long),
                use_cache=False,
            ).logits[0, tok_fs["prompt_len"] - 1 : tok_fs["prompt_len"] - 1 + t_len, :].float()
            ref_priv_logits = model(
                input_ids=torch.tensor([tok_priv["input_ids"]], dtype=torch.long),
                use_cache=False,
            ).logits[0, tok_priv["prompt_len"] - 1 : tok_priv["prompt_len"] - 1 + t_len, :].float()

            ref_p_fs = F.softmax(ref_fs_logits, dim=-1)
            ref_p_priv = F.softmax(ref_priv_logits, dim=-1)
            ref_s_ov = torch.minimum(ref_p_fs, ref_p_priv)

            # Exact q0_probs parity
            ref_q0 = ref_p_fs[torch.arange(t_len), target_tensor]
            assert torch.allclose(rec["q0_probs"].float(), ref_q0, atol=1e-3, rtol=1e-2)

            for src, ref_scores in (
                ("fs_blind", ref_p_fs),
                ("fs_priv", ref_p_priv),
                ("fs_overlap", ref_s_ov),
            ):
                src_d = rec[src]
                ref_cand = extract_source_candidates(ref_scores, target_tensor, k_alt=7)
                assert src_d["max_score"].dtype == torch.float16
                assert src_d["alt_ids"].dtype == torch.int32
                assert src_d["alt_scores"].dtype == torch.float16
                assert src_d["alt_ids"].shape == (t_len, 7)
                assert not (src_d["alt_ids"] == rec["target_ids"].unsqueeze(-1)).any()
                assert torch.allclose(
                    src_d["max_score"].float(), ref_cand["max_score"].float(), atol=1e-3, rtol=1e-2
                )
                assert torch.allclose(
                    src_d["alt_scores"].float(), ref_cand["alt_scores"].float(), atol=1e-3, rtol=1e-2
                )
                assert torch.equal(src_d["alt_ids"], ref_cand["alt_ids"])

    # Round-trip torch.save / torch.load check
    cache_file = tmp_path / f"sets_{attn_impl}.pt"
    torch.save({"metadata": stats, "records": records}, cache_file)
    reloaded = torch.load(cache_file, map_location="cpu", weights_only=False)
    reloaded_diag = summarize_and_inspect_cache(
        reloaded["records"],
        tokenizer=tokenizer,
        tau_abs=0.002,
        tau_rel=0.25,
        k_max=8,
        inspect_n=0,
    )
    assert reloaded_diag == stats["diagnostics"]

    # End-to-end check: materialize sets from cached record and backprop both set losses
    rec0 = records[0]
    prompt_ids = rec0["prompt_zs_ids"].long()
    target_ids = rec0["target_ids"].long()
    full_ids = torch.cat([prompt_ids, target_ids], dim=0).unsqueeze(0)
    labels = torch.cat(
        [torch.full((prompt_ids.numel(),), -100, dtype=torch.long), target_ids], dim=0
    ).unsqueeze(0)
    target_s_ids = materialize_token_sets(
        rec0["target_ids"],
        rec0["fs_overlap"]["alt_ids"],
        rec0["fs_overlap"]["alt_scores"],
        rec0["fs_overlap"]["max_score"],
        tau_abs=0.002,
        tau_rel=0.25,
        k_max=8,
    )
    full_s_ids = torch.cat(
        [torch.full((prompt_ids.numel(), 8), -1, dtype=torch.int32), target_s_ids], dim=0
    ).unsqueeze(0)

    for mode in ("set_nll", "norm_sft"):
        model.train()
        model.zero_grad(set_to_none=True)
        out = model(input_ids=full_ids, use_cache=False)
        loss, metrics = compute_set_loss(out.logits, labels, full_s_ids, mode=mode)
        loss.backward()
        assert torch.isfinite(loss)
        assert metrics["mean_set_size"] >= 1.0
        assert any(
            p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0
            for p in model.parameters()
        )


def test_cache_sets_sliding_window_and_edge_cases(capsys):
    tokenizer = _TinyByteTokenizer()

    # 1. Sliding-window model with prefix_len > sliding_window across MULTIPLE batches
    #    (batch_size=2 over 3 examples AND batch_size=1) must match uncached forward on both
    #    fs_blind and fs_priv.
    sw_model = _make_tiny_qwen3(
        seed=77,
        use_sliding_window=True,
        sliding_window=16,
        max_window_layers=0,
    ).eval()
    exemplars = [
        {"question": "Compute 2 + 2.", "reasoning": "2 + 2 = 4.", "answer": "4"}
    ]
    sw_examples = [
        {
            "question": "Compute 3 + 5.",
            "reasoning": "3 + 5 = 8.",
            "answer": "8",
            "target_text": format_target("3 + 5 = 8.", "8"),
        },
        {
            "question": "What is 10 + 11 + 12?",
            "reasoning": "Adding 10, 11, and 12 gives 33.",
            "answer": "33",
            "target_text": format_target("Adding 10, 11, and 12 gives 33.", "33"),
        },
        {
            "question": "Compute 6 * 7.",
            "reasoning": "6 * 7 = 42.",
            "answer": "42",
            "target_text": format_target("6 * 7 = 42.", "42"),
        },
    ]
    for bs in (2, 1):
        sw_records, sw_stats = build_set_cache(
            model=sw_model,
            tokenizer=tokenizer,
            examples=sw_examples,
            exemplars=exemplars,
            batch_size=bs,
            inspect_n=0,
            log_every=0,
        )
        assert sw_stats["fs_prefix_cached_tokens"] > 16
        assert sw_stats["priv_prefix_cached_tokens"] > 16
        with torch.inference_mode():
            for ex, rec in zip(sw_examples, sw_records):
                t_len = rec["target_ids"].numel()
                for src_key, prompt in (
                    ("fs_blind", format_few_shot_prompt(ex["question"], exemplars)),
                    ("fs_priv", format_privileged_prompt(ex["question"], ex["answer"], exemplars)),
                ):
                    tok = tokenize_pair(tokenizer, prompt, ex["target_text"])
                    ref_logits = sw_model(
                        input_ids=torch.tensor([tok["input_ids"]], dtype=torch.long),
                        use_cache=False,
                    ).logits[0, tok["prompt_len"] - 1 : tok["prompt_len"] - 1 + t_len, :].float()
                    ref_p = F.softmax(ref_logits, dim=-1)
                    assert torch.allclose(
                        rec[src_key]["max_score"].float(),
                        ref_p.max(dim=-1).values,
                        atol=1e-3,
                        rtol=1e-2,
                    )

    # 2. _can_defer_lm_head disables deferred lm_head for logit softcapping / logit_scale / PEFT
    #    and build_set_cache fallback path works cleanly.
    std_model = _make_tiny_qwen3(seed=5).eval()
    assert _can_defer_lm_head(std_model) is True
    std_model.config.final_logit_softcapping = 30.0
    assert _can_defer_lm_head(std_model) is False
    rec_fallback, _ = build_set_cache(
        model=std_model,
        tokenizer=tokenizer,
        examples=sw_examples[:2],
        exemplars=exemplars,
        batch_size=2,
        inspect_n=0,
        log_every=0,
    )
    assert len(rec_fallback) == 2
    delattr(std_model.config, "final_logit_softcapping")

    std_model.config.logit_scale = 0.5
    assert _can_defer_lm_head(std_model) is False
    delattr(std_model.config, "logit_scale")

    std_model.peft_config = {"default": {}}
    assert _can_defer_lm_head(std_model) is False
    delattr(std_model, "peft_config")
    assert _can_defer_lm_head(std_model) is True

    # 3. Exact (ex, pos) inspection mapping across records (rec 0 all-singleton, hits in rec 1 & 2)
    def _synth_rec(t_ids: list[int], alt_id: int, alt_score: float) -> dict[str, object]:
        t = len(t_ids)
        src_block = {
            "max_score": torch.full((t,), 0.5, dtype=torch.float16),
            "alt_ids": torch.tensor([[alt_id, alt_id + 100]] * t, dtype=torch.int32),
            "alt_scores": torch.tensor([[alt_score, 0.01]] * t, dtype=torch.float16),
        }
        return {
            "target_ids": torch.tensor(t_ids, dtype=torch.int32),
            "fs_blind": src_block,
            "fs_priv": src_block,
            "fs_overlap": src_block,
        }

    capsys.readouterr()
    synth_records = [
        _synth_rec([10, 11], alt_id=12, alt_score=0.01),  # all singletons
        _synth_rec([20, 21, 22], alt_id=23, alt_score=0.30),  # hits at ex=1, pos=0,1,2
        _synth_rec([30], alt_id=31, alt_score=0.30),  # hit at ex=2, pos=0
    ]
    summarize_and_inspect_cache(
        synth_records,
        tokenizer=None,
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=4,
        inspect_n=4,
    )
    insp_out = capsys.readouterr().out
    assert "[inspect:fs_blind] ex=1 pos=0 y_star=20 admitted_alts=['23']" in insp_out
    assert "[inspect:fs_blind] ex=1 pos=2 y_star=22 admitted_alts=['23']" in insp_out
    assert "[inspect:fs_blind] ex=2 pos=0 y_star=30 admitted_alts=['31']" in insp_out

    # 4. Zero exemplars (uncached branch), empty examples, and length skipping
    rec_0ex, stats_0ex = build_set_cache(
        model=std_model,
        tokenizer=tokenizer,
        examples=sw_examples,
        exemplars=[],
        batch_size=2,
        inspect_n=0,
        log_every=0,
    )
    assert len(rec_0ex) == 3
    assert stats_0ex["fs_prefix_cached_tokens"] == 0

    rec_empty, stats_empty = build_set_cache(
        model=std_model,
        tokenizer=tokenizer,
        examples=[],
        exemplars=exemplars,
        batch_size=2,
        inspect_n=0,
        log_every=0,
    )
    assert rec_empty == [] and stats_empty["n_examples_saved"] == 0

    rec_skip_t, stats_skip_t = build_set_cache(
        model=std_model,
        tokenizer=tokenizer,
        examples=sw_examples,
        exemplars=exemplars,
        max_target_tokens=5,
        batch_size=2,
        inspect_n=0,
        log_every=0,
    )
    assert rec_skip_t == [] and stats_skip_t["n_skipped_target_len"] == 3

    rec_skip_fs, stats_skip_fs = build_set_cache(
        model=std_model,
        tokenizer=tokenizer,
        examples=sw_examples,
        exemplars=exemplars,
        max_target_tokens=256,
        max_fs_seq_len=20,
        batch_size=2,
        inspect_n=0,
        log_every=0,
    )
    assert rec_skip_fs == [] and stats_skip_fs["n_skipped_fs_len"] == 3

    # 3. Answer resolution edge cases: whitespace answer + unboxed reasoning with boxed target_text
    fallback_examples = [
        {
            "question": "Q1",
            "answer": "   ",
            "reasoning": r"Work gives \boxed{7}.",
            "target_text": format_target(r"Work gives \boxed{7}.", "7"),
        },
        {
            "question": "Q2",
            "reasoning": "Plain unboxed derivation.",
            "target_text": format_target("Plain unboxed derivation.", r"\boxed{9}"),
        },
    ]
    rec_fb, _ = build_set_cache(
        model=std_model,
        tokenizer=tokenizer,
        examples=fallback_examples,
        exemplars=[],
        batch_size=2,
        inspect_n=0,
        log_every=0,
    )
    assert len(rec_fb) == 2

    with pytest.raises(ValueError, match="verified final answer"):
        build_set_cache(
            model=std_model,
            tokenizer=tokenizer,
            examples=[{"question": "Q", "answer": "  ", "reasoning": "no box", "target_text": "no box"}],
            exemplars=[],
            inspect_n=0,
            log_every=0,
        )

    # 4. Invalid batch_size / k_alt guards
    with pytest.raises(ValueError, match="batch_size"):
        build_set_cache(std_model, tokenizer, sw_examples, exemplars, batch_size=0, inspect_n=0)
    with pytest.raises(ValueError, match="k_alt"):
        build_set_cache(std_model, tokenizer, sw_examples, exemplars, k_alt=-1, inspect_n=0)


def _build_variable_length_set_cache_pt(tmp_path: Path) -> tuple[Path, _TinyByteTokenizer]:
    """Create a real cache_sets.py .pt file with 8 variable-length examples on CPU."""
    tokenizer = _TinyByteTokenizer()
    base_model = _make_tiny_qwen3(seed=404).eval()
    exemplars = [
        {
            "question": "Compute 2 + 3.",
            "reasoning": "Add 2 and 3 to get 5.",
            "answer": "5",
        }
    ]
    raw_examples = [
        ("1+1?", "2.", "2"),
        ("Find 10 + 20 + 30 step by step.", "10 + 20 = 30 and 30 + 30 = 60.", "60"),
        ("Compute 4 * 5.", "Four times five equals twenty, so 20.", "20"),
        ("What is 9 - 2?", "9 minus 2 is 7.", "7"),
        (
            "Sum the first four positive integers carefully.",
            "1 + 2 = 3, 3 + 3 = 6, and 6 + 4 = 10.",
            "10",
        ),
        ("3*3?", "9.", "9"),
        ("Evaluate 15 - 6 + 2.", "15 - 6 = 9, then 9 + 2 = 11.", "11"),
        ("Compute 8 + 7 + 6.", "Adding 8, 7, and 6 yields 21.", "21"),
    ]
    examples = [
        {
            "question": q,
            "reasoning": r,
            "answer": a,
            "target_text": format_target(r, a),
        }
        for q, r, a in raw_examples
    ]
    records, stats = build_set_cache(
        model=base_model,
        tokenizer=tokenizer,
        examples=examples,
        exemplars=exemplars,
        max_target_tokens=256,
        max_fs_seq_len=1024,
        batch_size=3,
        k_alt=7,
        tau_abs=0.002,
        tau_rel=0.25,
        k_max=8,
        inspect_n=0,
        device="cpu",
        log_every=0,
    )
    assert len(records) == 8
    cache_path = tmp_path / "tiny_sets.pt"
    torch.save({"metadata": {"model_id": "tiny-qwen3", **stats}, "records": records}, cache_path)
    return cache_path, tokenizer


def test_train_set_nll_and_baselines_from_cache_sets_pt(tmp_path: Path):
    cache_path, tokenizer = _build_variable_length_set_cache_pt(tmp_path)
    payload = torch.load(cache_path, map_location="cpu", weights_only=False)
    records = payload["records"]

    # CLI argument parsing check for Set-NLL flags
    parsed = train_parse_args(
        [
            "--cache_path",
            str(cache_path),
            "--mode",
            "set_nll",
            "--output_dir",
            str(tmp_path / "cli_out"),
            "--set_source",
            "fs_priv",
            "--tau_abs",
            "0.03",
            "--tau_rel",
            "0.2",
            "--k_max",
            "6",
        ]
    )
    assert parsed.mode == "set_nll"
    assert parsed.set_source == "fs_priv"
    assert parsed.tau_abs == pytest.approx(0.03)
    assert parsed.tau_rel == pytest.approx(0.2)
    assert parsed.k_max == 6

    # Verify chunked prepare_training_records matches single-shot bit-for-bit
    # (including injected duplicate alt_ids across chunk boundaries).
    dup_records = []
    for rec in records:
        fs_ov = {k: v.clone() for k, v in rec["fs_overlap"].items()}
        fs_ov["alt_ids"][0, 1] = fs_ov["alt_ids"][0, 0]  # inject duplicate alt
        fs_ov["alt_scores"][0, 1] = fs_ov["alt_scores"][0, 0]
        dup_records.append({**rec, "fs_overlap": fs_ov})

    prep_single, diag_single = prepare_training_records(
        dup_records,
        mode="set_nll",
        set_source="fs_overlap",
        tau_abs=0.002,
        tau_rel=0.25,
        k_max=8,
        chunk_size=100,
    )
    prep_chunked, diag_chunked = prepare_training_records(
        dup_records,
        mode="set_nll",
        set_source="fs_overlap",
        tau_abs=0.002,
        tau_rel=0.25,
        k_max=8,
        chunk_size=3,
    )
    assert diag_chunked == diag_single
    for a, b in zip(prep_single, prep_chunked):
        assert torch.equal(a["target_s_ids"], b["target_s_ids"])

    # Verify variable-length collation aligns s_ids 1-to-1 with labels
    prep_sets, set_diag = prepare_training_records(
        records,
        mode="set_nll",
        set_source="fs_overlap",
        tau_abs=0.002,
        tau_rel=0.25,
        k_max=8,
    )
    assert set_diag is not None
    assert set_diag["set_source"] == "fs_overlap"
    assert set_diag["mean_set_size"] > 1.0
    mb = collate_cached_batch(prep_sets[:3], pad_token_id=tokenizer.pad_token_id)
    assert mb["s_ids"] is not None
    assert mb["s_ids"].dtype == torch.int32
    assert mb["s_ids"].shape == (*mb["labels"].shape, 8)
    valid_mask = mb["labels"] != -100
    assert torch.equal(mb["s_ids"][:, :, 0][valid_mask].long(), mb["labels"][valid_mask])
    assert (mb["s_ids"][~valid_mask] == -1).all()

    # Smoke-train ALL 5 modes (sft, dft, dft_bridge, set_nll across 3 sources, norm_sft)
    # on variable-length micro_batch_size=2, grad_accum_steps=2 (global_batch_size=4).
    runs = [
        ("sft", "fs_overlap"),
        ("dft", "fs_overlap"),
        ("dft_bridge", "fs_overlap"),
        ("set_nll", "fs_blind"),
        ("set_nll", "fs_priv"),
        ("set_nll", "fs_overlap"),
        ("norm_sft", "fs_overlap"),
    ]
    run_rows: dict[tuple[str, str], list[dict[str, float]]] = {}
    run_models: dict[tuple[str, str], Qwen3ForCausalLM] = {}

    for mode, src in runs:
        model = _make_tiny_qwen3(seed=505)
        run_dir = tmp_path / f"run_{mode}_{src}"
        telemetry = train_loop(
            model=model,
            records=records,
            pad_token_id=tokenizer.pad_token_id,
            mode=mode,
            output_dir=run_dir,
            lr=1e-3,
            global_batch_size=4,
            micro_batch_size=2,
            epochs=1,
            warmup_ratio=0.5,
            seed=42,
            log_every=1,
            gradient_checkpointing=True,
            device="cpu",
            save_final=True,
            set_source=src,
            tau_abs=0.002,
            tau_rel=0.25,
            k_max=8,
        )
        assert len(telemetry) == 2
        assert (run_dir / "final").exists()
        metrics_file = run_dir / "metrics.jsonl"
        legacy_file = run_dir / "train_metrics.jsonl"
        assert metrics_file.exists() and legacy_file.exists()
        assert metrics_file.read_text(encoding="utf-8") == legacy_file.read_text(encoding="utf-8")
        rows = [json.loads(line) for line in metrics_file.read_text(encoding="utf-8").splitlines()]
        assert len(rows) == 2
        run_rows[(mode, src)] = rows
        run_models[(mode, src)] = model

        for row in rows:
            assert math.isfinite(row["loss"]) and row["loss"] > 0.0
            assert math.isfinite(row["grad_norm"]) and row["grad_norm"] > 0.0
            assert math.isfinite(row["lr"]) and row["lr"] > 0.0
            assert math.isfinite(row["nll_unweighted"])
            if mode in ("set_nll", "norm_sft"):
                for key in (
                    "mean_M_t",
                    "mean_p_ystar",
                    "alt_mass_share",
                    "mean_set_size",
                    "singleton_frac",
                ):
                    assert key in row and math.isfinite(row[key])
                assert row["mean_set_size"] > 1.0
            else:
                for key in ("mean_p_zs", "mean_q0", "mean_weight", "frac_weight_lt_005"):
                    assert key in row and math.isfinite(row[key])

        if mode in ("set_nll", "norm_sft"):
            diag_file = run_dir / "set_diagnostics.json"
            assert diag_file.exists()
            diag = json.loads(diag_file.read_text(encoding="utf-8"))
            assert diag["set_source"] == src
            assert diag["k_max"] == 8
            assert diag["mean_set_size"] > 1.0

    # Verify identical batch ordering & initial forward pass: step-1 nll_unweighted matches
    # across ALL 5 modes on the exact same cache and seed.
    sft_step1_nll = run_rows[("sft", "fs_overlap")][0]["nll_unweighted"]
    for key, rows in run_rows.items():
        assert rows[0]["nll_unweighted"] == pytest.approx(sft_step1_nll, rel=1e-5, abs=1e-6), key

    # Verify dft_bridge uses q0_probs from cache_sets.py cleanly (weight strictly between dft & sft)
    br_row0 = run_rows[("dft_bridge", "fs_overlap")][0]
    dft_row0 = run_rows[("dft", "fs_overlap")][0]
    assert 0.0 < br_row0["mean_q0"] < 1.0
    assert dft_row0["mean_weight"] < br_row0["mean_weight"] < 1.0

    # Verify step-1 set metrics match between set_nll and norm_sft on fs_overlap, while
    # non-singleton updates cause strict parameter divergence across sft, set_nll, and norm_sft.
    set_r0 = run_rows[("set_nll", "fs_overlap")][0]
    norm_r0 = run_rows[("norm_sft", "fs_overlap")][0]
    for metric_key in ("mean_M_t", "mean_p_ystar", "alt_mass_share", "mean_set_size"):
        assert set_r0[metric_key] == pytest.approx(norm_r0[metric_key], rel=1e-5, abs=1e-6)

    for pair_a, pair_b in (
        (("set_nll", "fs_overlap"), ("norm_sft", "fs_overlap")),
        (("set_nll", "fs_overlap"), ("sft", "fs_overlap")),
        (("norm_sft", "fs_overlap"), ("sft", "fs_overlap")),
    ):
        st_a = run_models[pair_a].state_dict()
        st_b = run_models[pair_b].state_dict()
        assert any(
            not torch.allclose(st_a[k], st_b[k], atol=1e-6, rtol=1e-5)
            for k in st_a
            if st_a[k].is_floating_point()
        ), f"Expected non-singleton parameter divergence between {pair_a} and {pair_b}"

    # Reusing a prior set_nll output_dir for sft must clean up stale set_diagnostics.json
    reuse_dir = tmp_path / "run_set_nll_fs_overlap"
    assert (reuse_dir / "set_diagnostics.json").exists()
    train_loop(
        model=_make_tiny_qwen3(seed=505),
        records=records,
        pad_token_id=tokenizer.pad_token_id,
        mode="sft",
        output_dir=reuse_dir,
        lr=1e-3,
        global_batch_size=4,
        micro_batch_size=2,
        epochs=1,
        max_steps=1,
        seed=42,
        log_every=1,
        device="cpu",
        save_final=False,
    )
    assert not (reuse_dir / "set_diagnostics.json").exists()

    # Cache schema compatibility errors & backward compatibility
    legacy_q0_records = [
        {
            "prompt_zs_ids": rec["prompt_zs_ids"],
            "target_ids": rec["target_ids"],
            "q0_probs": rec["q0_probs"],
        }
        for rec in records
    ]
    for mode in ("set_nll", "norm_sft"):
        with pytest.raises(ValueError, match="cache_q0.py"):
            prepare_training_records(legacy_q0_records, mode=mode, set_source="fs_overlap")

    no_q0_set_records = [
        {k: v for k, v in rec.items() if k != "q0_probs"}
        for rec in records
    ]
    with pytest.raises(ValueError, match="q0_probs"):
        prepare_training_records(no_q0_set_records, mode="dft_bridge")

    # sft and dft still work cleanly on a cache_sets.py file even without q0_probs
    for mode in ("sft", "dft"):
        prep, diag = prepare_training_records(no_q0_set_records, mode=mode)
        assert len(prep) == 8 and diag is None
        collated = collate_cached_batch(prep[:2], pad_token_id=tokenizer.pad_token_id)
        assert collated["q0_probs"] is None


def test_singleton_training_equivalence_sft_set_nll_norm_sft(tmp_path: Path):
    cache_path, tokenizer = _build_variable_length_set_cache_pt(tmp_path)
    records = torch.load(cache_path, map_location="cpu", weights_only=False)["records"]

    init_model = _make_tiny_qwen3(seed=707)
    init_state = {k: v.detach().clone() for k, v in init_model.state_dict().items()}

    trained_models: dict[str, Qwen3ForCausalLM] = {}
    trained_rows: dict[str, list[dict[str, float]]] = {}

    # tau_abs=2.0 forces every single target position to singleton {y_star}.
    for mode in ("sft", "set_nll", "norm_sft"):
        model = _make_tiny_qwen3(seed=707)
        run_dir = tmp_path / f"singleton_{mode}"
        rows = train_loop(
            model=model,
            records=records,
            pad_token_id=tokenizer.pad_token_id,
            mode=mode,
            output_dir=run_dir,
            lr=1e-3,
            global_batch_size=4,
            micro_batch_size=2,
            epochs=1,
            warmup_ratio=0.5,
            seed=42,
            log_every=1,
            gradient_checkpointing=True,
            device="cpu",
            save_final=False,
            set_source="fs_overlap",
            tau_abs=2.0,
            tau_rel=0.25,
            k_max=8,
        )
        assert len(rows) == 2
        if mode in ("set_nll", "norm_sft"):
            for r in rows:
                assert r["singleton_frac"] == pytest.approx(1.0)
                assert r["mean_set_size"] == pytest.approx(1.0)
                assert r["alt_mass_share"] == pytest.approx(0.0, abs=1e-6)
        trained_models[mode] = model
        trained_rows[mode] = rows

    # Step-by-step loss, nll, and grad_norm equivalence across 2 optimizer steps
    for step_i in range(2):
        sft_r = trained_rows["sft"][step_i]
        for mode in ("set_nll", "norm_sft"):
            r = trained_rows[mode][step_i]
            assert r["loss"] == pytest.approx(sft_r["loss"], rel=1e-5, abs=1e-6)
            assert r["nll_unweighted"] == pytest.approx(sft_r["nll_unweighted"], rel=1e-5, abs=1e-6)
            assert r["grad_norm"] == pytest.approx(sft_r["grad_norm"], rel=1e-5, abs=1e-6)

    # Confirm weights actually moved from initialization AND match bit-closely across all 3 modes
    sft_state = trained_models["sft"].state_dict()
    set_state = trained_models["set_nll"].state_dict()
    norm_state = trained_models["norm_sft"].state_dict()

    moved = any(
        not torch.allclose(sft_state[k], init_state[k], atol=1e-6, rtol=0.0)
        for k in init_state
        if init_state[k].is_floating_point()
    )
    assert moved, "Expected optimizer steps to update model parameters."

    for name in sft_state:
        assert torch.allclose(set_state[name], sft_state[name], atol=1e-5, rtol=1e-5), (
            f"Parameter mismatch between set_nll and sft for {name}"
        )
        assert torch.allclose(norm_state[name], sft_state[name], atol=1e-5, rtol=1e-5), (
            f"Parameter mismatch between norm_sft and sft for {name}"
        )


def test_train_grad_accum_parity_bf16_main_and_validation_errors(tmp_path: Path, monkeypatch):
    cache_path, tokenizer = _build_variable_length_set_cache_pt(tmp_path)
    records = torch.load(cache_path, map_location="cpu", weights_only=False)["records"]

    # 1. Exact token-weighted grad-accum parity: micro_batch_size=2 vs 4 (global_batch_size=4)
    for mode in ("set_nll", "norm_sft"):
        m_acc = _make_tiny_qwen3(seed=808)
        m_full = _make_tiny_qwen3(seed=808)
        rows_acc = train_loop(
            model=m_acc,
            records=records,
            pad_token_id=tokenizer.pad_token_id,
            mode=mode,
            output_dir=tmp_path / f"ga_acc_{mode}",
            lr=1e-3,
            global_batch_size=4,
            micro_batch_size=2,
            epochs=1,
            seed=42,
            log_every=1,
            gradient_checkpointing=False,
            device="cpu",
            save_final=False,
            set_source="fs_overlap",
            tau_abs=0.002,
            tau_rel=0.25,
            k_max=8,
        )
        rows_full = train_loop(
            model=m_full,
            records=records,
            pad_token_id=tokenizer.pad_token_id,
            mode=mode,
            output_dir=tmp_path / f"ga_full_{mode}",
            lr=1e-3,
            global_batch_size=4,
            micro_batch_size=4,
            epochs=1,
            seed=42,
            log_every=1,
            gradient_checkpointing=False,
            device="cpu",
            save_final=False,
            set_source="fs_overlap",
            tau_abs=0.002,
            tau_rel=0.25,
            k_max=8,
        )
        for r_a, r_f in zip(rows_acc, rows_full):
            assert r_a["loss"] == pytest.approx(r_f["loss"], rel=1e-5, abs=1e-5)
            assert r_a["nll_unweighted"] == pytest.approx(r_f["nll_unweighted"], rel=1e-5, abs=1e-5)
            assert r_a["mean_M_t"] == pytest.approx(r_f["mean_M_t"], rel=1e-5, abs=1e-5)
            assert r_a["grad_norm"] == pytest.approx(r_f["grad_norm"], rel=1e-4, abs=1e-5)
        for k, v_a in m_acc.state_dict().items():
            assert torch.allclose(v_a, m_full.state_dict()[k], atol=1e-5, rtol=1e-5), k

    # 2. bfloat16 training step for set_nll and norm_sft
    for mode in ("set_nll", "norm_sft"):
        bf_model = _make_tiny_qwen3(seed=909).to(dtype=torch.bfloat16)
        bf_init = {k: v.detach().clone() for k, v in bf_model.state_dict().items()}
        bf_rows = train_loop(
            model=bf_model,
            records=records,
            pad_token_id=tokenizer.pad_token_id,
            mode=mode,
            output_dir=tmp_path / f"bf16_{mode}",
            lr=5e-3,
            global_batch_size=4,
            micro_batch_size=2,
            epochs=1,
            max_steps=1,
            seed=42,
            log_every=1,
            gradient_checkpointing=True,
            device="cpu",
            save_final=False,
            set_source="fs_overlap",
            tau_abs=0.002,
            tau_rel=0.25,
            k_max=8,
        )
        assert len(bf_rows) == 1
        assert math.isfinite(bf_rows[0]["loss"]) and bf_rows[0]["loss"] > 0.0
        assert math.isfinite(bf_rows[0]["grad_norm"]) and bf_rows[0]["grad_norm"] > 0.0
        assert all(
            v.dtype == torch.bfloat16 and torch.isfinite(v).all()
            for v in bf_model.state_dict().values()
            if v.is_floating_point()
        )
        assert any(
            not torch.equal(bf_model.state_dict()[k], bf_init[k])
            for k in bf_init
            if bf_init[k].is_floating_point()
        )

    # 3. End-to-end scripts.train.main() smoke test with train_config.json & set_diagnostics
    import scripts.train as train_mod

    monkeypatch.setattr(
        train_mod.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: tokenizer),
    )
    monkeypatch.setattr(
        train_mod.AutoModelForCausalLM,
        "from_pretrained",
        staticmethod(lambda *a, **kw: _make_tiny_qwen3(seed=606)),
    )
    main_out = tmp_path / "main_set_nll"
    train_main(
        [
            "--model_id",
            "tiny-mock",
            "--cache_path",
            str(cache_path),
            "--mode",
            "set_nll",
            "--output_dir",
            str(main_out),
            "--set_source",
            "fs_overlap",
            "--tau_abs",
            "0.002",
            "--tau_rel",
            "0.25",
            "--k_max",
            "8",
            "--global_batch_size",
            "4",
            "--micro_batch_size",
            "2",
            "--epochs",
            "1",
            "--max_steps",
            "1",
            "--log_every",
            "1",
            "--device",
            "cpu",
            "--dtype",
            "float32",
        ]
    )
    cfg = json.loads((main_out / "train_config.json").read_text(encoding="utf-8"))
    diag = json.loads((main_out / "set_diagnostics.json").read_text(encoding="utf-8"))
    assert cfg["set_diagnostics"] == diag
    assert diag["set_source"] == "fs_overlap" and diag["k_max"] == 8
    assert (main_out / "final").exists()
    assert (main_out / "metrics.jsonl").read_text(encoding="utf-8") == (
        main_out / "train_metrics.jsonl"
    ).read_text(encoding="utf-8")

    # 4. Compensating alt_scores corruption ((6,7) + (4,7)) must raise indexed ValueError
    r0 = {
        "prompt_zs_ids": torch.tensor([2, 10], dtype=torch.int32),
        "target_ids": torch.tensor([11, 12, 13, 14, 15], dtype=torch.int32),
        "fs_overlap": {
            "alt_ids": torch.ones((5, 7), dtype=torch.int32),
            "alt_scores": torch.full((6, 7), 0.1, dtype=torch.float16),
            "max_score": torch.full((5,), 0.5, dtype=torch.float16),
        },
    }
    r1 = {
        "prompt_zs_ids": torch.tensor([2, 10], dtype=torch.int32),
        "target_ids": torch.tensor([11, 12, 13, 14, 15], dtype=torch.int32),
        "fs_overlap": {
            "alt_ids": torch.ones((5, 7), dtype=torch.int32),
            "alt_scores": torch.full((4, 7), 0.1, dtype=torch.float16),
            "max_score": torch.full((5,), 0.5, dtype=torch.float16),
        },
    }
    with pytest.raises(ValueError, match="Record 0.*alt_scores"):
        prepare_training_records([r0, r1], mode="set_nll", set_source="fs_overlap")

    # 5. Empty prompt_zs_ids, pre-materialized k_max mismatch/heterogeneous/empty, mixed schema
    empty_prompt_rec = {
        "prompt_zs_ids": torch.empty((0,), dtype=torch.int32),
        "target_ids": torch.tensor([11, 12], dtype=torch.int32),
        "q0_probs": torch.tensor([0.5, 0.5], dtype=torch.float16),
    }
    with pytest.raises(ValueError, match="prompt_zs_ids"):
        prepare_training_records([empty_prompt_rec], mode="sft")
    with pytest.raises(ValueError, match="prompt_zs_ids"):
        collate_cached_batch([empty_prompt_rec], pad_token_id=0)
    with pytest.raises(ValueError, match="at least one record"):
        collate_cached_batch([], pad_token_id=0)

    prep8, _ = prepare_training_records(records[:2], mode="set_nll", k_max=8)
    # Valid round-trip with matching k_max=8 works; mismatched k_max=4 raises ValueError
    prep8_rt, diag8_rt = prepare_training_records(prep8, mode="set_nll", k_max=8)
    assert len(prep8_rt) == 2 and diag8_rt is not None and diag8_rt["k_max"] == 8
    with pytest.raises(ValueError, match="k_max=4"):
        prepare_training_records(prep8, mode="set_nll", k_max=4)

    bad_pre_zero = [{**prep8[0], "target_s_ids": torch.empty((prep8[0]["target_ids"].numel(), 0), dtype=torch.int32)}]
    with pytest.raises(ValueError, match="width >= 1"):
        prepare_training_records(bad_pre_zero, mode="set_nll", k_max=8)

    bad_pre_none = [{**prep8[0], "target_s_ids": None}]
    with pytest.raises(ValueError, match="target_s_ids"):
        prepare_training_records(bad_pre_none, mode="set_nll", k_max=8)

    # Mixed q0_probs in prepare_training_records(mode="sft") drops q0_probs uniformly
    mixed_q0 = [
        {"prompt_zs_ids": records[0]["prompt_zs_ids"], "target_ids": records[0]["target_ids"], "q0_probs": records[0]["q0_probs"]},
        {"prompt_zs_ids": records[1]["prompt_zs_ids"], "target_ids": records[1]["target_ids"]},
    ]
    prep_mixed, _ = prepare_training_records(mixed_q0, mode="sft")
    assert all("q0_probs" not in r for r in prep_mixed)
    with pytest.raises(ValueError, match="Mixed batch schema"):
        collate_cached_batch(mixed_q0, pad_token_id=0)

    mixed_sets = [
        prep8[0],
        {"prompt_zs_ids": records[1]["prompt_zs_ids"], "target_ids": records[1]["target_ids"]},
    ]
    with pytest.raises(ValueError, match="Mixed batch schema"):
        collate_cached_batch(mixed_sets, pad_token_id=0)

    # 6. Zero-token global step logs tokens=0 and leaves weights untouched
    zero_tok_recs = [
        {
            "prompt_zs_ids": torch.tensor([2, 10, 11], dtype=torch.int32),
            "target_ids": torch.empty((0,), dtype=torch.int32),
            "fs_overlap": {
                "alt_ids": torch.empty((0, 7), dtype=torch.int32),
                "alt_scores": torch.empty((0, 7), dtype=torch.float16),
                "max_score": torch.empty((0,), dtype=torch.float16),
            },
        }
        for _ in range(4)
    ]
    z_model = _make_tiny_qwen3(seed=111)
    z_init = {k: v.detach().clone() for k, v in z_model.state_dict().items()}
    z_rows = train_loop(
        model=z_model,
        records=zero_tok_recs,
        pad_token_id=tokenizer.pad_token_id,
        mode="set_nll",
        output_dir=tmp_path / "zero_tok",
        lr=1e-3,
        global_batch_size=4,
        micro_batch_size=2,
        epochs=1,
        seed=42,
        log_every=1,
        device="cpu",
        save_final=False,
    )
    assert len(z_rows) == 1
    assert z_rows[0]["tokens"] == 0
    assert z_rows[0]["grad_norm"] == 0.0
    for k, v in z_model.state_dict().items():
        assert torch.equal(v, z_init[k])
