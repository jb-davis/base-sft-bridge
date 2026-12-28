"""CPU unit tests for PriFT (prift_prob & prift_mass) caching, loss, and training."""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
from typing import Any

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import pytest
import torch
from transformers import (
    Gemma3Config,
    Gemma3ForCausalLM,
    Gemma3ForConditionalGeneration,
    Gemma3TextConfig,
    LlamaConfig,
    LlamaForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
    SiglipVisionConfig,
)

from types import SimpleNamespace
from scripts import cache_prift, summarize_runs
from scripts.cache_prift import (
    _supports_backbone_lm_head_split,
    build_prift_cache,
    compute_prift_stats_from_logits,
    score_prift_batch,
)
from scripts.train import collate_cached_batch, prepare_training_records, train_loop
from src.losses import compute_weighted_sft_loss


# ---------------------------------------------------------------------------
# Helpers: tiny deterministic models & reference PriFT math
# ---------------------------------------------------------------------------


def _make_tiny_qwen3(vocab_size: int = 64) -> Qwen3ForCausalLM:
    cfg = Qwen3Config(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        tie_word_embeddings=True,
    )
    torch.manual_seed(7)
    return Qwen3ForCausalLM(cfg)


def _make_tiny_llama(vocab_size: int = 64) -> LlamaForCausalLM:
    cfg = LlamaConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        tie_word_embeddings=False,
    )
    torch.manual_seed(11)
    return LlamaForCausalLM(cfg)


def _make_tiny_gemma3_causal(vocab_size: int = 64, softcap: float | None = 2.0) -> Gemma3ForCausalLM:
    cfg = Gemma3TextConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        sliding_window=32,
        tie_word_embeddings=False,
        final_logit_softcapping=softcap,
    )
    torch.manual_seed(13)
    model = Gemma3ForCausalLM(cfg)
    with torch.no_grad():
        # Scale lm_head so pre-softcap logits exceed softcap=2.0 by a large margin.
        model.get_output_embeddings().weight.mul_(10.0)
    return model


def _make_tiny_gemma3_vlm(vocab_size: int = 64, softcap: float | None = 2.0) -> Gemma3ForConditionalGeneration:
    text_cfg = Gemma3TextConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=128,
        sliding_window=32,
        tie_word_embeddings=False,
        final_logit_softcapping=softcap,
    )
    vision_cfg = SiglipVisionConfig(
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        image_size=14,
        patch_size=14,
    )
    cfg = Gemma3Config(
        text_config=text_cfg,
        vision_config=vision_cfg,
        mm_tokens_per_image=1,
        boi_token_index=vocab_size - 3,
        eoi_token_index=vocab_size - 2,
        image_token_index=vocab_size - 1,
    )
    torch.manual_seed(17)
    model = Gemma3ForConditionalGeneration(cfg)
    with torch.no_grad():
        model.get_output_embeddings().weight.mul_(10.0)
    return model


def _official_prift_reference(logits: torch.Tensor, targets: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Direct transcription of wang-kee/PriFT verl/verl/trainer/prift_weights.py."""
    probs = torch.softmax(logits.float(), dim=-1)
    target_p = probs.gather(-1, targets.unsqueeze(-1))
    lower_mass = torch.where(probs < target_p, probs, torch.zeros_like(probs)).sum(dim=-1)
    return target_p.squeeze(-1), lower_mass + target_p.squeeze(-1)


# ---------------------------------------------------------------------------
# 1. Core PriFT Math: Near-0.5 Boundary, Exact Ties, Unique Argmax, Underflow
# ---------------------------------------------------------------------------


def test_prift_stats_exact_ties_unique_argmax_and_near_half_boundary() -> None:
    # Construct exact probability distributions via log(p):
    # Row 0: unique argmax at token 2 (p = [0.1, 0.2, 0.7, 0.0]) -> u_t MUST be strictly 1.0
    # Row 1: exact 2-way tie at tokens 0,1 (p = [0.5, 0.5, 0.0, 0.0]), target=0 -> lower_mass=0, u_t = 0.5 (NOT 1.0)
    # Row 2: exact 3-way tie at tokens 0,1,2 (p = [0.3, 0.3, 0.3, 0.1]), target=1 -> lower_mass=0.1, u_t = 0.4
    # Row 3: near-0.5 BELOW boundary: p = [0.4999, 0.5001, 0, 0], target=0 -> u_t = 0.4999 < 0.5
    # Row 4: near-0.5 AT boundary:    p = [0.5000, 0.5000, 0, 0], target=0 -> u_t = 0.5000 >= 0.5
    # Row 5: low-prior token:         p = [1e-9, 1 - 1e-9, 0, 0], target=0 -> float32 preserves 1e-9 (fp16 would flush to 0)
    eps_zero = 1e-30
    probs_rows = torch.tensor(
        [
            [0.1, 0.2, 0.7, eps_zero],
            [0.5, 0.5, eps_zero, eps_zero],
            [0.3, 0.3, 0.3, 0.1],
            [0.4999, 0.5001, eps_zero, eps_zero],
            [0.5000, 0.5000, eps_zero, eps_zero],
            [1e-9, 1.0 - 1e-9, eps_zero, eps_zero],
        ],
        dtype=torch.float64,
    )
    logits = torch.log(probs_rows).to(dtype=torch.float32)
    targets = torch.tensor([2, 0, 1, 0, 0, 0], dtype=torch.long)

    p_got, u_got = compute_prift_stats_from_logits(logits, targets)
    assert p_got.dtype == torch.float32
    assert u_got.dtype == torch.float32

    # Row 0: unique argmax -> strictly 1.0
    assert u_got[0].item() == pytest.approx(1.0, abs=1e-7)
    # Row 1: exact 2-way tie -> 0.5 (excludes tied competitor, matching wang-kee/PriFT)
    assert u_got[1].item() == pytest.approx(0.5, abs=1e-6)
    # Row 2: exact 3-way tie -> lower_mass(0.1) + p_target(0.3) = 0.4
    assert u_got[2].item() == pytest.approx(0.4, abs=1e-6)
    # Rows 3 & 4: float32 preserves 0.4999 vs 0.5000 boundary (fp16 would round 0.4999 -> 0.5000!)
    assert u_got[3].item() == pytest.approx(0.4999, abs=1e-6)
    assert u_got[3].item() < 0.5
    assert u_got[4].item() == pytest.approx(0.5000, abs=1e-6)
    assert u_got[4].item() >= 0.5
    # Verify float16 WOULD have flipped row 3, proving why float32 storage is essential!
    assert float(u_got[3].to(torch.float16).item()) == 0.5
    # Row 5: float32 preserves tiny deductive prob 1e-9 (fp16 would flush to 0.0)
    assert p_got[5].item() == pytest.approx(1e-9, rel=1e-3)
    assert u_got[5].item() == pytest.approx(1e-9, rel=1e-3)
    assert float(p_got[5].to(torch.float16).item()) == 0.0


def test_prift_stats_matches_official_reference_and_bf16_argmax() -> None:
    torch.manual_seed(42)
    logits = torch.randn(32, 2000, dtype=torch.float32) * 3.0
    targets = torch.randint(0, 2000, (32,))

    p_got, u_got = compute_prift_stats_from_logits(logits, targets)
    p_ref, u_ref = _official_prift_reference(logits, targets)
    assert torch.allclose(p_got, p_ref, atol=1e-6)
    assert torch.allclose(u_got, u_ref, atol=1e-6)

    # Unique argmax in bfloat16 strictly gets u_t == 1.0
    bf16_logits = torch.randn(16, 500, dtype=torch.bfloat16)
    bf16_logits[:, 7] = bf16_logits.max(dim=-1).values + 2.0
    argmax_targets = torch.full((16,), 7, dtype=torch.long)
    _, u_bf16 = compute_prift_stats_from_logits(bf16_logits, argmax_targets)
    assert torch.equal(u_bf16, torch.ones(16, dtype=torch.float32))


def test_prift_large_vocab_unique_argmax_exact_one_and_nonfinite_rejection() -> None:
    # Regression for fp32 summation undershoot on V=151,936 (Qwen3 vocab):
    # unique strict argmax MUST be exactly 1.0 (not 0.9999986) so prift_tau=1.0 never drops it.
    torch.manual_seed(99)
    v_large = 151_936
    logits_big = torch.randn(8, v_large, dtype=torch.float32) * 0.5
    targets_big = torch.arange(8, dtype=torch.long)
    logits_big[torch.arange(8), targets_big] = logits_big.max(dim=-1).values + 1.5

    _, u_big = compute_prift_stats_from_logits(logits_big, targets_big)
    assert torch.equal(u_big, torch.ones(8, dtype=torch.float32))

    # Verify prift_tau=1.0 preserves 100% weight on exact 1.0 unique argmax scores.
    tiny_logits = torch.randn(1, 5, 10, dtype=torch.float32)
    labels = torch.tensor([[-100, 1, 2, 3, 4]], dtype=torch.long)
    scores = torch.cat([torch.zeros(1, 1), u_big[:4].unsqueeze(0)], dim=1)
    _, met = compute_weighted_sft_loss(
        tiny_logits, labels, q0_probs=None, mode="prift_mass", prift_scores=scores, prift_tau=1.0
    )
    assert met["mean_weight"] == pytest.approx(1.0, abs=1e-7)

    # NaN, +Inf, and all -Inf rows must raise ValueError instead of silently writing NaN to cache.
    bad_nan = torch.zeros(2, 8)
    bad_nan[1, 3] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        compute_prift_stats_from_logits(bad_nan, torch.tensor([0, 1]))

    bad_posinf = torch.zeros(2, 8)
    bad_posinf[0, 2] = float("inf")
    with pytest.raises(ValueError, match="Non-finite"):
        compute_prift_stats_from_logits(bad_posinf, torch.tensor([0, 1]))

    bad_all_neginf = torch.full((2, 8), float("-inf"))
    bad_all_neginf[0] = 0.0
    with pytest.raises(ValueError, match="Non-finite"):
        compute_prift_stats_from_logits(bad_all_neginf, torch.tensor([0, 1]))


# ---------------------------------------------------------------------------
# 2. Model-Family Scoring & Cache Builder (Batched Parity + Diagnostics)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_factory",
    [
        _make_tiny_qwen3,
        _make_tiny_llama,
        lambda: _make_tiny_gemma3_causal(softcap=2.0),
        lambda: _make_tiny_gemma3_vlm(softcap=2.0),
    ],
)
def test_score_prift_batch_matches_bsz1_full_logits_across_families(model_factory: Any) -> None:
    model = model_factory()
    model.eval()

    prompts = [
        torch.tensor([1, 5, 9], dtype=torch.long),
        torch.tensor([1, 7, 11, 13], dtype=torch.long),
    ]
    targets = [
        torch.tensor([12, 15, 20, 2], dtype=torch.long),
        torch.tensor([18, 22, 2], dtype=torch.long),
    ]

    batched = score_prift_batch(
        model, prompts, targets, pad_token_id=0, device="cpu", lm_head_chunk_tokens=2
    )
    assert len(batched) == 2

    with torch.no_grad():
        for idx, (p_ids, t_ids) in enumerate(zip(prompts, targets)):
            seq = torch.cat([p_ids, t_ids], dim=0).unsqueeze(0)
            out = model(input_ids=seq, attention_mask=torch.ones_like(seq), use_cache=False)
            p_len = int(p_ids.numel())
            t_len = int(t_ids.numel())
            target_logits = out.logits[0, p_len - 1 : p_len - 1 + t_len, :]
            # For softcapped Gemma-3 models, verify logits are actually saturated near +/-softcap.
            cap = getattr(getattr(model, "config", None), "final_logit_softcapping", None)
            if cap is not None:
                assert target_logits.abs().max().item() <= float(cap) + 1e-4
                assert target_logits.abs().max().item() > 0.5 * float(cap)
            ref_p, ref_u = _official_prift_reference(target_logits, t_ids)

            got_p, got_u = batched[idx]
            assert got_p.dtype == torch.float32 and got_u.dtype == torch.float32
            assert torch.allclose(got_p, ref_p, atol=1e-5, rtol=1e-5)
            assert torch.allclose(got_u, ref_u, atol=1e-5, rtol=1e-5)


def test_score_prift_batch_fallback_model_and_edge_cases() -> None:
    # 1) Model without backbone/lm_head split exercises full-forward fallback path.
    class _DirectLogitsModel(torch.nn.Module):
        def __init__(self, vocab: int = 32) -> None:
            super().__init__()
            torch.manual_seed(5)
            self.emb = torch.nn.Embedding(vocab, 16)
            self.proj = torch.nn.Linear(16, vocab)

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False
        ) -> SimpleNamespace:
            return SimpleNamespace(logits=self.proj(self.emb(input_ids)))

    fallback_model = _DirectLogitsModel()
    assert not _supports_backbone_lm_head_split(fallback_model)

    # Guard checks: PEFT or non-unit logit_scale must also fall back to full forward.
    qwen_peft = _make_tiny_qwen3(vocab_size=32)
    qwen_peft.peft_config = {"default": object()}
    assert not _supports_backbone_lm_head_split(qwen_peft)

    qwen_scaled = _make_tiny_qwen3(vocab_size=32)
    qwen_scaled.config.logit_scale = 0.5
    assert not _supports_backbone_lm_head_split(qwen_scaled)

    # Edge cases: p_len == 1, mixed t_len == 0 with t_len > 0, and pad_token_id == eos_token_id (2).
    prompts = [
        torch.tensor([1], dtype=torch.long),
        torch.tensor([1, 4, 5], dtype=torch.long),
        torch.tensor([1, 6], dtype=torch.long),
    ]
    targets = [
        torch.tensor([7, 2], dtype=torch.long),
        torch.empty((0,), dtype=torch.long),
        torch.tensor([8, 9, 2], dtype=torch.long),
    ]
    out_fb = score_prift_batch(fallback_model, prompts, targets, pad_token_id=2, device="cpu", lm_head_chunk_tokens=2)
    assert out_fb[0][0].shape == (2,)
    assert out_fb[1][0].shape == (0,) and out_fb[1][1].shape == (0,)
    assert out_fb[2][0].shape == (3,)

    # Same edge cases on backbone-split Qwen3 model must match bsz=1 full forward.
    qwen = _make_tiny_qwen3(vocab_size=64)
    qwen.eval()
    out_q = score_prift_batch(qwen, prompts, targets, pad_token_id=2, device="cpu", lm_head_chunk_tokens=2)
    assert out_q[1][0].shape == (0,)
    with torch.no_grad():
        for idx in (0, 2):
            seq = torch.cat([prompts[idx], targets[idx]], dim=0).unsqueeze(0)
            full_out = qwen(input_ids=seq, attention_mask=torch.ones_like(seq), use_cache=False)
            p_len = int(prompts[idx].numel())
            t_len = int(targets[idx].numel())
            ref_p, ref_u = _official_prift_reference(full_out.logits[0, p_len - 1 : p_len - 1 + t_len, :], targets[idx])
            assert torch.allclose(out_q[idx][0], ref_p, atol=1e-5, rtol=1e-5)
            assert torch.allclose(out_q[idx][1], ref_u, atol=1e-5, rtol=1e-5)


def test_build_prift_cache_preserves_order_float32_and_q0_eos_diagnostics() -> None:
    model = _make_tiny_qwen3(vocab_size=64)
    eos_id = 2

    # Unsorted lengths so length-sorting is exercised and order restoration is verified
    src_records = [
        {
            "prompt_zs_ids": torch.tensor([1, 5, 6, 7, 8], dtype=torch.long),
            "target_ids": torch.tensor([10, 11, 12, 13, 14, eos_id], dtype=torch.long),
            "q0_probs": torch.tensor([0.2, 0.3, 0.4, 0.5, 0.6, 0.7], dtype=torch.float32),
        },
        {
            "prompt_zs_ids": torch.tensor([1, 9], dtype=torch.long),
            "target_ids": torch.tensor([20, eos_id], dtype=torch.long),
            "q0_probs": torch.tensor([0.8, 0.9], dtype=torch.float32),
        },
        {
            "prompt_zs_ids": torch.tensor([1, 4, 5], dtype=torch.long),
            "target_ids": torch.tensor([15, 16, 17, eos_id], dtype=torch.long),
            "q0_probs": torch.tensor([0.1, 0.2, 0.3, 0.4], dtype=torch.float32),
        },
    ]

    recs, diag = build_prift_cache(
        model=model,
        source_records=src_records,
        pad_token_id=0,
        eos_token_id=eos_id,
        device="cpu",
        batch_size=2,
        lm_head_chunk_tokens=3,
        tau_diagnostic=0.8,
        log_every_examples=10,
    )

    assert len(recs) == 3
    all_p: list[torch.Tensor] = []
    all_u: list[torch.Tensor] = []
    all_q: list[torch.Tensor] = []
    eos_p_list: list[torch.Tensor] = []
    eos_u_list: list[torch.Tensor] = []
    with torch.no_grad():
        for src, dst in zip(src_records, recs):
            assert torch.equal(dst["prompt_zs_ids"], src["prompt_zs_ids"])
            assert torch.equal(dst["target_ids"], src["target_ids"])
            assert dst["prift_prob"].dtype == torch.float32
            assert dst["prift_mass"].dtype == torch.float32
            assert dst["prift_prob"].shape == src["target_ids"].shape
            assert dst["prift_mass"].shape == src["target_ids"].shape
            assert torch.isfinite(dst["prift_prob"]).all()
            assert torch.isfinite(dst["prift_mass"]).all()

            # Per-record score parity against single-example full forward.
            seq = torch.cat([src["prompt_zs_ids"], src["target_ids"]], dim=0).unsqueeze(0)
            out = model(input_ids=seq, attention_mask=torch.ones_like(seq), use_cache=False)
            p_len = int(src["prompt_zs_ids"].numel())
            t_len = int(src["target_ids"].numel())
            ref_p, ref_u = _official_prift_reference(
                out.logits[0, p_len - 1 : p_len - 1 + t_len, :], src["target_ids"]
            )
            assert torch.allclose(dst["prift_prob"], ref_p, atol=1e-5, rtol=1e-5)
            assert torch.allclose(dst["prift_mass"], ref_u, atol=1e-5, rtol=1e-5)

            all_p.append(dst["prift_prob"].double())
            all_u.append(dst["prift_mass"].double())
            all_q.append(src["q0_probs"].double())
            em = src["target_ids"] == eos_id
            eos_p_list.append(dst["prift_prob"][em].double())
            eos_u_list.append(dst["prift_mass"][em].double())

    p_cat = torch.cat(all_p)
    u_cat = torch.cat(all_u)
    q_cat = torch.cat(all_q)
    ep_cat = torch.cat(eos_p_list)
    eu_cat = torch.cat(eos_u_list)

    # Exact deterministic verification of every diagnostic including separate 0.5 vs tau=0.8 keys.
    assert diag["total_target_tokens"] == 12
    assert diag["tau_diagnostic"] == pytest.approx(0.8)
    assert diag["eos_count"] == 3
    assert diag["has_q0_comparison"] is True
    assert diag["q0_compared_tokens"] == 12
    assert diag["mean_p_ref"] == pytest.approx(float(p_cat.mean().item()), rel=1e-6)
    assert diag["mean_u_ref"] == pytest.approx(float(u_cat.mean().item()), rel=1e-6)
    assert diag["frac_u_ge_05"] == pytest.approx(float((u_cat >= 0.5).double().mean().item()), abs=1e-9)
    assert diag["frac_u_ge_tau"] == pytest.approx(float((u_cat >= 0.8).double().mean().item()), abs=1e-9)
    assert diag["eos_mean_p_ref"] == pytest.approx(float(ep_cat.mean().item()), rel=1e-6)
    assert diag["eos_mean_u_ref"] == pytest.approx(float(eu_cat.mean().item()), rel=1e-6)
    assert diag["eos_frac_u_ge_05"] == pytest.approx(float((eu_cat >= 0.5).double().mean().item()), abs=1e-9)
    assert diag["eos_frac_u_ge_tau"] == pytest.approx(float((eu_cat >= 0.8).double().mean().item()), abs=1e-9)
    assert diag["mean_abs_gap_0shot_vs_4shot"] == pytest.approx(float((p_cat - q_cat).abs().mean().item()), rel=1e-6)
    assert diag["mean_signed_gap_4shot_minus_0shot"] == pytest.approx(float((q_cat - p_cat).mean().item()), rel=1e-6)
    dp = p_cat - p_cat.mean()
    dq = q_cat - q_cat.mean()
    expected_r = float((dp * dq).sum().item() / math.sqrt(float((dp * dp).sum().item() * (dq * dq).sum().item())))
    assert diag["pearson_r_0shot_vs_4shot"] == pytest.approx(expected_r, rel=1e-6, abs=1e-6)

    # Empty source_records returns full consistent schema including tau_diagnostic & *_ge_tau keys.
    empty_recs, empty_diag = build_prift_cache(
        model=model, source_records=[], pad_token_id=0, eos_token_id=eos_id, tau_diagnostic=0.7
    )
    assert empty_recs == []
    assert empty_diag["tau_diagnostic"] == pytest.approx(0.7)
    assert empty_diag["frac_u_ge_tau"] == 0.0
    assert empty_diag["eos_frac_u_ge_tau"] == 0.0


def test_build_prift_cache_chan_welford_pearson_stability_and_bad_q0_guard(monkeypatch: pytest.MonkeyPatch) -> None:
    model = _make_tiny_qwen3(vocab_size=32)
    # Near-constant 0.9 +/- 1e-6 across records: naive sum(x^2)/n - mean^2 loses precision,
    # while Chan's parallel Welford merge recovers exact Pearson r = -1.0.
    p_vals = [
        torch.tensor([0.9 + 1e-6, 0.9 - 1e-6, 0.9 + 2e-6], dtype=torch.float32),
        torch.tensor([0.9 - 2e-6, 0.9 + 3e-6, 0.9 - 3e-6], dtype=torch.float32),
        torch.tensor([0.9 + 1e-6, 0.9 - 1e-6], dtype=torch.float32),
        torch.tensor([0.9 + 2e-6, 0.9 - 2e-6], dtype=torch.float32),
    ]
    q_vals = [
        0.9 - (p_vals[0] - 0.9),
        0.9 - (p_vals[1] - 0.9),
        torch.tensor([float("nan"), 0.5], dtype=torch.float32),  # non-finite q0 must be skipped
        "not_a_tensor",  # non-tensor q0 must not crash .cpu()
    ]
    src_records = [
        {
            "prompt_zs_ids": torch.tensor([1, 2], dtype=torch.long),
            "target_ids": torch.arange(3, 3 + len(p_vals[i]), dtype=torch.long),
            "q0_probs": q_vals[i],
        }
        for i in range(4)
    ]

    # Length-sorted order: lengths are [5, 5, 4, 4] -> indices [2, 3, 0, 1]
    def _fake_score_batch(model: Any, prompt_ids_list: Any, target_ids_list: Any, **kwargs: Any) -> list[tuple[torch.Tensor, torch.Tensor]]:
        out = []
        for t in target_ids_list:
            # Map by target length & sequence index via deterministic lookup
            n = int(t.numel())
            if n == 2:
                val = p_vals[2]
            else:
                val = p_vals[0] if len(out) == 0 else p_vals[1]
            out.append((val.clone(), torch.full_like(val, 0.9)))
        return out

    monkeypatch.setattr(cache_prift, "score_prift_batch", _fake_score_batch)
    _, diag = build_prift_cache(model=model, source_records=src_records, pad_token_id=0, eos_token_id=2, batch_size=2)
    assert diag["has_q0_comparison"] is True
    assert diag["q0_compared_tokens"] == 6  # only the 2 finite Tensor q0 records
    assert diag["pearson_r_0shot_vs_4shot"] == pytest.approx(-1.0, abs=1e-4)


# ---------------------------------------------------------------------------
# 3. PriFT Loss Math, Denominator Parity, Detachment & All-Zero-Weight Safety
# ---------------------------------------------------------------------------


def test_compute_weighted_sft_loss_prift_prob_and_mass_exact_denominator_and_grads() -> None:
    torch.manual_seed(0)
    logits = torch.randn(2, 5, 16, dtype=torch.float32, requires_grad=True)
    # 3 supervised tokens on row 0 (positions 2,3,4), 2 supervised on row 1 (positions 3,4) -> N=5 total
    labels = torch.tensor(
        [
            [-100, -100, 3, 5, 7],
            [-100, -100, -100, 2, 4],
        ],
        dtype=torch.long,
    )
    # Put NaN on masked -100 positions to verify masked positions are safely ignored
    prift_prob = torch.tensor(
        [
            [float("nan"), float("nan"), 0.8, 0.2, 0.1],
            [float("nan"), float("nan"), float("nan"), 0.6, 0.4],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )
    prift_mass = torch.tensor(
        [
            [0.0, 0.0, 0.4999, 0.5000, 0.99],
            [0.0, 0.0, 0.0, 0.10, 0.5000],
        ],
        dtype=torch.float32,
        requires_grad=True,
    )

    # 1) prift_prob: divides by N=5 (NOT sum(w)=2.1!), matches wang-kee/PriFT fsdp_dft_trainer.py:594
    loss_p, met_p = compute_weighted_sft_loss(
        logits, labels, q0_probs=None, mode="prift_prob", prift_scores=prift_prob
    )
    loss_p.backward()
    assert prift_prob.grad is None  # strictly detached

    log_probs = torch.log_softmax(logits.detach()[:, :-1, :], dim=-1)
    nll_r0 = [-log_probs[0, 1, 3], -log_probs[0, 2, 5], -log_probs[0, 3, 7]]
    nll_r1 = [-log_probs[1, 2, 2], -log_probs[1, 3, 4]]
    expected_p = (0.8 * nll_r0[0] + 0.2 * nll_r0[1] + 0.1 * nll_r0[2] + 0.6 * nll_r1[0] + 0.4 * nll_r1[1]) / 5.0
    assert loss_p.item() == pytest.approx(expected_p.item(), rel=1e-6)
    assert met_p["mean_weight"] == pytest.approx((0.8 + 0.2 + 0.1 + 0.6 + 0.4) / 5.0, rel=1e-6)

    # 2) prift_mass: 0.4999 -> 0.0, 0.5000 -> 1.0, 0.99 -> 1.0, 0.10 -> 0.0, 0.5000 -> 1.0; divides by N=5!
    logits2 = logits.detach().clone().requires_grad_(True)
    loss_m, met_m = compute_weighted_sft_loss(
        logits2, labels, q0_probs=None, mode="prift_mass", prift_scores=prift_mass, prift_tau=0.5
    )
    loss_m.backward()
    assert prift_mass.grad is None
    expected_m = (0.0 * nll_r0[0] + 1.0 * nll_r0[1] + 1.0 * nll_r0[2] + 0.0 * nll_r1[0] + 1.0 * nll_r1[1]) / 5.0
    assert loss_m.item() == pytest.approx(expected_m.item(), rel=1e-6)
    assert met_m["mean_weight"] == pytest.approx(3.0 / 5.0, rel=1e-6)
    # Position 1 on row 0 (0.4999 -> dropped) must receive exact zero gradient!
    assert torch.equal(logits2.grad[0, 1, :], torch.zeros(16))
    assert logits2.grad[0, 2, :].abs().sum().item() > 0.0

    # 3) All-zero-weight microbatch under prift_mass: finite 0.0 loss, exact zero grads, valid grad_fn
    logits3 = logits.detach().clone().requires_grad_(True)
    low_mass = torch.full_like(prift_mass.detach(), 0.1)
    loss_z, met_z = compute_weighted_sft_loss(
        logits3, labels, q0_probs=None, mode="prift_mass", prift_scores=low_mass, prift_tau=0.5
    )
    loss_z.backward()
    assert loss_z.item() == 0.0
    assert met_z["mean_weight"] == 0.0
    assert torch.equal(logits3.grad, torch.zeros_like(logits3))

    # 4) Non-finite, out-of-range (<0 / >1), or non-floating prift_scores must raise ValueError
    bad_scores = prift_mass.detach().clone()
    bad_scores[0, 2] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        compute_weighted_sft_loss(logits, labels, q0_probs=None, mode="prift_mass", prift_scores=bad_scores)

    neg_scores = prift_prob.detach().clone()
    neg_scores[0, 2] = -0.1
    with pytest.raises(ValueError, match="Out-of-range"):
        compute_weighted_sft_loss(logits, labels, q0_probs=None, mode="prift_prob", prift_scores=neg_scores)

    gt1_scores = prift_prob.detach().clone()
    gt1_scores[1, 3] = 1.05
    with pytest.raises(ValueError, match="Out-of-range"):
        compute_weighted_sft_loss(logits, labels, q0_probs=None, mode="prift_prob", prift_scores=gt1_scores)

    int_scores = torch.ones_like(labels, dtype=torch.long)
    with pytest.raises(ValueError, match="floating-point"):
        compute_weighted_sft_loss(logits, labels, q0_probs=None, mode="prift_prob", prift_scores=int_scores)


# ---------------------------------------------------------------------------
# 4. End-to-End Cache -> train_loop Smoke Test (prift_prob & prift_mass)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("mode", ["prift_prob", "prift_mass"])
def test_end_to_end_prift_cache_and_train_smoke(tmp_path: Path, mode: str) -> None:
    model = _make_tiny_qwen3(vocab_size=64)
    src_records = [
        {
            "prompt_zs_ids": torch.tensor([1, 4 + i, 5 + i], dtype=torch.long),
            "target_ids": torch.tensor([10 + i, 12 + i, 14 + i, 2], dtype=torch.long),
            "q0_probs": torch.full((4,), 0.5, dtype=torch.float32),
        }
        for i in range(6)
    ]

    prift_records, _ = build_prift_cache(
        model=model,
        source_records=src_records,
        pad_token_id=0,
        eos_token_id=2,
        device="cpu",
        batch_size=2,
    )

    prepared, set_diag = prepare_training_records(prift_records, mode=mode)
    assert set_diag is None
    assert all("prift_scores" in r and r["prift_scores"].dtype == torch.float32 for r in prepared)

    mb = collate_cached_batch(prepared[:2], pad_token_id=0)
    assert mb["prift_scores"] is not None
    assert mb["prift_scores"].dtype == torch.float32

    out_dir = tmp_path / mode
    rows = train_loop(
        model=model,
        records=prepared,
        pad_token_id=0,
        mode=mode,
        output_dir=out_dir,
        lr=1e-3,
        global_batch_size=2,
        micro_batch_size=1,
        epochs=1,
        max_steps=2,
        log_every=1,
        gradient_checkpointing=False,
        device="cpu",
        save_final=True,
        prift_tau=0.5,
    )
    assert len(rows) == 2
    assert all(math.isfinite(r["loss"]) and r["mode"] == mode for r in rows)
    assert (out_dir / "final" / "config.json").is_file()
    lines = (out_dir / "train_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[-1])["mode"] == mode


def test_prift_train_validation_guards_and_cli_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    model = _make_tiny_qwen3(vocab_size=64)
    base_rec = {
        "prompt_zs_ids": torch.tensor([1, 4, 5], dtype=torch.long),
        "target_ids": torch.tensor([10, 12, 2], dtype=torch.long),
        "prift_prob": torch.tensor([0.2, 0.5, 0.8], dtype=torch.float32),
        "prift_mass": torch.tensor([0.3, 0.6, 0.9], dtype=torch.float32),
    }

    # 1) Out-of-range (<0 / >1) rejected in prepare_training_records.
    bad_neg = {**base_rec, "prift_prob": torch.tensor([-0.01, 0.5, 0.8], dtype=torch.float32)}
    with pytest.raises(ValueError, match="out-of-range"):
        prepare_training_records([bad_neg], mode="prift_prob")
    bad_hi = {**base_rec, "prift_mass": torch.tensor([0.2, 1.01, 0.8], dtype=torch.float32)}
    with pytest.raises(ValueError, match="out-of-range"):
        prepare_training_records([bad_hi], mode="prift_mass")

    # 2) Non-floating prift_scores rejected in collate_cached_batch.
    with pytest.raises(ValueError, match="floating-point"):
        collate_cached_batch(
            [
                {
                    "prompt_zs_ids": base_rec["prompt_zs_ids"],
                    "target_ids": base_rec["target_ids"],
                    "prift_scores": torch.tensor([1, 0, 1], dtype=torch.long),
                }
            ],
            pad_token_id=0,
        )

    # 3) Mode-mismatch guard: prift_prob-prepared records cannot silently run under mode="prift_mass".
    prepared_prob, _ = prepare_training_records([base_rec, base_rec], mode="prift_prob")
    with pytest.raises(ValueError, match="prepared for mode='prift_prob'"):
        train_loop(
            model=model,
            records=prepared_prob,
            pad_token_id=0,
            mode="prift_mass",
            output_dir=tmp_path / "mismatch",
            global_batch_size=2,
            micro_batch_size=1,
            epochs=1,
            max_steps=1,
            gradient_checkpointing=False,
            device="cpu",
            save_final=False,
        )

    # 4) Early prift_tau validation in train_loop (before training starts).
    for bad_tau in (-0.1, 1.1, float("nan"), True):
        with pytest.raises(ValueError, match="prift_tau"):
            train_loop(
                model=model,
                records=[base_rec, base_rec],
                pad_token_id=0,
                mode="prift_mass",
                output_dir=tmp_path / "bad_tau",
                global_batch_size=2,
                micro_batch_size=1,
                epochs=1,
                max_steps=1,
                gradient_checkpointing=False,
                device="cpu",
                save_final=False,
                prift_tau=bad_tau,  # type: ignore[arg-type]
            )

    # 5) Safe fallback when records carry prift_scores=None alongside raw prift_mass key.
    with_none = [{**base_rec, "prift_scores": None}, {**base_rec, "prift_scores": None}]
    rows = train_loop(
        model=model,
        records=with_none,
        pad_token_id=0,
        mode="prift_mass",
        output_dir=tmp_path / "none_fallback",
        global_batch_size=2,
        micro_batch_size=1,
        epochs=1,
        max_steps=1,
        gradient_checkpointing=False,
        device="cpu",
        save_final=False,
    )
    assert len(rows) == 1 and math.isfinite(rows[0]["loss"])

    # 6) cache_prift.main() resolves n_samples_requested -> prift_<MODEL>_n20000.pt & rejects --max_examples 0/-2.
    src_cache = tmp_path / "sets_TinyModel_n20000.pt"
    torch.save(
        {
            "metadata": {
                "model_id": "org/TinyModel",
                "n_samples_requested": 20000,
                "eos_token_id": 2,
            },
            "records": [
                {
                    "prompt_zs_ids": torch.tensor([1, 4, 5], dtype=torch.long),
                    "target_ids": torch.tensor([10, 12, 2], dtype=torch.long),
                    "q0_probs": torch.tensor([0.3, 0.5, 0.7], dtype=torch.float32),
                }
            ],
        },
        src_cache,
    )
    with pytest.raises(ValueError, match="--max_examples"):
        cache_prift.main(["--cache_path", str(src_cache), "--max_examples", "0"])
    with pytest.raises(ValueError, match="--max_examples"):
        cache_prift.main(["--cache_path", str(src_cache), "--max_examples", "-2"])

    class _DummyTok:
        pad_token_id = 0
        eos_token_id = 2
        eos_token = "</s>"
        pad_token = "<pad>"

    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(cache_prift.AutoTokenizer, "from_pretrained", lambda *a, **kw: _DummyTok())
    monkeypatch.setattr(
        cache_prift.AutoModelForCausalLM,
        "from_pretrained",
        lambda *a, **kw: _make_tiny_qwen3(vocab_size=64),
    )
    cache_prift.main(["--cache_path", str(src_cache), "--device", "cpu", "--dtype", "float32"])
    expected_out = tmp_path / "data_cache" / "prift_TinyModel_n20000.pt"
    assert expected_out.is_file()
    saved = torch.load(expected_out, map_location="cpu", weights_only=False)
    assert saved["metadata"]["prift_dtype"] == "float32"
    assert saved["records"][0]["prift_prob"].dtype == torch.float32
    assert saved["records"][0]["prift_mass"].dtype == torch.float32

    # 7) summarize_runs._arm_sort_key places prift_prob & prift_mass cleanly after dft_bridge and before set_nll_*.
    arms = [
        "set_nll_fs_blind",
        "prift_mass_t04",
        "dft_bridge",
        "prift_mass",
        "prift_prob",
        "dft",
        "sft",
    ]
    assert sorted(arms, key=summarize_runs._arm_sort_key) == [
        "sft",
        "dft",
        "dft_bridge",
        "prift_prob",
        "prift_mass",
        "prift_mass_t04",
        "set_nll_fs_blind",
    ]
