"""CPU unit tests for ASFT (Anchored SFT: DFT + exact full-vocab Forward KL)."""

from __future__ import annotations

import copy
import json
import math
import os
from pathlib import Path
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import pytest
import torch
import torch.nn.functional as F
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

from scripts import summarize_runs, train as train_mod
from scripts.train import (
    _compute_and_backward_asft_microbatch,
    _resolve_ref_device,
    _supports_backbone_lm_head_split,
    collate_cached_batch,
    train_loop,
)
from src.losses import compute_asft_loss, compute_asft_token_losses, compute_weighted_sft_loss


# ---------------------------------------------------------------------------
# Helpers: tiny deterministic models & verbatim zhuchichi56/ASFT oracle
# ---------------------------------------------------------------------------


def _make_tiny_qwen3(vocab_size: int = 64, seed: int = 7) -> Qwen3ForCausalLM:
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
    torch.manual_seed(seed)
    return Qwen3ForCausalLM(cfg)


def _make_tiny_llama(vocab_size: int = 64, seed: int = 11) -> LlamaForCausalLM:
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
    torch.manual_seed(seed)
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
        # Scale lm_head so pre-softcap logits saturate softcap=2.0 strongly.
        model.get_output_embeddings().weight.mul_(10.0)
    return model


def _make_tiny_gemma3_vlm(
    vocab_size: int = 64, softcap: float | None = 2.0, tie_word_embeddings: bool = True
) -> Gemma3ForConditionalGeneration:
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
        tie_word_embeddings=tie_word_embeddings,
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
        if not tie_word_embeddings:
            model.get_output_embeddings().weight.mul_(10.0)
    return model


def _official_asft_oracle(
    logits: torch.Tensor,
    ref_logits: torch.Tensor,
    labels: torch.Tensor,
    kl_weight: float = 0.05,
) -> tuple[torch.Tensor, float, float]:
    """Direct transcription of zhuchichi56/ASFT verl/verl/trainer/fsdp_sft_trainer.py:528-548."""
    shift_logits = logits[:, :-1, :].contiguous().view(-1, logits.size(-1))
    shift_ref = ref_logits[:, :-1, :].contiguous().view(-1, ref_logits.size(-1))
    shift_labels = labels[:, 1:].contiguous().view(-1)
    valid_mask = shift_labels != -100

    loss_fct = torch.nn.CrossEntropyLoss(reduction="none", ignore_index=-100)
    token_loss = loss_fct(shift_logits.float(), shift_labels)
    student_token_logp = -token_loss
    token_weights = torch.exp(student_token_logp.detach())
    dft_loss = token_loss * token_weights

    kl_div = F.kl_div(
        F.log_softmax(shift_logits.float(), dim=-1),
        F.softmax(shift_ref.detach().float(), dim=-1),
        reduction="none",
    ).sum(dim=-1)

    total = dft_loss + kl_weight * kl_div
    n_valid = valid_mask.sum().clamp(min=1)
    loss = total[valid_mask].sum() / n_valid
    return loss, float((dft_loss[valid_mask].sum() / n_valid).item()), float((kl_div[valid_mask].sum() / n_valid).item())


def _perturb_model(model: torch.nn.Module, scale: float = 0.05) -> None:
    """Apply a deterministic small perturbation so student != ref (kl_div > 0)."""
    gen = torch.Generator().manual_seed(1234)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(torch.randn(p.shape, generator=gen, dtype=p.dtype) * scale)


# ---------------------------------------------------------------------------
# 1. Exact Loss & Gradient Parity Against Official zhuchichi56/ASFT Oracle
# ---------------------------------------------------------------------------


def test_compute_asft_loss_matches_official_oracle_and_edge_cases() -> None:
    torch.manual_seed(0)
    stu_logits = torch.randn(2, 6, 32, dtype=torch.float32, requires_grad=True)
    ref_logits = torch.randn(2, 6, 32, dtype=torch.float32, requires_grad=True)
    # Prompt (-100) + supervised target + right-padding (-100)
    labels = torch.tensor(
        [
            [-100, -100, 3, 5, 7, -100],
            [-100, -100, -100, 2, 4, 9],
        ],
        dtype=torch.long,
    )

    # 1) Exact loss & gradient parity with official zhuchichi56/ASFT oracle (lambda=0.05)
    loss_got, met = compute_asft_loss(stu_logits, ref_logits, labels, kl_weight=0.05)
    loss_got.backward()
    grad_got = stu_logits.grad.clone()
    assert ref_logits.grad is None  # reference logits strictly detached

    stu_oracle = stu_logits.detach().clone().requires_grad_(True)
    loss_ref, dft_ref, kl_ref = _official_asft_oracle(stu_oracle, ref_logits.detach(), labels, kl_weight=0.05)
    loss_ref.backward()

    assert loss_got.item() == pytest.approx(loss_ref.item(), rel=1e-6, abs=1e-6)
    assert met["dft_loss"] == pytest.approx(dft_ref, rel=1e-6, abs=1e-6)
    assert met["kl_div"] == pytest.approx(kl_ref, rel=1e-5, abs=1e-6)
    assert met["kl_div"] > 0.0
    assert torch.allclose(grad_got, stu_oracle.grad, atol=1e-6, rtol=1e-5)

    # Masked prompt/pad positions must receive exact zero gradient
    assert torch.equal(grad_got[0, 0, :], torch.zeros(32))
    assert torch.equal(grad_got[0, 4, :], torch.zeros(32))  # predicts pad at pos 5
    assert torch.equal(grad_got[0, 5, :], torch.zeros(32))  # unshifted last token

    # 2) kl_weight=0.0 reduces identically to mode='dft'
    stu_z1 = stu_logits.detach().clone().requires_grad_(True)
    stu_z2 = stu_logits.detach().clone().requires_grad_(True)
    loss_asft0, _ = compute_asft_loss(stu_z1, ref_logits.detach(), labels, kl_weight=0.0)
    loss_dft, _ = compute_weighted_sft_loss(stu_z2, labels, q0_probs=None, mode="dft")
    loss_asft0.backward()
    loss_dft.backward()
    assert loss_asft0.item() == pytest.approx(loss_dft.item(), rel=1e-6, abs=1e-6)
    assert torch.allclose(stu_z1.grad, stu_z2.grad, atol=1e-6, rtol=1e-5)

    # 3) Identical student and reference logits -> exact kl_div == 0.0
    stu_eq = ref_logits.detach().clone().requires_grad_(True)
    _, met_eq = compute_asft_loss(stu_eq, ref_logits.detach(), labels, kl_weight=0.05)
    assert met_eq["kl_div"] == 0.0

    # 4) All-masked batch (-100) + L==1 + NaN in masked logits returns float32 0.0 with valid grad_fn
    stu_empty = stu_logits.detach().to(torch.bfloat16).clone().requires_grad_(True)
    with torch.no_grad():
        stu_empty[0, 0, 0] = float("nan")
    all_masked = torch.full_like(labels, -100)
    loss_empty, met_empty = compute_asft_loss(
        stu_empty, ref_logits.detach().to(torch.bfloat16), all_masked, kl_weight=0.05
    )
    loss_empty.backward()
    assert loss_empty.dtype == torch.float32
    assert loss_empty.item() == 0.0
    assert met_empty["kl_div"] == 0.0
    assert torch.equal(stu_empty.grad, torch.zeros_like(stu_empty))

    # L == 1 (T = 1 -> zero shifted positions) handled cleanly
    l1_stu = torch.randn(2, 1, 8, dtype=torch.bfloat16, requires_grad=True)
    l1_ref = torch.randn(2, 1, 8, dtype=torch.bfloat16)
    l1_lbl = torch.tensor([[-100], [-100]], dtype=torch.long)
    loss_l1, _ = compute_asft_loss(l1_stu, l1_ref, l1_lbl, kl_weight=0.05)
    assert loss_l1.dtype == torch.float32 and loss_l1.item() == 0.0

    # kl_weight == 0.0 with extreme logits (kl_div == inf) must NOT produce 0.0 * inf = NaN!
    ext_stu = torch.tensor([[[0.0, 0.0, 0.0, 0.0], [-3e38, 3e38, 0.0, 0.0]]], requires_grad=True)
    ext_ref = torch.zeros_like(ext_stu)
    ext_lbl = torch.tensor([[-100, 1]], dtype=torch.long)
    loss_ext0, _ = compute_asft_loss(ext_stu, ext_ref, ext_lbl, kl_weight=0.0)
    loss_ext0.backward()
    assert math.isfinite(loss_ext0.item())
    assert torch.isfinite(ext_stu.grad).all()

    # Empty n_tok==0 & out-of-range target in compute_asft_token_losses
    empty_tok_loss, _ = compute_asft_token_losses(
        torch.empty((0, 8), dtype=torch.bfloat16, requires_grad=True),
        torch.empty((0, 8), dtype=torch.bfloat16),
        torch.empty((0,), dtype=torch.long),
    )
    assert empty_tok_loss.dtype == torch.float32 and empty_tok_loss.shape == (0,)
    with pytest.raises(ValueError, match="out of vocab range"):
        compute_asft_token_losses(torch.zeros(1, 4), torch.zeros(1, 4), torch.tensor([4]))

    # 5) Invalid kl_weight and non-finite logits rejected
    for bad_w in (-0.01, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="kl_weight"):
            compute_asft_loss(stu_logits.detach(), ref_logits.detach(), labels, kl_weight=bad_w)  # type: ignore[arg-type]

    bad_stu = stu_logits.detach().clone()
    bad_stu[0, 1, 0] = float("nan")
    with pytest.raises(ValueError, match="Non-finite"):
        compute_asft_loss(bad_stu, ref_logits.detach(), labels, kl_weight=0.05)

    bad_ref = ref_logits.detach().clone()
    bad_ref[1, 3, 2] = float("inf")
    with pytest.raises(ValueError, match="Non-finite"):
        compute_asft_loss(stu_logits.detach(), bad_ref, labels, kl_weight=0.05)


# ---------------------------------------------------------------------------
# 2. 4-Family Chunked Backward vs. Full Unchunked Oracle (All Param Grads)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("model_factory", "grad_ckpt", "dtype"),
    [
        (_make_tiny_qwen3, False, torch.float32),
        (_make_tiny_qwen3, True, torch.bfloat16),
        (_make_tiny_llama, True, torch.float32),
        (lambda: _make_tiny_gemma3_causal(softcap=2.0), True, torch.float32),
        (lambda: _make_tiny_gemma3_vlm(softcap=2.0, tie_word_embeddings=True), True, torch.bfloat16),
    ],
)
def test_chunked_asft_backward_matches_unchunked_oracle_across_families(
    model_factory: Any, grad_ckpt: bool, dtype: torch.dtype
) -> None:
    ref_model = model_factory().to(dtype=dtype)
    ref_model.eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    ref_before = {k: v.detach().clone() for k, v in ref_model.named_parameters()}

    model_chunk = copy.deepcopy(ref_model)
    for p in model_chunk.parameters():
        p.requires_grad_(True)
    _perturb_model(model_chunk, scale=0.08)

    model_oracle = copy.deepcopy(model_chunk)
    model_chunk.train()
    model_oracle.train()
    if grad_ckpt:
        model_chunk.config.use_cache = False
        model_chunk.gradient_checkpointing_enable()

    batch = collate_cached_batch(
        [
            {
                "prompt_zs_ids": torch.tensor([1, 5, 9], dtype=torch.long),
                "target_ids": torch.tensor([12, 15, 20, 21, 2], dtype=torch.long),
            },
            {
                "prompt_zs_ids": torch.tensor([1, 7, 11, 13], dtype=torch.long),
                "target_ids": torch.tensor([18, 22, 2], dtype=torch.long),
            },
        ],
        pad_token_id=0,
    )
    input_ids = batch["input_ids"]
    attention_mask = batch["attention_mask"]
    labels = batch["labels"]
    assert input_ids is not None and attention_mask is not None and labels is not None
    n_valid = int((labels[:, 1:] != -100).sum().item())
    assert n_valid == 8

    # Chunked path (chunk_tokens=3 forces 3 uneven chunks: 3 + 3 + 2)
    loss_chunk_t, met_chunk = _compute_and_backward_asft_microbatch(
        model=model_chunk,
        ref_model=ref_model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        labels=labels,
        step_total_tokens=n_valid,
        kl_weight=0.05,
        chunk_tokens=3,
        device=torch.device("cpu"),
        ref_device=torch.device("cpu"),
    )

    # Full unchunked official oracle path
    stu_out = model_oracle(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    with torch.no_grad():
        ref_out = ref_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    # Verify Gemma3 causal softcap actually saturated logits in this test!
    cap = getattr(getattr(model_oracle, "config", None), "final_logit_softcapping", None)
    if cap is not None:
        assert stu_out.logits.abs().max().item() <= float(cap) + 1e-4
        assert stu_out.logits.abs().max().item() > 0.5 * float(cap)

    loss_oracle, dft_oracle, kl_oracle = _official_asft_oracle(
        stu_out.logits, ref_out.logits, labels, kl_weight=0.05
    )
    loss_oracle.backward()

    loss_tol = 1e-3 if dtype == torch.bfloat16 else 1e-5
    grad_atol = 2e-2 if dtype == torch.bfloat16 else 1e-5
    grad_rtol = 2e-2 if dtype == torch.bfloat16 else 1e-4
    assert loss_chunk_t.item() == pytest.approx(loss_oracle.item(), rel=loss_tol, abs=loss_tol)
    assert met_chunk["dft_loss"] == pytest.approx(dft_oracle, rel=loss_tol, abs=loss_tol)
    assert met_chunk["kl_div"] == pytest.approx(kl_oracle, rel=loss_tol, abs=loss_tol)

    # Every single trainable parameter gradient (including tied embed_tokens/lm_head!) must match!
    for (name_c, p_c), (name_o, p_o) in zip(
        model_chunk.named_parameters(), model_oracle.named_parameters()
    ):
        assert name_c == name_o
        if p_o.grad is None:
            assert p_c.grad is None, f"Unexpected grad on {name_c}"
        else:
            assert p_c.grad is not None, f"Missing grad on {name_c}"
            assert torch.allclose(p_c.grad.float(), p_o.grad.float(), atol=grad_atol, rtol=grad_rtol), (
                f"Grad mismatch on {name_c}: max_abs={(p_c.grad.float() - p_o.grad.float()).abs().max().item()}"
            )

    # Reference model must have zero grads and untouched weights.
    for name_r, p_r in ref_model.named_parameters():
        assert p_r.grad is None
        assert torch.equal(p_r.detach(), ref_before[name_r])


# ---------------------------------------------------------------------------
# 3. Guard #2: Verify Full-Sequence lm_head Is Genuinely Bypassed on Large V
# ---------------------------------------------------------------------------


def test_asft_bypasses_full_sequence_lm_head_on_large_vocab() -> None:
    # Large vocab (V=32,768) synthetic Qwen3 with B=2, L=48 -> 96 seq tokens, 20 valid target tokens.
    # Full-sequence lm_head would receive [2, 48, 16] (96 tokens); chunked path must ONLY pass <= 6 tokens.
    cfg = Qwen3Config(
        vocab_size=32_768,
        hidden_size=16,
        intermediate_size=32,
        num_hidden_layers=1,
        num_attention_heads=2,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=64,
        tie_word_embeddings=False,
    )
    torch.manual_seed(21)
    ref_model = Qwen3ForCausalLM(cfg).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)
    model = copy.deepcopy(ref_model).train()
    for p in model.parameters():
        p.requires_grad_(True)

    stu_lm_calls: list[tuple[int, ...]] = []
    ref_lm_calls: list[tuple[int, ...]] = []

    def _forbid_full_forward(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Full CausalLM.forward() must NOT be called in split ASFT path!")

    model.forward = _forbid_full_forward  # type: ignore[method-assign]
    ref_model.forward = _forbid_full_forward  # type: ignore[method-assign]

    orig_stu_lm = model.lm_head.forward
    orig_ref_lm = ref_model.lm_head.forward

    def _spy_stu_lm(x: torch.Tensor) -> torch.Tensor:
        stu_lm_calls.append(tuple(x.shape))
        return orig_stu_lm(x)

    def _spy_ref_lm(x: torch.Tensor) -> torch.Tensor:
        ref_lm_calls.append(tuple(x.shape))
        return orig_ref_lm(x)

    model.lm_head.forward = _spy_stu_lm  # type: ignore[method-assign]
    ref_model.lm_head.forward = _spy_ref_lm  # type: ignore[method-assign]

    batch = collate_cached_batch(
        [
            {
                "prompt_zs_ids": torch.arange(1, 39, dtype=torch.long),  # 38 prompt tokens
                "target_ids": torch.arange(100, 110, dtype=torch.long),  # 10 target tokens
            },
            {
                "prompt_zs_ids": torch.arange(1, 35, dtype=torch.long),  # 34 prompt tokens
                "target_ids": torch.arange(200, 210, dtype=torch.long),  # 10 target tokens
            },
        ],
        pad_token_id=0,
    )
    assert batch["input_ids"] is not None and batch["attention_mask"] is not None and batch["labels"] is not None
    _compute_and_backward_asft_microbatch(
        model=model,
        ref_model=ref_model,
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        step_total_tokens=20,
        kl_weight=0.05,
        chunk_tokens=6,
        device=torch.device("cpu"),
        ref_device=torch.device("cpu"),
    )

    # 20 valid tokens with chunk_tokens=6 -> exact chunks [6, 6, 6, 2] (never 96!)
    assert stu_lm_calls == [(6, 16), (6, 16), (6, 16), (2, 16)]
    assert ref_lm_calls == [(6, 16), (6, 16), (6, 16), (2, 16)]
    assert model.lm_head.weight.grad is not None and torch.isfinite(model.lm_head.weight.grad).all()


# ---------------------------------------------------------------------------
# 4. Guard #3: Multi-Microbatch Unequal-Length Global Denominator Parity
# ---------------------------------------------------------------------------


def test_asft_unequal_microbatch_grad_accum_matches_global_batch_oracle() -> None:
    ref_model = _make_tiny_qwen3(vocab_size=64, seed=31).eval()
    for p in ref_model.parameters():
        p.requires_grad_(False)

    model_accum = copy.deepcopy(ref_model).train()
    for p in model_accum.parameters():
        p.requires_grad_(True)
    _perturb_model(model_accum, scale=0.06)
    model_global = copy.deepcopy(model_accum).train()

    # 4 records with strongly unequal target lengths: 2 + 11 = 13 in mb0, 3 + 9 = 12 in mb1 -> N=25
    records = [
        {
            "prompt_zs_ids": torch.tensor([1, 4, 5], dtype=torch.long),
            "target_ids": torch.tensor([10, 2], dtype=torch.long),
        },
        {
            "prompt_zs_ids": torch.tensor([1, 6], dtype=torch.long),
            "target_ids": torch.tensor([11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 2], dtype=torch.long),
        },
        {
            "prompt_zs_ids": torch.tensor([1, 7, 8, 9], dtype=torch.long),
            "target_ids": torch.tensor([21, 22, 2], dtype=torch.long),
        },
        {
            "prompt_zs_ids": torch.tensor([1, 3], dtype=torch.long),
            "target_ids": torch.tensor([23, 24, 25, 26, 27, 28, 29, 30, 2], dtype=torch.long),
        },
    ]

    # Global-batch oracle (single batch of all 4 records)
    gb = collate_cached_batch(records, pad_token_id=0)
    assert gb["input_ids"] is not None and gb["attention_mask"] is not None and gb["labels"] is not None
    step_total_tokens = int((gb["labels"][:, 1:] != -100).sum().item())
    assert step_total_tokens == 25

    out_g = model_global(input_ids=gb["input_ids"], attention_mask=gb["attention_mask"], use_cache=False)
    with torch.no_grad():
        ref_g = ref_model(input_ids=gb["input_ids"], attention_mask=gb["attention_mask"], use_cache=False)
    loss_g, dft_g, kl_g = _official_asft_oracle(out_g.logits, ref_g.logits, gb["labels"], kl_weight=0.05)
    loss_g.backward()

    # Accumulated 2 microbatches of size 2 with chunk_tokens=4 (unequal token counts: 13 vs 12)
    agg_loss = 0.0
    agg_dft = 0.0
    agg_kl = 0.0
    for sl in (records[:2], records[2:]):
        mb = collate_cached_batch(sl, pad_token_id=0)
        assert mb["input_ids"] is not None and mb["attention_mask"] is not None and mb["labels"] is not None
        mb_tok = int((mb["labels"][:, 1:] != -100).sum().item())
        w = float(mb_tok) / float(step_total_tokens)
        loss_mb_t, met_mb = _compute_and_backward_asft_microbatch(
            model=model_accum,
            ref_model=ref_model,
            input_ids=mb["input_ids"],
            attention_mask=mb["attention_mask"],
            labels=mb["labels"],
            step_total_tokens=step_total_tokens,
            kl_weight=0.05,
            chunk_tokens=4,
            device=torch.device("cpu"),
            ref_device=torch.device("cpu"),
        )
        agg_loss += float(loss_mb_t.item())
        agg_dft += met_mb["dft_loss"] * w
        agg_kl += met_mb["kl_div"] * w

    assert agg_loss == pytest.approx(loss_g.item(), rel=1e-5, abs=1e-5)
    assert agg_dft == pytest.approx(dft_g, rel=1e-5, abs=1e-5)
    assert agg_kl == pytest.approx(kl_g, rel=1e-5, abs=1e-5)

    for (n_a, p_a), (n_g, p_g) in zip(model_accum.named_parameters(), model_global.named_parameters()):
        assert n_a == n_g
        assert p_a.grad is not None and p_g.grad is not None
        assert torch.allclose(p_a.grad, p_g.grad, atol=1e-5, rtol=1e-4), (
            f"Grad-accum mismatch on {n_a}: max_abs={(p_a.grad - p_g.grad).abs().max().item()}"
        )


# ---------------------------------------------------------------------------
# 5. Guard #4: Ref-Device Resolution & Fallback Non-Split Model Parity
# ---------------------------------------------------------------------------


def test_resolve_ref_device_and_fallback_non_split_model(monkeypatch: pytest.MonkeyPatch) -> None:
    # Auto ref_device resolution & CUDA device canonicalization (cuda == cuda:0)
    assert _resolve_ref_device("auto", torch.device("cpu")) == torch.device("cpu")
    assert _resolve_ref_device(None, torch.device("cpu")) == torch.device("cpu")
    assert _resolve_ref_device("cpu", torch.device("cuda:0")) == torch.device("cpu")
    with pytest.raises(ValueError, match="Invalid --ref_device"):
        _resolve_ref_device("bogus_device_xyz", torch.device("cpu"))

    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "current_device", lambda: 0)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: 1)
    assert _resolve_ref_device("auto", torch.device("cuda")) == torch.device("cuda:0")
    assert _resolve_ref_device("cuda:0", torch.device("cuda")) == torch.device("cuda:0")
    with pytest.raises(ValueError, match="out of range"):
        _resolve_ref_device("cuda:3", torch.device("cuda:0"))

    monkeypatch.setattr(torch.cuda, "device_count", lambda: 2)
    assert _resolve_ref_device("auto", torch.device("cuda")) == torch.device("cuda:1")
    assert _resolve_ref_device("auto", torch.device("cuda:1")) == torch.device("cuda:0")

    # Exercise the ref_device != device cross-device chunk-transfer branch on CPU via sentinel device
    class _FakeCrossDev:
        def __init__(self, inner: torch.device) -> None:
            self._inner = inner

        def __eq__(self, other: object) -> bool:
            return False

    q_ref = _make_tiny_qwen3(vocab_size=32, seed=43).eval()
    for p in q_ref.parameters():
        p.requires_grad_(False)
    q_stu = copy.deepcopy(q_ref).train()
    for p in q_stu.parameters():
        p.requires_grad_(True)
    x_batch = collate_cached_batch(
        [{"prompt_zs_ids": torch.tensor([1, 2]), "target_ids": torch.tensor([3, 4, 5, 6, 7])}],
        pad_token_id=0,
    )
    transfer_shapes: list[tuple[int, ...]] = []
    orig_to = torch.Tensor.to

    def _spy_to(self: torch.Tensor, *args: Any, **kwargs: Any) -> torch.Tensor:
        if args and isinstance(args[0], _FakeCrossDev):
            args = (args[0]._inner, *args[1:])
        elif kwargs.get("device") is not None and isinstance(kwargs["device"], _FakeCrossDev):
            kwargs = {**kwargs, "device": kwargs["device"]._inner}
        if self.ndim == 2 and self.shape[1] == 32 and kwargs.get("non_blocking"):
            transfer_shapes.append(tuple(self.shape))
        return orig_to(self, *args, **kwargs)

    monkeypatch.setattr(train_mod, "_canonicalize_device", lambda d: d)
    monkeypatch.setattr(torch.Tensor, "to", _spy_to)
    assert x_batch["input_ids"] is not None and x_batch["attention_mask"] is not None and x_batch["labels"] is not None
    _compute_and_backward_asft_microbatch(
        model=q_stu,
        ref_model=q_ref,
        input_ids=x_batch["input_ids"],
        attention_mask=x_batch["attention_mask"],
        labels=x_batch["labels"],
        step_total_tokens=5,
        kl_weight=0.05,
        chunk_tokens=2,
        device=torch.device("cpu"),
        ref_device=_FakeCrossDev(torch.device("cpu")),  # type: ignore[arg-type]
    )
    monkeypatch.undo()
    # 5 valid tokens transferred strictly in chunk-sized [2, 32], [2, 32], [1, 32] slices!
    assert transfer_shapes == [(2, 32), (2, 32), (1, 32)]

    # Non-split custom model exercises fallback path cleanly and matches oracle
    class _DirectLogitsModel(torch.nn.Module):
        def __init__(self, vocab: int = 32) -> None:
            super().__init__()
            torch.manual_seed(41)
            self.emb = torch.nn.Embedding(vocab, 16)
            self.proj = torch.nn.Linear(16, vocab)

        def forward(
            self, input_ids: torch.Tensor, attention_mask: torch.Tensor | None = None, use_cache: bool = False
        ) -> SimpleNamespace:
            return SimpleNamespace(logits=self.proj(self.emb(input_ids)))

    ref_fb = _DirectLogitsModel().eval()
    for p in ref_fb.parameters():
        p.requires_grad_(False)
    assert not _supports_backbone_lm_head_split(ref_fb)

    stu_fb = copy.deepcopy(ref_fb).train()
    for p in stu_fb.parameters():
        p.requires_grad_(True)
    _perturb_model(stu_fb, scale=0.1)
    stu_oracle = copy.deepcopy(stu_fb).train()

    batch = collate_cached_batch(
        [
            {"prompt_zs_ids": torch.tensor([1, 2]), "target_ids": torch.tensor([3, 4, 5])},
        ],
        pad_token_id=0,
    )
    assert batch["input_ids"] is not None and batch["attention_mask"] is not None and batch["labels"] is not None
    loss_fb, _ = _compute_and_backward_asft_microbatch(
        model=stu_fb,
        ref_model=ref_fb,
        input_ids=batch["input_ids"],
        attention_mask=batch["attention_mask"],
        labels=batch["labels"],
        step_total_tokens=3,
        kl_weight=0.05,
        chunk_tokens=2,
        device=torch.device("cpu"),
        ref_device=torch.device("cpu"),
    )
    loss_o, _, _ = _official_asft_oracle(
        stu_oracle(batch["input_ids"]).logits,
        ref_fb(batch["input_ids"]).logits,
        batch["labels"],
        kl_weight=0.05,
    )
    loss_o.backward()
    assert loss_fb.item() == pytest.approx(loss_o.item(), rel=1e-6, abs=1e-6)
    for (_, p_a), (_, p_o) in zip(stu_fb.named_parameters(), stu_oracle.named_parameters()):
        assert p_a.grad is not None and p_o.grad is not None
        assert torch.allclose(p_a.grad, p_o.grad, atol=1e-6, rtol=1e-5)


# ---------------------------------------------------------------------------
# 6. End-to-End train_loop & train.main() Smoke, Defaults, Guards & Summary
# ---------------------------------------------------------------------------


def test_end_to_end_asft_train_loop_main_defaults_and_guards(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    # Default --asft_kl_weight must be 0.05 (ICLR 2026 camera-ready NuminaMath-CoT value)
    parsed = train_mod.parse_args(
        ["--cache_path", "dummy.pt", "--mode", "asft", "--output_dir", str(tmp_path / "out")]
    )
    assert parsed.asft_kl_weight == pytest.approx(0.05)
    assert parsed.asft_chunk_tokens == 256
    assert parsed.ref_device == "auto"

    ref_model = _make_tiny_qwen3(vocab_size=64, seed=51)
    model = copy.deepcopy(ref_model)
    ref_before = {k: v.detach().clone() for k, v in ref_model.named_parameters()}
    records = [
        {
            "prompt_zs_ids": torch.tensor([1, 4 + i, 5 + i], dtype=torch.long),
            "target_ids": torch.tensor([10 + i, 12 + i, 14 + i, 2], dtype=torch.long),
            "q0_probs": torch.full((4,), 0.75, dtype=torch.float32),
        }
        for i in range(6)
    ]
    # Also include an empty-target record to verify empty-target microbatch skipping inside ASFT
    records_with_empty = [
        {
            "prompt_zs_ids": torch.tensor([1, 4, 5], dtype=torch.long),
            "target_ids": torch.empty((0,), dtype=torch.long),
            "q0_probs": torch.empty((0,), dtype=torch.float32),
        },
        *records[:3],
    ]

    # Validation guards
    with pytest.raises(ValueError, match="ref_model"):
        train_loop(
            model=model,
            records=records,
            pad_token_id=0,
            mode="asft",
            output_dir=tmp_path / "no_ref",
            global_batch_size=2,
            micro_batch_size=1,
            max_steps=1,
            gradient_checkpointing=False,
            save_final=False,
        )
    with pytest.raises(ValueError, match="separate frozen copy"):
        train_loop(
            model=model,
            records=records,
            pad_token_id=0,
            mode="asft",
            ref_model=model,
            output_dir=tmp_path / "alias_ref",
            global_batch_size=2,
            micro_batch_size=1,
            max_steps=1,
            gradient_checkpointing=False,
            save_final=False,
        )
    with pytest.raises(ValueError, match="asft_kl_weight"):
        train_loop(
            model=model,
            records=records,
            pad_token_id=0,
            mode="asft",
            ref_model=ref_model,
            asft_kl_weight=-0.1,
            output_dir=tmp_path / "neg_kl",
            global_batch_size=2,
            micro_batch_size=1,
            max_steps=1,
            gradient_checkpointing=False,
            save_final=False,
        )

    # Full 2-step smoke test: step 1 has kl_div == 0.0 (init == ref), step 2 has kl_div > 0.0!
    out_dir = tmp_path / "asft_smoke"
    rows = train_loop(
        model=model,
        records=records,
        pad_token_id=0,
        mode="asft",
        ref_model=ref_model,
        asft_kl_weight=0.05,
        asft_chunk_tokens=3,
        output_dir=out_dir,
        lr=1e-2,
        global_batch_size=2,
        micro_batch_size=1,
        epochs=1,
        max_steps=2,
        log_every=1,
        gradient_checkpointing=False,
        device="cpu",
        save_final=True,
    )
    assert len(rows) == 2
    assert rows[0]["mode"] == "asft"
    assert rows[0]["kl_div"] == pytest.approx(0.0, abs=1e-7)
    assert rows[0]["mean_q0"] == pytest.approx(0.75, abs=1e-6)
    assert rows[1]["kl_div"] > 0.0
    assert math.isfinite(rows[1]["loss"]) and math.isfinite(rows[1]["dft_loss"])
    assert (out_dir / "final" / "config.json").is_file()
    lines = (out_dir / "train_metrics.jsonl").read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 2
    assert json.loads(lines[-1])["kl_div"] > 0.0

    # Empty-target microbatch inside multi-microbatch ASFT step runs cleanly
    rows_empty_mb = train_loop(
        model=copy.deepcopy(ref_model),
        records=records_with_empty,
        pad_token_id=0,
        mode="asft",
        ref_model=ref_model,
        asft_kl_weight=0.05,
        asft_chunk_tokens=2,
        output_dir=tmp_path / "asft_empty_mb",
        global_batch_size=2,
        micro_batch_size=1,
        epochs=1,
        max_steps=1,
        log_every=1,
        gradient_checkpointing=False,
        device="cpu",
        save_final=False,
    )
    assert len(rows_empty_mb) == 1 and math.isfinite(rows_empty_mb[0]["loss"])

    # Frozen reference model weights must never move during training!
    for k, v in ref_model.named_parameters():
        assert v.grad is None
        assert torch.equal(v.detach(), ref_before[k])

    # train.main() fail-fast CLI validation before cache/model loading
    cache_file = tmp_path / "sets_tiny.pt"
    torch.save({"metadata": {"model_id": "org/TinyQwen"}, "records": records}, cache_file)
    with pytest.raises(ValueError, match="asft_kl_weight"):
        train_mod.main(
            ["--cache_path", str(cache_file), "--mode", "asft", "--output_dir", str(tmp_path / "e1"), "--asft_kl_weight", "-0.5"]
        )
    with pytest.raises(ValueError, match="asft_chunk_tokens"):
        train_mod.main(
            ["--cache_path", str(cache_file), "--mode", "asft", "--output_dir", str(tmp_path / "e2"), "--asft_chunk_tokens", "0"]
        )
    with pytest.raises(ValueError, match="ref_device"):
        train_mod.main(
            ["--cache_path", str(cache_file), "--mode", "asft", "--output_dir", str(tmp_path / "e3"), "--ref_device", "bogus_dev"]
        )

    class _DummyTok:
        pad_token_id = 0
        eos_token_id = 2
        all_special_ids = [0, 2]

        def save_pretrained(self, path: Any) -> None:
            pass

    monkeypatch.setattr(train_mod.AutoTokenizer, "from_pretrained", lambda *a, **kw: _DummyTok())
    monkeypatch.setattr(
        train_mod.AutoModelForCausalLM,
        "from_pretrained",
        lambda *a, **kw: _make_tiny_qwen3(vocab_size=64, seed=51),
    )
    main_out = tmp_path / "asft_main"
    train_mod.main(
        [
            "--model_id",
            "org/TinyQwen",
            "--cache_path",
            str(cache_file),
            "--mode",
            "asft",
            "--output_dir",
            str(main_out),
            "--global_batch_size",
            "2",
            "--micro_batch_size",
            "1",
            "--epochs",
            "1",
            "--max_steps",
            "1",
            "--no-gradient_checkpointing",
            "--device",
            "cpu",
            "--dtype",
            "float32",
        ]
    )
    saved_cfg = json.loads((main_out / "train_config.json").read_text(encoding="utf-8"))
    assert saved_cfg["mode"] == "asft"
    assert saved_cfg["asft_kl_weight"] == pytest.approx(0.05)
    assert saved_cfg["resolved_ref_device"] == "cpu"

    # summarize_runs._arm_sort_key & full collect_arm_records / render_comparison_markdown on ASFT arm
    arms = ["set_nll_fs_blind", "asft_kl003", "prift_mass", "asft", "dft"]
    assert sorted(arms, key=summarize_runs._arm_sort_key) == [
        "dft",
        "prift_mass",
        "asft",
        "asft_kl003",
        "set_nll_fs_blind",
    ]
    sum_root = tmp_path / "sum_root"
    asft_arm = sum_root / "asft"
    asft_eval = sum_root / "eval" / "asft"
    asft_arm.mkdir(parents=True)
    asft_eval.mkdir(parents=True)
    (asft_arm / "train_config.json").write_text(
        json.dumps({"mode": "asft", "asft_kl_weight": 0.05}), encoding="utf-8"
    )
    (asft_arm / "train_metrics.jsonl").write_text(
        json.dumps({"step": 10, "mode": "asft", "loss": 0.25, "dft_loss": 0.24, "kl_div": 0.20}) + "\n",
        encoding="utf-8",
    )
    (asft_eval / "summary.json").write_text(
        json.dumps(
            {
                "run_name": "asft",
                "benchmarks": {
                    "math500": {"strict_acc": 0.70, "boxed_valid_rate": 0.96, "n_samples": 1},
                },
            }
        ),
        encoding="utf-8",
    )
    summary = summarize_runs.collect_arm_records(sum_root, benchmarks=("math500",))
    td = summary["arms"][0]["train_diagnostics"]
    assert td["mode"] == "asft"
    assert td["asft_kl_weight"] == pytest.approx(0.05)
    assert td["final_dft_loss"] == pytest.approx(0.24)
    assert td["final_kl_div"] == pytest.approx(0.20)
    md = summarize_runs.render_comparison_markdown(summary)
    assert "| asft |" in md and "70.0% / 96.0%" in md
