"""CPU unit tests for 2-GPU Dr. GRPO / GRPO trainer (scripts/train_grpo.py)."""

from __future__ import annotations

import copy
import json
import math
import os
import secrets
import socket
import tempfile
import threading
import time
from pathlib import Path
from typing import Any, Iterator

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

from scripts.summarize_runs import aggregate_experiment_runs
import scripts.train_grpo as grpo_mod
from scripts.train_grpo import (
    LocalHFRolloutBackend,
    StochasticBF16AdamW,
    VllmSubprocessRolloutBackend,
    _load_stream_into_vllm_model,
    build_grpo_optimizer,
    collate_rollout_microbatch,
    compute_group_advantages,
    compute_grpo_token_loss,
    compute_model_probe_checksum,
    compute_response_logprobs_and_entropy,
    grade_rollout_group,
    grpo_train_loop,
    iter_weights_tcp_client,
    load_grpo_prompts,
    parse_args,
    parse_gpu_split,
    save_grpo_checkpoint,
    stochastic_round_to_bf16,
    stream_weights_tcp_server,
    trim_response_token_ids,
)
import src.data as data_mod


# ---------------------------------------------------------------------------
# Helpers: tiny deterministic models & dummy tokenizer
# ---------------------------------------------------------------------------


class _DummyTokenizer:
    def __init__(self, vocab_size: int = 64, eos_token_id: int = 2, pad_token_id: int = 0) -> None:
        self.vocab_size = vocab_size
        self.eos_token_id = eos_token_id
        self.pad_token_id = pad_token_id

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        base = [1] if add_special_tokens else []
        toks = [((ord(ch) % (self.vocab_size - 4)) + 3) for ch in text[:12]]
        return base + (toks or [3])

    def decode(self, token_ids: list[int], skip_special_tokens: bool = True) -> str:
        ids = [
            int(t)
            for t in token_ids
            if not (skip_special_tokens and int(t) in {self.eos_token_id, self.pad_token_id, 1})
        ]
        val = sum(ids) % 7
        return f"Step by step reasoning. \\boxed{{{val}}}"

    def save_pretrained(self, save_dir: str | Path) -> None:
        Path(save_dir).mkdir(parents=True, exist_ok=True)
        (Path(save_dir) / "tokenizer_config.json").write_text("{}", encoding="utf-8")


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


def _make_tiny_gemma3_causal(vocab_size: int = 64, softcap: float | None = 30.0) -> Gemma3ForCausalLM:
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
        final_logit_softcapping=softcap,
    )
    torch.manual_seed(13)
    return Gemma3ForCausalLM(cfg)


def _make_tiny_gemma3_vlm(
    vocab_size: int = 64,
    softcap: float | None = 30.0,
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
    # Amplify lm_head / embed scale so logits are O(10) and any stray softcapping would diverge visibly.
    with torch.no_grad():
        model.get_output_embeddings().weight.mul_(5.0)
    return model


# ---------------------------------------------------------------------------
# 1. Stochastic BF16 Rounding & AdamW at Production lr=1e-6 (S1 + S3)
# ---------------------------------------------------------------------------


def test_stochastic_round_to_bf16_unbiased_and_special_values() -> None:
    gen = torch.Generator().manual_seed(123)
    for target in (0.02 + 1e-6, -0.02 - 1e-6, 1.0 - 1e-5, -1.0 + 1e-5):
        x = torch.full((200000,), target, dtype=torch.float32)
        rounded = stochastic_round_to_bf16(x, generator=gen)
        assert rounded.dtype == torch.bfloat16
        mean_val = float(rounded.float().mean().item())
        assert mean_val == pytest.approx(target, abs=5e-5)

    # Exact zeros (including -0.0 sign bit), subnormals, bf16_max, and non-finite values preserved
    bf16_max = float(torch.finfo(torch.bfloat16).max)
    low_bit_nan = torch.tensor([0x7F800001], dtype=torch.int32).view(torch.float32).item()
    special = torch.tensor(
        [0.0, -0.0, 1e-42, -1e-42, bf16_max, -bf16_max, float("inf"), float("-inf"), float("nan"), low_bit_nan],
        dtype=torch.float32,
    )
    r_sp = stochastic_round_to_bf16(special, generator=gen)
    assert r_sp[0].item() == 0.0 and math.copysign(1.0, r_sp[0].item()) == 1.0
    assert r_sp[1].item() == 0.0 and math.copysign(1.0, r_sp[1].item()) == -1.0
    assert math.isfinite(r_sp[2].item()) and math.isfinite(r_sp[3].item())
    assert math.isfinite(r_sp[4].item()) and math.isfinite(r_sp[5].item())
    assert math.isinf(r_sp[6].item()) and r_sp[6].item() > 0
    assert math.isinf(r_sp[7].item()) and r_sp[7].item() < 0
    assert math.isnan(r_sp[8].item()) and math.isnan(r_sp[9].item())


def test_stochastic_bf16_adamw_transient_memory_bounded_and_weight_decay() -> None:
    import weakref
    from torch.utils._python_dispatch import TorchDispatchMode

    # Verify chunked BF16 step caps live peak transient memory (eliminating 39E OOM on 8B lm_head)
    n_elems = 200_000
    chunk_elems = 50_000
    p = torch.nn.Parameter(torch.full((n_elems,), 0.5, dtype=torch.bfloat16))
    opt = StochasticBF16AdamW([p], lr=1e-3, weight_decay=0.1, chunk_elems=chunk_elems)

    # Step 1 initializes persistent exp_avg / exp_avg_sq
    p.grad = torch.zeros_like(p)
    opt.step()

    persistent_ptrs = {
        p.untyped_storage().data_ptr(),
        opt.state[p]["exp_avg"].untyped_storage().data_ptr(),
        opt.state[p]["exp_avg_sq"].untyped_storage().data_ptr(),
    }

    # Step 2 measures true peak live transient bytes via weakref.finalize on storage release
    live_bytes = 0
    peak_bytes = 0
    live_ptrs: dict[int, int] = {}

    def _on_free(ptr: int, nbytes: int) -> None:
        nonlocal live_bytes
        if live_ptrs.pop(ptr, None) is not None:
            live_bytes -= nbytes

    class _MemProfiler(TorchDispatchMode):
        def __torch_dispatch__(self, func: Any, types: Any, args: Any = (), kwargs: Any = None) -> Any:
            nonlocal live_bytes, peak_bytes
            out = func(*args, **(kwargs or {}))
            for obj in (out if isinstance(out, (tuple, list)) else (out,)):
                if isinstance(obj, torch.Tensor):
                    st = obj.untyped_storage()
                    ptr = st.data_ptr()
                    if ptr not in persistent_ptrs and ptr not in live_ptrs and st.nbytes() > 0:
                        nb = st.nbytes()
                        live_ptrs[ptr] = nb
                        live_bytes += nb
                        peak_bytes = max(peak_bytes, live_bytes)
                        weakref.finalize(obj, _on_free, ptr, nb)
            return out

    p.grad = torch.full_like(p, 0.01)
    persistent_ptrs.add(p.grad.untyped_storage().data_ptr())
    with _MemProfiler():
        opt.step()

    # Exact peak live transient is ~19 * chunk_elems (~0.6 GiB at default 32M chunks, << 39 * n_elems = 7.8 MB)
    assert peak_bytes <= 20 * chunk_elems
    assert peak_bytes < 6 * n_elems
    assert float(opt.state[p]["exp_avg_sq"].min().item()) >= 0.0
    assert float(p.float().mean().item()) < 0.5


def test_stochastic_bf16_adamw_updates_bf16_weights_at_lr_1e6() -> None:
    torch.manual_seed(0)
    w_lin = torch.nn.Parameter(torch.full((2048,), 0.02, dtype=torch.bfloat16))
    w_norm = torch.nn.Parameter(torch.ones((2048,), dtype=torch.bfloat16))
    init_lin = w_lin.detach().clone()
    init_norm = w_norm.detach().clone()

    opt = StochasticBF16AdamW([w_lin, w_norm], lr=1e-6, weight_decay=0.0)
    for _ in range(200):
        opt.zero_grad(set_to_none=True)
        w_lin.grad = torch.ones_like(w_lin)
        w_norm.grad = torch.ones_like(w_norm)
        opt.step()

    lin_changed_frac = float((w_lin != init_lin).float().mean().item())
    norm_changed_count = int((w_norm != init_norm).sum().item())
    # Naive bf16 AdamW changes 0.0% of w_lin and 0 of w_norm; stochastic rounding tracks -200*1e-6 unbiasedly.
    assert lin_changed_frac > 0.70
    assert norm_changed_count > 10
    assert float((w_lin.float() - init_lin.float()).mean().item()) == pytest.approx(-2e-4, abs=3e-5)
    assert float((w_norm.float() - init_norm.float()).mean().item()) == pytest.approx(-2e-4, abs=1.5e-4)


def test_grpo_train_loop_bf16_moves_weights_at_default_lr_1e6(tmp_path: Path) -> None:
    model = _make_tiny_qwen3(vocab_size=64).to(dtype=torch.bfloat16)
    rollout_model = copy.deepcopy(model)
    tokenizer = _DummyTokenizer(vocab_size=64, eos_token_id=2, pad_token_id=0)
    backend = LocalHFRolloutBackend(rollout_model, tokenizer, device="cpu")
    prompts = [
        {"question": "q0", "prompt_text": "Problem:\nCompute 1+1.\nSolution:\n", "gold": "2"},
        {"question": "q1", "prompt_text": "Problem:\nCompute 2+2.\nSolution:\n", "gold": "4"},
    ]

    def _mixed_reward(decoded_grp: list[str], item: dict[str, Any]) -> tuple[list[float], list[bool], list[bool]]:
        flags = [(i % 2 == 0) for i in range(len(decoded_grp))]
        return [1.0 if ok else 0.0 for ok in flags], flags, [True] * len(flags)

    init_snap = {n: p.detach().clone() for n, p in model.named_parameters()}
    rows = grpo_train_loop(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        rollout_backend=backend,
        output_dir=tmp_path,
        num_generations=4,
        prompts_per_step=2,
        max_steps=8,
        ppo_epochs=1,
        micro_batch_size=2,
        max_new_tokens=6,
        lr=1e-6,
        warmup_ratio=0.05,
        seed=42,
        save_every=0,
        save_final=False,
        device="cpu",
        reward_fn=_mixed_reward,
    )
    assert len(rows) == 8
    changed_elems = sum(int((p != init_snap[n]).sum().item()) for n, p in model.named_parameters())
    assert changed_elems > 100


# ---------------------------------------------------------------------------
# 2. Dr. GRPO / GRPO Advantages & Clipped Loss Math (incl. M5 NaN guard)
# ---------------------------------------------------------------------------


def test_compute_group_advantages_dr_grpo_and_std() -> None:
    rewards = [
        1.0, 0.0, 0.0, 0.0,
        0.0, 0.0, 0.0, 0.0,
        1.0, 1.0, 1.0, 1.0,
    ]
    adv_none = compute_group_advantages(rewards, group_size=4, adv_norm="none")
    assert adv_none[:4] == pytest.approx([0.75, -0.25, -0.25, -0.25], abs=1e-12)
    assert adv_none[4:8] == [0.0, 0.0, 0.0, 0.0]
    assert adv_none[8:12] == [0.0, 0.0, 0.0, 0.0]

    adv_std = compute_group_advantages(rewards, group_size=4, adv_norm="std", eps=1e-8)
    expected_std = math.sqrt((0.75**2 + 3 * 0.25**2) / 4.0)
    assert adv_std[0] == pytest.approx(0.75 / (expected_std + 1e-8), rel=1e-9)
    assert adv_std[1] == pytest.approx(-0.25 / (expected_std + 1e-8), rel=1e-9)
    assert adv_std[4:12] == [0.0] * 8

    with pytest.raises(ValueError, match="divisible"):
        compute_group_advantages([1.0, 0.0, 1.0], group_size=2)
    with pytest.raises(ValueError, match="Non-finite"):
        compute_group_advantages([1.0, float("nan")], group_size=2)


def test_compute_grpo_token_loss_exact_grad_at_on_policy_ratio_one() -> None:
    new_logp = torch.tensor(
        [[-1.2, -0.5, -2.0, -0.3], [-0.8, -1.1, -0.4, -0.9]],
        dtype=torch.float32,
        requires_grad=True,
    )
    old_logp = new_logp.detach().clone()
    adv = torch.tensor([0.75, -0.25], dtype=torch.float32)
    mask = torch.tensor([[False, True, True, False], [True, True, False, False]])
    denom = 32.0

    loss, stats = compute_grpo_token_loss(
        new_logp=new_logp,
        old_logp=old_logp,
        advantages=adv,
        resp_mask=mask,
        clip_eps_low=0.2,
        clip_eps_high=0.2,
        loss_norm_denom=denom,
    )
    loss.backward()

    assert stats["clip_count"] == 0.0
    assert stats["approx_kl_sum"] == pytest.approx(0.0, abs=1e-12)
    assert stats["resp_tokens"] == 4.0

    expected_grad = torch.tensor(
        [
            [0.0, -0.75 / denom, -0.75 / denom, 0.0],
            [0.25 / denom, 0.25 / denom, 0.0, 0.0],
        ],
        dtype=torch.float32,
    )
    assert torch.allclose(new_logp.grad, expected_grad, atol=1e-6)


def test_compute_grpo_token_loss_asymmetric_clipping_stops_grad() -> None:
    old_logp = torch.zeros((2, 2), dtype=torch.float32)
    new_logp = torch.tensor([[0.4, 0.22], [-0.4, 0.4]], dtype=torch.float32, requires_grad=True)
    adv = torch.tensor([1.0, -1.0], dtype=torch.float32)
    mask = torch.ones((2, 2), dtype=torch.bool)

    loss, stats = compute_grpo_token_loss(
        new_logp=new_logp,
        old_logp=old_logp,
        advantages=adv,
        resp_mask=mask,
        clip_eps_low=0.2,
        clip_eps_high=0.28,
        loss_norm_denom=4.0,
    )
    loss.backward()

    assert stats["clip_count"] == 2.0
    assert new_logp.grad[0, 0].item() == pytest.approx(0.0, abs=1e-7)
    assert new_logp.grad[0, 1].item() == pytest.approx(-math.exp(0.22) / 4.0, rel=1e-5)
    assert new_logp.grad[1, 0].item() == pytest.approx(0.0, abs=1e-7)
    assert new_logp.grad[1, 1].item() == pytest.approx(math.exp(0.4) / 4.0, rel=1e-5)


def test_compute_grpo_token_loss_k3_kl_and_masked_inf_nan_safety() -> None:
    old_logp = torch.tensor([[-1.0, -2.0, float("nan")]], dtype=torch.float32)
    ref_logp = torch.tensor([[-1.0, -1.5, float("-inf")]], dtype=torch.float32)
    new_logp = torch.tensor([[-1.0, -2.0, float("-inf")]], dtype=torch.float32, requires_grad=True)
    adv = torch.tensor([0.5], dtype=torch.float32)
    mask = torch.tensor([[True, True, False]])

    loss, stats = compute_grpo_token_loss(
        new_logp=new_logp,
        old_logp=old_logp,
        advantages=adv,
        resp_mask=mask,
        kl_beta=0.1,
        ref_logp=ref_logp,
        loss_norm_denom=2.0,
    )
    loss.backward()

    expected_k3 = math.exp(0.5) - 0.5 - 1.0
    assert math.isfinite(loss.item())
    assert math.isfinite(stats["approx_kl_sum"]) and stats["approx_kl_sum"] == pytest.approx(0.0)
    assert stats["kl_sum"] == pytest.approx(expected_k3, rel=1e-6)
    assert torch.isfinite(new_logp.grad).all()
    assert new_logp.grad[0, 2].item() == 0.0
    assert new_logp.grad[0, 1].item() == pytest.approx((-0.5 - 0.1 * (math.exp(0.5) - 1.0)) / 2.0, rel=1e-5)


def test_microbatch_accumulation_and_zero_adv_skip_invariance() -> None:
    torch.manual_seed(0)
    base_lp = torch.randn((4, 5), dtype=torch.float32)
    old_lp = base_lp.detach() + 0.05 * torch.randn_like(base_lp)
    adv = torch.tensor([0.5, -0.5, 0.0, 0.0], dtype=torch.float32)
    mask = torch.tensor(
        [
            [False, True, True, True, False],
            [False, True, True, False, False],
            [False, True, True, True, True],
            [False, True, False, False, False],
        ]
    )
    denom = 4.0 * 10.0

    lp_full = base_lp.clone().requires_grad_(True)
    loss_full, _ = compute_grpo_token_loss(lp_full, old_lp, adv, mask, loss_norm_denom=denom)
    loss_full.backward()

    lp_mb = base_lp.clone().requires_grad_(True)
    for i in (0, 1):
        loss_i, _ = compute_grpo_token_loss(
            lp_mb[i : i + 1], old_lp[i : i + 1], adv[i : i + 1], mask[i : i + 1], loss_norm_denom=denom
        )
        loss_i.backward()

    assert torch.allclose(lp_mb.grad, lp_full.grad, atol=1e-7)


# ---------------------------------------------------------------------------
# 3. Chunked Backbone + lm_head Parity (with gradient_checkpointing + fallback + edge cases)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "model_factory",
    [
        _make_tiny_qwen3,
        _make_tiny_llama,
        lambda: _make_tiny_gemma3_causal(softcap=30.0),
        lambda: _make_tiny_gemma3_vlm(softcap=30.0),
    ],
)
def test_chunked_response_logprobs_and_grads_match_full_logits(model_factory: Any) -> None:
    model = model_factory()
    model.config.use_cache = False
    model.gradient_checkpointing_enable()
    model.train()

    input_ids = torch.tensor(
        [
            [1, 5, 9, 12, 15, 20, 2, 0],
            [1, 7, 11, 18, 22, 25, 30, 2],
        ],
        dtype=torch.long,
    )
    attention_mask = torch.tensor(
        [
            [1, 1, 1, 1, 1, 1, 1, 0],
            [1, 1, 1, 1, 1, 1, 1, 1],
        ],
        dtype=torch.long,
    )
    response_mask = torch.tensor(
        [
            [False, False, False, True, True, True, True, False],
            [False, False, True, True, True, True, True, True],
        ],
        dtype=torch.bool,
    )

    ref_model = copy.deepcopy(model)
    ref_out = ref_model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    ref_logits_f = ref_out.logits[:, :-1, :].float()
    ref_log_probs_all = torch.log_softmax(ref_logits_f, dim=-1)
    ref_tok_lp = ref_log_probs_all.gather(-1, input_ids[:, 1:].unsqueeze(-1)).squeeze(-1)
    shift_mask = response_mask[:, 1:]
    ref_tok_lp = torch.where(shift_mask, ref_tok_lp, torch.zeros_like(ref_tok_lp))
    ref_probs = torch.exp(ref_log_probs_all)
    ref_ent = -(ref_probs * ref_log_probs_all).sum(dim=-1)
    ref_ent = torch.where(shift_mask, ref_ent, torch.zeros_like(ref_ent))

    ref_loss = -(ref_tok_lp * shift_mask.float()).sum() / 10.0
    ref_loss.backward()

    got_lp, got_ent = compute_response_logprobs_and_entropy(
        model,
        input_ids,
        attention_mask,
        response_mask,
        chunk_tokens=3,
        checkpoint_lm_head=True,
    )
    got_loss = -(got_lp * shift_mask.float()).sum() / 10.0
    got_loss.backward()

    assert torch.allclose(got_lp, ref_tok_lp, atol=1e-5, rtol=1e-5)
    assert torch.allclose(got_ent, ref_ent.detach(), atol=1e-5, rtol=1e-5)

    for (n1, p1), (n2, p2) in zip(model.named_parameters(), ref_model.named_parameters()):
        assert n1 == n2
        if p2.grad is None:
            assert p1.grad is None
        else:
            assert p1.grad is not None, f"Missing grad for {n1}"
            assert torch.allclose(p1.grad, p2.grad, atol=1e-4, rtol=1e-4), f"Grad mismatch on {n1}"


def test_chunked_response_logprobs_fallback_and_degenerate_inputs() -> None:
    class _PlainModel(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = torch.nn.Embedding(32, 16)
            self.proj = torch.nn.Linear(16, 32)

        def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, use_cache: bool = False) -> Any:
            del attention_mask, use_cache
            return type("Out", (), {"logits": self.proj(self.emb(input_ids))})()

    m = _PlainModel()
    ids = torch.tensor([[1, 2, 3, 4]], dtype=torch.long)
    attn = torch.ones_like(ids)
    rmask = torch.tensor([[False, False, True, True]])

    lp, ent = compute_response_logprobs_and_entropy(m, ids, attn, rmask, chunk_tokens=1)
    assert lp.shape == (1, 3) and ent.shape == (1, 3)
    assert lp[0, 0].item() == 0.0 and lp[0, 1].item() < 0.0
    lp.sum().backward()
    assert m.proj.weight.grad is not None

    # Degenerate: seq_len == 1 and all-False mask
    lp1, ent1 = compute_response_logprobs_and_entropy(
        m, torch.tensor([[1]]), torch.tensor([[1]]), torch.tensor([[False]])
    )
    assert lp1.shape == (1, 0) and ent1.shape == (1, 0)

    lp0, ent0 = compute_response_logprobs_and_entropy(
        m, ids, attn, torch.zeros_like(rmask)
    )
    assert lp0.shape == (1, 3) and torch.equal(lp0, torch.zeros((1, 3)))
    assert ent0.shape == (1, 3) and torch.equal(ent0, torch.zeros((1, 3)))


# ---------------------------------------------------------------------------
# 4. Trimming (incl. Llama pad==eos & empty), Collation, GPU Split, Prompt Offset
# ---------------------------------------------------------------------------


def test_trim_response_and_collate_preserves_eos_including_pad_eq_eos() -> None:
    # Distinct pad/eos
    ids, hit_eos = trim_response_token_ids([10, 11, 2, 0, 99], eos_token_id=2, pad_token_id=0, max_new_tokens=8)
    assert ids == [10, 11, 2] and hit_eos is True

    # Llama-3.1 quirk: pad_token_id == eos_token_id -> MUST keep first EOS and stop!
    ids_llama, hit_llama = trim_response_token_ids(
        [10, 11, 128001, 128001, 55], eos_token_id=128001, pad_token_id=128001, max_new_tokens=8
    )
    assert ids_llama == [10, 11, 128001] and hit_llama is True

    # Empty response
    ids_empty, hit_empty = trim_response_token_ids([], eos_token_id=2, pad_token_id=0, max_new_tokens=8)
    assert ids_empty == [] and hit_empty is False

    # Truncated without EOS
    ids_trunc, hit_trunc = trim_response_token_ids([10, 11, 12, 13], eos_token_id=2, pad_token_id=0, max_new_tokens=3)
    assert ids_trunc == [10, 11, 12] and hit_trunc is False

    batch = collate_rollout_microbatch(
        prompt_ids_list=[[1, 4, 5], [1, 6]],
        response_ids_list=[[10, 11, 2], []],
        pad_token_id=0,
    )
    assert batch["input_ids"].shape == (2, 6)
    assert batch["response_mask"][0].tolist() == [False, False, False, True, True, True]
    assert batch["response_mask"][1].tolist() == [False, False, False, False, False, False]


def test_parse_gpu_split_env_and_validation() -> None:
    assert parse_gpu_split(0, 1, cuda_visible_devices="2,5") == ("2", 1)
    assert parse_gpu_split(1, 0, cuda_visible_devices="3,7") == ("7", 0)
    with pytest.raises(RuntimeError, match="at least 2 GPUs"):
        parse_gpu_split(0, 1, cuda_visible_devices="4")
    with pytest.raises(ValueError, match="distinct"):
        parse_gpu_split(0, 0, cuda_visible_devices="0,1")


def test_load_grpo_prompts_offset_disjoint_and_filters_long_problems(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    args = parse_args(["--model_path", "m", "--output_dir", "out"])
    assert args.prompt_offset == 100000
    assert args.data_seed == 42

    rows = [
        {"problem": f"Compute {i} + 1.", "solution": f"It is \\boxed{{{i + 1}}}.", "source": "math"}
        for i in range(6)
    ] + [
        {"problem": "X" * 500, "solution": "It is \\boxed{99}.", "source": "math"},
        {"problem": "Compute 7 + 1.", "solution": "It is \\boxed{8}.", "source": "math"},
    ]

    class _FakeDataset:
        def __init__(self, items: list[dict[str, str]]) -> None:
            self._items = items

        def shuffle(self, seed: int) -> "_FakeDataset":
            return self

        def __iter__(self) -> Iterator[dict[str, str]]:
            return iter(self._items)

    monkeypatch.setattr(data_mod, "load_dataset", lambda *a, **kw: _FakeDataset(rows))
    monkeypatch.setattr(data_mod, "load_eval_decontamination_set", lambda **kw: set())
    monkeypatch.setattr(data_mod, "load_math_exemplars", lambda *a, **kw: [])

    part1 = data_mod.load_numinamath_train(n_samples=4, seed=42, exemplars=[], offset=0)
    part2 = load_grpo_prompts(num_prompts=4, prompt_offset=4, max_prompt_chars=100, data_seed=42)

    q1 = [r["question"] for r in part1]
    q2 = [r["question"] for r in part2]
    assert set(q1).isdisjoint(set(q2))
    # Problem "X" * 500 was filtered AFTER offset=4 without disturbing offset alignment
    assert "X" * 500 not in q2
    assert q2 == ["Compute 4 + 1.", "Compute 5 + 1.", "Compute 7 + 1."]


def test_main_fails_fast_on_empty_prompts_before_backend_init(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(grpo_mod, "load_grpo_prompts", lambda **kw: [])

    def _should_not_run(*a: Any, **kw: Any) -> Any:
        raise AssertionError("Should not initialize backend/tokenizer on 0 prompts.")

    monkeypatch.setattr(grpo_mod, "AutoTokenizer", type("T", (), {"from_pretrained": staticmethod(_should_not_run)}))
    with pytest.raises(ValueError, match="Loaded 0 verifiable prompts"):
        grpo_mod.main(["--model_path", "m", "--output_dir", "out", "--rollout_backend", "hf"])


# ---------------------------------------------------------------------------
# 5. TCP Weight Streaming, Real Gemma-3 VLM Routing, Zero-Load & Stale Checksum
# ---------------------------------------------------------------------------


def test_tcp_weight_streaming_exact_roundtrip_and_auth() -> None:
    tensors = [
        ("model.embed_tokens.weight", torch.randn(16, 8, dtype=torch.bfloat16)),
        ("model.layers.0.self_attn.o_proj.weight", torch.randn(8, 8, dtype=torch.bfloat16)),
        ("scalar_param", torch.tensor(3.25, dtype=torch.float16)),
    ]
    token = secrets.token_hex(16)
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    sock.bind(("127.0.0.1", 0))
    host, port = sock.getsockname()
    sock.listen(1)

    sent_box: list[int] = []

    def _serve() -> None:
        try:
            sent_box.append(stream_weights_tcp_server(tensors, token, listen_sock=sock))
        finally:
            sock.close()

    t = threading.Thread(target=_serve, daemon=True)
    t.start()
    received = list(iter_weights_tcp_client(host, port, token))
    t.join(timeout=10.0)

    assert sent_box == [3]
    assert len(received) == 3
    for (n_exp, t_exp), (n_got, t_got) in zip(tensors, received):
        assert n_got == n_exp
        assert t_got.dtype == t_exp.dtype
        assert t_got.shape == t_exp.shape
        assert torch.equal(t_got, t_exp)

    # Wrong auth token must fail on server
    bad_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    bad_sock.bind(("127.0.0.1", 0))
    b_host, b_port = bad_sock.getsockname()
    bad_sock.listen(1)
    err_box: list[BaseException] = []

    def _serve_bad() -> None:
        try:
            stream_weights_tcp_server(tensors, token, listen_sock=bad_sock)
        except BaseException as exc:
            err_box.append(exc)
        finally:
            bad_sock.close()

    t2 = threading.Thread(target=_serve_bad, daemon=True)
    t2.start()
    with pytest.raises((ConnectionError, OSError)):
        list(iter_weights_tcp_client(b_host, b_port, "0" * 32))
    t2.join(timeout=10.0)
    assert err_box and isinstance(err_box[0], PermissionError)


def test_vllm_prefix_adaptation_with_real_gemma3_vlm_and_zero_load() -> None:
    class _FakeModel:
        def __init__(self, stop_after: int | None = None, return_empty: bool = False) -> None:
            self.received: list[str] = []
            self.stop_after = stop_after
            self.return_empty = return_empty

        def load_weights(self, stream: Iterator[tuple[str, torch.Tensor]]) -> set[str]:
            for idx, (name, _) in enumerate(stream):
                self.received.append(name)
                if self.stop_after is not None and idx + 1 >= self.stop_after:
                    break
            return set() if self.return_empty else set(self.received)

    class _FakeVllmGemma3VLM(_FakeModel):
        def __init__(self) -> None:
            super().__init__()
            self.language_model = _FakeModel()

    gemma_vlm = _make_tiny_gemma3_vlm()
    gemma_causal = _make_tiny_gemma3_causal()

    # 1) Real HF Gemma3ForConditionalGeneration -> VLM-shaped vLLM:
    #    must skip frozen vision_tower/projector, strip model.language_model.* -> model.*,
    #    and route directly to vllm.language_model.load_weights!
    vllm_vlm = _FakeVllmGemma3VLM()
    loaded_vlm = _load_stream_into_vllm_model(vllm_vlm, iter(gemma_vlm.named_parameters()))
    assert loaded_vlm > 0
    assert len(vllm_vlm.received) == 0
    assert len(vllm_vlm.language_model.received) == loaded_vlm
    assert all(
        not k.startswith(("model.vision_tower.", "vision_tower.", "model.multi_modal_projector."))
        for k in vllm_vlm.language_model.received
    )
    assert "model.embed_tokens.weight" in vllm_vlm.language_model.received
    assert "model.layers.0.self_attn.o_proj.weight" in vllm_vlm.language_model.received

    # 2) Real HF Gemma3ForCausalLM -> VLM-shaped vLLM: must route to vllm.language_model.load_weights!
    vllm_vlm2 = _FakeVllmGemma3VLM()
    loaded_c2v = _load_stream_into_vllm_model(vllm_vlm2, iter(gemma_causal.named_parameters()))
    assert loaded_c2v == len(list(gemma_causal.named_parameters()))
    assert len(vllm_vlm2.received) == 0
    assert len(vllm_vlm2.language_model.received) == loaded_c2v

    # 3) Real HF Gemma3ForConditionalGeneration -> plain causal vLLM: strips model.language_model.* & skips vision!
    vllm_plain = _FakeModel()
    loaded_v2c = _load_stream_into_vllm_model(vllm_plain, iter(gemma_vlm.named_parameters()))
    assert loaded_v2c > 0
    assert all(not k.startswith(("model.vision_tower.", "model.multi_modal_projector.")) for k in vllm_plain.received)
    assert "model.embed_tokens.weight" in vllm_plain.received
    assert "model.layers.0.self_attn.o_proj.weight" in vllm_plain.received

    # 4) Zero-match load_weights returning set() MUST return 0 (never masked as streamed_count!)
    zero_model = _FakeModel(return_empty=True)
    assert _load_stream_into_vllm_model(zero_model, iter(gemma_causal.named_parameters())) == 0

    # 5) Early break inside load_weights must still drain the remaining iterator cleanly
    drained: list[str] = []

    def _gen() -> Iterator[tuple[str, torch.Tensor]]:
        for k in ("a", "b", "c"):
            drained.append(k)
            yield k, torch.zeros(1)

    early = _FakeModel(stop_after=1)
    _load_stream_into_vllm_model(early, _gen())
    assert early.received == ["a"]
    assert drained == ["a", "b", "c"]


def test_sync_via_tcp_aborts_immediately_on_worker_error(tmp_path: Path) -> None:
    class _ImmediateFailPipe:
        def send(self, msg: Any) -> None:
            pass

        def recv(self) -> dict[str, Any]:
            return {"ok": False, "error": "collective_rpc failed immediately"}

    backend = object.__new__(VllmSubprocessRolloutBackend)
    backend._conn = _ImmediateFailPipe()
    backend.weight_sync_mode = "tcp_rpc"
    backend.active_sync_mode = "tcp_rpc"
    backend._sync_dir = tmp_path
    model = _make_tiny_qwen3()

    t0 = time.monotonic()
    with pytest.raises(RuntimeError, match="collective_rpc failed immediately"):
        backend._sync_via_tcp(model)
    elapsed = time.monotonic() - t0
    assert elapsed < 2.0


def test_probe_checksum_tracks_dense_projections_and_catches_stale_sync() -> None:
    gemma_vlm = _make_tiny_gemma3_vlm()
    cs_before = compute_model_probe_checksum(gemma_vlm.named_parameters())

    # Mutate ONLY o_proj.weight row 0 (32 elements in tiny model) by 1e-4, leaving embed_tokens[0] untouched
    with torch.no_grad():
        row0 = gemma_vlm.model.language_model.layers[0].self_attn.o_proj.weight[0]
        row0.add_(1e-4)
        expected_delta = float(row0.numel()) * 1e-4
    cs_after = compute_model_probe_checksum(gemma_vlm.named_parameters())
    assert abs(cs_after - cs_before) == pytest.approx(expected_delta, rel=1e-3)

    # A stale/no-op TCP sync that returns cs_before MUST fail tight checksum verification
    backend = object.__new__(VllmSubprocessRolloutBackend)
    backend.weight_sync_mode = "tcp_rpc"
    backend.active_sync_mode = "tcp_rpc"
    backend._sync_via_tcp = lambda m: {"loaded_count": 62, "checksum": cs_before}  # type: ignore[method-assign]
    with pytest.raises(RuntimeError, match="checksum mismatch"):
        backend.sync_weights(gemma_vlm, tokenizer=None, verify_checksum=True)


# ---------------------------------------------------------------------------
# 6. Strict Reward Grading (No Lenient Overhead) & Summarize Integration
# ---------------------------------------------------------------------------


def test_grade_rollout_group_strict_only_skips_math_verify_on_unboxed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rewards, strict_flags, boxed_flags = grade_rollout_group(
        [
            "Therefore the answer is \\boxed{\\frac{1}{2}}.",
            "So we get \\boxed{0.5}.",
            "The answer is 0.5 without boxing.",
            "Wrong \\boxed{3}.",
        ],
        gold="1/2",
        format_reward=0.0,
    )
    assert rewards == [1.0, 1.0, 0.0, 0.0]
    assert strict_flags == [True, True, False, False]
    assert boxed_flags == [True, True, False, True]

    # Verify unboxed rollouts make ZERO calls to verify_math_answer
    calls: list[str] = []
    monkeypatch.setattr(grpo_mod, "verify_math_answer", lambda *a, **kw: calls.append("called") or True)
    r2, s2, b2 = grade_rollout_group(
        ["Long unboxed reasoning 42.", "Another unboxed attempt."],
        gold="42",
        gold_parsed=[42],
    )
    assert calls == []
    assert r2 == [0.0, 0.0] and s2 == [False, False] and b2 == [False, False]


# ---------------------------------------------------------------------------
# 7. End-to-End CPU GRPO Integration (Sync, Checkpoints, KL-only, Summarize, Filtering)
# ---------------------------------------------------------------------------


def test_grpo_train_loop_end_to_end_checkpoints_use_cache_and_summarize(tmp_path: Path) -> None:
    model = _make_tiny_qwen3(vocab_size=64)
    rollout_model = copy.deepcopy(model)
    tokenizer = _DummyTokenizer(vocab_size=64, eos_token_id=2, pad_token_id=0)
    backend = LocalHFRolloutBackend(rollout_model, tokenizer, device="cpu", engine_max_model_len=24)

    prompts = [
        {"question": "q0", "prompt_text": "P0", "gold": "2"},
        {"question": "q1", "prompt_text": "P1", "gold": "4"},
    ]
    arm_dir = tmp_path / "sft"
    # Plant a stale step_99 directory that must be cleaned on fresh run start
    (arm_dir / "step_99").mkdir(parents=True, exist_ok=True)
    (arm_dir / "step_99" / "stale.txt").write_text("stale", encoding="utf-8")

    def _mixed_reward(
        decoded_grp: list[str], item: dict[str, Any]
    ) -> tuple[list[float], list[bool], list[bool]]:
        g = len(decoded_grp)
        flags = [i < (g // 2) for i in range(g)]
        return [1.0 if ok else 0.0 for ok in flags], flags, [True] * g

    init_checksum = compute_model_probe_checksum(model.named_parameters())
    rows = grpo_train_loop(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        rollout_backend=backend,
        output_dir=arm_dir,
        num_generations=4,
        prompts_per_step=3,  # > len(prompts) tests wrap-around epoch cycling!
        max_steps=2,
        ppo_epochs=1,
        micro_batch_size=2,
        max_new_tokens=8,
        temperature=1.0,
        lr=1e-3,
        warmup_ratio=0.0,
        seed=42,
        save_every=1,
        save_final=True,
        device="cpu",
        reward_fn=_mixed_reward,
    )

    assert not (arm_dir / "step_99").exists()
    assert len(rows) == 2
    assert backend.sync_calls == 3
    for r in rows:
        assert r["skipped_zero_adv"] is False
        assert r["grad_norm"] > 0.0
        assert r["strict_acc"] == pytest.approx(0.5)
        assert r["pass_at_g"] == pytest.approx(1.0)
        assert r["frac_informative"] == pytest.approx(1.0)

    final_trainer_cs = compute_model_probe_checksum(model.named_parameters())
    final_rollout_cs = compute_model_probe_checksum(backend.model.named_parameters())
    assert final_trainer_cs != pytest.approx(init_checksum, abs=1e-7)
    assert final_rollout_cs == pytest.approx(final_trainer_cs, abs=1e-6)

    # Saved config.json restores use_cache=True
    saved_cfg = json.loads((arm_dir / "final" / "config.json").read_text(encoding="utf-8"))
    assert saved_cfg.get("use_cache") is True

    # Write minimal train_config.json + eval summary and verify scripts/summarize_runs reads grpo_metrics.jsonl
    (arm_dir / "train_config.json").write_text(json.dumps({"mode": "grpo"}), encoding="utf-8")
    eval_dir = tmp_path / "eval" / "sft"
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "summary.json").write_text(
        json.dumps(
            {
                "run_name": "sft",
                "benchmarks": {
                    "math500": {"strict_acc": 0.4, "boxed_valid_rate": 0.95},
                },
            }
        ),
        encoding="utf-8",
    )
    agg, _ = aggregate_experiment_runs(tmp_path, eval_dir=tmp_path / "eval", benchmarks=("math500",))
    sft_entry = next(entry for entry in agg["arms"] if entry["arm"] == "sft")
    diag = sft_entry["train_diagnostics"]
    assert diag["mode"] == "grpo"
    assert diag["final_step"] == 2
    assert math.isfinite(diag["final_loss"])


def test_grpo_train_loop_ppo2_kl_cpu_offload_and_zero_adv_branches(tmp_path: Path) -> None:
    model = _make_tiny_qwen3(vocab_size=64)
    ref_model = copy.deepcopy(model)
    # Perturb ref_model slightly so KL penalty is strictly positive even on step 1
    with torch.no_grad():
        for p in ref_model.parameters():
            p.add_(0.05)
    rollout_model = copy.deepcopy(model)
    tokenizer = _DummyTokenizer(vocab_size=64, eos_token_id=2, pad_token_id=0)
    backend = LocalHFRolloutBackend(rollout_model, tokenizer, device="cpu")
    prompts = [{"question": "q0", "prompt_text": "Problem:\n1+2\nSolution:\n", "gold": "3"}]

    def _all_zero_reward(decoded_grp: list[str], item: dict[str, Any]) -> tuple[list[float], list[bool], list[bool]]:
        n = len(decoded_grp)
        return [0.0] * n, [False] * n, [False] * n

    # 1) kl_beta > 0 with all-zero advantages MUST still run KL update (not skipped) with strictly positive kl_loss!
    rows_kl = grpo_train_loop(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        rollout_backend=backend,
        output_dir=tmp_path / "kl_only",
        num_generations=4,
        prompts_per_step=1,
        max_steps=1,
        ppo_epochs=2,
        micro_batch_size=2,
        max_new_tokens=6,
        lr=5e-3,
        warmup_ratio=0.0,
        kl_beta=0.05,
        ref_model=ref_model,
        save_every=0,
        save_final=False,
        device="cpu",
        reward_fn=_all_zero_reward,
    )
    assert rows_kl[0]["skipped_zero_adv"] is False
    assert rows_kl[0]["kl_loss"] > 0.0
    assert rows_kl[0]["grad_norm"] > 0.0
    assert rows_kl[0]["approx_kl"] > 0.0
    assert all(p.device.type == "cpu" for p in ref_model.parameters())

    # 2) kl_beta == 0 with all-zero advantages skips optimizer step cleanly
    before_cs = compute_model_probe_checksum(model.named_parameters())
    sync_before = backend.sync_calls
    rows_skip = grpo_train_loop(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        rollout_backend=backend,
        output_dir=tmp_path / "skip",
        num_generations=4,
        prompts_per_step=1,
        max_steps=1,
        ppo_epochs=1,
        micro_batch_size=2,
        max_new_tokens=6,
        lr=1e-3,
        kl_beta=0.0,
        save_every=0,
        save_final=False,
        device="cpu",
        reward_fn=_all_zero_reward,
    )
    assert rows_skip[0]["skipped_zero_adv"] is True
    assert rows_skip[0]["grad_norm"] == 0.0
    assert compute_model_probe_checksum(model.named_parameters()) == pytest.approx(before_cs, abs=1e-12)
    assert backend.sync_calls == sync_before + 1


def test_grpo_train_loop_filters_oversized_prompts_upfront(tmp_path: Path) -> None:
    model = _make_tiny_qwen3(vocab_size=64)
    tokenizer = _DummyTokenizer(vocab_size=64, eos_token_id=2, pad_token_id=0)
    # engine_max_model_len=10, max_new_tokens=6 -> max_prompt_tokens=4
    backend = LocalHFRolloutBackend(copy.deepcopy(model), tokenizer, device="cpu", engine_max_model_len=10)
    prompts = [
        {"question": "short", "prompt_text": "hi", "gold": "1"},          # 3 tokens -> kept
        {"question": "toolong", "prompt_text": "1234567890", "gold": "2"},  # 11 tokens -> filtered
    ]

    def _zero_r(d: list[str], item: dict[str, Any]) -> tuple[list[float], list[bool], list[bool]]:
        return [0.0] * len(d), [False] * len(d), [False] * len(d)

    rows = grpo_train_loop(
        model=model,
        tokenizer=tokenizer,
        prompts=prompts,
        rollout_backend=backend,
        output_dir=tmp_path / "filt",
        num_generations=2,
        prompts_per_step=1,
        max_steps=2,
        max_new_tokens=6,
        save_every=0,
        save_final=False,
        device="cpu",
        reward_fn=_zero_r,
    )
    assert len(rows) == 2

    # If ALL prompts exceed limit, raise cleanly before step 1
    with pytest.raises(ValueError, match="No prompts remain"):
        grpo_train_loop(
            model=model,
            tokenizer=tokenizer,
            prompts=[{"question": "toolong", "prompt_text": "1234567890", "gold": "2"}],
            rollout_backend=backend,
            output_dir=tmp_path / "filt_empty",
            num_generations=2,
            prompts_per_step=1,
            max_steps=1,
            max_new_tokens=6,
            save_every=0,
            save_final=False,
            device="cpu",
            reward_fn=_zero_r,
        )
