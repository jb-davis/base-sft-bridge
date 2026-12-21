"""CPU unit tests for scripts/probe_suffix_sets.py (tree attention, Bayes smoothing, CLI, and sweep)."""

from __future__ import annotations

import json
import math
import re
import weakref
from pathlib import Path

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

from scripts import analyze_token_sets, calibrate_gates, inspect_cache, probe_suffix_sets, train
from scripts.cache_sets import build_set_cache
from src.formatting import build_few_shot_prefix, format_prompt_suffix, format_target, tokenize_pair
from src.sets import materialize_token_sets


class _ExactAsciiTokenizer:
    """Lossless ASCII tokenizer (IDs 0..2 special, 3..130 map 1-to-1 to ord 0..127)."""

    pad_token_id = 0
    eos_token_id = 2
    pad_token = "<pad>"
    eos_token = "<eos>"

    def __init__(self, *, use_bos: bool = True, default_cleanup_spaces: bool = False) -> None:
        self.bos_token_id = 1 if use_bos else None
        self.all_special_ids = [0, 1, 2] if use_bos else [0, 2]
        self.clean_up_tokenization_spaces = default_cleanup_spaces

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        ids = [3 + (ord(ch) & 0x7F) for ch in text]
        if add_special_tokens and self.bos_token_id is not None:
            ids = [self.bos_token_id] + ids
        return ids

    def decode(
        self,
        ids: list[int],
        skip_special_tokens: bool = False,
        clean_up_tokenization_spaces: bool | None = None,
    ) -> str:
        out: list[str] = []
        for raw in ids:
            i = int(raw)
            if i in (0, 1, 2):
                if not skip_special_tokens:
                    out.append({0: "<pad>", 1: "<bos>", 2: "<eos>"}[i])
            else:
                out.append(chr((i - 3) & 0x7F))
        text = "".join(out)
        do_cleanup = (
            self.clean_up_tokenization_spaces
            if clean_up_tokenization_spaces is None
            else bool(clean_up_tokenization_spaces)
        )
        if do_cleanup:
            text = re.sub(r" ([.,?!])", r"\1", text)
        return text


def _make_tiny_qwen3(
    seed: int = 11,
    vocab_size: int = 140,
    attn_implementation: str = "sdpa",
) -> Qwen3ForCausalLM:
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
        attn_implementation=attn_implementation,
    )
    model = Qwen3ForCausalLM(cfg)
    model.eval()
    return model


def _make_tiny_llama(seed: int = 17, vocab_size: int = 140) -> LlamaForCausalLM:
    torch.manual_seed(seed)
    cfg = LlamaConfig(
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
        attn_implementation="sdpa",
    )
    model = LlamaForCausalLM(cfg)
    model.eval()
    return model


def _make_tiny_gemma3_hybrid(
    seed: int = 23,
    vocab_size: int = 140,
    sliding_window: int = 12,
) -> Gemma3ForCausalLM:
    torch.manual_seed(seed)
    cfg = Gemma3TextConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=512,
        sliding_window=sliding_window,
        layer_types=["sliding_attention", "full_attention", "sliding_attention"],
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        attn_implementation="sdpa",
    )
    model = Gemma3ForCausalLM(cfg)
    model.eval()
    return model


def _make_tiny_gemma3_condgen(
    seed: int = 29,
    vocab_size: int = 140,
    sliding_window: int = 12,
) -> Gemma3ForConditionalGeneration:
    """Tiny multimodal Gemma3ForConditionalGeneration (exact class loaded for google/gemma-3-4b-pt)."""
    torch.manual_seed(seed)
    text_cfg = Gemma3TextConfig(
        vocab_size=vocab_size,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=3,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        max_position_embeddings=512,
        sliding_window=sliding_window,
        layer_types=["sliding_attention", "full_attention", "sliding_attention"],
        pad_token_id=0,
        bos_token_id=1,
        eos_token_id=2,
        attn_implementation="sdpa",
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
        mm_tokens_per_image=4,
        boi_token_index=137,
        eoi_token_index=138,
        image_token_index=139,
    )
    model = Gemma3ForConditionalGeneration(cfg)
    model.eval()
    return model


def _synthetic_record_for_rules(
    *,
    target_ids: list[int],
    q0_vals: list[float],
    alt_ids_rows: list[list[int]],
    alt_scores_rows: list[list[float]],
    max_score_vals: list[float],
) -> dict[str, object]:
    t_len = len(target_ids)
    k_alt = len(alt_ids_rows[0])
    alt_ids_t = torch.tensor(alt_ids_rows, dtype=torch.int32)
    alt_scores_t = torch.tensor(alt_scores_rows, dtype=torch.float16)
    max_score_t = torch.tensor(max_score_vals, dtype=torch.float16)
    assert alt_ids_t.shape == (t_len, k_alt)
    return {
        "prompt_zs_ids": torch.tensor([1, 10, 11, 12], dtype=torch.int32),
        "target_ids": torch.tensor(target_ids, dtype=torch.int32),
        "q0_probs": torch.tensor(q0_vals, dtype=torch.float16),
        "fs_blind": {
            "alt_ids": alt_ids_t,
            "alt_scores": alt_scores_t,
            "max_score": max_score_t,
        },
        "fs_priv": {
            "alt_ids": alt_ids_t.clone(),
            "alt_scores": alt_scores_t.clone(),
            "max_score": max_score_t.clone(),
        },
        "fs_overlap": {
            "alt_ids": alt_ids_t.clone(),
            "alt_scores": alt_scores_t.clone(),
            "max_score": max_score_t.clone(),
        },
    }


@pytest.mark.parametrize("attn_impl", ["sdpa", "eager"])
def test_packed_tree_and_fallback_parity_qwen3_float32(attn_impl: str) -> None:
    """Packed tree (single/multi-chunk, sdpa & eager) and KV fallback match standalone <= 1e-4."""
    model = _make_tiny_qwen3(seed=101, vocab_size=140, attn_implementation=attn_impl)
    device = torch.device("cpu")
    x_fs = [1, 15, 22, 31, 44, 52, 19, 27, 38, 41, 12, 18]
    y_star = [20, 21, 22, 23, 24, 25, 26, 27, 28, 29, 30, 31, 2]
    window = 6
    branches = [
        (0, 0, 50, min(window, len(y_star) - 1 - 0)),
        (0, 1, 51, min(window, len(y_star) - 1 - 0)),
        (3, 0, 62, min(window, len(y_star) - 1 - 3)),
        (7, 0, 73, min(window, len(y_star) - 1 - 7)),
        (10, 0, 84, min(window, len(y_star) - 1 - 10)),
        (11, 0, 95, min(window, len(y_star) - 1 - 11)),  # W_t = 1
    ]

    gold_packed, alt_packed, delta_packed = probe_suffix_sets.score_example_packed_tree(
        model=model,
        x_fs=x_fs,
        y_star=y_star,
        branches=branches,
        window=window,
        device=device,
        max_packed_branch_tokens=256,
        vocab_chunk_size=7,
    )
    gold_chunked, alt_chunked, delta_chunked = probe_suffix_sets.score_example_packed_tree(
        model=model,
        x_fs=x_fs,
        y_star=y_star,
        branches=branches,
        window=window,
        device=device,
        max_packed_branch_tokens=10,
        vocab_chunk_size=5,
    )
    gold_fb, alt_fb, delta_fb = probe_suffix_sets.score_example_chunked_kv_fallback(
        model=model,
        x_fs=x_fs,
        y_star=y_star,
        branches=branches,
        window=window,
        pad_token_id=0,
        device=device,
        batch_size=2,
        vocab_chunk_size=5,
    )
    gold_ref = probe_suffix_sets.score_gold_standalone(
        model=model, x_fs=x_fs, y_star=y_star, device=device, vocab_chunk_size=5
    )

    assert torch.allclose(gold_packed, gold_ref, atol=1e-4)
    assert torch.allclose(gold_packed, gold_chunked, atol=1e-5)
    assert torch.allclose(gold_packed, gold_fb, atol=1e-4)
    assert torch.allclose(alt_packed, alt_chunked, atol=1e-5)
    assert torch.allclose(delta_packed, delta_chunked, atol=1e-5)
    assert torch.allclose(delta_packed, delta_fb, atol=1e-4)

    for b_idx, (t, _col, alt_id, w_t) in enumerate(branches):
        ref_logp = probe_suffix_sets.score_single_branch_standalone(
            model=model,
            x_fs=x_fs,
            y_star=y_star,
            t=t,
            alt_id=alt_id,
            w_t=w_t,
            device=device,
            vocab_chunk_size=5,
        )
        assert float((alt_packed[b_idx, :w_t] - ref_logp).abs().max().item()) < 1e-4
        assert float((alt_fb[b_idx, :w_t] - ref_logp).abs().max().item()) < 1e-4
        if w_t < window:
            assert (alt_packed[b_idx, w_t:] == 0.0).all()
            assert (delta_packed[b_idx, w_t:] == 0.0).all()


@pytest.mark.parametrize("model_kind", ["gemma3_causal", "gemma3_condgen", "llama"])
def test_packed_tree_and_fallback_parity_gemma3_and_llama(model_kind: str) -> None:
    """Parity <= 1e-4 for Gemma3ForCausalLM, Gemma3ForConditionalGeneration (p_len </> SW), and Llama."""
    sliding_window = 12
    if model_kind == "gemma3_causal":
        model = _make_tiny_gemma3_hybrid(seed=202, vocab_size=140, sliding_window=sliding_window)
        assert probe_suffix_sets._attention_mask_mode(model) == ("hybrid_dict", sliding_window)
    elif model_kind == "gemma3_condgen":
        model = _make_tiny_gemma3_condgen(seed=205, vocab_size=140, sliding_window=sliding_window)
        assert probe_suffix_sets._attention_mask_mode(model) == ("hybrid_dict", sliding_window)
    else:
        model = _make_tiny_llama(seed=209, vocab_size=140)
        assert probe_suffix_sets._attention_mask_mode(model) == ("full", None)

    device = torch.device("cpu")
    # Test both p_len < sliding_window (8) and p_len > sliding_window (18).
    for p_len in (8, 18):
        x_fs = [1] + [10 + (i % 50) for i in range(p_len - 1)]
        y_star = [60 + i for i in range(15)] + [2]
        window = 6
        branches = [
            (0, 0, 101, 6),
            (4, 0, 102, 6),
            (9, 0, 103, 6),
            (13, 0, 104, 2),
        ]

        gold_tree, alt_tree, delta_tree = probe_suffix_sets.score_example_packed_tree(
            model=model,
            x_fs=x_fs,
            y_star=y_star,
            branches=branches,
            window=window,
            device=device,
            max_packed_branch_tokens=10,
        )
        gold_fb, alt_fb, delta_fb = probe_suffix_sets.score_example_chunked_kv_fallback(
            model=model,
            x_fs=x_fs,
            y_star=y_star,
            branches=branches,
            window=window,
            pad_token_id=0,
            device=device,
            batch_size=2,
        )
        gold_ref = probe_suffix_sets.score_gold_standalone(
            model=model, x_fs=x_fs, y_star=y_star, device=device
        )

        assert torch.allclose(gold_tree, gold_ref, atol=1e-4)
        assert torch.allclose(gold_tree, gold_fb, atol=1e-4)
        assert torch.allclose(delta_tree, delta_fb, atol=1e-4)

        for b_idx, (t, _col, alt_id, w_t) in enumerate(branches):
            ref_logp = probe_suffix_sets.score_single_branch_standalone(
                model=model,
                x_fs=x_fs,
                y_star=y_star,
                t=t,
                alt_id=alt_id,
                w_t=w_t,
                device=device,
            )
            assert float((alt_tree[b_idx, :w_t] - ref_logp).abs().max().item()) < 1e-4
            assert float((alt_fb[b_idx, :w_t] - ref_logp).abs().max().item()) < 1e-4


def test_uniform_sliding_window_and_flash_rejection() -> None:
    """Uniform sliding-window (with or without use_sliding_window attr) gets 4D Tensor; flash_attention_2 rejected."""
    class _FakeMistralCfg:
        sliding_window = 8
        layer_types = None

    class _FakeMistralModel:
        config = _FakeMistralCfg()

    mode, sw = probe_suffix_sets._attention_mask_mode(_FakeMistralModel())
    assert mode == "uniform_sliding"
    assert sw == 8

    _, _, mask_uni, _ = probe_suffix_sets._build_packed_tree_inputs(
        x_fs=[1, 2, 3, 4],
        y_star=[5, 6, 7, 8],
        branches=[(0, 0, 9, 2)],
        device=torch.device("cpu"),
        mask_mode=mode,
        sliding_window=sw,
    )
    assert isinstance(mask_uni, torch.Tensor)
    assert mask_uni.ndim == 4

    _, _, mask_hyb, _ = probe_suffix_sets._build_packed_tree_inputs(
        x_fs=[1, 2, 3, 4],
        y_star=[5, 6, 7, 8],
        branches=[(0, 0, 9, 2)],
        device=torch.device("cpu"),
        mask_mode="hybrid_dict",
        sliding_window=sw,
    )
    assert isinstance(mask_hyb, dict)
    assert set(mask_hyb.keys()) == {"full_attention", "sliding_attention"}

    # flash_attention_2 must be explicitly rejected by score_example_packed_tree.
    class _FakeFlashCfg:
        _attn_implementation = "flash_attention_2"

    class _FakeFlashModel:
        config = _FakeFlashCfg()

    with pytest.raises(ValueError, match="flash_attention_2"):
        probe_suffix_sets.score_example_packed_tree(
            model=_FakeFlashModel(),
            x_fs=[1, 2, 3],
            y_star=[4, 5],
            branches=[(0, 0, 6, 1)],
            window=2,
            device=torch.device("cpu"),
        )


def test_standalone_defers_lm_head_and_fallback_releases_pkv_before_lm_head(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Standalone projects lm_head over <= w_t rows; fallback releases cloned KV cache before lm_head."""
    model = _make_tiny_qwen3(seed=311, vocab_size=140)
    device = torch.device("cpu")
    x_fs = [1, 10, 11, 12, 13, 14, 15, 16, 17, 18]
    y_star = [20, 21, 22, 23, 24, 25, 2]

    # 1. Verify standalone matches full model(in_ids).logits while projecting <= w_t rows through lm_head.
    seen_rows: list[int] = []
    orig_lm_head = model.lm_head.forward

    def _spy_lm_head(x: torch.Tensor) -> torch.Tensor:
        seen_rows.append(int(x.shape[0]))
        return orig_lm_head(x)

    monkeypatch.setattr(model.lm_head, "forward", _spy_lm_head)
    standalone_lp = probe_suffix_sets.score_single_branch_standalone(
        model, x_fs, y_star, t=2, alt_id=55, w_t=4, device=device
    )
    assert seen_rows == [4]

    monkeypatch.setattr(model.lm_head, "forward", orig_lm_head)
    full_seq = torch.tensor([x_fs + y_star[:2] + [55] + y_star[3:6]], dtype=torch.long)
    with torch.inference_mode():
        full_logits = model(input_ids=full_seq, use_cache=False).logits[0, len(x_fs) + 2 : len(x_fs) + 6]
        expected_lp = torch.log_softmax(full_logits.float(), dim=-1).gather(
            -1, torch.tensor(y_star[3:7], dtype=torch.long).unsqueeze(-1)
        ).squeeze(-1)
    assert torch.allclose(standalone_lp, expected_lp, atol=1e-5)

    # 2. Verify cloned DynamicCache in fallback is garbage-collected before _compute_chunked_target_logprobs.
    cloned_refs: list[weakref.ref] = []
    orig_clone = probe_suffix_sets._clone_prefix_cache_for_batch

    def _spy_clone(pkv, bsz):
        c = orig_clone(pkv, bsz)
        cloned_refs.append(weakref.ref(c))
        return c

    orig_chunked = probe_suffix_sets._compute_chunked_target_logprobs
    alive_at_lm_head: list[int] = []

    def _spy_chunked(*args, **kwargs):
        alive_at_lm_head.append(sum(1 for r in cloned_refs if r() is not None))
        return orig_chunked(*args, **kwargs)

    monkeypatch.setattr(probe_suffix_sets, "_clone_prefix_cache_for_batch", _spy_clone)
    monkeypatch.setattr(probe_suffix_sets, "_compute_chunked_target_logprobs", _spy_chunked)

    probe_suffix_sets.score_example_chunked_kv_fallback(
        model=model,
        x_fs=x_fs,
        y_star=y_star,
        branches=[(0, 0, 50, 4), (2, 0, 51, 3)],
        window=4,
        pad_token_id=0,
        device=device,
        batch_size=2,
    )
    assert len(alive_at_lm_head) >= 2
    assert all(count == 0 for count in alive_at_lm_head), (
        f"Cloned past_key_values still alive during lm_head projection: {alive_at_lm_head}"
    )


def test_startup_parity_loopholes_and_sliding_window_example_selector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Startup parity catches cancelling per-offset noise, gold corruption, and q0 prompt drift."""
    model = _make_tiny_qwen3(seed=303, vocab_size=140)
    device = torch.device("cpu")
    x_fs = [1, 10, 11, 12, 13, 14, 15, 16]
    y_star = [20, 21, 22, 23, 24, 25, 2]
    branches = [(0, 0, 50, 4), (1, 0, 51, 4), (3, 0, 52, 3), (5, 0, 53, 1)]
    gold_ref = probe_suffix_sets.score_gold_standalone(model, x_fs, y_star, device=device)
    rec_good = {
        "target_ids": torch.tensor(y_star, dtype=torch.int32),
        "q0_probs": torch.exp(gold_ref).to(dtype=torch.float16),
    }

    # 1. Healthy run passes on packed_tree.
    mode, diff, q0_diff = probe_suffix_sets.run_startup_parity_check(
        model=model,
        x_fs=x_fs,
        record=rec_good,
        branches=branches,
        window=4,
        pad_token_id=0,
        device=device,
        parity_tol=1e-3,
        q0_recon_tol=1e-2,
    )
    assert mode == "packed_tree"
    assert diff < 1e-4
    assert q0_diff is not None and q0_diff < 2e-3

    # 2. Prompt reconstruction drift (corrupted q0_probs) MUST raise RuntimeError.
    rec_bad_q0 = {
        "target_ids": torch.tensor(y_star, dtype=torch.int32),
        "q0_probs": torch.full((len(y_star),), 0.99, dtype=torch.float16),
    }
    with pytest.raises(RuntimeError, match="reconstruction parity failed"):
        probe_suffix_sets.run_startup_parity_check(
            model=model,
            x_fs=x_fs,
            record=rec_bad_q0,
            branches=branches,
            window=4,
            pad_token_id=0,
            device=device,
            parity_tol=1e-3,
            q0_recon_tol=1e-2,
        )

    # 3. Zero-sum cancelling per-offset noise ([+0.5, 0, -0.5, 0]) must trigger fallback!
    orig_packed = probe_suffix_sets.score_example_packed_tree

    def _cancelling_noise_packed(*args, **kwargs):
        g, a, d = orig_packed(*args, **kwargs)
        a_corrupt = a.clone()
        a_corrupt[0, 0] += 0.5
        a_corrupt[0, 2] -= 0.5
        return g, a_corrupt, d

    monkeypatch.setattr(probe_suffix_sets, "score_example_packed_tree", _cancelling_noise_packed)
    fb_mode, fb_diff, _ = probe_suffix_sets.run_startup_parity_check(
        model=model,
        x_fs=x_fs,
        record=rec_good,
        branches=branches,
        window=4,
        pad_token_id=0,
        device=device,
        parity_tol=1e-3,
        q0_recon_tol=1e-2,
    )
    assert fb_mode == "chunked_kv_fallback"
    assert fb_diff < 1e-4

    # 4. Corrupted gold_tok_logp (with exact branch_alt_logp) must also trigger fallback!
    def _corrupted_gold_packed(*args, **kwargs):
        g, a, d = orig_packed(*args, **kwargs)
        return g + 0.5, a, d

    monkeypatch.setattr(probe_suffix_sets, "score_example_packed_tree", _corrupted_gold_packed)
    fb_mode2, fb_diff2, _ = probe_suffix_sets.run_startup_parity_check(
        model=model,
        x_fs=x_fs,
        record=rec_good,
        branches=branches,
        window=4,
        pad_token_id=0,
        device=device,
        parity_tol=1e-3,
        q0_recon_tol=1e-2,
    )
    assert fb_mode2 == "chunked_kv_fallback"
    assert fb_diff2 < 1e-4

    # 4b. NaN in gold_logp or on a non-first parity branch must NOT be swallowed by max().
    def _nan_gold_packed(*args, **kwargs):
        g, a, d = orig_packed(*args, **kwargs)
        g_nan = g.clone()
        g_nan[0] = float("nan")
        return g_nan, a, d

    monkeypatch.setattr(probe_suffix_sets, "score_example_packed_tree", _nan_gold_packed)
    fb_mode_nan_g, fb_diff_nan_g, _ = probe_suffix_sets.run_startup_parity_check(
        model=model,
        x_fs=x_fs,
        record=rec_good,
        branches=branches,
        window=4,
        pad_token_id=0,
        device=device,
        parity_tol=1e-3,
        q0_recon_tol=1e-2,
    )
    assert fb_mode_nan_g == "chunked_kv_fallback"
    assert fb_diff_nan_g < 1e-4

    def _nan_branch_packed(*args, **kwargs):
        g, a, d = orig_packed(*args, **kwargs)
        a_nan = a.clone()
        a_nan[1, 0] = float("nan")
        return g, a_nan, d

    monkeypatch.setattr(probe_suffix_sets, "score_example_packed_tree", _nan_branch_packed)
    fb_mode_nan_b, fb_diff_nan_b, _ = probe_suffix_sets.run_startup_parity_check(
        model=model,
        x_fs=x_fs,
        record=rec_good,
        branches=branches,
        window=4,
        pad_token_id=0,
        device=device,
        parity_tol=1e-3,
        q0_recon_tol=1e-2,
    )
    assert fb_mode_nan_b == "chunked_kv_fallback"
    assert fb_diff_nan_b < 1e-4

    # 5. _select_parity_example_idx skips short Example 0 and picks Example 1 crossing sliding_window.
    picked_ei = probe_suffix_sets._select_parity_example_idx(
        example_x_fs=[[1] * 6, [1] * 14],
        example_branches=[[(0, 0, 10, 4)], [(2, 0, 11, 4)]],
        sliding_window=12,
    )
    assert picked_ei == 1


@pytest.mark.parametrize("use_bos", [True, False])
def test_reconstruct_fs_prompt_ids_matches_cache_sets_and_llama_punctuation(use_bos: bool) -> None:
    """Reconstructed 4-shot prompt IDs match cache_sets.py even when tokenizer defaults to space cleanup."""
    tok = _ExactAsciiTokenizer(use_bos=use_bos, default_cleanup_spaces=True)
    model = _make_tiny_qwen3(seed=404, vocab_size=140)
    exemplars = [
        {"question": "1+1 ?", "reasoning": "1+1=2 . \\boxed{2}", "answer": "2"},
    ]
    examples = [
        {
            "question": "Let S = { 1 , 2 , 3 } . Find n ! where n = 5 .",
            "reasoning": "5 ! = 120 , \\boxed{120} .",
            "answer": "120",
            "target_text": format_target("5 ! = 120 , \\boxed{120} .", "120"),
        }
    ]
    records, _ = build_set_cache(
        model=model,
        tokenizer=tok,
        examples=examples,
        exemplars=exemplars,
        max_target_tokens=128,
        max_fs_seq_len=512,
        batch_size=1,
        k_alt=4,
        inspect_n=0,
        device="cpu",
        log_every=0,
    )
    rec = records[0]
    fs_prefix_str = build_few_shot_prefix(exemplars)
    recon_x_fs = probe_suffix_sets.reconstruct_fs_prompt_ids(
        rec["prompt_zs_ids"].tolist(),
        fs_prefix_str=fs_prefix_str,
        tokenizer=tok,
    )
    expected_tok = tokenize_pair(
        tok,
        f"{fs_prefix_str}{format_prompt_suffix(examples[0]['question'])}",
        examples[0]["target_text"],
    )
    expected_x_fs = expected_tok["input_ids"][: expected_tok["prompt_len"]]
    assert recon_x_fs == expected_x_fs

    gold_logp, _, _ = probe_suffix_sets.score_example_packed_tree(
        model=model,
        x_fs=recon_x_fs,
        y_star=rec["target_ids"].tolist(),
        branches=[],
        window=4,
        device=torch.device("cpu"),
    )
    q0_diff = float((torch.exp(gold_logp) - rec["q0_probs"].float()).abs().max().item())
    assert q0_diff < 1e-3


def test_bayes_preserves_exact_prefix_odds_and_untouched_rows_when_log_lambda_zero() -> None:
    """With log_lambda == 0, bayes preserves exact prefix odds AND untouched rows (t == T-1, zero-branch)."""
    # t = 2 (T - 1) is NOT forced singleton (id=30, force_singleton_ids=[2]) and has competing alt 31.
    rec = _synthetic_record_for_rules(
        target_ids=[10, 20, 30],
        q0_vals=[0.30, 0.85, 0.30],
        alt_ids_rows=[
            [11, 12, 13, 14],
            [21, 22, 23, 24],
            [31, 32, 33, 34],
        ],
        alt_scores_rows=[
            [0.40, 0.15, 0.02, 0.01],  # evaluated: 11 & 12 admitted; 13 & 14 sub-threshold
            [0.03, 0.02, 0.01, 0.01],  # singleton (untouched)
            [0.50, 0.04, 0.01, 0.00],  # t == T - 1 (untouched)
        ],
        max_score_vals=[0.40, 0.85, 0.50],
    )
    rec_zero_branches = _synthetic_record_for_rules(
        target_ids=[40, 41],
        q0_vals=[0.80, 0.30],
        alt_ids_rows=[[42, 43], [44, 45]],
        alt_scores_rows=[[0.02, 0.01], [0.50, 0.01]],
        max_score_vals=[0.80, 0.50],
    )
    branches = probe_suffix_sets.collect_example_branches(
        rec,
        window=4,
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=4,
        force_singleton_ids=[2],
    )
    assert branches == [(0, 0, 11, 2), (0, 1, 12, 2)]

    raw_deltas = {
        "example_idx": torch.tensor([0, 0], dtype=torch.int32),
        "token_pos": torch.tensor([0, 0], dtype=torch.int32),
        "col_idx": torch.tensor([0, 1], dtype=torch.int16),
        "alt_token_id": torch.tensor([11, 12], dtype=torch.int32),
        "suffix_len": torch.tensor([2, 2], dtype=torch.int16),
        "delta_logp": torch.zeros((2, 4), dtype=torch.float16),
    }

    out_list = probe_suffix_sets.apply_suffix_rule(
        [rec, rec_zero_branches],
        raw_deltas,
        rule="bayes",
        window_sub=4,
    )
    out0, out1 = out_list[0], out_list[1]

    # Evaluated row 0: exact prefix probabilities preserved, sub-threshold cols 2 & 3 strictly zeroed.
    assert abs(float(out0["q0_probs"][0].item()) - 0.30) < 1e-3
    assert abs(float(out0["fs_blind"]["alt_scores"][0, 0].item()) - 0.40) < 1e-3
    assert abs(float(out0["fs_blind"]["alt_scores"][0, 1].item()) - 0.15) < 1e-3
    assert float(out0["fs_blind"]["alt_scores"][0, 2].item()) == 0.0
    assert float(out0["fs_blind"]["alt_scores"][0, 3].item()) == 0.0

    # Untouched row t == T - 1 (row 2) and untouched zero-branch record MUST remain intact!
    assert torch.equal(out0["fs_blind"]["alt_scores"][2], rec["fs_blind"]["alt_scores"][2])
    assert torch.equal(out0["fs_blind"]["max_score"][2], rec["fs_blind"]["max_score"][2])
    assert torch.equal(out1["fs_blind"]["alt_scores"], rec_zero_branches["fs_blind"]["alt_scores"])

    # Materialized sets & weights across ALL rows (including t == T - 1) must match prefix identically.
    s_pre, w_pre = materialize_token_sets(
        target_ids=rec["target_ids"],
        alt_ids=rec["fs_blind"]["alt_ids"],
        alt_scores=rec["fs_blind"]["alt_scores"],
        max_score=rec["fs_blind"]["max_score"],
        y_scores=rec["q0_probs"],
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=4,
        force_singleton_ids=[2],
        return_weights=True,
    )
    s_post, w_post = materialize_token_sets(
        target_ids=out0["target_ids"],
        alt_ids=out0["fs_blind"]["alt_ids"],
        alt_scores=out0["fs_blind"]["alt_scores"],
        max_score=out0["fs_blind"]["max_score"],
        y_scores=out0["q0_probs"],
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=4,
        force_singleton_ids=[2],
        return_weights=True,
    )
    assert torch.equal(s_pre, s_post)
    assert torch.allclose(w_pre, w_post, atol=1e-3)


def test_bayes_4nat_clash_collapses_alt_and_restores_gold_mode() -> None:
    """With p_fs(y*)=0.05, p_fs(u)=0.50, a -4.0 nat clash collapses u and restores y* as mode."""
    rec = _synthetic_record_for_rules(
        target_ids=[10, 20, 30, 40, 2],
        q0_vals=[0.05, 0.05, 0.90, 0.90, 0.95],
        alt_ids_rows=[
            [11, 12, 13],  # pos 0: 11 clashes (-4 nats), 12 is sub-threshold (0.04)
            [21, 22, 23],  # pos 1: 21 clashes (-4 nats), 22 survives (0 nats)
            [31, 32, 33],
            [41, 42, 43],
            [51, 52, 53],
        ],
        alt_scores_rows=[
            [0.50, 0.04, 0.01],
            [0.50, 0.30, 0.01],
            [0.01, 0.01, 0.01],
            [0.01, 0.01, 0.01],
            [0.01, 0.01, 0.01],
        ],
        max_score_vals=[0.50, 0.50, 0.90, 0.90, 0.95],
    )
    raw_deltas = {
        "example_idx": torch.tensor([0, 0, 0], dtype=torch.int32),
        "token_pos": torch.tensor([0, 1, 1], dtype=torch.int32),
        "col_idx": torch.tensor([0, 0, 1], dtype=torch.int16),
        "alt_token_id": torch.tensor([11, 21, 22], dtype=torch.int32),
        "suffix_len": torch.tensor([4, 3, 3], dtype=torch.int16),
        "delta_logp": torch.tensor(
            [
                [-1.0, -1.0, -1.0, -1.0],
                [-2.0, -1.0, -1.0, 0.0],
                [0.0, 0.0, 0.0, 0.0],
            ],
            dtype=torch.float16,
        ),
    }

    out = probe_suffix_sets.apply_suffix_rule([rec], raw_deltas, rule="bayes", window_sub=4)[0]

    # Pos 0 exact analytical posterior:
    p_y_init = float(rec["q0_probs"][0].item())
    p_u_init = float(rec["fs_blind"]["alt_scores"][0, 0].item())
    r_t = 1.0 - p_y_init - p_u_init
    lam = math.exp(-4.0)
    z_t = p_y_init + p_u_init * lam + r_t
    assert abs(float(out["q0_probs"][0].item()) - (p_y_init / z_t)) < 1e-3
    assert abs(float(out["fs_blind"]["alt_scores"][0, 0].item()) - (p_u_init * lam / z_t)) < 1e-3
    assert float(out["q0_probs"][0].item()) > float(out["fs_blind"]["alt_scores"][0, 0].item())
    assert abs(float(out["fs_blind"]["max_score"][0].item()) - float(out["q0_probs"][0].item())) < 1e-3
    assert float(out["fs_blind"]["alt_scores"][0, 1].item()) == 0.0

    # Pos 1: surviving synonym 22 jumps above 0.50 and updates max_score cleanly.
    p_y1 = float(rec["q0_probs"][1].item())
    p_u21 = float(rec["fs_blind"]["alt_scores"][1, 0].item())
    p_u22 = float(rec["fs_blind"]["alt_scores"][1, 1].item())
    z1 = p_y1 + p_u21 * lam + p_u22 * 1.0 + max(0.0, 1.0 - p_y1 - p_u21 - p_u22)
    assert abs(float(out["fs_blind"]["alt_scores"][1, 1].item()) - (p_u22 / z1)) < 1e-3
    assert abs(float(out["fs_blind"]["max_score"][1].item()) - (p_u22 / z1)) < 1e-3

    # Under tau_abs=0.05, pos 0 collapses to singleton {10}; pos 1 retains only {20, 22}.
    s_ids, s_weights = materialize_token_sets(
        target_ids=out["target_ids"],
        alt_ids=out["fs_blind"]["alt_ids"],
        alt_scores=out["fs_blind"]["alt_scores"],
        max_score=out["fs_blind"]["max_score"],
        y_scores=out["q0_probs"],
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=4,
        force_singleton_ids=[2],
        return_weights=True,
    )
    assert s_ids[0].tolist() == [10, -1, -1, -1]
    assert s_weights[0].tolist() == [1.0, 0.0, 0.0, 0.0]
    assert s_ids[1].tolist() == [20, 22, -1, -1]


def test_apply_suffix_rule_validation_edge_cases_and_duplicate_filter() -> None:
    """Rejects NaN/Inf deltas, bad clamp/indices/duplicates; filter zeroes duplicate alt_ids columns."""
    rec = _synthetic_record_for_rules(
        target_ids=[10, 20, 2],
        q0_vals=[0.30, 0.90, 0.95],
        alt_ids_rows=[[11, 11, 12], [21, 22, 23], [31, 32, 33]],
        alt_scores_rows=[[0.40, 0.20, 0.01], [0.01, 0.01, 0.01], [0.01, 0.01, 0.01]],
        max_score_vals=[0.40, 0.90, 0.95],
    )
    good_raw = {
        "example_idx": torch.tensor([0], dtype=torch.int32),
        "token_pos": torch.tensor([0], dtype=torch.int32),
        "col_idx": torch.tensor([0], dtype=torch.int16),
        "alt_token_id": torch.tensor([11], dtype=torch.int32),
        "suffix_len": torch.tensor([2], dtype=torch.int16),
        "delta_logp": torch.tensor([[-4.0, 0.0]], dtype=torch.float16),
    }

    # Duplicate alt_id=11 in cols 0 and 1 must BOTH be zeroed by hard filter.
    filtered = probe_suffix_sets.apply_suffix_rule(
        [rec], good_raw, rule="filter", window_sub=2, gamma=0.10
    )[0]
    assert float(filtered["fs_blind"]["alt_scores"][0, 0].item()) == 0.0
    assert float(filtered["fs_blind"]["alt_scores"][0, 1].item()) == 0.0
    s_f = materialize_token_sets(
        target_ids=filtered["target_ids"],
        alt_ids=filtered["fs_blind"]["alt_ids"],
        alt_scores=filtered["fs_blind"]["alt_scores"],
        max_score=filtered["fs_blind"]["max_score"],
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=4,
    )
    assert s_f[0].tolist() == [10, -1, -1, -1]

    # Exact lam == gamma boundary (gamma=0.0 keeps everything).
    kept_zero_gamma = probe_suffix_sets.apply_suffix_rule(
        [rec], good_raw, rule="filter", window_sub=2, gamma=0.0
    )[0]
    assert abs(float(kept_zero_gamma["fs_blind"]["alt_scores"][0, 0].item()) - 0.40) < 1e-3

    # Non-finite deltas rejected for both bayes and filter.
    for bad_delta in (
        torch.tensor([[float("nan"), 0.0]], dtype=torch.float16),
        torch.tensor([[float("inf"), 0.0]], dtype=torch.float16),
        torch.tensor([[float("inf"), float("-inf")]], dtype=torch.float16),
    ):
        bad_raw = {**good_raw, "delta_logp": bad_delta}
        for rule, gamma in (("bayes", None), ("filter", 0.10)):
            with pytest.raises(ValueError, match="non-finite"):
                probe_suffix_sets.apply_suffix_rule([rec], bad_raw, rule=rule, window_sub=2, gamma=gamma)

    # Non-finite q0_probs rejected.
    bad_rec = {**rec, "q0_probs": torch.tensor([float("nan"), 0.9, 0.95], dtype=torch.float16)}
    with pytest.raises(ValueError, match="non-finite"):
        probe_suffix_sets.apply_suffix_rule([bad_rec], good_raw, rule="bayes", window_sub=2)

    # Overflowing clamp rejected.
    for bad_clamp in (1000.0, float("inf")):
        with pytest.raises(ValueError, match="log_lambda_clamp_max"):
            probe_suffix_sets.apply_suffix_rule(
                [rec], good_raw, rule="bayes", window_sub=2, log_lambda_clamp_max=bad_clamp
            )

    # Negative col_idx, OOB col_idx, duplicate branch, and mismatched tensor lengths rejected.
    with pytest.raises(ValueError, match="negative col_idx"):
        probe_suffix_sets.apply_suffix_rule(
            [rec], {**good_raw, "col_idx": torch.tensor([-1], dtype=torch.int16)}, rule="bayes", window_sub=2
        )
    with pytest.raises(ValueError, match="out of bounds"):
        probe_suffix_sets.apply_suffix_rule(
            [rec], {**good_raw, "col_idx": torch.tensor([3], dtype=torch.int16)}, rule="bayes", window_sub=2
        )
    dup_raw = {
        "example_idx": torch.tensor([0, 0], dtype=torch.int32),
        "token_pos": torch.tensor([0, 0], dtype=torch.int32),
        "col_idx": torch.tensor([0, 0], dtype=torch.int16),
        "alt_token_id": torch.tensor([11, 11], dtype=torch.int32),
        "suffix_len": torch.tensor([2, 2], dtype=torch.int16),
        "delta_logp": torch.zeros((2, 2), dtype=torch.float16),
    }
    with pytest.raises(ValueError, match="Duplicate"):
        probe_suffix_sets.apply_suffix_rule([rec], dup_raw, rule="bayes", window_sub=2)
    misaligned = {**good_raw, "delta_logp": torch.zeros((2, 2), dtype=torch.float16)}
    with pytest.raises(ValueError, match="does not match"):
        probe_suffix_sets.apply_suffix_rule([rec], misaligned, rule="bayes", window_sub=2)


def test_hard_filter_and_subwindow_slicing_and_clamp() -> None:
    """Hard filter zeroes candidates with lambda < gamma, respects W_sub, and clamps log_lambda."""
    rec = _synthetic_record_for_rules(
        target_ids=[10, 20, 30, 40, 50, 60, 70, 80, 2],
        q0_vals=[0.40] * 9,
        alt_ids_rows=[[11, 12, 13]] + [[21, 22, 23]] * 8,
        alt_scores_rows=[[0.30, 0.20, 0.08]] + [[0.01, 0.01, 0.01]] * 8,
        max_score_vals=[0.40] * 9,
    )
    raw_deltas = {
        "example_idx": torch.tensor([0, 0, 0], dtype=torch.int32),
        "token_pos": torch.tensor([0, 0, 0], dtype=torch.int32),
        "col_idx": torch.tensor([0, 1, 2], dtype=torch.int16),
        "alt_token_id": torch.tensor([11, 12, 13], dtype=torch.int32),
        "suffix_len": torch.tensor([8, 8, 8], dtype=torch.int16),
        "delta_logp": torch.tensor(
            [
                [-0.125, -0.125, -0.125, -0.125, -0.5, -0.5, -0.5, -0.5],
                [-0.375, -0.375, -0.375, -0.375, 0.0, 0.0, 0.0, 0.0],
                [5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0, 5.0],
            ],
            dtype=torch.float16,
        ),
    }

    f_g010 = probe_suffix_sets.apply_suffix_rule(
        [rec], raw_deltas, rule="filter", window_sub=8, gamma=0.10
    )[0]
    assert torch.equal(f_g010["q0_probs"], rec["q0_probs"])
    assert torch.equal(f_g010["fs_blind"]["max_score"], rec["fs_blind"]["max_score"])
    assert float(f_g010["fs_blind"]["alt_scores"][0, 0].item()) == 0.0
    assert abs(float(f_g010["fs_blind"]["alt_scores"][0, 1].item()) - 0.20) < 1e-3
    assert abs(float(f_g010["fs_blind"]["alt_scores"][0, 2].item()) - 0.08) < 1e-3

    f_g025 = probe_suffix_sets.apply_suffix_rule(
        [rec], raw_deltas, rule="filter", window_sub=8, gamma=0.25
    )[0]
    assert float(f_g025["fs_blind"]["alt_scores"][0, 0].item()) == 0.0
    assert float(f_g025["fs_blind"]["alt_scores"][0, 1].item()) == 0.0
    assert abs(float(f_g025["fs_blind"]["alt_scores"][0, 2].item()) - 0.08) < 1e-3

    f_w4_g025 = probe_suffix_sets.apply_suffix_rule(
        [rec], raw_deltas, rule="filter", window_sub=4, gamma=0.25
    )[0]
    assert abs(float(f_w4_g025["fs_blind"]["alt_scores"][0, 0].item()) - 0.30) < 1e-3
    assert float(f_w4_g025["fs_blind"]["alt_scores"][0, 1].item()) == 0.0

    b_w8 = probe_suffix_sets.apply_suffix_rule([rec], raw_deltas, rule="bayes", window_sub=8)[0]
    assert torch.isfinite(b_w8["q0_probs"]).all()
    assert torch.isfinite(b_w8["fs_blind"]["alt_scores"]).all()
    assert float(b_w8["fs_blind"]["alt_scores"][0, 2].item()) > 0.99


def test_cpu_sweep_cli_from_raw_deltas_and_dropin_readers(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """End-to-end --from_raw_deltas CLI, stricter/looser overrides, CWD move, and drop-in readers."""
    tok = _ExactAsciiTokenizer(use_bos=True)
    t_ids = [3 + ord(c) for c in "1+2=3, so 1+2=3."] + [2]
    t_len = len(t_ids)
    k_alt = 4
    alt_ids = torch.full((t_len, k_alt), -1, dtype=torch.int32)
    alt_scores = torch.zeros((t_len, k_alt), dtype=torch.float16)
    q0 = torch.full((t_len,), 0.85, dtype=torch.float16)
    max_sc = torch.full((t_len,), 0.85, dtype=torch.float16)

    # Pos 0 ('1'): wrong number alt '2' (0.60 vs 0.10), clashes (-4 nats).
    alt_ids[0, 0] = 3 + ord("2")
    alt_scores[0, 0] = 0.60
    q0[0] = 0.10
    max_sc[0] = 0.60
    # Pos 1 ('+'): wrong op '-' (0.35 vs 0.40), clashes (-3 nats).
    alt_ids[1, 0] = 3 + ord("-")
    alt_scores[1, 0] = 0.35
    q0[1] = 0.40
    max_sc[1] = 0.40
    # Pos 6 (' '): benign alt ',' (0.30 vs 0.50), compatible (0 nats).
    alt_ids[6, 0] = 3 + ord(",")
    alt_scores[6, 0] = 0.30
    q0[6] = 0.50
    max_sc[6] = 0.50

    rec = {
        "prompt_zs_ids": torch.tensor(
            tok.encode("Problem:\n1+2?\nSolution:\n", add_special_tokens=True), dtype=torch.int32
        ),
        "target_ids": torch.tensor(t_ids, dtype=torch.int32),
        "q0_probs": q0,
        "fs_blind": {"alt_ids": alt_ids, "alt_scores": alt_scores, "max_score": max_sc},
        "fs_priv": {"alt_ids": alt_ids.clone(), "alt_scores": alt_scores.clone(), "max_score": max_sc.clone()},
        "fs_overlap": {"alt_ids": alt_ids.clone(), "alt_scores": alt_scores.clone(), "max_score": max_sc.clone()},
    }

    src_dir = tmp_path / "src_probe"
    src_dir.mkdir()
    base_pt = src_dir / "sets_tiny-model_n1_prefix_base.pt"
    raw_pt = src_dir / "raw_suffix_deltas_tiny-model_n1_w8.pt"

    torch.save(
        {"metadata": {"model_id": "synthetic/tiny-model", "eos_token_id": 2}, "records": [rec]},
        base_pt,
    )
    torch.save(
        {
            "metadata": {
                "model_id": "synthetic/tiny-model",
                "model_tag": "tiny-model",
                # Intentionally store a relative path that fails from another CWD unless sibling fallback works!
                "baseline_slice_path": "nonexistent_dir/sets_tiny-model_n1_prefix_base.pt",
                "num_examples": 1,
                "window": 8,
                "tau_abs": 0.05,
                "tau_rel": 0.25,
                "k_max": 4,
                "scorer_mode": "packed_tree",
                "parity_max_abs_diff": 0.0,
                "q0_recon_max_abs_diff": None,
                "num_branches": 3,
            },
            "example_idx": torch.tensor([0, 0, 0], dtype=torch.int32),
            "token_pos": torch.tensor([0, 1, 6], dtype=torch.int32),
            "col_idx": torch.tensor([0, 0, 0], dtype=torch.int16),
            "alt_token_id": torch.tensor([3 + ord("2"), 3 + ord("-"), 3 + ord(",")], dtype=torch.int32),
            "suffix_len": torch.tensor([8, 8, 8], dtype=torch.int16),
            "delta_logp": torch.tensor(
                [
                    [-1.0, -1.0, -1.0, -1.0, 0.0, 0.0, 0.0, 0.0],
                    [-0.5, -0.5, -0.5, -0.5, -0.5, -0.5, 0.0, 0.0],
                    [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
                ],
                dtype=torch.float16,
            ),
        },
        raw_pt,
    )

    monkeypatch.setattr(probe_suffix_sets.AutoTokenizer, "from_pretrained", lambda _mid: tok)
    other_cwd = tmp_path / "elsewhere"
    other_cwd.mkdir()
    monkeypatch.chdir(other_cwd)

    out_dir = tmp_path / "sweep_out"
    # 1. Run --from_raw_deltas with a stricter override (--tau_abs 0.10 --k_max 3).
    probe_suffix_sets.main(
        [
            "--from_raw_deltas",
            str(raw_pt),
            "--output_dir",
            str(out_dir),
            "--tau_abs",
            "0.10",
            "--k_max",
            "3",
        ]
    )
    js_path = out_dir / "suffix_probe_tiny-model_n1.json"
    summary = json.loads(js_path.read_text(encoding="utf-8"))
    assert summary["tau_abs"] == 0.10
    assert summary["k_max"] == 3
    assert summary["raw_metadata"]["q0_recon_max_abs_diff"] is None
    assert list(summary["variants"].keys()) == [
        "prefix_base",
        "bayes_w4",
        "bayes_w8",
        "filter_w8_g010",
        "filter_w8_g025",
    ]
    assert summary["variants"]["prefix_base"]["number_nonsing_rate"] > 0.0
    assert summary["variants"]["bayes_w8"]["number_nonsing_rate"] == 0.0
    assert summary["variants"]["bayes_w8"]["math_op_nonsing_rate"] == 0.0
    assert summary["variants"]["bayes_w8"]["gold_dom_open_ty000"] == 0.0

    # 2. Drop-in compatibility: fs_blind works everywhere; stale fs_overlap is stripped & fails fast.
    bayes_pt = out_dir / "sets_tiny-model_n1_bayes_w8.pt"
    loaded = torch.load(bayes_pt, map_location="cpu", weights_only=False)
    recs = loaded["records"]
    assert "fs_overlap" not in recs[0]
    assert "fs_priv" not in recs[0]
    expected_mean_q0 = float(recs[0]["q0_probs"].to(dtype=torch.float64).mean().item())
    assert abs(float(loaded["metadata"]["mean_q0"]) - expected_mean_q0) < 1e-6

    with pytest.raises(ValueError, match="fs_overlap"):
        train.prepare_training_records(
            recs, mode="set_kd", set_source="fs_overlap", k_max=3, force_singleton_ids=[2]
        )
    prepared, diag = train.prepare_training_records(
        recs, mode="set_kd", set_source="fs_blind", tau_abs=0.10, k_max=3, tau_y=0.05, force_singleton_ids=[2]
    )
    assert len(prepared) == 1 and diag is not None
    assert len(calibrate_gates.sweep_gate_grid(recs, set_source="fs_blind", k_max=3, force_singleton_ids=[2])) > 0
    assert analyze_token_sets.analyze_cache_source(recs, tokenizer=tok, set_source="fs_blind", k_max=3)["total_tokens"] == t_len
    assert inspect_cache.compute_cache_set_stats(recs, set_source="fs_blind", k_max=3)["total_target_tokens"] == t_len

    # 3. Looser overrides (--tau_abs 0.01 or --k_max 8) MUST raise ValueError.
    with pytest.raises(ValueError, match="looser"):
        probe_suffix_sets.main(["--from_raw_deltas", str(raw_pt), "--output_dir", str(out_dir), "--tau_abs", "0.01"])
    with pytest.raises(ValueError, match="exceeds"):
        probe_suffix_sets.main(["--from_raw_deltas", str(raw_pt), "--output_dir", str(out_dir), "--k_max", "8"])

    # 4. Short baseline slice (0 records < num_examples=1) MUST raise ValueError.
    short_pt = tmp_path / "short.pt"
    torch.save({"metadata": {"model_id": "synthetic/tiny-model"}, "records": []}, short_pt)
    with pytest.raises(ValueError, match="fewer than"):
        probe_suffix_sets.main(
            ["--from_raw_deltas", str(raw_pt), "--baseline_slice", str(short_pt), "--output_dir", str(out_dir)]
        )


def test_empty_records_zero_branches_sweep_specs_and_analyze_dedup(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Empty records, zero-branch JSON safety, _parse_sweep_specs errors, and analyze_token_sets parity."""
    tok = _ExactAsciiTokenizer(use_bos=True)

    # Empty records do not crash evaluate_variant_metrics.
    empty_m = probe_suffix_sets.evaluate_variant_metrics(
        [], tokenizer=tok, tau_abs=0.05, tau_rel=0.25, k_max=4, force_singleton_ids=[2]
    )
    assert empty_m["total_tokens"] == 0
    assert empty_m["top_pairs"] == []

    # Empty cache rejected early in GPU main() before model load; NaN tau_abs rejected.
    empty_pt = tmp_path / "empty.pt"
    torch.save({"metadata": {"model_id": "synthetic/tiny-model"}, "records": []}, empty_pt)
    with pytest.raises(ValueError, match="0 records"):
        probe_suffix_sets.main(["--cache_path", str(empty_pt), "--output_dir", str(tmp_path / "out")])
    with pytest.raises(ValueError, match="--tau_abs"):
        probe_suffix_sets.main(
            ["--cache_path", str(empty_pt), "--tau_abs", "nan", "--output_dir", str(tmp_path / "out")]
        )

    # _parse_sweep_specs validation.
    with pytest.raises(ValueError, match="outside valid range"):
        probe_suffix_sets._parse_sweep_specs(["bayes:0"], max_window=8)
    with pytest.raises(ValueError, match="outside valid range"):
        probe_suffix_sets._parse_sweep_specs(["bayes:16"], max_window=8)
    with pytest.raises(ValueError, match="gamma"):
        probe_suffix_sets._parse_sweep_specs(["filter:8:-0.1"], max_window=8)
    with pytest.raises(ValueError, match="Duplicate"):
        probe_suffix_sets._parse_sweep_specs(["filter:8:0.1", "filter:8:0.10"], max_window=8)

    # Record with BOTH duplicate alt_ids at pos 0 AND an above-threshold (0.40) competing alt on EOS (pos 1)!
    rec_dup = _synthetic_record_for_rules(
        target_ids=[3 + ord("1"), 2],
        q0_vals=[0.30, 0.50],
        alt_ids_rows=[[3 + ord("2"), 3 + ord("2"), -1], [3 + ord("3"), -1, -1]],
        alt_scores_rows=[[0.40, 0.20, 0.0], [0.40, 0.0, 0.0]],
        max_score_vals=[0.40, 0.50],
    )
    zero_raw = {
        "metadata": {
            "scorer_mode": "packed_tree",
            "parity_max_abs_diff": 0.0,
            "q0_recon_max_abs_diff": float("nan"),
            "num_branches": 0,
        },
        "example_idx": torch.empty((0,), dtype=torch.int32),
        "token_pos": torch.empty((0,), dtype=torch.int32),
        "col_idx": torch.empty((0,), dtype=torch.int16),
        "alt_token_id": torch.empty((0,), dtype=torch.int32),
        "suffix_len": torch.empty((0,), dtype=torch.int16),
        "delta_logp": torch.empty((0, 4), dtype=torch.float16),
    }
    probe_suffix_sets.run_cpu_sweep_and_save(
        base_records=[rec_dup],
        base_meta={"model_id": "synthetic/tiny-model", "eos_token_id": 2},
        raw_deltas=zero_raw,
        tokenizer=tok,
        output_dir=tmp_path / "zero_out",
        model_tag="tiny",
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=4,
        force_singleton_ids=[2],
    )
    raw_json_text = (tmp_path / "zero_out" / "suffix_probe_tiny_n1.json").read_text(encoding="utf-8")
    assert "NaN" not in raw_json_text

    # analyze_cache_source must deduplicate duplicate alt_ids AND force EOS singleton when requested!
    cat_unforced = analyze_token_sets.analyze_cache_source(
        [rec_dup], tokenizer=tok, set_source="fs_blind", tau_abs=0.05, tau_rel=0.25, k_max=4
    )
    assert cat_unforced["by_y_category"]["eos_special"]["non_singleton_rate"] == 1.0

    cat_forced = analyze_token_sets.analyze_cache_source(
        [rec_dup],
        tokenizer=tok,
        set_source="fs_blind",
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=4,
        force_singleton_ids=[2],
    )
    grid = calibrate_gates.sweep_gate_grid(
        [rec_dup],
        set_source="fs_blind",
        tau_abs=0.05,
        tau_rel=0.25,
        k_max=4,
        tau_y_values=(0.0,),
        alpha_y_values=(0.0,),
        force_singleton_ids=[2],
    )[0]
    assert cat_forced["by_y_category"]["eos_special"]["non_singleton_rate"] == 0.0
    assert cat_forced["mean_set_size"] == pytest.approx(grid["mean_set_size"], abs=1e-6)
    assert cat_forced["number_to_number_alts"] == 1

    # analyze_token_sets.main() CLI must also automatically force EOS singleton!
    eos_pt = tmp_path / "eos_check.pt"
    eos_json = tmp_path / "eos_check.json"
    torch.save(
        {"metadata": {"model_id": "synthetic/tiny-model", "eos_token_id": 2}, "records": [rec_dup]},
        eos_pt,
    )
    monkeypatch.setattr(analyze_token_sets.AutoTokenizer, "from_pretrained", lambda _mid: tok)
    analyze_token_sets.main(
        ["--cache_paths", str(eos_pt), "--sources", "fs_blind", "--k_max", "4", "--json_out", str(eos_json)]
    )
    cli_res = json.loads(eos_json.read_text(encoding="utf-8"))["tiny-model"]["fs_blind"]
    assert cli_res["by_y_category"]["eos_special"]["non_singleton_rate"] == 0.0
    assert cli_res["mean_set_size"] == pytest.approx(grid["mean_set_size"], abs=1e-6)
