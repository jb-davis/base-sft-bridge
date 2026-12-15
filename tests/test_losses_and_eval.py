"""CPU tests for SFT/DFT/DFT-Bridge losses, tiny Qwen3 pipeline, and math/MMLU-Pro eval."""

from __future__ import annotations

from pathlib import Path

import pytest
import torch
import torch.nn.functional as F
from transformers import Qwen3Config, Qwen3ForCausalLM

from scripts.cache_q0 import build_q0_cache
from scripts.eval_benchmarks import (
    _clean_generated_text,
    render_summary_markdown,
    select_stratified_mmlu_pro,
)
from scripts.train import collate_cached_batch, train_loop
from src.eval_utils import (
    extract_mmlu_choice,
    format_mmlu_pro_question,
    grade_math_response,
    grade_mmlu_pro_response,
    sanitize_math_string,
    summarize_eval_results,
    verify_math_answer,
)
from src.formatting import format_target
from src.losses import compute_weighted_sft_loss


class _TinyByteTokenizer:
    """Minimal byte-level tokenizer for fast offline CPU pipeline smoke tests."""

    eos_token_id = 1
    pad_token_id = 0
    bos_token_id = 2

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [3 + (b % 250) for b in text.encode("utf-8")]
        if add_special_tokens:
            return [self.bos_token_id] + ids
        return ids


def _make_tiny_qwen3(seed: int = 0) -> Qwen3ForCausalLM:
    torch.manual_seed(seed)
    config = Qwen3Config(
        vocab_size=256,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        max_position_embeddings=512,
        eos_token_id=1,
        pad_token_id=0,
        bos_token_id=2,
    )
    return Qwen3ForCausalLM(config)


def test_compute_weighted_sft_loss_values_and_token_normalization():
    torch.manual_seed(7)
    bsz, seq_len, vocab = 2, 8, 32
    logits = torch.randn(bsz, seq_len, vocab, requires_grad=True)
    labels = torch.tensor(
        [
            [-100, -100, -100, 3, 5, 7, 1, -100],
            [-100, -100, 2, 4, 6, 8, 10, 1],
        ],
        dtype=torch.long,
    )
    q0_probs = torch.tensor(
        [
            [0.0, 0.0, 0.0, 0.80, 0.60, 0.40, 0.90, 0.0],
            [0.0, 0.0, 0.75, 0.50, 0.25, 0.95, 0.10, 0.85],
        ],
        dtype=torch.float32,
    )

    shift_logits = logits[:, :-1, :].detach()
    shift_labels = labels[:, 1:]
    shift_q0 = q0_probs[:, 1:]
    mask = shift_labels != -100
    n_tokens = mask.sum().item()

    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logp = log_probs.gather(-1, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    p_zs = token_logp.exp()

    expected_sft = -(token_logp * mask).sum() / n_tokens
    expected_dft = -(p_zs * token_logp * mask).sum() / n_tokens
    w_bridge = p_zs + (1.0 - p_zs) * shift_q0
    expected_bridge = -(w_bridge * token_logp * mask).sum() / n_tokens

    loss_sft, m_sft = compute_weighted_sft_loss(logits, labels, q0_probs, mode="sft")
    loss_dft, m_dft = compute_weighted_sft_loss(logits, labels, q0_probs, mode="dft")
    loss_br, m_br = compute_weighted_sft_loss(logits, labels, q0_probs, mode="dft_bridge")

    assert torch.allclose(loss_sft, expected_sft, atol=1e-6)
    assert torch.allclose(loss_dft, expected_dft, atol=1e-6)
    assert torch.allclose(loss_br, expected_bridge, atol=1e-6)

    # Strict token-count normalization (NOT w.sum()): since 0 < p_zs < w_bridge < 1,
    # loss_dft < loss_br < loss_sft strictly.
    assert loss_dft.item() < loss_br.item() < loss_sft.item()
    assert m_sft["mean_weight"] == pytest.approx(1.0, abs=1e-6)
    assert m_dft["mean_weight"] == pytest.approx(m_dft["mean_p_zs"], abs=1e-6)
    assert m_dft["mean_weight"] < m_br["mean_weight"] < 1.0
    assert m_sft["nll_unweighted"] == pytest.approx(loss_sft.item(), abs=1e-6)
    assert m_br["nll_unweighted"] == pytest.approx(loss_sft.item(), abs=1e-6)
    assert 0.0 <= m_dft["frac_weight_lt_005"] <= 1.0
    assert 0.0 <= m_br["frac_weight_lt_005"] <= 1.0


@pytest.mark.parametrize("mode", ["sft", "dft", "dft_bridge"])
def test_loss_weight_detachment_exact_gradient_and_tiny_qwen3_backward(mode: str):
    torch.manual_seed(11)
    model = _make_tiny_qwen3(seed=11)

    input_ids = torch.randint(3, 250, (2, 12), dtype=torch.long)
    labels = input_ids.clone()
    labels[:, :5] = -100
    q0_probs = torch.rand(2, 12, dtype=torch.float32) * 0.9 + 0.05
    q0_probs[:, :5] = 0.0

    # 1. Exact gradient check on logits to prove w is strictly stop-grad (detached).
    logits_leaf = torch.randn(2, 12, 256, requires_grad=True)
    loss, _ = compute_weighted_sft_loss(logits_leaf, labels, q0_probs, mode=mode)
    grad_actual = torch.autograd.grad(loss, logits_leaf)[0]

    logits_ref = logits_leaf.detach().clone().requires_grad_(True)
    shift_logits = logits_ref[:, :-1, :]
    shift_labels = labels[:, 1:]
    mask = (shift_labels != -100).float()
    log_probs = F.log_softmax(shift_logits, dim=-1)
    token_logp = log_probs.gather(-1, shift_labels.clamp(min=0).unsqueeze(-1)).squeeze(-1)
    with torch.no_grad():
        p_const = token_logp.exp()
        if mode == "sft":
            w_const = torch.ones_like(p_const)
        elif mode == "dft":
            w_const = p_const
        else:
            w_const = p_const + (1.0 - p_const) * q0_probs[:, 1:]
    loss_ref = -(w_const * token_logp * mask).sum() / mask.sum().clamp(min=1.0)
    grad_ref = torch.autograd.grad(loss_ref, logits_ref)[0]

    assert torch.allclose(grad_actual, grad_ref, atol=1e-6, rtol=1e-5)

    # 2. End-to-end forward/backward through tiny Qwen3ForCausalLM on CPU.
    model.zero_grad(set_to_none=True)
    out = model(input_ids=input_ids, use_cache=False)
    model_loss, metrics = compute_weighted_sft_loss(out.logits, labels, q0_probs, mode=mode)
    model_loss.backward()

    grad_norms = [
        p.grad.detach().norm().item()
        for p in model.parameters()
        if p.grad is not None
    ]
    assert len(grad_norms) > 0
    assert all(torch.isfinite(torch.tensor(g)) for g in grad_norms)
    assert any(g > 0.0 for g in grad_norms)
    assert metrics["nll_unweighted"] > 0.0


def test_tiny_qwen3_cache_and_3way_train_smoke(tmp_path: Path):
    tokenizer = _TinyByteTokenizer()
    base_model = _make_tiny_qwen3(seed=101)

    exemplars = [
        {
            "question": "Compute 1+1.",
            "reasoning": "1+1=2.",
            "answer": "2",
        }
    ]
    examples = [
        {
            "question": f"Compute {i}+1.",
            "target_text": format_target(f"{i}+1={i + 1}.", str(i + 1)),
        }
        for i in range(4)
    ]

    records, stats = build_q0_cache(
        model=base_model,
        tokenizer=tokenizer,
        examples=examples,
        exemplars=exemplars,
        max_target_tokens=256,
        max_fs_seq_len=512,
        batch_size=2,
        device="cpu",
        log_every=0,
    )
    assert len(records) == 4
    assert stats["n_examples_saved"] == 4
    assert 0.0 < stats["mean_q0"] < 1.0

    batch = collate_cached_batch(records[:2], pad_token_id=tokenizer.pad_token_id)
    assert batch["input_ids"].shape == batch["labels"].shape == batch["q0_probs"].shape

    for mode in ("sft", "dft", "dft_bridge"):
        model = _make_tiny_qwen3(seed=202)
        run_dir = tmp_path / mode
        telemetry = train_loop(
            model=model,
            records=records,
            pad_token_id=tokenizer.pad_token_id,
            mode=mode,
            output_dir=run_dir,
            lr=1e-3,
            global_batch_size=2,
            micro_batch_size=1,
            epochs=1,
            warmup_ratio=0.5,
            seed=42,
            log_every=1,
            gradient_checkpointing=True,
            device="cpu",
            save_final=True,
        )
        assert len(telemetry) == 2
        assert (run_dir / "train_metrics.jsonl").exists()
        assert (run_dir / "final").exists()


def test_math_verify_thin_space_fractions_and_grading():
    # Thin-space thousands separator sanitization
    assert sanitize_math_string(r"1\,000") == "1000"
    assert sanitize_math_string(r"1\,234\,567") == "1234567"
    assert sanitize_math_string(r"3\,x") == r"3\,x"

    # Math equivalence checks
    assert verify_math_answer(r"1\,000", "1000")
    assert verify_math_answer("1000", r"1\,000")
    assert verify_math_answer(r"\frac{1}{2}", "0.5")
    assert verify_math_answer(r"\frac{1+\sqrt{5}}{2}", r"(1+\sqrt{5})/2")
    assert verify_math_answer(r"\left( 3, \frac{\pi}{2} \right)", r"(3, \pi/2)")
    assert not verify_math_answer(r"\frac{1}{3}", "0.5")

    # Strict boxed vs unboxed lenient grading
    boxed_ok = grade_math_response(
        r"Multiply 500 by 2 to get \boxed{1\,000}.",
        "1000",
        num_gen_tokens=18,
    )
    assert boxed_ok["boxed_valid"] is True
    assert boxed_ok["strict_correct"] is True
    assert boxed_ok["acc"] is True
    assert boxed_ok["lenient_correct"] is True

    boxed_frac = grade_math_response(
        r"Compute directly: \frac{2}{4} = \boxed{\frac{1}{2}}.",
        "0.5",
        num_gen_tokens=12,
    )
    assert boxed_frac["boxed_valid"] is True
    assert boxed_frac["strict_correct"] is True
    assert boxed_frac["acc"] is True
    assert boxed_frac["lenient_correct"] is True

    prose_only = grade_math_response(
        "The final value simplifies to 1000.",
        r"1\,000",
        num_gen_tokens=10,
    )
    assert prose_only["boxed_valid"] is False
    assert prose_only["strict_correct"] is False
    assert prose_only["acc"] is False
    assert prose_only["lenient_correct"] is True

    summary = summarize_eval_results([boxed_ok, boxed_frac, prose_only])
    assert summary["acc"] == pytest.approx(2 / 3)
    assert summary["strict_acc"] == pytest.approx(2 / 3)
    assert summary["lenient_acc"] == pytest.approx(1.0)
    assert summary["boxed_valid_rate"] == pytest.approx(2 / 3)
    assert summary["mean_gen_tokens"] == pytest.approx((18 + 12 + 10) / 3)

    # Few-shot stop stripping trims extra generated turns cleanly
    raw_fs_sep = "We compute 2 + 2 = \\boxed{4}.\n\n---\n\nProblem:\nNext question"
    assert _clean_generated_text(raw_fs_sep) == "We compute 2 + 2 = \\boxed{4}."
    raw_fs_prob = "Therefore, \\boxed{7}.\n\nProblem:\nAnother problem\n\n---\n\nMore"
    assert _clean_generated_text(raw_fs_prob) == "Therefore, \\boxed{7}."


def test_mmlu_pro_formatting_grading_stratification_and_summary(tmp_path: Path):
    options = [f"opt_{i}" for i in range(10)]
    prompt_q = format_mmlu_pro_question("Which option is 9?", options)
    assert "A) opt_0" in prompt_q
    assert "J) opt_9" in prompt_q
    assert r"\boxed{}" in prompt_q

    assert extract_mmlu_choice("J", num_options=10, strict=True) == "J"
    assert extract_mmlu_choice(r"\boxed{C}", num_options=10, strict=True) == "C"
    assert extract_mmlu_choice("J", num_options=4, strict=True) is None
    assert extract_mmlu_choice("Therefore, the correct answer is (H).", num_options=10) == "H"

    strict_res = grade_mmlu_pro_response(
        r"Option J matches, so the answer is \boxed{J}.",
        gold_letter="J",
        num_options=10,
        num_gen_tokens=15,
    )
    assert strict_res["boxed_valid"] is True
    assert strict_res["strict_correct"] is True
    assert strict_res["acc"] is True
    assert strict_res["lenient_correct"] is True

    lenient_res = grade_mmlu_pro_response(
        "After checking all choices, the answer is G.",
        gold_letter="G",
        num_options=10,
        num_gen_tokens=11,
    )
    assert lenient_res["boxed_valid"] is False
    assert lenient_res["strict_correct"] is False
    assert lenient_res["acc"] is False
    assert lenient_res["lenient_correct"] is True

    # Stratified subset determinism & exact size
    class _FakeDataset:
        def __init__(self) -> None:
            self._rows = [
                {"question_id": i, "category": f"cat_{i % 5}"}
                for i in range(100)
            ]

        def __len__(self) -> int:
            return len(self._rows)

        def __getitem__(self, key):
            if key == "category":
                return [r["category"] for r in self._rows]
            return self._rows[key]

    fake_ds = _FakeDataset()
    sub1 = select_stratified_mmlu_pro(fake_ds, limit=25, seed=42)
    sub2 = select_stratified_mmlu_pro(fake_ds, limit=25, seed=42)
    assert sub1 == sub2
    assert len(sub1) == 25
    cat_counts = {f"cat_{k}": sum(1 for r in sub1 if r["category"] == f"cat_{k}") for k in range(5)}
    assert all(c == 5 for c in cat_counts.values())

    # Unified Markdown summary renderer
    (tmp_path / "base_0shot").mkdir()
    (tmp_path / "base_0shot" / "summary.json").write_text(
        '{"run_name": "base_0shot", "few_shot": false, "benchmarks": {"math500": {"acc": 0.1, "strict_acc": 0.1, "lenient_acc": 0.3, "boxed_valid_rate": 0.2, "mean_gen_tokens": 200.0, "n_samples": 1}}}',
        encoding="utf-8",
    )
    md = render_summary_markdown(tmp_path, benchmarks=("math500",))
    assert "base_0shot" in md
    assert "math500 (strict / lenient / boxed)" in md
    assert "10.0% / 30.0% / 20.0%" in md
    assert (tmp_path / "summary.md").exists()
