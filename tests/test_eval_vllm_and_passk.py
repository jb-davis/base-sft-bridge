"""CPU unit tests for unbiased pass@k, diversity metrics, memoized grading, and mocked vLLM eval."""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import pytest
import torch

import scripts.eval_benchmarks as eval_mod
import src.eval_utils as eval_utils
from src.eval_utils import (
    estimate_pass_at_k,
    grade_math_response,
    grade_math_samples_for_item,
    normalize_boxed_answer,
    pass_at_k_curve_ks,
    summarize_multisample_results,
)
from src.formatting import FEW_SHOT_STOP_SEQUENCES, format_few_shot_prompt


class _MockTokenizer:
    """Deterministic byte-level tokenizer matching HF encode/decode/call contracts."""

    eos_token_id = 1
    pad_token_id = 0
    bos_token_id = 2
    eos_token = "<eos>"
    pad_token = "<pad>"
    padding_side = "right"

    def encode(self, text: str, add_special_tokens: bool = True) -> list[int]:
        ids = [3 + (b % 250) for b in text.encode("utf-8")]
        if add_special_tokens:
            return [self.bos_token_id] + ids
        return ids

    def decode(self, token_ids: list[int], skip_special_tokens: bool = False) -> str:
        raw = bytes(
            (tid - 3) for tid in token_ids if tid >= 3
        )
        return raw.decode("utf-8", errors="replace")

    def __call__(
        self,
        prompts: list[str],
        return_tensors: str = "pt",
        padding: bool = True,
        add_special_tokens: bool = True,
    ) -> dict[str, torch.Tensor]:
        encoded = [self.encode(p, add_special_tokens=add_special_tokens) for p in prompts]
        max_len = max(len(x) for x in encoded)
        input_ids = torch.full((len(encoded), max_len), self.pad_token_id, dtype=torch.long)
        attn_mask = torch.zeros((len(encoded), max_len), dtype=torch.long)
        for i, seq in enumerate(encoded):
            if self.padding_side == "left":
                input_ids[i, max_len - len(seq) :] = torch.tensor(seq, dtype=torch.long)
                attn_mask[i, max_len - len(seq) :] = 1
            else:
                input_ids[i, : len(seq)] = torch.tensor(seq, dtype=torch.long)
                attn_mask[i, : len(seq)] = 1
        return {"input_ids": input_ids, "attention_mask": attn_mask}


def test_estimate_pass_at_k_exact_and_bounds():
    assert estimate_pass_at_k(16, 0, 1) == 0.0
    assert estimate_pass_at_k(16, 0, 16) == 0.0
    assert estimate_pass_at_k(16, 16, 1) == 1.0
    assert estimate_pass_at_k(16, 16, 16) == 1.0
    assert estimate_pass_at_k(10, 7, 4) == 1.0  # n - c = 3 < k = 4
    assert estimate_pass_at_k(16, 4, 1) == pytest.approx(0.25, rel=1e-12)
    assert estimate_pass_at_k(16, 4, 8) == pytest.approx(
        1.0 - math.comb(12, 8) / math.comb(16, 8), rel=1e-12
    )
    assert estimate_pass_at_k(16, 4, 8) == pytest.approx(25.0 / 26.0, rel=1e-12)

    # Numerically stable for large n without float overflow
    large_est = estimate_pass_at_k(5000, 500, 100)
    expected_large = 1.0 - math.comb(4500, 100) / math.comb(5000, 100)
    assert large_est == pytest.approx(expected_large, rel=1e-10)

    # Validation bounds including booleans and floats
    for bad_args in (
        (0, 0, 1),
        (4, 0, 0),
        (4, 0, 5),
        (4, -1, 1),
        (4, 5, 1),
        (True, 1, 1),
        (4, False, 1),
        (4, 1, True),
        (4.0, 2, 2),
        (4, 2.0, 2),
        (4, 2, 2.0),
    ):
        with pytest.raises(ValueError):
            estimate_pass_at_k(*bad_args)  # type: ignore[arg-type]


def test_summarize_multisample_results_passk_curve_diversity_and_markdown(tmp_path: Path):
    assert pass_at_k_curve_ks(1) == [1]
    assert pass_at_k_curve_ks(4) == [1, 2, 4]
    assert pass_at_k_curve_ks(10) == [1, 2, 4, 8, 10]
    assert pass_at_k_curve_ks(16) == [1, 2, 4, 8, 16]

    assert normalize_boxed_answer("  1 +  2 \n ") == "1 + 2"
    assert normalize_boxed_answer("   ") is None
    assert normalize_boxed_answer(None) is None

    # Problem 0 (gold="42"): 4 strict correct, 1 unboxed lenient correct, 3 unique boxed {"42","10","99"}
    p0_responses = [
        (r"Steps -> \boxed{42}", 20),
        (r"Steps -> \boxed{ 42 }", 22),
        (r"Steps -> \boxed{42}", 18),
        (r"Steps -> \boxed{42}", 20),
        (r"Steps -> \boxed{10}", 15),
        (r"Steps -> \boxed{ 10 }", 15),
        (r"Steps -> \boxed{99}", 16),
        (r"Steps -> \boxed{99}", 16),
        ("No box, final value is 42.", 14),
        ("No box, final value is 7.", 14),
    ]
    # Problem 1 (gold="5"): 0 correct, 10 identical wrong boxed "6" (mode collapse -> 1 unique boxed)
    p1_responses = [(r"Wrong \boxed{6}", 10) for _ in range(10)]

    p0_graded = [grade_math_response(txt, "42", num_gen_tokens=nt) for txt, nt in p0_responses]
    p1_graded = [grade_math_response(txt, "5", num_gen_tokens=nt) for txt, nt in p1_responses]

    summary = summarize_multisample_results([p0_graded, p1_graded], n_samples=10)

    assert summary["n_items"] == 2
    assert summary["n_samples"] == 10
    assert summary["strict_acc"] == pytest.approx((0.4 + 0.0) / 2.0)
    assert summary["acc"] == pytest.approx(summary["strict_acc"])
    assert summary["lenient_acc"] == pytest.approx((0.5 + 0.0) / 2.0)
    assert summary["boxed_valid_rate"] == pytest.approx((0.8 + 1.0) / 2.0)
    assert summary["pass_at_k"] == pytest.approx((1.0 + 0.0) / 2.0)
    assert summary["pass_at_k_strict"] == pytest.approx(summary["pass_at_k"])
    assert summary["lenient_pass_at_k"] == pytest.approx((1.0 + 0.0) / 2.0)
    assert summary["mean_unique_boxed"] == pytest.approx((3.0 + 1.0) / 2.0)
    assert summary["mean_gen_tokens"] == pytest.approx((170.0 + 100.0) / 20.0)

    curve = summary["pass_at_k_curve"]
    assert list(curve.keys()) == ["1", "2", "4", "8", "10"]
    assert curve["1"] == pytest.approx(summary["strict_acc"])
    for k in (1, 2, 4, 8, 10):
        expected_k = (estimate_pass_at_k(10, 4, k) + estimate_pass_at_k(10, 0, k)) / 2.0
        assert curve[str(k)] == pytest.approx(expected_k, rel=1e-12)

    # Single-sample summary must not emit multi-sample-only keys
    s1 = summarize_multisample_results([[p0_graded[0]], [p1_graded[0]]], n_samples=1)
    assert "pass_at_k_curve" not in s1
    assert "mean_unique_boxed" not in s1
    assert s1["mean_gen_tokens"] == pytest.approx(15.0)

    # Empty, mismatched n_i != n_samples, all-None tokens, and invalid n_samples edge cases
    empty1 = summarize_multisample_results([], n_samples=1)
    assert empty1["n_items"] == 0 and "pass_at_k_curve" not in empty1
    empty16 = summarize_multisample_results([], n_samples=16)
    assert empty16["n_items"] == 0
    assert list(empty16["pass_at_k_curve"].keys()) == ["1", "2", "4", "8", "16"]
    assert empty16["mean_unique_boxed"] == 0.0

    with pytest.raises(ValueError, match="expected n_samples=4"):
        summarize_multisample_results([[p0_graded[0], p0_graded[1]]], n_samples=4)
    with pytest.raises(ValueError, match="expected n_samples=1"):
        summarize_multisample_results([[]], n_samples=1)
    for bad_n in (0, -1, True, 2.0):
        with pytest.raises(ValueError):
            summarize_multisample_results([], n_samples=bad_n)  # type: ignore[arg-type]
        with pytest.raises(ValueError):
            pass_at_k_curve_ks(bad_n)  # type: ignore[arg-type]

    no_tok = grade_math_response(r"\boxed{42}", "42", num_gen_tokens=None)
    s_notok = summarize_multisample_results([[no_tok]], n_samples=1)
    assert s_notok["mean_gen_tokens"] == 0.0

    # Verify summary.md surfaces pass@k for n_samples>1, keeps n_samples==1 unchanged,
    # and handles explicit JSON null pass_at_k / legacy pass_at_k_strict / missing pass_at_k.
    for rname, payload in (
        (
            "set_nll",
            {"run_name": "set_nll", "few_shot": False, "benchmarks": {"math500": s1, "amc23": summary}},
        ),
        (
            "legacy_null",
            {
                "run_name": "legacy_null",
                "few_shot": False,
                "benchmarks": {
                    "amc23": {
                        "strict_acc": 0.2,
                        "lenient_acc": 0.3,
                        "boxed_valid_rate": 0.8,
                        "n_samples": 4,
                        "pass_at_k": None,
                        "pass_at_k_strict": 0.6,
                        "mean_gen_tokens": 50.0,
                    }
                },
            },
        ),
        (
            "legacy_bare",
            {
                "run_name": "legacy_bare",
                "few_shot": False,
                "benchmarks": {
                    "amc23": {
                        "strict_acc": 0.2,
                        "lenient_acc": 0.3,
                        "boxed_valid_rate": 0.8,
                        "n_samples": 4,
                        "mean_gen_tokens": 50.0,
                    }
                },
            },
        ),
    ):
        rdir = tmp_path / rname
        rdir.mkdir()
        (rdir / "summary.json").write_text(json.dumps(payload), encoding="utf-8")

    md = eval_mod.render_summary_markdown(tmp_path, benchmarks=("math500", "amc23"))
    assert "| set_nll | 0-shot | 50.0% / 50.0% / 100.0% |" in md
    assert "20.0% / 25.0% / 90.0% (avg@10, pass@10=50.0%)" in md
    assert "20.0% / 30.0% / 80.0% (avg@4, pass@4=60.0%)" in md
    assert "20.0% / 30.0% / 80.0% @4" in md


def test_grade_math_samples_for_item_per_item_memoization(monkeypatch):
    real_verify = eval_utils.mv_verify
    verify_calls = 0

    def _counting_verify(*args: Any, **kwargs: Any) -> bool:
        nonlocal verify_calls
        verify_calls += 1
        return real_verify(*args, **kwargs)

    monkeypatch.setattr(eval_utils, "mv_verify", _counting_verify)

    # 16 identical \boxed{42} completions + 4 identical wrong \boxed{99} completions
    samples = [(r"Step by step -> \boxed{42}", 12) for _ in range(16)] + [
        (r"Wrong -> \boxed{99}", 10) for _ in range(4)
    ]
    graded = grade_math_samples_for_item(samples, "42")
    assert len(graded) == 20
    assert sum(1 for g in graded if g["strict_correct"]) == 16
    assert sum(1 for g in graded if not g["strict_correct"]) == 4
    # Only 2 unique boxed expressions ("42" and "99") -> mv_verify called exactly twice, not 20 times!
    assert verify_calls == 2


def test_use_vllm_without_vllm_installed_raises_clear_runtime_error(monkeypatch, tmp_path: Path):
    monkeypatch.setitem(sys.modules, "vllm", None)

    with pytest.raises(
        RuntimeError,
        match=r"vLLM is not installed; run inside the container or omit --use_vllm\.",
    ):
        eval_mod._import_vllm()

    monkeypatch.setattr(
        eval_mod.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: _MockTokenizer()),
    )
    with pytest.raises(
        RuntimeError,
        match=r"vLLM is not installed; run inside the container or omit --use_vllm\.",
    ):
        eval_mod.main(
            [
                "--model_path",
                "dummy/model",
                "--benchmarks",
                "math500",
                "--use_vllm",
                "--output_dir",
                str(tmp_path),
            ]
        )


def _install_fake_vllm(
    monkeypatch,
    *,
    response_builder,
    engine_style: str = "v1",
    engine_max_model_len: int | None = None,
    fail_on_generate_call: int | None = None,
    use_fallback_dist_module: bool = False,
    destroy_mp_raises: bool = False,
) -> dict[str, Any]:
    """Install mocked ``vllm`` and distributed teardown modules into ``sys.modules``."""
    state: dict[str, Any] = {
        "llm_inits": [],
        "generate_calls": [],
        "events": [],
        "engine_shutdown_calls": 0,
        "destroy_mp_calls": 0,
        "destroy_dist_calls": 0,
    }

    class FakeSamplingParams:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = dict(kwargs)
            for k, v in kwargs.items():
                setattr(self, k, v)

    class FakeCompletionOutput:
        def __init__(self, text: str, token_ids: list[int] | None) -> None:
            self.text = text
            self.token_ids = token_ids

    class FakeRequestOutput:
        def __init__(self, outputs: list[FakeCompletionOutput]) -> None:
            self.outputs = outputs

    class FakeWorkerHandle:
        def shutdown(self) -> None:
            state["engine_shutdown_calls"] += 1
            state["events"].append("engine_shutdown")

    class FakeModelConfig:
        def __init__(self, max_len: int | None) -> None:
            self.max_model_len = max_len

    class FakeLLMEngine:
        def __init__(self, max_len: int | None) -> None:
            self.model_config = FakeModelConfig(max_len)
            if engine_style == "v1":
                self.engine_core = FakeWorkerHandle()
            elif engine_style == "v0":
                self.model_executor = FakeWorkerHandle()

    class FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            state["llm_inits"].append(dict(kwargs))
            self.llm_engine = FakeLLMEngine(
                engine_max_model_len if engine_max_model_len is not None else kwargs.get("max_model_len")
            )

        def generate(
            self,
            prompts: list[dict[str, Any]],
            sampling_params: Any,
            use_tqdm: bool = True,
        ) -> list[FakeRequestOutput]:
            call_num = len(state["generate_calls"])
            state["generate_calls"].append(
                {
                    "prompts": prompts,
                    "sampling_params": sampling_params,
                    "use_tqdm": use_tqdm,
                }
            )
            if fail_on_generate_call is not None and call_num == fail_on_generate_call:
                raise RuntimeError("simulated generate failure")
            outputs: list[FakeRequestOutput] = []
            for i, p in enumerate(prompts):
                sp_i = sampling_params[i] if isinstance(sampling_params, list) else sampling_params
                outputs.append(
                    FakeRequestOutput(
                        [FakeCompletionOutput(txt, tids) for txt, tids in response_builder(i, p, sp_i)]
                    )
                )
            return outputs

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = FakeLLM  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = FakeSamplingParams  # type: ignore[attr-defined]

    def _destroy_mp() -> None:
        state["destroy_mp_calls"] += 1
        state["events"].append("destroy_mp")
        if destroy_mp_raises:
            raise RuntimeError("destroy_mp failure")

    def _destroy_dist() -> None:
        state["destroy_dist_calls"] += 1
        state["events"].append("destroy_dist")

    fake_dist = types.ModuleType("vllm.distributed")
    if use_fallback_dist_module:
        fake_dist.destroy_model_parallel = _destroy_mp  # type: ignore[attr-defined]
        fake_dist.destroy_distributed_environment = _destroy_dist  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", None)
    else:
        fake_ps = types.ModuleType("vllm.distributed.parallel_state")
        fake_ps.destroy_model_parallel = _destroy_mp  # type: ignore[attr-defined]
        fake_ps.destroy_distributed_environment = _destroy_dist  # type: ignore[attr-defined]
        fake_dist.parallel_state = fake_ps  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", fake_ps)

    fake_vllm.distributed = fake_dist  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.distributed", fake_dist)
    return state


def test_vllm_backend_end_to_end_single_engine_reuse_parity_and_teardown(
    monkeypatch, tmp_path: Path
):
    tokenizer = _MockTokenizer()

    def _hf_forbidden(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("AutoModelForCausalLM.from_pretrained must NOT be called with --use_vllm")

    monkeypatch.setattr(eval_mod.AutoModelForCausalLM, "from_pretrained", staticmethod(_hf_forbidden))
    monkeypatch.setattr(
        eval_mod.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: tokenizer),
    )

    mock_exemplars = [
        {"question": "Compute 1+1.", "reasoning": r"1+1 = \boxed{2}.", "answer": "2"}
    ]
    monkeypatch.setattr(eval_mod, "load_math_exemplars", lambda n_exemplars=4: mock_exemplars)

    mock_benchmarks = {
        "math500": [
            {"id": "m0", "question": "What is 2+3?", "gold": "5"},
            {"id": "m1", "question": "What is 6*7?", "gold": "42"},
        ],
        "amc23": [
            {"id": "a0", "question": "What is 10+5?", "gold": "15"},
            {"id": "a1", "question": "What is 9*9?", "gold": "81"},
        ],
    }
    monkeypatch.setattr(
        eval_mod,
        "load_benchmark_items",
        lambda bench, **kw: mock_benchmarks[bench],
    )

    def _resp_builder(idx: int, prompt_dict: dict[str, Any], sp: Any) -> list[tuple[str, list[int] | None]]:
        n = sp.n
        if n == 1:
            # idx 0: 5 content tokens + trailing EOS (1) -> must count 5 (excluding EOS!)
            # idx 1: token_ids=None -> fallback must count cleaned text only (excluding stripped stop!)
            if idx == 0:
                return [(r"Compute 2+3 = \boxed{5}." + "\n\n---\n\nProblem:\nExtra", [10, 11, 12, 13, 14, 1])]
            return [(r"Compute 6*7 = \boxed{41}." + "\n\nProblem:\nExtra", None)]
        # Multi-sample (n=4) for amc23 (token IDs >= 3 + trailing EOS=1)
        if idx == 0:
            return [
                (r"Work gives \boxed{15}.", [10, 11, 12, 13, 1]),
                (r"Work gives \boxed{ 15 }.", [10, 11, 12, 13, 14, 1]),
                (r"Work gives \boxed{16}.", [10, 11, 12, 1]),
                ("Unboxed answer is 15.", [10, 11, 12, 13, 1]),
            ]
        return [
            (r"Wrong \boxed{80}.", [10, 11, 1]),
            (r"Wrong \boxed{80}.", [10, 11, 1]),
            (r"Wrong \boxed{82}.", [10, 11, 1]),
            (r"Wrong \boxed{83}.", [10, 11, 1]),
        ]

    state = _install_fake_vllm(monkeypatch, response_builder=_resp_builder, engine_style="v1")

    out_dir = tmp_path / "eval_out"
    eval_mod.main(
        [
            "--model_path",
            "mock/qwen3-1.7b",
            "--run_name",
            "base_4shot",
            "--benchmarks",
            "math500,amc23",
            "--output_dir",
            str(out_dir),
            "--few_shot",
            "--n_samples",
            "1",
            "--amc23_n_samples",
            "4",
            "--temperature",
            "0.6",
            "--top_p",
            "0.9",
            "--max_new_tokens",
            "256",
            "--seed",
            "123",
            "--use_vllm",
            "--tensor_parallel_size",
            "2",
            "--gpu_memory_utilization",
            "0.85",
            "--max_model_len",
            "4096",
        ]
    )

    # 1. Exactly ONE LLM engine instantiated and torn down in exact order:
    #    engine_shutdown BEFORE destroy_mp / destroy_dist.
    assert len(state["llm_inits"]) == 1
    assert state["llm_inits"][0] == {
        "model": "mock/qwen3-1.7b",
        "tokenizer": "mock/qwen3-1.7b",
        "dtype": "bfloat16",
        "tensor_parallel_size": 2,
        "gpu_memory_utilization": 0.85,
        "max_model_len": 4096,
        "trust_remote_code": True,
    }
    assert len(state["generate_calls"]) == 2
    assert state["events"] == ["engine_shutdown", "destroy_mp", "destroy_dist"]

    # 2. Verify SamplingParams & exact prompt_token_ids parity with HF prompt tokenization
    call_math = state["generate_calls"][0]
    assert call_math["use_tqdm"] is True
    assert call_math["sampling_params"].kwargs == {
        "n": 1,
        "temperature": 0.0,
        "max_tokens": 256,
        "stop": list(FEW_SHOT_STOP_SEQUENCES),
    }
    expected_math_prompts = [
        {"prompt_token_ids": tokenizer.encode(format_few_shot_prompt(item["question"], mock_exemplars), add_special_tokens=True)}
        for item in mock_benchmarks["math500"]
    ]
    assert call_math["prompts"] == expected_math_prompts

    call_amc = state["generate_calls"][1]
    assert call_amc["sampling_params"].kwargs == {
        "n": 4,
        "temperature": 0.6,
        "top_p": 0.9,
        "max_tokens": 256,
        "seed": 123,
        "stop": list(FEW_SHOT_STOP_SEQUENCES),
    }

    # 3. Verify per-item JSONL schema, stop cleaning, EXACT token counts, summary.json, summary.md
    math_jsonl = [
        json.loads(line)
        for line in (out_dir / "base_4shot" / "math500.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(math_jsonl) == 2
    assert math_jsonl[0]["samples"][0]["response"] == r"Compute 2+3 = \boxed{5}."
    assert math_jsonl[0]["samples"][0]["num_gen_tokens"] == 5  # trailing EOS excluded
    assert math_jsonl[0]["strict_acc"] == 1.0
    expected_m1_cleaned = r"Compute 6*7 = \boxed{41}."
    expected_m1_toks = len(tokenizer.encode(expected_m1_cleaned, add_special_tokens=False))
    assert math_jsonl[1]["samples"][0]["response"] == expected_m1_cleaned
    assert math_jsonl[1]["samples"][0]["num_gen_tokens"] == expected_m1_toks
    assert math_jsonl[1]["strict_acc"] == 0.0

    amc_jsonl = [
        json.loads(line)
        for line in (out_dir / "base_4shot" / "amc23.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert amc_jsonl[0]["unique_boxed_count"] == 2  # {"15", "16"}
    assert amc_jsonl[1]["unique_boxed_count"] == 3  # {"80", "82", "83"}

    summary_json = json.loads((out_dir / "base_4shot" / "summary.json").read_text(encoding="utf-8"))
    assert summary_json["backend"] == "vllm"
    math_sum = summary_json["benchmarks"]["math500"]
    assert math_sum["strict_acc"] == pytest.approx(0.5)
    assert math_sum["mean_gen_tokens"] == pytest.approx((5 + expected_m1_toks) / 2.0)
    assert "pass_at_k_curve" not in math_sum

    amc_sum = summary_json["benchmarks"]["amc23"]
    assert amc_sum["strict_acc"] == pytest.approx((0.5 + 0.0) / 2.0)
    assert amc_sum["lenient_acc"] == pytest.approx((0.75 + 0.0) / 2.0)
    assert amc_sum["pass_at_k"] == pytest.approx(0.5)
    assert amc_sum["lenient_pass_at_k"] == pytest.approx(0.5)
    assert amc_sum["mean_unique_boxed"] == pytest.approx(2.5)
    # amc token counts excluding trailing EOS: [4, 5, 3, 4, 2, 2, 2, 2] -> sum=24 / 8 = 3.0
    assert amc_sum["mean_gen_tokens"] == pytest.approx(3.0)
    assert list(amc_sum["pass_at_k_curve"].keys()) == ["1", "2", "4"]
    assert amc_sum["pass_at_k_curve"]["1"] == pytest.approx(amc_sum["strict_acc"])
    assert amc_sum["pass_at_k_curve"]["2"] == pytest.approx(estimate_pass_at_k(4, 2, 2) / 2.0)

    md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "base_4shot" in md
    assert "50.0% / 50.0% / 100.0%" in md
    assert "25.0% / 37.5% / 87.5% (avg@4, pass@4=50.0%)" in md

    # 4. 0-shot omits stop sequences and optional max_model_len is omitted when None
    out_0shot = tmp_path / "eval_0shot"
    eval_mod.main(
        [
            "--model_path",
            "mock/qwen3-1.7b",
            "--run_name",
            "base_0shot",
            "--benchmarks",
            "math500",
            "--output_dir",
            str(out_0shot),
            "--use_vllm",
        ]
    )
    assert "max_model_len" not in state["llm_inits"][-1]
    assert state["generate_calls"][-1]["sampling_params"].kwargs["stop"] is None


def test_hf_vs_vllm_exact_parity_and_eos_token_counting(monkeypatch, tmp_path: Path):
    tokenizer = _MockTokenizer()
    items = [
        {"id": "q0", "question": "What is 2+3?", "gold": "5"},
        {"id": "q1", "question": "What is 1+1?", "gold": "2"},
    ]
    exemplars = [{"question": "0+0?", "reasoning": r"\boxed{0}", "answer": "0"}]

    # Deterministic per-call responses including trailing EOS and an EOS-only empty output
    raw_texts = {
        (0, 0): r"2+3 = \boxed{5}." + "\n\n---\n\nProblem:\nExtra",
        (0, 1): r"2+3 = \boxed{6}.",
        (1, 0): "",  # EOS-only completion -> 0 valid tokens
        (1, 1): r"1+1 = \boxed{2}.",
    }

    class _MockHFModel:
        def __init__(self) -> None:
            self.calls: list[dict[str, Any]] = []

        def eval(self) -> "_MockHFModel":
            return self

        def generate(self, input_ids: torch.Tensor, attention_mask: torch.Tensor, **kwargs: Any) -> torch.Tensor:
            self.calls.append(dict(kwargs))
            bsz, p_len = input_ids.shape
            n_samp = 2 if kwargs.get("do_sample") else 1
            # Map each batch row to deterministic completion token IDs + trailing EOS
            rows_gen: list[list[int]] = []
            for r in range(bsz):
                item_idx = r // n_samp
                samp_idx = r % n_samp
                txt = raw_texts[(item_idx, samp_idx)]
                gen_ids = tokenizer.encode(txt, add_special_tokens=False) + [tokenizer.eos_token_id]
                rows_gen.append(gen_ids)
            max_gen = max(len(g) for g in rows_gen)
            out = torch.full((bsz, p_len + max_gen), tokenizer.pad_token_id, dtype=torch.long)
            out[:, :p_len] = input_ids
            for r, g in enumerate(rows_gen):
                out[r, p_len : p_len + len(g)] = torch.tensor(g, dtype=torch.long)
            return out

    def _vllm_resp_builder(idx: int, prompt_dict: dict[str, Any], sp: Any) -> list[tuple[str, list[int]]]:
        return [
            (raw_texts[(idx, s)], tokenizer.encode(raw_texts[(idx, s)], add_special_tokens=False) + [tokenizer.eos_token_id])
            for s in range(sp.n)
        ]

    _install_fake_vllm(monkeypatch, response_builder=_vllm_resp_builder)
    fake_llm = sys.modules["vllm"].LLM(model="parity")

    for few_shot, n_samples in ((False, 1), (True, 1), (True, 2)):
        hf_model = _MockHFModel()
        hf_jsonl = tmp_path / f"hf_{few_shot}_{n_samples}.jsonl"
        vllm_jsonl = tmp_path / f"vllm_{few_shot}_{n_samples}.jsonl"

        hf_sum = eval_mod.evaluate_benchmark(
            model=hf_model,
            tokenizer=tokenizer,
            benchmark="math500",
            items=items,
            few_shot=few_shot,
            math_exemplars=exemplars,
            n_samples=n_samples,
            temperature=0.6,
            max_new_tokens=64,
            batch_size=8,
            seed=42,
            device="cpu",
            predictions_path=hf_jsonl,
            vllm_engine=None,
        )
        vllm_sum = eval_mod.evaluate_benchmark(
            model=None,
            tokenizer=tokenizer,
            benchmark="math500",
            items=items,
            few_shot=few_shot,
            math_exemplars=exemplars,
            n_samples=n_samples,
            temperature=0.6,
            max_new_tokens=64,
            batch_size=8,
            seed=42,
            device="cpu",
            predictions_path=vllm_jsonl,
            vllm_engine=fake_llm,
        )

        # Exact JSONL parity (keys, cleaned responses, EOS-stripped token counts, grades)
        assert hf_jsonl.read_text(encoding="utf-8") == vllm_jsonl.read_text(encoding="utf-8")
        hf_cmp = {k: v for k, v in hf_sum.items() if k != "elapsed_sec"}
        vllm_cmp = {k: v for k, v in vllm_sum.items() if k != "elapsed_sec"}
        assert hf_cmp == vllm_cmp

    # Verify direct-call parity for (n_samples=1, temperature>0): both HF and vLLM sample
    hf_direct = _MockHFModel()
    eval_mod.generate_responses_batched(
        model=hf_direct,
        tokenizer=tokenizer,
        prompts=["hello"],
        n_samples=1,
        temperature=0.7,
        top_p=0.92,
        max_new_tokens=32,
        stop_strings=None,
    )
    assert hf_direct.calls[-1]["do_sample"] is True
    assert hf_direct.calls[-1]["temperature"] == 0.7


@pytest.mark.parametrize("engine_style", ["v1", "v0"])
def test_vllm_v1_v0_shutdown_ordering_exception_inside_generate_and_fallback(
    monkeypatch, tmp_path: Path, engine_style: str
):
    tokenizer = _MockTokenizer()
    monkeypatch.setattr(
        eval_mod.AutoTokenizer,
        "from_pretrained",
        staticmethod(lambda *a, **kw: tokenizer),
    )
    monkeypatch.setattr(
        eval_mod,
        "load_benchmark_items",
        lambda bench, **kw: [{"id": "0", "question": "1+1?", "gold": "2"}],
    )

    # Raise INSIDE FakeLLM.generate() so the live exception traceback pins `llm`
    state = _install_fake_vllm(
        monkeypatch,
        response_builder=lambda i, p, sp: [(r"\boxed{2}", [10, 1])],
        engine_style=engine_style,
        fail_on_generate_call=0,
        use_fallback_dist_module=(engine_style == "v0"),
        destroy_mp_raises=(engine_style == "v0"),
    )

    with pytest.raises(RuntimeError, match="simulated generate failure"):
        eval_mod.main(
            [
                "--model_path",
                "mock/model",
                "--benchmarks",
                "math500",
                "--output_dir",
                str(tmp_path / f"err_{engine_style}"),
                "--use_vllm",
            ]
        )

    # Engine worker shutdown ran BEFORE distributed teardown, and destroy_mp error
    # did not block destroy_distributed_environment.
    assert state["events"] == ["engine_shutdown", "destroy_mp", "destroy_dist"]

    # Direct shutdown_vllm_engine(llm) shuts down worker handle even while caller keeps reference
    direct_llm = sys.modules["vllm"].LLM(model="direct")
    before = state["engine_shutdown_calls"]
    eval_mod.shutdown_vllm_engine(direct_llm)
    assert state["engine_shutdown_calls"] == before + 1


def test_validation_guards_max_model_len_mmlu_pro_and_edge_cases(monkeypatch, tmp_path: Path):
    tokenizer = _MockTokenizer()

    def _tokenizer_must_not_load(*args: Any, **kwargs: Any) -> Any:
        raise AssertionError("Validation must fail fast BEFORE loading tokenizer/model/vLLM!")

    monkeypatch.setattr(
        eval_mod.AutoTokenizer,
        "from_pretrained",
        staticmethod(_tokenizer_must_not_load),
    )

    # 1. Fail-fast CLI validation before tokenizer/model/vLLM load
    with pytest.raises(ValueError, match="temperature must be > 0.0"):
        eval_mod.main(
            [
                "--model_path",
                "dummy",
                "--benchmarks",
                "math500,amc23",
                "--temperature",
                "0.0",
                "--use_vllm",
                "--output_dir",
                str(tmp_path),
            ]
        )
    with pytest.raises(ValueError, match="max_model_len"):
        eval_mod.main(
            [
                "--model_path",
                "dummy",
                "--benchmarks",
                "math500",
                "--max_model_len",
                "512",
                "--max_new_tokens",
                "1024",
                "--use_vllm",
                "--output_dir",
                str(tmp_path),
            ]
        )
    with pytest.raises(ValueError, match="n_samples"):
        eval_mod.main(
            [
                "--model_path",
                "dummy",
                "--benchmarks",
                "math500",
                "--n_samples",
                "0",
                "--output_dir",
                str(tmp_path),
            ]
        )
    with pytest.raises(ValueError, match="amc23_n_samples"):
        eval_mod.main(
            [
                "--model_path",
                "dummy",
                "--benchmarks",
                "amc23",
                "--amc23_n_samples",
                "0",
                "--output_dir",
                str(tmp_path),
            ]
        )

    # 2. create_vllm_engine guards fail BEFORE _import_vllm
    monkeypatch.setitem(sys.modules, "vllm", None)
    for bad_kw in (
        {"tensor_parallel_size": 0},
        {"tensor_parallel_size": True},
        {"gpu_memory_utilization": 0.0},
        {"gpu_memory_utilization": 1.1},
        {"gpu_memory_utilization": float("nan")},
        {"max_model_len": 0},
        {"max_model_len": False},
    ):
        with pytest.raises(ValueError):
            eval_mod.create_vllm_engine("dummy", **bad_kw)  # type: ignore[arg-type]

    # 3. generate_responses_vllm errors, empty prompts, max_model_len clamping & overflow
    state = _install_fake_vllm(
        monkeypatch,
        response_builder=lambda i, p, sp: [(r"\boxed{A}", [10, 11, 1]) for _ in range(sp.n)],
        engine_max_model_len=100,
    )
    fake_llm = sys.modules["vllm"].LLM(model="guarded")

    assert eval_mod.generate_responses_vllm(fake_llm, tokenizer, [], n_samples=1) == []
    assert len(state["generate_calls"]) == 0

    with pytest.raises(ValueError, match="n_samples"):
        eval_mod.generate_responses_vllm(fake_llm, tokenizer, ["hi"], n_samples=0)
    with pytest.raises(ValueError, match="temperature"):
        eval_mod.generate_responses_vllm(fake_llm, tokenizer, ["hi"], n_samples=4, temperature=0.0)

    # Prompt len ~60 + max_new_tokens=64 > max_model_len=100 -> per-prompt max_tokens clamped!
    eval_mod.generate_responses_vllm(
        fake_llm,
        tokenizer,
        ["short", "x" * 60],
        n_samples=1,
        temperature=0.0,
        max_new_tokens=64,
    )
    sp_clamped = state["generate_calls"][-1]["sampling_params"]
    assert isinstance(sp_clamped, list) and len(sp_clamped) == 2
    assert sp_clamped[0].max_tokens == 64
    assert sp_clamped[1].max_tokens == 100 - len(tokenizer.encode("x" * 60, add_special_tokens=True))

    # Prompt len >= max_model_len=100 -> actionable ValueError
    with pytest.raises(ValueError, match="max_model_len=100"):
        eval_mod.generate_responses_vllm(fake_llm, tokenizer, ["x" * 105], n_samples=1, max_new_tokens=16)

    # Mismatched request_outputs / candidate sample count guards
    class _BadLenLLM:
        def generate(self, prompts, sp, use_tqdm=True):
            return []

    with pytest.raises(ValueError, match="returned 0 outputs"):
        eval_mod.generate_responses_vllm(_BadLenLLM(), tokenizer, ["hi"], n_samples=1)

    class _BadCandLLM:
        def generate(self, prompts, sp, use_tqdm=True):
            return [types.SimpleNamespace(outputs=[types.SimpleNamespace(text="x", token_ids=[10])])]

    with pytest.raises(ValueError, match="returned 1 samples, expected 2"):
        eval_mod.generate_responses_vllm(_BadCandLLM(), tokenizer, ["hi"], n_samples=2, temperature=0.6)

    # 4. evaluate_benchmark guards & MMLU-Pro multi-sample with vLLM
    with pytest.raises(ValueError, match="Either model or vllm_engine"):
        eval_mod.evaluate_benchmark(None, tokenizer, "math500", [], vllm_engine=None)
    with pytest.raises(ValueError, match="n_samples"):
        eval_mod.evaluate_benchmark(None, tokenizer, "math500", [], n_samples=0, vllm_engine=fake_llm)

    empty_eval = eval_mod.evaluate_benchmark(
        None,
        tokenizer,
        "math500",
        [],
        n_samples=4,
        vllm_engine=fake_llm,
        predictions_path=tmp_path / "empty.jsonl",
    )
    assert empty_eval["n_items"] == 0 and empty_eval["pass_at_k"] == 0.0

    # MMLU-Pro with vLLM (4-shot + multi-sample diversity)
    mmlu_state = _install_fake_vllm(
        monkeypatch,
        response_builder=lambda i, p, sp: [
            (r"Reasoning -> \boxed{B}", [10, 11, 1]),
            (r"Reasoning -> \boxed{C}", [10, 11, 1]),
            (r"Reasoning -> \boxed{B}", [10, 11, 1]),
            (r"Unboxed answer is B.", [10, 11, 1]),
        ],
    )
    mmlu_llm = sys.modules["vllm"].LLM(model="mmlu")
    mmlu_items = [{"id": "p0", "question": "Q?\nA) 1\nB) 2\nC) 3", "gold": "B", "num_options": 3}]
    mmlu_ex = [{"question": "Ex?\nA) 0\nB) 1", "reasoning": "0 is A.", "answer": "A"}]
    mmlu_sum = eval_mod.evaluate_benchmark(
        model=None,
        tokenizer=tokenizer,
        benchmark="mmlu_pro",
        items=mmlu_items,
        few_shot=True,
        mmlu_exemplars=mmlu_ex,
        n_samples=4,
        temperature=0.6,
        vllm_engine=mmlu_llm,
    )
    assert mmlu_sum["strict_acc"] == pytest.approx(0.5)
    assert mmlu_sum["lenient_acc"] == pytest.approx(0.75)
    assert mmlu_sum["mean_unique_boxed"] == pytest.approx(2.0)  # {"B", "C"}
    assert mmlu_state["generate_calls"][-1]["sampling_params"].kwargs["stop"] == list(
        FEW_SHOT_STOP_SEQUENCES
    )
