"""CPU unit tests for unbiased pass@k, diversity metrics, and mocked vLLM eval backend."""

from __future__ import annotations

import json
import math
import sys
import types
from pathlib import Path
from typing import Any

import pytest

import scripts.eval_benchmarks as eval_mod
from src.eval_utils import (
    estimate_pass_at_k,
    grade_math_response,
    normalize_boxed_answer,
    pass_at_k_curve_ks,
    summarize_multisample_results,
)
from src.formatting import FEW_SHOT_STOP_SEQUENCES, format_few_shot_prompt


class _MockTokenizer:
    """Deterministic byte-level tokenizer matching HF encode/decode contracts."""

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

    # Validation bounds
    for bad_args in (
        (0, 0, 1),
        (4, 0, 0),
        (4, 0, 5),
        (4, -1, 1),
        (4, 5, 1),
        (True, 1, 1),
        (4, False, 1),
        (4, 1, True),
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

    # Build 2 problems x 10 samples (non-power-of-two n_samples=10):
    # Problem 0 (gold="42"): 4 strict correct (with whitespace variants "42", " 42 "),
    #   2 wrong boxed ("10", " 10 "), 2 wrong boxed ("99"), 2 unboxed (one lenient correct "42").
    #   -> c_strict=4, c_lenient=5, unique boxed = {"42", "10", "99"} -> 3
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
    # Problem 1 (gold="5"): 0 strict correct, 10 identical wrong boxed "6" (mode collapse!)
    #   -> c_strict=0, c_lenient=0, unique boxed = {"6"} -> 1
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

    # Verify summary.md surfaces pass@k for n_samples>1 while leaving n_samples==1 unchanged
    run_dir = tmp_path / "set_nll"
    run_dir.mkdir()
    (run_dir / "summary.json").write_text(
        json.dumps(
            {
                "run_name": "set_nll",
                "few_shot": False,
                "benchmarks": {
                    "math500": s1,
                    "amc23": summary,
                },
            }
        ),
        encoding="utf-8",
    )
    md = eval_mod.render_summary_markdown(tmp_path, benchmarks=("math500", "amc23"))
    assert "| set_nll | 0-shot | 50.0% / 50.0% / 100.0% |" in md
    assert "20.0% / 25.0% / 90.0% (avg@10, pass@10=50.0%)" in md


def test_use_vllm_without_vllm_installed_raises_clear_runtime_error(monkeypatch, tmp_path: Path):
    # Setting sys.modules["vllm"] = None forces ImportError on `from vllm import ...`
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
) -> dict[str, Any]:
    """Install mocked ``vllm`` and ``vllm.distributed.parallel_state`` into ``sys.modules``."""
    state: dict[str, Any] = {
        "llm_inits": [],
        "generate_calls": [],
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

    class FakeLLM:
        def __init__(self, **kwargs: Any) -> None:
            state["llm_inits"].append(dict(kwargs))

        def generate(
            self,
            prompts: list[dict[str, Any]],
            sampling_params: FakeSamplingParams,
            use_tqdm: bool = True,
        ) -> list[FakeRequestOutput]:
            state["generate_calls"].append(
                {
                    "prompts": prompts,
                    "sampling_params": sampling_params,
                    "use_tqdm": use_tqdm,
                }
            )
            return [
                FakeRequestOutput(
                    [FakeCompletionOutput(txt, tids) for txt, tids in response_builder(i, p, sampling_params)]
                )
                for i, p in enumerate(prompts)
            ]

    fake_vllm = types.ModuleType("vllm")
    fake_vllm.LLM = FakeLLM  # type: ignore[attr-defined]
    fake_vllm.SamplingParams = FakeSamplingParams  # type: ignore[attr-defined]

    fake_dist = types.ModuleType("vllm.distributed")
    fake_ps = types.ModuleType("vllm.distributed.parallel_state")

    def _destroy_mp() -> None:
        state["destroy_mp_calls"] += 1

    def _destroy_dist() -> None:
        state["destroy_dist_calls"] += 1

    fake_ps.destroy_model_parallel = _destroy_mp  # type: ignore[attr-defined]
    fake_ps.destroy_distributed_environment = _destroy_dist  # type: ignore[attr-defined]
    fake_dist.parallel_state = fake_ps  # type: ignore[attr-defined]
    fake_vllm.distributed = fake_dist  # type: ignore[attr-defined]

    monkeypatch.setitem(sys.modules, "vllm", fake_vllm)
    monkeypatch.setitem(sys.modules, "vllm.distributed", fake_dist)
    monkeypatch.setitem(sys.modules, "vllm.distributed.parallel_state", fake_ps)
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
            # Include trailing few-shot separator to verify _clean_generated_text strips it,
            # and test both token_ids present (idx 0) and token_ids=None fallback (idx 1).
            if idx == 0:
                return [(r"Compute 2+3 = \boxed{5}." + "\n\n---\n\nProblem:\nExtra", [10, 11, 12, 13, 14])]
            return [(r"Compute 6*7 = \boxed{41}." + "\n\nProblem:\nExtra", None)]
        # Multi-sample (n=4) for amc23
        if idx == 0:
            return [
                (r"Work gives \boxed{15}.", [1, 2, 3, 4]),
                (r"Work gives \boxed{ 15 }.", [1, 2, 3, 4, 5]),
                (r"Work gives \boxed{16}.", [1, 2, 3]),
                ("Unboxed answer is 15.", [1, 2, 3, 4]),
            ]
        return [
            (r"Wrong \boxed{80}.", [1, 2]),
            (r"Wrong \boxed{80}.", [1, 2]),
            (r"Wrong \boxed{82}.", [1, 2]),
            (r"Wrong \boxed{83}.", [1, 2]),
        ]

    state = _install_fake_vllm(monkeypatch, response_builder=_resp_builder)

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

    # 1. Exactly ONE LLM engine instantiated and reused across both benchmarks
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
    assert state["destroy_mp_calls"] == 1
    assert state["destroy_dist_calls"] == 1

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

    # 3. Verify per-item JSONL schema, stop cleaning, token counting, summary.json, summary.md
    math_jsonl = [
        json.loads(line)
        for line in (out_dir / "base_4shot" / "math500.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert len(math_jsonl) == 2
    assert math_jsonl[0]["samples"][0]["response"] == r"Compute 2+3 = \boxed{5}."
    assert math_jsonl[0]["samples"][0]["num_gen_tokens"] == 5
    assert math_jsonl[0]["strict_acc"] == 1.0
    assert math_jsonl[1]["samples"][0]["response"] == r"Compute 6*7 = \boxed{41}."
    assert math_jsonl[1]["samples"][0]["num_gen_tokens"] > 0  # fallback tokenizer count
    assert math_jsonl[1]["strict_acc"] == 0.0

    amc_jsonl = [
        json.loads(line)
        for line in (out_dir / "base_4shot" / "amc23.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    assert amc_jsonl[0]["unique_boxed_count"] == 2  # {"15", "16"}
    assert amc_jsonl[1]["unique_boxed_count"] == 3  # {"80", "82", "83"}

    summary_json = json.loads((out_dir / "base_4shot" / "summary.json").read_text(encoding="utf-8"))
    assert summary_json["backend"] == "vllm"
    assert summary_json["benchmarks"]["math500"]["strict_acc"] == pytest.approx(0.5)
    assert "pass_at_k_curve" not in summary_json["benchmarks"]["math500"]

    amc_sum = summary_json["benchmarks"]["amc23"]
    assert amc_sum["strict_acc"] == pytest.approx((0.5 + 0.0) / 2.0)
    assert amc_sum["lenient_acc"] == pytest.approx((0.75 + 0.0) / 2.0)
    assert amc_sum["pass_at_k"] == pytest.approx(0.5)
    assert amc_sum["lenient_pass_at_k"] == pytest.approx(0.5)
    assert amc_sum["mean_unique_boxed"] == pytest.approx(2.5)
    assert list(amc_sum["pass_at_k_curve"].keys()) == ["1", "2", "4"]
    assert amc_sum["pass_at_k_curve"]["1"] == pytest.approx(amc_sum["strict_acc"])
    assert amc_sum["pass_at_k_curve"]["2"] == pytest.approx(
        estimate_pass_at_k(4, 2, 2) / 2.0
    )

    md = (out_dir / "summary.md").read_text(encoding="utf-8")
    assert "base_4shot" in md
    assert "50.0% / 50.0% / 100.0%" in md
    assert "25.0% / 37.5% / 87.5% (avg@4, pass@4=50.0%)" in md

    # 4. Verify 0-shot omits stop sequences and optional max_model_len is omitted when None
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

    # 5. Verify direct generate_responses_vllm supports sampled n_samples=1 with temperature > 0
    fake_llm = sys.modules["vllm"].LLM(model="direct")
    out_direct = eval_mod.generate_responses_vllm(
        llm=fake_llm,
        tokenizer=tokenizer,
        prompts=["Test prompt"],
        n_samples=1,
        temperature=0.7,
        top_p=0.92,
        max_new_tokens=64,
        seed=7,
        stop_strings=None,
    )
    assert len(out_direct) == 1
    assert state["generate_calls"][-1]["sampling_params"].kwargs == {
        "n": 1,
        "temperature": 0.7,
        "top_p": 0.92,
        "max_tokens": 64,
        "seed": 7,
        "stop": None,
    }

    # 6. Verify clean teardown in `finally` even when a benchmark raises mid-run
    calls_before_err = state["destroy_mp_calls"]
    dist_before_err = state["destroy_dist_calls"]

    def _boom_loader(bench: str, **kw: Any) -> list[dict[str, Any]]:
        if bench == "amc23":
            raise RuntimeError("simulated benchmark failure")
        return mock_benchmarks[bench]

    monkeypatch.setattr(eval_mod, "load_benchmark_items", _boom_loader)
    with pytest.raises(RuntimeError, match="simulated benchmark failure"):
        eval_mod.main(
            [
                "--model_path",
                "mock/qwen3-1.7b",
                "--benchmarks",
                "math500,amc23",
                "--output_dir",
                str(tmp_path / "err_out"),
                "--use_vllm",
            ]
        )
    assert state["destroy_mp_calls"] == calls_before_err + 1
    assert state["destroy_dist_calls"] == dist_before_err + 1
