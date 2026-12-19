"""Unit tests for MMLU-Pro LaTeX wrapper grading and CPU re-grading."""

from __future__ import annotations

import json
import subprocess
import sys
import time
from pathlib import Path

import pytest

from scripts.eval_benchmarks import evaluate_benchmark
from scripts.regrade_mmlu_pro import (
    format_regrade_report,
    load_mmlu_pro_num_options_map,
    main as regrade_main,
    regrade_experiment_root,
    regrade_mmlu_pro_arm,
)
from src.eval_utils import (
    _strip_outer_math_delimiters,
    _unwrap_latex_mmlu_text,
    extract_mmlu_choice,
    grade_mmlu_pro_response,
)


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (r"Therefore, the correct answer is $\boxed{\text{E}}$.", "E"),
        (r"So, the correct answer is $\boxed{\text{G) } \$4.10}$.", "G"),
        (r"The structure is $\boxed{\text{C) Formal}}$.", "C"),
        (r"Answer: \boxed{\textbf{B}}", "B"),
        (r"Answer: \boxed{\mathrm{D}}", "D"),
        (r"Answer: \boxed{\mathbf{A}}", "A"),
        (r"Answer: \boxed{\operatorname{F}}", "F"),
        (r"Answer: \boxed{\bm{E}}", "E"),
        (r"Answer: \boxed{\textbf{\text{(H)}}}", "H"),
        (r"Answer: \boxed{{\bf J}}", "J"),
        (r"Answer: \boxed{\rm I}", "I"),
        (r"Answer: \boxed{$\mathrm{E}$}", "E"),
        (r"Answer: \boxed{\(\text{B}\)}", "B"),
        (r"Answer: \boxed{\left(\text{F}\right)}", "F"),
        (r"Answer: \boxed{\text{Option } \mathrm{E}}", "E"),
        (r"Answer: \boxed{\text{Option E) Formal}}", "E"),
        (r"Answer: \boxed{\text{Option D: 42}}", "D"),
        (r"Answer: \boxed{\text{Answer: (D)}}", "D"),
        (r"Answer: \boxed{\text{E.}}", "E"),
        (r"Answer: \boxed{**C**}", "C"),
        (r"Answer: \boxed{\boxed{\text{G}}}", "G"),
        (r"Answer: \boxed{\text{E}\,}", "E"),
        (r"Answer: \boxed{\text{( E )}}", "E"),
        (r"Answer: \boxed{\text{e}}", "E"),
        (r"Answer: \boxed{\text{B) -5}}", "B"),
        # Reviewer 2 M2 additional legitimate LaTeX forms
        (r"\boxed{\left( \text{E} \right) \text{ Formal}}", "E"),
        (r"\boxed{\text{E}\,)\text{ Formal}}", "E"),
        (r"\boxed{\text{A} \text{) } 42}", "A"),
        (r"\boxed{\text{Option } $E$}", "E"),
        (r"\boxed{\text{Answer: } $D$}", "D"),
        (r"\boxed{{\bf E}) \text{ Formal}}", "E"),
        (r"\boxed{\bf{E}) \text{ Formal}}", "E"),
        (r"\boxed{\text{G)}\$4.10}", "G"),
        # Fix-diff review M1: adjacent font/style switches + text wrappers
        (r"\boxed{\displaystyle\text{E}}", "E"),
        (r"\boxed{\textstyle\text{E}}", "E"),
        (r"\boxed{{\bf\text{E}}}", "E"),
        (r"\boxed{\bfseries\text{E}}", "E"),
        (r"\boxed{\rm\mathrm{E}}", "E"),
        (r"\boxed{\bf\mathrm{E}}", "E"),
    ],
)
def test_mmlu_pro_strict_accepts_latex_wrapped_choices(response: str, expected: str):
    graded = grade_mmlu_pro_response(response, gold_letter=expected, num_options=10)
    assert graded["boxed_valid"] is True
    assert graded["strict_pred"] == expected
    assert graded["strict_correct"] is True
    assert graded["acc"] is True
    assert graded["lenient_pred"] == expected
    assert graded["lenient_correct"] is True


@pytest.mark.parametrize(
    "response",
    [
        r"The income after taxes is $\boxed{\$5,520}$.",
        r"Therefore, the average cost per gallon is $\boxed{32.7}$ cents.",
        r"$\boxed{\text{Formal}}$",
        r"$\boxed{\text{A quick brown fox}}$",
        r"$\boxed{\text{E. coli}}$",
        r"$\boxed{\text{C:N}}$",
        r"$\boxed{\text{Preferred stockholders, bondholders, common stockholders}}$",
        r"$\boxed{\text{The revenue is } \$0.08(X_WA + X_WB) + \$0.05(X_PA + X_PB)}$",
        r"$\boxed{\text{(a) + (b)}}$",
        r"$\boxed{\frac{1}{2}}$",
        r"$\boxed{(E}$",
        r"$\boxed{OptionE}$",
        r"$\boxed{\$E\$}$",
        r"$\boxed{$A$ and $B$}$",
        r"$\boxed{{A} and {B}}$",
        r"$\boxed{\text{I am not sure}}$",
        # Reviewer 2 S2: uppercase math, compound choices, and ratios
        r"$\boxed{(A) + (B)}$",
        r"$\boxed{\left(A\right) + \left(B\right)}$",
        r"$\boxed{(A) \times (B)}$",
        r"$\boxed{(A) \cap (B)}$",
        r"$\boxed{(C) = 2.5}$",
        r"$\boxed{(A) \text{ and } (B)}$",
        r"$\boxed{(A) \text{ or } (B)}$",
        r"$\boxed{(A), (B)}$",
        r"$\boxed{A: B}$",
        r"$\boxed{\text{C: N = 10:1}}$",
        r"$\boxed{\text{A: } 10, \text{ B: } 20}$",
        # Reviewer 2 S3: negation tilde and math semantic wrappers
        r"The logical negation is $\boxed{~A}$.",
        r"$\boxed{\text{~A}}$",
        r"$\boxed{~(B)}$",
        r"$\boxed{~e}$",
        r"$\boxed{\overline{A}}$",
        r"$\boxed{\overline{e}}$",
        r"$\boxed{\mathbb{C}}$",
        r"$\boxed{\mathbb{E}}$",
        r"$\boxed{\mathcal{H}}$",
        r"$\boxed{\mathfrak{g}}$",
        # Fix-diff review M2: numeric binary ops, omitted LaTeX ops, compound choices, \cal
        r"$\boxed{(A) + 1}$",
        r"$\boxed{(A) - 3}$",
        r"$\boxed{(A) + 2(B)}$",
        r"$\boxed{(A) \pm (B)}$",
        r"$\boxed{(A) \div (B)}$",
        r"$\boxed{(A) \approx (B)}$",
        r"$\boxed{(A) \rightarrow (B)}$",
        r"$\boxed{(A) (B)}$",
        r"$\boxed{\left(A\right) \left(B\right)}$",
        r"$\boxed{Option (A) and Option (B)}$",
        r"$\boxed{(A) ; (B)}$",
        r"$\boxed{{\cal H}}$",
        r"$\boxed{\cal H}$",
    ],
)
def test_mmlu_pro_strict_rejects_non_choice_boxed_content(response: str):
    graded = grade_mmlu_pro_response(response, gold_letter="A", num_options=10)
    assert graded["boxed_valid"] is True
    assert graded["strict_pred"] is None
    assert graded["strict_correct"] is False
    assert graded["acc"] is False


@pytest.mark.parametrize(
    ("response", "expected"),
    [
        (
            "Option (A) is incorrect because x > 0.\nOption (B) is also wrong.\nTherefore, the correct answer is D.",
            "D",
        ),
        (
            "Option A: Incorrect because X.\nOption B: Also incorrect.\nOption C: Correct.\nTherefore, the correct answer is C.",
            "C",
        ),
        (
            "Choice A: Fails constraint.\nChoice C: Holds.\nFinal answer: C.",
            "C",
        ),
        (
            "A: Let us test option A first.\nTherefore, the correct answer is E.",
            "E",
        ),
        (
            r"\textbf{A)} is wrong. Therefore, the correct answer is C.",
            "C",
        ),
        (
            r"Option (A) is wrong. Intermediate value \boxed{32.7}. Therefore, the correct answer is C.",
            "C",
        ),
    ],
)
def test_mmlu_pro_lenient_prefers_explicit_final_answer_over_leading_option_elimination(
    response: str,
    expected: str,
):
    graded = grade_mmlu_pro_response(response, gold_letter=expected, num_options=10)
    assert graded["strict_pred"] is None
    assert graded["lenient_pred"] == expected
    assert graded["lenient_correct"] is True


def test_extract_mmlu_choice_strict_does_not_fall_through_from_invalid_boxed_to_prose():
    assert (
        extract_mmlu_choice(
            r"Option (A) is wrong, so the answer is \boxed{\text{H}}.",
            num_options=4,
            strict=True,
        )
        is None
    )
    assert (
        extract_mmlu_choice(
            r"Option (A) is wrong, so the answer is \boxed{32.7}.",
            num_options=10,
            strict=True,
        )
        is None
    )


def test_mmlu_pro_num_options_validation_malformed_braces_and_linear_time():
    assert extract_mmlu_choice(r"\boxed{\text{E}}", num_options=4, strict=True) is None
    assert extract_mmlu_choice(r"\boxed{\text{D}}", num_options=4, strict=True) == "D"
    # Unbalanced \text{ brace should never loop or crash.
    assert extract_mmlu_choice(r"\text{E", num_options=10, strict=True) is None
    # Overlapping $$ after \$ must not be stripped.
    assert _strip_outer_math_delimiters(r"$$A\$$$ + B$$") == r"$$A\$$$ + B$$"

    for bad in (0, -1, 11, True, False, 4.0):
        with pytest.raises(ValueError, match="num_options"):
            extract_mmlu_choice(r"\boxed{\text{A}}", num_options=bad, strict=True)  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="num_options"):
            grade_mmlu_pro_response(r"\boxed{\text{A}}", gold_letter="A", num_options=bad)  # type: ignore[arg-type]

    # Reviewer 2 M1 + Fix-diff S1: O(N) runtime on unclosed braces AND unclosed $ + whitespace.
    stress = (r"\text{" * 1500) + (r"\text{" * 16) + "A" + ("}" * 16)
    t0 = time.perf_counter()
    unwrapped = _unwrap_latex_mmlu_text(stress, strip_inline_math=True)
    assert (time.perf_counter() - t0) < 0.5
    assert unwrapped.endswith("A")

    dollar_stress = "$" + (" " * 2000) + "x"
    t1 = time.perf_counter()
    assert extract_mmlu_choice(rf"\boxed{{{dollar_stress}}}", num_options=10, strict=True) is None
    assert (time.perf_counter() - t1) < 0.1


def test_mmlu_pro_strict_boxed_overrides_earlier_discarded_option_in_lenient():
    resp = r"Option B is incorrect. Therefore the final answer is $\boxed{\text{E) } \text{Correct}}$."
    graded = grade_mmlu_pro_response(resp, gold_letter="B", num_options=10)
    assert graded["strict_pred"] == "E"
    assert graded["lenient_pred"] == "E"
    assert graded["strict_correct"] is False
    assert graded["lenient_correct"] is False


def _write_fake_experiment_root(root: Path, *, extra_benchmark: str | None = None) -> None:
    eval_dir = root / "eval"
    arm_dir = eval_dir / "norm_sft_fs_overlap"
    arm_dir.mkdir(parents=True)

    stale_records = [
        {
            "id": "134",
            "benchmark": "mmlu_pro",
            "gold": "E",
            "n_samples": 1,
            "acc": 0.0,
            "strict_acc": 0.0,
            "lenient_acc": 1.0,
            "boxed_valid_rate": 1.0,
            "samples": [
                {
                    "boxed_valid": True,
                    "strict_correct": False,
                    "acc": False,
                    "lenient_correct": True,
                    "strict_pred": None,
                    "lenient_pred": "E",
                    "num_gen_tokens": 120,
                    "response": r"Reasoning... Therefore, the correct answer is $\boxed{\text{E}}$.",
                }
            ],
        },
        {
            "id": "140",
            "benchmark": "mmlu_pro",
            "gold": "C",
            "n_samples": 1,
            "acc": 0.0,
            "strict_acc": 0.0,
            "lenient_acc": 1.0,
            "boxed_valid_rate": 1.0,
            "samples": [
                {
                    "boxed_valid": True,
                    "strict_correct": False,
                    "acc": False,
                    "lenient_correct": True,
                    "strict_pred": None,
                    "lenient_pred": "C",
                    "num_gen_tokens": 80,
                    "response": r"Thus the structure is $\boxed{\text{C) Formal}}$.",
                }
            ],
        },
        {
            "id": "174",
            "benchmark": "mmlu_pro",
            "gold": "F",
            "n_samples": 1,
            "acc": 0.0,
            "strict_acc": 0.0,
            "lenient_acc": 0.0,
            "boxed_valid_rate": 1.0,
            "samples": [
                {
                    "boxed_valid": True,
                    "strict_correct": False,
                    "acc": False,
                    "lenient_correct": False,
                    "strict_pred": None,
                    "lenient_pred": None,
                    "num_gen_tokens": 100,
                    "response": r"Therefore, the average cost per gallon is $\boxed{32.7}$ cents.",
                }
            ],
        },
        {
            "id": "200",
            "benchmark": "mmlu_pro",
            "gold": "B",
            "n_samples": 1,
            "acc": 0.0,
            "strict_acc": 0.0,
            "lenient_acc": 1.0,
            "boxed_valid_rate": 1.0,
            "samples": [
                {
                    "boxed_valid": True,
                    "strict_correct": False,
                    "acc": False,
                    "lenient_correct": True,
                    "strict_pred": None,
                    "lenient_pred": "B",
                    "num_gen_tokens": 100,
                    "response": r"Option B fits best, wait maybe $\boxed{\text{H}}$.",
                }
            ],
        },
    ]
    (arm_dir / "mmlu_pro.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in stale_records),
        encoding="utf-8",
    )

    benchmarks_dict = {
        "math500": {
            "benchmark": "math500",
            "n_items": 500,
            "n_samples": 1,
            "acc": 0.278,
            "strict_acc": 0.278,
            "lenient_acc": 0.300,
            "pass_at_k_strict": 0.278,
            "pass_at_k_lenient": 0.300,
            "boxed_valid_rate": 0.852,
            "mean_gen_tokens": 410.0,
            "elapsed_sec": 35.5,
        },
        "mmlu_pro": {
            "benchmark": "mmlu_pro",
            "n_items": 4,
            "n_samples": 1,
            "acc": 0.0,
            "strict_acc": 0.0,
            "lenient_acc": 0.75,
            "pass_at_k_strict": 0.0,
            "pass_at_k_lenient": 0.75,
            "boxed_valid_rate": 1.0,
            "mean_gen_tokens": 100.0,
            "elapsed_sec": 19.25,
        },
    }
    if extra_benchmark is not None:
        benchmarks_dict[extra_benchmark] = {
            "benchmark": extra_benchmark,
            "n_items": 10,
            "n_samples": 1,
            "acc": 0.5,
            "strict_acc": 0.5,
            "lenient_acc": 0.5,
            "boxed_valid_rate": 1.0,
            "mean_gen_tokens": 50.0,
            "elapsed_sec": 2.0,
        }

    summary_payload = {
        "run_name": "norm_sft_fs_overlap",
        "model_path": "fake/model",
        "backend": "vllm",
        "few_shot": False,
        "seed": 42,
        "benchmarks": benchmarks_dict,
    }
    (arm_dir / "summary.json").write_text(json.dumps(summary_payload, indent=2), encoding="utf-8")

    train_dir = root / "norm_sft_fs_overlap"
    train_dir.mkdir(parents=True)
    (train_dir / "set_diagnostics.json").write_text(
        json.dumps({"mean_set_size": 1.50, "singleton_frac": 0.719}),
        encoding="utf-8",
    )
    (train_dir / "train_metrics.jsonl").write_text(
        json.dumps({"step": 606, "alt_mass_share": 0.144}) + "\n",
        encoding="utf-8",
    )


def test_regrade_experiment_root_dry_run_apply_and_benchmark_parity(tmp_path: Path):
    root = tmp_path / "gemma-3-4b-pt"
    _write_fake_experiment_root(root, extra_benchmark="gsm8k")

    jsonl_path = root / "eval" / "norm_sft_fs_overlap" / "mmlu_pro.jsonl"
    summary_path = root / "eval" / "norm_sft_fs_overlap" / "summary.json"
    orig_jsonl = jsonl_path.read_text(encoding="utf-8")
    orig_summary = summary_path.read_text(encoding="utf-8")

    num_options_by_id = {"134": 10, "140": 10, "174": 10, "200": 4}

    # 1. Dry run computes exact deltas without touching disk.
    dry_report = regrade_experiment_root(
        root,
        num_options_by_id=num_options_by_id,
        dry_run=True,
    )
    assert len(dry_report["arms"]) == 1
    arm_rep = dry_report["arms"][0]
    assert arm_rep["old_strict"] == pytest.approx(0.0)
    assert arm_rep["new_strict"] == pytest.approx(0.5)
    assert arm_rep["new_lenient"] == pytest.approx(0.75)
    assert arm_rep["n_changed_strict"] == 2
    assert arm_rep["n_fallback_num_options"] == 0
    assert jsonl_path.read_text(encoding="utf-8") == orig_jsonl
    assert summary_path.read_text(encoding="utf-8") == orig_summary
    assert not (root / "comparison_summary.md").exists()

    # 2. Real run atomically updates jsonl, summary.json, eval/summary.md, comparison_summary.{md,json}.
    real_report = regrade_experiment_root(
        root,
        num_options_by_id=num_options_by_id,
        dry_run=False,
    )
    assert real_report["arms"][0]["updated_summary_json"] is True
    assert "50.0%" in format_regrade_report([real_report])

    new_summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert new_summary["benchmarks"]["math500"]["strict_acc"] == pytest.approx(0.278)
    assert new_summary["benchmarks"]["mmlu_pro"]["strict_acc"] == pytest.approx(0.5)
    assert new_summary["benchmarks"]["mmlu_pro"]["lenient_acc"] == pytest.approx(0.75)
    assert new_summary["benchmarks"]["mmlu_pro"]["elapsed_sec"] == pytest.approx(19.25)

    reloaded = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
    by_id = {r["id"]: r for r in reloaded}
    assert by_id["134"]["samples"][0]["strict_pred"] == "E"
    assert by_id["140"]["samples"][0]["strict_pred"] == "C"
    assert by_id["174"]["samples"][0]["strict_pred"] is None
    assert by_id["200"]["num_options"] == 4
    assert by_id["200"]["samples"][0]["strict_pred"] is None
    assert by_id["200"]["samples"][0]["lenient_pred"] == "B"

    # Reviewer 1 M1: comparison_summary preserves exact present benchmarks (including extra, excluding absent).
    eval_md = (root / "eval" / "summary.md").read_text(encoding="utf-8")
    comp_md = (root / "comparison_summary.md").read_text(encoding="utf-8")
    comp_json = json.loads((root / "comparison_summary.json").read_text(encoding="utf-8"))
    assert comp_json["benchmarks"] == ["math500", "mmlu_pro", "gsm8k"]
    assert "gsm8k" in eval_md and "gsm8k" in comp_md
    assert "AMC23" not in comp_md
    assert "50.0% / 100.0%" in comp_md
    assert comp_json["arms"][0]["benchmarks"]["mmlu_pro"]["strict_acc"] == pytest.approx(0.5)


def test_regrade_fallback_num_options_not_persisted_and_dataset_map_overrides_stale(tmp_path: Path):
    """Reviewer 1 S1: fallback 10 must never poison mmlu_pro.jsonl or override dataset map."""
    arm_dir = tmp_path / "arm_s1"
    arm_dir.mkdir()
    rec = {
        "id": "200",
        "benchmark": "mmlu_pro",
        "gold": "B",
        "n_samples": 1,
        "samples": [
            {
                "response": r"Option B fits best, wait maybe $\boxed{\text{H}}$.",
                "num_gen_tokens": 25,
                "strict_correct": False,
                "lenient_correct": True,
                "boxed_valid": True,
            }
        ],
    }
    (arm_dir / "mmlu_pro.jsonl").write_text(json.dumps(rec) + "\n", encoding="utf-8")

    # Pass 1: fallback (no dataset map) -> must NOT persist num_options=10 into JSONL.
    rep1 = regrade_mmlu_pro_arm(arm_dir, num_options_by_id=None)
    assert rep1["n_fallback_num_options"] == 1
    rec1 = json.loads((arm_dir / "mmlu_pro.jsonl").read_text(encoding="utf-8").strip())
    assert "num_options" not in rec1
    assert rec1["samples"][0]["strict_pred"] == "H"

    # Pass 2: dataset map provided -> recovers true num_options=4 and persists it.
    rep2 = regrade_mmlu_pro_arm(arm_dir, num_options_by_id={"200": 4})
    assert rep2["n_fallback_num_options"] == 0
    rec2 = json.loads((arm_dir / "mmlu_pro.jsonl").read_text(encoding="utf-8").strip())
    assert rec2["num_options"] == 4
    assert rec2["samples"][0]["strict_pred"] is None
    assert rec2["samples"][0]["lenient_pred"] == "B"
    assert rec2["samples"][0]["lenient_correct"] is True

    # Pass 3: even if a record was previously poisoned with num_options=10, dataset map wins.
    rec2["num_options"] = 10
    (arm_dir / "mmlu_pro.jsonl").write_text(json.dumps(rec2) + "\n", encoding="utf-8")
    regrade_mmlu_pro_arm(arm_dir, num_options_by_id={"200": 4})
    rec3 = json.loads((arm_dir / "mmlu_pro.jsonl").read_text(encoding="utf-8").strip())
    assert rec3["num_options"] == 4
    assert rec3["samples"][0]["strict_pred"] is None
    assert rec3["samples"][0]["lenient_pred"] == "B"


def test_regrade_two_phase_atomic_across_arms_and_corrupt_validation(tmp_path: Path):
    """Reviewer 1 S2 + M4: bad second arm / corrupt summary / truncated JSONL leaves disk untouched."""
    root = tmp_path / "model_root"
    _write_fake_experiment_root(root)
    arm_a_jsonl = root / "eval" / "norm_sft_fs_overlap" / "mmlu_pro.jsonl"
    arm_a_summary = root / "eval" / "norm_sft_fs_overlap" / "summary.json"
    orig_a_jsonl = arm_a_jsonl.read_text(encoding="utf-8")
    orig_a_summary = arm_a_summary.read_text(encoding="utf-8")

    # Add corrupt second arm arm_z (sorts after norm_sft_fs_overlap).
    arm_z = root / "eval" / "z_bad_arm"
    arm_z.mkdir(parents=True)
    (arm_z / "mmlu_pro.jsonl").write_text("{not valid json\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Malformed JSON"):
        regrade_experiment_root(root, dry_run=False)

    # First arm must remain byte-for-byte untouched!
    assert arm_a_jsonl.read_text(encoding="utf-8") == orig_a_jsonl
    assert arm_a_summary.read_text(encoding="utf-8") == orig_a_summary
    assert not (root / "eval" / "summary.md").exists()
    assert not (root / "comparison_summary.md").exists()

    # Corrupt summary.json (benchmarks: null) must raise without rewriting JSONL.
    bad_sum_arm = tmp_path / "bad_sum_arm"
    bad_sum_arm.mkdir()
    rec_text = json.dumps({"id": "1", "gold": "A", "samples": [{"response": r"\boxed{A}"}]}) + "\n"
    (bad_sum_arm / "mmlu_pro.jsonl").write_text(rec_text, encoding="utf-8")
    (bad_sum_arm / "summary.json").write_text(
        json.dumps({"run_name": "sft", "benchmarks": None}), encoding="utf-8"
    )
    with pytest.raises(ValueError, match="Corrupt summary.json"):
        regrade_mmlu_pro_arm(bad_sum_arm)
    assert (bad_sum_arm / "mmlu_pro.jsonl").read_text(encoding="utf-8") == rec_text

    # Truncated empty mmlu_pro.jsonl when summary.json expects n_items=500 must fail loudly.
    trunc_arm = tmp_path / "trunc_arm"
    trunc_arm.mkdir()
    (trunc_arm / "mmlu_pro.jsonl").write_text("", encoding="utf-8")
    trunc_sum = json.dumps(
        {"run_name": "sft", "benchmarks": {"mmlu_pro": {"n_items": 500, "n_samples": 1, "strict_acc": 0.4}}}
    )
    (trunc_arm / "summary.json").write_text(trunc_sum, encoding="utf-8")
    with pytest.raises(ValueError, match="Item count mismatch"):
        regrade_mmlu_pro_arm(trunc_arm)
    assert (trunc_arm / "summary.json").read_text(encoding="utf-8") == trunc_sum


def test_regrade_missing_summary_and_legacy_xml_valid_samples(tmp_path: Path):
    """Reviewer 1 S3: no KeyError when summary.json is absent and samples omit grading keys."""
    arm_dir = tmp_path / "minimal_arm"
    arm_dir.mkdir()
    records = [
        {"id": "1", "gold": "E", "samples": [{"response": r"$\boxed{\text{E}}$", "num_gen_tokens": 10}]},
        {
            "id": "2",
            "gold": "C",
            "samples": [{"response": r"$\boxed{\text{C) Formal}}$", "xml_valid": True, "num_gen_tokens": 20}],
        },
    ]
    (arm_dir / "mmlu_pro.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in records), encoding="utf-8"
    )
    rep = regrade_mmlu_pro_arm(arm_dir)
    assert rep["updated_summary_json"] is False
    assert rep["old_strict"] == pytest.approx(0.0)
    assert rep["old_boxed"] == pytest.approx(0.5)
    assert rep["new_strict"] == pytest.approx(1.0)
    assert rep["new_boxed"] == pytest.approx(1.0)


def test_regrade_exact_schema_parity_with_evaluate_benchmark(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Reviewer 1 M6: regrade_mmlu_pro_arm matches evaluate_benchmark schema for n=1 and n=2."""
    items = [
        {"id": "10", "question": "Q1", "gold": "E", "num_options": 10},
        {"id": "11", "question": "Q2", "gold": "B", "num_options": 4},
    ]

    for n_samples, fake_gens in [
        (1, [[(r"$\boxed{\text{E}}$", 12)], [(r"Option B, maybe $\boxed{\text{H}}$", 15)]]),
        (
            2,
            [
                [(r"$\boxed{\text{E}}$", 12), (r"$\boxed{\text{C) Other}}$", 18)],
                [(r"$\boxed{\text{B}}$", 10), (r"$\boxed{\text{H}}$", 14)],
            ],
        ),
    ]:
        arm_dir = tmp_path / f"parity_n{n_samples}"
        arm_dir.mkdir()
        jsonl_path = arm_dir / "mmlu_pro.jsonl"

        monkeypatch.setattr(
            "scripts.eval_benchmarks.generate_responses_batched",
            lambda *args, **kwargs: fake_gens,
        )
        orig_summary = evaluate_benchmark(
            model=object(),
            tokenizer=object(),
            benchmark="mmlu_pro",
            items=items,
            n_samples=n_samples,
            temperature=0.6 if n_samples > 1 else 0.0,
            predictions_path=jsonl_path,
        )
        (arm_dir / "summary.json").write_text(
            json.dumps({"run_name": arm_dir.name, "benchmarks": {"mmlu_pro": orig_summary}}, indent=2),
            encoding="utf-8",
        )
        before_jsonl = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
        before_sum = json.loads((arm_dir / "summary.json").read_text(encoding="utf-8"))

        regrade_mmlu_pro_arm(arm_dir)

        after_jsonl = [json.loads(line) for line in jsonl_path.read_text(encoding="utf-8").splitlines()]
        after_sum = json.loads((arm_dir / "summary.json").read_text(encoding="utf-8"))
        assert after_jsonl == before_jsonl
        assert after_sum == before_sum


def test_regrade_direct_eval_dir_dataset_loader_cli_and_cpu_only_imports(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
):
    """Covers direct eval_dir, split-first dataset loading, CLI modes, and zero torch/transformers imports."""
    # 1. Direct eval_dir mode refreshes eval/summary.md and does NOT write comparison_summary.* inside eval_dir.
    root = tmp_path / "direct_root"
    _write_fake_experiment_root(root)
    eval_dir = root / "eval"
    rep = regrade_experiment_root(eval_dir, num_options_by_id={"134": 10, "140": 10, "174": 10, "200": 4})
    assert rep["is_experiment_root"] is False
    assert (eval_dir / "summary.md").is_file()
    assert not (eval_dir / "comparison_summary.md").exists()

    # 2. Reviewer 1 M3: load_mmlu_pro_num_options_map requests split='test' first.
    calls: list[tuple[str, str | None]] = []

    def _fake_load_dataset(name: str, split: str | None = None):
        calls.append((name, split))
        if split != "test":
            raise ConnectionError("offline validation split missing")
        return [{"question_id": 42, "options": ["a", "b", "c", "d"]}]

    import datasets as _datasets_mod

    monkeypatch.setattr(_datasets_mod, "load_dataset", _fake_load_dataset)
    mapping = load_mmlu_pro_num_options_map()
    assert mapping == {"42": 4}
    assert calls == [("TIGER-Lab/MMLU-Pro", "test")]

    # 3. CLI tests: auto fallback warning + dataset strict failure + dry_run immutability.
    cli_root = tmp_path / "cli_root"
    _write_fake_experiment_root(cli_root)
    cli_jsonl = cli_root / "eval" / "norm_sft_fs_overlap" / "mmlu_pro.jsonl"
    orig_cli_jsonl = cli_jsonl.read_text(encoding="utf-8")

    monkeypatch.setattr(
        "scripts.regrade_mmlu_pro.load_mmlu_pro_num_options_map",
        lambda: (_ for _ in ()).throw(RuntimeError("offline cache missing")),
    )
    regrade_main(["--roots", str(cli_root), "--num_options_source", "auto", "--dry_run"])
    captured = capsys.readouterr()
    assert "WARNING: Could not load TIGER-Lab/MMLU-Pro" in captured.err
    assert "Dry run complete" in captured.out
    assert "fallback num_options=10" in captured.out
    assert cli_jsonl.read_text(encoding="utf-8") == orig_cli_jsonl

    with pytest.raises(RuntimeError, match="offline cache missing"):
        regrade_main(["--roots", str(cli_root), "--num_options_source", "dataset", "--dry_run"])

    # 4. Reviewer 1 M5: direct script execution + zero torch/transformers import in fresh subprocess.
    script_path = Path(__file__).resolve().parent.parent / "scripts" / "regrade_mmlu_pro.py"
    proc = subprocess.run(
        [sys.executable, str(script_path), "--roots", str(cli_root), "--num_options_source", "default", "--dry_run"],
        capture_output=True,
        text=True,
        check=True,
    )
    assert "norm_sft_fs_overlap" in proc.stdout
    assert "Dry run complete" in proc.stdout

    import_check = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys, scripts.regrade_mmlu_pro; "
            "assert 'torch' not in sys.modules and 'transformers' not in sys.modules",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    assert import_check.returncode == 0


def test_regrade_fix_diff_edge_cases(tmp_path: Path, capsys: pytest.CaptureFixture[str]):
    """Fix-diff review S2, M3, M4: null sibling summary, float n_items, n_samples mismatch, direct arm, multi-root."""
    # 1. S2: Sibling arm with null benchmarks and null run_name must not crash post-commit summary rendering.
    root = tmp_path / "sibling_null_root"
    _write_fake_experiment_root(root)
    bad_sibling = root / "eval" / "z_math_only"
    bad_sibling.mkdir(parents=True)
    (bad_sibling / "summary.json").write_text(
        json.dumps({"run_name": None, "benchmarks": None}), encoding="utf-8"
    )
    regrade_experiment_root(root, num_options_by_id={"134": 10, "140": 10, "174": 10, "200": 4})
    assert (root / "eval" / "summary.md").is_file()
    assert (root / "comparison_summary.md").is_file()

    # 2. M3: Float n_items (legacy summarize_eval_results format) must still trigger truncation guard.
    float_arm = tmp_path / "legacy_float_arm"
    float_arm.mkdir()
    (float_arm / "mmlu_pro.jsonl").write_text("", encoding="utf-8")
    orig_float_sum = json.dumps(
        {"run_name": "sft", "benchmarks": {"mmlu_pro": {"n_items": 500.0, "n_samples": 1, "strict_acc": 0.42}}}
    )
    (float_arm / "summary.json").write_text(orig_float_sum, encoding="utf-8")
    with pytest.raises(ValueError, match="Item count mismatch"):
        regrade_mmlu_pro_arm(float_arm)
    assert (float_arm / "summary.json").read_text(encoding="utf-8") == orig_float_sum

    # 3. M4: n_samples mismatch between JSONL and summary.json must fail loudly without modifying files.
    mismatch_arm = tmp_path / "mismatch_n_samples"
    mismatch_arm.mkdir()
    rec_line = json.dumps({"id": "1", "gold": "A", "n_samples": 1, "samples": [{"response": r"\boxed{A}"}]}) + "\n"
    (mismatch_arm / "mmlu_pro.jsonl").write_text(rec_line, encoding="utf-8")
    mismatch_sum = json.dumps(
        {"run_name": "sft", "benchmarks": {"mmlu_pro": {"n_items": 1, "n_samples": 4, "strict_acc": 0.0}}}
    )
    (mismatch_arm / "summary.json").write_text(mismatch_sum, encoding="utf-8")
    with pytest.raises(ValueError, match="Sample count mismatch"):
        regrade_mmlu_pro_arm(mismatch_arm)
    assert (mismatch_arm / "mmlu_pro.jsonl").read_text(encoding="utf-8") == rec_line

    # 4. M4: require_exact_num_options=True fails loudly when an ID is absent from dataset map.
    partial_arm = tmp_path / "partial_map_arm"
    partial_arm.mkdir()
    (partial_arm / "mmlu_pro.jsonl").write_text(rec_line, encoding="utf-8")
    with pytest.raises(ValueError, match="Missing exact num_options"):
        regrade_mmlu_pro_arm(partial_arm, num_options_by_id={"999": 4}, require_exact_num_options=True)

    # 5. M4: Direct arm directory via regrade_experiment_root updates arm in place without writing parent summary.md.
    direct_parent = tmp_path / "direct_arm_parent"
    _write_fake_experiment_root(direct_parent)
    direct_arm_dir = direct_parent / "eval" / "norm_sft_fs_overlap"
    rep = regrade_experiment_root(
        direct_arm_dir,
        num_options_by_id={"134": 10, "140": 10, "174": 10, "200": 4},
    )
    assert rep["is_direct_arm"] is True
    assert not (direct_parent / "eval" / "summary.md").exists()
    assert not (direct_parent / "comparison_summary.md").exists()
    assert json.loads((direct_arm_dir / "summary.json").read_text(encoding="utf-8"))["benchmarks"]["mmlu_pro"]["strict_acc"] == pytest.approx(0.5)

    # 6. M4: Multi-root two-phase atomicity via regrade_main(["--roots", good, bad]).
    good_root = tmp_path / "multi_good"
    _write_fake_experiment_root(good_root)
    good_jsonl = good_root / "eval" / "norm_sft_fs_overlap" / "mmlu_pro.jsonl"
    orig_good_jsonl = good_jsonl.read_text(encoding="utf-8")
    bad_root = tmp_path / "multi_bad"
    (bad_root / "eval" / "broken").mkdir(parents=True)
    (bad_root / "eval" / "broken" / "mmlu_pro.jsonl").write_text("{corrupt\n", encoding="utf-8")

    with pytest.raises(ValueError, match="Malformed JSON"):
        regrade_main(["--roots", str(good_root), str(bad_root), "--num_options_source", "default"])
    assert good_jsonl.read_text(encoding="utf-8") == orig_good_jsonl
    assert not (good_root / "comparison_summary.md").exists()
    _ = capsys.readouterr()
