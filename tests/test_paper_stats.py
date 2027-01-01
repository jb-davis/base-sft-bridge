"""CPU unit tests for scripts/paper_stats.py."""

from __future__ import annotations

import json
import math
from pathlib import Path

import numpy as np
import pytest
import torch

from scripts.paper_stats import (
    bootstrap_ci_1d,
    compute_grpo_rollout_and_entropy_stats,
    compute_stage_bootstrap_stats,
    compute_suffix_delta_stats,
    correlation_with_permutation_p,
    exact_mcnemar_pvalue,
    paired_bootstrap_diff,
    render_markdown,
    stratified_macro_bootstrap,
)


def test_exact_mcnemar_pvalue_known_binomial_tails() -> None:
    # 10 discordant pairs all favoring A -> exact two-sided p = 2 * (0.5^10) = 1/512
    a = np.array([1] * 15 + [0] * 5, dtype=bool)
    b = np.array([1] * 5 + [0] * 15, dtype=bool)
    res = exact_mcnemar_pvalue(a, b)
    assert res["n10_a_only"] == 10 and res["n01_b_only"] == 0
    assert res["p_value"] == pytest.approx(2.0 / 1024.0, rel=1e-9)

    # Identical arrays -> p = 1.0
    assert exact_mcnemar_pvalue(a, a)["p_value"] == 1.0
    # Balanced discordant pairs -> p = 1.0
    c = np.array([1, 1, 0, 0], dtype=bool)
    d = np.array([0, 0, 1, 1], dtype=bool)
    assert exact_mcnemar_pvalue(c, d)["p_value"] == pytest.approx(1.0, abs=1e-12)


def test_bootstrap_and_correlation_primitives() -> None:
    vals = np.array([100.0] * 80 + [0.0] * 20)
    ci = bootstrap_ci_1d(vals, n_boot=2000, seed=7)
    assert ci["mean"] == pytest.approx(80.0)
    assert 70.0 < ci["ci_lo"] < 80.0 < ci["ci_hi"] < 90.0

    a = np.array([100.0] * 90 + [0.0] * 10)
    b = np.array([100.0] * 70 + [0.0] * 30)
    diff = paired_bootstrap_diff(a, b, n_boot=2000, seed=7)
    assert diff["diff"] == pytest.approx(20.0)
    assert diff["ci_lo"] > 0.0 and diff["p_boot"] < 0.01

    strat = stratified_macro_bootstrap([a, b], [b, b], n_boot=2000, seed=7)
    assert strat["value"] == pytest.approx(10.0)
    assert strat["ci_lo"] > 0.0

    # Monotone correlation with ties
    x = np.array([1.0, 2.0, 2.0, 4.0, 5.0, 6.0, 7.0, 8.0])
    y = np.array([10.0, 20.0, 20.0, 40.0, 50.0, 60.0, 70.0, 80.0])
    corr = correlation_with_permutation_p(x, y, n_perm=2000, seed=7)
    assert corr["pearson_r"] == pytest.approx(1.0, abs=1e-9)
    assert corr["spearman_rho"] == pytest.approx(1.0, abs=1e-9)
    assert corr["pearson_p"] < 0.01 and corr["spearman_p"] < 0.01


def test_suffix_and_stage_bootstrap_end_to_end(tmp_path: Path) -> None:
    suf_dir = tmp_path / "suf20k"
    suf_dir.mkdir()
    # 4 branches: 2 drop >100x (-6.0, -5.0), 1 drops >4x (-2.0), 1 neutral (-0.1)
    deltas = torch.tensor(
        [
            [-6.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-5.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
            [-0.1, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
        ],
        dtype=torch.float16,
    )
    torch.save(
        {"metadata": {"num_examples": 10}, "delta_logp": deltas},
        suf_dir / "raw_suffix_deltas_Qwen3-4B-Base_n10_w8.pt",
    )
    # Also exercise the bayes_w8 tau_y=0.0 vs tau_y=0.05 comparison branch
    bw8_records = [
        {
            "target_ids": torch.tensor([10, 20, 30, 99], dtype=torch.int32),
            "q0_probs": torch.tensor([0.02, 0.50, 0.80, 0.90], dtype=torch.float16),
            "fs_blind": {
                "alt_ids": torch.tensor(
                    [[11, 12], [21, 22], [31, 32], [98, -1]], dtype=torch.int32
                ),
                "alt_scores": torch.tensor(
                    [[0.40, 0.01], [0.30, 0.01], [0.01, 0.01], [0.20, 0.0]], dtype=torch.float16
                ),
                "max_score": torch.tensor([0.40, 0.50, 0.80, 0.90], dtype=torch.float16),
            },
        }
    ]
    torch.save(
        {"metadata": {"eos_token_id": 99}, "records": bw8_records},
        suf_dir / "sets_Qwen3-4B-Base_n10_bayes_w8.pt",
    )
    suf_stats = compute_suffix_delta_stats(suf_dir)
    q = suf_stats["Qwen3-4B-Base"]
    assert q["num_branches"] == 4
    assert q["frac_drop_gt_100x"] == pytest.approx(0.5)
    assert q["frac_drop_gt_4x"] == pytest.approx(0.75)
    assert q["frac_near_neutral_ge_neg05"] == pytest.approx(0.25)
    tc = q["bayes_w8_tau_y_compare"]
    assert tc["tau_y_0"]["n_tokens"] == 4
    assert tc["tau_y_0"]["mean_set_size"] == pytest.approx(1.5)  # pos 0 and 1 open, pos 2 singleton, pos 3 forced EOS
    assert tc["tau_y_0.05"]["support_gated_frac"] == pytest.approx(0.25)  # pos 0 gated (q0=0.02 < 0.05)
    assert tc["tau_y_0.05"]["mean_set_size"] == pytest.approx(1.25)

    # Synthetic Stage-2 eval predictions for 3 models x 2 arms (sft vs set_kd_suf)
    s2_root = tmp_path / "grpo_runs"
    for mod in ("Qwen3-4B-Base", "gemma-3-4b-pt", "Llama-3.1-8B"):
        for arm_name, ok_count in (("sft", 6), ("set_kd_suf_bw8" if mod == "Qwen3-4B-Base" else "set_kd_suf_bw8_ty005", 8)):
            d = s2_root / mod / "eval" / arm_name
            d.mkdir(parents=True)
            for b in ("math500", "amc23", "minervamath", "mmlu_pro"):
                rows = []
                for i in range(10):
                    ok = i < ok_count
                    rec = {"id": f"{b}_{i}", "strict_acc": 1.0 if ok else 0.0}
                    if b == "amc23":
                        rec["samples"] = [{"strict_correct": ok}, {"strict_correct": ok}]
                    rows.append(json.dumps(rec))
                (d / f"{b}.jsonl").write_text("\n".join(rows) + "\n", encoding="utf-8")

    s2_stats = compute_stage_bootstrap_stats(s2_root, ("sft", "set_kd_suf"), n_boot=500, seed=42)
    diff = s2_stats["paired_set_kd_suf_vs_all_macro"]["set_kd_suf_minus_sft"]["all4_avg"]
    assert diff["value"] == pytest.approx(20.0, abs=1e-6)
    assert diff["ci_lo"] > 0.0

    md = render_markdown({"suffix_delta_stats": suf_stats, "stage2_grpo_bootstrap": s2_stats})
    assert "Qwen3-4B-Base" in md and "set_kd_suf_minus_sft" in md


def test_real_archived_grpo_rollout_and_entropy_stats() -> None:
    repo_root = Path(__file__).resolve().parent.parent
    s2_dir = repo_root / "results" / "stage2_grpo"
    if not s2_dir.is_dir():
        pytest.skip("Archived results/stage2_grpo not present")
    res = compute_grpo_rollout_and_entropy_stats(
        repo_root / "outputs" / "grpo_runs", s2_dir, n_boot=2000, seed=42
    )
    corrs = res["entropy_correlations_n15"]
    assert corrs["delta_math3_vs_sft"]["n"] == 15
    assert corrs["delta_math3_vs_sft"]["pearson_r"] > 0.70
    assert corrs["delta_unseen_numina_p16_vs_sft"]["pearson_r"] > 0.70
    assert corrs["delta_math3_vs_sft"]["pearson_p"] < 0.01
    assert corrs["delta_unseen_numina_p16_vs_sft"]["pearson_p"] < 0.01
