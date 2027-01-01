"""Compute publication statistics for the TMLR paper (pure CPU, read-only).

Reads existing artifacts already on disk (zero training, zero GPU required):
  1. Full-corpus W=8 suffix delta distributions (``data_cache/suf20k/raw_suffix_deltas_*_w8.pt``)
     and ``tau_y=0.0`` vs. ``tau_y=0.05`` parity on ``sets_*_bayes_w8.pt``.
  2. Per-item evaluation predictions (``outputs/{set_nll_runs,grpo_runs}/<MODEL>/eval/<ARM>/*.jsonl``)
     for stratified paired bootstrap 95% CIs, bootstrap two-sided p-values, and exact
     two-sided McNemar p-values on binary benchmarks.
  3. Stage-2 Dr. GRPO starting-entropy associations (Pearson ``r`` on ``log10(H_0)`` and
     Spearman ``rho`` with exact permutation p-values) plus paired step-level bootstrap CIs
     over the last 20 unseen NuminaMath rollout steps (steps 181-200, paired by identical seed).

Usage:
    python3 -m scripts.paper_stats --out_dir results
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import numpy as np
import torch

from src.sets import materialize_token_sets_with_stats

MODELS: tuple[str, ...] = ("Qwen3-4B-Base", "gemma-3-4b-pt", "Llama-3.1-8B")
BENCHMARKS: tuple[str, ...] = ("math500", "amc23", "minervamath", "mmlu_pro")
MATH_BENCHMARKS: tuple[str, ...] = ("math500", "amc23", "minervamath")
BINARY_BENCHMARKS: tuple[str, ...] = ("math500", "minervamath", "mmlu_pro")

STAGE2_METHODS: tuple[str, ...] = (
    "base_0shot",
    "sft",
    "dft",
    "prift_prob",
    "asft",
    "set_kd_suf",
)
STAGE1_METHODS: tuple[str, ...] = (
    "base_0shot",
    "base_4shot",
    "sft",
    "dft",
    "prift_prob",
    "prift_mass",
    "asft",
    "set_kd_fs_blind",
    "set_kd_suf",
)


def _concrete_arm(model: str, method: str) -> str:
    if method == "set_kd_suf":
        return "set_kd_suf_bw8" if model == "Qwen3-4B-Base" else "set_kd_suf_bw8_ty005"
    return method


# ---------------------------------------------------------------------------
# Statistical Primitives (Exact McNemar, Paired Bootstrap, Spearman/Pearson)
# ---------------------------------------------------------------------------


def exact_mcnemar_pvalue(a_correct: np.ndarray, b_correct: np.ndarray) -> dict[str, Any]:
    """Exact two-sided McNemar test on paired binary outcomes (uses exact binomial tail)."""
    a = np.asarray(a_correct, dtype=np.bool_)
    b = np.asarray(b_correct, dtype=np.bool_)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Expected matching 1D binary arrays, got {a.shape} and {b.shape}.")
    n01 = int(np.sum((~a) & b))  # B right, A wrong
    n10 = int(np.sum(a & (~b)))  # A right, B wrong
    n_disc = n01 + n10
    if n_disc == 0:
        return {"n": int(len(a)), "n10_a_only": 0, "n01_b_only": 0, "p_value": 1.0}
    k = min(n01, n10)
    # Sum binomial probabilities P(X <= k) for X ~ Bin(n_disc, 0.5) using log-gamma for stability.
    log2_n = -n_disc * math.log(2.0)
    lg_n1 = math.lgamma(n_disc + 1)
    tail = 0.0
    for i in range(k + 1):
        log_p = lg_n1 - math.lgamma(i + 1) - math.lgamma(n_disc - i + 1) + log2_n
        tail += math.exp(log_p)
    p_val = min(1.0, 2.0 * tail)
    return {
        "n": int(len(a)),
        "n10_a_only": n10,
        "n01_b_only": n01,
        "p_value": float(p_val),
    }


def _bootstrap_indices(n: int, n_boot: int, rng: np.random.Generator) -> np.ndarray:
    return rng.integers(0, n, size=(n_boot, n), dtype=np.int32)


def bootstrap_ci_1d(
    vals: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Percentile 95% bootstrap CI for the mean of a 1D per-item metric array (in %)."""
    arr = np.asarray(vals, dtype=np.float64)
    mean_val = float(np.mean(arr))
    if len(arr) == 0:
        return {"mean": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "se": 0.0}
    rng = np.random.default_rng(seed)
    idx = _bootstrap_indices(len(arr), n_boot, rng)
    boot_means = np.mean(arr[idx], axis=1)
    lo, hi = np.percentile(boot_means, [2.5, 97.5])
    return {
        "mean": mean_val,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "se": float(np.std(boot_means, ddof=1)),
    }


def paired_bootstrap_diff(
    a_vals: np.ndarray,
    b_vals: np.ndarray,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Paired bootstrap 95% CI and two-sided p-value for ``mean(a_vals - b_vals)``."""
    a = np.asarray(a_vals, dtype=np.float64)
    b = np.asarray(b_vals, dtype=np.float64)
    if a.shape != b.shape or a.ndim != 1:
        raise ValueError(f"Expected matching 1D arrays, got {a.shape} and {b.shape}.")
    diff = a - b
    obs = float(np.mean(diff))
    rng = np.random.default_rng(seed)
    idx = _bootstrap_indices(len(diff), n_boot, rng)
    boot_diffs = np.mean(diff[idx], axis=1)
    lo, hi = np.percentile(boot_diffs, [2.5, 97.5])
    # Two-sided bootstrap p-value (percentile sign test with +1/(B+1) continuity correction)
    p_le = float((np.sum(boot_diffs <= 0.0) + 1) / (n_boot + 1))
    p_ge = float((np.sum(boot_diffs >= 0.0) + 1) / (n_boot + 1))
    p_two = min(1.0, 2.0 * min(p_le, p_ge))
    return {
        "diff": obs,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "se": float(np.std(boot_diffs, ddof=1)),
        "p_boot": p_two,
    }


def stratified_macro_bootstrap(
    per_group_a: Sequence[np.ndarray],
    per_group_b: Sequence[np.ndarray] | None = None,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, float]:
    """Stratified item-level bootstrap over equally weighted (model, benchmark) strata.

    Each stratum resamples its own items with replacement (preserving exact benchmark sizes:
    500 MATH-500, 40 AMC23, 272 MinervaMath, 500 MMLU-Pro) and averages the stratum means.
    """
    if not per_group_a:
        return {"value": 0.0, "ci_lo": 0.0, "ci_hi": 0.0, "se": 0.0}
    rng = np.random.default_rng(seed)
    k = len(per_group_a)
    boot_sum = np.zeros(n_boot, dtype=np.float64)
    obs_sum = 0.0
    for g_idx in range(k):
        a = np.asarray(per_group_a[g_idx], dtype=np.float64)
        vals = a if per_group_b is None else (a - np.asarray(per_group_b[g_idx], dtype=np.float64))
        obs_sum += float(np.mean(vals))
        idx = _bootstrap_indices(len(vals), n_boot, rng)
        boot_sum += np.mean(vals[idx], axis=1)
    obs = obs_sum / float(k)
    boot_macro = boot_sum / float(k)
    lo, hi = np.percentile(boot_macro, [2.5, 97.5])
    out: dict[str, float] = {
        "value": obs,
        "ci_lo": float(lo),
        "ci_hi": float(hi),
        "se": float(np.std(boot_macro, ddof=1)),
    }
    if per_group_b is not None:
        p_le = float((np.sum(boot_macro <= 0.0) + 1) / (n_boot + 1))
        p_ge = float((np.sum(boot_macro >= 0.0) + 1) / (n_boot + 1))
        out["p_boot"] = min(1.0, 2.0 * min(p_le, p_ge))
    return out


def _rankdata_avg(x: np.ndarray) -> np.ndarray:
    """Average-tie ranking (exact Spearman helper, zero scipy dependency)."""
    arr = np.asarray(x, dtype=np.float64)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(len(arr), dtype=np.float64)
    i = 0
    while i < len(arr):
        j = i + 1
        while j < len(arr) and arr[order[j]] == arr[order[i]]:
            j += 1
        avg_r = 0.5 * (i + j - 1) + 1.0
        ranks[order[i:j]] = avg_r
        i = j
    return ranks


def correlation_with_permutation_p(
    x: np.ndarray,
    y: np.ndarray,
    *,
    n_perm: int = 20000,
    seed: int = 42,
) -> dict[str, float]:
    """Compute Pearson ``r`` and Spearman ``rho`` with two-sided permutation p-values."""
    xv = np.asarray(x, dtype=np.float64)
    yv = np.asarray(y, dtype=np.float64)
    if len(xv) < 3:
        return {"pearson_r": 0.0, "pearson_p": 1.0, "spearman_rho": 0.0, "spearman_p": 1.0}

    def _pearson(a: np.ndarray, b: np.ndarray) -> float:
        da = a - np.mean(a)
        db = b - np.mean(b)
        denom = float(np.sqrt(np.sum(da * da) * np.sum(db * db)))
        return float(np.sum(da * db) / denom) if denom > 1e-15 else 0.0

    r_obs = _pearson(xv, yv)
    rx = _rankdata_avg(xv)
    ry = _rankdata_avg(yv)
    rho_obs = _pearson(rx, ry)

    rng = np.random.default_rng(seed)
    dx = xv - np.mean(xv)
    dy = yv - np.mean(yv)
    dx_norm = dx / max(float(np.sqrt(np.sum(dx * dx))), 1e-15)
    dy_norm = dy / max(float(np.sqrt(np.sum(dy * dy))), 1e-15)

    drx = rx - np.mean(rx)
    dry = ry - np.mean(ry)
    drx_norm = drx / max(float(np.sqrt(np.sum(drx * drx))), 1e-15)
    dry_norm = dry / max(float(np.sqrt(np.sum(dry * dry))), 1e-15)

    cnt_r = 0
    cnt_rho = 0
    for _ in range(n_perm):
        perm = rng.permutation(len(xv))
        if abs(float(np.dot(dx_norm, dy_norm[perm]))) >= abs(r_obs) - 1e-12:
            cnt_r += 1
        if abs(float(np.dot(drx_norm, dry_norm[perm]))) >= abs(rho_obs) - 1e-12:
            cnt_rho += 1

    return {
        "n": int(len(xv)),
        "pearson_r": r_obs,
        "pearson_p": float((cnt_r + 1) / (n_perm + 1)),
        "spearman_rho": rho_obs,
        "spearman_p": float((cnt_rho + 1) / (n_perm + 1)),
    }


# ---------------------------------------------------------------------------
# Part 1: Full-Corpus W=8 Suffix Delta Distribution & tau_y Comparison
# ---------------------------------------------------------------------------


def compute_suffix_delta_stats(
    suf_dir: Path,
    probe_dir: Path | None = None,
) -> dict[str, Any]:
    """Compute exact W=8 continuation-likelihood drop statistics across all 3 models."""
    out: dict[str, Any] = {}
    log100 = math.log(100.0)  # 4.605170186
    log10 = math.log(10.0)  # 2.302585093
    log4 = math.log(4.0)  # 1.386294361

    for model in MODELS:
        # Prefer full 20k raw_suffix_deltas under data_cache/suf20k, fallback to 500-example probe.
        cand_files = sorted(glob.glob(str(suf_dir / f"raw_suffix_deltas_{model}_*_w8.pt")))
        if not cand_files and probe_dir is not None:
            cand_files = sorted(glob.glob(str(probe_dir / f"raw_suffix_deltas_{model}_*_w8.pt")))
        if not cand_files:
            continue

        raw_path = Path(cand_files[-1])
        raw = torch.load(raw_path, map_location="cpu", weights_only=False)
        delta_logp = raw["delta_logp"].to(dtype=torch.float64)
        # delta_logp is zero-padded past W_t, so sum(dim=-1) is exact W_t <= 8 log-likelihood ratio.
        d8 = delta_logp.sum(dim=-1).numpy()
        n_b = int(d8.size)
        meta = dict(raw.get("metadata") or {})

        q10, q25, q50, q75, q90 = np.percentile(d8, [10, 25, 50, 75, 90]).tolist()
        # Histogram bins in nats for bimodal cliff inspection
        bin_edges = [-100.0, -20.0, -10.0, -log100, -log10, -log4, -0.5, 0.0, 0.5, 2.0, 100.0]
        hist_counts, _ = np.histogram(d8, bins=bin_edges)

        entry: dict[str, Any] = {
            "source_file": str(raw_path),
            "num_examples": int(meta.get("num_examples", 0)),
            "num_branches": n_b,
            "frac_drop_gt_100x": float(np.mean(d8 < -log100)),
            "frac_drop_gt_10x": float(np.mean(d8 < -log10)),
            "frac_drop_gt_4x": float(np.mean(d8 < -log4)),
            "frac_near_neutral_ge_neg05": float(np.mean(d8 >= -0.5)),
            "frac_ge_0": float(np.mean(d8 >= 0.0)),
            "mean_delta_nats": float(np.mean(d8)),
            "quantiles_nats": {
                "p10": float(q10),
                "p25": float(q25),
                "p50": float(q50),
                "p75": float(q75),
                "p90": float(q90),
            },
            "hist_edges_nats": [round(e, 4) for e in bin_edges],
            "hist_fracs": [round(float(c) / max(n_b, 1), 6) for c in hist_counts.tolist()],
        }

        # Check tau_y=0.0 vs tau_y=0.05 difference on the full bayes_w8 cache if present
        bw8_files = sorted(glob.glob(str(suf_dir / f"sets_{model}_*_bayes_w8.pt")))
        if bw8_files:
            bw8_path = Path(bw8_files[-1])
            bw8_payload = torch.load(bw8_path, map_location="cpu", weights_only=False)
            recs = bw8_payload["records"]
            bw8_meta = dict(bw8_payload.get("metadata") or {})
            forced = bw8_meta.get("force_singleton_ids")
            if forced is None:
                eos_id = bw8_meta.get("eos_token_id")
                forced = [int(eos_id)] if eos_id is not None and int(eos_id) >= 0 else None

            ty_compare: dict[str, dict[str, float]] = {}
            for ty in (0.0, 0.05):
                tot_tok = 0
                tot_sz = 0
                tot_sing = 0
                tot_sup = 0
                # Process in chunks for low RAM
                for start in range(0, len(recs), 512):
                    chunk = recs[start : start + 512]
                    t_cat = torch.cat([r["target_ids"].long() for r in chunk], dim=0)
                    alt_ids = torch.cat([r["fs_blind"]["alt_ids"] for r in chunk], dim=0)
                    alt_scores = torch.cat([r["fs_blind"]["alt_scores"] for r in chunk], dim=0)
                    max_score = torch.cat([r["fs_blind"]["max_score"] for r in chunk], dim=0)
                    q0_cat = torch.cat([r["q0_probs"].float() for r in chunk], dim=0)
                    _, _, stats = materialize_token_sets_with_stats(
                        target_ids=t_cat,
                        alt_ids=alt_ids,
                        alt_scores=alt_scores,
                        max_score=max_score,
                        tau_abs=0.05,
                        tau_rel=0.25,
                        k_max=8,
                        y_scores=q0_cat,
                        tau_y=ty,
                        alpha_y=0.0,
                        force_singleton_ids=forced,
                    )
                    tot_tok += int(stats["total_tokens"])
                    tot_sz += int(stats["total_size"])
                    tot_sing += int(stats["total_singletons"])
                    tot_sup += int(stats["support_gated_count"])
                ty_compare[f"tau_y_{ty:g}"] = {
                    "n_tokens": tot_tok,
                    "mean_set_size": float(tot_sz) / max(tot_tok, 1),
                    "singleton_frac": float(tot_sing) / max(tot_tok, 1),
                    "support_gated_frac": float(tot_sup) / max(tot_tok, 1),
                }
            entry["bayes_w8_tau_y_compare"] = ty_compare
            del bw8_payload, recs

        out[model] = entry
        del raw, delta_logp, d8

    return out


# ---------------------------------------------------------------------------
# Part 2: Per-Item Benchmark Loader & Paired Bootstrap / McNemar Suite
# ---------------------------------------------------------------------------


def _load_eval_items(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Load per-item ``(ids, strict_acc_pct, pass_at_k_pct)`` from a predictions ``.jsonl``."""
    ids: list[str] = []
    accs: list[float] = []
    pks: list[float] = []
    with path.open("r", encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            obj = json.loads(line)
            ids.append(str(obj["id"]))
            acc = float(obj["strict_acc"])
            accs.append(100.0 * acc)
            # For n_samples > 1 (AMC23@16), pass@16 on an item is 100 iff any sample is strict_correct.
            samples = obj.get("samples")
            if isinstance(samples, list) and len(samples) > 1:
                any_ok = any(bool(s.get("strict_correct", False)) for s in samples)
                pks.append(100.0 if any_ok else 0.0)
            else:
                pks.append(100.0 * acc)
    return ids, np.asarray(accs, dtype=np.float64), np.asarray(pks, dtype=np.float64)


def compute_stage_bootstrap_stats(
    runs_root: Path,
    methods: Sequence[str],
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute per-benchmark, per-model, and 3-model macro bootstrap CIs & McNemar tests."""
    loaded: dict[str, dict[str, dict[str, tuple[list[str], np.ndarray, np.ndarray]]]] = {}
    for model in MODELS:
        loaded[model] = {}
        eval_root = runs_root / model / "eval"
        for method in methods:
            arm = _concrete_arm(model, method)
            arm_dir = eval_root / arm
            if not arm_dir.is_dir():
                continue
            b_map: dict[str, tuple[list[str], np.ndarray, np.ndarray]] = {}
            ok = True
            for b in BENCHMARKS:
                p = arm_dir / f"{b}.jsonl"
                if not p.is_file():
                    ok = False
                    break
                b_map[b] = _load_eval_items(p)
            if ok:
                loaded[model][method] = b_map

    # Verify identical item ID alignment across methods for every (model, benchmark)
    for model in MODELS:
        ref_method = next(iter(loaded[model]), None)
        if ref_method is None:
            continue
        for b in BENCHMARKS:
            ref_ids = loaded[model][ref_method][b][0]
            for m_key, b_map in loaded[model].items():
                if b_map[b][0] != ref_ids:
                    raise ValueError(
                        f"Item ID mismatch for ({model}, {b}) between {ref_method} and {m_key}!"
                    )

    result: dict[str, Any] = {
        "n_boot": n_boot,
        "seed": seed,
        "per_model": {},
        "macro_3model": {},
        "paired_vs_sft_macro": {},
        "paired_set_kd_suf_vs_all_macro": {},
        "paired_set_kd_suf_vs_all_per_model": {},
    }

    # 1) Per-model single-arm CIs
    for model in MODELS:
        m_out: dict[str, Any] = {}
        for m_key, b_map in loaded[model].items():
            entry: dict[str, Any] = {}
            for b in BENCHMARKS:
                entry[b] = bootstrap_ci_1d(b_map[b][1], n_boot=n_boot, seed=seed)
                if b == "amc23":
                    entry["amc23_pass16"] = bootstrap_ci_1d(b_map[b][2], n_boot=n_boot, seed=seed + 1)
            entry["math3_avg"] = stratified_macro_bootstrap(
                [b_map[b][1] for b in MATH_BENCHMARKS], n_boot=n_boot, seed=seed + 2
            )
            entry["all4_avg"] = stratified_macro_bootstrap(
                [b_map[b][1] for b in BENCHMARKS], n_boot=n_boot, seed=seed + 3
            )
            m_out[m_key] = entry
        result["per_model"][model] = m_out

    # 2) 3-Model Macro single-arm CIs
    common_methods = [m for m in methods if all(m in loaded[mod] for mod in MODELS)]
    for m_key in common_methods:
        macro_entry: dict[str, Any] = {}
        for b in BENCHMARKS:
            macro_entry[b] = stratified_macro_bootstrap(
                [loaded[mod][m_key][b][1] for mod in MODELS], n_boot=n_boot, seed=seed + 10
            )
            if b == "amc23":
                macro_entry["amc23_pass16"] = stratified_macro_bootstrap(
                    [loaded[mod][m_key][b][2] for mod in MODELS], n_boot=n_boot, seed=seed + 11
                )
        macro_entry["math3_avg"] = stratified_macro_bootstrap(
            [loaded[mod][m_key][b][1] for mod in MODELS for b in MATH_BENCHMARKS],
            n_boot=n_boot,
            seed=seed + 12,
        )
        macro_entry["all4_avg"] = stratified_macro_bootstrap(
            [loaded[mod][m_key][b][1] for mod in MODELS for b in BENCHMARKS],
            n_boot=n_boot,
            seed=seed + 13,
        )
        result["macro_3model"][m_key] = macro_entry

    # Helper for paired comparison A - B across all 3 models
    def _paired_macro(method_a: str, method_b: str) -> dict[str, Any]:
        comp: dict[str, Any] = {}
        for b in BENCHMARKS:
            comp[b] = stratified_macro_bootstrap(
                [loaded[mod][method_a][b][1] for mod in MODELS],
                [loaded[mod][method_b][b][1] for mod in MODELS],
                n_boot=n_boot,
                seed=seed + 20,
            )
            if b == "amc23":
                comp["amc23_pass16"] = stratified_macro_bootstrap(
                    [loaded[mod][method_a][b][2] for mod in MODELS],
                    [loaded[mod][method_b][b][2] for mod in MODELS],
                    n_boot=n_boot,
                    seed=seed + 21,
                )
            if b in BINARY_BENCHMARKS:
                a_bin = np.concatenate([loaded[mod][method_a][b][1] > 50.0 for mod in MODELS])
                b_bin = np.concatenate([loaded[mod][method_b][b][1] > 50.0 for mod in MODELS])
                comp[f"{b}_mcnemar"] = exact_mcnemar_pvalue(a_bin, b_bin)
        # Pooled binary McNemar across all 3 binary benchmarks x 3 models (n=3,816 items)
        a_pool = np.concatenate(
            [loaded[mod][method_a][b][1] > 50.0 for mod in MODELS for b in BINARY_BENCHMARKS]
        )
        b_pool = np.concatenate(
            [loaded[mod][method_b][b][1] > 50.0 for mod in MODELS for b in BINARY_BENCHMARKS]
        )
        comp["pooled_binary_mcnemar"] = exact_mcnemar_pvalue(a_pool, b_pool)
        comp["math3_avg"] = stratified_macro_bootstrap(
            [loaded[mod][method_a][b][1] for mod in MODELS for b in MATH_BENCHMARKS],
            [loaded[mod][method_b][b][1] for mod in MODELS for b in MATH_BENCHMARKS],
            n_boot=n_boot,
            seed=seed + 22,
        )
        comp["all4_avg"] = stratified_macro_bootstrap(
            [loaded[mod][method_a][b][1] for mod in MODELS for b in BENCHMARKS],
            [loaded[mod][method_b][b][1] for mod in MODELS for b in BENCHMARKS],
            n_boot=n_boot,
            seed=seed + 23,
        )
        return comp

    if "sft" in common_methods:
        for m_key in common_methods:
            if m_key == "sft":
                continue
            result["paired_vs_sft_macro"][f"{m_key}_minus_sft"] = _paired_macro(m_key, "sft")

    if "set_kd_suf" in common_methods:
        for m_key in common_methods:
            if m_key == "set_kd_suf":
                continue
            result["paired_set_kd_suf_vs_all_macro"][f"set_kd_suf_minus_{m_key}"] = _paired_macro(
                "set_kd_suf", m_key
            )

        for model in MODELS:
            pm_comp: dict[str, Any] = {}
            for m_key in common_methods:
                if m_key == "set_kd_suf":
                    continue
                row: dict[str, Any] = {}
                for b in BENCHMARKS:
                    row[b] = paired_bootstrap_diff(
                        loaded[model]["set_kd_suf"][b][1],
                        loaded[model][m_key][b][1],
                        n_boot=n_boot,
                        seed=seed + 30,
                    )
                    if b in BINARY_BENCHMARKS:
                        row[f"{b}_mcnemar"] = exact_mcnemar_pvalue(
                            loaded[model]["set_kd_suf"][b][1] > 50.0,
                            loaded[model][m_key][b][1] > 50.0,
                        )
                row["math3_avg"] = stratified_macro_bootstrap(
                    [loaded[model]["set_kd_suf"][b][1] for b in MATH_BENCHMARKS],
                    [loaded[model][m_key][b][1] for b in MATH_BENCHMARKS],
                    n_boot=n_boot,
                    seed=seed + 31,
                )
                row["all4_avg"] = stratified_macro_bootstrap(
                    [loaded[model]["set_kd_suf"][b][1] for b in BENCHMARKS],
                    [loaded[model][m_key][b][1] for b in BENCHMARKS],
                    n_boot=n_boot,
                    seed=seed + 32,
                )
                pm_comp[f"set_kd_suf_minus_{m_key}"] = row
            result["paired_set_kd_suf_vs_all_per_model"][model] = pm_comp

    return result


# ---------------------------------------------------------------------------
# Part 3: Unseen NuminaMath Rollout Bootstrap & Entropy Correlation Stats
# ---------------------------------------------------------------------------


def compute_grpo_rollout_and_entropy_stats(
    grpo_root: Path,
    results_s2_dir: Path,
    *,
    n_boot: int = 10000,
    seed: int = 42,
) -> dict[str, Any]:
    """Compute paired step-level bootstrap CIs on unseen Numina rollouts & H_0 correlations."""
    # Read grpo_metrics.jsonl (prefer archived results/stage2_grpo if present, else outputs/grpo_runs)
    metrics_by_m: dict[str, dict[str, list[dict[str, Any]]]] = {}
    s2_summary_by_m: dict[str, dict[str, Any]] = {}

    for model in MODELS:
        metrics_by_m[model] = {}
        sum_path = results_s2_dir / model / "comparison_summary.json"
        if not sum_path.is_file():
            sum_path = grpo_root / model / "comparison_summary.json"
        if sum_path.is_file():
            s2_summary_by_m[model] = {
                a["arm"]: a["benchmarks"]
                for a in json.loads(sum_path.read_text(encoding="utf-8")).get("arms", [])
            }
        for method in STAGE2_METHODS:
            arm = _concrete_arm(model, method)
            p_arch = results_s2_dir / model / f"{arm}_metrics.jsonl"
            p_live = grpo_root / model / arm / "grpo_metrics.jsonl"
            p = p_arch if p_arch.is_file() else p_live
            if p.is_file():
                metrics_by_m[model][method] = [
                    json.loads(line) for line in p.read_text(encoding="utf-8").splitlines() if line.strip()
                ]

    out: dict[str, Any] = {
        "unseen_numina_last20_paired_vs_sft_macro": {},
        "unseen_numina_last20_set_kd_suf_vs_all_macro": {},
        "entropy_correlations_n15": {},
    }

    # 1) Paired step-level bootstrap across last 20 steps (steps 181-200, identical prompts per step!)
    common = [m for m in STAGE2_METHODS if all(m in metrics_by_m[mod] for mod in MODELS)]
    if "sft" in common:
        for method in common:
            if method == "sft":
                continue
            acc_a = [np.array([100.0 * r["strict_acc"] for r in metrics_by_m[mod][method][-20:]]) for mod in MODELS]
            acc_b = [np.array([100.0 * r["strict_acc"] for r in metrics_by_m[mod]["sft"][-20:]]) for mod in MODELS]
            p16_a = [np.array([100.0 * r["pass_at_g"] for r in metrics_by_m[mod][method][-20:]]) for mod in MODELS]
            p16_b = [np.array([100.0 * r["pass_at_g"] for r in metrics_by_m[mod]["sft"][-20:]]) for mod in MODELS]
            out["unseen_numina_last20_paired_vs_sft_macro"][f"{method}_minus_sft"] = {
                "strict_acc": stratified_macro_bootstrap(acc_a, acc_b, n_boot=n_boot, seed=seed + 40),
                "pass_at_16": stratified_macro_bootstrap(p16_a, p16_b, n_boot=n_boot, seed=seed + 41),
            }

    if "set_kd_suf" in common:
        for method in common:
            if method == "set_kd_suf":
                continue
            acc_a = [np.array([100.0 * r["strict_acc"] for r in metrics_by_m[mod]["set_kd_suf"][-20:]]) for mod in MODELS]
            acc_b = [np.array([100.0 * r["strict_acc"] for r in metrics_by_m[mod][method][-20:]]) for mod in MODELS]
            p16_a = [np.array([100.0 * r["pass_at_g"] for r in metrics_by_m[mod]["set_kd_suf"][-20:]]) for mod in MODELS]
            p16_b = [np.array([100.0 * r["pass_at_g"] for r in metrics_by_m[mod][method][-20:]]) for mod in MODELS]
            out["unseen_numina_last20_set_kd_suf_vs_all_macro"][f"set_kd_suf_minus_{method}"] = {
                "strict_acc": stratified_macro_bootstrap(acc_a, acc_b, n_boot=n_boot, seed=seed + 42),
                "pass_at_16": stratified_macro_bootstrap(p16_a, p16_b, n_boot=n_boot, seed=seed + 43),
            }

    # 2) Starting entropy H_0 correlations across all n=15 Stage-1-initialized runs
    bridge_methods = ("sft", "dft", "prift_prob", "asft", "set_kd_suf")
    log_h0_list: list[float] = []
    d_m3_list: list[float] = []
    d_all4_list: list[float] = []
    d_num_acc_list: list[float] = []
    d_num_p16_list: list[float] = []

    for mod in MODELS:
        if mod not in s2_summary_by_m or "sft" not in s2_summary_by_m[mod] or "sft" not in metrics_by_m[mod]:
            continue
        sft_b = s2_summary_by_m[mod]["sft"]
        sft_m3 = float(np.mean([100.0 * sft_b[b]["strict_acc"] for b in MATH_BENCHMARKS]))
        sft_all4 = float(np.mean([100.0 * sft_b[b]["strict_acc"] for b in BENCHMARKS]))
        sft_num_acc = float(np.mean([100.0 * r["strict_acc"] for r in metrics_by_m[mod]["sft"][-20:]]))
        sft_num_p16 = float(np.mean([100.0 * r["pass_at_g"] for r in metrics_by_m[mod]["sft"][-20:]]))

        for method in bridge_methods:
            arm = _concrete_arm(mod, method)
            if arm not in s2_summary_by_m[mod] or method not in metrics_by_m[mod]:
                continue
            rows = metrics_by_m[mod][method]
            h0 = float(np.mean([r["entropy"] for r in rows[:10]]))
            b_data = s2_summary_by_m[mod][arm]
            m3 = float(np.mean([100.0 * b_data[b]["strict_acc"] for b in MATH_BENCHMARKS]))
            all4 = float(np.mean([100.0 * b_data[b]["strict_acc"] for b in BENCHMARKS]))
            num_acc = float(np.mean([100.0 * r["strict_acc"] for r in rows[-20:]]))
            num_p16 = float(np.mean([100.0 * r["pass_at_g"] for r in rows[-20:]]))

            log_h0_list.append(math.log10(max(h0, 1e-4)))
            d_m3_list.append(m3 - sft_m3)
            d_all4_list.append(all4 - sft_all4)
            d_num_acc_list.append(num_acc - sft_num_acc)
            d_num_p16_list.append(num_p16 - sft_num_p16)

    if len(log_h0_list) >= 4:
        lh = np.asarray(log_h0_list, dtype=np.float64)
        out["entropy_correlations_n15"] = {
            "delta_math3_vs_sft": correlation_with_permutation_p(lh, np.asarray(d_m3_list), seed=seed + 50),
            "delta_all4_vs_sft": correlation_with_permutation_p(lh, np.asarray(d_all4_list), seed=seed + 51),
            "delta_unseen_numina_acc_vs_sft": correlation_with_permutation_p(lh, np.asarray(d_num_acc_list), seed=seed + 52),
            "delta_unseen_numina_p16_vs_sft": correlation_with_permutation_p(lh, np.asarray(d_num_p16_list), seed=seed + 53),
        }

    return out


# ---------------------------------------------------------------------------
# Markdown Renderer & CLI
# ---------------------------------------------------------------------------


def render_markdown(payload: Mapping[str, Any]) -> str:
    lines: list[str] = ["# Paper Statistical Verification Report", ""]

    # 1. Suffix delta cliff
    suf = payload.get("suffix_delta_stats") or {}
    if suf:
        lines.extend(
            [
                "## 1. Full-Corpus W=8 Continuation-Compatibility Drop (`raw_suffix_deltas`)",
                "",
                "| Model | Examples | Branches | Drop >100× (`<-4.61`) | Drop >10× (`<-2.30`) | Drop >4× (`<-1.39`) | Neutral (`>=-0.5`) | Median (nats) |",
                "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for mod, st in suf.items():
            lines.append(
                f"| {mod} | {st['num_examples']:,} | {st['num_branches']:,} | "
                f"{100.0 * st['frac_drop_gt_100x']:.2f}% | {100.0 * st['frac_drop_gt_10x']:.2f}% | "
                f"{100.0 * st['frac_drop_gt_4x']:.2f}% | {100.0 * st['frac_near_neutral_ge_neg05']:.2f}% | "
                f"{st['quantiles_nats']['p50']:.2f} |"
            )
        lines.append("")
        has_ty = any("bayes_w8_tau_y_compare" in st for st in suf.values())
        if has_ty:
            lines.extend(
                [
                    "### `bayes_w8`: `tau_y=0.0` vs. `tau_y=0.05` Comparison",
                    "",
                    "| Model | `tau_y=0` Mean |S| / Sing % | `tau_y=0.05` Mean |S| / Sing % | Support-Gated % |",
                    "| --- | ---: | ---: | ---: |",
                ]
            )
            for mod, st in suf.items():
                tc = st.get("bayes_w8_tau_y_compare")
                if not tc:
                    continue
                t0 = tc["tau_y_0"]
                t5 = tc["tau_y_0.05"]
                lines.append(
                    f"| {mod} | {t0['mean_set_size']:.4f} / {100.0 * t0['singleton_frac']:.2f}% | "
                    f"{t5['mean_set_size']:.4f} / {100.0 * t5['singleton_frac']:.2f}% | "
                    f"{100.0 * t5['support_gated_frac']:.3f}% |"
                )
            lines.append("")

    # 2. Stage-2 Macro CIs & Paired Diffs
    s2 = payload.get("stage2_grpo_bootstrap") or {}
    macro = s2.get("macro_3model") or {}
    if macro:
        lines.extend(
            [
                "## 2. Stage-2 Dr. GRPO (Step 200) — 3-Model Macro Means & 95% Bootstrap CIs",
                "",
                "| Method (+GRPO) | MATH-500 (95% CI) | AMC23 avg@16 (95% CI) | Math-3 Avg (95% CI) | All-4 Avg (95% CI) |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for m in STAGE2_METHODS:
            if m not in macro:
                continue
            r = macro[m]
            fmt = lambda d: f"{d['value']:.2f}% [{d['ci_lo']:.2f}, {d['ci_hi']:.2f}]"
            lines.append(
                f"| `{m}` | {fmt(r['math500'])} | {fmt(r['amc23'])} | {fmt(r['math3_avg'])} | {fmt(r['all4_avg'])} |"
            )
        lines.append("")

    p_ours = s2.get("paired_set_kd_suf_vs_all_macro") or {}
    if p_ours:
        lines.extend(
            [
                "### Paired Bootstrap Δ (`set_kd_suf` minus Baseline) & Exact Pooled McNemar p (3-Model Macro)",
                "",
                "| Comparison | Δ Math-3 (95% CI, p) | Δ All-4 (95% CI, p) | Δ MATH-500 (McNemar p) | Pooled Binary McNemar p (n=3816) |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for label, c in p_ours.items():
            m3 = c["math3_avg"]
            a4 = c["all4_avg"]
            m5 = c["math500"]
            mc5 = c["math500_mcnemar"]["p_value"]
            mcp = c["pooled_binary_mcnemar"]["p_value"]
            lines.append(
                f"| `{label}` | {m3['value']:+.2f} [{m3['ci_lo']:+.2f}, {m3['ci_hi']:+.2f}] (p={m3['p_boot']:.4f}) | "
                f"{a4['value']:+.2f} [{a4['ci_lo']:+.2f}, {a4['ci_hi']:+.2f}] (p={a4['p_boot']:.4f}) | "
                f"{m5['value']:+.2f} (p={mc5:.4f}) | p={mcp:.4g} |"
            )
        lines.append("")

    # 3. Entropy correlations & Unseen NuminaMath paired bootstrap
    ge = payload.get("grpo_rollout_and_entropy") or {}
    corrs = ge.get("entropy_correlations_n15") or {}
    if corrs:
        lines.extend(
            [
                "## 3. Starting-Entropy $H_0$ Associations (n=15 Stage-1-Initialized RL Runs)",
                "",
                "| Outcome (Δ vs. SFT+GRPO) | Pearson $r(\\log_{10} H_0, \\Delta)$ (perm p) | Spearman $\\rho(H_0, \\Delta)$ (perm p) |",
                "| --- | ---: | ---: |",
            ]
        )
        for k, v in corrs.items():
            lines.append(
                f"| `{k}` | {v['pearson_r']:+.3f} (p={v['pearson_p']:.4f}) | "
                f"{v['spearman_rho']:+.3f} (p={v['spearman_p']:.4f}) |"
            )
        lines.append("")

    num_ours = ge.get("unseen_numina_last20_set_kd_suf_vs_all_macro") or {}
    if num_ours:
        lines.extend(
            [
                "### Unseen NuminaMath Rollouts (Steps 181–200, 15,360 Rollouts Across 3 Models): Paired Step Bootstrap",
                "",
                "| Comparison | Δ Strict Acc (95% CI, p) | Δ pass@16 (95% CI, p) |",
                "| --- | ---: | ---: |",
            ]
        )
        for k, v in num_ours.items():
            a = v["strict_acc"]
            p = v["pass_at_16"]
            lines.append(
                f"| `{k}` | {a['value']:+.2f} [{a['ci_lo']:+.2f}, {a['ci_hi']:+.2f}] (p={a['p_boot']:.4f}) | "
                f"{p['value']:+.2f} [{p['ci_lo']:+.2f}, {p['ci_hi']:+.2f}] (p={p['p_boot']:.4f}) |"
            )
        lines.append("")

    # 4. Stage-1 Macro CIs
    s1 = payload.get("stage1_bootstrap") or {}
    s1_macro = s1.get("macro_3model") or {}
    if s1_macro:
        lines.extend(
            [
                "## 4. Stage-1 SFT — 3-Model Macro Means & 95% Bootstrap CIs",
                "",
                "| Stage-1 Method | MATH-500 (95% CI) | AMC23 avg@16 (95% CI) | Math-3 Avg (95% CI) | All-4 Avg (95% CI) |",
                "| --- | ---: | ---: | ---: | ---: |",
            ]
        )
        for m in STAGE1_METHODS:
            if m not in s1_macro:
                continue
            r = s1_macro[m]
            fmt = lambda d: f"{d['value']:.2f}% [{d['ci_lo']:.2f}, {d['ci_hi']:.2f}]"
            lines.append(
                f"| `{m}` | {fmt(r['math500'])} | {fmt(r['amc23'])} | {fmt(r['math3_avg'])} | {fmt(r['all4_avg'])} |"
            )
        lines.append("")

    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compute paper statistical verification tables (CPU only).")
    parser.add_argument("--suf_dir", type=str, default="data_cache/suf20k")
    parser.add_argument("--probe_dir", type=str, default="results/suffix_probe")
    parser.add_argument("--stage1_root", type=str, default="outputs/set_nll_runs")
    parser.add_argument("--stage2_root", type=str, default="outputs/grpo_runs")
    parser.add_argument("--results_s2_dir", type=str, default="results/stage2_grpo")
    parser.add_argument("--out_dir", type=str, default="results")
    parser.add_argument("--n_boot", type=int, default=10000)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    print("[paper_stats] Computing W=8 suffix continuation-compatibility stats ...", flush=True)
    suf_stats = compute_suffix_delta_stats(Path(args.suf_dir), Path(args.probe_dir))

    print(f"[paper_stats] Computing Stage-1 paired bootstrap CIs (B={args.n_boot}) ...", flush=True)
    s1_stats = compute_stage_bootstrap_stats(
        Path(args.stage1_root), STAGE1_METHODS, n_boot=args.n_boot, seed=args.seed
    )

    print(f"[paper_stats] Computing Stage-2 Dr. GRPO paired bootstrap CIs (B={args.n_boot}) ...", flush=True)
    s2_stats = compute_stage_bootstrap_stats(
        Path(args.stage2_root), STAGE2_METHODS, n_boot=args.n_boot, seed=args.seed + 100
    )

    print("[paper_stats] Computing unseen NuminaMath rollout CIs & H_0 correlations ...", flush=True)
    ge_stats = compute_grpo_rollout_and_entropy_stats(
        Path(args.stage2_root), Path(args.results_s2_dir), n_boot=args.n_boot, seed=args.seed + 200
    )

    payload = {
        "suffix_delta_stats": suf_stats,
        "stage1_bootstrap": s1_stats,
        "stage2_grpo_bootstrap": s2_stats,
        "grpo_rollout_and_entropy": ge_stats,
    }
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    json_path = out_dir / "paper_stats.json"
    md_path = out_dir / "paper_stats.md"
    json_path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    md_text = render_markdown(payload)
    md_path.write_text(md_text, encoding="utf-8")

    print(f"[paper_stats] Saved {json_path} and {md_path}\n", flush=True)
    print(md_text)


if __name__ == "__main__":
    main()
