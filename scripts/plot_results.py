"""Generate publication-ready figures from archived Stage-1 and Stage-2 GRPO summaries.

Reads directly from ``results/stage1/<MODEL>/comparison_summary.json`` and
``results/stage2_grpo/<MODEL>/{comparison_summary.json,*_metrics.jsonl}``.
Automatically discovers newly added arms (e.g., ``prift_prob``, ``prift_mass``,
``asft``) so re-running this script updates every figure and table seamlessly.

Usage:
    python -m scripts.plot_results
    python -m scripts.plot_results --results_dir results --out_dir results/figures
"""

from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

MODELS: tuple[str, ...] = ("Llama-3.1-8B", "Qwen3-4B-Base", "gemma-3-4b-pt")
MODEL_LABELS: dict[str, str] = {
    "Llama-3.1-8B": "Llama-3.1-8B (Weak Prior)",
    "Qwen3-4B-Base": "Qwen3-4B-Base (Strong Prior)",
    "gemma-3-4b-pt": "Gemma-3-4B-PT (Weak Prior)",
}
MODEL_SHORT: dict[str, str] = {
    "Llama-3.1-8B": "Llama-3.1-8B",
    "Qwen3-4B-Base": "Qwen3-4B-Base",
    "gemma-3-4b-pt": "Gemma-3-4B-PT",
}

BENCHMARKS_ALL: tuple[str, ...] = ("math500", "amc23", "minervamath", "mmlu_pro")
BENCHMARKS_MATH: tuple[str, ...] = ("math500", "amc23", "minervamath")
BENCH_LABELS: dict[str, str] = {
    "math500": "MATH-500",
    "amc23": "AMC23",
    "minervamath": "MinervaMath",
    "mmlu_pro": "MMLU-Pro",
}

# Okabe-Ito colorblind-safe palette + distinct markers/linestyles per canonical method
METHOD_STYLE: dict[str, dict[str, Any]] = {
    "base_0shot": {
        "label": "Base (0-shot)",
        "color": "#6E6E6E",
        "marker": "o",
        "linestyle": "--",
        "zorder": 3,
    },
    "sft": {
        "label": "SFT",
        "color": "#0072B2",
        "marker": "s",
        "linestyle": "-",
        "zorder": 5,
    },
    "dft": {
        "label": "DFT",
        "color": "#D55E00",
        "marker": "X",
        "linestyle": "-.",
        "zorder": 4,
    },
    "prift_prob": {
        "label": "PriFT (prob)",
        "color": "#CC79A7",
        "marker": "^",
        "linestyle": "-",
        "zorder": 5,
    },
    "prift_mass": {
        "label": "PriFT (mass)",
        "color": "#E69F00",
        "marker": "v",
        "linestyle": "-",
        "zorder": 6,
    },
    "asft": {
        "label": "ASFT",
        "color": "#56B4E9",
        "marker": "P",
        "linestyle": "-",
        "zorder": 6,
    },
    "set_kd_suf": {
        "label": "Set-KD-Suf (Ours)",
        "color": "#009E73",
        "marker": "D",
        "linestyle": "-",
        "zorder": 7,
    },
    "set_alt": {
        "label": "Set-NLL / Set-KD (Alt)",
        "color": "#8C564B",
        "marker": "p",
        "linestyle": ":",
        "zorder": 4,
    },
}

CANONICAL_ORDER: tuple[str, ...] = (
    "base_0shot",
    "sft",
    "dft",
    "prift_prob",
    "prift_mass",
    "asft",
    "set_kd_suf",
    "set_alt",
)


def _configure_matplotlib() -> None:
    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["DejaVu Sans", "Arial", "Helvetica"],
            "font.size": 9.5,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.5,
            "xtick.labelsize": 8.5,
            "ytick.labelsize": 8.5,
            "legend.fontsize": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.grid": True,
            "grid.linestyle": "--",
            "grid.alpha": 0.35,
            "grid.linewidth": 0.6,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )


def _canonical_method(arm_name: str) -> str | None:
    """Map concrete model-specific Stage-2 arm names to canonical cross-model method keys."""
    if arm_name.endswith("_step_100"):
        return None
    if arm_name in ("base_0shot", "sft", "dft", "prift_prob", "prift_mass", "asft"):
        return arm_name
    if arm_name.startswith("prift_prob"):
        return "prift_prob"
    if arm_name.startswith("prift_mass"):
        return "prift_mass"
    if arm_name.startswith("asft"):
        return "asft"
    if arm_name.startswith("set_kd_suf"):
        return "set_kd_suf"
    if arm_name.startswith("set_nll") or arm_name.startswith("set_kd"):
        return "set_alt"
    return None


def _load_summary(path: Path) -> dict[str, dict[str, Any]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    return {entry["arm"]: entry for entry in data.get("arms", [])}


def _load_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _bench_acc(arm_entry: Mapping[str, Any], bench: str) -> float:
    return 100.0 * float(arm_entry["benchmarks"][bench]["strict_acc"])


def _avg_acc(arm_entry: Mapping[str, Any], benches: Sequence[str]) -> float:
    return float(np.mean([_bench_acc(arm_entry, b) for b in benches]))


def _rolling_mean(vals: Sequence[float], window: int = 15) -> np.ndarray:
    arr = np.asarray(vals, dtype=np.float64)
    if len(arr) == 0:
        return arr
    out = np.empty_like(arr)
    for i in range(len(arr)):
        lo = max(0, i - window + 1)
        out[i] = float(np.mean(arr[lo : i + 1]))
    return out


def _save_fig(fig: plt.Figure, out_dir: Path, stem: str) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_dir / f"{stem}.png", dpi=300)
    fig.savefig(out_dir / f"{stem}.pdf")
    plt.close(fig)


def _discover_stage2_map(
    s1_by_model: Mapping[str, dict[str, dict[str, Any]]],
    s2_by_model: Mapping[str, dict[str, dict[str, Any]]],
) -> tuple[dict[str, dict[str, str]], list[str]]:
    """Return per-model ``{canonical_key: concrete_arm_name}`` and ordered active keys."""
    per_model: dict[str, dict[str, str]] = {}
    present_keys: set[str] = set()
    for m in MODELS:
        mapping: dict[str, str] = {}
        for arm_name in s2_by_model[m]:
            ckey = _canonical_method(arm_name)
            if ckey is None:
                continue
            if ckey not in mapping:
                mapping[ckey] = arm_name
                present_keys.add(ckey)
        per_model[m] = mapping

    # Keep only methods present across all 3 models for cross-model macro plots (still show per-model)
    ordered = [k for k in CANONICAL_ORDER if k in present_keys]
    return per_model, ordered


# ---------------------------------------------------------------------------
# Figure 1: Stage-1 -> Stage-2 (Step 100 -> Step 200) Trajectories
# ---------------------------------------------------------------------------


def plot_fig1_trajectories(
    s1: Mapping[str, dict[str, dict[str, Any]]],
    s2: Mapping[str, dict[str, dict[str, Any]]],
    s2_map: Mapping[str, dict[str, str]],
    active_methods: Sequence[str],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(2, 4, figsize=(15.2, 6.8), sharex=True)
    x_ticks = [0, 1, 2]
    x_labels = ["Stage-1\n(Post-SFT)", "GRPO\nStep 100", "GRPO\nStep 200"]

    row_specs = [
        ("MATH-500 Strict Accuracy (%)", lambda e: _bench_acc(e, "math500")),
        ("All-4 Benchmark Macro Avg (%)", lambda e: _avg_acc(e, BENCHMARKS_ALL)),
    ]

    # Show primary methods cleanly (omit secondary set_alt from macro clutter unless desired; keep if distinct)
    plot_methods = [m for m in active_methods if m != "set_alt"]

    legend_handles: dict[str, Any] = {}

    for r_idx, (ylabel, metric_fn) in enumerate(row_specs):
        macro_trajs: dict[str, list[list[float]]] = {k: [] for k in plot_methods}

        for c_idx, model in enumerate(MODELS):
            ax = axes[r_idx, c_idx]
            if r_idx == 0:
                ax.set_title(MODEL_LABELS[model], pad=8)

            # Horizontal reference line for base_4shot (Stage-1 ceiling reference)
            if "base_4shot" in s1[model]:
                b4 = metric_fn(s1[model]["base_4shot"])
                ax.axhline(
                    b4,
                    color="#888888",
                    linestyle=":",
                    linewidth=1.1,
                    zorder=1,
                )
                ax.text(
                    1.98,
                    b4,
                    f"4-shot ({b4:.1f}%)",
                    fontsize=7.2,
                    color="#555555",
                    ha="right",
                    va="bottom",
                    bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.0},
                    zorder=2,
                )

            for mkey in plot_methods:
                concrete = s2_map[model].get(mkey)
                if concrete is None:
                    continue
                if concrete not in s1[model] or concrete not in s2[model]:
                    continue
                y0 = metric_fn(s1[model][concrete])
                step100_name = f"{concrete}_step_100"
                y1 = metric_fn(s2[model][step100_name]) if step100_name in s2[model] else float("nan")
                y2 = metric_fn(s2[model][concrete])
                ys = [y0, y1, y2]
                macro_trajs[mkey].append(ys)

                st = METHOD_STYLE[mkey]
                (line,) = ax.plot(
                    x_ticks,
                    ys,
                    label=st["label"],
                    color=st["color"],
                    marker=st["marker"],
                    linestyle=st["linestyle"],
                    linewidth=2.1 if mkey in ("set_kd_suf", "sft", "dft") else 1.8,
                    markersize=6.0,
                    zorder=st["zorder"],
                )
                legend_handles.setdefault(mkey, line)

            if c_idx == 0:
                ax.set_ylabel(ylabel)
            ax.set_xticks(x_ticks)
            ax.set_xticklabels(x_labels)
            ax.margins(x=0.12, y=0.14)

        # Column 4: 3-Model Macro Average
        ax_m = axes[r_idx, 3]
        if r_idx == 0:
            ax_m.set_title("3-Model Macro Average", pad=8)
        b4_vals = [metric_fn(s1[m]["base_4shot"]) for m in MODELS if "base_4shot" in s1[m]]
        if len(b4_vals) == len(MODELS):
            b4_macro = float(np.mean(b4_vals))
            ax_m.axhline(b4_macro, color="#888888", linestyle=":", linewidth=1.1, zorder=1)
            ax_m.text(
                2.0,
                b4_macro,
                f"4-shot ({b4_macro:.1f}%)",
                fontsize=7.2,
                color="#555555",
                ha="right",
                va="top",
                bbox={"facecolor": "white", "alpha": 0.78, "edgecolor": "none", "pad": 1.0},
                zorder=2,
            )

        macro_endpoints: list[tuple[float, str, dict[str, Any]]] = []
        for mkey in plot_methods:
            if len(macro_trajs[mkey]) != len(MODELS):
                continue
            ys_macro = np.mean(np.asarray(macro_trajs[mkey], dtype=np.float64), axis=0)
            st = METHOD_STYLE[mkey]
            ax_m.plot(
                x_ticks,
                ys_macro,
                color=st["color"],
                marker=st["marker"],
                linestyle=st["linestyle"],
                linewidth=2.3 if mkey in ("set_kd_suf", "sft", "dft") else 1.85,
                markersize=6.0,
                zorder=st["zorder"],
            )
            macro_endpoints.append((float(ys_macro[2]), mkey, st))

        # Place right-edge labels cleanly without overlap using greedy vertical spacing
        macro_endpoints.sort(key=lambda t: t[0])
        min_gap = 1.45 if r_idx == 0 else 0.92
        placed_ys: list[float] = []
        for y_val, _, _ in macro_endpoints:
            if placed_ys and y_val - placed_ys[-1] < min_gap:
                placed_ys.append(placed_ys[-1] + min_gap)
            else:
                placed_ys.append(y_val)
        for (y_val, mkey, st), y_lbl in zip(macro_endpoints, placed_ys):
            ax_m.text(
                2.08,
                y_lbl,
                f"{y_val:.1f}%",
                fontsize=7.6,
                fontweight="bold" if mkey == "set_kd_suf" else "normal",
                color=st["color"],
                va="center",
            )

        ax_m.set_xticks(x_ticks)
        ax_m.set_xticklabels(x_labels)
        ax_m.set_xlim(-0.2, 2.58)
        ax_m.margins(y=0.16)

    ordered_handles = [legend_handles[k] for k in plot_methods if k in legend_handles]
    ordered_labels = [METHOD_STYLE[k]["label"] for k in plot_methods if k in legend_handles]
    fig.legend(
        ordered_handles,
        ordered_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.03),
        ncol=len(ordered_handles),
        frameon=True,
        framealpha=0.95,
        edgecolor="#DDDDDD",
    )
    fig.suptitle(
        "Stage-1 Bridge Initialization → Stage-2 Dr. GRPO Trajectories Across 3 Model Families",
        y=1.08,
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig1_stage1_to_stage2_trajectory")


# ---------------------------------------------------------------------------
# Figure 2: Stage-2 GRPO Dynamics (Rollout Acc, pass@16, Entropy Collapse)
# ---------------------------------------------------------------------------


def plot_fig2_grpo_dynamics(
    results_dir: Path,
    s2_map: Mapping[str, dict[str, str]],
    active_methods: Sequence[str],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(3, 3, figsize=(13.6, 8.8), sharex=True)
    plot_methods = [m for m in active_methods if m != "set_alt"]

    row_metrics = [
        ("strict_acc", 100.0, "Unseen Rollout Acc (%)"),
        ("pass_at_g", 100.0, "Unseen Rollout pass@16 (%)"),
        ("entropy", 1.0, "Policy Token Entropy H (nats)"),
    ]

    legend_handles: dict[str, Any] = {}

    for c_idx, model in enumerate(MODELS):
        model_dir = results_dir / "stage2_grpo" / model
        axes[0, c_idx].set_title(MODEL_LABELS[model], pad=8)

        for mkey in plot_methods:
            concrete = s2_map[model].get(mkey)
            if concrete is None:
                continue
            jsonl_path = model_dir / f"{concrete}_metrics.jsonl"
            if not jsonl_path.is_file():
                continue
            rows = _load_jsonl(jsonl_path)
            steps = np.array([int(r["step"]) for r in rows])
            st = METHOD_STYLE[mkey]

            for r_idx, (field, scale, ylabel) in enumerate(row_metrics):
                ax = axes[r_idx, c_idx]
                raw = np.array([float(r[field]) * scale for r in rows], dtype=np.float64)
                smooth = _rolling_mean(raw, window=15)
                (line,) = ax.plot(
                    steps,
                    smooth,
                    label=st["label"],
                    color=st["color"],
                    linestyle=st["linestyle"],
                    linewidth=2.0 if mkey in ("set_kd_suf", "dft", "sft") else 1.6,
                    zorder=st["zorder"],
                )
                ax.plot(
                    steps,
                    raw,
                    color=st["color"],
                    alpha=0.12,
                    linewidth=0.7,
                    zorder=1,
                )
                legend_handles.setdefault(mkey, line)
                if c_idx == 0:
                    ax.set_ylabel(ylabel)
                if r_idx == 2:
                    ax.set_xlabel("GRPO Update Step (G=16, 16 prompts/step)")

        # Highlight DFT entropy collapse floor
        axes[2, c_idx].set_ylim(bottom=0.0)

    ordered_handles = [legend_handles[k] for k in plot_methods if k in legend_handles]
    ordered_labels = [METHOD_STYLE[k]["label"] for k in plot_methods if k in legend_handles]
    fig.legend(
        ordered_handles,
        ordered_labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.02),
        ncol=len(ordered_handles),
        frameon=True,
        framealpha=0.95,
        edgecolor="#DDDDDD",
    )
    fig.suptitle(
        "Stage-2 Dr. GRPO Learning Dynamics on Disjoint NuminaMath Rollouts (15-Step Rolling Mean)",
        y=1.06,
        fontsize=12.5,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig2_grpo_dynamics_and_collapse")


# ---------------------------------------------------------------------------
# Figure 3: Stage-1 Weak-Prior vs. Strong-Prior Set Tightness Inversion
# ---------------------------------------------------------------------------


def plot_fig3_stage1_landscape(
    s1: Mapping[str, dict[str, dict[str, Any]]],
    out_dir: Path,
) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(14.4, 4.6))

    # Progression curves from wide ungated sets -> gated -> suffix-filtered -> singleton SFT
    for c_idx, model in enumerate(MODELS):
        ax = axes[c_idx]
        arms = s1[model]
        ax.set_title(MODEL_LABELS[model], pad=8)

        # Baselines as horizontal lines
        if "base_0shot" in arms:
            v = _avg_acc(arms["base_0shot"], BENCHMARKS_ALL)
            ax.axhline(v, color="#888888", linestyle=":", linewidth=1.2, label="Base 0-shot" if c_idx == 0 else None)
            ax.text(
                1.02,
                v,
                f"0-shot ({v:.1f}%)",
                fontsize=7.4,
                color="#555555",
                va="bottom",
                bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 0.8},
            )
        if "base_4shot" in arms:
            v = _avg_acc(arms["base_4shot"], BENCHMARKS_ALL)
            ax.axhline(v, color="#222222", linestyle="--", linewidth=1.3, label="Base 4-shot" if c_idx == 0 else None)
            ax.text(
                1.02,
                v,
                f"4-shot ({v:.1f}%)",
                fontsize=7.4,
                color="#222222",
                va="bottom",
                bbox={"facecolor": "white", "alpha": 0.75, "edgecolor": "none", "pad": 0.8},
            )
        if "sft" in arms:
            v = _avg_acc(arms["sft"], BENCHMARKS_ALL)
            ax.axhline(v, color="#0072B2", linestyle="-.", linewidth=1.3, label="SFT ($|S|=1$)" if c_idx == 0 else None)
            ax.scatter([1.0], [v], color="#0072B2", marker="s", s=65, zorder=6)
        if "dft" in arms:
            v = _avg_acc(arms["dft"], BENCHMARKS_ALL)
            ax.scatter(
                [1.0],
                [v],
                color="#D55E00",
                marker="X",
                s=75,
                zorder=6,
                label="DFT ($|S|=1$)" if c_idx == 0 else None,
            )

        # Optional PriFT / ASFT singletons if present
        for extra_arm, style_key in (("prift_prob", "prift_prob"), ("prift_mass", "prift_mass"), ("asft", "asft")):
            if extra_arm in arms:
                v = _avg_acc(arms[extra_arm], BENCHMARKS_ALL)
                st = METHOD_STYLE[style_key]
                ax.scatter(
                    [1.0],
                    [v],
                    color=st["color"],
                    marker=st["marker"],
                    s=70,
                    zorder=6,
                    label=st["label"] if c_idx == 0 else None,
                )

        # Collect Set-NLL and Set-KD families sorted by mean_set_size
        families = [
            ("Set-NLL (wide → gated → suffix)", "set_nll_", "#CC79A7", "o"),
            ("Set-KD (wide → gated → suffix)", "set_kd_", "#009E73", "D"),
        ]
        fam_pts: dict[str, list[tuple[float, float, str]]] = {}
        for fam_label, prefix, color, marker in families:
            pts: list[tuple[float, float, str]] = []
            for name, entry in arms.items():
                if not name.startswith(prefix):
                    continue
                if "_priv" in name or "_overlap" in name:
                    continue
                td = entry.get("train_diagnostics") or {}
                ms = td.get("mean_set_size")
                if ms is None:
                    continue
                pts.append((float(ms), _avg_acc(entry, BENCHMARKS_ALL), name))
            pts.sort(key=lambda t: t[0])
            fam_pts[prefix] = pts
            if not pts:
                continue
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            ax.plot(
                xs,
                ys,
                color=color,
                marker=marker,
                linewidth=2.0,
                markersize=6.2,
                label=fam_label if c_idx == 0 else None,
                zorder=5,
            )

        # Annotate endpoints cleanly, placing the higher curve above and lower curve below
        for end_idx in (0, -1):
            nll_p = fam_pts.get("set_nll_", [])
            kd_p = fam_pts.get("set_kd_", [])
            if not nll_p or not kd_p:
                continue
            p_nll = nll_p[end_idx]
            p_kd = kd_p[end_idx]
            nll_above = p_nll[1] >= p_kd[1]
            for pt, color, is_above in ((p_nll, "#CC79A7", nll_above), (p_kd, "#009E73", not nll_above)):
                x_pt, y_pt, nm = pt
                tag = "suf" if "_suf_" in nm else ("wide" if nm.endswith("fs_blind") else nm.split("_")[-1])
                ax.annotate(
                    tag,
                    (x_pt, y_pt),
                    xytext=(0, 7 if is_above else -12),
                    textcoords="offset points",
                    ha="center",
                    fontsize=7.4,
                    color=color,
                    fontweight="bold",
                )

        ax.set_xlabel(r"Stage-1 Mean Candidate Set Size  $\mathbb{E}[|S_t|]$")
        if c_idx == 0:
            ax.set_ylabel("Stage-1 All-4 Benchmark Avg (%)")
        ax.set_xlim(0.97, None)
        ax.margins(y=0.15)

    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 1.05),
        ncol=min(len(handles), 4),
        frameon=True,
        framealpha=0.95,
        edgecolor="#DDDDDD",
    )
    fig.suptitle(
        "Stage-1 Regime Inversion: Tightening Candidate Sets Helps Weak Priors but Hurts Strong Priors",
        y=1.13,
        fontsize=12.0,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig3_stage1_ablation_landscape")


# ---------------------------------------------------------------------------
# Figure 4: Stage-2 Benchmark Delta vs. SFT+GRPO & AMC23 pass@k Curves
# ---------------------------------------------------------------------------


def plot_fig4_deltas_and_passk(
    s2: Mapping[str, dict[str, dict[str, Any]]],
    s2_map: Mapping[str, dict[str, str]],
    active_methods: Sequence[str],
    out_dir: Path,
) -> None:
    fig = plt.figure(figsize=(14.4, 7.8))
    gs = fig.add_gridspec(2, 3, height_ratios=[1.15, 1.0], hspace=0.38, wspace=0.25)

    # Top row spans all 3 cols: Grouped bar chart of 3-Model Macro Delta vs. SFT+GRPO across benchmarks
    ax_top = fig.add_subplot(gs[0, :])
    compare_methods = [m for m in active_methods if m not in ("sft", "set_alt")]
    categories = [*BENCHMARKS_ALL, "math3_avg", "all4_avg"]
    cat_labels = [BENCH_LABELS[b] for b in BENCHMARKS_ALL] + ["Math-3 Avg", "All-4 Avg"]

    def _cat_val(entry: Mapping[str, Any], cat: str) -> float:
        if cat == "math3_avg":
            return _avg_acc(entry, BENCHMARKS_MATH)
        if cat == "all4_avg":
            return _avg_acc(entry, BENCHMARKS_ALL)
        return _bench_acc(entry, cat)

    x = np.arange(len(categories), dtype=np.float64)
    n_bars = max(len(compare_methods), 1)
    width = min(0.75 / n_bars, 0.22)

    ax_top.axhline(0.0, color="#222222", linewidth=1.1, zorder=2)
    for idx, mkey in enumerate(compare_methods):
        deltas: list[float] = []
        valid_all = True
        for cat in categories:
            per_m_d: list[float] = []
            for model in MODELS:
                concrete = s2_map[model].get(mkey)
                if concrete is None or concrete not in s2[model] or "sft" not in s2[model]:
                    valid_all = False
                    break
                per_m_d.append(_cat_val(s2[model][concrete], cat) - _cat_val(s2[model]["sft"], cat))
            if not valid_all:
                break
            deltas.append(float(np.mean(per_m_d)))
        if not valid_all:
            continue

        offset = (idx - (n_bars - 1) / 2.0) * width
        st = METHOD_STYLE[mkey]
        bars = ax_top.bar(
            x + offset,
            deltas,
            width=width * 0.92,
            label=st["label"],
            color=st["color"],
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
        )
        for bar, val in zip(bars, deltas):
            va = "bottom" if val >= 0 else "top"
            dy = 0.25 if val >= 0 else -0.25
            ax_top.text(
                bar.get_x() + bar.get_width() / 2.0,
                val + dy,
                f"{val:+.1f}",
                ha="center",
                va=va,
                fontsize=7.6,
                fontweight="bold" if mkey == "set_kd_suf" else "normal",
                color=st["color"],
            )

    ax_top.set_xticks(x)
    ax_top.set_xticklabels(cat_labels, fontsize=9.2, fontweight="bold")
    ax_top.set_ylabel("Δ vs. SFT + GRPO (pp, 3-Model Macro)")
    ax_top.set_title(
        "Stage-2 Step-200 Per-Benchmark Gain / Loss Relative to Standard SFT + Dr. GRPO",
        pad=8,
    )
    ax_top.margins(y=0.26)
    ax_top.legend(
        loc="upper right",
        ncol=len(compare_methods),
        frameon=True,
        framealpha=0.95,
        edgecolor="#DDDDDD",
    )

    # Bottom row: Stage-2 Step-200 AMC23 pass@k curves for each model
    ks = [1, 2, 4, 8, 16]
    k_pos = np.arange(len(ks))
    plot_methods = [m for m in active_methods if m != "set_alt"]

    for c_idx, model in enumerate(MODELS):
        ax = fig.add_subplot(gs[1, c_idx])
        ax.set_title(f"{MODEL_SHORT[model]} — AMC23 pass@k", pad=6)
        for mkey in plot_methods:
            concrete = s2_map[model].get(mkey)
            if concrete is None or concrete not in s2[model]:
                continue
            curve = s2[model][concrete]["benchmarks"]["amc23"].get("pass_at_k_curve")
            if not curve:
                continue
            ys = [100.0 * float(curve[str(k)]) for k in ks]
            st = METHOD_STYLE[mkey]
            ax.plot(
                k_pos,
                ys,
                label=st["label"],
                color=st["color"],
                marker=st["marker"],
                linestyle=st["linestyle"],
                linewidth=2.0 if mkey in ("set_kd_suf", "sft", "dft") else 1.7,
                markersize=5.5,
                zorder=st["zorder"],
            )
        ax.set_xticks(k_pos)
        ax.set_xticklabels([f"@{k}" for k in ks])
        ax.set_xlabel("Samples k")
        if c_idx == 0:
            ax.set_ylabel("AMC23 pass@k (%)")
            ax.legend(loc="lower right", fontsize=7.6, frameon=True, framealpha=0.92)
        ax.margins(y=0.12)

    fig.suptitle(
        "Stage-2 GRPO Evaluation Breakdown: Per-Benchmark Deltas & AMC23 Multi-Sample Scaling",
        y=0.99,
        fontsize=12.5,
        fontweight="bold",
    )
    _save_fig(fig, out_dir, "fig4_stage2_deltas_and_passk")


# ---------------------------------------------------------------------------
# Figure 5: Starting Policy Entropy H_0 vs. Stage-2 RL Performance
# ---------------------------------------------------------------------------


def plot_fig5_entropy_bottleneck(
    results_dir: Path,
    s2: Mapping[str, dict[str, dict[str, Any]]],
    s2_map: Mapping[str, dict[str, str]],
    active_methods: Sequence[str],
    out_dir: Path,
) -> None:
    """Plot Stage-2 RL deltas vs. starting policy entropy H_0 across all Stage-1 bridges."""
    bridge_methods = [m for m in active_methods if m not in ("base_0shot", "set_alt")]
    model_markers = {"Llama-3.1-8B": "o", "Qwen3-4B-Base": "s", "gemma-3-4b-pt": "^"}

    # Collect (H_0, delta_math3, delta_numina_p16, model, method) for every Stage-1 bridge
    pts: list[tuple[float, float, float, str, str]] = []
    for model in MODELS:
        if "sft" not in s2[model]:
            continue
        sft_m3 = _avg_acc(s2[model]["sft"], BENCHMARKS_MATH)
        sft_jpath = results_dir / "stage2_grpo" / model / "sft_metrics.jsonl"
        if not sft_jpath.is_file():
            continue
        sft_p16 = 100.0 * float(np.mean([r["pass_at_g"] for r in _load_jsonl(sft_jpath)[-20:]]))

        for mkey in bridge_methods:
            concrete = s2_map[model].get(mkey)
            if concrete is None or concrete not in s2[model]:
                continue
            jpath = results_dir / "stage2_grpo" / model / f"{concrete}_metrics.jsonl"
            if not jpath.is_file():
                continue
            rows = _load_jsonl(jpath)
            h0 = float(np.mean([r["entropy"] for r in rows[:10]]))
            m3_delta = _avg_acc(s2[model][concrete], BENCHMARKS_MATH) - sft_m3
            p16_delta = 100.0 * float(np.mean([r["pass_at_g"] for r in rows[-20:]])) - sft_p16
            pts.append((h0, m3_delta, p16_delta, model, mkey))

    if len(pts) < 4:
        return

    fig, axes = plt.subplots(1, 2, figsize=(12.6, 4.9))
    panel_specs = [
        (1, "Stage-2 Math-3 Avg Δ vs. SFT+GRPO (pp)", "Held-Out Math Benchmarks (Step 200)"),
        (2, "Unseen NuminaMath pass@16 Δ vs. SFT+GRPO (pp)", "Unseen RL Rollout pass@16 (Steps 181–200)"),
    ]

    log_h = np.log10(np.array([max(p[0], 1e-3) for p in pts], dtype=np.float64))

    for ax, (val_idx, ylabel, title) in zip(axes, panel_specs):
        ys = np.array([p[val_idx] for p in pts], dtype=np.float64)
        ax.axhline(0.0, color="#0072B2", linestyle="--", linewidth=1.1, alpha=0.65, zorder=1)

        # Log-linear trendline + Pearson r(log10(H_0), delta)
        slope, intercept = np.polyfit(log_h, ys, 1)
        xs_fit = np.linspace(float(log_h.min()) - 0.08, float(log_h.max()) + 0.08, 100)
        ax.plot(
            10.0**xs_fit,
            slope * xs_fit + intercept,
            color="#333333",
            linestyle=":",
            linewidth=1.5,
            alpha=0.8,
            zorder=2,
        )
        r_val = float(np.corrcoef(log_h, ys)[0, 1])

        for h0, m3_d, p16_d, model, mkey in pts:
            y_v = m3_d if val_idx == 1 else p16_d
            st = METHOD_STYLE[mkey]
            ax.scatter(
                [h0],
                [y_v],
                color=st["color"],
                marker=model_markers[model],
                s=85,
                edgecolors="white",
                linewidths=0.8,
                zorder=5,
            )

        ax.set_xscale("log")
        ax.set_xticks([0.02, 0.05, 0.1, 0.2, 0.5])
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        ax.set_xlabel(r"Starting Policy Entropy Entering GRPO  $H_0$ (nats, log scale)")
        ax.set_ylabel(ylabel)
        ax.set_title(title, pad=8)
        ax.text(
            0.04,
            0.94,
            f"Pearson $r(\\log H_0, \\Delta) = {r_val:+.2f}$  (n={len(pts)} runs)",
            transform=ax.transAxes,
            fontsize=8.6,
            fontweight="bold",
            va="top",
            bbox={"facecolor": "white", "alpha": 0.9, "edgecolor": "#CCCCCC", "pad": 3.0},
        )
        ax.margins(x=0.14, y=0.16)

    # Combined clean legends: Method (color) + Model family (marker shape)
    method_handles = [
        plt.Line2D(
            [0], [0], marker="o", color="w", markerfacecolor=METHOD_STYLE[k]["color"],
            markersize=8, label=METHOD_STYLE[k]["label"]
        )
        for k in bridge_methods
    ]
    model_handles = [
        plt.Line2D(
            [0], [0], marker=model_markers[m], color="w", markerfacecolor="#444444",
            markersize=8, label=MODEL_SHORT[m]
        )
        for m in MODELS
    ]
    fig.legend(
        method_handles + model_handles,
        [h.get_label() for h in method_handles + model_handles],
        loc="upper center",
        bbox_to_anchor=(0.5, 1.04),
        ncol=4,
        frameon=True,
        framealpha=0.95,
        edgecolor="#DDDDDD",
    )
    fig.suptitle(
        "The Entropy Bottleneck: Prior-Reweighting SFT Starves Stage-2 RL of Starting Entropy",
        y=1.12,
        fontsize=12.2,
        fontweight="bold",
    )
    fig.tight_layout()
    _save_fig(fig, out_dir, "fig5_entropy_bottleneck")


# ---------------------------------------------------------------------------
# Macro Summary Markdown Verification Table
# ---------------------------------------------------------------------------


def write_macro_summary(
    results_dir: Path,
    s1: Mapping[str, dict[str, dict[str, Any]]],
    s2: Mapping[str, dict[str, dict[str, Any]]],
    s2_map: Mapping[str, dict[str, str]],
    active_methods: Sequence[str],
    out_dir: Path,
) -> Path:
    lines: list[str] = [
        "# 3-Model Macro Summary (Stage-1 & Stage-2 Dr. GRPO Step 200)",
        "",
        "| Stage-2 Method (+GRPO) | MATH-500 | AMC23 (avg@16 / p@16) | Minerva | MMLU-Pro | Math-3 Avg | All-4 Avg | Start H_0 | Unseen Numina (last 20: acc / p@16 / H) |",
        "| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for mkey in [m for m in active_methods if m != "set_alt"]:
        if any(mkey not in s2_map[m] for m in MODELS):
            continue
        m500, amc, amc_p16, minv, mmlu = [], [], [], [], []
        num_h0, num_acc, num_p16, num_h = [], [], [], []
        for m in MODELS:
            concrete = s2_map[m][mkey]
            e = s2[m][concrete]
            m500.append(_bench_acc(e, "math500"))
            amc.append(_bench_acc(e, "amc23"))
            amc_p16.append(100.0 * float(e["benchmarks"]["amc23"]["pass_at_k"]))
            minv.append(_bench_acc(e, "minervamath"))
            mmlu.append(_bench_acc(e, "mmlu_pro"))

            jpath = results_dir / "stage2_grpo" / m / f"{concrete}_metrics.jsonl"
            if jpath.is_file():
                rows = _load_jsonl(jpath)
                num_h0.append(float(np.mean([r["entropy"] for r in rows[:10]])))
                tail = rows[-20:]
                num_acc.append(100.0 * float(np.mean([r["strict_acc"] for r in tail])))
                num_p16.append(100.0 * float(np.mean([r["pass_at_g"] for r in tail])))
                num_h.append(float(np.mean([r["entropy"] for r in tail])))

        math3 = float(np.mean([np.mean(m500), np.mean(amc), np.mean(minv)]))
        all4 = float(np.mean([np.mean(m500), np.mean(amc), np.mean(minv), np.mean(mmlu)]))
        h0_str = f"{np.mean(num_h0):.2f}" if len(num_h0) == len(MODELS) else "—"
        num_str = (
            f"{np.mean(num_acc):.2f}% / {np.mean(num_p16):.2f}% / {np.mean(num_h):.2f}"
            if len(num_acc) == len(MODELS)
            else "—"
        )
        lines.append(
            f"| {METHOD_STYLE[mkey]['label']} | {np.mean(m500):.2f}% | "
            f"{np.mean(amc):.2f}% / {np.mean(amc_p16):.2f}% | {np.mean(minv):.2f}% | "
            f"{np.mean(mmlu):.2f}% | {math3:.2f}% | {all4:.2f}% | {h0_str} | {num_str} |"
        )

    out_dir.mkdir(parents=True, exist_ok=True)
    md_path = out_dir / "macro_summary.md"
    md_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return md_path


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate paper figures from archived results/.")
    parser.add_argument("--results_dir", type=str, default="results")
    parser.add_argument("--out_dir", type=str, default="results/figures")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    _configure_matplotlib()

    results_dir = Path(args.results_dir)
    out_dir = Path(args.out_dir)

    s1 = {m: _load_summary(results_dir / "stage1" / m / "comparison_summary.json") for m in MODELS}
    s2 = {m: _load_summary(results_dir / "stage2_grpo" / m / "comparison_summary.json") for m in MODELS}
    s2_map, active_methods = _discover_stage2_map(s1, s2)

    plot_fig1_trajectories(s1, s2, s2_map, active_methods, out_dir)
    plot_fig2_grpo_dynamics(results_dir, s2_map, active_methods, out_dir)
    plot_fig3_stage1_landscape(s1, out_dir)
    plot_fig4_deltas_and_passk(s2, s2_map, active_methods, out_dir)
    plot_fig5_entropy_bottleneck(results_dir, s2, s2_map, active_methods, out_dir)
    md_path = write_macro_summary(results_dir, s1, s2, s2_map, active_methods, out_dir)

    print(f"[plot_results] Generated 5 PNG+PDF figures and {md_path} in {out_dir}")
    print(md_path.read_text(encoding="utf-8"))


if __name__ == "__main__":
    main()
