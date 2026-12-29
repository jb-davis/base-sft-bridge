"""Cross-arm experiment summary aggregator for Token Set-NLL pipelines.

Discovers evaluation summaries under ``<output_root>/eval/*/summary.json`` and
matching training diagnostics under ``<output_root>/<arm>/`` (``set_diagnostics.json``,
``train_config.json``, and ``metrics.jsonl`` / ``train_metrics.jsonl``), then emits
consolidated ``comparison_summary.md`` and ``comparison_summary.json`` artifacts.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

DEFAULT_BENCHMARKS: tuple[str, ...] = ("math500", "amc23", "minervamath", "mmlu_pro")

BENCHMARK_LABELS: dict[str, str] = {
    "math500": "MATH-500",
    "amc23": "AMC23",
    "minervamath": "MinervaMath",
    "mmlu_pro": "MMLU-Pro",
}

_ARM_PRIORITY: dict[str, int] = {
    "base_0shot": 0,
    "base_4shot": 1,
    "sft": 2,
    "dft": 3,
    "dft_bridge": 4,
    "prift_prob": 5,
    "prift_mass": 6,
    "asft": 8,
    "set_nll_fs_blind": 10,
    "set_nll_fs_priv": 11,
    "set_nll_fs_overlap": 12,
    "set_kd_fs_blind": 14,
    "set_kd_fs_priv": 15,
    "set_kd_fs_overlap": 16,
    "norm_sft_fs_blind": 18,
    "norm_sft_fs_priv": 19,
    "norm_sft_fs_overlap": 20,
}


def _arm_sort_key(arm_name: str) -> tuple[int, str]:
    if arm_name in _ARM_PRIORITY:
        return (_ARM_PRIORITY[arm_name], arm_name)
    if arm_name.startswith("prift_prob") or arm_name.startswith("prift_mass"):
        return (7, arm_name)
    if arm_name.startswith("asft"):
        return (9, arm_name)
    if arm_name.startswith("set_nll"):
        return (13, arm_name)
    if arm_name.startswith("set_kd"):
        return (17, arm_name)
    if arm_name.startswith("norm_sft"):
        return (21, arm_name)
    return (22, arm_name)


def _read_json(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        with path.open("r", encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else None
    except (OSError, json.JSONDecodeError):
        return None


def _read_last_jsonl_record(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    last_obj: dict[str, Any] | None = None
    try:
        with path.open("r", encoding="utf-8") as fh:
            for raw_line in fh:
                line = raw_line.strip()
                if not line:
                    continue
                try:
                    parsed = json.loads(line)
                except json.JSONDecodeError:
                    continue
                if isinstance(parsed, dict):
                    last_obj = parsed
    except OSError:
        return None
    return last_obj


def _as_optional_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _load_train_diagnostics(arm_dir: Path) -> dict[str, Any] | None:
    """Load training config, global set diagnostics, and final logged step telemetry."""
    if not arm_dir.is_dir():
        return None

    train_cfg = _read_json(arm_dir / "train_config.json")
    set_diag = _read_json(arm_dir / "set_diagnostics.json")
    if set_diag is None and train_cfg is not None:
        cfg_diag = train_cfg.get("set_diagnostics")
        if isinstance(cfg_diag, dict):
            set_diag = cfg_diag

    last_row = _read_last_jsonl_record(arm_dir / "metrics.jsonl")
    if last_row is None:
        last_row = _read_last_jsonl_record(arm_dir / "train_metrics.jsonl")
    if last_row is None:
        last_row = _read_last_jsonl_record(arm_dir / "grpo_metrics.jsonl")

    if train_cfg is None and set_diag is None and last_row is None:
        return None

    mean_set_size = _as_optional_float(
        (set_diag or {}).get("mean_set_size", (last_row or {}).get("mean_set_size"))
    )
    singleton_frac = _as_optional_float(
        (set_diag or {}).get("singleton_frac", (last_row or {}).get("singleton_frac"))
    )
    final_alt_mass_share = _as_optional_float((last_row or {}).get("alt_mass_share"))

    info: dict[str, Any] = {
        "mode": (train_cfg or {}).get("mode"),
        "set_source": (set_diag or {}).get("set_source", (train_cfg or {}).get("set_source")),
        "tau_abs": _as_optional_float(
            (set_diag or {}).get("tau_abs", (train_cfg or {}).get("tau_abs"))
        ),
        "tau_rel": _as_optional_float(
            (set_diag or {}).get("tau_rel", (train_cfg or {}).get("tau_rel"))
        ),
        "tau_y": _as_optional_float(
            (set_diag or {}).get("tau_y", (train_cfg or {}).get("tau_y"))
        ),
        "alpha_y": _as_optional_float(
            (set_diag or {}).get("alpha_y", (train_cfg or {}).get("alpha_y"))
        ),
        "k_max": (set_diag or {}).get("k_max", (train_cfg or {}).get("k_max")),
        "mean_set_size": mean_set_size,
        "singleton_frac": singleton_frac,
        "support_gated_frac": _as_optional_float((set_diag or {}).get("support_gated_frac")),
        "dominance_gated_frac": _as_optional_float((set_diag or {}).get("dominance_gated_frac")),
        "any_gated_frac": _as_optional_float((set_diag or {}).get("any_gated_frac")),
        "gold_dominated_open_frac": _as_optional_float(
            (set_diag or {}).get("gold_dominated_open_frac")
        ),
        "eos_forced_frac": _as_optional_float((set_diag or {}).get("eos_forced_frac")),
        "final_alt_mass_share": final_alt_mass_share,
        "final_kl_set": _as_optional_float((last_row or {}).get("kl_set")),
        "final_q_entropy": _as_optional_float((last_row or {}).get("mean_q_entropy")),
        "asft_kl_weight": _as_optional_float((train_cfg or {}).get("asft_kl_weight")),
        "final_dft_loss": _as_optional_float((last_row or {}).get("dft_loss")),
        "final_kl_div": _as_optional_float((last_row or {}).get("kl_div")),
        "final_loss": _as_optional_float((last_row or {}).get("loss")),
        "final_step": (last_row or {}).get("step"),
    }
    return info


def collect_arm_records(
    output_root: Path,
    *,
    eval_dir: Path | None = None,
    benchmarks: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Collect per-arm eval summaries and training diagnostics under ``output_root``."""
    output_root = Path(output_root)
    resolved_eval_dir = Path(eval_dir) if eval_dir is not None else output_root / "eval"
    requested_benchmarks = list(benchmarks) if benchmarks else list(DEFAULT_BENCHMARKS)

    eval_by_arm: dict[str, dict[str, Any]] = {}
    if resolved_eval_dir.is_dir():
        for summary_path in sorted(resolved_eval_dir.glob("*/summary.json")):
            data = _read_json(summary_path)
            if data is None:
                continue
            arm_name = str(data.get("run_name") or summary_path.parent.name)
            eval_by_arm[arm_name] = data

    train_by_arm: dict[str, dict[str, Any]] = {}
    if output_root.is_dir():
        eval_resolved = resolved_eval_dir.resolve()
        for child in sorted(output_root.iterdir()):
            if not child.is_dir():
                continue
            if child.resolve() == eval_resolved:
                continue
            diag = _load_train_diagnostics(child)
            if diag is not None:
                train_by_arm[child.name] = diag

    all_arms = sorted(set(eval_by_arm.keys()) | set(train_by_arm.keys()), key=_arm_sort_key)

    arm_entries: list[dict[str, Any]] = []
    for arm_name in all_arms:
        eval_data = eval_by_arm.get(arm_name)
        train_data = train_by_arm.get(arm_name)

        bench_out: dict[str, dict[str, Any]] = {}
        raw_benches = (eval_data or {}).get("benchmarks")
        if isinstance(raw_benches, dict):
            for bench_name, raw_metrics in raw_benches.items():
                if not isinstance(raw_metrics, dict):
                    continue
                boxed_rate = raw_metrics.get(
                    "boxed_valid_rate",
                    raw_metrics.get("xml_valid_rate", 0.0),
                )
                entry: dict[str, Any] = {
                    "n_items": int(raw_metrics.get("n_items", 0)),
                    "n_samples": int(raw_metrics.get("n_samples", 1)),
                    "strict_acc": float(raw_metrics.get("strict_acc", 0.0)),
                    "lenient_acc": float(raw_metrics.get("lenient_acc", 0.0)),
                    "boxed_valid_rate": float(boxed_rate),
                    "mean_gen_tokens": float(raw_metrics.get("mean_gen_tokens", 0.0)),
                }
                pass_k = raw_metrics.get("pass_at_k")
                if pass_k is None:
                    pass_k = raw_metrics.get("pass_at_k_strict")
                if pass_k is not None:
                    entry["pass_at_k"] = float(pass_k)
                lenient_pass_k = raw_metrics.get("lenient_pass_at_k")
                if lenient_pass_k is not None:
                    entry["lenient_pass_at_k"] = float(lenient_pass_k)
                if isinstance(raw_metrics.get("pass_at_k_curve"), dict):
                    entry["pass_at_k_curve"] = {
                        str(k): float(v) for k, v in raw_metrics["pass_at_k_curve"].items()
                    }
                if raw_metrics.get("mean_unique_boxed") is not None:
                    entry["mean_unique_boxed"] = float(raw_metrics["mean_unique_boxed"])
                bench_out[bench_name] = entry

        arm_entries.append(
            {
                "arm": arm_name,
                "evaluated": eval_data is not None,
                "few_shot": bool((eval_data or {}).get("few_shot", False)),
                "backend": (eval_data or {}).get("backend"),
                "model_path": (eval_data or {}).get("model_path"),
                "benchmarks": bench_out,
                "train_diagnostics": train_data,
            }
        )

    return {
        "output_root": str(output_root),
        "eval_dir": str(resolved_eval_dir),
        "benchmarks": requested_benchmarks,
        "arms": arm_entries,
    }


def _format_benchmark_cell(bench: str, metrics: Mapping[str, Any] | None) -> str:
    if not metrics:
        return "—"
    strict_pct = 100.0 * float(metrics.get("strict_acc", 0.0))
    boxed_pct = 100.0 * float(metrics.get("boxed_valid_rate", 0.0))
    n_samples = int(metrics.get("n_samples", 1))
    pass_k = metrics.get("pass_at_k")
    uniq_boxed = metrics.get("mean_unique_boxed")

    if bench == "amc23":
        if n_samples > 1:
            pass_str = f"{100.0 * float(pass_k):.1f}%" if pass_k is not None else "—"
            uniq_str = f"{float(uniq_boxed):.2f}" if uniq_boxed is not None else "—"
            return f"{strict_pct:.1f}% / {pass_str} / {uniq_str} (@{n_samples})"
        return f"{strict_pct:.1f}% / {boxed_pct:.1f}%"

    base = f"{strict_pct:.1f}% / {boxed_pct:.1f}%"
    if n_samples > 1 and pass_k is not None:
        extra = f"pass@{n_samples}={100.0 * float(pass_k):.1f}%"
        if uniq_boxed is not None:
            extra += f", uniq={float(uniq_boxed):.2f}"
        return f"{base} ({extra})"
    return base


def render_comparison_markdown(payload: Mapping[str, Any]) -> str:
    """Render a side-by-side Markdown comparison table across all arms."""
    benchmarks = list(payload.get("benchmarks") or DEFAULT_BENCHMARKS)
    arms = list(payload.get("arms") or [])

    if not arms:
        return "# Experiment Comparison Summary\n\nNo evaluation or training runs found.\n"

    headers = ["Arm"]
    for b in benchmarks:
        label = BENCHMARK_LABELS.get(b, b)
        if b == "amc23":
            headers.append(f"{label} (avg@k / pass@k / uniq)")
        else:
            headers.append(f"{label} (strict / boxed)")
    headers.extend(["Mean |S|", "Singleton %", "Final Alt Mass"])

    lines = [
        "# Experiment Comparison Summary",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for arm_entry in arms:
        arm_name = str(arm_entry["arm"])
        b_map = arm_entry.get("benchmarks") or {}
        diag = arm_entry.get("train_diagnostics") or {}

        row = [arm_name]
        for b in benchmarks:
            row.append(_format_benchmark_cell(b, b_map.get(b)))

        mean_s = diag.get("mean_set_size")
        sing = diag.get("singleton_frac")
        alt_mass = diag.get("final_alt_mass_share")

        row.append(f"{float(mean_s):.2f}" if mean_s is not None else "—")
        row.append(f"{100.0 * float(sing):.1f}%" if sing is not None else "—")
        row.append(f"{100.0 * float(alt_mass):.1f}%" if alt_mass is not None else "—")

        lines.append("| " + " | ".join(row) + " |")

    # Optional multi-sample pass@k curve breakdown for any benchmark that recorded curves.
    for b in benchmarks:
        curve_arms = [
            (str(a["arm"]), a["benchmarks"][b]["pass_at_k_curve"])
            for a in arms
            if b in (a.get("benchmarks") or {})
            and isinstance(a["benchmarks"][b].get("pass_at_k_curve"), dict)
            and a["benchmarks"][b]["pass_at_k_curve"]
        ]
        if not curve_arms:
            continue
        k_keys = sorted(
            {k for _, curve in curve_arms for k in curve.keys()},
            key=lambda s: int(s) if s.isdigit() else 10**9,
        )
        label = BENCHMARK_LABELS.get(b, b)
        lines.extend(
            [
                "",
                f"## {label} pass@k Curve",
                "",
                "| Arm | " + " | ".join(f"pass@{k}" for k in k_keys) + " |",
                "| --- | " + " | ".join(["---"] * len(k_keys)) + " |",
            ]
        )
        for arm_name, curve in curve_arms:
            vals = [
                f"{100.0 * float(curve[k]):.1f}%" if k in curve else "—"
                for k in k_keys
            ]
            lines.append("| " + " | ".join([arm_name, *vals]) + " |")

    return "\n".join(lines) + "\n"


def render_summary_markdown(
    output_dir: Path,
    benchmarks: Sequence[str] = DEFAULT_BENCHMARKS,
) -> str:
    """Aggregate all ``{output_dir}/*/summary.json`` files into a unified Markdown table."""
    run_summaries: list[dict[str, Any]] = []
    if output_dir.exists():
        for path in sorted(output_dir.glob("*/summary.json")):
            data = _read_json(path)
            if data is not None:
                run_summaries.append(data)

    run_summaries.sort(key=lambda r: _arm_sort_key(str(r.get("run_name") or "")))

    present_benchmarks = [
        b
        for b in benchmarks
        if any(
            isinstance(r.get("benchmarks"), dict) and b in r["benchmarks"]
            for r in run_summaries
        )
    ]
    if not present_benchmarks:
        present_benchmarks = list(benchmarks)

    headers = ["Run", "Mode"]
    for b in present_benchmarks:
        headers.append(f"{b} (strict / lenient / boxed)")
    headers.append("Mean Gen Tokens")

    lines = [
        "# Benchmark Evaluation Summary",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for run in run_summaries:
        run_name = str(run.get("run_name") or "unknown")
        shot_mode = "4-shot" if run.get("few_shot") else "0-shot"
        b_map = run.get("benchmarks", {})
        if not isinstance(b_map, dict):
            b_map = {}
        row_cells = [run_name, shot_mode]
        tok_vals: list[float] = []
        for b in present_benchmarks:
            if b in b_map and isinstance(b_map[b], dict):
                m = b_map[b]
                n_s = int(m.get("n_samples") or 1)
                boxed_rate = float(
                    m.get("boxed_valid_rate")
                    if m.get("boxed_valid_rate") is not None
                    else (m.get("xml_valid_rate") or 0.0)
                )
                strict_val = float(m.get("strict_acc") or 0.0)
                lenient_val = float(m.get("lenient_acc") or 0.0)
                cell = (
                    f"{100.0 * strict_val:.1f}% / "
                    f"{100.0 * lenient_val:.1f}% / "
                    f"{100.0 * boxed_rate:.1f}%"
                )
                if n_s > 1:
                    pass_k = m.get("pass_at_k")
                    if pass_k is None:
                        pass_k = m.get("pass_at_k_strict")
                    if pass_k is not None:
                        cell += f" (avg@{n_s}, pass@{n_s}={100.0 * float(pass_k):.1f}%)"
                    else:
                        cell += f" @{n_s}"
                row_cells.append(cell)
                tok_vals.append(float(m.get("mean_gen_tokens", 0.0)))
            else:
                row_cells.append("—")
        mean_toks = sum(tok_vals) / len(tok_vals) if tok_vals else 0.0
        row_cells.append(f"{mean_toks:.1f}")
        lines.append("| " + " | ".join(row_cells) + " |")

    markdown = "\n".join(lines) + "\n"
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(output_dir / "summary.md", markdown)
    return markdown


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a sibling temp file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def aggregate_experiment_runs(
    output_root: Path | str,
    *,
    eval_dir: Path | str | None = None,
    benchmarks: Sequence[str] | None = None,
    markdown_out: Path | str | None = None,
    json_out: Path | str | None = None,
) -> tuple[dict[str, Any], str]:
    """Collect arms under ``output_root`` and write ``comparison_summary.{md,json}``."""
    root_path = Path(output_root)
    payload = collect_arm_records(
        root_path,
        eval_dir=Path(eval_dir) if eval_dir is not None else None,
        benchmarks=benchmarks,
    )
    markdown = render_comparison_markdown(payload)

    md_path = Path(markdown_out) if markdown_out is not None else root_path / "comparison_summary.md"
    js_path = Path(json_out) if json_out is not None else root_path / "comparison_summary.json"

    _atomic_write_text(md_path, markdown)
    _atomic_write_text(js_path, json.dumps(payload, indent=2))

    return payload, markdown


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Aggregate multi-arm eval and training diagnostics into comparison_summary.{md,json}."
    )
    parser.add_argument("--output_root", type=str, required=True)
    parser.add_argument("--eval_dir", type=str, default=None)
    parser.add_argument(
        "--benchmarks",
        type=str,
        default=",".join(DEFAULT_BENCHMARKS),
        help="Comma-separated benchmark names.",
    )
    parser.add_argument("--markdown_out", type=str, default=None)
    parser.add_argument("--json_out", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    _, markdown = aggregate_experiment_runs(
        output_root=args.output_root,
        eval_dir=args.eval_dir,
        benchmarks=benchmarks,
        markdown_out=args.markdown_out,
        json_out=args.json_out,
    )
    print(markdown, flush=True)


if __name__ == "__main__":
    main()
