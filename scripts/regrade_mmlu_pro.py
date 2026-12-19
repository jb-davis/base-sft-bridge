"""CPU re-grader for saved MMLU-Pro JSONL evaluation predictions.

Re-scores existing ``mmlu_pro.jsonl`` files using the current
:func:`src.eval_utils.grade_mmlu_pro_response` implementation (e.g., after
fixing LaTeX ``\\text{...}`` unwrapping inside ``\\boxed{...}``), updates each
arm's ``summary.json`` atomically using two-phase prepare-then-commit, and
regenerates ``eval/summary.md`` plus ``comparison_summary.{md,json}`` with
zero GPU time and zero ``torch``/``transformers`` imports.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.summarize_runs import (
    DEFAULT_BENCHMARKS,
    _atomic_write_text,
    aggregate_experiment_runs,
    render_summary_markdown,
)
from src.eval_utils import (
    MMLU_CHOICE_LETTERS,
    _is_strict_int,
    count_unique_boxed,
    grade_mmlu_pro_response,
    summarize_multisample_results,
)


def _parse_optional_integral_count(value: Any, *, field: str, path: Path) -> int | None:
    """Parse an integer or integral float (e.g. ``500.0``) count from ``summary.json``."""
    if value is None:
        return None
    if _is_strict_int(value):
        return int(value)
    if isinstance(value, float) and value.is_integer():
        return int(value)
    raise ValueError(
        f"Corrupt summary.json at {path}: expected integer '{field}', got {value!r}."
    )


def _validate_num_options(value: Any, *, context: str) -> int:
    if not _is_strict_int(value) or not (1 <= value <= len(MMLU_CHOICE_LETTERS)):
        raise ValueError(
            f"Invalid num_options={value!r} ({context}); expected integer in "
            f"[1, {len(MMLU_CHOICE_LETTERS)}]."
        )
    return int(value)


def load_mmlu_pro_num_options_map(
    dataset_name: str = "TIGER-Lab/MMLU-Pro",
    preferred_split: str = "test",
) -> dict[str, int]:
    """Load ``{question_id: num_options}`` from ``TIGER-Lab/MMLU-Pro``.

    Mirrors ``scripts/eval_benchmarks.py:_load_split_dynamic`` by attempting
    ``split=preferred_split`` first so offline caches containing only ``test``
    succeed without requiring ``validation``.
    """
    from datasets import load_dataset

    try:
        ds = load_dataset(dataset_name, split=preferred_split)
    except ValueError:
        ds_obj = load_dataset(dataset_name)
        if hasattr(ds_obj, "keys"):
            if preferred_split in ds_obj:
                ds = ds_obj[preferred_split]
            else:
                ds = ds_obj[next(iter(ds_obj.keys()))]
        else:
            ds = ds_obj

    mapping: dict[str, int] = {}
    for idx, row in enumerate(ds):
        qid = str(row.get("question_id", idx))
        options = row.get("options")
        if options is None:
            raise ValueError(f"MMLU-Pro row id={qid!r} is missing 'options'.")
        mapping[qid] = _validate_num_options(len(options), context=f"dataset id={qid}")
    return mapping


def _read_json_dict(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        data = json.load(fh)
    if not isinstance(data, dict):
        raise ValueError(f"Expected JSON object in {path}, got {type(data).__name__}.")
    return data


def _compute_legacy_old_metrics(
    old_per_item_samples: Sequence[Sequence[Mapping[str, Any]]],
) -> tuple[float, float, float]:
    """Compute pre-regrade ``(strict_acc, lenient_acc, boxed_valid_rate)`` safely."""
    if not old_per_item_samples:
        return 0.0, 0.0, 0.0
    strict_avgs: list[float] = []
    lenient_avgs: list[float] = []
    boxed_avgs: list[float] = []
    for samples in old_per_item_samples:
        n_i = len(samples)
        if n_i == 0:
            continue
        strict_avgs.append(
            sum(1.0 for g in samples if bool(g.get("strict_correct", False))) / float(n_i)
        )
        lenient_avgs.append(
            sum(1.0 for g in samples if bool(g.get("lenient_correct", False))) / float(n_i)
        )
        boxed_avgs.append(
            sum(
                1.0
                for g in samples
                if bool(g.get("boxed_valid", g.get("xml_valid", False)))
            )
            / float(n_i)
        )
    if not strict_avgs:
        return 0.0, 0.0, 0.0
    n_items = float(len(strict_avgs))
    return (
        sum(strict_avgs) / n_items,
        sum(lenient_avgs) / n_items,
        sum(boxed_avgs) / n_items,
    )


def _prepare_mmlu_pro_arm(
    arm_dir: Path,
    *,
    num_options_by_id: Mapping[str, int] | None = None,
    require_exact_num_options: bool = False,
    dry_run: bool = False,
) -> tuple[dict[str, Any], list[tuple[Path, str]]]:
    """Validate and compute updated MMLU-Pro artifacts in memory without writing to disk."""
    jsonl_path = arm_dir / "mmlu_pro.jsonl"
    if not jsonl_path.is_file():
        raise FileNotFoundError(f"Missing MMLU-Pro predictions file: {jsonl_path}")

    summary_path = arm_dir / "summary.json"
    summary_payload: dict[str, Any] | None = None
    old_bench_summary: dict[str, Any] | None = None
    if summary_path.is_file():
        summary_payload = _read_json_dict(summary_path)
        benches = summary_payload.get("benchmarks")
        if not isinstance(benches, dict):
            raise ValueError(
                f"Corrupt summary.json at {summary_path}: expected dict 'benchmarks', "
                f"got {type(benches).__name__}."
            )
        if "mmlu_pro" in benches:
            if not isinstance(benches["mmlu_pro"], dict):
                raise ValueError(
                    f"Corrupt summary.json at {summary_path}: expected dict "
                    f"'benchmarks.mmlu_pro', got {type(benches['mmlu_pro']).__name__}."
                )
            old_bench_summary = dict(benches["mmlu_pro"])

    raw_records: list[dict[str, Any]] = []
    with jsonl_path.open("r", encoding="utf-8") as fh:
        for line_no, raw_line in enumerate(fh, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                parsed = json.loads(stripped)
            except json.JSONDecodeError as exc:
                raise ValueError(
                    f"Malformed JSON in {jsonl_path} at line {line_no}: {exc}"
                ) from exc
            if not isinstance(parsed, dict):
                raise ValueError(
                    f"Expected JSON object in {jsonl_path} at line {line_no}, "
                    f"got {type(parsed).__name__}."
                )
            raw_records.append(parsed)

    updated_records: list[dict[str, Any]] = []
    per_item_graded_samples: list[list[dict[str, Any]]] = []
    old_per_item_samples: list[list[dict[str, Any]]] = []
    expected_n_samples: int | None = None
    n_changed_strict = 0
    n_changed_lenient = 0
    n_fallback_num_options = 0

    for rec_idx, rec in enumerate(raw_records):
        bench_field = rec.get("benchmark")
        if bench_field is not None and bench_field != "mmlu_pro":
            raise ValueError(
                f"Expected benchmark='mmlu_pro' in {jsonl_path} item {rec_idx}, "
                f"got {bench_field!r}."
            )

        gold = rec.get("gold")
        if not isinstance(gold, str) or not gold.strip():
            raise ValueError(f"Missing/invalid 'gold' in {jsonl_path} item {rec_idx}.")

        orig_samples = rec.get("samples")
        if not isinstance(orig_samples, list) or not orig_samples:
            raise ValueError(f"Missing/empty 'samples' in {jsonl_path} item {rec_idx}.")

        rec_n_samples = rec.get("n_samples", len(orig_samples))
        if not _is_strict_int(rec_n_samples) or rec_n_samples != len(orig_samples):
            raise ValueError(
                f"Item {rec_idx} in {jsonl_path} has n_samples={rec_n_samples!r} "
                f"but len(samples)={len(orig_samples)}."
            )
        if expected_n_samples is None:
            expected_n_samples = int(rec_n_samples)
        elif int(rec_n_samples) != expected_n_samples:
            raise ValueError(
                f"Inconsistent n_samples in {jsonl_path}: item {rec_idx} has "
                f"{rec_n_samples}, expected {expected_n_samples}."
            )

        rec_id = str(rec.get("id", rec_idx))
        has_exact_num_options = False
        if num_options_by_id is not None and rec_id in num_options_by_id:
            num_options = _validate_num_options(
                num_options_by_id[rec_id], context=f"dataset map id={rec_id}"
            )
            has_exact_num_options = True
        elif "num_options" in rec and rec["num_options"] is not None:
            num_options = _validate_num_options(
                rec["num_options"], context=f"{jsonl_path} item {rec_idx}"
            )
            has_exact_num_options = True
        else:
            if require_exact_num_options:
                raise ValueError(
                    f"Missing exact num_options for item id={rec_id!r} in {jsonl_path} "
                    f"(not present in record or loaded dataset map)."
                )
            num_options = len(MMLU_CHOICE_LETTERS)
            n_fallback_num_options += 1

        new_samples: list[dict[str, Any]] = []
        old_samples_clean: list[dict[str, Any]] = []
        for s_idx, orig_sample in enumerate(orig_samples):
            if not isinstance(orig_sample, dict):
                raise ValueError(
                    f"Sample {s_idx} of item {rec_idx} in {jsonl_path} is not a JSON object."
                )
            resp_text = orig_sample.get("response")
            if not isinstance(resp_text, str):
                raise ValueError(
                    f"Sample {s_idx} of item {rec_idx} in {jsonl_path} is missing string 'response'."
                )
            n_tok_raw = orig_sample.get("num_gen_tokens")
            if n_tok_raw is not None and not _is_strict_int(n_tok_raw):
                raise ValueError(
                    f"Sample {s_idx} of item {rec_idx} in {jsonl_path} has invalid "
                    f"num_gen_tokens={n_tok_raw!r}."
                )

            graded = grade_mmlu_pro_response(
                resp_text,
                gold,
                num_options=num_options,
                num_gen_tokens=n_tok_raw,
            )
            graded["response"] = resp_text
            new_samples.append(graded)
            old_samples_clean.append(orig_sample)

            if bool(orig_sample.get("strict_correct", False)) != bool(graded["strict_correct"]):
                n_changed_strict += 1
            if bool(orig_sample.get("lenient_correct", False)) != bool(graded["lenient_correct"]):
                n_changed_lenient += 1

        per_item_graded_samples.append(new_samples)
        old_per_item_samples.append(old_samples_clean)

        item_strict_avg = sum(float(g["strict_correct"]) for g in new_samples) / len(new_samples)
        item_lenient_avg = sum(float(g["lenient_correct"]) for g in new_samples) / len(new_samples)
        item_boxed_avg = sum(float(g["boxed_valid"]) for g in new_samples) / len(new_samples)

        updated_rec = dict(rec)
        updated_rec["benchmark"] = "mmlu_pro"
        updated_rec["n_samples"] = expected_n_samples
        updated_rec["acc"] = item_strict_avg
        updated_rec["strict_acc"] = item_strict_avg
        updated_rec["lenient_acc"] = item_lenient_avg
        updated_rec["boxed_valid_rate"] = item_boxed_avg
        if has_exact_num_options:
            updated_rec["num_options"] = num_options
        else:
            updated_rec.pop("num_options", None)
        updated_rec["samples"] = new_samples
        if expected_n_samples > 1:
            updated_rec["unique_boxed_count"] = count_unique_boxed(new_samples)
        else:
            updated_rec.pop("unique_boxed_count", None)
        updated_records.append(updated_rec)

    if old_bench_summary is not None:
        old_n_items = _parse_optional_integral_count(
            old_bench_summary.get("n_items"), field="n_items", path=summary_path
        )
        if old_n_items is not None and len(updated_records) != old_n_items:
            raise ValueError(
                f"Item count mismatch for {jsonl_path}: JSONL has {len(updated_records)} "
                f"records, but {summary_path} records n_items={old_n_items}."
            )
        old_n_samples = _parse_optional_integral_count(
            old_bench_summary.get("n_samples"), field="n_samples", path=summary_path
        )
        if (
            expected_n_samples is not None
            and old_n_samples is not None
            and expected_n_samples != old_n_samples
        ):
            raise ValueError(
                f"Sample count mismatch for {jsonl_path}: JSONL has "
                f"n_samples={expected_n_samples}, but {summary_path} records "
                f"n_samples={old_n_samples}."
            )

    if expected_n_samples is None:
        old_n_samples_fallback = (
            _parse_optional_integral_count(
                old_bench_summary.get("n_samples"), field="n_samples", path=summary_path
            )
            if old_bench_summary is not None
            else None
        )
        expected_n_samples = old_n_samples_fallback if old_n_samples_fallback is not None else 1

    agg = summarize_multisample_results(per_item_graded_samples, n_samples=expected_n_samples)
    elapsed_sec = (
        float(old_bench_summary["elapsed_sec"])
        if old_bench_summary is not None and old_bench_summary.get("elapsed_sec") is not None
        else 0.0
    )
    new_bench_summary: dict[str, Any] = {
        "benchmark": "mmlu_pro",
        **agg,
        "elapsed_sec": elapsed_sec,
    }

    if old_bench_summary is not None:
        old_strict = float(old_bench_summary.get("strict_acc") or 0.0)
        old_lenient = float(old_bench_summary.get("lenient_acc") or 0.0)
        raw_old_boxed = old_bench_summary.get("boxed_valid_rate")
        if raw_old_boxed is None:
            raw_old_boxed = old_bench_summary.get("xml_valid_rate")
        old_boxed = float(raw_old_boxed or 0.0)
    else:
        old_strict, old_lenient, old_boxed = _compute_legacy_old_metrics(old_per_item_samples)

    pending_writes: list[tuple[Path, str]] = []
    updated_summary_json = False
    if not dry_run:
        jsonl_text = "".join(
            json.dumps(rec, ensure_ascii=False) + "\n" for rec in updated_records
        )
        pending_writes.append((jsonl_path, jsonl_text))

        if summary_payload is not None:
            summary_payload["benchmarks"]["mmlu_pro"] = new_bench_summary
            pending_writes.append((summary_path, json.dumps(summary_payload, indent=2)))
            updated_summary_json = True

    report = {
        "arm": arm_dir.name,
        "jsonl_path": str(jsonl_path),
        "n_items": len(updated_records),
        "n_samples": expected_n_samples,
        "old_strict": old_strict,
        "new_strict": float(new_bench_summary["strict_acc"]),
        "old_lenient": old_lenient,
        "new_lenient": float(new_bench_summary["lenient_acc"]),
        "old_boxed": old_boxed,
        "new_boxed": float(new_bench_summary["boxed_valid_rate"]),
        "n_changed_strict": n_changed_strict,
        "n_changed_lenient": n_changed_lenient,
        "n_fallback_num_options": n_fallback_num_options,
        "updated_summary_json": updated_summary_json,
        "dry_run": dry_run,
    }
    return report, pending_writes


def regrade_mmlu_pro_arm(
    arm_dir: Path,
    *,
    num_options_by_id: Mapping[str, int] | None = None,
    require_exact_num_options: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Re-grade ``<arm_dir>/mmlu_pro.jsonl`` and update ``<arm_dir>/summary.json``."""
    report, pending_writes = _prepare_mmlu_pro_arm(
        arm_dir,
        num_options_by_id=num_options_by_id,
        require_exact_num_options=require_exact_num_options,
        dry_run=dry_run,
    )
    for target_path, content in pending_writes:
        _atomic_write_text(target_path, content)
    return report


def _discover_present_benchmarks(eval_dir: Path) -> list[str]:
    found: set[str] = set()
    for path in sorted(eval_dir.glob("*/summary.json")):
        try:
            payload = _read_json_dict(path)
        except (OSError, ValueError, json.JSONDecodeError):
            continue
        benches = payload.get("benchmarks")
        if isinstance(benches, dict):
            found.update(str(k) for k in benches.keys())
    ordered = [b for b in DEFAULT_BENCHMARKS if b in found]
    ordered.extend(sorted(found - set(ordered)))
    return ordered or list(DEFAULT_BENCHMARKS)


def _prepare_experiment_root(
    root: Path | str,
    *,
    num_options_by_id: Mapping[str, int] | None = None,
    require_exact_num_options: bool = False,
    dry_run: bool = False,
) -> tuple[dict[str, Any], list[tuple[Path, str]], Path | None, Path | None]:
    """Prepare all arms under ``root`` in memory before committing any writes."""
    root_path = Path(root)
    if not root_path.is_dir():
        raise FileNotFoundError(f"Root directory does not exist: {root_path}")

    eval_subdir = root_path / "eval"
    direct_jsonl = root_path / "mmlu_pro.jsonl"
    is_direct_arm = False
    if eval_subdir.is_dir():
        eval_dir = eval_subdir
        is_experiment_root = True
        arm_dirs = [p.parent for p in sorted(eval_dir.glob("*/mmlu_pro.jsonl"))]
    elif direct_jsonl.is_file():
        eval_dir = root_path.parent
        is_experiment_root = False
        is_direct_arm = True
        arm_dirs = [root_path]
    else:
        eval_dir = root_path
        is_experiment_root = False
        arm_dirs = [p.parent for p in sorted(eval_dir.glob("*/mmlu_pro.jsonl"))]

    arm_reports: list[dict[str, Any]] = []
    pending_writes: list[tuple[Path, str]] = []
    for arm_dir in arm_dirs:
        arm_rep, arm_writes = _prepare_mmlu_pro_arm(
            arm_dir,
            num_options_by_id=num_options_by_id,
            require_exact_num_options=require_exact_num_options,
            dry_run=dry_run,
        )
        arm_reports.append(arm_rep)
        pending_writes.extend(arm_writes)

    report = {
        "root": str(root_path),
        "eval_dir": str(eval_dir),
        "is_experiment_root": is_experiment_root,
        "is_direct_arm": is_direct_arm,
        "dry_run": dry_run,
        "arms": arm_reports,
    }
    summary_eval_dir = eval_dir if (not dry_run and arm_reports and not is_direct_arm) else None
    agg_root = root_path if (not dry_run and arm_reports and is_experiment_root) else None
    return report, pending_writes, summary_eval_dir, agg_root


def _commit_prepared_root(
    pending_writes: Sequence[tuple[Path, str]],
    summary_eval_dir: Path | None,
    agg_root: Path | None,
) -> None:
    """Commit all prepared arm writes and refresh derived summary files."""
    for target_path, content in pending_writes:
        _atomic_write_text(target_path, content)
    if summary_eval_dir is not None:
        benchmarks = _discover_present_benchmarks(summary_eval_dir)
        render_summary_markdown(summary_eval_dir, benchmarks=benchmarks)
        if agg_root is not None:
            aggregate_experiment_runs(
                agg_root,
                eval_dir=summary_eval_dir,
                benchmarks=benchmarks,
            )


def regrade_experiment_root(
    root: Path | str,
    *,
    num_options_by_id: Mapping[str, int] | None = None,
    require_exact_num_options: bool = False,
    dry_run: bool = False,
) -> dict[str, Any]:
    """Re-grade all arms under a model output root, direct ``eval_dir``, or arm dir."""
    report, pending_writes, summary_eval_dir, agg_root = _prepare_experiment_root(
        root,
        num_options_by_id=num_options_by_id,
        require_exact_num_options=require_exact_num_options,
        dry_run=dry_run,
    )
    if not dry_run:
        _commit_prepared_root(pending_writes, summary_eval_dir, agg_root)
    return report


def format_regrade_report(root_reports: Sequence[Mapping[str, Any]]) -> str:
    """Format a compact before/after table of re-graded MMLU-Pro scores."""
    lines = [
        f"{'Root':<16s} {'Arm':<20s} {'Strict (old->new)':<20s} {'Lenient (old->new)':<20s} {'Boxed':>6s} {'dStrict':>7s}",
        "-" * 95,
    ]
    for r in root_reports:
        root_label = Path(str(r["root"])).resolve().name
        for arm in r["arms"]:
            old_s = 100.0 * float(arm["old_strict"])
            new_s = 100.0 * float(arm["new_strict"])
            old_l = 100.0 * float(arm["old_lenient"])
            new_l = 100.0 * float(arm["new_lenient"])
            new_b = 100.0 * float(arm["new_boxed"])
            ds = new_s - old_s
            lines.append(
                f"{root_label:<16s} {arm['arm']:<20s} "
                f"{old_s:5.1f}% -> {new_s:5.1f}%     "
                f"{old_l:5.1f}% -> {new_l:5.1f}%     "
                f"{new_b:5.1f}% {ds:+6.1f}%"
            )
    return "\n".join(lines)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Re-grade saved MMLU-Pro JSONL predictions and refresh summaries on CPU."
    )
    parser.add_argument(
        "--roots",
        nargs="+",
        required=True,
        help="One or more model output roots (e.g. outputs/set_nll_runs/gemma-3-4b-pt), eval dirs, or arm dirs.",
    )
    parser.add_argument(
        "--num_options_source",
        choices=("auto", "dataset", "default"),
        default="auto",
        help=(
            "How to resolve per-question num_options when not stored in mmlu_pro.jsonl: "
            "'auto' loads TIGER-Lab/MMLU-Pro if cached/available else falls back to 10; "
            "'dataset' requires exact num_options from TIGER-Lab/MMLU-Pro or record; "
            "'default' skips dataset loading and uses record num_options or fallback 10."
        ),
    )
    parser.add_argument(
        "--dry_run",
        action="store_true",
        help="Compute and print before/after deltas without modifying any files.",
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    num_options_by_id: dict[str, int] | None = None
    require_exact = args.num_options_source == "dataset"
    if args.num_options_source in ("auto", "dataset"):
        try:
            num_options_by_id = load_mmlu_pro_num_options_map()
            print(
                f"[regrade] Loaded exact num_options for {len(num_options_by_id)} MMLU-Pro items.",
                flush=True,
            )
        except Exception as exc:
            if require_exact:
                raise
            print(
                f"[regrade] WARNING: Could not load TIGER-Lab/MMLU-Pro ({exc}); "
                f"falling back to num_options=10 where absent.",
                file=sys.stderr,
                flush=True,
            )

    # Two-phase prepare across all roots so a bad root never leaves earlier roots mutated.
    prepared = [
        _prepare_experiment_root(
            root,
            num_options_by_id=num_options_by_id,
            require_exact_num_options=require_exact,
            dry_run=args.dry_run,
        )
        for root in args.roots
    ]
    if not args.dry_run:
        for _, pending_writes, summary_eval_dir, agg_root in prepared:
            _commit_prepared_root(pending_writes, summary_eval_dir, agg_root)

    root_reports = [rep for rep, _, _, _ in prepared]
    total_arms = sum(len(rep["arms"]) for rep in root_reports)
    if total_arms == 0:
        print(
            "[regrade] WARNING: No mmlu_pro.jsonl files found under the specified --roots.",
            file=sys.stderr,
            flush=True,
        )
    print(format_regrade_report(root_reports), flush=True)

    total_fallback = sum(
        int(arm["n_fallback_num_options"])
        for rep in root_reports
        for arm in rep["arms"]
    )
    if total_fallback > 0:
        print(
            f"[regrade] Note: {total_fallback} item(s) used fallback num_options=10 "
            f"(not persisted into mmlu_pro.jsonl).",
            flush=True,
        )
    if not args.dry_run and any(rep.get("is_direct_arm") for rep in root_reports):
        print(
            "[regrade] Note: Direct arm directory target(s) updated in place without "
            "regenerating parent eval/summary.md or comparison_summary.{md,json}.",
            flush=True,
        )
    if args.dry_run:
        print("[regrade] Dry run complete — no files were modified.", flush=True)


if __name__ == "__main__":
    main()
