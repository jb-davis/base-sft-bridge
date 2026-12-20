"""CPU calibration sweep for support-gating (``tau_y``) and dominance-gating (``alpha_y``).

Evaluates a grid of ``(tau_y, alpha_y)`` settings over cached ``scripts/cache_sets.py``
files (zero GPU needed) with full schema/dedup parity against ``scripts/train.py``, and
optionally prints decoded transition-band token sets where
``band_low <= p_fs(y*) <= band_high`` and ``max_alt > band_min_alt`` so a uniform
gated threshold can be locked across model families before launching GPU runs.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import torch

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from scripts.summarize_runs import _atomic_write_text
from src.sets import materialize_token_sets_with_stats

DEFAULT_TAU_Y_GRID: tuple[float, ...] = (0.0, 0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20)
DEFAULT_ALPHA_Y_GRID: tuple[float, ...] = (0.0, 0.25, 0.50)
VALID_SET_SOURCES: tuple[str, ...] = ("fs_blind", "fs_priv", "fs_overlap")


def _resolve_force_singleton_ids(
    cache_meta: Mapping[str, Any],
    tokenizer: Any | None = None,
) -> list[int]:
    cand: list[Any] = [cache_meta.get("eos_token_id")]
    if tokenizer is not None:
        cand.append(getattr(tokenizer, "eos_token_id", None))
        cand.extend(getattr(tokenizer, "all_special_ids", None) or [])
    return sorted({int(x) for x in cand if x is not None and int(x) >= 0})


def _decode_tok(tokenizer: Any | None, tid: int) -> str:
    if tokenizer is not None and hasattr(tokenizer, "decode"):
        return repr(tokenizer.decode([int(tid)], skip_special_tokens=False))
    return f"id={int(tid)}"


def _validate_records_for_calibration(
    records: Sequence[Mapping[str, Any]],
    *,
    set_source: str,
    k_max: int,
) -> int | None:
    """Validate record schema, ``k_max <= k_alt + 1`` capacity, and matched ``y_scores``."""
    if set_source not in VALID_SET_SOURCES:
        raise ValueError(
            f"Unsupported set_source {set_source!r}; choose from {list(VALID_SET_SOURCES)}."
        )
    if k_max < 1:
        raise ValueError(f"k_max must be >= 1, got {k_max}.")
    if not records:
        return None

    expected_k_alt: int | None = None
    for idx, rec in enumerate(records):
        t_ids = rec.get("target_ids")
        if not isinstance(t_ids, torch.Tensor) or t_ids.ndim != 1:
            raise ValueError(f"Record {idx} is missing a valid 1D 'target_ids' tensor.")
        t_len = int(t_ids.numel())

        src_block = rec.get(set_source)
        if not isinstance(src_block, Mapping):
            raise ValueError(f"Record {idx} is missing required source dict {set_source!r}.")
        for req_key in ("alt_ids", "alt_scores", "max_score"):
            if req_key not in src_block or not isinstance(src_block[req_key], torch.Tensor):
                raise ValueError(
                    f"Record {idx}[{set_source!r}] is missing required tensor {req_key!r}."
                )

        if set_source == "fs_priv":
            y_raw = src_block.get("y_score")
            if not isinstance(y_raw, torch.Tensor) or y_raw.ndim != 1 or y_raw.numel() != t_len:
                raise ValueError(
                    "set_source='fs_priv' cannot be calibrated with cached 'q0_probs' "
                    "(which stores p_fs_blind(y*), not p_fs_priv(y*)). Use 'fs_blind' or "
                    "'fs_overlap', or cache fs_priv['y_score']."
                )
        else:
            q0_raw = rec.get("q0_probs")
            if not isinstance(q0_raw, torch.Tensor) or q0_raw.ndim != 1 or q0_raw.numel() != t_len:
                raise ValueError(
                    f"Record {idx} is missing valid 1D 'q0_probs' matching target_ids length {t_len}."
                )

        alt_ids = src_block["alt_ids"]
        alt_scores = src_block["alt_scores"]
        max_score = src_block["max_score"]
        if alt_ids.ndim != 2 or alt_ids.shape[0] != t_len:
            raise ValueError(
                f"Record {idx}[{set_source!r}]['alt_ids'] shape {tuple(alt_ids.shape)} "
                f"does not match target_ids length {t_len}."
            )
        if alt_scores.shape != alt_ids.shape:
            raise ValueError(
                f"Record {idx}[{set_source!r}]['alt_scores'] shape {tuple(alt_scores.shape)} "
                f"does not match alt_ids shape {tuple(alt_ids.shape)}."
            )
        if max_score.ndim != 1 or max_score.numel() != t_len:
            raise ValueError(
                f"Record {idx}[{set_source!r}]['max_score'] shape {tuple(max_score.shape)} "
                f"does not match target_ids length {t_len}."
            )

        cur_k_alt = int(alt_ids.shape[1])
        if expected_k_alt is None:
            expected_k_alt = cur_k_alt
            if k_max > expected_k_alt + 1:
                raise ValueError(
                    f"Requested k_max={k_max} exceeds cached candidate capacity "
                    f"k_alt + 1 = {expected_k_alt + 1} (record {idx}[{set_source!r}] has "
                    f"k_alt={expected_k_alt})."
                )
        elif cur_k_alt != expected_k_alt:
            raise ValueError(
                f"Record {idx}[{set_source!r}] k_alt={cur_k_alt} does not match "
                f"earlier k_alt={expected_k_alt}."
            )
    return expected_k_alt


def _extract_y_scores(rec: Mapping[str, Any], set_source: str) -> torch.Tensor:
    return rec["fs_priv"]["y_score"] if set_source == "fs_priv" else rec["q0_probs"]


def sweep_gate_grid(
    records: Sequence[Mapping[str, Any]],
    *,
    set_source: str = "fs_blind",
    tau_abs: float = 0.05,
    tau_rel: float = 0.25,
    k_max: int = 8,
    tau_y_values: Sequence[float] = DEFAULT_TAU_Y_GRID,
    alpha_y_values: Sequence[float] = DEFAULT_ALPHA_Y_GRID,
    force_singleton_ids: Sequence[int] | None = None,
    chunk_size: int = 1024,
    assume_unique: bool = False,
) -> list[dict[str, Any]]:
    """Sweep ``(tau_y, alpha_y)`` over cached records with full ``train.py`` parity."""
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}.")
    if not tau_y_values or not alpha_y_values:
        raise ValueError("tau_y_values and alpha_y_values must both be non-empty.")
    for ty in tau_y_values:
        if isinstance(ty, bool) or not (0.0 <= float(ty) <= 1.0):
            raise ValueError(f"tau_y values must lie in [0.0, 1.0], got {ty!r}.")
    for ay in alpha_y_values:
        if isinstance(ay, bool) or float(ay) < 0.0:
            raise ValueError(f"alpha_y values must be >= 0.0, got {ay!r}.")

    _validate_records_for_calibration(records, set_source=set_source, k_max=k_max)
    if not records:
        return []

    # Deduplicate (tau_y, alpha_y) pairs preserving order so duplicate CLI values never double-count.
    grid: list[tuple[float, float]] = list(
        dict.fromkeys((float(ty), float(ay)) for ay in alpha_y_values for ty in tau_y_values)
    )
    accum: dict[tuple[float, float], dict[str, int]] = {
        key: {
            "total_tokens": 0,
            "total_size": 0,
            "total_singletons": 0,
            "eos_forced_count": 0,
            "support_gated_count": 0,
            "dominance_gated_count": 0,
            "any_gated_count": 0,
            "open_count": 0,
            "gold_dominated_open_count": 0,
        }
        for key in grid
    }

    for start in range(0, len(records), chunk_size):
        chunk = records[start : start + chunk_size]
        t_ids = torch.cat([rec["target_ids"] for rec in chunk], dim=0)
        y_scores = torch.cat([_extract_y_scores(rec, set_source) for rec in chunk], dim=0)
        alt_ids = torch.cat([rec[set_source]["alt_ids"] for rec in chunk], dim=0)
        alt_scores = torch.cat([rec[set_source]["alt_scores"] for rec in chunk], dim=0)
        max_score = torch.cat([rec[set_source]["max_score"] for rec in chunk], dim=0)

        for ty, ay in grid:
            _, _, stats = materialize_token_sets_with_stats(
                target_ids=t_ids,
                alt_ids=alt_ids,
                alt_scores=alt_scores,
                max_score=max_score,
                tau_abs=tau_abs,
                tau_rel=tau_rel,
                k_max=k_max,
                assume_unique=assume_unique,
                force_singleton_ids=force_singleton_ids,
                y_scores=y_scores,
                tau_y=ty,
                alpha_y=ay,
                return_weights=False,
            )
            bucket = accum[(ty, ay)]
            for k, v in stats.items():
                bucket[k] += int(v)

    rows: list[dict[str, Any]] = []
    for ty, ay in grid:
        c = accum[(ty, ay)]
        denom = max(c["total_tokens"], 1)
        open_denom = max(c["open_count"], 1)
        rows.append(
            {
                "tau_y": ty,
                "alpha_y": ay,
                "mean_set_size": float(c["total_size"]) / float(denom),
                "singleton_frac": float(c["total_singletons"]) / float(denom),
                "support_gated_frac": float(c["support_gated_count"]) / float(denom),
                "dominance_gated_frac": float(c["dominance_gated_count"]) / float(denom),
                "any_gated_frac": float(c["any_gated_count"]) / float(denom),
                "gold_dominated_open_frac": (
                    float(c["gold_dominated_open_count"]) / float(open_denom)
                    if c["open_count"] > 0
                    else 0.0
                ),
                "eos_forced_frac": float(c["eos_forced_count"]) / float(denom),
                "total_tokens": c["total_tokens"],
            }
        )
    return rows


def collect_transition_band_samples(
    records: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any | None = None,
    set_source: str = "fs_blind",
    tau_abs: float = 0.05,
    tau_rel: float = 0.25,
    k_max: int = 8,
    band_low: float = 0.02,
    band_high: float = 0.10,
    band_min_alt: float = 0.30,
    force_singleton_ids: Sequence[int] | None = None,
    max_samples: int = 20,
    max_per_example: int = 2,
    context_tokens: int = 8,
    assume_unique: bool = False,
) -> list[dict[str, Any]]:
    """Collect decoded examples where ``band_low <= y_score <= band_high`` and ``max_alt > band_min_alt``."""
    if float(band_low) > float(band_high):
        raise ValueError(f"band_low ({band_low}) must be <= band_high ({band_high}).")
    _validate_records_for_calibration(records, set_source=set_source, k_max=k_max)

    samples: list[dict[str, Any]] = []
    if max_samples <= 0 or not records:
        return samples

    for ex_idx, rec in enumerate(records):
        if len(samples) >= max_samples:
            break
        t_ids = rec["target_ids"]
        y_scores = _extract_y_scores(rec, set_source).float()
        src = rec[set_source]
        s_ids, _, _ = materialize_token_sets_with_stats(
            target_ids=t_ids,
            alt_ids=src["alt_ids"],
            alt_scores=src["alt_scores"],
            max_score=src["max_score"],
            tau_abs=tau_abs,
            tau_rel=tau_rel,
            k_max=k_max,
            assume_unique=assume_unique,
            force_singleton_ids=force_singleton_ids,
            y_scores=y_scores,
            tau_y=0.0,
            alpha_y=0.0,
            return_weights=False,
        )
        alt_valid = s_ids[:, 1:] >= 0
        if not bool(alt_valid.any().item()):
            continue

        src_alt_ids = src["alt_ids"]
        src_alt_scores = src["alt_scores"].float()
        in_band = (y_scores >= float(band_low)) & (y_scores <= float(band_high)) & alt_valid.any(dim=-1)
        band_positions = torch.nonzero(in_band, as_tuple=False).flatten().tolist()
        taken_this_ex = 0
        for pos in band_positions:
            if len(samples) >= max_samples:
                break
            if max_per_example > 0 and taken_this_ex >= max_per_example:
                break
            admitted_ids = [int(x) for x in s_ids[pos, 1:].tolist() if int(x) >= 0]
            if not admitted_ids:
                continue
            # Preserve the maximum score for any duplicate ID in alt_ids.
            row_id_to_score: dict[int, float] = {}
            for tid_raw, sc_raw in zip(src_alt_ids[pos].tolist(), src_alt_scores[pos].tolist()):
                tid_i = int(tid_raw)
                if tid_i < 0:
                    continue
                sc_f = float(sc_raw)
                prev = row_id_to_score.get(tid_i)
                if prev is None or sc_f > prev:
                    row_id_to_score[tid_i] = sc_f

            admitted_pairs = [
                (tid, row_id_to_score.get(tid, 0.0)) for tid in admitted_ids
            ]
            max_alt_score = max(sc for _, sc in admitted_pairs)
            if max_alt_score <= float(band_min_alt):
                continue

            ctx_start = max(0, pos - context_tokens)
            ctx_ids = t_ids[ctx_start:pos].tolist()
            ctx_text = (
                repr(tokenizer.decode(ctx_ids, skip_special_tokens=False))
                if (tokenizer is not None and hasattr(tokenizer, "decode"))
                else str(ctx_ids)
            )
            samples.append(
                {
                    "example_idx": ex_idx,
                    "token_pos": int(pos),
                    "context": ctx_text,
                    "y_star": _decode_tok(tokenizer, int(t_ids[pos].item())),
                    "q0": round(float(y_scores[pos].item()), 4),
                    "max_alt": round(float(max_alt_score), 4),
                    "alternatives": [
                        {"token": _decode_tok(tokenizer, tid), "score": round(sc, 4)}
                        for tid, sc in admitted_pairs[:4]
                    ],
                }
            )
            taken_this_ex += 1
    return samples


def format_calibration_markdown(model_results: Sequence[Mapping[str, Any]]) -> str:
    """Format calibration grid tables and transition-band samples as Markdown."""
    lines = ["# Gate Calibration Sweep", ""]
    for res in model_results:
        lines.append(f"## {res['label']} (`{res['set_source']}`, n={res['n_examples']} examples)")
        lines.append("")
        lines.append(
            "| tau_y | alpha_y | Mean |S| | Singleton % | SupGate % | DomGate % | AnyGate % | GoldDomOpen % | EOS % |"
        )
        lines.append("| --- | --- | --- | --- | --- | --- | --- | --- | --- |")
        for row in res["grid"]:
            lines.append(
                f"| {row['tau_y']:.2f} | {row['alpha_y']:.2f} | "
                f"{row['mean_set_size']:.3f} | "
                f"{100.0 * row['singleton_frac']:.2f}% | "
                f"{100.0 * row['support_gated_frac']:.2f}% | "
                f"{100.0 * row['dominance_gated_frac']:.2f}% | "
                f"{100.0 * row['any_gated_frac']:.2f}% | "
                f"{100.0 * row['gold_dominated_open_frac']:.2f}% | "
                f"{100.0 * row['eos_forced_frac']:.2f}% |"
            )
        samples = res.get("transition_band_samples") or []
        if samples:
            lines.append("")
            lines.append(
                f"### Transition Band Samples (q0 in [{res['band_low']}, {res['band_high']}], max_alt > {res['band_min_alt']})"
            )
            lines.append("")
            for s in samples:
                alts_str = ", ".join(f"{a['token']}:{a['score']:.2f}" for a in s["alternatives"])
                lines.append(
                    f"- ex={s['example_idx']} pos={s['token_pos']} ctx={s['context']} | "
                    f"y*={s['y_star']} (q0={s['q0']:.3f}) vs [{alts_str}]"
                )
        lines.append("")
    return "\n".join(lines)


def _parse_float_csv(raw: str, *, flag_name: str) -> list[float]:
    vals = [float(x.strip()) for x in raw.split(",") if x.strip()]
    if not vals:
        raise ValueError(f"{flag_name} must specify at least one float value.")
    return vals


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Sweep (tau_y, alpha_y) gating grids and inspect transition-band tokens on CPU."
    )
    parser.add_argument("--cache_paths", nargs="+", required=True)
    parser.add_argument("--set_source", type=str, default="fs_blind", choices=list(VALID_SET_SOURCES))
    parser.add_argument("--tau_abs", type=float, default=0.05)
    parser.add_argument("--tau_rel", type=float, default=0.25)
    parser.add_argument("--k_max", type=int, default=8)
    parser.add_argument(
        "--tau_y_grid",
        type=str,
        default=",".join(str(x) for x in DEFAULT_TAU_Y_GRID),
    )
    parser.add_argument(
        "--alpha_y_grid",
        type=str,
        default=",".join(str(x) for x in DEFAULT_ALPHA_Y_GRID),
    )
    parser.add_argument("--max_examples", type=int, default=0, help="0 = use all cached examples.")
    parser.add_argument("--inspect_band", type=int, default=15, help="Transition-band samples per model.")
    parser.add_argument("--band_low", type=float, default=0.02)
    parser.add_argument("--band_high", type=float, default=0.10)
    parser.add_argument("--band_min_alt", type=float, default=0.30)
    parser.add_argument("--markdown_out", type=str, default=None)
    parser.add_argument("--json_out", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    tau_y_values = _parse_float_csv(args.tau_y_grid, flag_name="--tau_y_grid")
    alpha_y_values = _parse_float_csv(args.alpha_y_grid, flag_name="--alpha_y_grid")
    if float(args.band_low) > float(args.band_high):
        raise ValueError(f"--band_low ({args.band_low}) must be <= --band_high ({args.band_high}).")

    model_results: list[dict[str, Any]] = []
    for raw_path in args.cache_paths:
        path = Path(raw_path)
        print(f"[calibrate] Loading {path} ...", flush=True)
        payload = torch.load(path, map_location="cpu", weights_only=False)
        records = payload["records"]
        meta = payload.get("metadata", {})
        if args.max_examples > 0:
            records = records[: args.max_examples]

        model_id = meta.get("model_id")
        tokenizer: Any | None = None
        if model_id:
            try:
                from transformers import AutoTokenizer

                tokenizer = AutoTokenizer.from_pretrained(model_id)
            except Exception as exc:
                print(
                    f"[calibrate] WARNING: Could not load tokenizer for {model_id!r} ({exc}); "
                    f"falling back to raw token IDs / cache eos_token_id.",
                    file=sys.stderr,
                    flush=True,
                )

        forced_ids = _resolve_force_singleton_ids(meta, tokenizer=tokenizer)
        grid_rows = sweep_gate_grid(
            records,
            set_source=args.set_source,
            tau_abs=args.tau_abs,
            tau_rel=args.tau_rel,
            k_max=args.k_max,
            tau_y_values=tau_y_values,
            alpha_y_values=alpha_y_values,
            force_singleton_ids=forced_ids,
        )
        band_samples = collect_transition_band_samples(
            records,
            tokenizer=tokenizer,
            set_source=args.set_source,
            tau_abs=args.tau_abs,
            tau_rel=args.tau_rel,
            k_max=args.k_max,
            band_low=args.band_low,
            band_high=args.band_high,
            band_min_alt=args.band_min_alt,
            force_singleton_ids=forced_ids,
            max_samples=args.inspect_band,
        )
        label = Path(str(model_id)).name if model_id else path.stem
        model_results.append(
            {
                "label": label,
                "model_id": model_id,
                "cache_path": str(path),
                "set_source": args.set_source,
                "n_examples": len(records),
                "force_singleton_ids": forced_ids,
                "band_low": args.band_low,
                "band_high": args.band_high,
                "band_min_alt": args.band_min_alt,
                "grid": grid_rows,
                "transition_band_samples": band_samples,
            }
        )
        del records, payload

    md = format_calibration_markdown(model_results)
    print(md, flush=True)
    if args.markdown_out:
        _atomic_write_text(Path(args.markdown_out), md)
    if args.json_out:
        _atomic_write_text(Path(args.json_out), json.dumps(model_results, indent=2))


if __name__ == "__main__":
    main()
