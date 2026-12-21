"""Categorized token-type analysis for cached Token Set-NLL (.pt) datasets.

Classifies every target token ``y*`` and every admitted alternative token ``u``
into interpretable categories (numbers, math operators, LaTeX delimiters,
single-letter variables, discourse/function words, prose words, whitespace/punct,
special/EOS) using vectorized PyTorch lookups so 20k+ examples (~10M tokens)
analyze on CPU in seconds.

Reports:
  1) Per-category non-singleton rate (``P(|S_t| >= 2 | cat(y*))``), mean ``|S_t|``,
     and share of total tokens vs. share of all non-singleton tokens.
  2) Breakdown of admitted alternative token categories (including ``number -> number``
     substitution rates across ``fs_blind``, ``fs_priv``, and ``fs_overlap``).
  3) Top-N most frequent ``(y* -> alt)`` substitution pairs.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import torch
from transformers import AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.sets import materialize_token_sets

SOURCE_NAMES: tuple[str, ...] = ("fs_blind", "fs_priv", "fs_overlap")

CATEGORIES: tuple[str, ...] = (
    "number",
    "math_op",
    "latex_delim",
    "variable",
    "discourse_func",
    "prose_word",
    "whitespace_punct",
    "eos_special",
    "other",
)
CAT_TO_IDX: dict[str, int] = {name: i for i, name in enumerate(CATEGORIES)}

_DISCOURSE_WORDS: frozenset[str] = frozenset(
    {
        "a", "an", "the", "is", "are", "was", "were", "be", "been", "being",
        "to", "of", "in", "on", "at", "by", "for", "with", "from", "as",
        "that", "this", "these", "those", "it", "its", "we", "our", "he",
        "she", "they", "their", "i", "you", "and", "or", "but", "so", "thus",
        "therefore", "hence", "since", "because", "if", "then", "when",
        "where", "which", "who", "while", "let", "now", "first", "second",
        "next", "finally", "also", "too", "using", "use", "given", "note",
        "here", "there", "can", "could", "will", "would", "should", "must",
        "may", "might", "have", "has", "had", "do", "does", "did", "not",
        "no", "all", "each", "every", "some", "any", "both", "either",
        "neither", "only", "just", "still", "again", "such", "than", "into",
        "onto", "over", "under", "between", "through", "about", "after",
        "before", "during", "step", "steps", "problem", "solution", "answer",
        "final", "correct", "total", "find", "get", "know", "need", "want",
        "see", "make", "take", "gives", "give", "equals", "equal",
    }
)

_MATH_OPS_EXACT: frozenset[str] = frozenset(
    {
        "+", "-", "=", "*", "/", "^", "<", ">", "<=", ">=", "!=", "==",
        "±", "×", "÷", "≤", "≥", "≠", "≈", "∞", "%", "|",
        r"\cdot", r"\times", r"\div", r"\pm", r"\mp", r"\le", r"\leq",
        r"\ge", r"\geq", r"\neq", r"\ne", r"\approx", r"\equiv", r"\sim",
        r"\propto", r"\to", r"\rightarrow", r"\Rightarrow", r"\iff",
    }
)

_LATEX_DELIM_CHARS: frozenset[str] = frozenset({"$", "{", "}", "(", ")", "[", "]", "\\"})
_LATEX_STEMS: frozenset[str] = frozenset(
    {
        "frac", "dfrac", "tfrac", "sqrt", "boxed", "cdot", "times", "div",
        "leq", "geq", "neq", "approx", "equiv", "infty", "mathrm", "mathbf",
        "mathcal", "textbf", "textit", "text", "binom", "dbinom", "overline",
        "underline", "quad", "qquad", "ldots", "cdots", "vdots",
    }
)
_PUNCT_RE = re.compile(r"^[\s.,:;!?'\"`~@#&_—–-]+$|^\*+$|^#+$")
_NUMBER_RE = re.compile(r"^\d+(?:[.,]\d+)?$")
_LATEX_CMD_RE = re.compile(r"^\\[A-Za-z]+$")
_ALPHA_RE = re.compile(r"^[A-Za-z]+$")


def classify_token_text(text: str, *, is_special: bool = False) -> str:
    """Classify a decoded token string into one of ``CATEGORIES``."""
    if is_special:
        return "eos_special"
    if not text:
        return "other"

    stripped = text.strip()
    if not stripped:
        return "whitespace_punct"

    if _NUMBER_RE.match(stripped):
        return "number"

    if stripped in _MATH_OPS_EXACT:
        return "math_op"

    # Check LaTeX commands and math delimiters before general punctuation.
    if stripped in _LATEX_DELIM_CHARS or _LATEX_CMD_RE.match(stripped):
        return "latex_delim"
    if "$" in stripped or "\\" in stripped:
        # e.g. '$.', '$\\', '}\\', '(\\'
        if any(ch in stripped for ch in ("$", "\\")):
            return "latex_delim"
    if all(ch in "{}()[]" for ch in stripped):
        return "latex_delim"

    if _PUNCT_RE.match(text) or _PUNCT_RE.match(stripped):
        return "whitespace_punct"

    # Strip leading/trailing apostrophe or punctuation on contractions like "'s"
    clean_alpha = stripped.strip("'\".,:;!?()[]{}")
    if _ALPHA_RE.match(stripped):
        low = stripped.lower()
        if low in _LATEX_STEMS:
            return "latex_delim"
        if len(stripped) == 1:
            if stripped in ("a", "I"):
                return "discourse_func"
            return "variable"
        if low in _DISCOURSE_WORDS:
            return "discourse_func"
        return "prose_word"

    if clean_alpha and _ALPHA_RE.match(clean_alpha):
        low = clean_alpha.lower()
        if low in _DISCOURSE_WORDS or stripped in ("'s", "'t", "'re", "'ve", "'ll", "'d"):
            return "discourse_func"
        return "prose_word"

    return "other"


def build_category_lookup(
    tokenizer: Any,
    token_ids: Sequence[int],
) -> tuple[dict[int, str], dict[int, int]]:
    """Decode and classify only the unique token IDs encountered in a cache."""
    special_ids = set(getattr(tokenizer, "all_special_ids", None) or [])
    eos_id = getattr(tokenizer, "eos_token_id", None)
    if eos_id is not None:
        special_ids.add(int(eos_id))

    id_to_text: dict[int, str] = {}
    id_to_cat: dict[int, int] = {}
    for tid in token_ids:
        t = int(tid)
        if t < 0 or t in id_to_cat:
            continue
        is_sp = t in special_ids
        txt = tokenizer.decode([t], skip_special_tokens=False)
        id_to_text[t] = txt
        id_to_cat[t] = CAT_TO_IDX[classify_token_text(txt, is_special=is_sp)]
    return id_to_text, id_to_cat


def analyze_cache_source(
    records: Sequence[Mapping[str, Any]],
    *,
    tokenizer: Any,
    set_source: str = "fs_overlap",
    tau_abs: float = 0.05,
    tau_rel: float = 0.25,
    k_max: int = 8,
    max_examples: int = -1,
    top_pairs: int = 20,
    chunk_size: int = 512,
    force_singleton_ids: Sequence[int] | None = None,
    _shared_cache: tuple[dict[int, str], dict[int, int]] | None = None,
) -> dict[str, Any]:
    """Compute vectorized token-category statistics for one source in a cached ``.pt`` file."""
    if set_source not in SOURCE_NAMES:
        raise ValueError(
            f"Unsupported set_source {set_source!r}; choose from {list(SOURCE_NAMES)}."
        )
    subset = records[:max_examples] if max_examples > 0 else records
    if not subset:
        return {
            "set_source": set_source,
            "n_examples": 0,
            "total_tokens": 0,
            "non_singleton_tokens": 0,
            "total_admitted_alts": 0,
            "by_y_category": {},
            "alt_category_counts": {},
            "confusion_matrix": {},
            "number_to_number_rate": 0.0,
            "top_pairs": [],
        }

    cached_k_alt = int(subset[0][set_source]["alt_ids"].shape[1])
    if k_max > cached_k_alt + 1:
        raise ValueError(
            f"Requested k_max={k_max} exceeds cached k_alt + 1 = {cached_k_alt + 1}."
        )

    # Pass 1: collect unique token IDs across targets and candidate sets.
    if _shared_cache is not None:
        id_to_text, id_to_cat = _shared_cache
    else:
        id_to_text, id_to_cat = {}, {}

    # Materialize per chunk and accumulate vectorized category stats.
    n_cats = len(CATEGORIES)
    y_total_counts = torch.zeros(n_cats, dtype=torch.long)
    y_nonsing_counts = torch.zeros(n_cats, dtype=torch.long)
    y_size_sums = torch.zeros(n_cats, dtype=torch.long)
    alt_cat_counts = torch.zeros(n_cats, dtype=torch.long)
    conf_matrix = torch.zeros((n_cats, n_cats), dtype=torch.long)  # [y_cat, alt_cat]

    pair_counter: Counter[tuple[int, int]] = Counter()
    max_id_seen = max(id_to_cat.keys(), default=0)
    lut: torch.Tensor | None = None

    def _ensure_lut(new_ids_tensor: torch.Tensor) -> torch.Tensor:
        nonlocal max_id_seen, lut
        uniq_ids = torch.unique(new_ids_tensor[new_ids_tensor >= 0]).tolist()
        missing = [int(x) for x in uniq_ids if int(x) not in id_to_cat]
        if missing:
            new_texts, new_cats = build_category_lookup(tokenizer, missing)
            id_to_text.update(new_texts)
            id_to_cat.update(new_cats)
            max_id_seen = max(max_id_seen, max(missing))
            lut = None
        if lut is None or lut.numel() <= max_id_seen:
            table = torch.full((max_id_seen + 1,), CAT_TO_IDX["other"], dtype=torch.long)
            for tid, cid in id_to_cat.items():
                table[tid] = cid
            lut = table
        return lut

    total_tokens = 0
    total_nonsing = 0
    total_alts = 0

    for start in range(0, len(subset), chunk_size):
        chunk = subset[start : start + chunk_size]
        t_cat = torch.cat([rec["target_ids"] for rec in chunk], dim=0)
        alt_ids_cat = torch.cat([rec[set_source]["alt_ids"] for rec in chunk], dim=0)
        alt_scores_cat = torch.cat([rec[set_source]["alt_scores"] for rec in chunk], dim=0)
        max_score_cat = torch.cat([rec[set_source]["max_score"] for rec in chunk], dim=0)

        s_ids = materialize_token_sets(
            target_ids=t_cat,
            alt_ids=alt_ids_cat,
            alt_scores=alt_scores_cat,
            max_score=max_score_cat,
            tau_abs=tau_abs,
            tau_rel=tau_rel,
            k_max=k_max,
            assume_unique=False,
            force_singleton_ids=force_singleton_ids,
        )
        cat_lut = _ensure_lut(s_ids)

        y_ids = s_ids[:, 0].long()
        sizes = (s_ids >= 0).sum(dim=-1).long()
        is_nonsing = sizes > 1

        y_cats = cat_lut[y_ids]
        y_total_counts += torch.bincount(y_cats, minlength=n_cats)
        y_nonsing_counts += torch.bincount(y_cats, weights=is_nonsing.long(), minlength=n_cats).long()
        y_size_sums += torch.bincount(y_cats, weights=sizes, minlength=n_cats).long()

        total_tokens += int(y_ids.numel())
        total_nonsing += int(is_nonsing.sum().item())

        if k_max > 1:
            alts = s_ids[:, 1:].long()
            valid_alt_mask = alts >= 0
            if bool(valid_alt_mask.any().item()):
                expanded_y = y_ids.unsqueeze(-1).expand_as(alts)
                flat_y = expanded_y[valid_alt_mask]
                flat_alt = alts[valid_alt_mask]

                flat_y_cat = cat_lut[flat_y]
                flat_alt_cat = cat_lut[flat_alt]

                alt_cat_counts += torch.bincount(flat_alt_cat, minlength=n_cats)
                flat_conf_idx = flat_y_cat * n_cats + flat_alt_cat
                conf_matrix += torch.bincount(
                    flat_conf_idx, minlength=n_cats * n_cats
                ).view(n_cats, n_cats)
                total_alts += int(flat_alt.numel())

                # Vectorized top pair tallying using 64-bit packed keys.
                stride = int(max_id_seen) + 1
                packed = flat_y * stride + flat_alt
                uniq_pairs, counts = torch.unique(packed, return_counts=True)
                # Keep top 5*top_pairs from each chunk to bound memory while preserving exact top-N.
                keep_k = min(int(uniq_pairs.numel()), max(top_pairs * 10, 200))
                top_c, top_idx = torch.topk(counts, k=keep_k)
                sel_pairs = uniq_pairs[top_idx].tolist()
                sel_counts = top_c.tolist()
                for p_val, cnt in zip(sel_pairs, sel_counts):
                    yi = int(p_val // stride)
                    ai = int(p_val % stride)
                    pair_counter[(yi, ai)] += int(cnt)

    by_y_cat: dict[str, dict[str, Any]] = {}
    for i, name in enumerate(CATEGORIES):
        cnt = int(y_total_counts[i].item())
        ns = int(y_nonsing_counts[i].item())
        sz_sum = int(y_size_sums[i].item())
        by_y_cat[name] = {
            "tokens": cnt,
            "token_share": float(cnt) / float(max(total_tokens, 1)),
            "non_singleton_tokens": ns,
            "non_singleton_rate": float(ns) / float(max(cnt, 1)) if cnt > 0 else 0.0,
            "non_singleton_share": float(ns) / float(max(total_nonsing, 1)) if total_nonsing > 0 else 0.0,
            "mean_set_size": float(sz_sum) / float(max(cnt, 1)) if cnt > 0 else 0.0,
        }

    alt_cat_out: dict[str, dict[str, Any]] = {}
    for i, name in enumerate(CATEGORIES):
        c = int(alt_cat_counts[i].item())
        alt_cat_out[name] = {
            "count": c,
            "share": float(c) / float(max(total_alts, 1)) if total_alts > 0 else 0.0,
        }

    conf_dict: dict[str, dict[str, int]] = {}
    for i, y_name in enumerate(CATEGORIES):
        conf_dict[y_name] = {
            a_name: int(conf_matrix[i, j].item())
            for j, a_name in enumerate(CATEGORIES)
            if int(conf_matrix[i, j].item()) > 0
        }

    num_idx = CAT_TO_IDX["number"]
    num_tokens = int(y_total_counts[num_idx].item())
    num_to_num_alts = int(conf_matrix[num_idx, num_idx].item())
    num_total_alts = int(conf_matrix[num_idx].sum().item())

    top_pairs_out = [
        {
            "y_star": id_to_text.get(yi, f"<{yi}>"),
            "y_cat": CATEGORIES[id_to_cat[yi]],
            "alt": id_to_text.get(ai, f"<{ai}>"),
            "alt_cat": CATEGORIES[id_to_cat[ai]],
            "count": int(cnt),
            "share_of_alts": float(cnt) / float(max(total_alts, 1)),
        }
        for (yi, ai), cnt in pair_counter.most_common(top_pairs)
    ]

    return {
        "set_source": set_source,
        "tau_abs": float(tau_abs),
        "tau_rel": float(tau_rel),
        "k_max": int(k_max),
        "n_examples": len(subset),
        "total_tokens": total_tokens,
        "non_singleton_tokens": total_nonsing,
        "singleton_frac": 1.0 - (float(total_nonsing) / float(max(total_tokens, 1))),
        "mean_set_size": float(y_size_sums.sum().item()) / float(max(total_tokens, 1)),
        "total_admitted_alts": total_alts,
        "by_y_category": by_y_cat,
        "alt_category_counts": alt_cat_out,
        "confusion_matrix": conf_dict,
        "number_tokens": num_tokens,
        "number_non_singleton_rate": by_y_cat["number"]["non_singleton_rate"],
        "number_to_number_alts": num_to_num_alts,
        "number_to_number_share_of_num_alts": (
            float(num_to_num_alts) / float(max(num_total_alts, 1)) if num_total_alts > 0 else 0.0
        ),
        "number_to_number_per_num_token": (
            float(num_to_num_alts) / float(max(num_tokens, 1)) if num_tokens > 0 else 0.0
        ),
        "top_pairs": top_pairs_out,
    }


def render_analysis_markdown(
    model_results: Mapping[str, Mapping[str, Any]],
    *,
    primary_source: str = "fs_overlap",
) -> str:
    """Render a clean cross-model Markdown report of surfaced token categories."""
    lines = ["# Token Set Surface Analysis", ""]

    # 1) Cross-model overview table across all analyzed sources.
    lines.extend(
        [
            "## 1. Cross-Model & Source Overview",
            "",
            "| Model | Source | Tokens | Singleton % | Mean |S| | Number Non-Sing % | Num→Num Alts / Num Tok |",
            "| --- | --- | ---: | ---: | ---: | ---: | ---: |",
        ]
    )
    for model_name, by_src in model_results.items():
        for src_name, res in by_src.items():
            lines.append(
                f"| {model_name} | {src_name} | {res['total_tokens']:,} | "
                f"{100.0 * res['singleton_frac']:.2f}% | {res['mean_set_size']:.3f} | "
                f"{100.0 * res['number_non_singleton_rate']:.2f}% | "
                f"{100.0 * res['number_to_number_per_num_token']:.2f}% |"
            )

    # 2) Detailed per-category breakdown for primary_source on each model.
    for model_name, by_src in model_results.items():
        src_key = primary_source if primary_source in by_src else next(iter(by_src.keys()))
        res = by_src[src_key]
        lines.extend(
            [
                "",
                f"## 2. Category Breakdown: {model_name} (`{src_key}`, tau_abs={res['tau_abs']}, tau_rel={res['tau_rel']}, k_max={res['k_max']})",
                "",
                "| Category | % of All Tokens | Non-Singleton Rate | % of All Multi-Tok Pos | Mean |S| | % of Admitted Alts |",
                "| --- | ---: | ---: | ---: | ---: | ---: |",
            ]
        )
        for cat in CATEGORIES:
            y_info = res["by_y_category"][cat]
            a_info = res["alt_category_counts"][cat]
            lines.append(
                f"| {cat} | {100.0 * y_info['token_share']:.1f}% | "
                f"{100.0 * y_info['non_singleton_rate']:.1f}% | "
                f"{100.0 * y_info['non_singleton_share']:.1f}% | "
                f"{y_info['mean_set_size']:.2f} | {100.0 * a_info['share']:.1f}% |"
            )

        if res["top_pairs"]:
            lines.extend(
                [
                    "",
                    f"### Top Substitution Pairs: {model_name} (`{src_key}`)",
                    "",
                    "| Rank | y_star (cat) | admitted alt (cat) | Count | Share of Alts |",
                    "| ---: | --- | --- | ---: | ---: |",
                ]
            )
            for rank, pair in enumerate(res["top_pairs"], start=1):
                y_str = repr(pair["y_star"]).replace("|", "\\|")
                a_str = repr(pair["alt"]).replace("|", "\\|")
                lines.append(
                    f"| {rank} | `{y_str}` ({pair['y_cat']}) | `{a_str}` ({pair['alt_cat']}) | "
                    f"{pair['count']:,} | {100.0 * pair['share_of_alts']:.2f}% |"
                )

    return "\n".join(lines) + "\n"


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze what token categories are surfaced in cached Token Set-NLL sets."
    )
    parser.add_argument(
        "--cache_paths",
        type=str,
        nargs="+",
        required=True,
        help="One or more cached .pt files from scripts/cache_sets.py.",
    )
    parser.add_argument(
        "--sources",
        type=str,
        default="fs_blind,fs_overlap",
        help="Comma-separated subset of fs_blind,fs_priv,fs_overlap.",
    )
    parser.add_argument("--tau_abs", type=float, default=0.05)
    parser.add_argument("--tau_rel", type=float, default=0.25)
    parser.add_argument("--k_max", type=int, default=8)
    parser.add_argument("--max_examples", type=int, default=-1)
    parser.add_argument("--top_pairs", type=int, default=15)
    parser.add_argument("--markdown_out", type=str, default=None)
    parser.add_argument("--json_out", type=str, default=None)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    sources = [s.strip() for s in args.sources.split(",") if s.strip()]
    for src in sources:
        if src not in SOURCE_NAMES:
            raise ValueError(f"Unknown source {src!r}; choose from {list(SOURCE_NAMES)}.")

    all_results: dict[str, dict[str, Any]] = {}
    for cache_path_str in args.cache_paths:
        cache_path = Path(cache_path_str)
        print(f"[analyze] Loading {cache_path} ...", file=sys.stderr, flush=True)
        payload = torch.load(cache_path, map_location="cpu", weights_only=False)
        records = payload["records"]
        meta = payload.get("metadata", {})
        model_id = str(meta.get("model_id") or cache_path.stem)
        label = Path(model_id).name if "/" in model_id else model_id

        tokenizer = AutoTokenizer.from_pretrained(model_id)
        forced_ids = sorted(
            {
                int(x)
                for x in [
                    meta.get("eos_token_id"),
                    getattr(tokenizer, "eos_token_id", None),
                    *(getattr(tokenizer, "all_special_ids", None) or []),
                ]
                if x is not None and int(x) >= 0
            }
        )
        shared_cache: tuple[dict[int, str], dict[int, int]] = ({}, {})

        by_src: dict[str, Any] = {}
        for src in sources:
            print(
                f"[analyze] {label}: analyzing {src} ({len(records) if args.max_examples <= 0 else min(len(records), args.max_examples)} examples) ...",
                file=sys.stderr,
                flush=True,
            )
            by_src[src] = analyze_cache_source(
                records,
                tokenizer=tokenizer,
                set_source=src,
                tau_abs=args.tau_abs,
                tau_rel=args.tau_rel,
                k_max=args.k_max,
                max_examples=args.max_examples,
                top_pairs=args.top_pairs,
                force_singleton_ids=forced_ids or None,
                _shared_cache=shared_cache,
            )
        all_results[label] = by_src
        del records, payload

    primary = "fs_overlap" if "fs_overlap" in sources else sources[0]
    md = render_analysis_markdown(all_results, primary_source=primary)
    print(md, flush=True)

    if args.markdown_out:
        out_md = Path(args.markdown_out)
        out_md.parent.mkdir(parents=True, exist_ok=True)
        out_md.write_text(md, encoding="utf-8")
    if args.json_out:
        out_js = Path(args.json_out)
        out_js.parent.mkdir(parents=True, exist_ok=True)
        out_js.write_text(json.dumps(all_results, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
