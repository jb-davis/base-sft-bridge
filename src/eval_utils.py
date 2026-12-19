"""Evaluation, answer extraction, and grading utilities for math & MMLU-Pro."""

from __future__ import annotations

import os
import re
from typing import Any, Mapping, Sequence

from math_verify import parse as mv_parse
from math_verify import verify as mv_verify

from src.data import _is_escaped, extract_last_boxed

MMLU_CHOICE_LETTERS = "ABCDEFGHIJ"

_THIN_SPACE_THOUSANDS_RE = re.compile(r"(?<=\d)\\,(?=\d{3}\b)")

_STRICT_MMLU_CHOICE_RE = re.compile(
    r"^\s*(?:(?:option|choice|answer)(?:\s*[:\-]\s*|\s+))?(?:\(\s*([A-Ja-j])\s*\)|([A-Ja-j])\s*\)?)\.?\s*$",
    flags=re.IGNORECASE,
)
_LEADING_MMLU_CHOICE_RE = re.compile(
    r"^\s*(?:"
    r"(?i:option|choice|answer)(?:\s*[:\-]\s*|\s+)(?:\(\s*([A-J])\s*\)|([A-J])(?:\s*\)|:(?=\s)))"
    r"|(?:\(\s*([A-J])\s*\)|([A-J])\s*\))"
    r")(?P<tail>.*)$"
)
_LEADING_TAIL_VALID_BOUNDARY_RE = re.compile(r"^(?:[\s\.:\\]|$)")
_LEADING_TAIL_REJECT_MATH_OR_COMPOUND_RE = re.compile(
    r"^\s*(?:"
    r"(?:(?:and|or)\b|[,;])\s*(?:(?:option|choice)\s+)?\(?\s*[A-J]\s*\)?"
    r"|\(\s*[A-J]\s*\)"
    r"|[=*/^_<>|&;]"
    r"|[+\-](?:\s+\d|\s*(?:\(|[A-Za-z\\]))"
    r"|\\(?:times|cdot|cap|cup|subset|subseteq|supset|supseteq|in|notin|equiv|neq|le|ge|leq|geq|to|iff|implies|land|lor|wedge|vee|oplus|otimes|pm|mp|div|approx|sim|simeq|cong|propto|rightarrow|leftarrow|leftrightarrow|Rightarrow|Leftarrow|Leftrightarrow|circ|setminus|parallel|perp)\b"
    r")",
    flags=re.IGNORECASE,
)
_LATEX_TEXT_WRAPPERS: frozenset[str] = frozenset(
    {
        "text",
        "textbf",
        "textit",
        "textrm",
        "textsf",
        "texttt",
        "textup",
        "textnormal",
        "mathrm",
        "mathbf",
        "mathit",
        "mathsf",
        "mathtt",
        "operatorname",
        "mbox",
        "hbox",
        "emph",
        "underline",
        "boldsymbol",
        "bm",
        "bf",
        "rm",
        "it",
        "sf",
        "tt",
    }
)
_LATEX_DELIM_SIZE_RE = re.compile(
    r"(?<!\\)((?:\\\\)*)\\(?:left|right|[Bb]igg?[lr]?)\s*([()])"
)
_LATEX_SPACING_RE = re.compile(
    r"(?<!\\)((?:\\\\)*)(?:\\[,;:! ]|\\(?:quad|qquad|enspace|thinspace)\b)"
)
_LATEX_FONT_SWITCH_RE = re.compile(
    r"(?<!\\)((?:\\\\)*)\\(?:bf|rm|it|sf|tt|sc|sl|normalfont|bfseries|rmfamily|displaystyle|textstyle)\b(?!\s*\{)"
)
_LATEX_GROUP_FONT_SWITCH_RE = re.compile(
    r"\{\s*\\(?:bf|rm|it|sf|tt|sc|sl|normalfont|bfseries|rmfamily|displaystyle|textstyle)\b(?!\s*\{)\s*"
)
_LATEX_INLINE_MATH_CHOICE_RE = re.compile(
    r"(?<!\\)((?:\\\\)*)\$([^$\\]+)\$"
)
_LATEX_CMD_START_RE = re.compile(r"\\([A-Za-z]+)\*?\s*\{")
_EXPLICIT_MMLU_PATTERNS = (
    re.compile(
        r"(?:the\s+(?:correct\s+)?answer\s+is|final\s+answer\s*(?:is|:)|answer\s*:|correct\s+option\s*(?:is|:)|correct\s+choice\s*(?:is|:))\s*\(?([A-Ja-j])\)?(?:\b|[.\)\s]|$)",
        flags=re.IGNORECASE,
    ),
    re.compile(
        r"(?:option|choice)\s*\(?([A-J])\)?(?:\b|[.\)\s]|$)",
    ),
)
_STANDALONE_MMLU_LETTER_RE = re.compile(r"\b([A-J])\b")


def sanitize_math_string(text: str) -> str:
    """Strip LaTeX thin-space thousands separators so ``1\\,000`` parses as ``1000``."""
    return _THIN_SPACE_THOUSANDS_RE.sub("", text)


def _math_verify_timeouts() -> tuple[int | None, int | None]:
    """Use POSIX signal timeouts on Linux/macOS and disable signal timeouts on Windows."""
    if os.name == "posix":
        return 5, 5
    return None, None


def _is_math_delimited(expr: str) -> bool:
    s = expr.strip()
    return (
        (s.startswith("$") and s.endswith("$") and len(s) >= 2)
        or (s.startswith(r"\(") and s.endswith(r"\)"))
        or (s.startswith(r"\[") and s.endswith(r"\]"))
    )


def _parse_math_expression(text: str, *, is_extracted_expr: bool = True) -> list[Any]:
    """Parse a math string with ``math_verify.parse`` after thin-space sanitization."""
    cleaned = sanitize_math_string(text).strip()
    if not cleaned:
        return []

    parsing_timeout, _ = _math_verify_timeouts()
    if is_extracted_expr:
        unboxed = extract_last_boxed(cleaned)
        expr = unboxed if unboxed is not None else cleaned
        candidates = [expr if _is_math_delimited(expr) else f"${expr}$", expr]
        for cand in candidates:
            parsed = mv_parse(cand, parsing_timeout=parsing_timeout)
            if parsed:
                return list(parsed)
        return []

    return list(mv_parse(cleaned, parsing_timeout=parsing_timeout))


def verify_math_answer(
    prediction: str | None,
    gold: str,
    *,
    is_extracted_expr: bool = True,
    gold_parsed: Sequence[Any] | None = None,
) -> bool:
    """Verify mathematical equivalence between ``prediction`` and ``gold`` via ``math_verify``."""
    if not prediction or not prediction.strip():
        return False
    if gold_parsed is None:
        if not gold or not gold.strip():
            return False
        gold_parsed = _parse_math_expression(gold, is_extracted_expr=True)
    if not gold_parsed:
        return False

    pred_parsed = _parse_math_expression(prediction, is_extracted_expr=is_extracted_expr)
    if not pred_parsed:
        return False

    _, verify_timeout = _math_verify_timeouts()
    return bool(mv_verify(list(gold_parsed), pred_parsed, timeout_seconds=verify_timeout))


def grade_math_response(
    response: str,
    gold: str,
    num_gen_tokens: int | None = None,
    *,
    gold_parsed: Sequence[Any] | None = None,
    strict_cache: dict[str, bool] | None = None,
    lenient_cache: dict[str, bool] | None = None,
) -> dict[str, Any]:
    """Grade a math response using ``extract_last_boxed`` + ``math_verify``.

    - ``strict_correct`` / ``acc``: valid ``\\boxed{...}`` verified equivalent to ``gold``.
    - ``lenient_correct``: ``strict_correct`` if boxed, else fallback ``math_verify.parse``
      expression/number extraction over the full response.
    - ``boxed_valid``: whether a non-empty balanced ``\\boxed{...}`` / ``\\fbox{...}`` was found.

    Optional ``gold_parsed``, ``strict_cache``, and ``lenient_cache`` allow per-item
    memoization across multi-sample evaluations so repeated answers are parsed/verified once.
    """
    boxed_pred = extract_last_boxed(response)
    boxed_valid = boxed_pred is not None
    if boxed_valid:
        assert boxed_pred is not None
        if strict_cache is not None and boxed_pred in strict_cache:
            strict_correct = strict_cache[boxed_pred]
        else:
            strict_correct = verify_math_answer(
                boxed_pred,
                gold,
                is_extracted_expr=True,
                gold_parsed=gold_parsed,
            )
            if strict_cache is not None:
                strict_cache[boxed_pred] = strict_correct
    else:
        strict_correct = False

    if boxed_pred is not None:
        lenient_pred: str | None = boxed_pred
        lenient_correct = strict_correct
    else:
        lenient_pred = response.strip() or None
        if lenient_pred is None:
            lenient_correct = False
        elif lenient_cache is not None and lenient_pred in lenient_cache:
            lenient_correct = lenient_cache[lenient_pred]
        else:
            lenient_correct = verify_math_answer(
                lenient_pred,
                gold,
                is_extracted_expr=False,
                gold_parsed=gold_parsed,
            )
            if lenient_cache is not None:
                lenient_cache[lenient_pred] = lenient_correct

    return {
        "boxed_valid": boxed_valid,
        "strict_correct": strict_correct,
        "acc": strict_correct,
        "lenient_correct": lenient_correct,
        "strict_pred": boxed_pred,
        "lenient_pred": lenient_pred,
        "num_gen_tokens": num_gen_tokens,
    }


def grade_math_samples_for_item(
    samples: Sequence[tuple[str, int | None]],
    gold: str,
) -> list[dict[str, Any]]:
    """Grade all ``(response, num_gen_tokens)`` samples for one problem with per-item memoization."""
    gold_parsed = _parse_math_expression(gold, is_extracted_expr=True) if gold and gold.strip() else []
    strict_cache: dict[str, bool] = {}
    lenient_cache: dict[str, bool] = {}
    graded_list: list[dict[str, Any]] = []
    for resp_text, n_tok in samples:
        graded = grade_math_response(
            resp_text,
            gold,
            num_gen_tokens=n_tok,
            gold_parsed=gold_parsed,
            strict_cache=strict_cache,
            lenient_cache=lenient_cache,
        )
        graded["response"] = resp_text
        graded_list.append(graded)
    return graded_list


def format_mmlu_pro_question(question: str, options: Sequence[str]) -> str:
    """Format an MMLU-Pro question with lettered options ``A) ...`` through ``J) ...``."""
    if len(options) > len(MMLU_CHOICE_LETTERS):
        raise ValueError(
            f"Expected at most {len(MMLU_CHOICE_LETTERS)} options, got {len(options)}."
        )
    lines = [question.strip(), "", "Options:"]
    for idx, opt in enumerate(options):
        letter = MMLU_CHOICE_LETTERS[idx]
        lines.append(f"{letter}) {str(opt).strip()}")
    lines.append("")
    lines.append("Put your final answer letter (A-J) within \\boxed{}.")
    return "\n".join(lines)


def _build_matching_brace_map(text: str) -> dict[int, int]:
    """Map each opening ``{`` index to its matching closing ``}`` in a single O(N) pass."""
    stack: list[int] = []
    pairs: dict[int, int] = {}
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            stack.append(i)
        elif ch == "}" and stack:
            pairs[stack.pop()] = i
        i += 1
    return pairs


def _strip_outer_math_delimiters(text: str) -> str:
    """Strip one layer of math delimiters only when they wrap the entire string."""
    s = text.strip()
    if len(s) >= 4 and s.startswith("$$") and s.endswith("$$") and not _is_escaped(s, len(s) - 2):
        inner = s[2:-2]
        has_inner_delim = False
        idx = 0
        while True:
            pos = inner.find("$$", idx)
            if pos == -1:
                break
            if not _is_escaped(inner, pos):
                has_inner_delim = True
                break
            idx = pos + 1
        if not has_inner_delim:
            return inner.strip()

    if len(s) >= 2 and s.startswith("$") and s.endswith("$") and not _is_escaped(s, len(s) - 1):
        inner = s[1:-1]
        has_inner_dollar = any(
            inner[i] == "$" and not _is_escaped(inner, i) for i in range(len(inner))
        )
        if not has_inner_dollar:
            return inner.strip()

    if len(s) >= 4 and s.startswith(r"\(") and s.endswith(r"\)") and not _is_escaped(s, len(s) - 2):
        inner = s[2:-2]
        if r"\)" not in inner:
            return inner.strip()

    if len(s) >= 4 and s.startswith(r"\[") and s.endswith(r"\]") and not _is_escaped(s, len(s) - 2):
        inner = s[2:-2]
        if r"\]" not in inner:
            return inner.strip()

    return s


def _strip_outer_markdown_wrappers(text: str) -> str:
    """Strip one layer of matching ``**...**``, ``__...__``, or `` `...` `` wrapping the whole string."""
    s = text.strip()
    for delim in ("**", "__", "`"):
        dlen = len(delim)
        if len(s) > 2 * dlen and s.startswith(delim) and s.endswith(delim):
            inner = s[dlen:-dlen]
            if delim not in inner:
                return inner.strip()
    return s


def _unwrap_font_switch_groups_once(text: str, pairs: Mapping[int, int]) -> str:
    """Unwrap balanced ``{\\bf ...}`` / ``{\\rm ...}`` groups in O(N) time."""
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        match = _LATEX_GROUP_FONT_SWITCH_RE.search(text, pos)
        if match is None:
            out.append(text[pos:])
            break
        brace_open = match.start()
        if _is_escaped(text, brace_open):
            out.append(text[pos : match.end()])
            pos = match.end()
            continue
        brace_close = pairs.get(brace_open)
        if brace_close is None:
            out.append(text[pos : match.end()])
            pos = match.end()
            continue
        out.append(text[pos:brace_open])
        out.append(text[match.end() : brace_close])
        pos = brace_close + 1
    return "".join(out)


def _unwrap_latex_commands_once(text: str, pairs: Mapping[int, int]) -> str:
    """Unwrap one pass of balanced ``\\text{...}`` / ``\\mathrm{...}`` wrappers in O(N) time."""
    out: list[str] = []
    pos = 0
    n = len(text)
    while pos < n:
        match = _LATEX_CMD_START_RE.search(text, pos)
        if match is None:
            out.append(text[pos:])
            break
        cmd_start = match.start()
        cmd_name = match.group(1)
        brace_open = match.end() - 1
        if _is_escaped(text, cmd_start) or cmd_name not in _LATEX_TEXT_WRAPPERS:
            out.append(text[pos : match.end()])
            pos = match.end()
            continue
        brace_close = pairs.get(brace_open)
        if brace_close is None:
            out.append(text[pos : match.end()])
            pos = match.end()
            continue
        out.append(text[pos:cmd_start])
        out.append(text[brace_open + 1 : brace_close])
        pos = brace_close + 1
    return "".join(out)


def _unwrap_latex_mmlu_text(
    text: str,
    *,
    max_passes: int = 16,
    strip_inline_math: bool = False,
) -> str:
    """Normalize LaTeX text/font/math wrappers around MMLU-Pro option letters.

    Examples:
        ``\\text{E}`` -> ``E``
        ``\\textbf{\\text{(B)}}`` -> ``(B)``
        ``\\text{G) } \\$4.10`` -> ``G) \\$4.10``
        ``\\text{C) Formal}`` -> ``C) Formal``
        ``{\\bf H}`` -> ``H``
    """
    s = " ".join(text.strip().split())
    for _ in range(max_passes):
        prev = s
        s = _strip_outer_math_delimiters(s)
        s = _strip_outer_markdown_wrappers(s)
        if strip_inline_math:
            s = _LATEX_INLINE_MATH_CHOICE_RE.sub(r"\1\2", s)
        s = _LATEX_DELIM_SIZE_RE.sub(r"\1\2", s)
        s = _LATEX_SPACING_RE.sub(r"\1 ", s)
        if "{" in s and "\\" in s:
            pairs = _build_matching_brace_map(s)
            s = _unwrap_font_switch_groups_once(s, pairs)
        s = _LATEX_FONT_SWITCH_RE.sub(r"\1 ", s)
        pairs = _build_matching_brace_map(s)
        s = _unwrap_latex_commands_once(s, pairs)
        s = s.strip()
        if s.startswith("{"):
            outer_pairs = _build_matching_brace_map(s)
            if outer_pairs.get(0) == len(s) - 1:
                s = s[1:-1].strip()
        s = " ".join(s.split())
        if s == prev:
            break
    return s


def _match_leading_mmlu_choice(text: str, valid_letters: set[str]) -> str | None:
    """Match a leading MMLU-Pro option label while rejecting math/compound expressions."""
    m_lead = _LEADING_MMLU_CHOICE_RE.match(text)
    if m_lead is None:
        return None
    tail = m_lead.group("tail")
    if not _LEADING_TAIL_VALID_BOUNDARY_RE.match(tail):
        return None
    if _LEADING_TAIL_REJECT_MATH_OR_COMPOUND_RE.match(tail):
        return None
    cand_raw = m_lead.group(1) or m_lead.group(2) or m_lead.group(3) or m_lead.group(4)
    if cand_raw is None:
        return None
    cand = cand_raw.upper()
    return cand if cand in valid_letters else None


def _validate_mmlu_num_options(num_options: int) -> int:
    if not _is_strict_int(num_options) or not (1 <= num_options <= len(MMLU_CHOICE_LETTERS)):
        raise ValueError(
            f"num_options must be an integer in [1, {len(MMLU_CHOICE_LETTERS)}], "
            f"got {num_options!r}."
        )
    return int(num_options)


def extract_mmlu_choice(
    text: str | None,
    num_options: int = len(MMLU_CHOICE_LETTERS),
    *,
    strict: bool = False,
) -> str | None:
    """Extract a multiple-choice option letter (``A``-``J``) from ``text``."""
    n_opts = _validate_mmlu_num_options(num_options)
    if not text or not text.strip():
        return None
    valid_letters = set(MMLU_CHOICE_LETTERS[:n_opts])
    cleaned = text.strip()

    boxed = extract_last_boxed(cleaned)
    if boxed is not None and boxed != cleaned:
        letter = extract_mmlu_choice(boxed, num_options=n_opts, strict=strict)
        if strict:
            return letter
        if letter is not None:
            return letter

    unwrapped = _unwrap_latex_mmlu_text(cleaned, strip_inline_math=strict)

    m_strict = _STRICT_MMLU_CHOICE_RE.match(unwrapped)
    if m_strict is not None:
        cand = (m_strict.group(1) or m_strict.group(2)).upper()
        if cand in valid_letters:
            return cand

    if strict:
        return _match_leading_mmlu_choice(unwrapped, valid_letters)

    for pattern in _EXPLICIT_MMLU_PATTERNS:
        matches = pattern.findall(unwrapped)
        for cand_raw in reversed(matches):
            cand = cand_raw.upper()
            if cand in valid_letters:
                return cand

    lead_cand = _match_leading_mmlu_choice(unwrapped, valid_letters)
    if lead_cand is not None:
        return lead_cand

    standalone = _STANDALONE_MMLU_LETTER_RE.findall(unwrapped)
    for cand in reversed(standalone):
        if cand in valid_letters:
            return cand

    return None


def grade_mmlu_pro_response(
    response: str,
    gold_letter: str,
    num_options: int = len(MMLU_CHOICE_LETTERS),
    num_gen_tokens: int | None = None,
) -> dict[str, Any]:
    """Grade an MMLU-Pro response with strict ``\\boxed{...}`` letter match and lenient extraction."""
    n_opts = _validate_mmlu_num_options(num_options)
    gold = gold_letter.strip().upper()
    boxed_content = extract_last_boxed(response)
    boxed_valid = boxed_content is not None
    strict_pred = (
        extract_mmlu_choice(boxed_content, num_options=n_opts, strict=True)
        if boxed_valid
        else None
    )
    strict_correct = bool(boxed_valid and strict_pred == gold)

    lenient_pred = (
        strict_pred
        if strict_pred is not None
        else extract_mmlu_choice(response, num_options=n_opts, strict=False)
    )
    lenient_correct = bool(lenient_pred == gold)

    return {
        "boxed_valid": boxed_valid,
        "strict_correct": strict_correct,
        "acc": strict_correct,
        "lenient_correct": lenient_correct,
        "strict_pred": strict_pred,
        "lenient_pred": lenient_pred,
        "num_gen_tokens": num_gen_tokens,
    }


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def estimate_pass_at_k(n: int, c: int, k: int) -> float:
    """Compute the unbiased Chen et al. (2021) ``pass@k`` estimator.

    Computes ``1 - C(n - c, k) / C(n, k)`` via a numerically stable iterative product
    that never overflows for large ``n``.
    """
    if not (_is_strict_int(n) and _is_strict_int(c) and _is_strict_int(k)):
        raise ValueError("n, c, and k must be integers (not floats or booleans).")
    if n < 1:
        raise ValueError(f"n must be >= 1, got {n}.")
    if not (1 <= k <= n):
        raise ValueError(f"k must satisfy 1 <= k <= n ({n}), got {k}.")
    if not (0 <= c <= n):
        raise ValueError(f"c must satisfy 0 <= c <= n ({n}), got {c}.")

    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0

    # 1 - prod_{i=0}^{k-1} (n - c - i) / (n - i)
    fail_prob = 1.0
    for i in range(k):
        fail_prob *= float(n - c - i) / float(n - i)
    return max(0.0, min(1.0, 1.0 - fail_prob))


def pass_at_k_curve_ks(n_samples: int) -> list[int]:
    """Return sorted power-of-two ``k`` values ``<= n_samples`` plus ``n_samples`` itself."""
    if not _is_strict_int(n_samples) or n_samples < 1:
        raise ValueError(f"n_samples must be an integer >= 1, got {n_samples!r}.")
    ks: list[int] = []
    k = 1
    while k <= n_samples:
        ks.append(k)
        k *= 2
    if ks[-1] != n_samples:
        ks.append(n_samples)
    return ks


def normalize_boxed_answer(boxed: str | None) -> str | None:
    """Whitespace-normalize a non-empty extracted ``\\boxed{...}`` answer string."""
    if not boxed:
        return None
    norm = " ".join(boxed.strip().split())
    return norm if norm else None


def count_unique_boxed(samples: Sequence[Mapping[str, Any]]) -> int:
    """Count distinct non-empty whitespace-normalized ``strict_pred`` answers across samples."""
    return len(
        {
            norm
            for g in samples
            if (norm := normalize_boxed_answer(g.get("strict_pred"))) is not None
        }
    )


def summarize_multisample_results(
    per_item_samples: Sequence[Sequence[Mapping[str, Any]]],
    n_samples: int,
) -> dict[str, Any]:
    """Aggregate single- or multi-sample graded completions across problems.

    Requires every item to contain exactly ``n_samples`` graded completions so the
    unbiased ``pass@k`` curve is strictly well-defined.

    Always computes ``acc`` / ``strict_acc`` (``avg@n``), ``lenient_acc``,
    ``boxed_valid_rate``, ``pass_at_k_strict``, ``pass_at_k_lenient``, and
    ``mean_gen_tokens``. When ``n_samples > 1``, also populates unbiased
    ``pass_at_k``, ``lenient_pass_at_k``, ``pass_at_k_curve`` (power-of-two
    points up to ``n_samples``), and ``mean_unique_boxed``.
    """
    if not _is_strict_int(n_samples) or n_samples < 1:
        raise ValueError(f"n_samples must be an integer >= 1, got {n_samples!r}.")

    n_items = len(per_item_samples)
    curve_ks = pass_at_k_curve_ks(n_samples) if n_samples > 1 else []

    if n_items == 0:
        empty: dict[str, Any] = {
            "n_items": 0,
            "n_samples": n_samples,
            "acc": 0.0,
            "strict_acc": 0.0,
            "lenient_acc": 0.0,
            "pass_at_k_strict": 0.0,
            "pass_at_k_lenient": 0.0,
            "boxed_valid_rate": 0.0,
            "mean_gen_tokens": 0.0,
        }
        if n_samples > 1:
            empty["pass_at_k"] = 0.0
            empty["lenient_pass_at_k"] = 0.0
            empty["pass_at_k_curve"] = {str(k): 0.0 for k in curve_ks}
            empty["mean_unique_boxed"] = 0.0
        return empty

    strict_avgs: list[float] = []
    lenient_avgs: list[float] = []
    boxed_avgs: list[float] = []
    strict_pass_n: list[float] = []
    lenient_pass_n: list[float] = []
    curve_accum: dict[int, float] = {k: 0.0 for k in curve_ks}
    unique_boxed_counts: list[float] = []
    gen_tokens: list[float] = []

    for item_idx, samples in enumerate(per_item_samples):
        n_i = len(samples)
        if n_i != n_samples:
            raise ValueError(
                f"Item {item_idx} has {n_i} graded samples, expected n_samples={n_samples}."
            )
        c_strict = sum(1 for g in samples if bool(g["strict_correct"]))
        c_lenient = sum(1 for g in samples if bool(g["lenient_correct"]))
        c_boxed = sum(1 for g in samples if bool(g["boxed_valid"]))

        strict_avgs.append(float(c_strict) / float(n_i))
        lenient_avgs.append(float(c_lenient) / float(n_i))
        boxed_avgs.append(float(c_boxed) / float(n_i))

        p_strict_n = estimate_pass_at_k(n_i, c_strict, n_samples)
        p_lenient_n = estimate_pass_at_k(n_i, c_lenient, n_samples)
        strict_pass_n.append(p_strict_n)
        lenient_pass_n.append(p_lenient_n)

        if n_samples > 1:
            for k in curve_ks:
                if k == n_samples:
                    curve_accum[k] += p_strict_n
                else:
                    curve_accum[k] += estimate_pass_at_k(n_i, c_strict, k)
            unique_boxed_counts.append(float(count_unique_boxed(samples)))

        for g in samples:
            if g.get("num_gen_tokens") is not None:
                gen_tokens.append(float(g["num_gen_tokens"]))

    mean_strict = sum(strict_avgs) / float(n_items)
    mean_lenient = sum(lenient_avgs) / float(n_items)
    mean_boxed = sum(boxed_avgs) / float(n_items)
    mean_pass_strict = sum(strict_pass_n) / float(n_items)
    mean_pass_lenient = sum(lenient_pass_n) / float(n_items)
    mean_gen_tokens = sum(gen_tokens) / float(len(gen_tokens)) if gen_tokens else 0.0

    summary: dict[str, Any] = {
        "n_items": n_items,
        "n_samples": n_samples,
        "acc": mean_strict,
        "strict_acc": mean_strict,
        "lenient_acc": mean_lenient,
        "pass_at_k_strict": mean_pass_strict,
        "pass_at_k_lenient": mean_pass_lenient,
        "boxed_valid_rate": mean_boxed,
        "mean_gen_tokens": mean_gen_tokens,
    }
    if n_samples > 1:
        summary["pass_at_k"] = mean_pass_strict
        summary["lenient_pass_at_k"] = mean_pass_lenient
        summary["pass_at_k_curve"] = {
            str(k): curve_accum[k] / float(n_items) for k in curve_ks
        }
        summary["mean_unique_boxed"] = sum(unique_boxed_counts) / float(n_items)

    return summary


def summarize_eval_results(records: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Aggregate ``acc``, ``strict_acc``, ``lenient_acc``, ``boxed_valid_rate``, and ``mean_gen_tokens``."""
    n = len(records)
    if n == 0:
        return {
            "n_items": 0.0,
            "acc": 0.0,
            "strict_acc": 0.0,
            "lenient_acc": 0.0,
            "boxed_valid_rate": 0.0,
            "mean_gen_tokens": 0.0,
        }

    strict_acc = sum(float(bool(r["strict_correct"])) for r in records) / n
    lenient_acc = sum(float(bool(r["lenient_correct"])) for r in records) / n
    boxed_valid_rate = sum(float(bool(r["boxed_valid"])) for r in records) / n

    gen_tokens = [
        float(r["num_gen_tokens"])
        for r in records
        if r.get("num_gen_tokens") is not None
    ]
    mean_gen_tokens = sum(gen_tokens) / len(gen_tokens) if gen_tokens else 0.0

    return {
        "n_items": float(n),
        "acc": strict_acc,
        "strict_acc": strict_acc,
        "lenient_acc": lenient_acc,
        "boxed_valid_rate": boxed_valid_rate,
        "mean_gen_tokens": mean_gen_tokens,
    }
