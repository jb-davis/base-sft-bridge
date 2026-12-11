"""Evaluation, answer extraction, and grading utilities for math & MMLU-Pro."""

from __future__ import annotations

import os
import re
from typing import Any, Mapping, Sequence

from math_verify import parse as mv_parse
from math_verify import verify as mv_verify

from src.data import extract_last_boxed

MMLU_CHOICE_LETTERS = "ABCDEFGHIJ"

_THIN_SPACE_THOUSANDS_RE = re.compile(r"(?<=\d)\\,(?=\d{3}\b)")
_STRICT_XML_RE = re.compile(
    r"^\s*<reasoning>\s*([\s\S]+?)\s*</reasoning>\s*<answer>\s*([\s\S]+?)\s*</answer>\s*$"
)
_ANY_ANSWER_TAG_RE = re.compile(r"<answer>\s*([\s\S]*?)\s*</answer>")

_STRICT_MMLU_CHOICE_RE = re.compile(
    r"^\s*(?:option\s+|choice\s+|answer\s*[:\-]?\s*)?\(?([A-Ja-j])\)?\.?\s*$",
    flags=re.IGNORECASE,
)
_LEADING_MMLU_CHOICE_RE = re.compile(r"^\s*\(?([A-J])\)[\s\.:]")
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
) -> bool:
    """Verify mathematical equivalence between ``prediction`` and ``gold`` via ``math_verify``."""
    if not prediction or not prediction.strip():
        return False
    if not gold or not gold.strip():
        return False

    gold_parsed = _parse_math_expression(gold, is_extracted_expr=True)
    pred_parsed = _parse_math_expression(prediction, is_extracted_expr=is_extracted_expr)
    if not gold_parsed or not pred_parsed:
        return False

    _, verify_timeout = _math_verify_timeouts()
    return bool(mv_verify(gold_parsed, pred_parsed, timeout_seconds=verify_timeout))


def parse_xml_envelope(response: str) -> tuple[bool, str | None, str | None]:
    """Check whether ``response`` matches the strict ``<reasoning>...</reasoning><answer>...</answer>`` envelope.

    Returns ``(xml_valid, reasoning_text, answer_text)``.
    """
    match = _STRICT_XML_RE.match(response)
    if match is None:
        return False, None, None
    reasoning, answer = match.group(1).strip(), match.group(2).strip()
    if not reasoning or not answer:
        return False, None, None
    return True, reasoning, answer


def extract_lenient_answer_tag(response: str) -> str | None:
    """Extract the last non-empty ``<answer>...</answer>`` content anywhere in ``response``."""
    matches = _ANY_ANSWER_TAG_RE.findall(response)
    for raw in reversed(matches):
        cleaned = raw.strip()
        if cleaned:
            return cleaned
    return None


def grade_math_response(
    response: str,
    gold: str,
    num_gen_tokens: int | None = None,
) -> dict[str, Any]:
    """Grade a math response with both strict XML and lenient fallback metrics."""
    xml_valid, _, strict_answer = parse_xml_envelope(response)
    strict_correct = bool(
        xml_valid
        and strict_answer is not None
        and verify_math_answer(strict_answer, gold, is_extracted_expr=True)
    )

    lenient_answer = extract_lenient_answer_tag(response)
    lenient_is_extracted = True
    if lenient_answer is None:
        lenient_answer = extract_last_boxed(response)
    if lenient_answer is None:
        lenient_answer = response.strip() or None
        lenient_is_extracted = False

    if strict_correct:
        lenient_correct = True
    elif lenient_answer is not None:
        lenient_correct = verify_math_answer(
            lenient_answer,
            gold,
            is_extracted_expr=lenient_is_extracted,
        )
    else:
        lenient_correct = False

    return {
        "xml_valid": xml_valid,
        "strict_correct": strict_correct,
        "lenient_correct": lenient_correct,
        "strict_pred": strict_answer,
        "lenient_pred": lenient_answer,
        "num_gen_tokens": num_gen_tokens,
    }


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
    lines.append("Provide your step-by-step reasoning and final answer letter (A-J).")
    return "\n".join(lines)


def extract_mmlu_choice(
    text: str | None,
    num_options: int = len(MMLU_CHOICE_LETTERS),
    *,
    strict: bool = False,
) -> str | None:
    """Extract a multiple-choice option letter (``A``-``J``) from ``text``."""
    if not text or not text.strip():
        return None
    valid_letters = set(MMLU_CHOICE_LETTERS[:num_options])
    cleaned = text.strip()

    boxed = extract_last_boxed(cleaned)
    if boxed is not None:
        letter = extract_mmlu_choice(boxed, num_options=num_options, strict=strict)
        if letter is not None:
            return letter

    m_strict = _STRICT_MMLU_CHOICE_RE.match(cleaned)
    if m_strict is not None:
        cand = m_strict.group(1).upper()
        if cand in valid_letters:
            return cand

    m_lead = _LEADING_MMLU_CHOICE_RE.match(cleaned)
    if m_lead is not None:
        cand = m_lead.group(1).upper()
        if cand in valid_letters:
            return cand

    if strict:
        return None

    for pattern in _EXPLICIT_MMLU_PATTERNS:
        matches = pattern.findall(cleaned)
        for cand_raw in reversed(matches):
            cand = cand_raw.upper()
            if cand in valid_letters:
                return cand

    standalone = _STANDALONE_MMLU_LETTER_RE.findall(cleaned)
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
    """Grade an MMLU-Pro response with strict XML letter match and lenient extraction."""
    gold = gold_letter.strip().upper()
    xml_valid, _, strict_answer = parse_xml_envelope(response)
    strict_pred = (
        extract_mmlu_choice(strict_answer, num_options=num_options, strict=True)
        if xml_valid
        else None
    )
    strict_correct = bool(xml_valid and strict_pred == gold)

    lenient_source = extract_lenient_answer_tag(response)
    if lenient_source is not None:
        lenient_pred = extract_mmlu_choice(
            lenient_source,
            num_options=num_options,
            strict=False,
        )
    else:
        lenient_pred = extract_mmlu_choice(
            response,
            num_options=num_options,
            strict=False,
        )

    lenient_correct = bool(lenient_pred == gold)

    return {
        "xml_valid": xml_valid,
        "strict_correct": strict_correct,
        "lenient_correct": lenient_correct,
        "strict_pred": strict_pred,
        "lenient_pred": lenient_pred,
        "num_gen_tokens": num_gen_tokens,
    }


def summarize_eval_results(records: Sequence[Mapping[str, Any]]) -> dict[str, float]:
    """Aggregate ``strict_acc``, ``lenient_acc``, ``xml_valid_rate``, and ``mean_gen_tokens``."""
    n = len(records)
    if n == 0:
        return {
            "n_items": 0.0,
            "strict_acc": 0.0,
            "lenient_acc": 0.0,
            "xml_valid_rate": 0.0,
            "mean_gen_tokens": 0.0,
        }

    strict_acc = sum(float(bool(r["strict_correct"])) for r in records) / n
    lenient_acc = sum(float(bool(r["lenient_correct"])) for r in records) / n
    xml_valid_rate = sum(float(bool(r["xml_valid"])) for r in records) / n

    gen_tokens = [
        float(r["num_gen_tokens"])
        for r in records
        if r.get("num_gen_tokens") is not None
    ]
    mean_gen_tokens = sum(gen_tokens) / len(gen_tokens) if gen_tokens else 0.0

    return {
        "n_items": float(n),
        "strict_acc": strict_acc,
        "lenient_acc": lenient_acc,
        "xml_valid_rate": xml_valid_rate,
        "mean_gen_tokens": mean_gen_tokens,
    }
