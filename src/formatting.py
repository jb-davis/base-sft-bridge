"""Prompt templates, few-shot exemplar builders, and boundary-safe separate tokenization."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

EXEMPLAR_SEPARATOR = "\n\n---\n\n"
FEW_SHOT_STOP_SEQUENCES: list[str] = ["\n\n---\n\n", "\n\nProblem:"]

_HAS_BOXED_RE = re.compile(r"\\(?:boxed|fbox)(?![A-Za-z])\s*\{")


def format_target(reasoning: str, answer: str | None = None) -> str:
    """Return native plain-text solution text ending in ``\\boxed{...}``.

    For native ``NuminaMath-CoT`` solutions (which already contain ``\\boxed{...}``),
    returns ``reasoning.strip()`` completely unmodified. For datasets whose reasoning
    does not include a boxed final answer (e.g., GSM8K/MetaMathQA after marker stripping),
    appends ``Therefore, the final answer is $\\boxed{answer}$.`` when ``answer`` is given.
    """
    body = reasoning.strip()
    if not answer or not answer.strip():
        return body
    if _HAS_BOXED_RE.search(body):
        return body
    return f"{body}\n\nTherefore, the final answer is $\\boxed{{{answer.strip()}}}$."


def format_prompt_suffix(question: str) -> str:
    """Build the shared prompt suffix used by both zero-shot and few-shot prompts."""
    return (
        f"Problem:\n{question.strip()}\n"
        f"Please reason step by step, and put your final answer within \\boxed{{}}.\n\n"
        f"Solution:\n"
    )


def format_exemplar(
    question: str,
    reasoning: str,
    answer: str | None = None,
) -> str:
    """Format a single few-shot exemplar with native solution text."""
    return f"{format_prompt_suffix(question)}{format_target(reasoning, answer)}"


def build_exemplar_block(exemplars: Sequence[Mapping[str, str]]) -> str:
    """Join formatted few-shot exemplars with the canonical delimiter."""
    formatted = [
        format_exemplar(ex["question"], ex["reasoning"], ex.get("answer"))
        for ex in exemplars
    ]
    return EXEMPLAR_SEPARATOR.join(formatted)


def format_zero_shot_prompt(question: str) -> str:
    """Build a zero-shot prompt ending with the canonical Problem/Solution suffix."""
    return format_prompt_suffix(question)


def format_few_shot_prompt(
    question: str,
    exemplars: Sequence[Mapping[str, str]],
) -> str:
    """Build a few-shot prompt ending with the exact same suffix as zero-shot."""
    suffix = format_prompt_suffix(question)
    if not exemplars:
        return suffix
    return f"{build_few_shot_prefix(exemplars)}{suffix}"


def format_privileged_prompt_suffix(question: str, answer: str) -> str:
    """Build the answer-privileged prompt suffix with Verified Final Answer before Solution."""
    return (
        f"Problem:\n{question.strip()}\n"
        f"Please reason step by step, and put your final answer within \\boxed{{}}.\n"
        f"Verified Final Answer: {answer.strip()}\n\n"
        f"Solution:\n"
    )


def format_privileged_exemplar(question: str, reasoning: str, answer: str) -> str:
    """Format a single answer-privileged exemplar with the unchanged native solution text."""
    return f"{format_privileged_prompt_suffix(question, answer)}{format_target(reasoning, answer)}"


def build_privileged_exemplar_block(exemplars: Sequence[Mapping[str, str]]) -> str:
    """Join formatted answer-privileged exemplars with the canonical delimiter."""
    formatted = [
        format_privileged_exemplar(ex["question"], ex["reasoning"], ex["answer"])
        for ex in exemplars
    ]
    return EXEMPLAR_SEPARATOR.join(formatted)


def build_few_shot_prefix(exemplars: Sequence[Mapping[str, str]]) -> str:
    """Build the static answer-blind exemplar prefix preceding the target question."""
    if not exemplars:
        return ""
    return f"{build_exemplar_block(exemplars)}{EXEMPLAR_SEPARATOR}"


def build_privileged_prefix(exemplars: Sequence[Mapping[str, str]]) -> str:
    """Build the static answer-privileged exemplar prefix preceding the target question."""
    if not exemplars:
        return ""
    return f"{build_privileged_exemplar_block(exemplars)}{EXEMPLAR_SEPARATOR}"


def format_privileged_prompt(
    question: str,
    answer: str,
    exemplars: Sequence[Mapping[str, str]],
) -> str:
    """Build an answer-privileged few-shot prompt ending before the unchanged native solution."""
    suffix = format_privileged_prompt_suffix(question, answer)
    if not exemplars:
        return suffix
    return f"{build_privileged_prefix(exemplars)}{suffix}"


def tokenize_pair(
    tokenizer: Any,
    prompt_text: str,
    target_text: str,
) -> dict[str, Any]:
    """Tokenize prompt and target separately to prevent cross-boundary BPE merges.

    Prompt tokens are encoded with ``add_special_tokens=True`` and masked with
    ``-100`` in ``labels``. Target tokens are encoded with
    ``add_special_tokens=False`` with ``tokenizer.eos_token_id`` appended.
    """
    if tokenizer.eos_token_id is None:
        raise ValueError("Tokenizer must define eos_token_id.")

    prompt_ids = list(tokenizer.encode(prompt_text, add_special_tokens=True))
    target_ids = list(tokenizer.encode(target_text, add_special_tokens=False))
    target_ids.append(int(tokenizer.eos_token_id))

    input_ids = prompt_ids + target_ids
    labels = [-100] * len(prompt_ids) + target_ids
    prompt_len = len(prompt_ids)

    return {
        "input_ids": input_ids,
        "labels": labels,
        "prompt_len": prompt_len,
    }
