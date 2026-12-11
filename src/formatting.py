"""Prompt templates, few-shot exemplar builder, and boundary-safe separate tokenization."""

from __future__ import annotations

from typing import Any, Mapping, Sequence

EXEMPLAR_SEPARATOR = "\n\n---\n\n"


def format_target(reasoning: str, answer: str) -> str:
    """Wrap reasoning and final answer in the canonical XML response envelope."""
    return (
        f"<reasoning>\n{reasoning.strip()}\n</reasoning>\n"
        f"<answer>\n{answer.strip()}\n</answer>"
    )


def format_prompt_suffix(question: str) -> str:
    """Build the shared prompt suffix used by both zero-shot and few-shot prompts."""
    return f"QUESTION:\n{question.strip()}\n\nRESPONSE:\n"


def format_exemplar(question: str, reasoning: str, answer: str) -> str:
    """Format a single few-shot exemplar with the XML response envelope."""
    return f"{format_prompt_suffix(question)}{format_target(reasoning, answer)}"


def build_exemplar_block(exemplars: Sequence[Mapping[str, str]]) -> str:
    """Join formatted few-shot exemplars with the canonical delimiter."""
    formatted = [
        format_exemplar(ex["question"], ex["reasoning"], ex["answer"])
        for ex in exemplars
    ]
    return EXEMPLAR_SEPARATOR.join(formatted)


def format_zero_shot_prompt(question: str) -> str:
    """Build a zero-shot prompt ending with the canonical QUESTION/RESPONSE suffix."""
    return format_prompt_suffix(question)


def format_few_shot_prompt(
    question: str,
    exemplars: Sequence[Mapping[str, str]],
) -> str:
    """Build a few-shot prompt ending with the exact same suffix as zero-shot."""
    suffix = format_prompt_suffix(question)
    if not exemplars:
        return suffix
    return f"{build_exemplar_block(exemplars)}{EXEMPLAR_SEPARATOR}{suffix}"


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
