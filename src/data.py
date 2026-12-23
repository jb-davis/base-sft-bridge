"""Dataset loaders for GSM8K, MetaMathQA, NuminaMath-CoT, and math eval benchmarks."""

from __future__ import annotations

import re
from typing import Any, Mapping, Sequence

from datasets import load_dataset

from src.formatting import format_exemplar, format_target

DEFAULT_EXEMPLAR_INDICES: tuple[int, ...] = (0, 1, 2, 3)

# Deterministic concise source=="math" exemplars from AI-MO/NuminaMath-CoT (train)
# spanning Algebra, Number Theory, Combinatorics/Probability, and Geometry
# (each 300-1200 chars, clean \boxed{...}, verified absent from MATH-500/AMC23/MinervaMath).
DEFAULT_MATH_EXEMPLAR_INDICES: tuple[int, ...] = (4580, 2034, 15414, 3960)

_BOXED_CMD_RE = re.compile(r"\\(?:boxed|fbox)(?![A-Za-z])")

_CALC_ANNOTATION_RE = re.compile(r"<<[^<>]*>>")
_TRAILING_THE_ANSWER_RE = re.compile(
    r"\s*(?:####[^\n]*\s*)*The answer is:\s*([^\n]+)\s*$",
    flags=re.IGNORECASE,
)
_TRAILING_HASH_ONLY_RE = re.compile(
    r"\s*(?:####[^\n]*\s*)*####\s*([^\n]+)\s*$",
)


def normalize_question(text: str) -> str:
    """Normalize a question string for whitespace- and case-insensitive deduplication."""
    return " ".join(text.strip().lower().split())


def parse_gsm8k_answer(answer_text: str) -> tuple[str, str]:
    """Strip inline ``<<...>>`` calculator annotations and split on ``####``."""
    cleaned = _CALC_ANNOTATION_RE.sub("", answer_text)
    if "####" not in cleaned:
        raise ValueError(f"Expected '####' delimiter in GSM8K answer: {answer_text!r}")
    reasoning_raw, final_answer = cleaned.split("####", 1)
    reasoning = reasoning_raw.strip()
    answer = final_answer.strip()
    if not reasoning or not answer:
        raise ValueError(f"Empty reasoning or answer parsed from GSM8K row: {answer_text!r}")
    return reasoning, answer


def parse_metamath_response(response_text: str) -> tuple[str, str]:
    """Extract final answer and clean reasoning body from a MetaMathQA response.

    Removes trailing ``#### <ans>`` and ``The answer is: <ans>`` markers from
    the reasoning body so neither marker leaks into the solution body.
    """
    match = _TRAILING_THE_ANSWER_RE.search(response_text)
    if match is None:
        match = _TRAILING_HASH_ONLY_RE.search(response_text)
    if match is None:
        raise ValueError(
            f"Could not find trailing answer marker in MetaMathQA response: {response_text!r}"
        )

    reasoning = response_text[: match.start()].strip()
    answer = match.group(1).strip()

    if not reasoning or not answer:
        raise ValueError(
            f"Empty reasoning or answer parsed from MetaMathQA response: {response_text!r}"
        )
    return reasoning, answer


def load_gsm8k_exemplars(
    indices: Sequence[int] = DEFAULT_EXEMPLAR_INDICES,
) -> list[dict[str, str]]:
    """Load fixed GSM8K train exemplars with cleaned reasoning and final answers."""
    dataset = load_dataset("openai/gsm8k", "main", split="train")
    exemplars: list[dict[str, str]] = []
    for idx in indices:
        row = dataset[int(idx)]
        question = row["question"].strip()
        reasoning, answer = parse_gsm8k_answer(row["answer"])
        exemplars.append(
            {
                "question": question,
                "reasoning": reasoning,
                "answer": answer,
                "target_text": format_target(reasoning, answer),
            }
        )
    return exemplars


def load_metamath_gsm(
    exemplars: Sequence[Mapping[str, str]] | None = None,
    max_examples: int | None = None,
) -> list[dict[str, str]]:
    """Load MetaMathQA ``GSM_AnsAug`` examples deduplicated against held-out exemplars."""
    if exemplars is None:
        exemplars = load_gsm8k_exemplars()

    held_out_questions = {normalize_question(ex["question"]) for ex in exemplars}
    dataset = load_dataset("meta-math/MetaMathQA", split="train")

    types = dataset["type"]
    queries = dataset["query"]
    original_questions = dataset["original_question"]
    responses = dataset["response"]

    examples: list[dict[str, str]] = []
    for row_type, query, original_question, response in zip(
        types, queries, original_questions, responses
    ):
        if row_type != "GSM_AnsAug":
            continue

        norm_original = normalize_question(original_question)
        norm_query = normalize_question(query)
        if norm_original in held_out_questions or norm_query in held_out_questions:
            continue

        reasoning, answer = parse_metamath_response(response)
        examples.append(
            {
                "question": query.strip(),
                "original_question": original_question.strip(),
                "reasoning": reasoning,
                "answer": answer,
                "target_text": format_target(reasoning, answer),
            }
        )

        if max_examples is not None and len(examples) >= max_examples:
            break

    return examples


def _is_escaped(text: str, idx: int) -> bool:
    """Return True if ``text[idx]`` is preceded by an odd number of backslashes."""
    backslashes = 0
    pos = idx - 1
    while pos >= 0 and text[pos] == "\\":
        backslashes += 1
        pos -= 1
    return (backslashes % 2) == 1


def extract_last_boxed(text: str) -> str | None:
    """Extract the content of the last balanced ``\\boxed{...}`` or ``\\fbox{...}``.

    Handles arbitrarily nested LaTeX braces (e.g. ``\\boxed{\\frac{1+\\sqrt{5}}{2}}``)
    and escaped literal braces (``\\{``, ``\\}``) without relying on flat regexes.
    """
    if not text:
        return None

    last_content: str | None = None
    n = len(text)

    for match in _BOXED_CMD_RE.finditer(text):
        # Skip escaped command like \\boxed
        if _is_escaped(text, match.start()):
            continue

        pos = match.end()
        while pos < n and text[pos].isspace():
            pos += 1
        if pos >= n or text[pos] != "{":
            continue

        content_start = pos + 1
        depth = 1
        pos = content_start
        while pos < n and depth > 0:
            ch = text[pos]
            if ch == "{" and not _is_escaped(text, pos):
                depth += 1
            elif ch == "}" and not _is_escaped(text, pos):
                depth -= 1
                if depth == 0:
                    candidate = text[content_start:pos].strip()
                    if candidate:
                        last_content = candidate
                    break
            pos += 1

    return last_content


def _load_benchmark_split(dataset_id: str, preferred_split: str = "test") -> Any:
    """Load ``preferred_split`` if available, otherwise fall back to the first split."""
    try:
        return load_dataset(dataset_id, split=preferred_split)
    except ValueError:
        ds_dict = load_dataset(dataset_id)
        first_split = next(iter(ds_dict.keys()))
        return ds_dict[first_split]


def _extract_question_column(dataset: Any) -> list[str]:
    """Extract question/problem strings dynamically across common column names."""
    columns = set(dataset.column_names)
    for col in ("problem", "question", "query"):
        if col in columns:
            return [str(x) for x in dataset[col]]
    raise KeyError(
        f"Could not find a question/problem column in dataset columns {sorted(columns)}."
    )


def load_eval_decontamination_set(
    include_math500: bool = True,
    include_amc23: bool = True,
    include_minervamath: bool = True,
) -> set[str]:
    """Build normalized question/problem text set across held-out math benchmarks."""
    decontam: set[str] = set()
    if include_math500:
        math500 = _load_benchmark_split("HuggingFaceH4/MATH-500", preferred_split="test")
        decontam.update(normalize_question(p) for p in _extract_question_column(math500))
    if include_amc23:
        amc23 = _load_benchmark_split("math-ai/amc23", preferred_split="test")
        decontam.update(normalize_question(p) for p in _extract_question_column(amc23))
    if include_minervamath:
        minerva = _load_benchmark_split("math-ai/minervamath", preferred_split="test")
        decontam.update(normalize_question(p) for p in _extract_question_column(minerva))
    return decontam


def load_math_exemplars(
    n_exemplars: int = 4,
    indices: Sequence[int] | None = None,
) -> list[dict[str, str]]:
    """Load deterministic concise ``source=='math'`` exemplars from ``AI-MO/NuminaMath-CoT``.

    Each exemplar is verified to be 300-1,200 characters long, have a clean balanced
    ``\\boxed{...}`` answer, and not appear in ``HuggingFaceH4/MATH-500`` (``test``).
    """
    if n_exemplars < 0:
        raise ValueError(f"n_exemplars must be non-negative, got {n_exemplars}.")
    if n_exemplars == 0:
        return []

    dataset = load_dataset("AI-MO/NuminaMath-CoT", split="train")
    math500_norm = load_eval_decontamination_set(
        include_math500=True,
        include_amc23=False,
        include_minervamath=False,
    )

    candidate_indices: list[int] = (
        list(indices) if indices is not None else list(DEFAULT_MATH_EXEMPLAR_INDICES)
    )
    exemplars: list[dict[str, str]] = []
    seen_problems: set[str] = set()

    def _try_add(idx: int) -> bool:
        row = dataset[int(idx)]
        if row.get("source") != "math":
            return False
        problem = str(row.get("problem", "")).strip()
        solution = str(row.get("solution", "")).strip()
        if not problem or not solution:
            return False
        if not (300 <= len(solution) <= 1200):
            return False
        if "[asy]" in problem or "[asy]" in solution:
            return False
        norm_p = normalize_question(problem)
        if norm_p in math500_norm or norm_p in seen_problems:
            return False
        boxed_answer = extract_last_boxed(solution)
        if not boxed_answer:
            return False
        seen_problems.add(norm_p)
        exemplars.append(
            {
                "question": problem,
                "reasoning": solution,
                "answer": boxed_answer,
                "target_text": solution,
                "exemplar_text": format_exemplar(problem, solution, boxed_answer),
                "source": "math",
                "dataset_index": str(int(idx)),
            }
        )
        return True

    for idx in candidate_indices:
        if len(exemplars) >= n_exemplars:
            break
        _try_add(idx)

    # Fallback deterministic scan if more exemplars than defaults were requested
    if len(exemplars) < n_exemplars:
        used = set(candidate_indices)
        sources = dataset["source"]
        for idx, src in enumerate(sources):
            if idx in used or src != "math":
                continue
            if _try_add(idx) and len(exemplars) >= n_exemplars:
                break

    if len(exemplars) < n_exemplars:
        raise ValueError(
            f"Requested {n_exemplars} math exemplars, but only found {len(exemplars)}."
        )

    return exemplars


def load_numinamath_train(
    n_samples: int = 20000,
    max_chars: int = 3500,
    seed: int = 42,
    exemplars: Sequence[Mapping[str, str]] | None = None,
    offset: int = 0,
) -> list[dict[str, str]]:
    """Load strictly decontaminated ``AI-MO/NuminaMath-CoT`` training records.

    Excludes any row whose normalized ``problem`` matches any held-out exemplar or
    any test problem from ``HuggingFaceH4/MATH-500``, ``math-ai/amc23``, or
    ``math-ai/minervamath``. Shuffles deterministically with ``seed``, skips the
    first ``offset`` valid decontaminated records (so Stage-2 RL can take a
    disjoint slice after Stage-1 SFT), and returns up to ``n_samples`` records
    with unmodified raw ``solution`` text as ``target_text``.
    """
    if n_samples < 0:
        raise ValueError(f"n_samples must be non-negative, got {n_samples}.")
    if offset < 0:
        raise ValueError(f"offset must be non-negative, got {offset}.")
    if n_samples == 0:
        return []

    if exemplars is None:
        exemplars = load_math_exemplars()

    decontam_set = load_eval_decontamination_set(
        include_math500=True,
        include_amc23=True,
        include_minervamath=True,
    )
    decontam_set.update(normalize_question(ex["question"]) for ex in exemplars)

    dataset = load_dataset("AI-MO/NuminaMath-CoT", split="train")
    shuffled = dataset.shuffle(seed=seed)

    examples: list[dict[str, str]] = []
    skipped_valid = 0
    for row in shuffled:
        raw_problem = row.get("problem")
        raw_solution = row.get("solution")
        if not isinstance(raw_problem, str) or not isinstance(raw_solution, str):
            continue

        problem = raw_problem.strip()
        solution = raw_solution.strip()
        if not problem or not solution:
            continue
        if len(raw_solution) > max_chars or len(solution) > max_chars:
            continue

        if normalize_question(problem) in decontam_set:
            continue

        answer = extract_last_boxed(solution)
        if answer is None:
            continue

        if skipped_valid < offset:
            skipped_valid += 1
            continue

        examples.append(
            {
                "question": problem,
                "reasoning": solution,
                "answer": answer,
                "target_text": solution,
                "source": str(row.get("source", "")),
            }
        )

        if len(examples) >= n_samples:
            break

    return examples
