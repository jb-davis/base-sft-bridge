"""CPU tokenization-alignment and dataset-hygiene tests for base-sft-bridge."""

from __future__ import annotations

import pytest
from transformers import AutoTokenizer

from src.data import (
    extract_last_boxed,
    load_eval_decontamination_set,
    load_gsm8k_exemplars,
    load_math_exemplars,
    load_metamath_gsm,
    load_numinamath_train,
    normalize_question,
)
from src.formatting import (
    EXEMPLAR_SEPARATOR,
    FEW_SHOT_STOP_SEQUENCES,
    build_exemplar_block,
    build_few_shot_prefix,
    build_privileged_exemplar_block,
    build_privileged_prefix,
    format_exemplar,
    format_few_shot_prompt,
    format_privileged_exemplar,
    format_privileged_prompt,
    format_privileged_prompt_suffix,
    format_prompt_suffix,
    format_target,
    format_zero_shot_prompt,
    tokenize_pair,
)

MODEL_ID = "Qwen/Qwen3-1.7B-Base"


@pytest.fixture(scope="module")
def tokenizer():
    return AutoTokenizer.from_pretrained(MODEL_ID)


@pytest.fixture(scope="module")
def exemplars():
    return load_gsm8k_exemplars()


@pytest.fixture(scope="module")
def metamath_all(exemplars):
    return load_metamath_gsm(exemplars=exemplars)


@pytest.fixture(scope="module")
def metamath_25(metamath_all):
    assert len(metamath_all) >= 25
    return metamath_all[:25]


def test_prompt_suffix_and_exemplar_formatting(exemplars, metamath_25):
    assert len(exemplars) == 4
    for ex in exemplars:
        assert "<<" not in ex["reasoning"]
        assert ">>" not in ex["reasoning"]
        assert "####" not in ex["reasoning"]
        assert ex["target_text"] == format_target(ex["reasoning"], ex["answer"])

    expected_block = EXEMPLAR_SEPARATOR.join(
        format_exemplar(ex["question"], ex["reasoning"], ex["answer"])
        for ex in exemplars
    )
    assert build_exemplar_block(exemplars) == expected_block

    assert FEW_SHOT_STOP_SEQUENCES == ["\n\n---\n\n", "\n\nProblem:"]

    for ex in metamath_25:
        suffix = format_prompt_suffix(ex["question"])
        prompt_zs = format_zero_shot_prompt(ex["question"])
        prompt_fs = format_few_shot_prompt(ex["question"], exemplars)

        assert prompt_zs == suffix
        assert prompt_zs.endswith(
            f"Problem:\n{ex['question']}\n"
            f"Please reason step by step, and put your final answer within \\boxed{{}}.\n\n"
            f"Solution:\n"
        )
        assert prompt_fs.endswith(suffix)
        assert prompt_fs == f"{expected_block}{EXEMPLAR_SEPARATOR}{suffix}"


def test_target_ids_identical_between_zero_shot_and_few_shot(
    tokenizer, exemplars, metamath_25
):
    assert len(metamath_25) == 25

    for ex in metamath_25:
        prompt_zs = format_zero_shot_prompt(ex["question"])
        prompt_fs = format_few_shot_prompt(ex["question"], exemplars)
        target_text = ex["target_text"]

        tok_zs = tokenize_pair(tokenizer, prompt_zs, target_text)
        tok_fs = tokenize_pair(tokenizer, prompt_fs, target_text)

        target_ids_zs = [tid for tid in tok_zs["labels"] if tid != -100]
        target_ids_fs = [tid for tid in tok_fs["labels"] if tid != -100]

        # Token-for-token identity across zero-shot and 4-shot
        assert target_ids_zs == target_ids_fs
        assert target_ids_zs == tok_zs["input_ids"][tok_zs["prompt_len"] :]
        assert target_ids_fs == tok_fs["input_ids"][tok_fs["prompt_len"] :]
        assert target_ids_zs[-1] == tokenizer.eos_token_id

        # Byte-for-byte identity across zero-shot and 4-shot
        decoded_zs_bytes = tokenizer.decode(
            target_ids_zs, skip_special_tokens=False
        ).encode("utf-8")
        decoded_fs_bytes = tokenizer.decode(
            target_ids_fs, skip_special_tokens=False
        ).encode("utf-8")
        assert decoded_zs_bytes == decoded_fs_bytes

        # Lossless round-trip of target text prior to EOS
        body_bytes = tokenizer.decode(
            target_ids_zs[:-1], skip_special_tokens=False
        ).encode("utf-8")
        assert body_bytes == target_text.encode("utf-8")


def test_next_token_shift_alignment(tokenizer, exemplars, metamath_25):
    for ex in metamath_25:
        prompt_zs = format_zero_shot_prompt(ex["question"])
        prompt_fs = format_few_shot_prompt(ex["question"], exemplars)
        target_text = ex["target_text"]

        for prompt_text in (prompt_zs, prompt_fs):
            encoded = tokenize_pair(tokenizer, prompt_text, target_text)
            input_ids = encoded["input_ids"]
            labels = encoded["labels"]
            prompt_len = encoded["prompt_len"]

            assert prompt_len > 0
            assert len(input_ids) == len(labels)
            assert all(tok == -100 for tok in labels[:prompt_len])

            target_ids = [tok for tok in labels if tok != -100]
            assert labels[1:][prompt_len - 1 :] == target_ids
            assert input_ids[1:][prompt_len - 1 :] == target_ids


def test_deduplication_and_no_marker_leakage(exemplars, metamath_all):
    held_out = {normalize_question(ex["question"]) for ex in exemplars}
    assert len(held_out) == 4
    assert len(metamath_all) > 0

    for ex in metamath_all:
        assert normalize_question(ex["question"]) not in held_out
        assert normalize_question(ex["original_question"]) not in held_out

        assert "<reasoning>" not in ex["target_text"]
        assert "<answer>" not in ex["target_text"]
        assert "####" not in ex["target_text"]
        assert "the answer is:" not in ex["target_text"].lower()
        assert "####" not in ex["reasoning"]
        assert "the answer is:" not in ex["reasoning"].lower()
        assert "####" not in ex["answer"]
        assert "the answer is:" not in ex["answer"].lower()
        assert extract_last_boxed(ex["target_text"]) == ex["answer"]


def test_extract_last_boxed_nested_and_edge_cases():
    assert extract_last_boxed(r"\boxed{\frac{1+\sqrt{5}}{2}}") == r"\frac{1+\sqrt{5}}{2}"
    assert (
        extract_last_boxed(r"First \boxed{1}, then \fbox{\frac{3\sqrt{10}}{5}}.")
        == r"\frac{3\sqrt{10}}{5}"
    )
    assert extract_last_boxed(r"Set answer: \boxed{\{1, 2, 3\}}") == r"\{1, 2, 3\}"
    assert (
        extract_last_boxed(r"\boxed{\begin{pmatrix} 1 \\ 2 \end{pmatrix}}")
        == r"\begin{pmatrix} 1 \\ 2 \end{pmatrix}"
    )
    assert extract_last_boxed(r"\boxed { 42 }") == "42"
    assert extract_last_boxed(r"Not boxed at all: 42") is None
    assert extract_last_boxed(r"\boxed{}") is None
    assert extract_last_boxed(r"\boxed{\frac{1}{2") is None


def test_numinamath_exemplars_alignment_and_decontamination(tokenizer):
    math_exemplars = load_math_exemplars(n_exemplars=4)
    assert len(math_exemplars) == 4

    eval_decontam = load_eval_decontamination_set(
        include_math500=True,
        include_amc23=True,
        include_minervamath=True,
    )
    assert len(eval_decontam) >= 500

    exemplar_norm_set = set()
    for ex in math_exemplars:
        assert ex["source"] == "math"
        assert 300 <= len(ex["reasoning"]) <= 1200
        assert ex["answer"] == extract_last_boxed(ex["reasoning"])
        assert ex["target_text"] == ex["reasoning"]
        assert ex["target_text"] == format_target(ex["reasoning"], ex["answer"])
        assert "<reasoning>" not in ex["target_text"]
        assert "<answer>" not in ex["target_text"]
        assert ex["exemplar_text"] == format_exemplar(
            ex["question"], ex["reasoning"], ex["answer"]
        )
        norm_q = normalize_question(ex["question"])
        assert norm_q not in eval_decontam
        exemplar_norm_set.add(norm_q)
    assert len(exemplar_norm_set) == 4

    train_slice = load_numinamath_train(
        n_samples=25,
        max_chars=3500,
        seed=42,
        exemplars=math_exemplars,
    )
    assert len(train_slice) == 25

    for ex in train_slice:
        norm_q = normalize_question(ex["question"])
        assert norm_q not in exemplar_norm_set
        assert norm_q not in eval_decontam
        assert len(ex["reasoning"]) <= 3500
        assert ex["answer"]
        assert ex["target_text"] == ex["reasoning"]
        assert ex["target_text"] == format_target(ex["reasoning"], ex["answer"])
        assert "<reasoning>" not in ex["target_text"]
        assert "<answer>" not in ex["target_text"]

        prompt_zs = format_zero_shot_prompt(ex["question"])
        prompt_fs = format_few_shot_prompt(ex["question"], math_exemplars)

        tok_zs = tokenize_pair(tokenizer, prompt_zs, ex["target_text"])
        tok_fs = tokenize_pair(tokenizer, prompt_fs, ex["target_text"])

        target_ids_zs = tok_zs["input_ids"][tok_zs["prompt_len"] :]
        target_ids_fs = tok_fs["input_ids"][tok_fs["prompt_len"] :]

        assert target_ids_zs == target_ids_fs
        assert target_ids_zs[-1] == tokenizer.eos_token_id
        assert [t for t in tok_zs["labels"] if t != -100] == target_ids_zs
        assert [t for t in tok_fs["labels"] if t != -100] == target_ids_fs

        decoded_body = tokenizer.decode(
            target_ids_zs[:-1], skip_special_tokens=False
        ).encode("utf-8")
        assert decoded_body == ex["target_text"].encode("utf-8")


def test_privileged_prompt_target_alignment_numinamath(tokenizer):
    math_exemplars = load_math_exemplars(n_exemplars=4)
    assert len(math_exemplars) == 4

    priv_block = build_privileged_exemplar_block(math_exemplars)
    assert build_few_shot_prefix(math_exemplars) == f"{build_exemplar_block(math_exemplars)}{EXEMPLAR_SEPARATOR}"
    assert build_privileged_prefix(math_exemplars) == f"{priv_block}{EXEMPLAR_SEPARATOR}"
    assert build_few_shot_prefix([]) == ""
    assert build_privileged_prefix([]) == ""
    assert format_privileged_prompt("Q?", "42", []) == format_privileged_prompt_suffix("Q?", "42")

    for ex in math_exemplars:
        expected_ex = format_privileged_exemplar(
            ex["question"], ex["reasoning"], ex["answer"]
        )
        assert f"Verified Final Answer: {ex['answer']}" in expected_ex
        assert expected_ex in priv_block
        assert ex["target_text"] == format_target(ex["reasoning"], ex["answer"])

    train_slice = load_numinamath_train(
        n_samples=25,
        max_chars=3500,
        seed=42,
        exemplars=math_exemplars,
    )
    assert len(train_slice) == 25

    for ex in train_slice:
        prompt_zs = format_zero_shot_prompt(ex["question"])
        prompt_fs = format_few_shot_prompt(ex["question"], math_exemplars)
        prompt_priv = format_privileged_prompt(
            ex["question"], ex["answer"], math_exemplars
        )

        priv_suffix = format_privileged_prompt_suffix(ex["question"], ex["answer"])
        assert f"Verified Final Answer: {ex['answer']}" in priv_suffix
        assert priv_suffix.endswith(
            f"Verified Final Answer: {ex['answer']}\n\nSolution:\n"
        )
        assert prompt_priv == f"{priv_block}{EXEMPLAR_SEPARATOR}{priv_suffix}"

        tok_zs = tokenize_pair(tokenizer, prompt_zs, ex["target_text"])
        tok_fs = tokenize_pair(tokenizer, prompt_fs, ex["target_text"])
        tok_priv = tokenize_pair(tokenizer, prompt_priv, ex["target_text"])

        zs_target_ids = tok_zs["input_ids"][tok_zs["prompt_len"] :]
        fs_target_ids = tok_fs["input_ids"][tok_fs["prompt_len"] :]
        priv_target_ids = tok_priv["input_ids"][tok_priv["prompt_len"] :]

        assert zs_target_ids == fs_target_ids == priv_target_ids
        assert priv_target_ids[-1] == tokenizer.eos_token_id
        assert [t for t in tok_priv["labels"] if t != -100] == priv_target_ids
