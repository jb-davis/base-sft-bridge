"""Precompute frozen 4-shot target-token probabilities q_0(y*_t | x, C, y*_<t)."""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import torch
import torch.nn.functional as F
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import load_math_exemplars, load_numinamath_train
from src.formatting import (
    format_few_shot_prompt,
    format_zero_shot_prompt,
    tokenize_pair,
)

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {dtype_name!r}; choose from {sorted(DTYPE_MAP)}.")
    dtype = DTYPE_MAP[dtype_name]
    if device.type == "cpu" and dtype == torch.float16:
        return torch.float32
    return dtype


@torch.inference_mode()
def build_q0_cache(
    model: Any,
    tokenizer: Any,
    examples: Sequence[Mapping[str, str]],
    exemplars: Sequence[Mapping[str, str]],
    *,
    max_target_tokens: int = 1024,
    max_fs_seq_len: int = 4096,
    batch_size: int = 4,
    device: torch.device | str = "cpu",
    log_every: int = 500,
) -> tuple[list[dict[str, torch.Tensor]], dict[str, Any]]:
    """Compute aligned ``q_0`` target-token probabilities for each example.

    For every retained example, asserts exact token-for-token identity between
    zero-shot and few-shot ``target_ids`` and extracts ``q_0(y*_t | x, C, y*_<t)``
    from the frozen model's few-shot forward pass as ``float16``.
    """
    device = torch.device(device)
    model.eval()

    pad_token_id = (
        tokenizer.pad_token_id
        if tokenizer.pad_token_id is not None
        else tokenizer.eos_token_id
    )
    if pad_token_id is None:
        raise ValueError("Tokenizer must define pad_token_id or eos_token_id.")

    prepared: list[dict[str, Any]] = []
    n_skipped_target_len = 0
    n_skipped_fs_len = 0

    for orig_idx, ex in enumerate(examples):
        question = ex["question"]
        target_text = ex["target_text"]

        prompt_zs = format_zero_shot_prompt(question)
        prompt_fs = format_few_shot_prompt(question, exemplars)

        tok_zs = tokenize_pair(tokenizer, prompt_zs, target_text)
        tok_fs = tokenize_pair(tokenizer, prompt_fs, target_text)

        zs_prompt_len = tok_zs["prompt_len"]
        fs_prompt_len = tok_fs["prompt_len"]
        zs_target_ids = tok_zs["input_ids"][zs_prompt_len:]
        fs_target_ids = tok_fs["input_ids"][fs_prompt_len:]

        assert zs_target_ids == fs_target_ids, (
            f"Target token mismatch between zero-shot and few-shot on row {orig_idx}: "
            f"len(zs)={len(zs_target_ids)} vs len(fs)={len(fs_target_ids)}"
        )

        if len(zs_target_ids) > max_target_tokens:
            n_skipped_target_len += 1
            continue
        if len(tok_fs["input_ids"]) > max_fs_seq_len:
            n_skipped_fs_len += 1
            continue

        prepared.append(
            {
                "orig_idx": orig_idx,
                "prompt_zs_ids": tok_zs["input_ids"][:zs_prompt_len],
                "target_ids": zs_target_ids,
                "fs_input_ids": tok_fs["input_ids"],
                "fs_prompt_len": fs_prompt_len,
            }
        )

    # Sort by few-shot sequence length for minimal padding during batched forward passes,
    # then restore original order after inference.
    order = sorted(range(len(prepared)), key=lambda i: len(prepared[i]["fs_input_ids"]))
    records_by_pos: list[dict[str, torch.Tensor] | None] = [None] * len(prepared)

    total_prob_sum = 0.0
    total_target_tokens = 0
    processed = 0
    t0 = time.time()

    for start in range(0, len(order), batch_size):
        batch_positions = order[start : start + batch_size]
        batch_items = [prepared[pos] for pos in batch_positions]
        max_len = max(len(item["fs_input_ids"]) for item in batch_items)

        input_ids = torch.full(
            (len(batch_items), max_len),
            int(pad_token_id),
            dtype=torch.long,
            device=device,
        )
        attention_mask = torch.zeros(
            (len(batch_items), max_len),
            dtype=torch.long,
            device=device,
        )
        for b, item in enumerate(batch_items):
            seq = item["fs_input_ids"]
            seq_len = len(seq)
            input_ids[b, :seq_len] = torch.tensor(seq, dtype=torch.long, device=device)
            attention_mask[b, :seq_len] = 1

        outputs = model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
        logits = outputs.logits

        for b, (pos, item) in enumerate(zip(batch_positions, batch_items)):
            fs_prompt_len = item["fs_prompt_len"]
            target_ids = item["target_ids"]
            target_len = len(target_ids)

            # Logit at position (fs_prompt_len - 1 + j) predicts target_ids[j].
            target_logits = logits[
                b,
                fs_prompt_len - 1 : fs_prompt_len - 1 + target_len,
                :,
            ].float()
            log_probs = F.log_softmax(target_logits, dim=-1)
            target_tensor = torch.tensor(target_ids, dtype=torch.long, device=device)
            q0_fp32 = log_probs.gather(-1, target_tensor.unsqueeze(-1)).squeeze(-1).exp()
            q0_fp16 = q0_fp32.to(dtype=torch.float16).cpu()

            assert q0_fp16.shape == (target_len,)
            assert torch.isfinite(q0_fp16).all(), f"Non-finite q0_probs on row {item['orig_idx']}"

            total_prob_sum += float(q0_fp32.sum().item())
            total_target_tokens += target_len

            records_by_pos[pos] = {
                "prompt_zs_ids": torch.tensor(item["prompt_zs_ids"], dtype=torch.int32),
                "target_ids": torch.tensor(target_ids, dtype=torch.int32),
                "q0_probs": q0_fp16,
            }

        processed += len(batch_items)
        if log_every > 0 and (processed % log_every < batch_size or processed == len(order)):
            elapsed = time.time() - t0
            rate = processed / max(elapsed, 1e-6)
            mean_q0 = total_prob_sum / max(total_target_tokens, 1)
            print(
                f"[cache_q0] {processed}/{len(order)} examples "
                f"({rate:.1f} ex/s, mean_q0={mean_q0:.4f})",
                flush=True,
            )

    records = [rec for rec in records_by_pos if rec is not None]
    stats = {
        "n_input_examples": len(examples),
        "n_examples_saved": len(records),
        "n_skipped_target_len": n_skipped_target_len,
        "n_skipped_fs_len": n_skipped_fs_len,
        "total_target_tokens": total_target_tokens,
        "mean_q0": total_prob_sum / max(total_target_tokens, 1),
    }
    return records, stats


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Precompute frozen 4-shot target-token probabilities q_0 for DFT-Bridge."
    )
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--output_path", type=str, default="data_cache/numinamath_q0_20k.pt")
    parser.add_argument("--n_samples", type=int, default=20000)
    parser.add_argument("--max_chars", type=int, default=3500)
    parser.add_argument("--max_target_tokens", type=int, default=1024)
    parser.add_argument("--max_fs_seq_len", type=int, default=4096)
    parser.add_argument("--n_exemplars", type=int, default=4)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--batch_size", type=int, default=4)
    parser.add_argument(
        "--device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    parser.add_argument(
        "--dtype",
        type=str,
        default="bfloat16",
        choices=sorted(DTYPE_MAP.keys()),
    )
    parser.add_argument("--log_every", type=int, default=500)
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype, device)

    print(
        f"[cache_q0] Loading tokenizer & model={args.model_id} on {device} ({dtype})",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype)
    model.to(device)
    model.eval()

    print(
        f"[cache_q0] Loading {args.n_exemplars} math exemplars and "
        f"{args.n_samples} decontaminated NuminaMath-CoT examples (seed={args.seed})",
        flush=True,
    )
    exemplars = load_math_exemplars(n_exemplars=args.n_exemplars)
    examples = load_numinamath_train(
        n_samples=args.n_samples,
        max_chars=args.max_chars,
        seed=args.seed,
        exemplars=exemplars,
    )

    records, stats = build_q0_cache(
        model=model,
        tokenizer=tokenizer,
        examples=examples,
        exemplars=exemplars,
        max_target_tokens=args.max_target_tokens,
        max_fs_seq_len=args.max_fs_seq_len,
        batch_size=args.batch_size,
        device=device,
        log_every=args.log_every,
    )

    output_path = Path(args.output_path)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "metadata": {
            "model_id": args.model_id,
            "n_samples_requested": args.n_samples,
            "max_chars": args.max_chars,
            "max_target_tokens": args.max_target_tokens,
            "max_fs_seq_len": args.max_fs_seq_len,
            "n_exemplars": args.n_exemplars,
            "seed": args.seed,
            "eos_token_id": int(tokenizer.eos_token_id),
            "exemplar_indices": [ex.get("dataset_index") for ex in exemplars],
            **stats,
        },
        "records": records,
    }
    torch.save(payload, output_path)
    print(f"[cache_q0] Saved {len(records)} cached examples to {output_path}", flush=True)
    print(f"[cache_q0] Stats: {stats}", flush=True)


if __name__ == "__main__":
    main()
