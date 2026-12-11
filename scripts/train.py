"""Full-parameter bfloat16 AdamW trainer for SFT vs. DFT vs. DFT-Bridge."""

from __future__ import annotations

import argparse
import json
import math
import random
import sys
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.losses import VALID_LOSS_MODES, compute_weighted_sft_loss

DTYPE_MAP = {
    "bfloat16": torch.bfloat16,
    "float16": torch.float16,
    "float32": torch.float32,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def resolve_dtype(dtype_name: str, device: torch.device) -> torch.dtype:
    if dtype_name not in DTYPE_MAP:
        raise ValueError(f"Unsupported dtype {dtype_name!r}; choose from {sorted(DTYPE_MAP)}.")
    dtype = DTYPE_MAP[dtype_name]
    if device.type == "cpu" and dtype == torch.float16:
        return torch.float32
    return dtype


def collate_cached_batch(
    records: Sequence[Mapping[str, torch.Tensor]],
    pad_token_id: int,
) -> dict[str, torch.Tensor]:
    """Collate cached ``(prompt_zs_ids, target_ids, q0_probs)`` records into right-padded tensors."""
    batch_size = len(records)
    seqs: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    max_len = 0

    for rec in records:
        prompt_ids = rec["prompt_zs_ids"].to(dtype=torch.long)
        target_ids = rec["target_ids"].to(dtype=torch.long)
        q0_target = rec["q0_probs"].to(dtype=torch.float32)

        if target_ids.numel() != q0_target.numel():
            raise ValueError(
                f"Mismatched target_ids ({target_ids.numel()}) and q0_probs ({q0_target.numel()})."
            )

        input_ids = torch.cat([prompt_ids, target_ids], dim=0)
        labels = torch.cat(
            [torch.full((prompt_ids.numel(),), -100, dtype=torch.long), target_ids],
            dim=0,
        )
        q0_full = torch.cat(
            [torch.zeros(prompt_ids.numel(), dtype=torch.float32), q0_target],
            dim=0,
        )
        seqs.append((input_ids, labels, q0_full))
        if input_ids.numel() > max_len:
            max_len = input_ids.numel()

    batch_input_ids = torch.full((batch_size, max_len), int(pad_token_id), dtype=torch.long)
    batch_attention_mask = torch.zeros((batch_size, max_len), dtype=torch.long)
    batch_labels = torch.full((batch_size, max_len), -100, dtype=torch.long)
    batch_q0 = torch.zeros((batch_size, max_len), dtype=torch.float32)

    for b, (inp, lab, q0) in enumerate(seqs):
        seq_len = inp.numel()
        batch_input_ids[b, :seq_len] = inp
        batch_attention_mask[b, :seq_len] = 1
        batch_labels[b, :seq_len] = lab
        batch_q0[b, :seq_len] = q0

    return {
        "input_ids": batch_input_ids,
        "attention_mask": batch_attention_mask,
        "labels": batch_labels,
        "q0_probs": batch_q0,
    }


def cosine_lr_multiplier(step: int, total_steps: int, warmup_steps: int) -> float:
    """Linear warmup from 0 -> 1 followed by cosine decay 1 -> 0."""
    if total_steps <= 1:
        return 1.0
    if warmup_steps > 0 and step < warmup_steps:
        return float(step + 1) / float(warmup_steps)
    decay_steps = max(total_steps - warmup_steps, 1)
    progress = min(max(step - warmup_steps, 0) / float(decay_steps), 1.0)
    return 0.5 * (1.0 + math.cos(math.pi * progress))


def build_optimizer(
    model: torch.nn.Module,
    lr: float,
    weight_decay: float,
) -> torch.optim.AdamW:
    """Create full-parameter AdamW with weight decay disabled on biases and norms."""
    decay_params: list[torch.nn.Parameter] = []
    no_decay_params: list[torch.nn.Parameter] = []
    for name, param in model.named_parameters():
        if not param.requires_grad:
            continue
        if param.ndim < 2 or "norm" in name.lower() or name.endswith(".bias"):
            no_decay_params.append(param)
        else:
            decay_params.append(param)

    param_groups = [
        {"params": decay_params, "weight_decay": weight_decay},
        {"params": no_decay_params, "weight_decay": 0.0},
    ]
    return torch.optim.AdamW(param_groups, lr=lr, betas=(0.9, 0.999), eps=1e-8)


def train_loop(
    model: torch.nn.Module,
    records: Sequence[Mapping[str, torch.Tensor]],
    *,
    pad_token_id: int,
    mode: str,
    output_dir: Path,
    lr: float = 2e-5,
    weight_decay: float = 0.01,
    max_grad_norm: float = 1.0,
    global_batch_size: int = 64,
    micro_batch_size: int = 4,
    epochs: int = 2,
    warmup_ratio: float = 0.05,
    seed: int = 42,
    log_every: int = 10,
    max_steps: int = -1,
    gradient_checkpointing: bool = True,
    device: torch.device | str = "cpu",
    tokenizer: Any | None = None,
    save_final: bool = True,
) -> list[dict[str, Any]]:
    """Run deterministic full-parameter training over cached records."""
    if mode not in VALID_LOSS_MODES:
        raise ValueError(f"Unsupported mode {mode!r}; choose from {sorted(VALID_LOSS_MODES)}.")
    if global_batch_size % micro_batch_size != 0:
        raise ValueError(
            f"global_batch_size ({global_batch_size}) must be divisible by "
            f"micro_batch_size ({micro_batch_size})."
        )
    if len(records) < global_batch_size:
        raise ValueError(
            f"Dataset has {len(records)} examples, fewer than global_batch_size={global_batch_size}."
        )

    set_seed(seed)
    device = torch.device(device)
    model.to(device)
    if hasattr(model, "config"):
        model.config.use_cache = False
    if gradient_checkpointing and hasattr(model, "gradient_checkpointing_enable"):
        model.gradient_checkpointing_enable()
    model.train()

    grad_accum_steps = global_batch_size // micro_batch_size
    steps_per_epoch = len(records) // global_batch_size
    total_steps = steps_per_epoch * epochs
    if max_steps > 0:
        total_steps = min(total_steps, max_steps)
    warmup_steps = max(1, int(total_steps * warmup_ratio)) if warmup_ratio > 0 and total_steps > 1 else 0

    optimizer = build_optimizer(model, lr=lr, weight_decay=weight_decay)

    output_dir.mkdir(parents=True, exist_ok=True)
    telemetry_path = output_dir / "train_metrics.jsonl"
    if telemetry_path.exists():
        telemetry_path.unlink()

    telemetry_rows: list[dict[str, Any]] = []
    global_step = 0

    for epoch in range(epochs):
        if global_step >= total_steps:
            break

        gen = torch.Generator()
        gen.manual_seed(seed + epoch)
        perm = torch.randperm(len(records), generator=gen).tolist()

        for step_idx in range(steps_per_epoch):
            if global_step >= total_steps:
                break

            step_start = time.time()
            batch_start = step_idx * global_batch_size
            step_indices = perm[batch_start : batch_start + global_batch_size]

            # Build micro-batches and compute exact total supervised target tokens across
            # the full global batch so gradient accumulation matches a single global batch.
            micro_batches: list[dict[str, torch.Tensor]] = []
            micro_token_counts: list[int] = []
            for mb_idx in range(grad_accum_steps):
                mb_slice = step_indices[
                    mb_idx * micro_batch_size : (mb_idx + 1) * micro_batch_size
                ]
                mb = collate_cached_batch([records[i] for i in mb_slice], pad_token_id=pad_token_id)
                n_tok = int((mb["labels"][:, 1:] != -100).sum().item())
                micro_batches.append(mb)
                micro_token_counts.append(n_tok)

            step_total_tokens = max(sum(micro_token_counts), 1)
            optimizer.zero_grad(set_to_none=True)

            agg_loss = 0.0
            agg_metrics = {
                "nll_unweighted": 0.0,
                "mean_p_zs": 0.0,
                "mean_q0": 0.0,
                "mean_weight": 0.0,
                "frac_weight_lt_005": 0.0,
            }

            for mb, mb_tokens in zip(micro_batches, micro_token_counts):
                if mb_tokens == 0:
                    continue
                input_ids = mb["input_ids"].to(device, non_blocking=True)
                attention_mask = mb["attention_mask"].to(device, non_blocking=True)
                labels = mb["labels"].to(device, non_blocking=True)
                q0_probs = mb["q0_probs"].to(device, non_blocking=True)

                outputs = model(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    use_cache=False,
                )
                mb_loss, mb_metrics = compute_weighted_sft_loss(
                    logits=outputs.logits,
                    labels=labels,
                    q0_probs=q0_probs,
                    mode=mode,
                )
                token_weight = float(mb_tokens) / float(step_total_tokens)
                (mb_loss * token_weight).backward()

                agg_loss += float(mb_loss.detach().item()) * token_weight
                for k in agg_metrics:
                    agg_metrics[k] += mb_metrics[k] * token_weight

            grad_norm = float(
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_grad_norm).item()
            )
            lr_mult = cosine_lr_multiplier(global_step, total_steps, warmup_steps)
            current_lr = lr * lr_mult
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            optimizer.step()
            global_step += 1
            step_time = time.time() - step_start

            should_log = (
                global_step == 1
                or global_step == total_steps
                or (log_every > 0 and global_step % log_every == 0)
            )
            if should_log:
                row = {
                    "step": global_step,
                    "epoch": round(epoch + (step_idx + 1) / float(steps_per_epoch), 4),
                    "mode": mode,
                    "lr": current_lr,
                    "loss": agg_loss,
                    **agg_metrics,
                    "grad_norm": grad_norm,
                    "tokens": step_total_tokens,
                    "step_time_sec": round(step_time, 3),
                }
                telemetry_rows.append(row)
                with telemetry_path.open("a", encoding="utf-8") as fh:
                    fh.write(json.dumps(row) + "\n")
                print(
                    f"[train:{mode}] step={global_step}/{total_steps} "
                    f"epoch={row['epoch']:.2f} lr={current_lr:.2e} "
                    f"loss={agg_loss:.4f} nll={agg_metrics['nll_unweighted']:.4f} "
                    f"p_zs={agg_metrics['mean_p_zs']:.3f} q0={agg_metrics['mean_q0']:.3f} "
                    f"w={agg_metrics['mean_weight']:.3f} w<0.05={agg_metrics['frac_weight_lt_005']:.3f} "
                    f"gnorm={grad_norm:.2f} ({step_time:.2f}s)",
                    flush=True,
                )

    if save_final:
        final_dir = output_dir / "final"
        final_dir.mkdir(parents=True, exist_ok=True)
        if hasattr(model, "save_pretrained"):
            model.save_pretrained(final_dir)
        else:
            torch.save(model.state_dict(), final_dir / "model.pt")
        if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
            tokenizer.save_pretrained(final_dir)
        print(f"[train:{mode}] Saved final checkpoint to {final_dir}", flush=True)

    return telemetry_rows


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Full-parameter bfloat16 trainer for SFT, DFT, and DFT-Bridge."
    )
    parser.add_argument("--model_id", type=str, default="Qwen/Qwen3-1.7B-Base")
    parser.add_argument("--cache_path", type=str, required=True)
    parser.add_argument("--mode", type=str, required=True, choices=sorted(VALID_LOSS_MODES))
    parser.add_argument("--output_dir", type=str, required=True)
    parser.add_argument("--lr", type=float, default=2e-5)
    parser.add_argument("--weight_decay", type=float, default=0.01)
    parser.add_argument("--max_grad_norm", type=float, default=1.0)
    parser.add_argument("--global_batch_size", type=int, default=64)
    parser.add_argument("--micro_batch_size", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--warmup_ratio", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_every", type=int, default=10)
    parser.add_argument("--max_steps", type=int, default=-1)
    parser.add_argument(
        "--gradient_checkpointing",
        action=argparse.BooleanOptionalAction,
        default=True,
    )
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
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype, device)

    print(
        f"[train:{args.mode}] Loading cache from {args.cache_path}",
        flush=True,
    )
    payload = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    records = payload["records"]
    cache_meta = payload.get("metadata", {})
    print(
        f"[train:{args.mode}] Loaded {len(records)} cached records "
        f"(cache model={cache_meta.get('model_id')}, mean_q0={cache_meta.get('mean_q0')})",
        flush=True,
    )

    tokenizer = AutoTokenizer.from_pretrained(args.model_id)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model = AutoModelForCausalLM.from_pretrained(args.model_id, torch_dtype=dtype)

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "train_config.json").open("w", encoding="utf-8") as fh:
        json.dump(
            {
                **vars(args),
                "resolved_dtype": str(dtype),
                "n_records": len(records),
                "cache_metadata": cache_meta,
            },
            fh,
            indent=2,
        )

    train_loop(
        model=model,
        records=records,
        pad_token_id=int(tokenizer.pad_token_id),
        mode=args.mode,
        output_dir=output_dir,
        lr=args.lr,
        weight_decay=args.weight_decay,
        max_grad_norm=args.max_grad_norm,
        global_batch_size=args.global_batch_size,
        micro_batch_size=args.micro_batch_size,
        epochs=args.epochs,
        warmup_ratio=args.warmup_ratio,
        seed=args.seed,
        log_every=args.log_every,
        max_steps=args.max_steps,
        gradient_checkpointing=args.gradient_checkpointing,
        device=device,
        tokenizer=tokenizer,
        save_final=True,
    )


if __name__ == "__main__":
    main()
