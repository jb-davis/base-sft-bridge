"""Unified evaluation harness for MATH-500, AMC23, MinervaMath, and MMLU-Pro."""

from __future__ import annotations

import argparse
import gc
import importlib
import json
import math
import os
import random
import re
import shutil
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from typing import Any, Mapping, Sequence

os.environ.setdefault("USE_TF", "0")
os.environ.setdefault("USE_FLAX", "0")

import torch
from datasets import load_dataset
from transformers import AutoModelForCausalLM, AutoTokenizer

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.data import load_math_exemplars
from src.eval_utils import (
    count_unique_boxed,
    format_mmlu_pro_question,
    grade_math_samples_for_item,
    grade_mmlu_pro_response,
    summarize_multisample_results,
)
from src.formatting import (
    FEW_SHOT_STOP_SEQUENCES,
    build_few_shot_prefix,
    format_prompt_suffix,
    format_zero_shot_prompt,
)

SUPPORTED_BENCHMARKS = ("math500", "amc23", "minervamath", "mmlu_pro")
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


def _load_split_dynamic(dataset_id: str, preferred_split: str = "test") -> Any:
    try:
        return load_dataset(dataset_id, split=preferred_split)
    except ValueError:
        ds_dict = load_dataset(dataset_id)
        first_split = next(iter(ds_dict.keys()))
        return ds_dict[first_split]


def _pick_column(columns: Sequence[str], candidates: Sequence[str]) -> str:
    col_set = set(columns)
    for name in candidates:
        if name in col_set:
            return name
    raise KeyError(f"None of {candidates} found in dataset columns {sorted(col_set)}.")


def select_stratified_mmlu_pro(
    dataset: Any,
    limit: int = 500,
    seed: int = 42,
) -> list[dict[str, Any]]:
    """Select a deterministic category-stratified subset of ``TIGER-Lab/MMLU-Pro``."""
    n_total = len(dataset)
    if limit <= 0 or limit >= n_total:
        return [dict(dataset[i]) for i in range(n_total)]

    by_category: dict[str, list[int]] = defaultdict(list)
    categories = dataset["category"]
    for idx, cat in enumerate(categories):
        by_category[str(cat)].append(idx)

    rng = random.Random(seed)
    sorted_cats = sorted(by_category.keys())
    for cat in sorted_cats:
        rng.shuffle(by_category[cat])

    # Largest-remainder proportional allocation so total == limit exactly.
    exact_quotas = {cat: (len(by_category[cat]) * limit) / float(n_total) for cat in sorted_cats}
    counts = {cat: min(len(by_category[cat]), int(exact_quotas[cat])) for cat in sorted_cats}
    remainder = limit - sum(counts.values())

    ranked_remainders = sorted(
        sorted_cats,
        key=lambda c: (exact_quotas[c] - counts[c], c),
        reverse=True,
    )
    for cat in ranked_remainders:
        if remainder <= 0:
            break
        if counts[cat] < len(by_category[cat]):
            counts[cat] += 1
            remainder -= 1

    selected_indices: list[int] = []
    for cat in sorted_cats:
        selected_indices.extend(by_category[cat][: counts[cat]])
    selected_indices.sort()
    return [dict(dataset[i]) for i in selected_indices]


def load_mmlu_pro_exemplars(n_exemplars: int = 4) -> list[dict[str, str]]:
    """Load deterministic distinct-category CoT exemplars from ``TIGER-Lab/MMLU-Pro`` validation."""
    if n_exemplars <= 0:
        return []
    val = _load_split_dynamic("TIGER-Lab/MMLU-Pro", preferred_split="validation")
    chosen: list[dict[str, str]] = []
    seen_cats: set[str] = set()

    def _make_exemplar(row: Mapping[str, Any]) -> dict[str, str] | None:
        cot = str(row.get("cot_content", "")).strip()
        if cot.startswith("A:"):
            cot = cot[2:].strip()
        ans = str(row.get("answer", "")).strip().upper()
        options = row.get("options") or []
        question = str(row.get("question", "")).strip()
        if not question or not cot or not ans or not options:
            return None
        return {
            "question": format_mmlu_pro_question(question, options),
            "reasoning": cot,
            "answer": ans,
        }

    # First pass: prefer distinct categories with concise CoT
    for row in val:
        cat = str(row.get("category", ""))
        if cat in seen_cats:
            continue
        ex = _make_exemplar(row)
        if ex is not None and len(ex["reasoning"]) <= 1200:
            chosen.append(ex)
            seen_cats.add(cat)
            if len(chosen) >= n_exemplars:
                return chosen

    # Fallback pass if more exemplars needed
    for row in val:
        ex = _make_exemplar(row)
        if ex is not None and ex not in chosen:
            chosen.append(ex)
            if len(chosen) >= n_exemplars:
                return chosen

    return chosen


def load_benchmark_items(
    benchmark: str,
    *,
    mmlu_limit: int = 500,
    seed: int = 42,
    max_items: int = -1,
) -> list[dict[str, Any]]:
    """Load standardized evaluation items for the requested benchmark."""
    if benchmark == "math500":
        ds = _load_split_dynamic("HuggingFaceH4/MATH-500", preferred_split="test")
        q_col = _pick_column(ds.column_names, ("problem", "question"))
        a_col = _pick_column(ds.column_names, ("answer",))
        items = [
            {
                "id": str(row.get("unique_id", idx)),
                "question": str(row[q_col]).strip(),
                "gold": str(row[a_col]).strip(),
                "subject": str(row.get("subject", "")),
                "level": row.get("level"),
            }
            for idx, row in enumerate(ds)
        ]
    elif benchmark == "amc23":
        ds = _load_split_dynamic("math-ai/amc23", preferred_split="test")
        q_col = _pick_column(ds.column_names, ("problem", "question"))
        a_col = _pick_column(ds.column_names, ("answer",))
        items = [
            {
                "id": str(row.get("id", idx)),
                "question": str(row[q_col]).strip(),
                "gold": str(row[a_col]).strip(),
            }
            for idx, row in enumerate(ds)
        ]
    elif benchmark == "minervamath":
        ds = _load_split_dynamic("math-ai/minervamath", preferred_split="test")
        q_col = _pick_column(ds.column_names, ("problem", "question"))
        a_col = _pick_column(ds.column_names, ("answer",))
        items = [
            {
                "id": str(row.get("id", idx)),
                "question": str(row[q_col]).strip(),
                "gold": str(row[a_col]).strip(),
            }
            for idx, row in enumerate(ds)
        ]
    elif benchmark == "mmlu_pro":
        ds = _load_split_dynamic("TIGER-Lab/MMLU-Pro", preferred_split="test")
        rows = select_stratified_mmlu_pro(ds, limit=mmlu_limit, seed=seed)
        items = [
            {
                "id": str(row.get("question_id", idx)),
                "question": format_mmlu_pro_question(str(row["question"]), row["options"]),
                "gold": str(row["answer"]).strip().upper(),
                "num_options": len(row["options"]),
                "category": str(row.get("category", "")),
            }
            for idx, row in enumerate(rows)
        ]
    else:
        raise ValueError(
            f"Unsupported benchmark {benchmark!r}; expected one of {SUPPORTED_BENCHMARKS}."
        )

    if max_items > 0:
        items = items[:max_items]
    return items


def _clean_generated_text(
    text: str,
    stop_sequences: Sequence[str] = FEW_SHOT_STOP_SEQUENCES,
) -> str:
    """Trim generated text at the earliest stop sequence so extra few-shot turns are stripped."""
    cut_idx: int | None = None
    for seq in stop_sequences:
        if not seq:
            continue
        idx = text.find(seq)
        if idx != -1 and (cut_idx is None or idx < cut_idx):
            cut_idx = idx
    if cut_idx is not None:
        text = text[:cut_idx]
    return text.strip()


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _count_valid_gen_tokens(token_ids: Sequence[int], tokenizer: Any) -> int:
    """Count generated tokens up to (excluding) EOS or PAD, matching HF and vLLM identically."""
    eos_id = getattr(tokenizer, "eos_token_id", None)
    pad_id = getattr(tokenizer, "pad_token_id", None)
    count = 0
    for tid in token_ids:
        if eos_id is not None and tid == eos_id:
            break
        if pad_id is not None and tid == pad_id:
            break
        count += 1
    return count


@torch.inference_mode()
def generate_responses_batched(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    n_samples: int = 1,
    temperature: float = 0.0,
    top_p: float = 0.95,
    max_new_tokens: int = 1024,
    batch_size: int = 16,
    stop_strings: Sequence[str] | None = FEW_SHOT_STOP_SEQUENCES,
    device: torch.device | str = "cpu",
) -> list[list[tuple[str, int]]]:
    """Generate ``n_samples`` completions per prompt using left-padded batching."""
    if not _is_strict_int(n_samples) or n_samples < 1:
        raise ValueError(f"n_samples must be an integer >= 1, got {n_samples!r}.")
    if n_samples > 1 and temperature <= 0.0:
        raise ValueError(f"temperature must be > 0.0 when n_samples > 1, got {temperature}.")
    if not prompts:
        return []

    device = torch.device(device)
    model.eval()
    orig_padding_side = tokenizer.padding_side
    tokenizer.padding_side = "left"

    do_sample = (n_samples > 1) or (temperature > 0.0)
    results: list[list[tuple[str, int]]] = [[] for _ in prompts]

    # Expand (prompt_idx, sample_idx) jobs so even n_samples=16 runs efficiently in batches.
    jobs: list[tuple[int, str]] = []
    for idx, prompt in enumerate(prompts):
        for _ in range(n_samples):
            jobs.append((idx, prompt))

    active_stops = list(stop_strings) if stop_strings else []
    gen_kwargs: dict[str, Any] = {
        "max_new_tokens": max_new_tokens,
        "do_sample": do_sample,
        "pad_token_id": int(tokenizer.pad_token_id),
        "eos_token_id": int(tokenizer.eos_token_id),
    }
    if active_stops:
        gen_kwargs["stop_strings"] = active_stops
        gen_kwargs["tokenizer"] = tokenizer
    if do_sample:
        gen_kwargs["temperature"] = temperature
        gen_kwargs["top_p"] = top_p

    try:
        for start in range(0, len(jobs), batch_size):
            batch_jobs = jobs[start : start + batch_size]
            batch_prompts = [p for _, p in batch_jobs]

            enc = tokenizer(
                batch_prompts,
                return_tensors="pt",
                padding=True,
                add_special_tokens=True,
            )
            enc = {k: v.to(device) for k, v in enc.items()}
            prompt_padded_len = enc["input_ids"].shape[1]

            try:
                out_ids = model.generate(**enc, **gen_kwargs)
            except TypeError:
                # Fallback for models/tokenizers that do not support stop_strings kwarg
                fallback_kwargs = {
                    k: v for k, v in gen_kwargs.items() if k not in {"stop_strings", "tokenizer"}
                }
                out_ids = model.generate(**enc, **fallback_kwargs)

            for row_i, (prompt_idx, _) in enumerate(batch_jobs):
                gen_ids = out_ids[row_i, prompt_padded_len:].tolist()
                # Count non-pad generated tokens up to EOS
                valid_ids: list[int] = []
                for tid in gen_ids:
                    if tid == tokenizer.eos_token_id:
                        break
                    if tid == tokenizer.pad_token_id:
                        break
                    valid_ids.append(tid)
                text = tokenizer.decode(valid_ids, skip_special_tokens=True)
                results[prompt_idx].append(
                    (_clean_generated_text(text, active_stops), len(valid_ids))
                )
    finally:
        tokenizer.padding_side = orig_padding_side

    return results


def _import_vllm() -> tuple[Any, Any]:
    """Lazily import ``LLM`` and ``SamplingParams`` from ``vllm``."""
    try:
        from vllm import LLM, SamplingParams
    except ImportError as exc:
        raise RuntimeError(
            "vLLM is not installed; run inside the container or omit --use_vllm."
        ) from exc
    return LLM, SamplingParams


def create_vllm_engine(
    model_path: str,
    *,
    dtype: str = "bfloat16",
    tensor_parallel_size: int = 1,
    gpu_memory_utilization: float = 0.90,
    max_model_len: int | None = None,
    trust_remote_code: bool = True,
) -> Any:
    """Initialize a single offline ``vllm.LLM`` engine for reuse across benchmarks."""
    if not _is_strict_int(tensor_parallel_size) or tensor_parallel_size < 1:
        raise ValueError(
            f"tensor_parallel_size must be an integer >= 1, got {tensor_parallel_size!r}."
        )
    if (
        isinstance(gpu_memory_utilization, bool)
        or not math.isfinite(float(gpu_memory_utilization))
        or not (0.0 < float(gpu_memory_utilization) <= 1.0)
    ):
        raise ValueError(
            f"gpu_memory_utilization must be finite and in (0, 1], got {gpu_memory_utilization!r}."
        )
    if max_model_len is not None and (not _is_strict_int(max_model_len) or max_model_len < 1):
        raise ValueError(
            f"max_model_len must be an integer >= 1 when set, got {max_model_len!r}."
        )

    LLM, _ = _import_vllm()
    llm_kwargs: dict[str, Any] = {
        "model": model_path,
        "tokenizer": model_path,
        "dtype": dtype,
        "tensor_parallel_size": tensor_parallel_size,
        "gpu_memory_utilization": float(gpu_memory_utilization),
        "trust_remote_code": trust_remote_code,
    }
    if max_model_len is not None:
        llm_kwargs["max_model_len"] = max_model_len
    return LLM(**llm_kwargs)


def shutdown_vllm_engine(llm: Any | None = None) -> None:
    """Tear down a vLLM V1/V0 engine cleanly and release distributed / CUDA resources."""
    if llm is not None:
        engine = getattr(llm, "llm_engine", None)
        if engine is not None:
            # vLLM V1 exposes engine_core.shutdown(); V0 multiproc/TP exposes model_executor.shutdown().
            for attr_name in ("engine_core", "model_executor"):
                handle = getattr(engine, attr_name, None)
                shutdown_fn = getattr(handle, "shutdown", None) if handle is not None else None
                if callable(shutdown_fn):
                    try:
                        shutdown_fn()
                    except Exception:
                        pass
        del engine, llm

    # Collect cyclic engine references before destroying distributed state.
    gc.collect()

    called: set[str] = set()
    for mod_name in ("vllm.distributed.parallel_state", "vllm.distributed"):
        try:
            mod = importlib.import_module(mod_name)
        except Exception:
            continue
        for fn_name in ("destroy_model_parallel", "destroy_distributed_environment"):
            if fn_name in called:
                continue
            fn = getattr(mod, fn_name, None)
            if callable(fn):
                called.add(fn_name)
                try:
                    fn()
                except Exception:
                    pass
        if len(called) == 2:
            break

    try:
        if torch.distributed.is_available() and torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
    except Exception:
        pass

    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()


def generate_responses_vllm(
    llm: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    *,
    n_samples: int = 1,
    temperature: float = 0.0,
    top_p: float = 0.95,
    max_new_tokens: int = 1024,
    seed: int | None = None,
    stop_strings: Sequence[str] | None = None,
    use_tqdm: bool = True,
) -> list[list[tuple[str, int]]]:
    """Generate ``n_samples`` completions per prompt via an existing ``vllm.LLM`` engine.

    Tokenizes prompts with ``add_special_tokens=True`` and passes explicit
    ``prompt_token_ids`` so BOS/special tokens match the Hugging Face path bit-for-bit.
    """
    if not _is_strict_int(n_samples) or n_samples < 1:
        raise ValueError(f"n_samples must be an integer >= 1, got {n_samples!r}.")
    if not _is_strict_int(max_new_tokens) or max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be an integer >= 1, got {max_new_tokens!r}.")
    if n_samples > 1 and temperature <= 0.0:
        raise ValueError(f"temperature must be > 0.0 when n_samples > 1, got {temperature}.")
    if not prompts:
        return []

    _, SamplingParams = _import_vllm()

    active_stops = list(stop_strings) if stop_strings else []
    stop_arg = active_stops if active_stops else None

    def _build_sampling_params(max_tok: int) -> Any:
        if n_samples == 1 and temperature <= 0.0:
            return SamplingParams(
                n=1,
                temperature=0.0,
                max_tokens=max_tok,
                stop=stop_arg,
            )
        return SamplingParams(
            n=n_samples,
            temperature=temperature,
            top_p=top_p,
            max_tokens=max_tok,
            seed=seed,
            stop=stop_arg,
        )

    prompt_id_list = [
        list(tokenizer.encode(prompt, add_special_tokens=True))
        for prompt in prompts
    ]
    prompt_inputs = [{"prompt_token_ids": ids} for ids in prompt_id_list]

    # Guard against prompts exceeding the engine's max_model_len; clamp per-prompt max_tokens
    # when prompt_len < max_model_len < prompt_len + max_new_tokens so a single long prompt
    # does not crash the entire benchmark.
    engine_max_model_len = getattr(
        getattr(getattr(llm, "llm_engine", None), "model_config", None),
        "max_model_len",
        None,
    )
    sampling_params_arg: Any
    if _is_strict_int(engine_max_model_len) and engine_max_model_len > 0:
        per_prompt_max: list[int] = []
        needs_clamp = False
        for p_idx, ids in enumerate(prompt_id_list):
            p_len = len(ids)
            if p_len >= engine_max_model_len:
                raise ValueError(
                    f"Prompt {p_idx} has {p_len} tokens >= max_model_len={engine_max_model_len}; "
                    f"increase --max_model_len or disable --few_shot."
                )
            remaining = engine_max_model_len - p_len
            if remaining < max_new_tokens:
                needs_clamp = True
                per_prompt_max.append(remaining)
            else:
                per_prompt_max.append(max_new_tokens)
        if needs_clamp:
            sampling_params_arg = [_build_sampling_params(mt) for mt in per_prompt_max]
        else:
            sampling_params_arg = _build_sampling_params(max_new_tokens)
    else:
        sampling_params_arg = _build_sampling_params(max_new_tokens)

    request_outputs = llm.generate(prompt_inputs, sampling_params_arg, use_tqdm=use_tqdm)
    if len(request_outputs) != len(prompts):
        raise ValueError(
            f"vLLM returned {len(request_outputs)} outputs for {len(prompts)} prompts."
        )

    results: list[list[tuple[str, int]]] = []
    for req_idx, req_out in enumerate(request_outputs):
        candidates = list(req_out.outputs)
        if len(candidates) != n_samples:
            raise ValueError(
                f"vLLM prompt {req_idx} returned {len(candidates)} samples, expected {n_samples}."
            )
        item_samples: list[tuple[str, int]] = []
        for cand in candidates:
            raw_text = str(cand.text)
            cleaned = _clean_generated_text(raw_text, active_stops)
            tok_ids = getattr(cand, "token_ids", None)
            if tok_ids is not None:
                n_tok = _count_valid_gen_tokens(tok_ids, tokenizer)
            else:
                n_tok = len(tokenizer.encode(cleaned, add_special_tokens=False))
            item_samples.append((cleaned, int(n_tok)))
        results.append(item_samples)

    return results


def evaluate_benchmark(
    model: Any,
    tokenizer: Any,
    benchmark: str,
    items: Sequence[Mapping[str, Any]],
    *,
    few_shot: bool = False,
    math_exemplars: Sequence[Mapping[str, str]] = (),
    mmlu_exemplars: Sequence[Mapping[str, str]] = (),
    n_samples: int = 1,
    temperature: float = 0.6,
    top_p: float = 0.95,
    max_new_tokens: int = 1024,
    batch_size: int = 16,
    seed: int | None = None,
    device: torch.device | str = "cpu",
    predictions_path: Path | None = None,
    vllm_engine: Any | None = None,
) -> dict[str, Any]:
    """Run generation + grading on a single benchmark and optionally save per-item JSONL."""
    if not _is_strict_int(n_samples) or n_samples < 1:
        raise ValueError(f"n_samples must be an integer >= 1, got {n_samples!r}.")
    if vllm_engine is None and model is None:
        raise ValueError("Either model or vllm_engine must be provided to evaluate_benchmark.")

    t0 = time.time()
    if not items:
        if predictions_path is not None:
            predictions_path.parent.mkdir(parents=True, exist_ok=True)
            predictions_path.write_text("", encoding="utf-8")
        agg_empty = summarize_multisample_results([], n_samples=n_samples)
        return {"benchmark": benchmark, **agg_empty, "elapsed_sec": round(time.time() - t0, 2)}

    few_shot_prefix = ""
    if few_shot:
        exemplars = mmlu_exemplars if benchmark == "mmlu_pro" else math_exemplars
        few_shot_prefix = build_few_shot_prefix(exemplars)

    prompts: list[str] = [
        f"{few_shot_prefix}{format_prompt_suffix(item['question'])}"
        if few_shot
        else format_zero_shot_prompt(item["question"])
        for item in items
    ]

    active_stops = list(FEW_SHOT_STOP_SEQUENCES) if few_shot else None
    effective_temperature = temperature if n_samples > 1 else 0.0

    if vllm_engine is not None:
        generations = generate_responses_vllm(
            llm=vllm_engine,
            tokenizer=tokenizer,
            prompts=prompts,
            n_samples=n_samples,
            temperature=effective_temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            seed=seed,
            stop_strings=active_stops,
            use_tqdm=True,
        )
    else:
        generations = generate_responses_batched(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            n_samples=n_samples,
            temperature=effective_temperature,
            top_p=top_p,
            max_new_tokens=max_new_tokens,
            batch_size=batch_size,
            stop_strings=active_stops,
            device=device,
        )

    per_item_records: list[dict[str, Any]] = []
    per_item_graded_samples: list[list[dict[str, Any]]] = []

    for item, samples in zip(items, generations):
        if benchmark == "mmlu_pro":
            graded_samples: list[dict[str, Any]] = []
            for resp_text, n_tok in samples:
                graded = grade_mmlu_pro_response(
                    resp_text,
                    item["gold"],
                    num_options=int(item.get("num_options", 10)),
                    num_gen_tokens=n_tok,
                )
                graded["response"] = resp_text
                graded_samples.append(graded)
        else:
            graded_samples = grade_math_samples_for_item(samples, item["gold"])

        per_item_graded_samples.append(graded_samples)
        item_strict_avg = sum(float(g["strict_correct"]) for g in graded_samples) / len(graded_samples)
        item_lenient_avg = sum(float(g["lenient_correct"]) for g in graded_samples) / len(graded_samples)
        item_boxed_avg = sum(float(g["boxed_valid"]) for g in graded_samples) / len(graded_samples)

        item_record: dict[str, Any] = {
            "id": item["id"],
            "benchmark": benchmark,
            "gold": item["gold"],
            "n_samples": n_samples,
            "acc": item_strict_avg,
            "strict_acc": item_strict_avg,
            "lenient_acc": item_lenient_avg,
            "boxed_valid_rate": item_boxed_avg,
            "samples": graded_samples,
        }
        if n_samples > 1:
            item_record["unique_boxed_count"] = count_unique_boxed(graded_samples)
        per_item_records.append(item_record)

    if predictions_path is not None:
        predictions_path.parent.mkdir(parents=True, exist_ok=True)
        with predictions_path.open("w", encoding="utf-8") as fh:
            for rec in per_item_records:
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    agg = summarize_multisample_results(per_item_graded_samples, n_samples=n_samples)
    summary: dict[str, Any] = {
        "benchmark": benchmark,
        **agg,
        "elapsed_sec": round(time.time() - t0, 2),
    }
    return summary


def render_summary_markdown(output_dir: Path, benchmarks: Sequence[str] = SUPPORTED_BENCHMARKS) -> str:
    """Aggregate all ``{output_dir}/*/summary.json`` files into a unified Markdown table."""
    run_summaries: list[dict[str, Any]] = []
    if output_dir.exists():
        for path in sorted(output_dir.glob("*/summary.json")):
            with path.open("r", encoding="utf-8") as fh:
                run_summaries.append(json.load(fh))

    preferred_order = {
        "base_0shot": 0,
        "base_4shot": 1,
        "sft": 2,
        "dft": 3,
        "dft_bridge": 4,
        "set_nll": 5,
        "norm_sft": 6,
    }
    run_summaries.sort(
        key=lambda r: (preferred_order.get(r.get("run_name", ""), 99), r.get("run_name", ""))
    )

    present_benchmarks = [
        b
        for b in benchmarks
        if any(b in r.get("benchmarks", {}) for r in run_summaries)
    ]
    if not present_benchmarks:
        present_benchmarks = list(benchmarks)

    headers = ["Run", "Mode"]
    for b in present_benchmarks:
        headers.append(f"{b} (strict / lenient / boxed)")
    headers.append("Mean Gen Tokens")

    lines = [
        "# Benchmark Evaluation Summary",
        "",
        "| " + " | ".join(headers) + " |",
        "| " + " | ".join(["---"] * len(headers)) + " |",
    ]

    for run in run_summaries:
        run_name = run.get("run_name", "unknown")
        shot_mode = "4-shot" if run.get("few_shot") else "0-shot"
        b_map = run.get("benchmarks", {})
        row_cells = [run_name, shot_mode]
        tok_vals: list[float] = []
        for b in present_benchmarks:
            if b in b_map:
                m = b_map[b]
                n_s = int(m.get("n_samples", 1))
                boxed_rate = m.get("boxed_valid_rate", m.get("xml_valid_rate", 0.0))
                cell = (
                    f"{100.0 * m['strict_acc']:.1f}% / "
                    f"{100.0 * m['lenient_acc']:.1f}% / "
                    f"{100.0 * boxed_rate:.1f}%"
                )
                if n_s > 1:
                    pass_k = m.get("pass_at_k")
                    if pass_k is None:
                        pass_k = m.get("pass_at_k_strict")
                    if pass_k is not None:
                        cell += f" (avg@{n_s}, pass@{n_s}={100.0 * float(pass_k):.1f}%)"
                    else:
                        cell += f" @{n_s}"
                row_cells.append(cell)
                tok_vals.append(float(m.get("mean_gen_tokens", 0.0)))
            else:
                row_cells.append("—")
        mean_toks = sum(tok_vals) / len(tok_vals) if tok_vals else 0.0
        row_cells.append(f"{mean_toks:.1f}")
        lines.append("| " + " | ".join(row_cells) + " |")

    markdown = "\n".join(lines) + "\n"
    output_dir.mkdir(parents=True, exist_ok=True)
    _atomic_write_text(output_dir / "summary.md", markdown)
    return markdown


def _atomic_write_text(path: Path, text: str) -> None:
    """Atomically write UTF-8 text via a sibling temp file + ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: str | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=path.parent,
            prefix=f".{path.name}.",
            suffix=".tmp",
            delete=False,
        ) as fh:
            tmp_path = fh.name
            fh.write(text)
            fh.flush()
        os.replace(tmp_path, path)
    except BaseException:
        if tmp_path is not None:
            try:
                os.unlink(tmp_path)
            except OSError:
                pass
        raise


def _ensure_local_multimodal_processor_files(model_path: str) -> None:
    """Backfill processor JSONs into a local checkpoint dir from its base model cache.

    Needed for VLM-wrapped base models (e.g., ``google/gemma-3-4b-pt``) where vLLM
    checks ``preprocessor_config.json`` when loading a fine-tuned ``final/`` dir.
    """
    ckpt_dir = Path(model_path)
    if not ckpt_dir.is_dir():
        return
    if (ckpt_dir / "preprocessor_config.json").exists():
        return

    train_cfg_path = ckpt_dir.parent / "train_config.json"
    if not train_cfg_path.is_file():
        return
    try:
        cfg = json.loads(train_cfg_path.read_text(encoding="utf-8"))
        base_model_id = cfg.get("model_id")
    except Exception:
        return
    if not isinstance(base_model_id, str) or not base_model_id:
        return

    filenames = (
        "preprocessor_config.json",
        "processor_config.json",
        "image_processor_config.json",
    )
    src_dir = Path(base_model_id)
    if src_dir.is_dir():
        for fname in filenames:
            src_file = src_dir / fname
            if src_file.is_file() and not (ckpt_dir / fname).exists():
                shutil.copy2(src_file, ckpt_dir / fname)
        return

    try:
        from huggingface_hub import hf_hub_download
    except Exception:
        return

    for fname in filenames:
        dst_file = ckpt_dir / fname
        if dst_file.exists():
            continue
        try:
            cached = hf_hub_download(repo_id=base_model_id, filename=fname, local_files_only=True)
            if cached and Path(cached).is_file():
                shutil.copy2(cached, dst_file)
        except Exception:
            continue


def _sanitize_run_name(model_path: str, few_shot: bool) -> str:
    base = Path(model_path).name or model_path.replace("/", "_")
    clean = re.sub(r"[^A-Za-z0-9._-]+", "_", base).strip("_")
    return f"{clean}_4shot" if few_shot else clean


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate base/SFT/DFT/DFT-Bridge models on math & MMLU-Pro benchmarks."
    )
    parser.add_argument("--model_path", type=str, default=None)
    parser.add_argument("--run_name", type=str, default=None)
    parser.add_argument(
        "--benchmarks",
        type=str,
        default="math500,amc23,minervamath,mmlu_pro",
        help="Comma-separated list from: math500,amc23,minervamath,mmlu_pro",
    )
    parser.add_argument("--output_dir", type=str, default="outputs/eval")
    parser.add_argument("--few_shot", action="store_true")
    parser.add_argument("--n_samples", type=int, default=1)
    parser.add_argument("--amc23_n_samples", type=int, default=16)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--max_new_tokens", type=int, default=1024)
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="HF generation batch size (ignored when --use_vllm is active).",
    )
    parser.add_argument("--mmlu_limit", type=int, default=500)
    parser.add_argument("--max_items", type=int, default=-1)
    parser.add_argument("--seed", type=int, default=42)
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
    parser.add_argument("--use_vllm", action="store_true")
    parser.add_argument("--tensor_parallel_size", type=int, default=1)
    parser.add_argument("--gpu_memory_utilization", type=float, default=0.90)
    parser.add_argument("--max_model_len", type=int, default=None)
    parser.add_argument("--summary_only", action="store_true")
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    args = parse_args(argv)
    output_dir = Path(args.output_dir)
    benchmarks = [b.strip() for b in args.benchmarks.split(",") if b.strip()]
    for b in benchmarks:
        if b not in SUPPORTED_BENCHMARKS:
            raise ValueError(
                f"Unknown benchmark {b!r}; expected subset of {SUPPORTED_BENCHMARKS}."
            )

    if args.summary_only:
        md = render_summary_markdown(output_dir, benchmarks=benchmarks)
        print(md, flush=True)
        return

    if not args.model_path:
        raise ValueError("--model_path is required unless --summary_only is set.")
    if args.n_samples < 1 or args.amc23_n_samples < 1:
        raise ValueError(
            f"n_samples ({args.n_samples}) and amc23_n_samples ({args.amc23_n_samples}) must be >= 1."
        )
    if args.max_new_tokens < 1:
        raise ValueError(f"max_new_tokens must be >= 1, got {args.max_new_tokens}.")

    has_multisample_bench = any(
        (args.amc23_n_samples if b == "amc23" else args.n_samples) > 1
        for b in benchmarks
    )
    if has_multisample_bench and args.temperature <= 0.0:
        raise ValueError(
            f"temperature must be > 0.0 when any selected benchmark runs with n_samples > 1 "
            f"(got temperature={args.temperature})."
        )
    if args.use_vllm:
        if args.tensor_parallel_size < 1:
            raise ValueError(
                f"tensor_parallel_size must be >= 1, got {args.tensor_parallel_size}."
            )
        if not math.isfinite(args.gpu_memory_utilization) or not (
            0.0 < args.gpu_memory_utilization <= 1.0
        ):
            raise ValueError(
                f"gpu_memory_utilization must be in (0, 1], got {args.gpu_memory_utilization}."
            )
        if args.max_model_len is not None and args.max_model_len <= args.max_new_tokens:
            raise ValueError(
                f"max_model_len ({args.max_model_len}) must be strictly greater than "
                f"max_new_tokens ({args.max_new_tokens})."
            )

    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)

    run_name = args.run_name or _sanitize_run_name(args.model_path, args.few_shot)
    run_dir = output_dir / run_name
    run_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device(args.device)
    dtype = resolve_dtype(args.dtype, device)
    backend = "vllm" if args.use_vllm else "hf"
    print(
        f"[eval:{run_name}] Loading {args.model_path} backend={backend} on {device} "
        f"({args.dtype if args.use_vllm else dtype}), few_shot={args.few_shot}",
        flush=True,
    )
    tokenizer = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True)
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token

    model: Any = None
    vllm_engine: Any = None
    try:
        if args.use_vllm:
            _ensure_local_multimodal_processor_files(args.model_path)
            vllm_engine = create_vllm_engine(
                args.model_path,
                dtype=args.dtype,
                tensor_parallel_size=args.tensor_parallel_size,
                gpu_memory_utilization=args.gpu_memory_utilization,
                max_model_len=args.max_model_len,
                trust_remote_code=True,
            )
        else:
            model = AutoModelForCausalLM.from_pretrained(
                args.model_path,
                torch_dtype=dtype,
                trust_remote_code=True,
            )
            model.to(device)
            model.eval()

        math_exemplars = load_math_exemplars(n_exemplars=4) if args.few_shot else []
        mmlu_exemplars = (
            load_mmlu_pro_exemplars(n_exemplars=4)
            if args.few_shot and "mmlu_pro" in benchmarks
            else []
        )

        benchmark_summaries: dict[str, Any] = {}
        for bench in benchmarks:
            items = load_benchmark_items(
                bench,
                mmlu_limit=args.mmlu_limit,
                seed=args.seed,
                max_items=args.max_items,
            )
            n_samp = args.amc23_n_samples if bench == "amc23" else args.n_samples
            print(
                f"[eval:{run_name}] Running {bench} ({len(items)} items, n_samples={n_samp})",
                flush=True,
            )
            summary = evaluate_benchmark(
                model=model,
                tokenizer=tokenizer,
                benchmark=bench,
                items=items,
                few_shot=args.few_shot,
                math_exemplars=math_exemplars,
                mmlu_exemplars=mmlu_exemplars,
                n_samples=n_samp,
                temperature=args.temperature,
                top_p=args.top_p,
                max_new_tokens=args.max_new_tokens,
                batch_size=args.batch_size,
                seed=args.seed,
                device=device,
                predictions_path=run_dir / f"{bench}.jsonl",
                vllm_engine=vllm_engine,
            )
            benchmark_summaries[bench] = summary
            extra = ""
            if n_samp > 1 and "pass_at_k" in summary:
                extra = (
                    f" pass@{n_samp}={100*summary['pass_at_k']:.1f}%"
                    f" uniq_boxed={summary.get('mean_unique_boxed', 0.0):.2f}"
                )
            print(
                f"[eval:{run_name}] {bench}: "
                f"strict={100*summary['strict_acc']:.1f}% "
                f"lenient={100*summary['lenient_acc']:.1f}% "
                f"boxed={100*summary['boxed_valid_rate']:.1f}%{extra} "
                f"mean_tok={summary['mean_gen_tokens']:.1f} ({summary['elapsed_sec']}s)",
                flush=True,
            )

        run_payload = {
            "run_name": run_name,
            "model_path": args.model_path,
            "backend": backend,
            "few_shot": args.few_shot,
            "seed": args.seed,
            "benchmarks": benchmark_summaries,
        }
        _atomic_write_text(run_dir / "summary.json", json.dumps(run_payload, indent=2))

        md = render_summary_markdown(output_dir, benchmarks=benchmarks)
        print("\n" + md, flush=True)
    finally:
        if args.use_vllm:
            shutdown_vllm_engine(vllm_engine)
            vllm_engine = None
            gc.collect()
            if torch.cuda.is_available():
                torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
