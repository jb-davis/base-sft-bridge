#!/usr/bin/env bash
set -euo pipefail

# 3-way pipeline orchestrator:
#   1) Precompute frozen 4-shot q_0 target-token probabilities
#   2) Train SFT, DFT, and DFT-Bridge on identical shuffled batches
#   3) Evaluate base (0-shot & 4-shot), SFT, DFT, and DFT-Bridge + emit Markdown table

MODEL_ID="${MODEL_ID:-Qwen/Qwen3-1.7B-Base}"
CACHE_PATH="${CACHE_PATH:-data_cache/numinamath_q0_20k.pt}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/qwen3_1.7b_numina20k}"
EVAL_DIR="${EVAL_DIR:-${OUTPUT_ROOT}/eval}"

N_SAMPLES="${N_SAMPLES:-20000}"
MAX_CHARS="${MAX_CHARS:-3500}"
MAX_TARGET_TOKENS="${MAX_TARGET_TOKENS:-1024}"
CACHE_BATCH_SIZE="${CACHE_BATCH_SIZE:-4}"

LR="${LR:-2e-5}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
EPOCHS="${EPOCHS:-2}"
SEED="${SEED:-42}"

BENCHMARKS="${BENCHMARKS:-math500,amc23,minervamath,mmlu_pro}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
MMLU_LIMIT="${MMLU_LIMIT:-500}"
AMC23_N_SAMPLES="${AMC23_N_SAMPLES:-16}"
MATH_N_SAMPLES="${MATH_N_SAMPLES:-1}"
TEMPERATURE="${TEMPERATURE:-0.6}"

FORCE_RECACHE="${FORCE_RECACHE:-0}"

echo "=== [1/3] Caching frozen 4-shot q_0 probabilities ==="
if [[ "${FORCE_RECACHE}" == "1" || ! -f "${CACHE_PATH}" ]]; then
    python -m scripts.cache_q0 \
        --model_id "${MODEL_ID}" \
        --output_path "${CACHE_PATH}" \
        --n_samples "${N_SAMPLES}" \
        --max_chars "${MAX_CHARS}" \
        --max_target_tokens "${MAX_TARGET_TOKENS}" \
        --batch_size "${CACHE_BATCH_SIZE}" \
        --seed "${SEED}"
else
    echo "Using existing q_0 cache at ${CACHE_PATH} (set FORCE_RECACHE=1 to recompute)."
fi

echo "=== [2/3] Running 3-way full-parameter bfloat16 training ==="
for MODE in sft dft dft_bridge; do
    echo "--- Training mode=${MODE} ---"
    python -m scripts.train \
        --model_id "${MODEL_ID}" \
        --cache_path "${CACHE_PATH}" \
        --mode "${MODE}" \
        --output_dir "${OUTPUT_ROOT}/${MODE}" \
        --lr "${LR}" \
        --global_batch_size "${GLOBAL_BATCH_SIZE}" \
        --micro_batch_size "${MICRO_BATCH_SIZE}" \
        --epochs "${EPOCHS}" \
        --seed "${SEED}"
done

echo "=== [3/3] Evaluating base (0-shot & 4-shot) and trained checkpoints ==="
python -m scripts.eval_benchmarks \
    --model_path "${MODEL_ID}" \
    --run_name "base_0shot" \
    --benchmarks "${BENCHMARKS}" \
    --output_dir "${EVAL_DIR}" \
    --batch_size "${EVAL_BATCH_SIZE}" \
    --mmlu_limit "${MMLU_LIMIT}" \
    --n_samples "${MATH_N_SAMPLES}" \
    --amc23_n_samples "${AMC23_N_SAMPLES}" \
    --temperature "${TEMPERATURE}" \
    --seed "${SEED}"

python -m scripts.eval_benchmarks \
    --model_path "${MODEL_ID}" \
    --run_name "base_4shot" \
    --few_shot \
    --benchmarks "${BENCHMARKS}" \
    --output_dir "${EVAL_DIR}" \
    --batch_size "${EVAL_BATCH_SIZE}" \
    --mmlu_limit "${MMLU_LIMIT}" \
    --n_samples "${MATH_N_SAMPLES}" \
    --amc23_n_samples "${AMC23_N_SAMPLES}" \
    --temperature "${TEMPERATURE}" \
    --seed "${SEED}"

for MODE in sft dft dft_bridge; do
    python -m scripts.eval_benchmarks \
        --model_path "${OUTPUT_ROOT}/${MODE}/final" \
        --run_name "${MODE}" \
        --benchmarks "${BENCHMARKS}" \
        --output_dir "${EVAL_DIR}" \
        --batch_size "${EVAL_BATCH_SIZE}" \
        --mmlu_limit "${MMLU_LIMIT}" \
        --n_samples "${MATH_N_SAMPLES}" \
        --amc23_n_samples "${AMC23_N_SAMPLES}" \
        --temperature "${TEMPERATURE}" \
        --seed "${SEED}"
done

echo "=== Unified Summary (${EVAL_DIR}/summary.md) ==="
python -m scripts.eval_benchmarks \
    --summary_only \
    --benchmarks "${BENCHMARKS}" \
    --output_dir "${EVAL_DIR}"
