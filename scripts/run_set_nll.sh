#!/usr/bin/env bash
set -euo pipefail

# Resumable end-to-end Token Set-NLL experiment orchestrator:
#   1) Precompute candidate token sets (fs_blind, fs_priv, fs_overlap) once
#   2) Evaluate raw base model 0-shot and 4-shot
#   3) Train SFT, DFT, Set-NLL (each source in SET_SOURCES), and optional Norm-SFT
#   4) Evaluate every trained checkpoint across MATH-500, AMC23, MinervaMath, MMLU-Pro
#   5) Aggregate cross-arm comparison_summary.{md,json} under OUTPUT_ROOT

PYTHON_BIN="${PYTHON_BIN:-python3}"

MODEL="${MODEL:-Qwen/Qwen3-4B-Base}"
if [[ $# -ge 1 && -n "$1" ]]; then
    MODEL="$1"
fi
MODEL_BASENAME="$(basename "${MODEL}")"

MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-100000}"
MAX_TARGET_TOKENS="${MAX_TARGET_TOKENS:-1024}"
K_ALT="${K_ALT:-31}"
SEED="${SEED:-42}"

OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/set_nll_runs/${MODEL_BASENAME}}"
CACHE_PATH="${CACHE_PATH:-data_cache/sets_${MODEL_BASENAME}_n${MAX_TRAIN_SAMPLES}.pt}"
EVAL_DIR="${EVAL_DIR:-${OUTPUT_ROOT}/eval}"

CACHE_BATCH_SIZE="${CACHE_BATCH_SIZE:-4}"

LR="${LR:-2e-5}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
EPOCHS="${EPOCHS:-2}"

TAU_ABS="${TAU_ABS:-0.05}"
TAU_REL="${TAU_REL:-0.25}"
K_MAX="${K_MAX:-8}"
SET_SOURCES="${SET_SOURCES:-fs_blind fs_priv fs_overlap}"
RUN_NORM_SFT="${RUN_NORM_SFT:-1}"
NORM_SFT_SOURCE="${NORM_SFT_SOURCE:-fs_overlap}"

BENCHMARKS="${BENCHMARKS:-math500,amc23,minervamath,mmlu_pro}"
USE_VLLM="${USE_VLLM:-1}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-1}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.90}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-}"
EVAL_BATCH_SIZE="${EVAL_BATCH_SIZE:-16}"
MMLU_LIMIT="${MMLU_LIMIT:-500}"
MATH_N_SAMPLES="${MATH_N_SAMPLES:-1}"
AMC23_N_SAMPLES="${AMC23_N_SAMPLES:-16}"
TEMPERATURE="${TEMPERATURE:-0.6}"

RESUME="${RESUME:-1}"
FORCE_RERUN="${FORCE_RERUN:-0}"
SKIP_CACHE="${SKIP_CACHE:-0}"
SKIP_BASE_EVAL="${SKIP_BASE_EVAL:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"

can_resume() {
    [[ "${RESUME}" == "1" && "${FORCE_RERUN}" != "1" ]]
}

is_train_done() {
    local arm_dir="$1"
    can_resume \
        && [[ -f "${arm_dir}/final/config.json" ]] \
        && [[ -f "${arm_dir}/train_metrics.jsonl" ]]
}

is_eval_done() {
    local eval_arm_dir="$1"
    local summary_file="${eval_arm_dir}/summary.json"
    if ! can_resume || [[ ! -f "${summary_file}" ]]; then
        return 1
    fi

    # Verify every requested benchmark has its JSONL predictions and summary entry.
    local IFS=','
    local bench
    for bench in ${BENCHMARKS}; do
        bench="${bench// /}"
        if [[ -z "${bench}" ]]; then
            continue
        fi
        if [[ ! -f "${eval_arm_dir}/${bench}.jsonl" ]]; then
            return 1
        fi
    done

    "${PYTHON_BIN}" - "${summary_file}" "${BENCHMARKS}" <<'PY'
import json
import sys

summary_path, benchmarks_csv = sys.argv[1], sys.argv[2]
requested = [b.strip() for b in benchmarks_csv.split(",") if b.strip()]
try:
    with open(summary_path, "r", encoding="utf-8") as fh:
        data = json.load(fh)
except Exception:
    sys.exit(1)

benches = data.get("benchmarks")
if not isinstance(benches, dict):
    sys.exit(1)

sys.exit(0 if all(b in benches for b in requested) else 1)
PY
}

run_eval_arm() {
    local model_path="$1"
    local run_name="$2"
    local is_few_shot="$3"
    local eval_arm_dir="${EVAL_DIR}/${run_name}"

    if is_eval_done "${eval_arm_dir}"; then
        echo "[resume] Skipping eval arm '${run_name}' (${eval_arm_dir}/summary.json complete)."
        return 0
    fi

    echo "--- Evaluating ${run_name} (model=${model_path}, few_shot=${is_few_shot}, use_vllm=${USE_VLLM}) ---"
    local cmd=(
        "${PYTHON_BIN}" -m scripts.eval_benchmarks
        --model_path "${model_path}"
        --run_name "${run_name}"
        --benchmarks "${BENCHMARKS}"
        --output_dir "${EVAL_DIR}"
        --batch_size "${EVAL_BATCH_SIZE}"
        --mmlu_limit "${MMLU_LIMIT}"
        --n_samples "${MATH_N_SAMPLES}"
        --amc23_n_samples "${AMC23_N_SAMPLES}"
        --temperature "${TEMPERATURE}"
        --seed "${SEED}"
    )
    if [[ "${is_few_shot}" == "1" ]]; then
        cmd+=(--few_shot)
    fi
    if [[ "${USE_VLLM}" == "1" ]]; then
        cmd+=(
            --use_vllm
            --tensor_parallel_size "${TENSOR_PARALLEL_SIZE}"
            --gpu_memory_utilization "${GPU_MEMORY_UTILIZATION}"
        )
        if [[ -n "${MAX_MODEL_LEN}" ]]; then
            cmd+=(--max_model_len "${MAX_MODEL_LEN}")
        fi
    fi
    "${cmd[@]}"
}

run_train_arm() {
    local arm_name="$1"
    local mode="$2"
    local set_source="${3:-}"
    local arm_dir="${OUTPUT_ROOT}/${arm_name}"

    if is_train_done "${arm_dir}"; then
        echo "[resume] Skipping train arm '${arm_name}' (${arm_dir}/final/config.json exists)."
        return 0
    fi

    echo "--- Training arm=${arm_name} (mode=${mode}${set_source:+, set_source=${set_source}}) ---"
    local cmd=(
        "${PYTHON_BIN}" -m scripts.train
        --model_id "${MODEL}"
        --cache_path "${CACHE_PATH}"
        --mode "${mode}"
        --output_dir "${arm_dir}"
        --lr "${LR}"
        --global_batch_size "${GLOBAL_BATCH_SIZE}"
        --micro_batch_size "${MICRO_BATCH_SIZE}"
        --epochs "${EPOCHS}"
        --seed "${SEED}"
    )
    if [[ "${mode}" == "set_nll" || "${mode}" == "norm_sft" ]]; then
        cmd+=(
            --set_source "${set_source}"
            --tau_abs "${TAU_ABS}"
            --tau_rel "${TAU_REL}"
            --k_max "${K_MAX}"
        )
    fi
    "${cmd[@]}"
}

echo "=== Token Set-NLL Pipeline ==="
echo "MODEL=${MODEL}"
echo "OUTPUT_ROOT=${OUTPUT_ROOT}"
echo "CACHE_PATH=${CACHE_PATH}"
echo "MAX_TRAIN_SAMPLES=${MAX_TRAIN_SAMPLES} MAX_TARGET_TOKENS=${MAX_TARGET_TOKENS} SEED=${SEED}"
echo "SET_SOURCES='${SET_SOURCES}' RUN_NORM_SFT=${RUN_NORM_SFT} NORM_SFT_SOURCE=${NORM_SFT_SOURCE}"
echo "USE_VLLM=${USE_VLLM} RESUME=${RESUME} FORCE_RERUN=${FORCE_RERUN}"

mkdir -p "${OUTPUT_ROOT}" "${EVAL_DIR}"

echo "=== [1/5] Caching candidate token sets ==="
if [[ "${SKIP_CACHE}" == "1" ]]; then
    echo "[skip] SKIP_CACHE=1; skipping scripts.cache_sets."
elif can_resume && [[ -f "${CACHE_PATH}" ]]; then
    echo "[resume] Reusing existing set cache at ${CACHE_PATH} (set FORCE_RERUN=1 to recompute)."
else
    "${PYTHON_BIN}" -m scripts.cache_sets \
        --model_id "${MODEL}" \
        --output_path "${CACHE_PATH}" \
        --n_samples "${MAX_TRAIN_SAMPLES}" \
        --max_target_tokens "${MAX_TARGET_TOKENS}" \
        --batch_size "${CACHE_BATCH_SIZE}" \
        --k_alt "${K_ALT}" \
        --tau_abs "${TAU_ABS}" \
        --tau_rel "${TAU_REL}" \
        --k_max "${K_MAX}" \
        --seed "${SEED}"
fi

echo "=== [2/5] Evaluating raw base model (0-shot and 4-shot) ==="
if [[ "${SKIP_EVAL}" == "1" || "${SKIP_BASE_EVAL}" == "1" ]]; then
    echo "[skip] Skipping base model evaluations (SKIP_EVAL=${SKIP_EVAL}, SKIP_BASE_EVAL=${SKIP_BASE_EVAL})."
else
    run_eval_arm "${MODEL}" "base_0shot" "0"
    run_eval_arm "${MODEL}" "base_4shot" "1"
fi

# Build ordered list of trained arms so training and evaluation match 1-to-1.
TRAIN_ARMS=("sft" "dft")
for SRC in ${SET_SOURCES}; do
    TRAIN_ARMS+=("set_nll_${SRC}")
done
if [[ "${RUN_NORM_SFT}" == "1" ]]; then
    TRAIN_ARMS+=("norm_sft_${NORM_SFT_SOURCE}")
fi

echo "=== [3/5] Training all arms on identical cached batches ==="
if [[ "${SKIP_TRAIN}" == "1" ]]; then
    echo "[skip] SKIP_TRAIN=1; skipping training."
else
    run_train_arm "sft" "sft"
    run_train_arm "dft" "dft"
    for SRC in ${SET_SOURCES}; do
        run_train_arm "set_nll_${SRC}" "set_nll" "${SRC}"
    done
    if [[ "${RUN_NORM_SFT}" == "1" ]]; then
        run_train_arm "norm_sft_${NORM_SFT_SOURCE}" "norm_sft" "${NORM_SFT_SOURCE}"
    fi
fi

echo "=== [4/5] Evaluating trained checkpoints ==="
if [[ "${SKIP_EVAL}" == "1" ]]; then
    echo "[skip] SKIP_EVAL=1; skipping trained checkpoint evaluations."
else
    for ARM in "${TRAIN_ARMS[@]}"; do
        CKPT_DIR="${OUTPUT_ROOT}/${ARM}/final"
        if [[ ! -d "${CKPT_DIR}" ]]; then
            echo "[error] Expected trained checkpoint directory not found: ${CKPT_DIR}" >&2
            exit 1
        fi
        run_eval_arm "${CKPT_DIR}" "${ARM}" "0"
    done
fi

echo "=== [5/5] Aggregating cross-arm comparison summary ==="
"${PYTHON_BIN}" -m scripts.summarize_runs \
    --output_root "${OUTPUT_ROOT}" \
    --eval_dir "${EVAL_DIR}" \
    --benchmarks "${BENCHMARKS}"

echo "=== Done: ${OUTPUT_ROOT}/comparison_summary.md ==="
