#!/usr/bin/env bash
set -euo pipefail

# Standalone 1-GPU candidate token set cacher for a single base model.
#
# Usage:
#   bash scripts/run_cache.sh [MODEL]
#   MODEL=meta-llama/Llama-3.2-3B K_ALT=31 bash scripts/run_cache.sh
#
# Defaults K_ALT=31 (supports sweeping k_max up to 32 at training time without
# re-running caching). Resumable by default (skips if CACHE_PATH already exists).

PYTHON_BIN="${PYTHON_BIN:-python3}"

MODEL="${1:-${MODEL:-Qwen/Qwen3-4B-Base}}"
MODEL_BASENAME="$(basename "${MODEL}")"

MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-100000}"
MAX_TARGET_TOKENS="${MAX_TARGET_TOKENS:-1024}"
CACHE_BATCH_SIZE="${CACHE_BATCH_SIZE:-4}"
K_ALT="${K_ALT:-31}"
TAU_ABS="${TAU_ABS:-0.05}"
TAU_REL="${TAU_REL:-0.25}"
K_MAX="${K_MAX:-8}"
SEED="${SEED:-42}"

CACHE_PATH="${CACHE_PATH:-data_cache/sets_${MODEL_BASENAME}_n${MAX_TRAIN_SAMPLES}.pt}"
RESUME="${RESUME:-1}"
FORCE_RERUN="${FORCE_RERUN:-0}"

echo "=== Candidate Set Caching ==="
echo "MODEL=${MODEL}"
echo "CACHE_PATH=${CACHE_PATH}"
echo "MAX_TRAIN_SAMPLES=${MAX_TRAIN_SAMPLES} MAX_TARGET_TOKENS=${MAX_TARGET_TOKENS} K_ALT=${K_ALT} SEED=${SEED}"
echo "RESUME=${RESUME} FORCE_RERUN=${FORCE_RERUN}"

if [[ "${RESUME}" == "1" && "${FORCE_RERUN}" != "1" && -f "${CACHE_PATH}" ]]; then
    echo "[resume] Reusing existing set cache at ${CACHE_PATH} (set FORCE_RERUN=1 to recompute)."
    exit 0
fi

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
