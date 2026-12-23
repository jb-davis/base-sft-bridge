#!/usr/bin/env bash
#SBATCH --job-name=grpo-2gpu
#SBATCH --gpus=2
#SBATCH --cpus-per-task=12
#SBATCH --mem=128G
#SBATCH --time=12:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# ==============================================================================
# Slurm 2-GPU batch launcher for Stage-2 Dr. GRPO (GPU 0 = vLLM, GPU 1 = Trainer).
# Mirrors scripts/slurm_set_nll.sbatch container/cache/env isolation with 2 GPUs.
#
# Usage:
#   sbatch -A jbgrp -p gpu-a100-h --exclude=gpu-5-46 -J g_sft -t 8:00:00 \
#       scripts/slurm_grpo_2gpu.sbatch scripts/run_grpo_arm.sh \
#       meta-llama/Llama-3.1-8B sft outputs/set_nll_runs/Llama-3.1-8B/sft/final
# ==============================================================================

set -euo pipefail

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
mkdir -p "${REPO_DIR}/logs"

if [[ $# -eq 0 ]]; then
    echo "[error] Provide a target script or python command to run on 2 GPUs." >&2
    exit 2
fi

if [[ "$1" == *.sh ]]; then
    TARGET_CMD=(bash "$@")
else
    TARGET_CMD=("$@")
fi

USING_FALLBACK_TMP=0
if [[ -z "${SLURM_TMPDIR:-}" ]]; then
    USING_FALLBACK_TMP=1
fi
JOB_TAG="${SLURM_JOB_ID:-$$}${SLURM_ARRAY_TASK_ID:+_${SLURM_ARRAY_TASK_ID}}"
JOB_TMP="${SLURM_TMPDIR:-/tmp}/${USER:-user}_grpo_${JOB_TAG}"
mkdir -p "${JOB_TMP}/triton" "${JOB_TMP}/inductor" "${JOB_TMP}/vllm" "${JOB_TMP}/xdg"

cleanup_job_tmp() {
    if [[ "${USING_FALLBACK_TMP}" == "1" && -n "${JOB_TMP:-}" && -d "${JOB_TMP}" ]]; then
        rm -rf "${JOB_TMP}"
    fi
}
trap cleanup_job_tmp EXIT

export JOB_TMP
export TRITON_CACHE_DIR="${JOB_TMP}/triton"
export TORCHINDUCTOR_CACHE_DIR="${JOB_TMP}/inductor"
export VLLM_CACHE_DIR="${JOB_TMP}/vllm"
export XDG_CACHE_HOME="${JOB_TMP}/xdg"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-12}"
export VLLM_HOST_IP="${VLLM_HOST_IP:-127.0.0.1}"
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1

USE_CONTAINER="${USE_CONTAINER:-1}"
SIF_PATH="${SIF_PATH:-${REPO_DIR}/base_sft_bridge.sif}"

echo "=== Slurm 2-GPU GRPO Job ${JOB_TAG} on $(hostname) ==="
echo "REPO_DIR=${REPO_DIR}"
echo "JOB_TMP=${JOB_TMP} (fallback_tmp=${USING_FALLBACK_TMP})"
echo "CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-<unset>}"
echo "USE_CONTAINER=${USE_CONTAINER} SIF_PATH=${SIF_PATH}"
echo "TARGET_CMD=${TARGET_CMD[*]}"

if [[ "${USE_CONTAINER}" == "0" ]]; then
    if [[ -n "${EXTRA_PYTHONPATH:-}" ]]; then
        export PYTHONPATH="${EXTRA_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}"
    fi
    cd "${REPO_DIR}"
    "${TARGET_CMD[@]}"
    exit $?
fi

CONTAINER_BIN="${CONTAINER_BIN:-}"
if [[ -z "${CONTAINER_BIN}" ]]; then
    if command -v apptainer >/dev/null 2>&1; then
        CONTAINER_BIN="apptainer"
    elif command -v singularity >/dev/null 2>&1; then
        CONTAINER_BIN="singularity"
    else
        echo "[error] Neither 'apptainer' nor 'singularity' found on PATH." >&2
        exit 1
    fi
fi

if [[ ! -f "${SIF_PATH}" ]]; then
    echo "[error] Container image not found at SIF_PATH=${SIF_PATH}." >&2
    exit 1
fi

DEFAULT_BINDS="${REPO_DIR},${JOB_TMP}"
if [[ -n "${HF_HOME:-}" ]]; then
    DEFAULT_BINDS="${DEFAULT_BINDS},${HF_HOME}"
fi
BIND_PATHS="${BIND_PATHS:-${DEFAULT_BINDS}}"

if [[ -n "${EXTRA_PYTHONPATH:-}" ]]; then
    export APPTAINERENV_PYTHONPATH="${EXTRA_PYTHONPATH}${PYTHONPATH:+:${PYTHONPATH}}"
    export SINGULARITYENV_PYTHONPATH="${APPTAINERENV_PYTHONPATH}"
fi

echo "Launching via ${CONTAINER_BIN} (bind=${BIND_PATHS})"
"${CONTAINER_BIN}" exec \
    --nv \
    --pwd "${REPO_DIR}" \
    --bind "${BIND_PATHS}" \
    "${SIF_PATH}" \
    "${TARGET_CMD[@]}"
