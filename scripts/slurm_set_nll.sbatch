#!/usr/bin/env bash
#SBATCH --job-name=token-set-nll
#SBATCH --gpus=1
#SBATCH --cpus-per-task=8
#SBATCH --mem=96G
#SBATCH --time=24:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

# ==============================================================================
# Slurm 1-GPU batch launcher for Token Set-NLL.
# Defaults to running scripts/run_set_nll.sh, or runs any modular script/arm
# passed via positional arguments or a Slurm job array (ARRAY_ARMS).
#
# Before submitting:
#   mkdir -p logs
#
# Usage patterns (great for 2x A100 80GB — run 2 independent 1-GPU jobs at once):
#   # 1) Cache sets on GPU 0 while evaluating base_0shot/base_4shot on GPU 1:
#   CACHE_JID=$(sbatch --parsable scripts/slurm_set_nll.sbatch scripts/run_cache.sh Qwen/Qwen3-4B-Base)
#   sbatch scripts/slurm_set_nll.sbatch scripts/run_arm.sh Qwen/Qwen3-4B-Base base_0shot
#   sbatch scripts/slurm_set_nll.sbatch scripts/run_arm.sh Qwen/Qwen3-4B-Base base_4shot
#
#   # 2) Run arms in parallel (2 concurrent 1-GPU tasks via %2) once caching finishes:
#   sbatch --dependency=afterok:${CACHE_JID} --array=0-5%2 \
#       --output=logs/%x_%A_%a.out --error=logs/%x_%A_%a.err \
#       --export=ALL,MODEL=Qwen/Qwen3-4B-Base,ARRAY_ARMS="sft dft set_nll_fs_blind set_nll_fs_priv set_nll_fs_overlap norm_sft_fs_overlap" \
#       scripts/slurm_set_nll.sbatch
#
#   # 3) Or run two different models in parallel (1 GPU each):
#   sbatch scripts/slurm_set_nll.sbatch scripts/run_cache.sh Qwen/Qwen3-4B-Base
#   sbatch scripts/slurm_set_nll.sbatch scripts/run_cache.sh meta-llama/Llama-3.2-3B
#
#   # 4) Or run the full serial pipeline on 1 GPU:
#   sbatch scripts/slurm_set_nll.sbatch
#
# (a) Building the Apptainer SIF on scratch (avoid filling /tmp on login nodes):
#   export APPTAINER_TMPDIR="/scratch/${USER}/apptainer_tmp"
#   export APPTAINER_CACHEDIR="/scratch/${USER}/apptainer_cache"
#   mkdir -p "${APPTAINER_TMPDIR}" "${APPTAINER_CACHEDIR}"
#   apptainer build --fakeroot base_sft_bridge.sif containers/Apptainer.def
#
# (b) Pre-staging HF models & datasets on a login node for firewalled compute nodes:
#   export HF_HOME="/scratch/${USER}/hf_cache"
#   python3 -c "
#   from huggingface_hub import snapshot_download
#   from datasets import load_dataset
#   snapshot_download('Qwen/Qwen3-4B-Base')
#   for ds in ('AI-MO/NuminaMath-CoT', 'HuggingFaceH4/MATH-500',
#              'math-ai/amc23', 'math-ai/minervamath', 'TIGER-Lab/MMLU-Pro'):
#       load_dataset(ds)
#   "
#   # Then submit with offline flags enabled:
#   HF_HOME="/scratch/${USER}/hf_cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
#       sbatch scripts/slurm_set_nll.sbatch scripts/run_cache.sh Qwen/Qwen3-4B-Base
#
# (c) Zero---fakeroot cluster fallback (if `apptainer build --fakeroot` is blocked):
#   apptainer pull base_sft_bridge.sif docker://vllm/vllm-openai:v0.32.0
#   apptainer exec --bind "/scratch/${USER}" base_sft_bridge.sif bash -c '
#     python3 -m venv --system-site-packages "/scratch/${USER}/py_overlay_venv"
#     "/scratch/${USER}/py_overlay_venv/bin/pip" install --no-cache-dir \
#       --upgrade-strategy only-if-needed \
#       "math-verify==0.9.0" "datasets>=3.0.0" "accelerate>=1.2.0"
#   '
#   PY_SITE="$(echo /scratch/${USER}/py_overlay_venv/lib/python*/site-packages)"
#   EXTRA_PYTHONPATH="${PY_SITE}" BIND_PATHS="${PWD},/scratch/${USER}" \
#       sbatch scripts/slurm_set_nll.sbatch
#
# (d) Enroot / Pyxis passthrough (when the job already runs inside the container
#     via `#SBATCH --container-image=...`):
#   USE_CONTAINER=0 sbatch scripts/slurm_set_nll.sbatch
# ==============================================================================

set -euo pipefail

REPO_DIR="${REPO_DIR:-${SLURM_SUBMIT_DIR:-$(pwd)}}"
mkdir -p "${REPO_DIR}/logs"

# Resolve target command:
#   1) Explicit positional args passed to sbatch (e.g. scripts/run_arm.sh <MODEL> <ARM>)
#   2) Slurm job array mode (SLURM_ARRAY_TASK_ID + ARRAY_ARMS)
#   3) Default full pipeline (scripts/run_set_nll.sh)
TARGET_CMD=()
if [[ $# -gt 0 ]]; then
    if [[ "$1" == *.sh ]]; then
        TARGET_CMD=(bash "$@")
    else
        TARGET_CMD=("$@")
    fi
elif [[ -n "${SLURM_ARRAY_TASK_ID:-}" && -n "${ARRAY_ARMS:-}" ]]; then
    read -r -a _ARMS <<< "${ARRAY_ARMS}"
    if (( SLURM_ARRAY_TASK_ID < 0 || SLURM_ARRAY_TASK_ID >= ${#_ARMS[@]} )); then
        echo "[error] SLURM_ARRAY_TASK_ID=${SLURM_ARRAY_TASK_ID} out of range for ARRAY_ARMS='${ARRAY_ARMS}'." >&2
        exit 2
    fi
    _ARM="${_ARMS[${SLURM_ARRAY_TASK_ID}]}"
    TARGET_CMD=(bash scripts/run_arm.sh "${MODEL:-Qwen/Qwen3-4B-Base}" "${_ARM}")
else
    TARGET_CMD=(bash scripts/run_set_nll.sh)
fi

# Per-job node-local JIT/compile cache isolation to avoid cross-job NFS/tmp collisions.
USING_FALLBACK_TMP=0
if [[ -z "${SLURM_TMPDIR:-}" ]]; then
    USING_FALLBACK_TMP=1
fi
JOB_TAG="${SLURM_JOB_ID:-$$}${SLURM_ARRAY_TASK_ID:+_${SLURM_ARRAY_TASK_ID}}"
JOB_TMP="${SLURM_TMPDIR:-/tmp}/${USER:-user}_setnll_${JOB_TAG}"
mkdir -p "${JOB_TMP}/triton" "${JOB_TMP}/inductor" "${JOB_TMP}/vllm" "${JOB_TMP}/xdg"

cleanup_job_tmp() {
    if [[ "${USING_FALLBACK_TMP}" == "1" && -n "${JOB_TMP:-}" && -d "${JOB_TMP}" ]]; then
        rm -rf "${JOB_TMP}"
    fi
}
trap cleanup_job_tmp EXIT

export TRITON_CACHE_DIR="${JOB_TMP}/triton"
export TORCHINDUCTOR_CACHE_DIR="${JOB_TMP}/inductor"
export VLLM_CACHE_DIR="${JOB_TMP}/vllm"
export XDG_CACHE_HOME="${JOB_TMP}/xdg"

# Threading, IPC, and Python environment hardening.
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export VLLM_HOST_IP="${VLLM_HOST_IP:-127.0.0.1}"
export PYTHONNOUSERSITE=1
export TOKENIZERS_PARALLELISM=false
export VLLM_WORKER_MULTIPROC_METHOD=spawn
export VLLM_NO_USAGE_STATS=1
export DO_NOT_TRACK=1

USE_CONTAINER="${USE_CONTAINER:-1}"
SIF_PATH="${SIF_PATH:-${REPO_DIR}/base_sft_bridge.sif}"

echo "=== Slurm Job ${JOB_TAG} on $(hostname) ==="
echo "REPO_DIR=${REPO_DIR}"
echo "JOB_TMP=${JOB_TMP} (fallback_tmp=${USING_FALLBACK_TMP})"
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
        echo "[error] Neither 'apptainer' nor 'singularity' found on PATH (set USE_CONTAINER=0 for Enroot/Pyxis)." >&2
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
