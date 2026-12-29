#!/usr/bin/env bash
set -euo pipefail

# Standalone arm runner (train + evaluate a single arm for a single model).
# Runs on 1 GPU by default (or 2 GPUs for 8B ASFT with REF_DEVICE=auto).
# Designed for running independent 1-GPU jobs concurrently across multiple GPUs
# (e.g., two models on GPU 0 & GPU 1, or two arms of the same model on GPU 0 & GPU 1).
#
# Usage:
#   bash scripts/run_arm.sh <MODEL> <ARM>
#
# Supported <ARM> values:
#   base_0shot | base_4shot
#   sft | dft | dft_bridge | prift_prob | prift_mass | asft
#   set_nll_fs_blind | set_nll_fs_priv | set_nll_fs_overlap
#   set_kd_fs_blind | set_kd_fs_overlap
#   norm_sft_fs_blind | norm_sft_fs_priv | norm_sft_fs_overlap
#
# Examples:
#   CUDA_VISIBLE_DEVICES=0 bash scripts/run_arm.sh Qwen/Qwen3-4B-Base sft
#   CUDA_VISIBLE_DEVICES=1 bash scripts/run_arm.sh Qwen/Qwen3-4B-Base set_nll_fs_overlap
#   CUDA_VISIBLE_DEVICES=1 bash scripts/run_arm.sh meta-llama/Llama-3.2-3B base_0shot
#
# Ablation naming override (keeps outputs separate without overwriting the default arm):
#   TAU_ABS=0.02 K_MAX=16 RUN_NAME=set_nll_fs_overlap_t002_k16 \
#       bash scripts/run_arm.sh Qwen/Qwen3-4B-Base set_nll_fs_overlap

PYTHON_BIN="${PYTHON_BIN:-python3}"

MODEL="${1:-${MODEL:-Qwen/Qwen3-4B-Base}}"
ARM="${2:-${ARM:-}}"
if [[ -z "${ARM}" ]]; then
    echo "Usage: bash scripts/run_arm.sh <MODEL> <ARM>" >&2
    echo "Arms: base_0shot, base_4shot, sft, dft, dft_bridge, prift_prob, prift_mass, asft, set_nll_fs_{blind,priv,overlap}, set_kd_fs_{blind,overlap}, norm_sft_fs_{blind,priv,overlap}" >&2
    exit 2
fi

MODEL_BASENAME="$(basename "${MODEL}")"
RUN_NAME="${RUN_NAME:-${ARM}}"

MAX_TRAIN_SAMPLES="${MAX_TRAIN_SAMPLES:-100000}"
SEED="${SEED:-42}"

OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/set_nll_runs/${MODEL_BASENAME}}"
EVAL_DIR="${EVAL_DIR:-${OUTPUT_ROOT}/eval}"

LR="${LR:-2e-5}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-64}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-4}"
EPOCHS="${EPOCHS:-2}"

TAU_ABS="${TAU_ABS:-0.05}"
TAU_REL="${TAU_REL:-0.25}"
K_MAX="${K_MAX:-8}"
TAU_Y="${TAU_Y:-0.0}"
ALPHA_Y="${ALPHA_Y:-0.0}"
PRIFT_TAU="${PRIFT_TAU:-0.5}"
ASFT_KL_WEIGHT="${ASFT_KL_WEIGHT:-0.05}"
ASFT_CHUNK_TOKENS="${ASFT_CHUNK_TOKENS:-256}"
REF_DEVICE="${REF_DEVICE:-auto}"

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
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
SKIP_SUMMARY="${SKIP_SUMMARY:-0}"

# Resolve arm specification -> (IS_BASE, FEW_SHOT, MODE, SET_SOURCE)
IS_BASE=0
FEW_SHOT=0
MODE=""
SET_SOURCE=""

case "${ARM}" in
    base_0shot)
        IS_BASE=1
        FEW_SHOT=0
        ;;
    base_4shot)
        IS_BASE=1
        FEW_SHOT=1
        ;;
    sft|dft|dft_bridge|prift_prob|prift_mass|asft)
        MODE="${ARM}"
        ;;
    set_nll_fs_blind|set_nll_fs_priv|set_nll_fs_overlap)
        MODE="set_nll"
        SET_SOURCE="${ARM#set_nll_}"
        ;;
    set_kd_fs_blind|set_kd_fs_overlap)
        MODE="set_kd"
        SET_SOURCE="${ARM#set_kd_}"
        ;;
    norm_sft_fs_blind|norm_sft_fs_priv|norm_sft_fs_overlap)
        MODE="norm_sft"
        SET_SOURCE="${ARM#norm_sft_}"
        ;;
    *)
        echo "[error] Unknown arm '${ARM}'." >&2
        echo "Supported arms: base_0shot, base_4shot, sft, dft, dft_bridge, prift_prob, prift_mass, asft, set_nll_fs_{blind,priv,overlap}, set_kd_fs_{blind,overlap}, norm_sft_fs_{blind,priv,overlap}" >&2
        exit 2
        ;;
esac

if [[ -z "${CACHE_PATH:-}" ]]; then
    if [[ "${MODE}" == "prift_prob" || "${MODE}" == "prift_mass" ]]; then
        CACHE_PATH="data_cache/prift_${MODEL_BASENAME}_n${MAX_TRAIN_SAMPLES}.pt"
    else
        CACHE_PATH="data_cache/sets_${MODEL_BASENAME}_n${MAX_TRAIN_SAMPLES}.pt"
    fi
fi

can_resume() {
    [[ "${RESUME}" == "1" && "${FORCE_RERUN}" != "1" ]]
}

is_train_done() {
    local arm_dir="$1"
    if ! can_resume \
        || [[ ! -f "${arm_dir}/final/config.json" ]] \
        || [[ ! -f "${arm_dir}/train_metrics.jsonl" ]]; then
        return 1
    fi
    if [[ ! -f "${arm_dir}/train_config.json" ]]; then
        return 0
    fi
    local rc=0
    "${PYTHON_BIN}" - \
        "${arm_dir}/train_config.json" \
        "${MODE}" "${SET_SOURCE}" "${TAU_ABS}" "${TAU_REL}" "${K_MAX}" "${TAU_Y}" "${ALPHA_Y}" \
        "${PRIFT_TAU}" "${ASFT_KL_WEIGHT}" "${LR}" "${EPOCHS}" "${GLOBAL_BATCH_SIZE}" "${SEED}" "${MODEL}" <<'PY' || rc=$?
import json
import math
import sys

(
    cfg_path,
    req_mode,
    req_src,
    req_tabs,
    req_trel,
    req_kmax,
    req_ty,
    req_ay,
    req_ptau,
    req_akl,
    req_lr,
    req_epochs,
    req_gbs,
    req_seed,
    req_model,
) = sys.argv[1:16]
try:
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if not isinstance(cfg, dict):
        sys.exit(2)
    if str(cfg.get("mode", "")) != req_mode:
        sys.exit(2)
    if "model_id" in cfg and str(cfg["model_id"]) != req_model:
        sys.exit(2)
    if "lr" in cfg and not math.isclose(float(cfg["lr"]), float(req_lr), rel_tol=1e-6, abs_tol=1e-12):
        sys.exit(2)
    if "epochs" in cfg and int(cfg["epochs"]) != int(req_epochs):
        sys.exit(2)
    if "global_batch_size" in cfg and int(cfg["global_batch_size"]) != int(req_gbs):
        sys.exit(2)
    if "seed" in cfg and int(cfg["seed"]) != int(req_seed):
        sys.exit(2)
    if req_mode == "prift_mass":
        saved_ptau = float(cfg.get("prift_tau", 0.5))
        if not math.isclose(saved_ptau, float(req_ptau), rel_tol=1e-6, abs_tol=1e-6):
            sys.exit(2)
    if req_mode == "asft":
        saved_akl = float(cfg.get("asft_kl_weight", 0.05))
        if not math.isclose(saved_akl, float(req_akl), rel_tol=1e-6, abs_tol=1e-12):
            sys.exit(2)
    if req_mode in ("set_nll", "set_kd", "norm_sft"):
        if str(cfg.get("set_source", "")) != req_src:
            sys.exit(2)
        if int(cfg.get("k_max", -1)) != int(req_kmax):
            sys.exit(2)
        for key, req_val, default in (
            ("tau_abs", float(req_tabs), 0.05),
            ("tau_rel", float(req_trel), 0.25),
            ("tau_y", float(req_ty), 0.0),
            ("alpha_y", float(req_ay), 0.0),
        ):
            saved = float(cfg.get(key, default))
            if not math.isclose(saved, req_val, rel_tol=1e-6, abs_tol=1e-6):
                sys.exit(2)
except Exception:
    sys.exit(2)
sys.exit(0)
PY
    if [[ "${rc}" == "2" ]]; then
        echo "[error] Existing checkpoint at '${arm_dir}' has mismatched/corrupt train_config.json." >&2
        echo "        Set RUN_NAME=<distinct_name> to avoid overwriting, or FORCE_RERUN=1 to retrain in place." >&2
        exit 1
    fi
    return "${rc}"
}

is_eval_done() {
    local eval_arm_dir="$1"
    local summary_file="${eval_arm_dir}/summary.json"
    if ! can_resume || [[ ! -f "${summary_file}" ]]; then
        return 1
    fi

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

mkdir -p "${OUTPUT_ROOT}" "${EVAL_DIR}"

echo "=== Token Set-NLL Arm Runner ==="
echo "MODEL=${MODEL} ARM=${ARM} RUN_NAME=${RUN_NAME}"
echo "OUTPUT_ROOT=${OUTPUT_ROOT} CACHE_PATH=${CACHE_PATH}"

EVAL_MODEL_PATH="${MODEL}"

if [[ "${IS_BASE}" == "0" ]]; then
    ARM_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
    EVAL_MODEL_PATH="${ARM_DIR}/final"

    if [[ "${SKIP_TRAIN}" == "1" ]]; then
        echo "[skip] SKIP_TRAIN=1; skipping training for '${RUN_NAME}'."
    elif is_train_done "${ARM_DIR}"; then
        echo "[resume] Skipping train arm '${RUN_NAME}' (${ARM_DIR}/final/config.json exists)."
    else
        if [[ ! -f "${CACHE_PATH}" ]]; then
            echo "[error] Cache file not found at ${CACHE_PATH}." >&2
            if [[ "${MODE}" == "prift_prob" || "${MODE}" == "prift_mass" ]]; then
                echo "Run 'python3 -m scripts.cache_prift --cache_path data_cache/sets_${MODEL_BASENAME}_n${MAX_TRAIN_SAMPLES}.pt' first (or set CACHE_PATH=...)." >&2
            else
                echo "Run 'bash scripts/run_cache.sh ${MODEL}' first (or set CACHE_PATH=...)." >&2
            fi
            exit 1
        fi
        echo "--- Training ${RUN_NAME} (mode=${MODE}${SET_SOURCE:+, set_source=${SET_SOURCE}}) ---"
        train_cmd=(
            "${PYTHON_BIN}" -m scripts.train
            --model_id "${MODEL}"
            --cache_path "${CACHE_PATH}"
            --mode "${MODE}"
            --output_dir "${ARM_DIR}"
            --lr "${LR}"
            --global_batch_size "${GLOBAL_BATCH_SIZE}"
            --micro_batch_size "${MICRO_BATCH_SIZE}"
            --epochs "${EPOCHS}"
            --seed "${SEED}"
        )
        if [[ "${MODE}" == "prift_prob" || "${MODE}" == "prift_mass" ]]; then
            train_cmd+=(
                --prift_tau "${PRIFT_TAU}"
            )
        fi
        if [[ "${MODE}" == "asft" ]]; then
            train_cmd+=(
                --asft_kl_weight "${ASFT_KL_WEIGHT}"
                --asft_chunk_tokens "${ASFT_CHUNK_TOKENS}"
                --ref_device "${REF_DEVICE}"
            )
        fi
        if [[ "${MODE}" == "set_nll" || "${MODE}" == "set_kd" || "${MODE}" == "norm_sft" ]]; then
            train_cmd+=(
                --set_source "${SET_SOURCE}"
                --tau_abs "${TAU_ABS}"
                --tau_rel "${TAU_REL}"
                --k_max "${K_MAX}"
                --tau_y "${TAU_Y}"
                --alpha_y "${ALPHA_Y}"
            )
        fi
        "${train_cmd[@]}"
    fi
fi

if [[ "${SKIP_EVAL}" == "1" ]]; then
    echo "[skip] SKIP_EVAL=1; skipping evaluation for '${RUN_NAME}'."
else
    EVAL_ARM_DIR="${EVAL_DIR}/${RUN_NAME}"
    if is_eval_done "${EVAL_ARM_DIR}"; then
        echo "[resume] Skipping eval arm '${RUN_NAME}' (${EVAL_ARM_DIR}/summary.json complete)."
    else
        if [[ "${IS_BASE}" == "0" && ! -d "${EVAL_MODEL_PATH}" ]]; then
            echo "[error] Expected trained checkpoint directory not found: ${EVAL_MODEL_PATH}" >&2
            exit 1
        fi
        echo "--- Evaluating ${RUN_NAME} (model=${EVAL_MODEL_PATH}, few_shot=${FEW_SHOT}, use_vllm=${USE_VLLM}) ---"
        eval_cmd=(
            "${PYTHON_BIN}" -m scripts.eval_benchmarks
            --model_path "${EVAL_MODEL_PATH}"
            --run_name "${RUN_NAME}"
            --benchmarks "${BENCHMARKS}"
            --output_dir "${EVAL_DIR}"
            --batch_size "${EVAL_BATCH_SIZE}"
            --mmlu_limit "${MMLU_LIMIT}"
            --n_samples "${MATH_N_SAMPLES}"
            --amc23_n_samples "${AMC23_N_SAMPLES}"
            --temperature "${TEMPERATURE}"
            --seed "${SEED}"
        )
        if [[ "${FEW_SHOT}" == "1" ]]; then
            eval_cmd+=(--few_shot)
        fi
        if [[ "${USE_VLLM}" == "1" ]]; then
            eval_cmd+=(
                --use_vllm
                --tensor_parallel_size "${TENSOR_PARALLEL_SIZE}"
                --gpu_memory_utilization "${GPU_MEMORY_UTILIZATION}"
            )
            if [[ -n "${MAX_MODEL_LEN}" ]]; then
                eval_cmd+=(--max_model_len "${MAX_MODEL_LEN}")
            fi
        fi
        if [[ "${TENSOR_PARALLEL_SIZE}" == "1" && "${CUDA_VISIBLE_DEVICES:-}" == *,* ]]; then
            CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES%%,*}" "${eval_cmd[@]}"
        else
            "${eval_cmd[@]}"
        fi
    fi
fi

if [[ "${SKIP_SUMMARY}" != "1" ]]; then
    "${PYTHON_BIN}" -m scripts.summarize_runs \
        --output_root "${OUTPUT_ROOT}" \
        --eval_dir "${EVAL_DIR}" \
        --benchmarks "${BENCHMARKS}"
fi
