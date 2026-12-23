#!/usr/bin/env bash
set -euo pipefail

# Standalone 2-GPU Stage-2 GRPO arm runner (GRPO train + vLLM benchmark eval + summary).
#
# Usage:
#   bash scripts/run_grpo_arm.sh <BASE_MODEL> <ARM_NAME> [INIT_MODEL_PATH]
#
# Examples:
#   bash scripts/run_grpo_arm.sh meta-llama/Llama-3.1-8B base_0shot meta-llama/Llama-3.1-8B
#   bash scripts/run_grpo_arm.sh meta-llama/Llama-3.1-8B sft outputs/set_nll_runs/Llama-3.1-8B/sft/final
#   bash scripts/run_grpo_arm.sh meta-llama/Llama-3.1-8B set_nll_fs_blind_ty005_ay100

PYTHON_BIN="${PYTHON_BIN:-python3}"

BASE_MODEL="${1:-${BASE_MODEL:-}}"
ARM_NAME="${2:-${ARM_NAME:-}}"
if [[ -z "${BASE_MODEL}" || -z "${ARM_NAME}" ]]; then
    echo "Usage: bash scripts/run_grpo_arm.sh <BASE_MODEL> <ARM_NAME> [INIT_MODEL_PATH]" >&2
    exit 2
fi

MODEL_BASENAME="$(basename "${BASE_MODEL}")"
if [[ -n "${3:-}" ]]; then
    INIT_MODEL_PATH="$3"
elif [[ "${ARM_NAME}" == "base_0shot" ]]; then
    INIT_MODEL_PATH="${BASE_MODEL}"
else
    INIT_MODEL_PATH="outputs/set_nll_runs/${MODEL_BASENAME}/${ARM_NAME}/final"
fi

RUN_NAME="${RUN_NAME:-${ARM_NAME}}"
OUTPUT_ROOT="${OUTPUT_ROOT:-outputs/grpo_runs/${MODEL_BASENAME}}"
ARM_DIR="${OUTPUT_ROOT}/${RUN_NAME}"
EVAL_DIR="${EVAL_DIR:-${OUTPUT_ROOT}/eval}"

NUM_GENERATIONS="${NUM_GENERATIONS:-16}"
PROMPTS_PER_STEP="${PROMPTS_PER_STEP:-16}"
MAX_STEPS="${MAX_STEPS:-200}"
PPO_EPOCHS="${PPO_EPOCHS:-1}"
MICRO_BATCH_SIZE="${MICRO_BATCH_SIZE:-2}"
MAX_NEW_TOKENS="${MAX_NEW_TOKENS:-1024}"
TEMPERATURE="${TEMPERATURE:-1.0}"
TOP_P="${TOP_P:-1.0}"
LR="${LR:-1e-6}"
WEIGHT_DECAY="${WEIGHT_DECAY:-0.0}"
WARMUP_RATIO="${WARMUP_RATIO:-0.05}"
MAX_GRAD_NORM="${MAX_GRAD_NORM:-1.0}"
CLIP_EPS="${CLIP_EPS:-0.2}"
CLIP_EPS_HIGH="${CLIP_EPS_HIGH:-${CLIP_EPS}}"
ADV_NORM="${ADV_NORM:-none}"
KL_BETA="${KL_BETA:-0.0}"
FORMAT_REWARD="${FORMAT_REWARD:-0.0}"
NUM_PROMPTS="${NUM_PROMPTS:-8192}"
PROMPT_OFFSET="${PROMPT_OFFSET:-100000}"
DATA_SEED="${DATA_SEED:-42}"
SAVE_EVERY="${SAVE_EVERY:-100}"
SEED="${SEED:-42}"
GPU_MEMORY_UTILIZATION="${GPU_MEMORY_UTILIZATION:-0.88}"
MAX_MODEL_LEN="${MAX_MODEL_LEN:-4096}"
WEIGHT_SYNC_MODE="${WEIGHT_SYNC_MODE:-auto}"

BENCHMARKS="${BENCHMARKS:-math500,amc23,minervamath,mmlu_pro}"
EVAL_TEMP="${EVAL_TEMP:-0.6}"
AMC23_N_SAMPLES="${AMC23_N_SAMPLES:-16}"
MMLU_LIMIT="${MMLU_LIMIT:-500}"
EVAL_MAX_MODEL_LEN="${EVAL_MAX_MODEL_LEN:-}"
EVAL_INTERMEDIATE="${EVAL_INTERMEDIATE:-0}"

RESUME="${RESUME:-1}"
FORCE_RERUN="${FORCE_RERUN:-0}"
SKIP_TRAIN="${SKIP_TRAIN:-0}"
SKIP_EVAL="${SKIP_EVAL:-0}"
SKIP_SUMMARY="${SKIP_SUMMARY:-0}"

can_resume() {
    [[ "${RESUME}" == "1" && "${FORCE_RERUN}" != "1" ]]
}

is_grpo_train_done() {
    local arm_dir="$1"
    if ! can_resume \
        || [[ ! -f "${arm_dir}/final/config.json" ]] \
        || [[ ! -f "${arm_dir}/grpo_metrics.jsonl" ]]; then
        return 1
    fi
    if [[ ! -f "${arm_dir}/grpo_config.json" ]]; then
        return 1
    fi
    local rc=0
    "${PYTHON_BIN}" - \
        "${arm_dir}/grpo_config.json" \
        "${INIT_MODEL_PATH}" "${NUM_GENERATIONS}" "${PROMPTS_PER_STEP}" "${MAX_STEPS}" \
        "${PPO_EPOCHS}" "${MAX_NEW_TOKENS}" "${TEMPERATURE}" "${TOP_P}" \
        "${LR}" "${WEIGHT_DECAY}" "${WARMUP_RATIO}" "${MAX_GRAD_NORM}" \
        "${CLIP_EPS}" "${CLIP_EPS_HIGH}" "${ADV_NORM}" \
        "${KL_BETA}" "${FORMAT_REWARD}" "${NUM_PROMPTS}" "${PROMPT_OFFSET}" \
        "${DATA_SEED}" "${SEED}" <<'PY' || rc=$?
import json
import math
import sys

(
    cfg_path,
    req_model_path,
    req_g,
    req_p,
    req_steps,
    req_ppo_ep,
    req_max_tok,
    req_temp,
    req_top_p,
    req_lr,
    req_wd,
    req_warm,
    req_gnorm,
    req_eps,
    req_eps_hi,
    req_adv,
    req_kl,
    req_fmt,
    req_num_prompts,
    req_off,
    req_dseed,
    req_seed,
) = sys.argv[1:23]
try:
    with open(cfg_path, "r", encoding="utf-8") as fh:
        cfg = json.load(fh)
    if not isinstance(cfg, dict):
        sys.exit(2)
    if str(cfg.get("model_path", "")) != req_model_path:
        sys.exit(2)
    for k, req in (
        ("num_generations", int(req_g)),
        ("prompts_per_step", int(req_p)),
        ("max_steps", int(req_steps)),
        ("ppo_epochs", int(req_ppo_ep)),
        ("max_new_tokens", int(req_max_tok)),
        ("num_prompts", int(req_num_prompts)),
        ("prompt_offset", int(req_off)),
        ("data_seed", int(req_dseed)),
        ("seed", int(req_seed)),
    ):
        if int(cfg.get(k, -1)) != req:
            sys.exit(2)
    if str(cfg.get("adv_norm", "")) != req_adv:
        sys.exit(2)
    for k, req in (
        ("temperature", float(req_temp)),
        ("top_p", float(req_top_p)),
        ("lr", float(req_lr)),
        ("weight_decay", float(req_wd)),
        ("warmup_ratio", float(req_warm)),
        ("max_grad_norm", float(req_gnorm)),
        ("clip_eps", float(req_eps)),
        ("clip_eps_high", float(req_eps_hi)),
        ("kl_beta", float(req_kl)),
        ("format_reward", float(req_fmt)),
    ):
        if not math.isclose(float(cfg.get(k, float("nan"))), req, rel_tol=1e-6, abs_tol=1e-12):
            sys.exit(2)
except Exception:
    sys.exit(2)
sys.exit(0)
PY
    if [[ "${rc}" == "2" ]]; then
        echo "[error] Existing GRPO checkpoint at '${arm_dir}' has mismatched/corrupt grpo_config.json." >&2
        echo "        Set RUN_NAME=<distinct_name> to avoid overwriting, or FORCE_RERUN=1 to retrain in place." >&2
        exit 1
    fi
    return "${rc}"
}

is_grpo_eval_done() {
    local eval_arm_dir="$1"
    local ckpt_path="$2"
    local summary_file="${eval_arm_dir}/summary.json"
    if [[ "${DID_TRAIN}" == "1" ]] || ! can_resume || [[ ! -f "${summary_file}" ]]; then
        return 1
    fi
    if [[ -f "${ckpt_path}/config.json" && "${ckpt_path}/config.json" -nt "${summary_file}" ]]; then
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

echo "=== Stage-2 Dr. GRPO Arm Runner ==="
echo "BASE_MODEL=${BASE_MODEL} ARM_NAME=${ARM_NAME} RUN_NAME=${RUN_NAME}"
echo "INIT_MODEL_PATH=${INIT_MODEL_PATH}"
echo "ARM_DIR=${ARM_DIR} G=${NUM_GENERATIONS} P=${PROMPTS_PER_STEP} STEPS=${MAX_STEPS} OFFSET=${PROMPT_OFFSET}"

DID_TRAIN=0
if [[ "${SKIP_TRAIN}" == "1" ]]; then
    echo "[skip] SKIP_TRAIN=1; skipping GRPO training."
elif is_grpo_train_done "${ARM_DIR}"; then
    echo "[resume] Skipping GRPO training for '${RUN_NAME}' (${ARM_DIR}/final/config.json verified)."
else
    DID_TRAIN=1
    "${PYTHON_BIN}" -m scripts.train_grpo \
        --model_path "${INIT_MODEL_PATH}" \
        --output_dir "${ARM_DIR}" \
        --num_generations "${NUM_GENERATIONS}" \
        --prompts_per_step "${PROMPTS_PER_STEP}" \
        --max_steps "${MAX_STEPS}" \
        --ppo_epochs "${PPO_EPOCHS}" \
        --micro_batch_size "${MICRO_BATCH_SIZE}" \
        --max_new_tokens "${MAX_NEW_TOKENS}" \
        --temperature "${TEMPERATURE}" \
        --top_p "${TOP_P}" \
        --lr "${LR}" \
        --weight_decay "${WEIGHT_DECAY}" \
        --warmup_ratio "${WARMUP_RATIO}" \
        --max_grad_norm "${MAX_GRAD_NORM}" \
        --clip_eps "${CLIP_EPS}" \
        --clip_eps_high "${CLIP_EPS_HIGH}" \
        --adv_norm "${ADV_NORM}" \
        --kl_beta "${KL_BETA}" \
        --format_reward "${FORMAT_REWARD}" \
        --num_prompts "${NUM_PROMPTS}" \
        --prompt_offset "${PROMPT_OFFSET}" \
        --data_seed "${DATA_SEED}" \
        --save_every "${SAVE_EVERY}" \
        --seed "${SEED}" \
        --gpu_memory_utilization "${GPU_MEMORY_UTILIZATION}" \
        --max_model_len "${MAX_MODEL_LEN}" \
        --weight_sync_mode "${WEIGHT_SYNC_MODE}"
fi

eval_one_ckpt() {
    local ckpt_path="$1"
    local eval_run_name="$2"
    local eval_arm_dir="${EVAL_DIR}/${eval_run_name}"
    if is_grpo_eval_done "${eval_arm_dir}" "${ckpt_path}"; then
        echo "[resume] Skipping eval '${eval_run_name}' (${eval_arm_dir}/summary.json complete)."
        return 0
    fi
    if [[ ! -d "${ckpt_path}" ]]; then
        echo "[error] Checkpoint directory not found: ${ckpt_path}" >&2
        exit 1
    fi
    local eval_gpu="${CUDA_VISIBLE_DEVICES:-0}"
    eval_gpu="${eval_gpu%%,*}"
    echo "--- Evaluating ${eval_run_name} (${ckpt_path}) on GPU ${eval_gpu} ---"
    eval_cmd=(
        "${PYTHON_BIN}" -m scripts.eval_benchmarks
        --model_path "${ckpt_path}"
        --run_name "${eval_run_name}"
        --benchmarks "${BENCHMARKS}"
        --output_dir "${EVAL_DIR}"
        --mmlu_limit "${MMLU_LIMIT}"
        --n_samples 1
        --amc23_n_samples "${AMC23_N_SAMPLES}"
        --temperature "${EVAL_TEMP}"
        --seed "${SEED}"
        --use_vllm
        --tensor_parallel_size 1
        --gpu_memory_utilization 0.90
    )
    if [[ -n "${EVAL_MAX_MODEL_LEN}" ]]; then
        eval_cmd+=(--max_model_len "${EVAL_MAX_MODEL_LEN}")
    fi
    CUDA_VISIBLE_DEVICES="${eval_gpu}" "${eval_cmd[@]}"
}

if [[ "${SKIP_EVAL}" == "1" ]]; then
    echo "[skip] SKIP_EVAL=1; skipping evaluation."
else
    if [[ "${EVAL_INTERMEDIATE}" == "1" ]]; then
        for ckpt in "${ARM_DIR}"/step_*; do
            if [[ -d "${ckpt}" && -f "${ckpt}/config.json" ]]; then
                step_tag="$(basename "${ckpt}")"
                eval_one_ckpt "${ckpt}" "${RUN_NAME}_${step_tag}"
            fi
        done
    fi
    eval_one_ckpt "${ARM_DIR}/final" "${RUN_NAME}"
fi

if [[ "${SKIP_SUMMARY}" != "1" ]]; then
    "${PYTHON_BIN}" -m scripts.summarize_runs \
        --output_root "${OUTPUT_ROOT}" \
        --eval_dir "${EVAL_DIR}" \
        --benchmarks "${BENCHMARKS}"
fi
