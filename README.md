# base-sft-bridge

Training and evaluation harness for SFT, DFT, DFT-Bridge, and Token Set-NLL (`set_nll` / `norm_sft`) with boundary-safe separate tokenization alignment, native `AI-MO/NuminaMath-CoT` `\boxed{}` formatting + strict decontamination, and competition-math + MMLU-Pro evaluation (HF and offline vLLM).

## Layout

```text
base-sft-bridge/
├── pyproject.toml
├── README.md
├── containers/
│   ├── Apptainer.def            # Slurm-safe Apptainer recipe (vllm-openai:v0.32.0 + wheel constraints)
│   └── Dockerfile               # Matching Docker recipe with reset batch entrypoint
├── src/
│   ├── __init__.py
│   ├── formatting.py            # Native Problem/Solution & privileged templates, stop sequences, separate tokenizer
│   ├── data.py                  # Balanced \boxed extractor, NuminaMath-CoT/decontamination & GSM8K/MetaMathQA loaders
│   ├── sets.py                  # Pure-PyTorch candidate token set materialization (materialize_token_sets)
│   ├── losses.py                # Weighted SFT/DFT/DFT-Bridge & Token Set-NLL / Norm-Matched SFT losses
│   └── eval_utils.py            # Thin-space math_verify \boxed{} grader, unbiased pass@k, & MMLU-Pro scoring
├── scripts/
│   ├── cache_q0.py              # Precompute frozen 4-shot target-token probabilities q_0
│   ├── cache_sets.py            # Precompute candidate token sets (fs_blind, fs_priv, fs_overlap) with KV-prefix reuse
│   ├── inspect_cache.py         # Human-readable CPU inspector for cached sets (inline view, per-token table, histogram)
│   ├── train.py                 # Full-parameter bfloat16 AdamW trainer (shared batch order & cosine schedule)
│   ├── eval_benchmarks.py       # MATH-500, AMC23 (avg@16/pass@k), MinervaMath, MMLU-Pro evaluator (HF + vLLM)
│   ├── summarize_runs.py        # Cross-arm comparison_summary.{md,json} aggregator
│   ├── run_cache.sh             # Standalone 1-GPU candidate set cacher (default K_ALT=31)
│   ├── run_arm.sh               # Standalone 1-GPU single-arm trainer + evaluator (parallel-safe)
│   ├── run_3way.sh              # Legacy 3-way SFT / DFT / DFT-Bridge orchestrator
│   ├── run_set_nll.sh           # Resumable end-to-end Token Set-NLL orchestrator
│   └── slurm_set_nll.sbatch     # Slurm 1-GPU launcher (single stage, job array, or full pipeline)
└── tests/
    ├── test_alignment.py
    ├── test_losses_and_eval.py
    ├── test_token_set_nll.py
    ├── test_eval_vllm_and_passk.py
    └── test_step2c_orchestration.py
```

## 1. Local CPU Setup & Unit Tests

```bash
pip install -e .
pytest -v
```

All unit tests run on CPU without requiring CUDA or `vllm` installed locally.

## 2. Building the Container (Apptainer / Docker)

Both container definitions base on `vllm/vllm-openai:v0.32.0` (CUDA 12.9; see comments at the top of each file for `v0.34.0` / CUDA 13.0 and `v0.35.0` / CUDA 13.2) and snapshot the base image's `torch`/`vllm`/`transformers` wheels into `/tmp/base_constraints.txt` before installing `math-verify==0.9.0`, `datasets`, `accelerate`, and `pytest`.

**Apptainer (recommended on Slurm clusters — put build scratch outside `/tmp`):**

```bash
export APPTAINER_TMPDIR="/scratch/${USER}/apptainer_tmp"
export APPTAINER_CACHEDIR="/scratch/${USER}/apptainer_cache"
mkdir -p "${APPTAINER_TMPDIR}" "${APPTAINER_CACHEDIR}"
apptainer build --fakeroot base_sft_bridge.sif containers/Apptainer.def
```

If `--fakeroot` is disabled on your cluster, pull the base image directly (`apptainer pull base_sft_bridge.sif docker://vllm/vllm-openai:v0.32.0`) and use the `--system-site-packages` `PYTHONPATH` overlay recipe documented in the header of `scripts/slurm_set_nll.sbatch`.

**Docker:**

```bash
docker build -f containers/Dockerfile -t base-sft-bridge:latest .
```

## 3. Pre-Staging Hugging Face Assets (Login Node)

For firewalled compute nodes without outbound internet access, download the model and datasets into shared scratch storage on a login node first:

```bash
export HF_HOME="/scratch/${USER}/hf_cache"
python3 - <<'PY'
from huggingface_hub import snapshot_download
from datasets import load_dataset

snapshot_download("Qwen/Qwen3-4B-Base")
for ds in (
    "AI-MO/NuminaMath-CoT",
    "HuggingFaceH4/MATH-500",
    "math-ai/amc23",
    "math-ai/minervamath",
    "TIGER-Lab/MMLU-Pro",
):
    load_dataset(ds)
PY
```

Then export `HF_HOME="/scratch/${USER}/hf_cache"`, `HF_HUB_OFFLINE=1`, and `HF_DATASETS_OFFLINE=1` when submitting Slurm jobs.

## 4. 200-Sample GPU Sanity Check

Before launching a full 100k-example run, verify caching, training, vLLM evaluation, and `comparison_summary.md` end-to-end on a single GPU in a few minutes:

```bash
MODEL="Qwen/Qwen3-4B-Base" \
MAX_TRAIN_SAMPLES=200 \
EPOCHS=1 \
SET_SOURCES="fs_overlap" \
RUN_NORM_SFT=1 \
MMLU_LIMIT=50 \
AMC23_N_SAMPLES=4 \
OUTPUT_ROOT="outputs/sanity_200" \
CACHE_PATH="data_cache/sets_sanity_200.pt" \
bash scripts/run_set_nll.sh
```

## 5. Multi-GPU (2x A100 80GB) & Slurm Submission

Because 3B–4B models fit comfortably on a single A100 80GB (and caching stores `K_ALT=31` alternatives by default so you can sweep `k_max` up to 32 from one cache), running **independent 1-GPU jobs** achieves ~2× throughput with zero DDP/TP overhead.

Create the Slurm log directory once, then launch modular jobs:

```bash
mkdir -p logs

# 1) Cache candidate sets on GPU 0 while evaluating raw base 0-shot/4-shot on GPU 1:
CACHE_JID=$(
  HF_HOME="/scratch/${USER}/hf_cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  sbatch --parsable scripts/slurm_set_nll.sbatch scripts/run_cache.sh Qwen/Qwen3-4B-Base
)
HF_HOME="/scratch/${USER}/hf_cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  sbatch scripts/slurm_set_nll.sbatch scripts/run_arm.sh Qwen/Qwen3-4B-Base base_0shot
HF_HOME="/scratch/${USER}/hf_cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  sbatch scripts/slurm_set_nll.sbatch scripts/run_arm.sh Qwen/Qwen3-4B-Base base_4shot

# 2) Once caching finishes, fan out all 6 training+eval arms (2 concurrent 1-GPU tasks via %2):
HF_HOME="/scratch/${USER}/hf_cache" HF_HUB_OFFLINE=1 HF_DATASETS_OFFLINE=1 \
  sbatch --dependency=afterok:${CACHE_JID} --array=0-5%2 \
  --output=logs/%x_%A_%a.out --error=logs/%x_%A_%a.err \
  --export=ALL,MODEL=Qwen/Qwen3-4B-Base,ARRAY_ARMS="sft dft set_nll_fs_blind set_nll_fs_priv set_nll_fs_overlap norm_sft_fs_overlap" \
  scripts/slurm_set_nll.sbatch
```

You can also run two different models side-by-side (`scripts/run_cache.sh Qwen/Qwen3-4B-Base` on GPU 0 and `scripts/run_cache.sh meta-llama/Llama-3.2-3B` on GPU 1), or run directly on a 2-GPU interactive node:

```bash
CUDA_VISIBLE_DEVICES=0 bash scripts/run_arm.sh Qwen/Qwen3-4B-Base sft &
CUDA_VISIBLE_DEVICES=1 bash scripts/run_arm.sh Qwen/Qwen3-4B-Base set_nll_fs_overlap &
```

- **Hyperparameter ablations without re-caching:** Pass `TAU_ABS`, `TAU_REL`, `K_MAX` (up to `K_ALT + 1 = 32`), and a custom `RUN_NAME` to `scripts/run_arm.sh`:
  `TAU_ABS=0.02 K_MAX=16 RUN_NAME=set_nll_fs_overlap_t002_k16 bash scripts/run_arm.sh Qwen/Qwen3-4B-Base set_nll_fs_overlap`
- **Inspecting cached token sets on CPU:** View inline `[y* | alt1:p1, alt2:p2]` annotations, per-position tables, and set-size histograms for any threshold before launching training:
  `python3 -m scripts.inspect_cache --cache_path data_cache/sets_Qwen3-4B-Base_n100000.pt --set_source fs_overlap --tau_abs 0.05 --tau_rel 0.25 --k_max 8 --compare_sources`
- **Full serial single-GPU run:** `sbatch scripts/slurm_set_nll.sbatch` (no extra args) runs `scripts/run_set_nll.sh`.
- **Resuming after preemption/timeout:** `RESUME=1` is enabled by default — resubmitting the exact same command skips completed cache/train/eval arms and atomically updates `${OUTPUT_ROOT}/comparison_summary.{md,json}`. Set `FORCE_RERUN=1` to ignore existing checkpoints and recompute.
- **Stage filters:** Override `SKIP_BASE_EVAL=1`, `SKIP_TRAIN=1`, `SKIP_EVAL=1`, `RUN_NORM_SFT=0`, or `USE_VLLM=0` via environment variables.
- **Enroot / Pyxis clusters:** Set `USE_CONTAINER=0` when submitting with `#SBATCH --container-image=...` so the job executes directly inside the Pyxis container.
