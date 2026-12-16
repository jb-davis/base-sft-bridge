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
│   ├── train.py                 # Full-parameter bfloat16 AdamW trainer (shared batch order & cosine schedule)
│   ├── eval_benchmarks.py       # MATH-500, AMC23 (avg@16/pass@k), MinervaMath, MMLU-Pro evaluator (HF + vLLM)
│   ├── summarize_runs.py        # Cross-arm comparison_summary.{md,json} aggregator
│   ├── run_3way.sh              # Legacy 3-way SFT / DFT / DFT-Bridge orchestrator
│   ├── run_set_nll.sh           # Resumable end-to-end Token Set-NLL orchestrator
│   └── slurm_set_nll.sbatch     # Slurm batch launcher (Apptainer/Singularity + Enroot/Pyxis passthrough)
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

## 5. Full Slurm Submission & Resume

Create the Slurm log directory once, then submit:

```bash
mkdir -p logs
HF_HOME="/scratch/${USER}/hf_cache" \
HF_HUB_OFFLINE=1 \
HF_DATASETS_OFFLINE=1 \
SIF_PATH="${PWD}/base_sft_bridge.sif" \
sbatch scripts/slurm_set_nll.sbatch
```

- **Resuming after preemption/timeout:** `RESUME=1` is enabled by default — resubmitting the exact same command skips completed cache/train/eval arms and regenerates `${OUTPUT_ROOT}/comparison_summary.{md,json}`. Set `FORCE_RERUN=1` to ignore existing checkpoints and recompute.
- **Stage filters:** Override `SKIP_BASE_EVAL=1`, `SKIP_TRAIN=1`, `SKIP_EVAL=1`, `RUN_NORM_SFT=0`, or `USE_VLLM=0` via environment variables.
- **Enroot / Pyxis clusters:** Set `USE_CONTAINER=0` when submitting with `#SBATCH --container-image=...` so the job executes `scripts/run_set_nll.sh` directly inside the Pyxis container.
