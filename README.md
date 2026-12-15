# base-sft-bridge

Training and evaluation harness for SFT, DFT, DFT-Bridge, and Token Set-NLL (`set_nll` / `norm_sft`) with boundary-safe separate tokenization alignment, native `AI-MO/NuminaMath-CoT` `\boxed{}` formatting + strict decontamination, and competition-math + MMLU-Pro evaluation.

## Layout

```text
base-sft-bridge/
├── pyproject.toml
├── README.md
├── src/
│   ├── __init__.py
│   ├── formatting.py        # Native Problem/Solution & privileged templates, stop sequences, separate tokenizer
│   ├── data.py              # Balanced \boxed extractor, NuminaMath-CoT/decontamination & GSM8K/MetaMathQA loaders
│   ├── sets.py              # Pure-PyTorch candidate token set materialization (materialize_token_sets)
│   ├── losses.py            # Weighted SFT/DFT/DFT-Bridge & Token Set-NLL / Norm-Matched SFT losses
│   └── eval_utils.py        # Thin-space math_verify \boxed{} grader & MMLU-Pro scoring
├── scripts/
│   ├── cache_q0.py          # Precompute frozen 4-shot target-token probabilities q_0
│   ├── cache_sets.py        # Precompute candidate token sets (fs_blind, fs_priv, fs_overlap) with KV-prefix reuse
│   ├── train.py             # Full-parameter bfloat16 AdamW trainer (shared batch order & cosine schedule)
│   ├── eval_benchmarks.py   # MATH-500, AMC23 (avg@16), MinervaMath, MMLU-Pro (stratified) evaluator
│   └── run_3way.sh          # End-to-end 3-way pipeline orchestrator
└── tests/
    ├── test_alignment.py
    ├── test_losses_and_eval.py
    └── test_token_set_nll.py
```

## Setup & Verification

```bash
pip install -e .
pytest -v
```

## Running the 3-Way Pipeline (GPU / Slurm)

```bash
bash scripts/run_3way.sh
```
