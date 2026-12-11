# base-sft-bridge

3-way training and evaluation harness (`sft` vs. `dft` vs. `dft_bridge`) with boundary-safe separate tokenization alignment, `AI-MO/NuminaMath-CoT` strict decontamination, and competition-math + MMLU-Pro evaluation.

## Layout

```text
base-sft-bridge/
├── pyproject.toml
├── README.md
├── src/
│   ├── __init__.py
│   ├── formatting.py        # Canonical XML envelope, exemplar builder, separate prompt/target tokenizer
│   ├── data.py              # Balanced \boxed extractor, NuminaMath-CoT/decontamination & GSM8K/MetaMathQA loaders
│   ├── losses.py            # Token-count-normalized weighted loss (sft / dft / dft_bridge)
│   └── eval_utils.py        # Thin-space math_verify grader, strict/lenient XML & MMLU-Pro scoring
├── scripts/
│   ├── cache_q0.py          # Precompute frozen 4-shot target-token probabilities q_0
│   ├── train.py             # Full-parameter bfloat16 AdamW trainer (shared batch order & cosine schedule)
│   ├── eval_benchmarks.py   # MATH-500, AMC23 (avg@16), MinervaMath, MMLU-Pro (stratified) evaluator
│   └── run_3way.sh          # End-to-end 3-way pipeline orchestrator
└── tests/
    ├── test_alignment.py
    └── test_losses_and_eval.py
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
