# Token Set-NLL — TMLR Research Plan & Proof Checklist

**Target Venue:** Transactions on Machine Learning Research (TMLR)  
**TMLR Official Bar:**
1. *Claims & Evidence:* Are all claims accurately, convincingly, and rigorously supported?
2. *Audience Interest:* Would researchers in the post-training / LLM community want to know these findings?

---

## 1. Core Thesis & Falsifiable Claims

Standard supervised fine-tuning (SFT) forces a base language model to put 100% probability mass on a single arbitrary reference token $y^*_t$ at every position — generating its largest gradients on **non-semantic surface variations** (formatting, discourse connectives, punctuation, arbitrary variable names) and causing catastrophic forgetting of general capabilities (`MMLU-Pro`). Recent token-reweighting methods like DFT ($w_t = p_\theta(y^*_t)$) reduce forgetting on strong priors, but suffer severe multi-sample diversity collapse (`pass@16`, `mean_unique_boxed`) and under-learn when the base model is weak.

**Token Set-NLL** replaces the single-token target with a frozen-base candidate set $S_t \ni y^*_t$ (with termination/control tokens like `<eos>` strictly forced to singletons) and minimizes:
$$\mathcal{L}_{\text{Set-NLL}}(\theta) = -\frac{1}{N} \sum_{t} \log \sum_{u \in S_t} p_\theta(u \mid x, y_{<t})$$

### The 3 Claims We Must Prove (or Falsify Honestly)
1. **Claim 1 (Math vs. Forgetting Pareto Dominance):** Across **3 distinct model families** spanning both **strong-prior** (`Qwen/Qwen3-4B-Base`) and **weak-prior / skill-acquisition** (`google/gemma-3-4b-pt`, `meta-llama/Llama-3.1-8B`) regimes, Token Set-NLL achieves a strictly better trade-off between math performance (`MATH-500`, `AMC23`, `MinervaMath`) and out-of-domain general retention (`MMLU-Pro`) than both `SFT` and `DFT`.
2. **Claim 2 (Mechanistic Proof — Gradient Direction > Gradient Magnitude):** Under exact per-token gradient L1-norm matching ($\|\nabla_{z_t}\mathcal{L}\|_1 = 2(1 - M_t)$), **`set_nll` outperforms `norm_sft`** (which has identical candidate sets and identical gradient norm on every token, flipping *only* the sign on admitted alternatives $u \in S_t \setminus \{y^*_t\}$). This rules out the alternative hypothesis that Set-NLL works merely by down-weighting uncertain tokens.
3. **Claim 3 (Candidate Set Construction & Structural Design):**
   - **Token-type selectivity:** Candidate sets naturally expand primarily on phrasing, discourse connectives, punctuation, and variable names while staying mostly singletons on core arithmetic/operators.
   - **Blind vs. Answer-Privileged sets (`fs_blind` vs `fs_priv` vs `fs_overlap`):** Characterize empirically when simple answer-blind 4-shot sets suffice (strong base prior) vs. whether answer-privileged filtering (`fs_overlap`) helps on weaker base models.
   - **Control-token invariance (`<eos>` singleton rule):** Demonstrate cleanly why termination/control tokens (`<eos>`) MUST be excluded from set expansion when sets are elicited from multi-exemplar prompts (preventing the `1024`-token non-termination collapse observed before commit `71df5e7`).

---

## 2. Minimum Empirical Bar for TMLR Acceptance

| Requirement | Pass Criterion | Status |
| --- | --- | --- |
| **Uniform algorithm across all 3 families** | All reported `set_nll` / `norm_sft` arms use the `<eos>` singleton fix (`71df5e7`) | Gemma & Llama running with fix; **Qwen3-4B Set-NLL arms need re-run with fix** |
| **Cross-family generality (≥ 3 families)** | `Qwen3-4B-Base`, `Gemma-3-4B-pt`, `Llama-3.1-8B` evaluated on `MATH-500`, `AMC23@16`, `MinervaMath`, `MMLU-Pro@500` | Qwen done (pre-`<eos>` fix); Gemma & Llama running |
| **Pareto dominance over SFT & DFT** | Strictly above the SFT–DFT math-vs-MMLU-Pro frontier on all 3 families | Confirmed on Qwen3-4B (pre-fix); awaiting Gemma & Llama |
| **Mechanistic control (`set_nll > norm_sft`)** | Positive gap on core math across ≥ 2–3 model families | Confirmed on Qwen3-4B (+5.0 MATH-500, +4.0 AMC23); awaiting Gemma & Llama |
| **Gentler-SFT Pareto control** | Compare against `sft` with smaller LR (`5e-6`, `1e-5`) and/or `1 epoch` on flagship model so gains aren't explained by smaller effective step size (`gnorm`) | Pending (fast, uses existing 20k Qwen cache) |
| **Token-type analysis** | `scripts/analyze_token_sets.py` breakdown across all 3 models (showing what enters $S_t$ + `number -> number` rates across `fs_blind`/`fs_priv`/`fs_overlap`) | Ready to run (`OMP_NUM_THREADS=4`, ~20s CPU) |
| **Hyperparameter & diversity (`pass@16`) analysis** | Sweep `tau_abs` / `k_max` (from existing `K_ALT=31` cache) AND test shorter/lower-LR schedule to address 2-epoch logit over-sharpening (`M_t -> 0.999` by step ~50) | Pending (zero re-caching needed) |
| **`<eos>` ablation** | Keep 1 small table comparing pre-fix vs. post-fix `mean_gen_tokens` & accuracy (Gemma `1024.0` collapse + Qwen `+150–210` token bloat) | Data already captured for pre-fix; post-fix running |

---

## 3. Current Benchmark Snapshot (20k `NuminaMath-CoT`, 2 Epochs)

### `Qwen/Qwen3-4B-Base` *(Strong-prior regime; Set-NLL rows below are pre-`<eos>` fix and must be re-run with `71df5e7`)*
- `base_0shot`: `60.2%` MATH-500 | `24.8% / 75.0%` (`uniq 7.45`) AMC23 | `26.8%` MinervaMath | `50.0%` MMLU-Pro
- `base_4shot`: `72.0%` MATH-500 | `43.9% / 87.5%` (`uniq 5.03`) AMC23 | `37.9%` MinervaMath | `48.8%` MMLU-Pro
- `sft`: `68.2%` MATH-500 | `36.9% / 80.0%` (`uniq 6.85`) AMC23 | `29.4%` MinervaMath | `35.0%` MMLU-Pro *(−15.0 forgetting)*
- `dft`: `69.2%` MATH-500 | `40.5% / 72.5%` (`uniq 3.80`) AMC23 | `33.8%` MinervaMath | `39.2%` MMLU-Pro *(pass@16 collapse)*
- `set_nll_fs_blind` *(pre-`<eos>` fix)*: **`71.2%`** MATH-500 | **`42.8% / 75.0%`** (`uniq 3.38`) AMC23 | `30.9%` MinervaMath | **`44.4%`** MMLU-Pro
- `set_nll_fs_overlap` *(pre-`<eos>` fix)*: **`71.2%`** MATH-500 | **`43.4% / 72.5%`** (`uniq 3.98`) AMC23 | `28.7%` MinervaMath | `38.8%` MMLU-Pro
- `norm_sft_fs_overlap` *(pre-`<eos>` fix)*: `66.2%` MATH-500 | `39.4% / 70.0%` (`uniq 5.35`) AMC23 | `26.5%` MinervaMath | `39.6%` MMLU-Pro

### `google/gemma-3-4b-pt` *(Weak-prior regime; Set-NLL arms running now with `<eos>` fix `71df5e7`)*
- `base_0shot`: `15.2%` MATH-500 | `2.2% / 25.0%` AMC23 | `4.0%` MinervaMath | `1.8%` (`9.0%` boxed) MMLU-Pro
- `base_4shot`: `27.8%` MATH-500 | `8.0% / 40.0%` AMC23 | `9.2%` MinervaMath | `27.8%` (`94.0%` boxed) MMLU-Pro
- `sft`: `33.0%` MATH-500 | `10.9% / 52.5%` (`uniq 10.22`) AMC23 | `7.4%` MinervaMath | `14.2%` MMLU-Pro *(−13.6 forgetting)*
- `dft`: `27.2%` MATH-500 | `9.1% / 32.5%` (`uniq 5.62`) AMC23 | `5.5%` MinervaMath | `29.4%` MMLU-Pro *(stalls on math)*
- `set_nll_fs_blind`, `set_nll_fs_overlap`, `norm_sft_fs_overlap`: **running (`41508130`)**

### `meta-llama/Llama-3.1-8B` *(Weak-prior regime; Set-NLL arms queued with `<eos>` fix `71df5e7`)*
- `base_0shot`: `8.6%` MATH-500 | `1.7% / 25.0%` AMC23 | `2.2%` MinervaMath | `7.2%` (`26.6%` boxed) MMLU-Pro
- `base_4shot`: `22.2%` MATH-500 | `5.9% / 37.5%` AMC23 | `10.3%` MinervaMath | `38.0%` (`94.2%` boxed) MMLU-Pro
- `sft`: `29.4%` MATH-500 | `11.1% / 52.5%` (`uniq 10.15`) AMC23 | `12.9%` MinervaMath | `24.8%` MMLU-Pro *(−13.2 forgetting)*
- `dft`, `set_nll_fs_blind`, `set_nll_fs_overlap`, `norm_sft_fs_overlap`: **running (`41507653`)**

---

## 4. Phase-Transition Discovery & Revised `3 × 2 × 2` Factorial Plan (Set-KD + Support Gating)

Following completion of all three initial 20k runs (with MMLU-Pro re-graded via `scripts/regrade_mmlu_pro.py`), two mechanistic failure modes of un-gated Set-NLL emerged:
1. **Weak-prior epistemic deficit (Gemma-3-4B, Llama-3.1-8B):** Without a gold-support gate, un-gated Set-NLL admits wrong alternatives even when $p_{\text{fs}}(y^*_t) \ll 1$, causing `norm_sft_fs_overlap` to beat `set_nll_fs_overlap` across every benchmark (opposite sign from strong-prior `Qwen3-4B-Base`).
2. **Within-set AdamW entropy ratchet (all 3 families):** Dynamic `LogSumExp` self-weights $v \in \mathcal{S}_t$ by $p_\theta(v)/M_t$, driving `M_t -> 0.999` and collapsing `AMC23 uniq` / `pass@16`.

**Truncated Set-KD** decomposes cleanly (up to $\theta$-independent $H(q_t)$) into Set-NLL's out-of-set probability drain plus an explicit within-set conditional KL anchor:
$$\underbrace{\ell_{\text{Set-KD}}(\theta) - H(q_t)}_{\text{kl\_set } = D_{\text{KL}}(q_t \,\Vert\, p_\theta)} = \underbrace{-\log M_t(\theta)}_{\ell_{\text{Set-NLL}}(\theta)} + \underbrace{D_{\text{KL}}(q_t \,\Vert\, \tilde{p}_\theta)}_{\text{within-set shape anchor}}$$

**Cache-source weight semantics:** For `fs_blind`, both `y_scores` (`q0_probs`) and `alt_scores` come directly from $p_{\text{fs\_blind}}$. For `fs_overlap`, `y_scores = q0_probs` ($p_{\text{fs\_blind}}(y^*_t)$) while `alt_scores = min(p_blind, p_priv)`, yielding a conservative shrinkage toward $y^*_t$ whenever an alternative's probability drops under answer-privileged conditioning.

### Decision Gates & Next Experiments
1. **Step 2.0 (CPU Calibration):** Sweep $\tau_y \in \{0.0, 0.01, 0.02, 0.03, 0.05, 0.10, 0.15, 0.20\}$ and $\alpha_y \in \{0.0, 0.25, 0.50\}$ via `scripts/calibrate_gates.py` across all three 20k caches, inspect decoded tokens in $p_{\text{fs}}(y^*_t) \in [0.02, 0.10]$, and lock one uniform gated setting $(\tau_y^*, \alpha_y^*)$.
2. **Step 2.1 (`3 × 2 × 2` Factorial Sweep on `fs_blind`):** Run all 4 cells (`{set_nll, set_kd} × {tau_y=0.0, tau_y=tau_y*}`) post-`<eos>`-fix across `Qwen3-4B-Base`, `gemma-3-4b-pt`, and `Llama-3.1-8B`.
3. **Step 2.2 (Supplementary Controls):**
   - Gentler-SFT Pareto control (`sft` at `LR=5e-6`, `1e-5`, `EPOCHS=1`).
   - Hyperparameter / `fs_overlap` sensitivity (including post-`<eos>`-fix `Qwen3-4B-Base` `set_nll_fs_overlap` refresh).
   - Exact reproducibility metadata and honest reporting of failure modes (`<eos>` suppression, AdamW logit sharpening, and weak-prior sign flip).
