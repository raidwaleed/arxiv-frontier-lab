# Technical Notes & Empirical Measurements (`papers/`)

Three pure-ASCII LaTeX technical notes documenting empirical measurements on an **NVIDIA GeForce RTX 4090** (PyTorch `2.8.0+cu128`, CUDA `12.8`, Triton `3.4.0`) and three public tabular datasets, with reproducible vector SVG, native LaTeX TikZ/PGFPlots, and PIL PNG figures generated directly from [`../runpod/runpod_results/*.json`](../runpod/runpod_results/) and [`../benchmark_results.json`](../benchmark_results.json).

> **Scope note:** These are engineering technical notes and empirical measurements rather than submission-ready conference papers. Each abstract states its limitations directly (small self-generated VLM set, planted adversarial KV probes, and real-data GP-BO wins / LOO failure on ESOL).

---

## Notes

### 1. [`03_question_first_vlm/`](./03_question_first_vlm/)
- **Title:** *Measuring Question-First Degradation Under Post-Prefill Visual KV Eviction on Qwen2.5-VL-3B*
- **Author:** Raidh Shaaz Waleed
- **Reference:** Ghazanfari, Heidari Sorkhehdizaj, & Wei ([arXiv:2612.18988](https://arxiv.org/abs/2612.18988), *Looking Without Seeing*)
- **Files:**
  - [`03_question_first_vlm/main.tex`](./03_question_first_vlm/main.tex) & [`references.bib`](./03_question_first_vlm/references.bib)
  - [`figures/fig1_qwen25vl_question_first.{svg,png,tex}`](./03_question_first_vlm/figures/)
- **Measured Results (`runpod/runpod_results/vlm_question_first_results.json`, `n=30` self-generated items):**
  - Causal masking forces `V->Q = 0.0000` under Question-First (`[Q, I, G]`), so evicting image KV states after prefill removes visual information from the question span (an expected architectural consequence).
  - On `Qwen/Qwen2.5-VL-3B-Instruct` (`n=30` self-generated geometric 4-option scenes): Image-First achieves `96.67%` (`29/30`) Full KV and `90.00%` (`27/30`) Static Eviction (`75.21%` KV bytes saved, `-14.93%` entropy shift); Question-First starts lower at `66.67%` (`20/30`) Full KV and drops to `30.00%` (`9/30`, `-36.67` pts, `0/14` spatial/quadrant, `+32.60%` entropy shift) under Static Eviction.
  - A simple prefill token-order check (`QuestionFirstGuard`) flags `30/30` Question-First prompts (`0/30` Image-First) and skips eviction to match Full KV (`20/30`); our uncalibrated reactive `Adaptive` entropy heuristic recovers `18/30` (`60.00%`) on Question-First but false-triggers on `30/30` Image-First prompts.

### 2. [`04_treecode_decoy_guard/`](./04_treecode_decoy_guard/)
- **Title:** *Clamping and Planted-Outlier Failure Modes in Multipole Treecode Attention: A Real-KV Study of BIRCH-TC on Qwen2.5-7B*
- **Author:** Raidh Shaaz Waleed
- **Reference:** Bramas & Flint ([arXiv:2612.18616](https://arxiv.org/abs/2612.18616), *Treecode Attention / BIRCH-TC*)
- **Files:**
  - [`04_treecode_decoy_guard/main.tex`](./04_treecode_decoy_guard/main.tex) & [`references.bib`](./04_treecode_decoy_guard/references.bib)
  - [`figures/fig1_decoy_vs_diffuse.{svg,png,tex}`](./04_treecode_decoy_guard/figures/), [`figures/fig2_vram_compression.{svg,png,tex}`](./04_treecode_decoy_guard/figures/), [`figures/fig3_qwen25_7b_rtx4090.{svg,png,tex}`](./04_treecode_decoy_guard/figures/)
- **Measured Results (`runpod/runpod_results/treecode_gpu_results.json`, `Qwen/Qwen2.5-7B-Instruct`, `N=8192`, Layers 7/14/21):**
  - **Upstream `ucb_cap = 9.0` clamp bug:** On real high-norm `Qwen2.5-7B` KV caches, Eq. (13)'s hardcoded `9.0` clamp causes both Vanilla (`beta=2.2`) and blanket Samuelson (`beta=7.94`) to miss `0/3` layers on constructed planted decoy (`z=7.81sigma`) and planted 5th-PC (`sigma_hat=0`) probes.
  - **Zero triggers on natural prose:** Across all `895` unmodified diffuse leaves, the crest-factor guard triggers `0/895` times (`kappa_max = 1.535--2.146 < 2.45`, `+0.00%` P2P overhead, identical outputs to Vanilla; patched Triton `3.4.0` Layer 14 matches Vanilla at `0.002747` Rel. `L2`, `347.43 us` vs `494.80 us`, `0` triggers across `748.2` mean leaves). Vanilla already hits the natural embedded passcode on `3/3` layers; on Layer 21 diffuse prose, Vanilla has `0.6471` Rel. `L2` and the guard leaves it unchanged.
  - **Planted probes & negative 4-bit finding:** The decoupled log-space guard (`C_out = 80.0`) hits `3/3` planted decoy leaves (`0.0093--0.0135` Rel. `L2` at `0.751%` P2P) and `3/3` planted 5th-PC leaves (`0.0000` Rel. `L2`). Uniform per-leaf 4-bit P2P + cold offload projects `2.98x--4.24x` VRAM compression vs FP16, but real Layer 14 channel outliers degrade diffuse Rel. `L2` (`0.0838 -> 0.5619`), confirming per-channel/group-wise quantization is needed.

### 3. [`06_bol_adapt_div/`](./06_bol_adapt_div/)
- **Title:** *Technical Note: On LOO Variance Calibration and Antithetic Sampling in the Bayesian Optimization Layer*
- **Author:** Raidh Shaaz Waleed
- **Reference:** Wang & Li ([arXiv:2612.18909](https://arxiv.org/abs/2612.18909), *Traveling Light / BOL*; companion local package `bol-opt==0.2.1`)
- **Files:**
  - [`06_bol_adapt_div/main.tex`](./06_bol_adapt_div/main.tex) & [`references.bib`](./06_bol_adapt_div/references.bib)
  - [`figures/fig1_regret_curves.{svg,png,tex}`](./06_bol_adapt_div/figures/), [`figures/fig2_adaptive_ct_and_seeds.{svg,png,tex}`](./06_bol_adapt_div/figures/), [`figures/fig3_real_datasets.{svg,png,tex}`](./06_bol_adapt_div/figures/)
- **Measured Results (`runpod/runpod_results/bol_real_results.json`, 10 seeds, `q=8`, 10 rounds):**
  - **Real-data baseline comparison:** Standard `GP-BO (Kriging Believer)` beats every BOL variant on MoleculeNet ESOL (`0.0010 +/- 0.0019` vs Vanilla BOL `0.0115 +/- 0.0344` and `BOL-Div` `0.0138 +/- 0.0336`), ties `BOL-Div` on UCI Concrete (`0.0000 +/- 0.0000`), ties all non-random methods on saturated NASA Airfoil (`0.0000 +/- 0.0000`), and runs roughly `2x` faster at `N <= 1503` (`0.23--0.24 s` vs `0.40--0.54 s`).
  - **Negative LOO inflation finding & cap:** Uncapped `BOL-Adapt` (`c_max=12`) over-explores severely on noisy ESOL targets (`c_t=11.33`, regret `0.1770 +/- 0.0978`, ~`15x` worse than Vanilla `0.0115`); capping `BOL-AdaptDiv` at `c_max=2.0` cuts ESOL regret `3.1x` vs uncapped `BOL-AdaptDiv` (`0.0792 -> 0.0253 +/- 0.0447`), though it still trails Vanilla BOL (`0.0115`) and GP-BO (`0.0010`).

---

## Reproducing Figures & Running Verification Tests

Zero `matplotlib` or local `pdflatex` is required (Python 3.9.6+, `numpy`, `scipy`, `Pillow` only):

```bash
# 1. Regenerate all 21 vector SVGs, native PGFPlots .tex figures, PIL PNG previews + supplemental_metrics.json
python3 papers/generate_figures.py

# 2. Verify metrics against runpod/runpod_results/*.json & benchmark_results.json, balanced pure-ASCII LaTeX/BibTeX, author/disclosure rules, and SVG/PNG/TikZ outputs
python3 -m unittest discover -s papers -v
```

## Compiling LaTeX Locally or on Overleaf

All three notes use pure-ASCII LaTeX with standard TeX Live packages and inline `\input{figures/*.tex}` plots:

```bash
cd papers/03_question_first_vlm    && pdflatex main && bibtex main && pdflatex main && pdflatex main
cd papers/04_treecode_decoy_guard  && pdflatex main && bibtex main && pdflatex main && pdflatex main
cd papers/06_bol_adapt_div         && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

---

## Attribution

Reference arXiv identifiers ([arXiv:2612.18988](https://arxiv.org/abs/2612.18988), [arXiv:2612.18616](https://arxiv.org/abs/2612.18616), [arXiv:2612.18909](https://arxiv.org/abs/2612.18909)) follow the [arXiv API Terms of Use](https://info.arxiv.org/help/api/index.html).
