# Real-Model & Real-Dataset Workshop Short Papers (`papers/`)

Three Overleaf- and arXiv-compilable 4-page 2-column pure-ASCII LaTeX workshop short papers backed by **real GPU (`NVIDIA GeForce RTX 4090`, PyTorch 2.8.0+cu128, Triton 3.4.0)** and **real public scientific dataset** validations, with reproducible **vector SVG**, **native LaTeX TikZ/PGFPlots**, and **high-resolution PIL PNG** figures generated directly from [`../runpod/runpod_results/*.json`](../runpod/runpod_results/) and [`../benchmark_results.json`](../benchmark_results.json).

---

## Papers

### 1. [`03_question_first_vlm/`](./03_question_first_vlm/)
- **Title:** *Question-First Breaks Prompt-Time Visual Grounding: Formal Proof and Empirical Disproof on Qwen2.5-VL-3B*
- **Builds on:** Ghazanfari et al. ([arXiv:2612.18988](https://arxiv.org/abs/2612.18988), *Looking Without Seeing* — resolving the paper's untested Discussion conjecture)
- **Files:**
  - [`03_question_first_vlm/main.tex`](./03_question_first_vlm/main.tex) & [`references.bib`](./03_question_first_vlm/references.bib)
  - [`figures/fig1_qwen25vl_question_first.{svg,png,tex}`](./03_question_first_vlm/figures/) — Real `Qwen/Qwen2.5-VL-3B-Instruct` RTX 4090 ($n{=}30$) QA accuracy & decode entropy shift $\Delta H\%$ across Image-First `[I,Q,G]` vs. Question-First `[Q,I,G]`.
- **Verified Real-GPU Headlines (`vlm_question_first_results.json`):**
  - Formal causal-mask proof (Propositions 1 & 2): Question-First forces $A^{(\ell,h)}_{q,v}\equiv 0$, $\partial(K_Q,V_Q)/\partial I \equiv 0$, and $I(g_t; I \mid K_Q, V_Q) = 0$ after visual KV eviction.
  - Real `Qwen/Qwen2.5-VL-3B-Instruct` (RTX 4090, `bfloat16`, $n{=}30$): Image-First maintains $V{\to}Q{=}0.0860$, Full `96.67%`, Static Eviction `90.00%` (`75.21%` KV bytes saved, `-14.93%` $\Delta H$); Question-First zeroes $V{\to}Q{=}0.0000$, Full `66.67%`, Static Eviction **collapses to `30.00%`** (`-36.67` pts, `0/14` on spatial/quadrant tasks, `+32.60%` entropy spike).
  - Proactive `QuestionFirstGuard` detects `100.0%` (`30/30`, `0%` Image-First false positives) and restores exact `66.67%` parity while keeping `75.21%` Image-First KV savings; reactive `Adaptive` restores `60.00%` (`86.67%` re-hydration).

### 2. [`04_treecode_decoy_guard/`](./04_treecode_decoy_guard/)
- **Title:** *Mind the Outlier Leaf: Decoy-Cluster Mean Dilution, Decoupled Log-Space Guarding, and 4-Bit P2P Compression in Multipole Treecode Attention*
- **Builds on:** Bramas & Flint ([arXiv:2612.18616](https://arxiv.org/abs/2612.18616), BIRCH-TC)
- **Files:**
  - [`04_treecode_decoy_guard/main.tex`](./04_treecode_decoy_guard/main.tex) & [`references.bib`](./04_treecode_decoy_guard/references.bib)
  - [`figures/fig1_decoy_vs_diffuse.{svg,png,tex}`](./04_treecode_decoy_guard/figures/) — Synthetic high-$z$ ($7.75\sigma$) & 5th-PC ($\hat{\sigma}{=}0$) Rel. $L_2$ error vs. diffuse prose P2P Pareto (`+0.00%` guard vs. `+35.1%` Samuelson).
  - [`figures/fig2_vram_compression.{svg,png,tex}`](./04_treecode_decoy_guard/figures/) — Synthetic 128K single-KV-head VRAM breakdown (`32.0 -> 38.4 -> 16.9 -> 13.4 MB`, `2.39x` FP16 / `4.79x` FP32).
  - [`figures/fig3_qwen25_7b_rtx4090.{svg,png,tex}`](./04_treecode_decoy_guard/figures/) — Real `Qwen/Qwen2.5-7B-Instruct` ($N{=}8192$, Layers 7/14/21) decoy & 5th-PC error recovery, 895-leaf crest separation, and live patched Triton 3.4.0 parity.
- **Verified Real-GPU Headlines (`treecode_gpu_results.json`):**
  - Real `Qwen/Qwen2.5-7B-Instruct` ($N{=}8192$, RTX 4090, Layers 7/14/21, `895` diffuse prose leaves): **`0/895` false triggers** ($\kappa_{\max}{=}1.535\text{--}2.146{<}2.45$), **`+0.00%` P2P overhead**, bit-for-bit identical Rel. $L_2$.
  - Live patched upstream **Triton 3.4.0** kernel (`patch_detected: true`, Layer 14, `748.2` mean GPU leaves): `0` triggers, exact `0.002747` Rel. $L_2$ match, `347.43 us` vs. `494.80 us` vanilla.
  - Real-LLM `ucb_cap = 9.0` clamp discovery: even blanket Samuelson ($\beta{=}7.94$) suffers **`0%` recall** on all 3 layers; our **decoupled log-space guard** (`outlier_ucb_cap = 80.0` vs. Gaussian $Z_{\mathrm{tree}}^{\mathrm{gauss}}$) achieves **`100%` recall across all 3 layers** (decoy Rel. $L_2$ `0.838--0.946 -> 0.0093--0.0135`, up to **`90.0x`** reduction at `0.751%` P2P; 5th-PC Rel. $L_2$ `1.004--1.028 -> 0.0000` exact).
  - Honest real-LLM 4-bit caveat: `2.98x--4.25x` offload VRAM compression vs. FP16, while real Layer 14 channel/sink outliers raise diffuse Rel. $L_2$ (`0.0838 -> 0.5619`), motivating group-wise / sink-pinned 4-bit quantization.

### 3. [`06_bol_adapt_div/`](./06_bol_adapt_div/)
- **Title:** *Self-Calibrated and Antithetic Weight-Space Batch Bayesian Optimization*
- **Builds on:** Wang & Li ([arXiv:2612.18909](https://arxiv.org/abs/2612.18909), BOL — closing both Appendix E open problems; companion PyPI package `bol-opt==0.2.1`)
- **Files:**
  - [`06_bol_adapt_div/main.tex`](./06_bol_adapt_div/main.tex) & [`references.bib`](./06_bol_adapt_div/references.bib)
  - [`figures/fig1_regret_curves.{svg,png,tex}`](./06_bol_adapt_div/figures/) — Synthetic 10-round regret trajectories (Scenario A $N{=}4000, d{=}24$ & Scenario B $N{=}3200, d{=}16$).
  - [`figures/fig2_adaptive_ct_and_seeds.{svg,png,tex}`](./06_bol_adapt_div/figures/) — Online LOO-calibrated $c_t$ trajectory + 5-seed synthetic robustness.
  - [`figures/fig3_real_datasets.{svg,png,tex}`](./06_bol_adapt_div/figures/) — 10-seed real scientific dataset benchmark (MoleculeNet ESOL, UCI Concrete, NASA Airfoil) + ESOL LOO over-inflation & $c_{\max}{=}2.0$ damping.
- **Verified Real-Dataset Headlines (`bol_real_results.json`):**
  - `BOL-Div` reaches **`0.0000 +/- 0.0000`** (10/10 exact optimum) on UCI Concrete (`82.6` MPa, beating Vanilla `0.0051`) and NASA Airfoil (`-103.38` dB), and `0.0138` on MoleculeNet ESOL vs. Random `0.3057` (exact Theorem 2 angle `102.86 deg` at $q{=}8$).
  - Honest real-world LOO over-inflation finding on ESOL: unconstrained `BOL-Adapt` (`0.1770`, $c_t{=}11.33$) and `BOL-AdaptDiv` (`0.0792`, $c_t{=}10.71$) over-explore on noisy real targets vs. Vanilla (`0.0115`), whereas **damped `BOL-AdaptDiv (c_max=2.0)`** cuts ESOL regret **3.1x** (`0.0792 -> 0.0253`, $c_t{=}1.99$) while preserving `0.0051` on Concrete and `0.0000` on Airfoil.

---

## Reproducing Figures & Running Verification Tests

Zero `matplotlib` or local `pdflatex` is required (Python 3.9.6+, `numpy`, `scipy`, `Pillow` only):

```bash
# 1. Regenerate all 21 vector SVGs, native PGFPlots .tex figures, PIL PNG previews + supplemental_metrics.json
python3 papers/generate_figures.py

# 2. Verify zero hallucinated metrics vs. runpod/runpod_results/*.json & benchmark_results.json, balanced pure-ASCII LaTeX/BibTeX, and valid SVG/PNG/TikZ outputs across all 3 papers
python3 -m unittest discover -s papers -v
```

## Compiling on Overleaf or arXiv

All three manuscripts use **pure ASCII LaTeX** with standard TeX Live / arXiv packages (`article`, `geometry`, `times`, `microtype`, `amsmath`, `amssymb`, `amsthm`, `booktabs`, `multirow`, `array`, `enumitem`, `xcolor`, `algorithm`, `algpseudocode`, `tikz`, `pgfplots` with `groupplots`, `natbib`, `hyperref`, `titlesec`) and inline native `\input{figures/*.tex}` vector plots.

```bash
cd papers/03_question_first_vlm    && pdflatex main && bibtex main && pdflatex main && pdflatex main
cd papers/04_treecode_decoy_guard  && pdflatex main && bibtex main && pdflatex main && pdflatex main
cd papers/06_bol_adapt_div         && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

---

## Attribution

Reference arXiv identifiers ([arXiv:2612.18988](https://arxiv.org/abs/2612.18988), [arXiv:2612.18616](https://arxiv.org/abs/2612.18616), [arXiv:2612.18909](https://arxiv.org/abs/2612.18909)) follow the [arXiv API Terms of Use](https://info.arxiv.org/help/api/index.html).
