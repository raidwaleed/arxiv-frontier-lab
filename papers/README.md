# Workshop Short Papers (`papers/`)

Two Overleaf- and arXiv-compilable 4-page LaTeX workshop short papers turning the strongest Wave~1 discoveries of **arXiv Frontier Lab** into publication-ready manuscripts with reproducible **vector SVG**, **native LaTeX TikZ/PGFPlots**, and **high-resolution PIL PNG** figures generated directly from [`../benchmark_results.json`](../benchmark_results.json).

---

## Papers

### 1. [`04_treecode_decoy_guard/`](./04_treecode_decoy_guard/)
- **Title:** *Mind the Outlier Leaf: Adversarial Decoy-Cluster Mean Dilution and 4-Bit P2P Compression in Multipole Treecode Attention*
- **Builds on:** Bramas & Flint ([arXiv:2612.18616](https://arxiv.org/abs/2612.18616), BIRCH-TC)
- **Files:**
  - [`04_treecode_decoy_guard/main.tex`](./04_treecode_decoy_guard/main.tex) & [`references.bib`](./04_treecode_decoy_guard/references.bib)
  - [`figures/fig1_decoy_vs_diffuse.{svg,png,tex}`](./04_treecode_decoy_guard/figures/) — Adversarial high-$z$ ($7.75\sigma$) & 5th-PC ($\hat{\sigma}{=}0$) Rel.\ $L_2$ error vs.\ diffuse prose P2P traffic Pareto (`+0.00%` guard overhead vs.\ `+35.1%` Samuelson bloat).
  - [`figures/fig2_vram_compression.{svg,png,tex}`](./04_treecode_decoy_guard/figures/) — 128K single-KV-head VRAM breakdown (`32.0 -> 38.4 -> 16.9 -> 13.4 MB`) and compression ratios (`2.39x` FP16 / `4.79x` FP32).
- **Headline Contributions:**
  - Formal parallel-axis radius dilution + Samuelson inequality proof explaining why Gaussian EVT-MAC ($\beta{=}2.2$) suffers `0%` P2P recall (`1.04254` Rel.\ $L_2$) on decoy leaves and why blanket Samuelson still fails on 5th-PC needles.
  - **1-float-per-leaf radial crest-factor outlier guard** (`r_max_eff = clip((crest - 2.45)/0.5, 0, 1) * r_max`, +2 FP16 bytes/leaf): lifts recall `0% -> 100%` (`58.3x` lower Rel.\ $L_2$ on high-$z$ decoy; `122.5x` lower on 5th-PC needle) at `+0.00%` diffuse P2P overhead (`0/81` leaves triggered).
  - **Per-leaf 4-bit asymmetric nibble-packed P2P + cold-leaf host offload**: turns Section~7's `1.20x` FP16 overhead into `2.39x` FP16 (`4.79x` FP32) VRAM compression at `+0.00070` diffuse Rel.\ $L_2$ delta (`0.01849 -> 0.01919`).

### 2. [`06_bol_adapt_div/`](./06_bol_adapt_div/)
- **Title:** *Self-Calibrated and Antithetic Weight-Space Batch Bayesian Optimization*
- **Builds on:** Wang & Li ([arXiv:2612.18909](https://arxiv.org/abs/2612.18909), BOL — closing both Appendix~E open problems; companion PyPI package `bol-opt==0.2.1`)
- **Files:**
  - [`06_bol_adapt_div/main.tex`](./06_bol_adapt_div/main.tex) & [`references.bib`](./06_bol_adapt_div/references.bib)
  - [`figures/fig1_regret_curves.{svg,png,tex}`](./06_bol_adapt_div/figures/) — Exact 10-round regret trajectories for Scenario~A ($N{=}4000, d{=}24$) and Scenario~B ($N{=}3200, d{=}16$).
  - [`figures/fig2_adaptive_ct_and_seeds.{svg,png,tex}`](./06_bol_adapt_div/figures/) — Online LOO-calibrated $c_t$ trajectory on Scenario~B + 5-seed robustness (`seeds 0..4`, mean $\pm$ SD).
- **Headline Contributions:**
  - Exact Sherman--Morrison leave-one-out hat-matrix residual proof ($r_{\mathrm{loo},i} = (y_i - \hat{y}_i)/(1 - h_{ii})$) calibrating Proposition~2 online via $c_t = \max(0, (\overline{r_{\mathrm{loo}}^2} - \sigma^2)/\sigma^2)$ without refitting (`BOL-Adapt`).
  - Mezzadri Haar-QR orthogonal + antipodal hypothesis sampling (`BOL-Div`) achieving exact $\mathcal{N}(0,I_p)$ marginals and optimal pairwise repulsion $\overline{\cos} = -1/(q-1)$ ($\bar{\theta}=96.0^\circ$ at $q=16$), unified with symmetric pair-matched inflation (`BOL-AdaptDiv`) proving exact zero posterior mean drift ($\frac{1}{q}\sum_b \tilde{w}_{t,b} = \mu_t$).
  - Empirical results: `BOL-Div` cuts Scenario~A regret `3.0x` vs.\ Vanilla BOL (`1.0313 -> 0.3428`, `3.71x` faster than GP-BO); `BOL-Adapt` & `BOL-AdaptDiv` drive misspecified Scenario~B regret from `2.8552` to **`0.0000`** (`4.26x` / `3.94x` vs.\ GP-BO); across 5 sequential seeds (`0..4`), `BOL-AdaptDiv` is the strongest all-regime default (`0.8237` on Scenario~A; `0.3199` with `4/5` exact global hits on Scenario~B).

---

## Reproducing Figures & Running Verification Tests

Zero `matplotlib` or local `pdflatex` is required (Python 3.9.6+, `numpy`, `scipy`, `Pillow` only):

```bash
# 1. Regenerate all vector SVGs, native PGFPlots .tex figures, PIL PNG previews, and supplemental_metrics.json
python3 papers/generate_figures.py

# 2. Verify zero hallucinated metrics vs. benchmark_results.json, balanced LaTeX/BibTeX, and valid SVG/PNG/TikZ outputs
python3 -m unittest discover -s papers -v
```

## Compiling on Overleaf or arXiv

Both manuscripts use **pure ASCII LaTeX** with only standard TeX Live / arXiv packages (`article`, `geometry`, `times`, `microtype`, `amsmath`, `amssymb`, `amsthm`, `booktabs`, `multirow`, `array`, `enumitem`, `xcolor`, `algorithm`, `algpseudocode`, `tikz`, `pgfplots` with `groupplots`, `natbib`, `hyperref`, `titlesec`) and inline native `\input{figures/*.tex}` vector plots.

To compile a PDF locally (where TeX Live is installed) or on Overleaf:

```bash
# Zip or upload either directory directly to Overleaf / arXiv:
cd papers/04_treecode_decoy_guard && pdflatex main && bibtex main && pdflatex main && pdflatex main
cd papers/06_bol_adapt_div        && pdflatex main && bibtex main && pdflatex main && pdflatex main
```

---

## Attribution & Scope

- Reference arXiv identifiers ([arXiv:2612.18616](https://arxiv.org/abs/2612.18616), [arXiv:2612.18909](https://arxiv.org/abs/2612.18909)) follow the [arXiv API Terms of Use](https://info.arxiv.org/help/api/index.html).
- Both manuscripts include explicit **Limitations** sections documenting that current results come from deterministic CPU NumPy/SciPy simulations and detailing the concrete GPU Triton kernel (`Llama-3.1` / `Qwen2.5`) and real molecular/perturbation dataset validations planned before workshop submission.
