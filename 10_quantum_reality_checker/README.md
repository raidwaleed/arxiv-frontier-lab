# Lab 10 — Quantum Speedup Reality-Checker (`quantum-audit`)

Clean PyPI-ready implementation of **arXiv:2612.18831** (*"A Size–precision Admissibility Criterion for Quantum Advantage in Quantum Linear Solvers"*), paired with a preloaded 5-benchmark paper audit catalog, CLI, and standalone zero-dependency dark-mode HTML/JS Web Calculator.

## Two-Stage Admissibility Criterion

1. **Readout Lower Bounds (Eq. 7)** with effective output dimension $D_{\mathrm{eff}} \le D$ and deliverable branch rule (`functional` $\to g_R = 0$, `full_vector` $\to g_R = 1$):
   $$R_{\mathrm{samp}} = \frac{D_{\mathrm{eff}}}{p_{\mathrm{succ}} \, f \, \varepsilon^2}, \qquad R_{\mathrm{coh}} = \frac{\sqrt{D \cdot D_{\mathrm{eff}} / (p_{\mathrm{succ}} \, f)}}{\varepsilon}$$

2. **Stage 1 — Exponent Gate (Eq. 8)**:
   $$g_R + g_\kappa + g_G < g_{\mathrm{cl}}$$
   - Enforces $g_G \ge 0.5$ for explicit circuit data loading without QRAM (`data_loading="circuit_no_qram"`), while allowing $g_G = 0$ for closed-form arithmetic stencils (`data_loading="arithmetic_stencil"`).
   - Classifies `PASS`, `MARGINAL` ($0 < \Delta g \le 0.15$), or `FAIL_ASYMPTOTIC` ($\Delta g \le 0$), and explicitly refutes `"exponential"` speedup claims whenever $g_Q = g_R + g_\kappa + g_G > 0$.

3. **Stage 2 — Constant-Factor Test & Break-Even Price (Eq. 9)**:
   $$n^*(\varepsilon) \sim \varepsilon^{-\frac{p}{g_{\mathrm{cl}} - g_R - g_\kappa - g_G}}, \qquad r^* = \frac{C_{\mathrm{cl}}(n)}{G_{\mathrm{tot}}(n)}$$
   Evaluated against the paper's three hardware reference bands:
   - `r_ideal = 1.0` — error-correction-free floor ($r^* < 1 \implies$ `IMPOSSIBLE` at any hardware price)
   - `r_work = 1.4e8` — physical qubit-cycles per logical Toffoli
   - `r_time = 3.4e13` — exascale classical ops per logical Toffoli

## Preloaded 5-Benchmark Paper Catalog

| # | Benchmark | $g_{\mathrm{cl}}$ | $g_Q$ | $\Delta g$ | $r^*$ | Verdict |
|---|---|---:|---:|---:|---:|---|
| 1 | AC Power Flow (9,241 buses, Carleman lift) | 1.10 | 2.00 | -0.90 | `2.00e-06` | `FAIL_ASYMPTOTIC` |
| 2 | 1D Elastic Waves (claimed exponential) | 2.00 | 2.50 | -0.50 | `2.00e-04` | `FAIL` |
| 3 | Coupled Classical Oscillators | 1.00 | 0.00 | +1.00 | `3.69e+14` | `PASS` |
| 4 | 3D Poisson Functional (linear elements, closed-form source) | 1.00 | 0.00 | +1.00 | `1.00e+14` | `PASS` |
| 5 | Nitrogenase FeMoco (76-orbital, `9.99e8` Toffolis) | 7.00 | 2.50 | +4.50 | `1.00e+10` | `PRICE_DECIDED` |

- **FeMoco 76 → 404 Orbital Scaling Sensitivity**: Anchored at $9.99 \times 10^8$ Toffolis ($r^* \approx 1.00 \times 10^{10}$), scaling to 404 orbitals requires classical cost scaling $g_{\mathrm{cl}} > 7.37$ (at $g_Q = 2.5$) to $g_{\mathrm{cl}} > 7.87$ (at $g_Q = 3.0$) — i.e., **$> N^7$ to $N^8$** — to clear exascale wall-clock break-even $r_{\mathrm{time}} = 3.4 \times 10^{13}$.

## Quickstart

### CLI (`quantum-audit`)

```bash
# Audit all 5 paper benchmarks
python3 cli.py --catalog

# Audit a custom claim from inline JSON or a JSON file
python3 cli.py --claim-json '{"name":"My QLS Paper","g_cl":2.0,"g_kappa":0.5,"g_G":0.5,"deliverable":"functional","eps":1e-3,"C_cl":1e20,"G_tot":1e10}'

# Export standalone dark-mode interactive Web Calculator
python3 cli.py --export-html web_calculator.html

# Inspect Nitrogenase FeMoco 76 -> 404 orbital scaling
python3 cli.py --femoco-scaling
```

### Python API

```python
from quantum_audit import audit_custom_claim, run_catalog_audit

catalog = run_catalog_audit()
report = audit_custom_claim(
    g_cl=3.0, g_kappa=0.5, g_G=0.5,
    deliverable="functional", D=1, D_eff=1,
    p_succ=0.5, f=0.5, eps=1e-3,
    C_cl=1e20, G_tot=1e9,
    data_loading="circuit_no_qram",
)
print(report["verdict"], report["audit"]["stage2"]["r_star"])
```

### Interactive Web Calculator

Open `web_calculator.html` directly in any browser (100% offline, zero external dependencies). It features live sliders for exponents, accuracy $\varepsilon$, deliverable type, preset buttons for all 5 benchmarks, a live Stage 1 admissibility plane, and a Stage 2 $r^*$ logarithmic band gauge.

## Package & Verification

```bash
python3 demo.py
python3 -m unittest discover -s . -v
uv build --offline
```
