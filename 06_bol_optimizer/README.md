# Lab 06 — `bol-opt`: Bayesian Optimization Layer for Parallel Experimental Design

Pip-installable library, CLI, and novel extensions of **arXiv:2612.18909** (*"Traveling Light: A Bayesian Optimization Layer for Parallel Experimental Design"*).

## Overview

BOL replaces sequential $O(q N n)$ Kriging-Believer GP batch updates with a **decomposable weight-space Bayesian linear layer** that broadcasts only $q$ small weight hypotheses $\tilde{W}_t \in \mathbb{R}^{p \times q}$ to workers (or scores candidate pools in a single BLAS matrix multiply) and merges rankings duplicate-free via round-robin selection.

### Implemented Paper Components (`bol.py`)

1. **Weight-Space Feature Maps (Eqs. 5–8)**
   - **Inverse Stereographic Projection (Eq. 6)**:
     $$P(x) = \left(\frac{2x}{\|x\|^2 + 1}, \; \frac{\|x\|^2 - 1}{\|x\|^2 + 1}\right) \in \mathbb{S}^d$$
   - **Spherical Polynomial Expansion $\Psi_m$ (Eq. 5)**: Exact degree-$m$ monomial basis on $\mathbb{S}^d$ satisfying $\langle \Psi_m(u), \Psi_m(v) \rangle = \sum_{k=0}^m (u^\top v)^k$.
   - **Random Fourier Features (Eq. 7)**: $\phi_{\text{RFF}}(x) = \sqrt{2/D} \cos(\Omega x + b)$ supporting RBF, Matérn-3/2, and Matérn-5/2 spectral densities.
   - **Learnable Domain Prior (Eq. 8)**: $f_{\text{prior}}(x) = A \cdot \pi(x) + B$, jointly inferred in closed form within the Bayesian linear posterior.
2. **Exact Cholesky-Stabilized Bayesian Linear Posterior**
   $$\Sigma_t = \left(\Sigma_0^{-1} + \sigma^{-2} \Phi^\top \Phi\right)^{-1}, \qquad \mu_t = \sigma^{-2} \Sigma_t \Phi^\top y, \qquad L_t L_t^\top = \Sigma_t$$
3. **Decomposable Batch Construction (Algorithm 1, Eqs. 16–19)**
   - Variance inflation schedule $\tau_{t,b}^2 = 1 + c \cdot b$ ($b = 0, \dots, q-1$).
   - Inflated weight hypotheses $\tilde{w}_{t,b} = \mu_t + \tau_{t,b} L_t z_{t,b}$.
   - Per-hypothesis top-$q$ ranking + round-robin duplicate-free merge, with exact sharded equivalence (`select_batch_distributed` == `select_batch_decomposable`).

### Novel Extensions Closing Appendix E Open Gaps

1. **`BOL-Adapt` (Online Misspecification-Adaptive Inflation)**
   - Exact Sherman-Morrison leave-one-out hat-matrix residuals in $O(np)$ without refitting:
     $$h_{ii} = \sigma^{-2} \|\phi_i^\top L_t\|_2^2, \qquad r_{\text{loo}, i} = \frac{y_i - \hat{y}_i}{1 - h_{ii}}$$
   - Sets $c_t = \max\left(0, (\text{mean}(r_{\text{loo}}^2) - \sigma^2)/\sigma^2\right) = \hat{\varepsilon}_t^2 / \sigma^2$ matching Proposition 2 online.
2. **`BOL-Div` (Repulsive / Orthogonalized Weight-Hypothesis Sampling)**
   - Mezzadri Haar-corrected QR orthogonalization + antipodal pairing $(u_k, -u_k)$ + exact $\chi_p$ radial scaling preserving $\mathcal{N}(0, I_p)$ marginals and $O(1)$-round decomposability ($\overline{\cos} = -1/(q-1)$, $\bar{\theta} = 96.0^\circ$).
3. **`BOL-AdaptDiv` (Combined Antithetic LOO-Adaptive + Haar-QR Diversity)**
   - Combines Proposition 2 LOO adaptive $c_t$ with symmetric antithetic pair inflation $\tau_{t,2k}^2 = \tau_{t,2k+1}^2 = 1 + c_t k$, guaranteeing exact zero-drift posterior centering ($\frac{1}{q}\sum_b \tilde{w}_{t,b} = \mu_t$ for even $q$).

## Quickstart: Ask/Tell Python API (`api.py`)

```python
import numpy as np
from api import BOLOptimizer

opt = BOLOptimizer(feature_map="rff", variant="adapt_div", noise_std=0.15, seed=0)
opt.fit(X_init, y_init)

rec = opt.ask(X_candidates, batch_size=8)
print(rec.indices, rec.scores, rec.c_t, rec.diversity)

opt.tell(X_candidates[rec.indices], y_new)
```

## CLI Usage (`cli.py` / `bol-opt`)

```bash
# Install locally (editable)
pip install --no-build-isolation -e /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/06_bol_optimizer

# Recommend top-q batch from CSV/JSON candidate pool + observed points
bol-opt --candidates pool.csv --observed obs.csv --batch-size 8 \
        --feature-map rff --variant adapt_div --format json

# Or run directly without installing
python3 cli.py --candidates pool.json --observed obs.json -q 8 --format csv --output batch.csv
```

## Verified Benchmark Results (`demo.py`)

Both scenarios run end-to-end in **~1.1s** total (Python 3.9.6, pure NumPy/SciPy).

### Scenario A — High-D Multimodal Candidate Pool ($N=4000, d=24, q=16$, RFF $D=256+1$)
| Method | Final Regret | Best $f$ | Batch Diversity ($L_2$) | Speedup vs. GP-BO | Notes |
|---|---:|---:|---:|---:|---|
| Random Search | 1.6571 | 2.8012 | 3.940 | ~130x | Uniform baseline |
| GP-BO (Kriging Believer) | 1.5989 | 2.8594 | 3.110 | 1.0x | Incremental-Cholesky exact GP |
| Vanilla BOL ($c=0.5$) | 1.0313 | 3.4269 | 3.656 | ~3.2x | $\bar{\theta}=90.0^\circ, \overline{\cos}=0.000$ |
| **BOL-Adapt** | 1.3553 | 3.1029 | 4.161 | ~3.6x | $c_t=11.09, \hat{\varepsilon}=0.83$ |
| **BOL-Div** | **0.3428** | **4.1155** | 3.565 | **~3.4x** | $\bar{\theta}=96.0^\circ, \overline{\cos}=-0.067$ |
| **BOL-AdaptDiv** | 1.2798 | 3.1784 | **4.054** | ~3.2x | $c_t=8.52, \hat{\varepsilon}=0.72, \bar{\theta}=96.0^\circ$ (5-seed best: `1.057`) |

### Scenario B — Deliberately Misspecified Non-Stationary Objective ($N=3200, d=16, q=16$, $\Psi_2 \circ P$ + Domain Prior)
| Method | Final Regret | Best $f$ | Batch Diversity ($L_2$) | Speedup vs. GP-BO | Notes |
|---|---:|---:|---:|---:|---|
| Random Search | 0.9037 | 4.0382 | 3.289 | ~106x | Uniform baseline |
| GP-BO (Kriging Believer) | 3.1403 | 1.8016 | 3.715 | 1.0x | Trapped by smooth hill |
| Vanilla BOL ($c=0.1$) | 2.8552 | 2.0867 | 2.070 | ~4.7x | Under-inflated fixed $c$ |
| **BOL-Adapt** | **0.0000** | **4.9419** | 2.778 | ~4.0x | $c_t=11.28, \hat{\varepsilon}=0.72$ |
| **BOL-Div** | 0.0989 | 4.8430 | 2.207 | ~3.9x | $\bar{\theta}=96.0^\circ, \overline{\cos}=-0.067$ |
| **BOL-AdaptDiv** | **0.0000** | **4.9419** | 2.375 | **~4.2x** | $c_t=7.12, \hat{\varepsilon}=0.58, \bar{\theta}=96.0^\circ$ (5/5 seeds `0.000`) |

## Running Tests & Demo

```bash
python3 -m unittest discover -s /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/06_bol_optimizer -v
python3 /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/06_bol_optimizer/demo.py
```

## Files

- `bol.py`: Feature maps (Eqs. 5–8), exact Cholesky-stabilized Bayesian linear posterior, LOO hat-matrix residuals, Algorithm 1 decomposable & distributed batch selection, `VanillaBOL`, `BOLAdapt`, `BOLDiv`, `BOLAdaptDiv`, `KrigingBelieverGPBO`, and `RandomSearchOptimizer`.
- `api.py`: User-facing Ask/Tell API (`BOLOptimizer`, `BatchRecommendation`).
- `cli.py`: `bol-opt` CLI supporting CSV/JSON candidate pools & observations and JSON/CSV batch output.
- `pyproject.toml`: PEP 621 package metadata for `bol-opt` with console script `bol-opt = "cli:main"`.
- `benchmark.py` & `demo.py`: Scenarios A & B benchmarks and JSON-serializable `run_demo() -> dict`.
- `test_lab.py`: 23 `unittest` tests covering equations, brute-force LOO match, distributed exactness, QR+antipodal geometry, antithetic `BOLAdaptDiv`, Ask/Tell convergence, CLI CSV/JSON round-trips, and demo runtime/contract.
