# Lab 09 — Jump-Process KL Profiler & Adaptive Effectiveness Scheduler

Exact NumPy/SciPy implementation of the model-agnostic jump-process convergence framework and a novel **`EffectivenessScheduler`** for fixed-NFE ODE/SDE sampling, based on:

> **Not How Much, but Where: A Jump-Process Theory of Probability Redistribution and Convergence in Generative Models**  
> arXiv: [2612.18355](https://arxiv.org/abs/2612.18355)

---

## Core Components

### 1. `jump_theory.py` — Model-Agnostic Jump-Process KL Framework & 4 Generative Path Families

Given **any** marginal density trajectory $p_t(x)$ on a 1D or 2D spatial grid (e.g., a 2D Ramachandran dihedral-angle grid $(\phi, \psi) \in [-\pi, \pi]^2$ for protein conformational ensembles) and target density $p_{\text{data}}(x)$, `profile_trajectory(...)` computes:

- **Temporal score (Eq. 16)** and positive/negative splits (**Eq. 22–23**):
  $$s_t(x) = \frac{\partial}{\partial t}\log p_t(x) = \frac{\dot{p}_t(x)}{p_t(x)}, \qquad s_t^+(x) = \max(s_t(x), 0), \qquad s_t^-(x) = \max(-s_t(x), 0).$$
- **Probability conservation (Eq. 20)** and **activity balance (Eq. 30)**:
  $$\int p_t(x) s_t(x)\,dx = 0, \qquad A^+(t) = \int p_t s_t^+\,dx = \int p_t s_t^-\,dx = A^-(t) = A(t).$$
- **Normalized source & destination jump distributions (Eq. 31–32)**:
  $$\rho_t^-(x) = \frac{p_t(x) s_t^-(x)}{A(t)}, \qquad \rho_t^+(x) = \frac{p_t(x) s_t^+(x)}{A(t)}.$$
- **Log-density discrepancy (Eq. 53)** and **Exact KL Rate Factorization (Eq. 1, §III.5–III.6)**:
  $$g_t(x) = \log\frac{p_t(x)}{p_{\text{data}}(x)}, \qquad G(t) = \mathbb{E}_{\rho_t^-}[g_t] - \mathbb{E}_{\rho_t^+}[g_t], \qquad \frac{d}{dt} D_{\text{KL}}(p_t \| p_{\text{data}}) = -A(t)\,G(t).$$

Includes exact analytical marginal trajectories, time derivatives, and closed-form continuity-preserving velocity/score fields across **4 generative probability path families** on a multimodal **Trp-cage–inspired 2D Ramachandran conformational ensemble** (right-handed $\alpha$-helix, $\beta$-sheet, PPII/turn, left-handed $\alpha_L$-helix, plus smooth thermal coil floor):

1. **DDPM (`DDPMPath`)** — Variance-Preserving cosine (`s=0.008`) and linear-$\beta$ schedules.
2. **Rectified Flow (`RectifiedFlowPath`)** — Linear interpolation $X_t = (1-t)Z + t X_{\text{data}}$.
3. **Difference Transition Matching (`DTMPath`)** — Linear signal with Brownian-bridge stochastic difference variance $b^2(t) = (1-t)^2(1 + c_{\text{bridge}} t)$.
4. **Generator Matching (`GeneratorMatchingPath`)** — Stochastic jump-interpolant mixture combining continuous transport with non-local pure-jump teleportation $(1-\kappa(t))p_0 + \kappa(t)p_{\text{data}}$ (including the pure-jump $\eta=1$ limit that saturates the theoretical Total Variation activity lower bound $\int_0^1 A(t)\,dt = \mathrm{TV}(p_0, p_{\text{data}})$).

### 2. `adaptive_scheduler.py` — Novel Extension: `EffectivenessScheduler`

Uses the model-agnostic convergence power density $W(t) = A(t)\max(G(t), 0)$ to allocate a fixed small NFE step budget ($K = 8, 12, 16$) into the intermediate-to-late convergence window.

Because $D_{\text{KL}}(p_t \| p_{\text{data}}) \sim c(1 - t)^2$ near convergence ($t \to 1$), raw $W(t) = -\frac{d}{dt}D_{\text{KL}} \sim 2c(1-t)$ vanishes linearly at $t=1$, causing naive $W(t)$-equidistribution to take an $O(1/\sqrt{K})$ final step. `EffectivenessScheduler` resolves this cleanly using the **Pinsker-geodesic convergence speed** derived strictly from $W(t)$:
$$R_W(t) = \int_t^1 W(u)\,du, \qquad v_W(t) = \frac{W(t)}{2\sqrt{R_W(t) + \delta}} = -\frac{d}{dt}\sqrt{R_W(t) + \delta},$$
allocating step density $\rho(t) \propto (v_W(t) / \bar{v}_W)^{1/2} + \epsilon_{\text{floor}}$ (Hölder-optimal equidistribution exponent $\gamma = 1/2$, identical transform applied to `Activity-Weighted` $A(t)$ for a fair comparison).

Benchmarks **Uniform** vs **Activity-Weighted ($A(t)$)** vs **Effectiveness-Weighted ($W(t)$)** on actual 2D particle sampling ($N=8{,}000$) using exact Probability Flow ODE (**Euler**, **Heun**) and marginal-preserving **Reverse SDE** (Euler-Maruyama) integrators.

---

## Verified Benchmark Results (`demo.py`)

Run time: **~1.8s** on Python 3.9.6 (`48×48` profiling grid, `36×36` evaluation grid, `101` time steps, `5,000` particles).

### 1. Exact KL Rate Factorization & "Not How Much, but Where" Across All 4 Families

| Family | KL Drop | Total Activity $\int A\,dt$ | Excess Ratio $R = \int A/\mathrm{TV}$ | Mean Effectiveness $\bar{G}$ | $t_{\text{peak}}(W)$ | 80% Power Window | Non-Circular Spline Rel Err |
|---|---:|---:|---:|---:|---:|---:|---:|
| **DDPM (cosine)** | `3.334` | `1.367` | `1.59×` | `2.44` | `0.910` | `[0.49, 0.94]` | `1.68e-03` |
| **DDPM (linear)** | `3.303` | `1.351` | `1.58×` | `2.44` | `0.940` | `[0.65, 0.96]` | `1.10e-02` |
| **Rectified Flow (RF)** | `3.334` | `1.618` | `1.89×` | `2.06` | `0.870` | `[0.54, 0.92]` | `1.70e-03` |
| **DTM** | `3.334` | `1.455` | `1.70×` | `2.29` | `0.910` | `[0.55, 0.94]` | `8.40e-03` |
| **Generator Matching ($\eta=0.50$)** | `3.334` | `1.134` | `1.32×` | `2.94` | `0.850` | `[0.19, 0.87]` | `1.56e-03` |
| **GM Pure-Jump ($\eta=1.00$)** | `3.334` | `0.858` | **`1.00×`** | **`3.89`** | `0.360` | `[0.15, 0.71]` | `1.70e-04` |

- Max probability conservation error (Eq. 20): **`1.19e-15`**
- Max gain/loss activity balance $|A^+(t) - A^-(t)|$ (Eq. 30): **`2.66e-15`**
- Max exact KL rate factorization error $|\frac{d}{dt}D_{\text{KL}} + A(t)G(t)|$ (Eq. 1): **`7.11e-15`**
- **Time-reparameterization invariance**: DDPM cosine and DDPM linear share the same VP geometric path and recover identical mean effectiveness ($\bar{G} = 2.44$) while shifting $t_{\text{peak}}(W)$ from `0.910` to `0.940`.

### 2. `EffectivenessScheduler` Particle Sampling Benchmark ($N = 5{,}000$, MC floor `KL = 0.0624`, `L1 = 0.1573`)

| Path | Solver & Steps | Uniform KL / L1 | Activity $A(t)$ KL / L1 | **Effectiveness $W(t)$ KL / L1** | KL Reduction vs Uniform | NFE Speedup vs Uni $K=16$ |
|---|---|---:|---:|---:|---:|---:|
| **Rectified Flow** | Euler $K=8$ | `0.3471 / 0.5765` | `0.1981 / 0.3977` | **`0.1865 / 0.3965`** | **-46.3%** | `1.33×` ($K=12$) |
| **Rectified Flow** | Heun $K=8$ | `0.1345 / 0.2910` | `0.0880 / 0.2148` | **`0.0800 / 0.2091`** | **-40.5%** | `1.33×` ($K=12$) |
| **Rectified Flow** | SDE $K=8$ | `0.3553 / 0.5793` | `0.2146 / 0.3966` | **`0.1967 / 0.3846`** | **-44.7%** | `1.33×` ($K=12$) |
| **DDPM (cosine)** | Euler $K=8$ | `0.2669 / 0.4734` | `0.1538 / 0.2715` | **`0.1483 / 0.2354`** | **-44.5%** | `1.33×` ($K=12$) |
| **DDPM (cosine)** | Heun $K=8$ | `0.2894 / 0.4830` | `0.1041 / 0.2567` | **`0.0803 / 0.2126`** | **-72.3%** | **`2.00×`** ($K=8$) |
| **DDPM (cosine)** | SDE $K=8$ | `0.2626 / 0.4759` | `0.1507 / 0.2667` | **`0.1342 / 0.2220`** | **-48.9%** | **`2.00×`** ($K=8$) |
| **DDPM (linear)** | Euler $K=8$ | `0.4503 / 0.5538` | `0.1622 / 0.2535` | **`0.1507 / 0.2411`** | **-66.5%** | **`2.00×`** ($K=8$) |
| **DDPM (linear)** | Heun $K=8$ | `0.5190 / 0.6514` | `0.1026 / 0.2510` | **`0.0773 / 0.2060`** | **-85.1%** | **`2.00×`** ($K=8$) |
| **DDPM (linear)** | SDE $K=8$ | `0.4470 / 0.5572` | `0.1721 / 0.2548` | **`0.1653 / 0.2419`** | **-63.0%** | **`2.00×`** ($K=8$) |

- **Win rate across all 27 `(path, solver, K)` configurations**: **27/27** lower KL than Uniform, **21/27** lower KL than Activity-Weighted $A(t)$ (including **9/9** at $K=8$ across all paths & solvers, and **9/9** on Heun across all paths & step budgets!).

---

## Usage

```bash
# Run full unittest suite
python3 -m unittest discover -s /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/09_jump_kl_profiler -v

# Run full profiler + EffectivenessScheduler benchmark (<5s)
python3 /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/09_jump_kl_profiler/demo.py
```
