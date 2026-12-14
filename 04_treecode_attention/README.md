# Lab 04 — Treecode Attention (BIRCH-TC)

Reference NumPy/SciPy implementation, **4-bit quantized P2P + cold-leaf offload** extension, and **adversarial decoy-cluster needle** stress test for:

> **Treecode Attention: Multipole Far-Field Approximations for Sub-Linear Long-Context LLM Decoding on GPUs** (BIRCH-TC)  
> arXiv: [2612.18616](https://arxiv.org/abs/2612.18616)

---

## Core Components

### 1. `birch_tc.py` — BIRCH-TC Treecode Attention
- **P2M (BIRCH Metric Leaf Clustering & Spectral Summaries)**:
  - Hierarchical BIRCH CF-tree with incremental `append()` support, radius-threshold absorption, and farthest-pair splitting enforcing strict leaf capacity $n_C \le 64$.
  - Per-leaf spectral summaries via thin SVD of $\frac{1}{\sqrt{n_C}} \Delta K_C$: count $n_C$, key centroid $\mu_C$, mean value $\bar{v}_C$, top-$r$ ($r=4$) orthonormal eigenvectors $U_C \in \mathbb{R}^{d \times r}$ and eigenvalues $\lambda_C \in \mathbb{R}^r$, and projected cross-covariance (Eq. 9):
    $$W_{p2} = \frac{1}{n_C} \Delta V_C^\top (\Delta K_C U_C).$$
- **M2P Monopole (`p=0`, Eq. 5) & Stein-Tilted Rank-$r$ Quadrupole (`p=2`, Eq. 6–10)**:
  - Monopole: $\log Z_C^{(0)} = \log n_C + \tilde{q}^\top \mu_C$, value $\bar{v}_C$.
  - Quadrupole: $c = U_C^\top \tilde{q}$, $\hat{\sigma}^2 = \sum_{j=1}^r \lambda_{C,j} c_j^2$, $\log Z_C^{(2)} = \log n_C + s_\mu + \min(\frac{1}{2}\hat{\sigma}^2, 1.5)$, tilted value $\bar{v}_C + W_{p2} c$.
- **EVT-MAC Zero-Sort Routing with GQA-Group Union (Eq. 13–17)**:
  - $s_{\text{ucb}} = \tilde{q}^\top \mu_C + \min(2.2 \hat{\sigma}, 9.0)$, $Z_{\text{tree}} = \sum_C n_C \exp(s_{\text{ucb}, C})$, zero-sort tier assignment into `P2P`, `p=2`, and `p=0` using:
    $$\tau_{\text{p2p}}(M) = \tau_0 \min\left(1, \left(\frac{M_{\text{ref}}}{M}\right)^{0.75}\right), \qquad \tau_{p2} = 0.25 \cdot \tau_{\text{p2p}}.$$
  - GQA-group union across $G$ query heads shares a single P2P leaf load per KV head.
- **Baselines**: Exact SDPA reference (`exact_sdpa`), Hard-Pruning (`birch_drop`), and Monopole-only (`monopole`).

### 2. `quant_p2p.py` — Novel Extension Closing Section 7's VRAM Gap
Vanilla BIRCH-TC stores full-precision raw K/V alongside P2M spectral summaries in GPU HBM, creating a **>1.0× VRAM overhead** (`1.10×` vs FP32 / `1.20×` vs FP16 in our benchmark) even though decoding touches only a small hot subset of leaves via P2P.

`QuantizedBirchTC` closes this gap by:
1. **4-Bit Asymmetric Per-Leaf Quantized P2P Storage**: Nibble-packs two 4-bit unsigned integers (`[0..15]`) per `uint8` byte with per-leaf FP16 scales and zero-points, decompressing ONLY routed `P2P` leaves on-the-fly while retaining full-precision leaf summaries for EVT-MAC and `p=0`/`p=2`.
2. **Cold-Leaf Offload Memory Estimator**: Tracks per-leaf P2P hit counts across queries, keeping all summaries + only hot leaves' 4-bit K/V blocks in GPU VRAM while offloading cold 4-bit leaves to host CPU RAM (with PCIe fetch latency modeling).

---

## Verified Benchmark Results (`demo.py`)

Run time: **~0.24s** ($N=2048$, $d=64$, $G=4$ GQA heads, $M=81$ leaves).

### (a) Diffuse Long-Context Prose-Like KV
| Method | Rel L2 Error | Cosine Sim | Leaf KL (nats) | P2P Tokens | `p=2` Leaves | `p=0` Leaves |
|---|---:|---:|---:|---:|---:|---:|
| `exact_sdpa` | `0.00000` | `1.00000` | `0.00000` | 100.00% | 0.00% | 0.00% |
| `birch_drop` (Hard Pruning) | `1.41099` | `0.92397` | `13.63207` | 8.43% | 0.00% | 0.00% |
| `monopole` (`P2P + p=0`) | `0.03881` | `0.99942` | `0.00100` | 8.43% | 0.00% | 95.16% |
| `birch_tc` (`P2P + p=2 + p=0`) | **`0.01849`** | **`0.99987`** | **`0.00030`** | 8.43% | 30.56% | 64.61% |
| `birch_tc_4bit_p2p` (Novel) | **`0.01919`** | **`0.99986`** | **`0.00031`** | 8.43% | 30.56% | 64.61% |

- **VRAM Compression (Section 7 Gap Closure)**:
  - Vanilla BIRCH-TC: `1.100×` FP32 / `1.200×` FP16 (`38.4 MB` vs `32.0 MB` FP16 at 128K single KV head).
  - 4-Bit P2P All-Resident (incl. FP16 summaries): **`3.78×`** vs FP32 / **`1.89×`** vs FP16 (`16.9 MB` at 128K).
  - 4-Bit P2P + Cold-Leaf Offload (`44.4%` hot): **`4.79×`** vs FP32 / **`2.39×`** vs FP16 (`13.4 MB` at 128K; `~0.07 µs` per cold leaf fetch @ 32 GB/s PCIe).

### (b) Standard Needle-in-a-Haystack
- Exact needle mass `0.920`, EVT-MAC P2P recall **`100%`** at **`0.05%`** P2P tokens.
- `birch_tc` Rel L2 = **`0.00572`** (`birch_tc_4bit_p2p` = **`0.00580`**, CosSim = `1.00000`) vs `birch_drop` Rel L2 = `0.08685` (Leaf KL `1.625`).

### (c) Planted Decoy-Cluster Needle & Decoupled 1-Float Outlier Guard
- Planting a single needle key inside a tight low-variance decoy leaf ($n_C = 62$) passes BIRCH's radius test via $1/\sqrt{n_C}$ radius dilution, placing the needle at **$z = 7.75\sigma$** inside its leaf (Samuelson bound $\sqrt{n_C - 1} = 7.81\sigma$) — beyond Gaussian EVT-MAC's $\beta = 2.2$.
- Although exact SDPA assigns **`0.667`** probability mass to the needle, vanilla EVT-MAC estimates $\max p_{\text{ucb}} = 0.02225 < \tau_{\text{p2p}} = 0.04626$, missing the leaf (`0/1` hit) and blowing up Rel L2 to **`1.04254`** (`CosSim = 0.323`) via mean dilution.
- **Blanket Samuelson ($\beta = \sqrt{n-1}$) hurts synthetic diffuse prose and still fails on real `Qwen2.5-7B` due to `ucb_cap = 9.0`:** On synthetic prose, it inflates P2P tokens by **+35.1%** (`8.43% -> 11.39%`) and degrades diffuse Rel L2 (`0.01849 -> 0.02240`); on real high-norm `Qwen2.5-7B` caches, Eq. (13)'s hardcoded `ucb_cap = 9.0` causes even blanket Samuelson to miss `0/3` layers on planted decoy and 5th-PC probes.
- **Decoupled Log-Space 1-Float Outlier Guard (`use_outlier_guard=True`):** Storing a single gated radial crest-factor scalar $r_{\max,\text{eff}} = \operatorname{clip}((\kappa - 2.45)/0.5, 0, 1) \cdot r_{\max}$ per leaf (+2 bytes FP16/leaf) and evaluating outlier promotion in log space against uncorrupted $Z_{\text{tree}}^{\text{gauss}}$ (`outlier_ucb_cap = 80.0`) recovers the planted synthetic decoy (`1/1` hit, **71.7× lower Rel L2:** `1.04254 -> 0.01455`, `CosSim = 0.99999`), catches planted 5th-PC needles ($\hat{\sigma}=0$), and incurs **`+0.00%` P2P overhead** on diffuse prose (`0/81` synthetic leaves, `0/895` real `Qwen2.5-7B` natural prose leaves). Note that on real `Qwen2.5-7B` Layer 14 prose, uniform per-leaf 4-bit degrades Rel L2 (`0.0838 -> 0.5619`), motivating per-channel/group-wise 4-bit quantization.

See [`UPSTREAM_NOTE_DECOY_AND_4BIT.md`](UPSTREAM_NOTE_DECOY_AND_4BIT.md) for the lab technical note and [`../runpod/upstream/treecode_ucb_cap_issue.md`](../runpod/upstream/treecode_ucb_cap_issue.md) for the `<400`-word GitLab issue draft targeting `gitlab.inria.fr/bramas/treecode-attention`.

---

## Usage

```bash
# Run full unittest suite (23 tests)
python3 -m unittest discover -s /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/04_treecode_attention -v

# Run all benchmarks and print summary tables
python3 /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/04_treecode_attention/demo.py
```
