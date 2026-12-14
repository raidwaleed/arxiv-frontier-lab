# Lab 04 Technical Note: `ucb_cap = 9.0` Clamping, Planted-Outlier Probes, and 4-Bit P2P in `treecode-attention`

**Reference Repository:** `gitlab.inria.fr/bramas/treecode-attention`
**Reference Paper:** [arXiv:2612.18616](https://arxiv.org/abs/2612.18616) — *Treecode Attention: Multipole Far-Field Approximations for Sub-Linear Long-Context LLM Decoding on GPUs* (Bramas & Flint, 2026)
**Concise GitLab Issue Draft (`< 400` words, for sending):** [`../runpod/upstream/treecode_ucb_cap_issue.md`](../runpod/upstream/treecode_ucb_cap_issue.md)
**Full Technical Note (LaTeX):** [`../papers/04_treecode_decoy_guard/main.tex`](../papers/04_treecode_decoy_guard/main.tex)
**Verified Upstream Patch:** [`../runpod/patches/treecode_outlier_guard.patch`](../runpod/patches/treecode_outlier_guard.patch)

---

## Part 1: Upstream `ucb_cap = 9.0` Clamping & Planted-Outlier Probes

### 1.1 Findings on Real `Qwen/Qwen2.5-7B-Instruct` KV Caches (`N = 8192`, RTX 4090)

Archived in [`../runpod/runpod_results/treecode_gpu_results.json`](../runpod/runpod_results/treecode_gpu_results.json) (Layers 7, 14, and 21; `895` real diffuse prose leaves total; plus patched Triton `3.4.0` kernel):

1. **Actionable upstream bug (`ucb_cap = 9.0`):** In `src/birch_treecode.py` (`np.minimum(ucb_beta * sigmas, 9.0)`) and `src/triton_treecode.py` (`tl.minimum(ucb_beta * sigma, 9.0)`), the hardcoded `9.0` cap clamps EVT-MAC routing on real high-norm post-RoPE KV caches where a leaf's centroid-to-outlier logit gap exceeds `9.0` (e.g., `~16` logits on planted decoy leaves, `48–71` logits on planted 5th-PC leaves). On both constructed probes planted into real `Qwen2.5-7B` caches, **both Vanilla (`beta = 2.2`) and blanket Samuelson (`beta = 7.937`) miss on `0/3` layers**.
2. **Important natural-text caveat:** Across all **`895` unmodified natural prose leaves**, the radial crest factor stays below the gate (`crest_max = 1.535, 2.146, 1.650 < 2.45`), so the guard triggers **`0/895` times** (`+0.00%` P2P overhead, identical outputs to Vanilla; patched Triton `3.4.0` Layer 14 matches Vanilla at `0.002747` Rel-L2, `347.43 us` vs `494.80 us`, `0` triggers across `748.2` mean leaves). Vanilla already retrieves the embedded natural passcode on `3/3` layers. Thus the decoy and 5th-PC failures are **constructed adversarial cases**, not failures observed in natural text. Also note that on unmodified Layer 21 prose, Vanilla has `0.6471` Rel-L2 (which the guard leaves unchanged because it does not trigger on smooth leaves).

### 1.2 Decoupled Log-Space 1-Float Crest-Factor Guard (`birch_tc.py` & `treecode_outlier_guard.patch`)

During P2M leaf summary construction, store one extra scalar per leaf (`+2` FP16 bytes/leaf):
$$\kappa_C = \frac{r_{\max, C}}{R_{\text{rms}, C}}, \qquad r_{\max,\text{eff}, C} = \operatorname{clip}\!\left(\frac{\kappa_C - 2.45}{0.5}, \; 0, \; 1\right) \cdot r_{\max, C}.$$

Raising `ucb_cap` directly inside the shared Gaussian denominator $Z_{\text{tree}}$ can starve normal leaves when a single outlier leaf dominates $Z_{\text{tree}}$. Instead, keep Gaussian EVT-MAC ($Z_{\text{tree}}^{\text{gauss}}$) unperturbed and evaluate crest-flagged leaves (`r_max_eff > 0`) in a separate log-space check with a dedicated `outlier_ucb_cap = 80.0`:

```python
# In P2M leaf summary:
sq_dists = np.sum(dK * dK, axis=1)
radius = math.sqrt(max(0.0, float(sq_dists.mean())))
r_max = math.sqrt(max(0.0, float(sq_dists.max()))) if n > 1 else 0.0
crest = (r_max / radius) if radius > 1e-12 else 0.0
r_max_eff = min(1.0, max(0.0, (crest - 2.45) / 0.5)) * r_max

# Decoupled log-space check (never modifies Gaussian Z_tree_gauss):
b_out = np.minimum(alpha_out * q_norm * r_max_eff_all[None, :], outlier_ucb_cap)
log_num_out = np.log(leaf_n[None, :]) + (s_mu + b_out)
out_p2p = (r_max_eff_all[None, :] > 0.0) & ((log_num_out - log_Z_tree_gauss) >= math.log(tau_p2p))
```

### 1.3 Real-KV (`Qwen2.5-7B`, `N = 8192`) & Synthetic (`demo.py`, `N = 2048`) Tables

**Real `Qwen/Qwen2.5-7B-Instruct` (`runpod/runpod_results/treecode_gpu_results.json`):**

| Layer (`Leaves`) | Natural Prose `crest_max` (`0/895` trig.) | Prose Van./Grd Rel-L2 | Prose 4-Bit Rel-L2 | Planted Decoy Van. / Sam. / Grd Rel-L2 (Hit) | Planted 5th-PC Van. / Sam. / Grd Rel-L2 (Hit) | 4-Bit Offload vs FP16 |
|---|---:|---:|---:|---|---|---:|
| Layer 7 (`255`) | `1.535` | `0.0321` | `0.1288` | `0.8569` (`0/1`) / `0.8568` (`0/1`) / `0.0135` (`1/1`) | `1.0173` (`0/1`) / `1.0200` (`0/1`) / `0.0000` (`1/1`) | `4.19x` |
| Layer 14 (`390`) | `2.146` | `0.0838` | `0.5619` | `0.8380` (`0/1`) / `0.8381` (`0/1`) / `0.0093` (`1/1`) | `1.0280` (`0/1`) / `1.0302` (`0/1`) / `0.0000` (`1/1`) | `2.98x` |
| Layer 21 (`250`) | `1.650` | `0.6471` | `0.6703` | `0.9460` (`0/1`) / `0.9458` (`0/1`) / `0.0119` (`1/1`) | `1.0045` (`0/1`) / `1.0050` (`0/1`) / `0.0000` (`1/1`) | `4.24x` |

**Synthetic NumPy Reference (`benchmark_results.json`, `N = 2048, d = 64, G = 4, M = 81`):**

| Workload | Method | Rel L2 Error | Cosine Sim | Leaf KL (nats) | P2P Tokens | `p=2` Leaves | Needle Hit |
|---|---|---:|---:|---:|---:|---:|---:|
| (a) Synthetic Prose | `birch_drop` (Hard Pruning) | `1.41099` | `0.92397` | `13.63207` | `8.43%` | `0.00%` | — |
| (a) Synthetic Prose | `monopole` (`P2P + p=0`) | `0.03881` | `0.99942` | `0.00100` | `8.43%` | `0.00%` | — |
| (a) Synthetic Prose | `birch_tc` (Vanilla `beta=2.2`) | `0.01849` | `0.99987` | `0.00030` | `8.43%` | `30.56%` | — |
| (a) Synthetic Prose | `samuelson_beta` (Blanket `beta=7.35`) | `0.02240` | `0.99982` | `0.00031` | `11.39%` (`+35.1%`) | `12.76%` | — |
| (a) Synthetic Prose | `birch_tc_outlier_guard` | `0.01849` | `0.99987` | `0.00030` | `8.43%` (`+0.00%`) | `30.56%` | — |
| (b) Singleton Needle | `birch_tc` / `birch_tc_outlier_guard` | `0.00572` | `1.00000` | `0.00026` | `0.05%` | `0.32%` | `1/1` |
| (c) Planted Decoy (`z=7.75sigma`) | `birch_tc` (Vanilla `beta=2.2`) | `1.04254` | `0.32326` | `2.49765` | `2.64%` | `4.23%` | `0/1` |
| (c) Planted Decoy (`z=7.75sigma`) | `samuelson_beta` (`beta=7.81`) | `0.01459` | `0.99999` | `0.00211` | `5.66%` | `4.23%` | `1/1` |
| (c) Planted Decoy (`z=7.75sigma`) | `birch_tc_outlier_guard` | `0.01455` (`71.7x` lower) | `0.99999` | `0.00222` | `5.66%` | `2.82%` | `1/1` |

---

## Part 2: Per-Leaf 4-Bit P2P + Cold-Leaf Offload (Synthetic Gains vs. Real-LLM Caveat)

Vanilla BIRCH-TC retains full-precision raw K/V alongside P2M summaries in GPU HBM (`1.200x` FP16 synthetic; `1.15x–1.24x` on `Qwen2.5-7B`). Packing leaf payloads into 4-bit unsigned nibbles (`quant_p2p.py`) and offloading cold leaves projects substantial memory savings:

| Configuration (Synthetic `N=2048, d=64`) | Synthetic Prose Rel L2 | Leaf KL | VRAM vs FP32 | VRAM vs FP16 | 128K Single KV Head |
|---|---:|---:|---:|---:|---:|
| Standard Dense KV Cache | `0.00000` | `0.00000` | `1.00x` | `1.00x` | `32.00 MB` (FP16) |
| Vanilla BIRCH-TC | `0.01849` | `0.00030` | `1.10x` larger | `1.20x` larger | `38.39 MB` |
| 4-Bit P2P (All-Resident) | `0.01919` | `0.00031` | `3.78x` smaller | `1.89x` smaller | `16.92 MB` |
| 4-Bit P2P + Cold Offload (`44.4%` hot) | `0.01919` | `0.00031` | `4.79x` smaller | `2.39x` smaller | `13.36 MB` (`0.067 us` PCIe @ 32 GB/s) |

**Important negative real-LLM finding:** On real `Qwen/Qwen2.5-7B-Instruct` caches (`d = 128`), although projected offload VRAM compresses `2.98x–4.24x` vs FP16, heavy-tailed Layer 14 channel outliers stretch leaf-wide 4-bit ranges and degrade natural diffuse Rel-L2 from **`0.0838` to `0.5619`** (CosSim `0.9966 -> 0.8685`). Uniform per-leaf 4-bit is therefore **not adequate on real LLMs** without per-channel/group-wise or sink-aware quantization (as in KIVI / KVQuant).

---

## Reproducibility

```bash
python3 -m unittest discover -s /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/04_treecode_attention -v
python3 /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/04_treecode_attention/demo.py
```
