**Title:** Hardcoded `ucb_cap = 9.0` clamps EVT-MAC routing on high-norm LLM KV caches

Hi Berenger and Clement,

Thank you for releasing `treecode-attention` (arXiv:2612.18616). While evaluating `BIRCH-TC` on `Qwen/Qwen2.5-7B-Instruct` post-RoPE KV caches, I noticed a clamping issue from the hardcoded `9.0` logit cap in EVT-MAC:

- `src/birch_treecode.py`: `ucb_boost = np.minimum(ucb_beta * sigmas, 9.0)`
- `src/triton_treecode.py`: `b_val = tl.minimum(ucb_beta * sigma, 9.0)` (`_route_leaves_kernel` and `_compact_parallel_kernel`)

### Minimal reproduction
- **Setup:** `Qwen/Qwen2.5-7B-Instruct` (`bfloat16`), `seq_len = 8192`, `H_kv = 4`, `G = 7`, `head_dim = 128`, Layers 7 (`255` leaves), 14 (`390` leaves), and 21 (`250` leaves) on an RTX 4090.
- **Natural prose:** Across all `895` natural prose leaves plus an embedded passcode, Vanilla `BIRCH-TC` hit the passcode on `3/3` layers (no natural-text failure observed).
- **Constructed adversarial probes planted into those real KV caches:**
  1. *Planted decoy leaf* (`n = 62`, `z = 7.81` sigma; ~16-logit gap: Layer 7 `s_mu = -7.915` vs `s_needle = 8.086`, Layer 14 `-7.870` vs `8.143`, Layer 21 `-7.723` vs `8.290`): both Vanilla (`beta = 2.2`) and blanket Samuelson (`beta = 7.937`) miss on `0/3` layers (`Rel-L2`: `0.8569 / 0.8380 / 0.9460` vs `0.8568 / 0.8381 / 0.9458`) because `min(beta * sigma, 9.0)` caps the boost at `+9.0`.
  2. *Planted 5th-PC orthogonal needle* (`n = 62`, rank-4 `sigma_hat = 0.0`, e.g. Layer 14 `s_mu = -27.816` vs `s_needle = 43.376`): both miss on `0/3` layers (`Rel-L2`: `1.0173 / 1.0280 / 1.0045`).

### Suggested fix
1. Expose `ucb_cap` as a parameter instead of hardcoding `9.0`.
2. Raising `ucb_cap` inside `Z_tree_err` can starve normal leaves if one leaf dominates the denominator. Keeping `Z_tree_err` unchanged and running a separate log-space P2P check (`outlier_ucb_cap = 80.0`) only on leaves with radial crest factor `r_max / R_rms > 2.45` (`+1` float/leaf) avoids starvation.

In our run, this guard fired `0/895` times on natural prose (`crest_max = 1.535–2.146`, `+0.00%` P2P overhead; patched Triton Layer 14 matched vanilla at `0.002747` Rel-L2, `347.43 us` vs `494.80 us`), while hitting `3/3` planted decoy (`0.0135 / 0.0093 / 0.0119` Rel-L2) and `3/3` planted 5th-PC (`0.0000` Rel-L2) leaves. Happy to share the 3-file patch and script if useful.

Best,
Raidh Shaaz Waleed
