# arXiv Frontier Lab

Ten self-contained, Python 3.9+ reference implementations, stress tests, five installable packages, live harnesses, an interactive web calculator, upstream bug-report/note drafts, **three LaTeX technical notes**, and a **RunPod RTX 4090 real-GPU evaluation kit** built from December 2026 arXiv papers.

All 10 labs, `papers/`, and `runpod/` (`--dry-run` / patch checks) run locally with **zero GPU / PyTorch / scikit-learn / matplotlib dependencies** (`numpy`, `scipy`, `cryptography`, `Pillow`, and Python stdlib only) and are tested on Python 3.9, 3.11, and 3.12 in CI. Archived RTX 4090 JSON outputs (`Qwen/Qwen2.5-7B-Instruct` + Triton 3.4.0, `Qwen/Qwen2.5-VL-3B-Instruct`, and MoleculeNet ESOL / UCI Concrete / NASA Airfoil) live in [`runpod/runpod_results/`](./runpod/runpod_results/).

> **Scope and caveats.** These are research reference implementations and engineering technical notes, not production software or submission-ready conference papers.
> - **Local lab benchmarks (`01_`–`10_`) use simulators and synthetic benchmarks** running standalone in NumPy/SciPy without GPUs. Real-model and real-dataset measurements for Labs 03, 04, and 06 are archived in [`runpod/runpod_results/`](./runpod/runpod_results/) and documented in [`papers/`](./papers/).
> - **Honest scope of the three real-data evaluations:** (1) Lab 03 evaluates `n=30` self-generated geometric VQA items on one 3B model and measures an expected consequence of causal masking rather than a standard benchmark; (2) Lab 04's decoy and 5th-PC failures are constructed adversarial probes planted into real KV caches (natural prose triggered the guard `0/895` times), while the actionable finding is the upstream `ucb_cap = 9.0` clamp bug; (3) on Lab 06's real tabular pools (`N <= 1503`), standard GP-BO beats or ties every BOL variant in roughly half the wall time, Airfoil is saturated, and uncapped online LOO scaling (`BOL-Adapt`) degrades ESOL regret ~`15x` unless tightly capped.
> - **"Proof" in this repository means a standard mathematical derivation or symbolic check** (often a straightforward consequence of causal masking or textbook linear-algebra identities), not a machine-checked proof.
> - **Do not use `05_pqp2p_vpn` to protect real traffic.** Its ML-KEM-768 is a hand-written NumPy implementation that has not been audited or checked against side channels. Use an audited library for anything real.

---

## Real-GPU & Real-Dataset Measurements (NVIDIA GeForce RTX 4090)

Archived from a RunPod `NVIDIA GeForce RTX 4090` (`24 GB`, PyTorch `2.8.0+cu128`, CUDA `12.8`, Triton `3.4.0`; raw outputs in [`runpod/runpod_results/`](./runpod/runpod_results/) and [`patch_verify.log`](./runpod/runpod_results/patch_verify.log)):

### 1. `Qwen/Qwen2.5-7B-Instruct` (`seq_len=8192`) + Patched Triton 3.4.0 ([`treecode_gpu_results.json`](./runpod/runpod_results/treecode_gpu_results.json), [Note 04](./papers/04_treecode_decoy_guard/main.tex))
| Regime (Layers 7, 14, 21; `895` natural leaves) | Vanilla `BIRCH-TC` | Blanket Samuelson (`beta=7.94`) | Decoupled 1-Float Guard (`C_out=80`) | Takeaway |
|---|---:|---:|---:|---|
| Unmodified Natural Prose (`895` leaves) | Mean Rel-L2 `0.2543` (`L7 0.0321 / L14 0.0838 / L21 0.6471`) | Inflates P2P (`L21 0.0372`) | Mean Rel-L2 `0.2543` (`+0.00%` P2P, `0/895` triggers) | `crest_max = 1.535–2.146 < 2.45`; zero cost on natural prose (also does not improve L21 diffuse error). Natural embedded passcode hit `3/3` layers by Vanilla already. |
| Patched Triton 3.4.0 (`748.2` mean GPU leaves, L14) | `494.80 us`, Rel-L2 `0.002747` | — | `347.43 us`, Rel-L2 `0.002747` (`0` triggers) | Patch applies & matches vanilla on L14; dense SDPA is still `38.37 us` at 8K tokens. |
| **Planted** Decoy Leaf (`n=62, z=7.81sigma`) | `0/3` layers (`Rel-L2 0.838–0.946`) | `0/3` layers (clamped by `ucb_cap=9.0`) | `3/3` layers (`Rel-L2 0.0093–0.0135`, `0.751%` P2P) | **Actionable upstream bug:** Eq. (13)'s hardcoded `ucb_cap=9.0` clamps high-norm real LLM logit gaps (`~16` logits). |
| **Planted** 5th-PC Needle (`rank4_sigma_hat=0.0`) | `0/3` layers (`Rel-L2 1.004–1.028`) | `0/3` layers | `3/3` layers (`Rel-L2 0.0000`) | Constructed adversarial probe; uniform per-leaf 4-bit gives `2.98x–4.24x` projected offload VRAM compression but degrades L14 diffuse Rel-L2 (`0.0838 -> 0.5619`). |

### 2. `Qwen/Qwen2.5-VL-3B-Instruct` (`n=30` self-generated scenes) ([`vlm_question_first_results.json`](./runpod/runpod_results/vlm_question_first_results.json), [Note 03](./papers/03_question_first_vlm/main.tex))
| Prompt Order (`Qwen2.5-VL-3B-Instruct`, `n=30` self-gen.) | Mid-Depth `V->Q` Attn | Full KV Acc | Static Evict Acc (`75.21%` KV save) | Static `Delta H` | `QuestionFirstGuard` Acc | `Adaptive` (Uncalibrated) Acc |
|---|---:|---:|---:|---:|---:|---:|
| **Image-First (`[I, Q, G]`)** | `0.0860` | `96.67%` (`29/30`) | `90.00%` (`27/30`) | `-14.93%` | `90.00%` (`0/30` flagged, `75.21%` save) | `90.00%` (`30/30` false-triggered, `0%` save) |
| **Question-First (`[Q, I, G]`)** | `0.0000` | `66.67%` (`20/30`) | `30.00%` (`9/30`, `-36.67 pts`) | `+32.60%` | `66.67%` (`30/30` flagged) | `60.00%` (`26/30` rehydrated) |

*Caveat:* The `30` items are self-generated geometric scenes (not A-OKVQA/MMStar), and the eviction drop is an expected consequence of causal masking (`V->Q = 0`).

### 3. Real Public Tabular Datasets — 10-Seed BOL Evaluation ([`bol_real_results.json`](./runpod/runpod_results/bol_real_results.json), [Note 06](./papers/06_bol_adapt_div/main.tex))
| Dataset (`10` Seeds, `q=8`, Simple Regret ↓) | Random Search | **GP-BO (KB)** | Vanilla BOL | `BOL-Adapt` (`c_max=12`) | `BOL-Div` | `BOL-AdaptDiv` (`c_max=12`) | `BOL-AdaptDiv` (`c_max=2.0`) |
|---|---:|---:|---:|---:|---:|---:|---:|
| **MoleculeNet ESOL** (`N=1128, d=18`) | `0.3057` | **`0.0010`** (`0.23s`) | `0.0115` | `0.1770` (~`15x` worse) | `0.0138` | `0.0792` | `0.0253` (`3.1x` below uncapped) |
| **UCI Concrete** (`N=1030, d=8`) | `0.2651` | **`0.0000`** (`0.24s`) | `0.0051` | `0.0195` | **`0.0000`** | `0.0051` | `0.0051` |
| **NASA Airfoil** (`N=1503, d=5`, saturated) | `0.6151` | `0.0000` (`0.24s`) | `0.0000` | `0.0000` | `0.0000` | `0.0000` | `0.0000` |

*Key real-data takeaway:* Standard GP-BO beats every BOL variant on ESOL, ties on Concrete and Airfoil, and runs ~`2x` faster at `N <= 1503` (`0.23–0.24s` vs `0.40–0.54s`). Airfoil is saturated (`0.0000` for all non-random methods), and uncapped online LOO inflation (`BOL-Adapt`) severely over-explores on noisy real targets unless capped (`c_max <= 2.0`).

---

## 10-Paper Lab Matrix & Local Synthetic Benchmarks

| Suite | arXiv Paper | Core Algorithm Implemented | Extension / Stress-Test Focus | Verified Local Metrics (`benchmark_results.json`) | Tests |
|---|---|---|---|---|---|
| [`01_receipts_ledger`](./01_receipts_ledger/) | [arXiv:2612.18963](https://arxiv.org/abs/2612.18963) — *Keep the Receipts* | Doyle (1979) TMS belief ledger (Eq. 1), `Assert`/`Reinstate` (Theorem 2), single-pass `O(V+E)` topological `Relabel` (Alg. 1), zero-dep JSON-RPC 2.0 / MCP router (6 tools) | §6 extensions: `derive()` relational rules (`recompute`/`retract`) with provenance receipts; key-level Cycle Guard preventing odd-cycle oscillation; history `compact()`; persistent JSON/SQLite MCP storage | Naive sweep oscillates (`converged=False`) vs Cycle Guard (`blocked=True`, `converged=True`); `compact()` prunes `27/41` nodes (`65.85%`) with post-compaction revert | 27/27 |
| [`02_scar_rl_auditor`](./02_scar_rl_auditor/) | [arXiv:2612.18954](https://arxiv.org/abs/2612.18954) — *The Scar of RL (SCAR)* | All 15 SCAR signatures across 4 axes (`S`, `C`, `A`, `R`), Myers bit-parallel edit distance, label-free `SCAR-Cal` (consensus + Otsu precision weighting), black-box mode (`C+A`), JSONL CLI | §8.3 paraphrase/rewrite probe via **Axis G** (`structural_axis.py`): symbolic operation skeleton canonicalization (`NUM_0..`, `VAR_0..`, operators/equations); live OpenAI/vLLM/Ollama endpoint auditor with `blackbox+g` fallback | Synthetic verbatim AUC `1.0000`; synthetic cover-story rewrite drops SCAR to `0.5750` (BB `0.5756`) → `SCAR+G` `0.7994` (`+0.2244`), `BB+G` `0.8600` (`+0.2844`), Axis-G-only `0.9844` | 26/26 |
| [`03_visual_kv_evictor`](./03_visual_kv_evictor/) | [arXiv:2612.18988](https://arxiv.org/abs/2612.18988) — *Looking Without Seeing* | 6-layer causal VLM toy simulator in NumPy, post-prefill image-KV evictor, Blind-Survival confidence scorer, zero-torch duck-typed HuggingFace `DynamicCache` adapter (Qwen2.5-VL, InternVL3, LLaVA) | Onset-Locked Entropy Controller + `QuestionFirstGuard` prefill layout check; real `Qwen2.5-VL-3B` `n=30` measurement ([Note 03](./papers/03_question_first_vlm/main.tex)) | Toy simulator: Option QA Static Evict `20/20` (`68.6%` KV save); Caption Static drops (`12.0%` recall, `60.0%` halluc) → Adaptive `100.0% / 0.0%` (`39.3%` KV save); Q-First Static `25.0%` → Adaptive `100.0%` | 19/19 |
| [`04_treecode_attention`](./04_treecode_attention/) | [arXiv:2612.18616](https://arxiv.org/abs/2612.18616) — *Treecode Attention (BIRCH-TC)* | BIRCH CF-tree clustering, P2M thin-SVD spectral summaries + `W_p2` (Eq. 9), M2P monopole (`p=0`) & Stein-tilted rank-4 quadrupole (`p=2`, Eq. 6–10), EVT-MAC zero-sort GQA-union routing (Eq. 13–17) | 4-bit asymmetric per-leaf nibble-packed P2P + cold-leaf offload; planted decoy/5th-PC probes & Decoupled 1-Float Outlier Guard ([Note 04](./papers/04_treecode_decoy_guard/main.tex), RTX 4090 `Qwen2.5-7B` + Triton) | Synthetic diffuse prose (`8.43%` P2P): `birch_drop` RelL2 `1.41099` vs `BIRCH-TC` `0.01849` vs 4-bit `0.01919` (`2.39x` FP16 projected); planted decoy `0/1 -> 1/1` (`RelL2 1.043 -> 0.0146`, `71.7x` lower) | 23/23 |
| [`05_pqp2p_vpn`](./05_pqp2p_vpn/) | [arXiv:2612.18453](https://arxiv.org/abs/2612.18453) — *PQP2P* | `<=558B` X25519+HKDF+ChaCha20Poly1305 pairing bundle, 20-bit Commit–Reveal SAS, pure-NumPy FIPS 203 **ML-KEM-768** (`1184B pk`, `1088B ct`, `32B ss`, unaudited) + dual-PRF PQ-PSK pump | §7.2 `AdaptiveTtlProber` for 5–6 hop NAT paths; ProVerif model `pqp2p.pv` + symbolic Dolev-Yao/CRQC checker + live 3-epoch UDP loopback harness | Bundles `158B` IPv4 / `170B` IPv6 (`<=558B`); simulated §7.2 sweep (`hops 4..12`): Fixed `TTL=7` `55.6%` → `AdaptiveTtlProber` `9/9`; symbolic audit `5/5 PASS`; UDP loopback `3` epochs / `11,844B` / `22` dgrams | 19/19 |
| [`06_bol_optimizer`](./06_bol_optimizer/) | [arXiv:2612.18909](https://arxiv.org/abs/2612.18909) — *Traveling Light (BOL)* | Inverse stereographic polynomial (`Psi_m o P`, Eq. 5–6), RFF (Eq. 7), learnable affine prior (Eq. 8), Cholesky-stabilized Bayesian linear posterior, Algorithm 1 sharded batching | Textbook integrations: `BOL-Adapt` (Sherman–Morrison LOO), `BOL-Div` (Mezzadri Haar-QR + antithetic pairing), `BOL-AdaptDiv` + real ESOL/Concrete/Airfoil evaluation ([Note 06](./papers/06_bol_adapt_div/main.tex)) | Synthetic High-D (`N=4000, d=24, q=16`): GP-BO `1.5989` → Vanilla `1.0313` → `BOL-Div` `0.3428` (`~3.6x` faster); Misspecified (`N=3200, d=16`): Vanilla `2.8552` → `BOL-AdaptDiv` `0.0000` (see real-data caveats above) | 24/24 |
| [`07_schetech_pcb`](./07_schetech_pcb/) | [arXiv:2612.19037](https://arxiv.org/abs/2612.19037) — *SCHetch* | §3.3 Construction API (mm coords), 12-symbol PCB library + equivalence registry, KiCad `.kicad_sch` S-expr exporter, PIL PNG renderer, 5-class ERC, 4 §4.1 metrics (`SA`, `VC`, `SV`, `NA`) | Pure `PIL`+`numpy`+`scipy.ndimage` CV Manhattan Wire & Junction-Dot vs 4-Way Crossing Tracer + speculative-rollback Closed-Loop ERC Repair | 4 synthetic PCB circuits (5 T-junctions & 4 crossings): Open-Loop VLM `VC=0.00, NA_J=0.5071` → CV+ERC `SA=1.000, VC=1.000, SV=0.000, NA_J=1.0000`, `4/4` valid `.kicad_sch` | 14/14 |
| [`08_tame_mcp_guard`](./08_tame_mcp_guard/) | [arXiv:2612.18321](https://arxiv.org/abs/2612.18321) — *TAME* | Agent Contract Ontology (ACO), Ed25519 signed contracts/manifests & single-use quorum overrides (§11.4 fixes), EU PII taint tracking, hierarchical budget conservation, SHA-256 hash-chained `AuditLog` | Exhaustive BFS Chaos Model Checker reproducing Table 19 6-mutant fault injection + live JSON-RPC 2.0 `TameMCPProxy` (`-32003` policy blocks) packaged as `tame-mcp-guard` | GovBench `12/12` legit pass, `12/12` attacks blocked; Table 19 6-mutant detection: Honest `0/6`, Hand-Written `2/6`, Chaos BFS `6/6` (`52` states / `780` transitions) | 21/21 |
| [`09_jump_kl_profiler`](./09_jump_kl_profiler/) | [arXiv:2612.18355](https://arxiv.org/abs/2612.18355) — *Not How Much, but Where* | Model-agnostic 1D/2D jump-process profiler (`s_t`, `s_t^+-`, `A(t)`, `rho_t^+-`, `g_t`, `G(t)`), `d/dt D_KL = -A(t)G(t)` (Eq. 1) across 4 families (DDPM, RF, DTM, GM) on 2D Trp-cage Ramachandran grid | `EffectivenessScheduler` allocating fixed low-NFE budgets (`K=8,12,16`) via convergence power `W(t) = A(t)*max(G(t),0)` on particle Euler/Heun ODE & Reverse SDE | Eq. 20 conservation err `1.19e-15`, Eq. 1 `|dKL/dt+AG|` `7.11e-15`, GM saturates `0.9999x TV`; `EffectivenessScheduler` KL wins `27/27` vs Uniform, `21/27` vs Activity `A(t)` (up to `-85.1%` KL) | 20/20 |
| [`10_quantum_reality_checker`](./10_quantum_reality_checker/) | [arXiv:2612.18831](https://arxiv.org/abs/2612.18831) — *Quantum Linear Solvers Criterion* | Two-Stage Admissibility Criterion: Eq. (7) readout floors, Stage 1 Eq. (8) exponent gate (non-QRAM `g_G >= 0.5`), Stage 2 Eq. (9) crossover & break-even price `r*` vs `r_ideal=1`, `r_work=1.4e8`, `r_time=3.4e13` | Preloaded 5-paper benchmark audit catalog + custom claim auditor CLI (`quantum-audit`) + standalone zero-CDN dark-mode interactive Web Calculator (`web_calculator.html`) | `5/5` paper verdicts matched (AC Power Flow `FAIL_ASYMPTOTIC`, 1D Elastic `FAIL`, Oscillators `PASS`, 3D Poisson `PASS`, FeMoco 76-orb `PRICE_DECIDED` `r*=1.00e10`); zero-dep `55.2 KB` HTML calculator | 22/22 |
| [`papers/`](./papers/) | **3 Technical Notes** (*Labs 03, 04, 06*) | Three pure-ASCII LaTeX technical notes (`main.tex` + `references.bib`) + programmatic vector SVG, PGFPlots `.tex`, and PIL PNG generator (`generate_figures.py`) | Automated verifier (`test_papers.py`) cross-checking table cells, BibTeX keys, PGFPlots coordinates, author/disclosure/reproducibility rules, and version consistency against committed JSONs | `22` generated artifacts (`7` SVGs, `7` PGFPlots `.tex`, `7` PNGs, `supplemental_metrics.json`); all citations verified against arXiv / Crossref / PMLR | 20/20 |
| [`runpod/`](./runpod/) | **Real-GPU Kit & Upstream Drafts** (*Labs 03, 04, 06*) | RunPod RTX 4090 / A100 scripts (`Qwen2.5-7B`, `Qwen2.5-VL-3B/7B`, ESOL/Concrete/Airfoil), zero-dep REST v2 `launch_runpod_api.py`, `run_all_on_runpod.sh`, archived RTX 4090 results | Two `git apply --check`-verified unified patches (`treecode-attention`, `looking-without-seeing`) + two unsubmitted upstream drafts in [`runpod/upstream/`](./runpod/upstream/) | `--dry-run` verified across all 4 CLI scripts; `bash -n` exit 0; upstream draft hygiene & `< 400`-word issue check | 14/14 |

---

## Five Installable Packages (Clean Namespaces, SPDX `MIT`)

### Published on PyPI (Repo Version `0.2.1`; PyPI Currently Serves `0.2.0`)
> **Version note:** All three packages below are bumped to **`0.2.1`** in this repository (`pyproject.toml`, `__version__`, and CLI `--version`), while **PyPI still serves `0.2.0`** until the repository owner publishes `0.2.1`. To publish without long-lived API tokens, register [`.github/workflows/publish-pypi.yml`](./.github/workflows/publish-pypi.yml) as a PyPI Trusted Publisher (`raidwaleed/arxiv-frontier-lab`, workflow `publish-pypi.yml`, environment `pypi`) and run the manual `workflow_dispatch` action (`dry-run`, `testpypi`, or `pypi`).

- **[`receipts-ledger-mcp`](https://pypi.org/project/receipts-ledger-mcp/)** — repo `0.2.1` / PyPI `0.2.0` (`pip install receipts-ledger-mcp` | import `receipts_mcp` | CLI `receipts-mcp`) — Zero-dep MCP JSON-RPC 2.0 server with persistent atomic JSON & SQLite `--storage <path>` backend ([`01_receipts_ledger/pyproject.toml`](./01_receipts_ledger/pyproject.toml), [`mcp_config.example.json`](./01_receipts_ledger/mcp_config.example.json)).
- **[`scar-audit`](https://pypi.org/project/scar-audit/)** — repo `0.2.1` / PyPI `0.2.0` (`pip install scar-audit` | import `scar_audit` | CLI `scar-audit`) — Zero-new-dep live OpenAI / vLLM / Ollama `/v1/chat/completions` RL contamination auditor with automatic `blackbox+g` degradation ([`02_scar_rl_auditor/pyproject.toml`](./02_scar_rl_auditor/pyproject.toml), [`live_auditor.py`](./02_scar_rl_auditor/live_auditor.py)).
- **[`bol-opt`](https://pypi.org/project/bol-opt/)** — repo `0.2.1` / PyPI `0.2.0` (`pip install bol-opt` | import `bol_opt` | CLI `bol-opt`) — Ask/Tell `BOLOptimizer` (`vanilla` / `adapt` / `div` / `adapt_div`) + CSV/JSON batch recommendation CLI ([`06_bol_optimizer/pyproject.toml`](./06_bol_optimizer/pyproject.toml)).

```bash
# Install published 0.2.0 from PyPI (or use `pip install -e ./<lab_dir>` for local 0.2.1)
pip install receipts-ledger-mcp scar-audit bol-opt
```

### Local Wheel-Verified Packages (Not Uploaded to PyPI)
- **`tame-mcp-guard==0.1.0`** (`pip install -e ./08_tame_mcp_guard` | import `tame_mcp_guard` | CLI `tame-mcp-guard`) — Ed25519 contract-enforcing MCP governance proxy + exhaustive BFS Chaos Model Checker ([`08_tame_mcp_guard/pyproject.toml`](./08_tame_mcp_guard/pyproject.toml), [`mcp_config.example.json`](./08_tame_mcp_guard/mcp_config.example.json)).
- **`quantum-audit==0.1.0`** (`pip install -e ./10_quantum_reality_checker` | import `quantum_audit` | CLI `quantum-audit`) — Two-Stage Quantum Linear Solver admissibility auditor CLI & HTML calculator generator ([`10_quantum_reality_checker/pyproject.toml`](./10_quantum_reality_checker/pyproject.toml)).

---

## Technical Notes, Upstream Drafts, Web Calculator & Harnesses

- **Three LaTeX Technical Notes** ([`papers/README.md`](./papers/README.md)):
  1. [`papers/03_question_first_vlm/main.tex`](./papers/03_question_first_vlm/main.tex) — *Measuring Question-First Degradation Under Post-Prefill Visual KV Eviction on Qwen2.5-VL-3B*.
  2. [`papers/04_treecode_decoy_guard/main.tex`](./papers/04_treecode_decoy_guard/main.tex) — *Clamping and Planted-Outlier Failure Modes in Multipole Treecode Attention: A Real-KV Study of BIRCH-TC on Qwen2.5-7B*.
  3. [`papers/06_bol_adapt_div/main.tex`](./papers/06_bol_adapt_div/main.tex) — *Technical Note: On LOO Variance Calibration and Antithetic Sampling in the Bayesian Optimization Layer*.
  - Regenerate all 22 vector SVG / PGFPlots `.tex` / PIL PNG / metric artifacts via `python3 papers/generate_figures.py`.
- **Upstream Contribution Drafts (drafts only — not submitted):**
  - [`runpod/upstream/treecode_ucb_cap_issue.md`](./runpod/upstream/treecode_ucb_cap_issue.md) — Concise `<400`-word bug report for `gitlab.inria.fr/bramas/treecode-attention` on the `ucb_cap = 9.0` clamp.
  - [`runpod/upstream/looking_without_seeing_note.md`](./runpod/upstream/looking_without_seeing_note.md) — Short author note for `arXiv:2612.18988` reporting the `n=30` `Qwen2.5-VL-3B` question-first measurement with caveats.
- **Interactive Quantum Speedup Reality-Checker**: Open [`10_quantum_reality_checker/web_calculator.html`](./10_quantum_reality_checker/web_calculator.html) directly in any browser (zero CDN/build deps).
- **RunPod Real-GPU Validation Kit** ([`runpod/README.md`](./runpod/README.md)):
  - [`runpod/patches/treecode_outlier_guard.patch`](./runpod/patches/treecode_outlier_guard.patch) & [`runpod/patches/looking_without_seeing_question_first.patch`](./runpod/patches/looking_without_seeing_question_first.patch) ([`patch_verify.log`](./runpod/runpod_results/patch_verify.log)).
  - [`runpod/01_validate_treecode_gpu.py`](./runpod/01_validate_treecode_gpu.py), [`runpod/02_validate_question_first_vlm.py`](./runpod/02_validate_question_first_vlm.py), [`runpod/03_validate_bol_real_datasets.py`](./runpod/03_validate_bol_real_datasets.py), [`runpod/launch_runpod_api.py`](./runpod/launch_runpod_api.py), and [`runpod/run_all_on_runpod.sh`](./runpod/run_all_on_runpod.sh).
- **Live Harnesses & Lab Notes**:
  - [`02_scar_rl_auditor/live_auditor.py`](./02_scar_rl_auditor/live_auditor.py), [`03_visual_kv_evictor/ablation_question_first.py`](./03_visual_kv_evictor/ablation_question_first.py), [`05_pqp2p_vpn/udp_harness.py`](./05_pqp2p_vpn/udp_harness.py), & [`05_pqp2p_vpn/verify_proverif.sh`](./05_pqp2p_vpn/verify_proverif.sh).

---

## Quick Start

### Environment
- **Python**: 3.9.6+ (`from __future__ import annotations` throughout; CI tested on Python 3.9, 3.11, 3.12 on `ubuntu-24.04` via [`.github/workflows/ci.yml`](./.github/workflows/ci.yml))
- **Dependencies**: `numpy`, `scipy`, `cryptography`, `Pillow`, and Python standard library

### Run All Unit Tests (10 labs + `papers/` + `runpod/`)
```bash
python3 run_all_tests.py
```
Optional flags: `-v` / `--verbose` for per-test output; `--lab <substring>` to filter (e.g., `python3 run_all_tests.py --lab 04`, `--lab papers`, or `--lab runpod`).

### Run All 10 Demos, Refresh `benchmark_results.json` & Regenerate All 22 Paper Figures
```bash
python3 run_all_demos.py
```

### Smoke-Test Harnesses & CLIs Directly
```bash
python3 01_receipts_ledger/mcp_server.py --version
PYTHONPATH=02_scar_rl_auditor python3 -m scar_audit.live_auditor --version
PYTHONPATH=06_bol_optimizer python3 -m bol_opt.cli --version
python3 03_visual_kv_evictor/ablation_question_first.py --dry-run --model-family all
python3 05_pqp2p_vpn/udp_harness.py
bash 05_pqp2p_vpn/verify_proverif.sh --symbolic-only
PYTHONPATH=08_tame_mcp_guard python3 -m tame_mcp_guard --version
PYTHONPATH=10_quantum_reality_checker python3 -m quantum_audit.cli --catalog
python3 runpod/launch_runpod_api.py --dry-run
```

---

## arXiv API Terms of Use & Attribution

Paper metadata and identifiers (`arXiv:2612.18963`, `arXiv:2612.18954`, `arXiv:2612.18988`, `arXiv:2612.18616`, `arXiv:2612.18453`, `arXiv:2612.18909`, `arXiv:2612.19037`, `arXiv:2612.18321`, `arXiv:2612.18355`, `arXiv:2612.18831`) were sourced in accordance with the **arXiv API Terms of Use**: https://info.arxiv.org/help/api/index.html. Thank you to arXiv for use of its open access interoperability.
