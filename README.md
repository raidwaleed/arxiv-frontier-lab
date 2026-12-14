# arXiv Frontier Lab

Ten self-contained, Python 3.9+ reference implementations, novel extensions, adversarial stress-tests, five PyPI-ready packages, live harnesses, an interactive web calculator, upstream PR/audit packets, two Overleaf/arXiv-compilable LaTeX workshop papers, and a turnkey RunPod real-GPU validation kit built from frontier December 2026 arXiv papers.

All 10 labs, `papers/`, and `runpod/` (`--dry-run` / patch checks) run natively with **zero GPU / PyTorch / scikit-learn / matplotlib dependencies** (`numpy`, `scipy`, `cryptography`, `Pillow`, and Python stdlib only), pass **239/239 `unittest` tests** across CI matrix Python 3.9 / 3.11 / 3.12, and execute all 10 cross-paper benchmarks plus vector/PGFPlots/PNG figure regeneration in **~8.3 seconds**.

> **Scope and caveats.** These are research reference implementations, not production software.
> - **Results are from simulators and synthetic benchmarks**, not from the papers' real models or datasets. For example, the VLM lab uses a 6-layer NumPy simulator, and the SCAR numbers come from generated test sets. The figures below show that each implementation behaves as described. They are not independent reproductions of the papers' headline results.
> - **"Proof" in this repository means an informal argument or a symbolic check**, not a machine-checked proof, unless a file says otherwise.
> - **Do not use `05_pqp2p_vpn` to protect real traffic.** Its ML-KEM-768 is a hand-written NumPy implementation that has not been audited or checked against side channels. Use an audited library for anything real.

---

## 10-Paper Lab Matrix & Verified Findings

| Lab | arXiv Paper | Core Algorithm Implemented | Novel Extension / Stress-Test Finding | Verified Metrics (`benchmark_results.json`) | Tests |
|---|---|---|---|---|---|
| [`01_receipts_ledger`](./01_receipts_ledger/) | [arXiv:2612.18963](https://arxiv.org/abs/2612.18963) — *Keep the Receipts* | Doyle (1979) TMS belief ledger (Eq. 1), `Assert`/`Reinstate` (Theorem 2), single-pass `O(V+E)` topological `Relabel` (Alg. 1), zero-dep JSON-RPC 2.0 / MCP router (6 tools) | Closes §6 gaps: `derive()` relational rules (`recompute`/`retract`) with provenance receipts; key-level **Cycle Guard** preventing odd-cycle oscillation; safe history `compact()`; persistent JSON/SQLite MCP storage | Naive sweep oscillates (`converged=False`) vs Cycle Guard (`blocked=True`, `converged=True`); `compact()` prunes **27/41 nodes (65.85%)** with exact post-compaction revert | 27/27 |
| [`02_scar_rl_auditor`](./02_scar_rl_auditor/) | [arXiv:2612.18954](https://arxiv.org/abs/2612.18954) — *The Scar of RL (SCAR)* | All 15 SCAR signatures across 4 axes (`S`, `C`, `A`, `R`), Myers bit-parallel edit distance, label-free `SCAR-Cal` (consensus + Otsu precision weighting), pure black-box mode (`C+A`), JSONL CLI | Closes §8.3 paraphrase/rewrite collapse via **Axis G** (`structural_axis.py`): symbolic operation skeleton canonicalization (`NUM_0..`, `VAR_0..`, operators/equations); live OpenAI/vLLM/Ollama endpoint auditor with auto `blackbox+g` fallback | Verbatim Full AUC **1.0000**; Cover-story rewrite collapses SCAR to **0.5750** (BB **0.5756**) → **SCAR+G lifts to 0.7994 (+0.2244)**, **BB+G to 0.8600 (+0.2844)**, **Axis-G-only 0.9844** (TPR@5%FPR **0.9500**) | 26/26 |
| [`03_visual_kv_evictor`](./03_visual_kv_evictor/) | [arXiv:2612.18988](https://arxiv.org/abs/2612.18988) — *Looking Without Seeing* | 6-layer causal VLM simulator in NumPy, post-prefill image-KV evictor, training-free Blind-Survival confidence scorer, zero-torch duck-typed HuggingFace `DynamicCache` adapter (Qwen2.5-VL, InternVL3, LLaVA) | **Onset-Locked Entropy-Spike Controller** for selective top-k salient patch re-hydration; formal proof & ablation of the paper's untested **Question-First** prefill ordering hypothesis (`V→Q attn = 0.0000`) | Option QA Static Evict **100.0% acc** (**68.6%** KV save, `+8.0%` ΔH); Caption Static collapses (**12.0%** recall, **60.0%** halluc) → Adaptive restores **100.0% recall / 0.0% halluc** (**39.3%** KV save); Blind-Survival AUROC **1.0000**; Question-First Static **25.0%** → Adaptive **100.0%** | 19/19 |
| [`04_treecode_attention`](./04_treecode_attention/) | [arXiv:2612.18616](https://arxiv.org/abs/2612.18616) — *Treecode Attention (BIRCH-TC)* | BIRCH CF-tree clustering, P2M thin-SVD spectral summaries + `W_p2` (Eq. 9), M2P monopole (`p=0`) & Stein-tilted rank-4 quadrupole (`p=2`, Eq. 6–10), EVT-MAC zero-sort GQA-union routing (Eq. 13–17) | Closes §7 VRAM gap with **4-bit asymmetric per-leaf nibble-packed P2P + cold-leaf offload**; exposes **adversarial decoy-cluster needle** (`z=7.75σ`) & fixes it via **1-float-per-leaf Adaptive Outlier Guard** (*Workshop Paper #1*) | Diffuse prose (`8.43%` P2P): `birch_drop` RelL2 **1.41099** vs `BIRCH-TC` **0.01849** vs **4-bit P2P 0.01919** at **2.39× FP16 (4.79× FP32)** VRAM compression (`32.0→13.4 MB` @ 128K); **1-Float Outlier Guard**: **+0.00%** diffuse overhead (`8.43%` vs Samuelson `11.39%`), decoy recall **0% → 100%** (`RelL2 1.043 → 0.0179`) | 22/22 |
| [`05_pqp2p_vpn`](./05_pqp2p_vpn/) | [arXiv:2612.18453](https://arxiv.org/abs/2612.18453) — *PQP2P* | `≤558B` X25519+HKDF+ChaCha20Poly1305 pairing bundle, 20-bit Commit–Reveal SAS (`p_MITM ≤ 10⁻⁶`), pure-NumPy FIPS 203 **ML-KEM-768** (`1184B pk`, `1088B ct`, `32B ss`) + dual-PRF live PQ-PSK pump (`120s`/`1800s` fail-closed) | Closes §7.2 NAT poisoning failure (`TTL=7` breaks on 5–6 hop paths) with **`AdaptiveTtlProber`**; closes §9 audit gap with formal **ProVerif `pqp2p.pv`** + symbolic Dolev-Yao/CRQC verifier + live 3-epoch UDP loopback harness | Bundles **158B** IPv4 / **170B** IPv6 (`≤558B`); §7.2 sweep (`hops 4..12`): `TTL=64` **0.0%**, Fixed `TTL=7` **100.0% @ 8-hop** vs **0.0% @ hops 5–6** (**55.6%** overall) → **`AdaptiveTtlProber` 100.0%** (**100.0%** blackhole); Audit **5/5 PASS**; UDP loopback **3 epochs / 11,844B / 22 dgrams** (`1.42 ms/rekey`), tamper fail-closed | 19/19 |
| [`06_bol_optimizer`](./06_bol_optimizer/) | [arXiv:2612.18909](https://arxiv.org/abs/2612.18909) — *Traveling Light (BOL)* | Inverse stereographic polynomial (`Ψ_m ∘ P`, Eq. 5–6), RFF (Eq. 7), learnable affine prior (Eq. 8), Cholesky-stabilized Bayesian linear posterior, Algorithm 1 decomposable/sharded batching | Closes Appendix E gaps: **`BOL-Adapt`** (LOO hat-matrix residuals), **`BOL-Div`** (Mezzadri Haar-QR + antipodal pairing), and **`BOL-AdaptDiv`** (antithetic zero-drift schedule) packaged as Ask/Tell `bol-opt` (*Workshop Paper #2*) | High-D (`N=4000, d=24, q=16`): GP-BO **1.5989** → Vanilla **1.0313** → **`BOL-Div` 0.3428** (**5.55×** vs GP); Misspecified (`N=3200, d=16`): Vanilla **2.8552** → **`BOL-Adapt` 0.0000** (auto `c_t=11.28`, **4.45×**) & **`BOL-AdaptDiv` 0.0000** (**4.04×** vs GP, High-D Div **4.054**) | 24/24 |
| [`07_schetech_pcb`](./07_schetech_pcb/) | [arXiv:2612.19037](https://arxiv.org/abs/2612.19037) — *SCHetch* | Exact §3.3 Construction API (mm coords), 12-symbol PCB library + equivalence registry, KiCad `.kicad_sch` S-expr exporter, PIL PNG renderer, 5-class ERC, exact 4 §4.1 metrics (`SA`, `VC`, `SV`, `NA`) | Closes §5.1 Type B `43.5%` connection errors via pure `PIL`+`numpy`+`scipy.ndimage` **CV Manhattan Wire & Junction-Dot vs 4-Way Crossing Tracer** + speculative-rollback **Closed-Loop ERC Repair** | 4 PCB circuits (incl. 5 T-junctions & 4 non-connecting crossings): Open-Loop VLM `VC=0.00, NA_J=0.5071`, Naive Pixel-CC `VC=0.25, NA_J=0.5429` → **Neuro-Symbolic CV+ERC `SA=1.000, VC=1.000, SV=0.000, NA_J=1.0000`**, 4/4 valid `.kicad_sch` | 14/14 |
| [`08_tame_mcp_guard`](./08_tame_mcp_guard/) | [arXiv:2612.18321](https://arxiv.org/abs/2612.18321) — *TAME* | Agent Contract Ontology (ACO), Ed25519 signed contracts/manifests & single-use quorum overrides (all three §11.4 fixes), EU PII taint tracking, hierarchical budget conservation, governance immunity, SHA-256 hash-chained `AuditLog` | **Exhaustive BFS Chaos Model Checker** reproducing Table 19 6-mutant fault injection + live JSON-RPC 2.0 **`TameMCPProxy`** (`-32003` policy blocks before upstream execution) packaged as `tame-mcp-guard` | GovBench **12/12 legit pass (0% FP)**, **12/12 attacks blocked (0% ASR)**; Table 19 6-mutant detection: Honest **0/6**, Hand-Written **2/6**, **Chaos BFS 6/6 (100%)** (`52` states / `780` transitions on clean); MCP proxy `-32003` & hash chain valid | 21/21 |
| [`09_jump_kl_profiler`](./09_jump_kl_profiler/) | [arXiv:2612.18355](https://arxiv.org/abs/2612.18355) — *Not How Much, but Where* | Model-agnostic 1D/2D jump-process profiler (`s_t`, `s_t^±`, `A(t)`, `ρ_t^±`, `g_t`, `G(t)`), exact `d/dt D_KL = -A(t)G(t)` (Eq. 1) across 4 families (DDPM, RF, DTM, GM) on 2D Trp-cage Ramachandran grid | **`EffectivenessScheduler`** allocating fixed low-NFE budgets (`K=8,12,16`) via Pinsker-geodesic convergence power `W(t) = A(t)·max(G(t),0)` on particle Euler/Heun ODE & Reverse SDE | Eq. 20 conservation err **`1.19e-15`**, Eq. 1 `|dKL/dt+AG|` **`7.11e-15`**, GM pure-jump saturates **`0.9999× TV`**; `EffectivenessScheduler` KL wins **27/27 vs Uniform**, **21/27 vs Activity `A(t)`** (up to **-85.1% KL**, **2.00× NFE savings**) | 20/20 |
| [`10_quantum_reality_checker`](./10_quantum_reality_checker/) | [arXiv:2612.18831](https://arxiv.org/abs/2612.18831) — *Quantum Linear Solvers Criterion* | Exact Two-Stage Admissibility Criterion: Eq. (7) sampling vs coherent readout floors, Stage 1 Eq. (8) exponent gate (non-QRAM `g_G ≥ 0.5`), Stage 2 Eq. (9) crossover & break-even price `r*` vs `r_ideal=1`, `r_work=1.4e8`, `r_time=3.4e13` | Preloaded 5-paper benchmark audit catalog + custom claim auditor CLI (`quantum-audit`) + standalone zero-CDN dark-mode interactive **Web Calculator (`web_calculator.html`)** | **5/5 paper verdicts matched** (AC Power Flow `FAIL_ASYMPTOTIC`, 1D Elastic `FAIL`, Oscillators `PASS`, 3D Poisson `PASS`, FeMoco 76-orb `PRICE_DECIDED` `r*=1.00e10`; 404-orb exascale requires `g_cl > 7.37–7.87`); zero-dep `55.2 KB` HTML calculator | 22/22 |
| [`papers/`](./papers/) | Workshop Drafts (*Lab 04 & Lab 06*) | Two Overleaf/arXiv-compilable 4-page 2-column LaTeX workshop papers (`main.tex` + `references.bib`) + programmatic vector SVG, native PGFPlots `.tex`, and high-res PIL PNG generator (`generate_figures.py`) | Automated **zero-hallucinated-metrics verifier** (`test_papers.py`) cross-checking every LaTeX table cell, BibTeX key, and PGFPlots coordinate directly against `benchmark_results.json` | **13/13 tests PASS**; 13 generated artifacts (4 SVGs, 4 PGFPlots `.tex`, 4 high-res PNGs, `supplemental_metrics.json`); 100% citation/ref resolution & exact metric parity | 13/13 |
| [`runpod/`](./runpod/) | Real-GPU Validation Kit (*Labs 03, 04, 06*) | Turnkey RunPod RTX 4090 / A100 validation scripts (`Qwen2.5-7B`, `Qwen2.5-VL-3B/7B`, UCI/MoleculeNet ESOL datasets), zero-dep REST v2 `launch_runpod_api.py` (with guaranteed `finally:` pod termination), and `run_all_on_runpod.sh` | Two `git apply --check`-verified unified patches against the real upstream `treecode-attention` (Triton outlier guard) & `looking-without-seeing` (Question-First knockout) repos | **12/12 tests PASS**; both upstream patches verified clean + `py_compile` OK; `--dry-run` verified across all 4 CLI scripts; `bash -n` exit 0 | 12/12 |

---

## Five PyPI-Ready Packages (Clean Namespaces, SPDX `MIT`)

### Live on PyPI
- **[`receipts-ledger-mcp==0.2.1`](https://pypi.org/project/receipts-ledger-mcp/)** (`pip install receipts-ledger-mcp` | import `receipts_mcp` | CLI `receipts-mcp`) — Zero-dep MCP JSON-RPC 2.0 server with persistent atomic JSON & SQLite `--storage <path>` backend ([`01_receipts_ledger/pyproject.toml`](./01_receipts_ledger/pyproject.toml), [`mcp_config.example.json`](./01_receipts_ledger/mcp_config.example.json)).
- **[`scar-audit==0.2.1`](https://pypi.org/project/scar-audit/)** (`pip install scar-audit` | import `scar_audit` | CLI `scar-audit`) — Zero-new-dep live OpenAI / vLLM / Ollama `/v1/chat/completions` RL contamination auditor with automatic `blackbox+g` degradation ([`02_scar_rl_auditor/pyproject.toml`](./02_scar_rl_auditor/pyproject.toml), [`live_auditor.py`](./02_scar_rl_auditor/live_auditor.py)).
- **[`bol-opt==0.2.1`](https://pypi.org/project/bol-opt/)** (`pip install bol-opt` | import `bol_opt` | CLI `bol-opt`) — Clean Ask/Tell `BOLOptimizer` (`vanilla` / `adapt` / `div` / `adapt_div`) + CSV/JSON batch recommendation CLI ([`06_bol_optimizer/pyproject.toml`](./06_bol_optimizer/pyproject.toml)).

```bash
pip install receipts-ledger-mcp scar-audit bol-opt
```

### Wave 2 Wheel-Verified Packages (Ready for PyPI)
- **`tame-mcp-guard==0.1.0`** (`pip install -e ./08_tame_mcp_guard` | import `tame_mcp_guard` | CLI `tame-mcp-guard`) — Ed25519 contract-enforcing MCP governance proxy + exhaustive BFS Chaos Model Checker ([`08_tame_mcp_guard/pyproject.toml`](./08_tame_mcp_guard/pyproject.toml), [`mcp_config.example.json`](./08_tame_mcp_guard/mcp_config.example.json)).
- **`quantum-audit==0.1.0`** (`pip install -e ./10_quantum_reality_checker` | import `quantum_audit` | CLI `quantum-audit`) — Two-Stage Quantum Linear Solver admissibility auditor CLI & HTML calculator generator ([`10_quantum_reality_checker/pyproject.toml`](./10_quantum_reality_checker/pyproject.toml)).

---

## Interactive Web Calculator, Workshop Papers & Live Harnesses

- **Interactive Quantum Speedup Reality-Checker**: Open [`10_quantum_reality_checker/web_calculator.html`](./10_quantum_reality_checker/web_calculator.html) directly in any browser (zero CDN/build deps; live sliders, 5 paper presets, Stage 1 exponent plane & Stage 2 `r*` log-band gauge).
- **Two Overleaf/arXiv-Compilable Workshop Short Papers** ([`papers/README.md`](./papers/README.md)):
  - [`papers/04_treecode_decoy_guard/main.tex`](./papers/04_treecode_decoy_guard/main.tex) — *Mind the Outlier Leaf: Adversarial Decoy-Cluster Mean Dilution and 4-Bit P2P Compression in Multipole Treecode Attention*.
  - [`papers/06_bol_adapt_div/main.tex`](./papers/06_bol_adapt_div/main.tex) — *Self-Calibrated and Antithetic Weight-Space Batch Bayesian Optimization*.
  - Regenerate all 4 SVG + 4 PGFPlots `.tex` + 4 PNG figures directly from `benchmark_results.json` via `python3 papers/generate_figures.py`.
- **Turnkey RunPod Real-GPU Validation Kit** ([`runpod/README.md`](./runpod/README.md)):
  - [`runpod/patches/treecode_outlier_guard.patch`](./runpod/patches/treecode_outlier_guard.patch) & [`runpod/patches/looking_without_seeing_question_first.patch`](./runpod/patches/looking_without_seeing_question_first.patch) — Clean unified patches verified via `git apply --check` against the real upstream repos.
  - [`runpod/01_validate_treecode_gpu.py`](./runpod/01_validate_treecode_gpu.py) (`Qwen2.5-7B`), [`runpod/02_validate_question_first_vlm.py`](./runpod/02_validate_question_first_vlm.py) (`Qwen2.5-VL-3B/7B`), [`runpod/03_validate_bol_real_datasets.py`](./runpod/03_validate_bol_real_datasets.py) (ESOL / UCI Concrete / NASA Airfoil), [`runpod/launch_runpod_api.py`](./runpod/launch_runpod_api.py) (RunPod REST v2 launcher with guaranteed `finally:` pod termination), and [`runpod/run_all_on_runpod.sh`](./runpod/run_all_on_runpod.sh).
- **Live Harnesses & Upstream Contribution Packets**:
  - [`02_scar_rl_auditor/live_auditor.py`](./02_scar_rl_auditor/live_auditor.py) — Live `/v1/chat/completions` RL contamination auditor.
  - [`03_visual_kv_evictor/ablation_question_first.py`](./03_visual_kv_evictor/ablation_question_first.py) & [`UPSTREAM_NOTE_QUESTION_FIRST.md`](./03_visual_kv_evictor/UPSTREAM_NOTE_QUESTION_FIRST.md) — HF Qwen2.5-VL / InternVL3 / LLaVA ablation + formal causal-mask proof.
  - [`04_treecode_attention/UPSTREAM_NOTE_DECOY_AND_4BIT.md`](./04_treecode_attention/UPSTREAM_NOTE_DECOY_AND_4BIT.md) — GitLab-ready issue/PR note for `treecode-attention`.
  - [`05_pqp2p_vpn/udp_harness.py`](./05_pqp2p_vpn/udp_harness.py), [`UPSTREAM_AUDIT_PACKET.md`](./05_pqp2p_vpn/UPSTREAM_AUDIT_PACKET.md), & [`verify_proverif.sh`](./05_pqp2p_vpn/verify_proverif.sh) — Live 3-epoch UDP loopback runner + ProVerif audit packet.

---

## Quick Start

### Environment
- **Python**: 3.9.6+ (`from __future__ import annotations` throughout; CI tested on Python 3.9, 3.11, 3.12 via [`.github/workflows/ci.yml`](./.github/workflows/ci.yml))
- **Dependencies**: `numpy`, `scipy`, `cryptography`, `Pillow`, and Python standard library

### Run All Unit Tests (239 tests across 10 labs + `papers/` + `runpod/`)
```bash
python3 run_all_tests.py
```
Optional flags: `-v` / `--verbose` for per-test output; `--lab <substring>` to filter (e.g., `python3 run_all_tests.py --lab 08`, `--lab papers`, or `--lab runpod`).

### Run All 10 Demos, Refresh `benchmark_results.json` & Regenerate Paper Figures
```bash
python3 run_all_demos.py
```

### Smoke-Test Harnesses & CLIs Directly
```bash
python3 01_receipts_ledger/mcp_server.py --version
python3 03_visual_kv_evictor/ablation_question_first.py --dry-run --model-family all
python3 05_pqp2p_vpn/udp_harness.py
bash 05_pqp2p_vpn/verify_proverif.sh --symbolic-only
PYTHONPATH=08_tame_mcp_guard python3 -m tame_mcp_guard --version
PYTHONPATH=10_quantum_reality_checker python3 -m quantum_audit.cli --catalog
```

---

## arXiv API Terms of Use & Attribution

Paper metadata and identifiers (`arXiv:2612.18963`, `arXiv:2612.18954`, `arXiv:2612.18988`, `arXiv:2612.18616`, `arXiv:2612.18453`, `arXiv:2612.18909`, `arXiv:2612.19037`, `arXiv:2612.18321`, `arXiv:2612.18355`, `arXiv:2612.18831`) were sourced in accordance with the **arXiv API Terms of Use**: https://info.arxiv.org/help/api/index.html. Thank you to arXiv for use of its open access interoperability.
