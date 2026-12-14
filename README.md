# arXiv Frontier Lab

Six self-contained, Python 3.9+ reference implementations, novel extensions, adversarial stress-tests, installable packages, live test harnesses, and upstream PR/audit packets built from frontier December 2026 arXiv papers spanning LLM belief revision, RL reasoning auditing, VLM KV-cache dynamics, sub-linear multipole attention, post-quantum P2P VPNs, and parallel Bayesian optimization.

All 6 labs run natively with **zero GPU / PyTorch / scikit-learn dependencies** (`numpy`, `scipy`, `cryptography`, and Python stdlib only), pass **137/137 `unittest` tests** across CI matrix Python 3.9 / 3.11 / 3.12, and execute their full cross-paper benchmark suite in **~4.8 seconds**.

> **Scope and caveats.** These are research reference implementations, not production software.
> - **Results are from simulators and synthetic benchmarks**, not from the papers' real models or datasets. For example, the VLM lab uses a 6-layer NumPy simulator, and the SCAR numbers come from generated test sets. The figures below show that each implementation behaves as described. They are not independent reproductions of the papers' headline results.
> - **"Proof" in this repository means an informal argument or a symbolic check**, not a machine-checked proof, unless a file says otherwise.
> - **Do not use `05_pqp2p_vpn` to protect real traffic.** Its ML-KEM-768 is a hand-written NumPy implementation that has not been audited or checked against side channels. Use an audited library for anything real.

---

## Lab Matrix & Verified Findings

| Lab | arXiv Paper | Core Algorithm Implemented | Novel Extension / Stress-Test Finding | Verified Metrics (`benchmark_results.json`) | Tests |
|---|---|---|---|---|---|
| [`01_receipts_ledger`](./01_receipts_ledger/) | [arXiv:2612.18963](https://arxiv.org/abs/2612.18963) — *Keep the Receipts* | Doyle (1979) TMS belief ledger (Eq. 1), `Assert`/`Reinstate` (Theorem 2), single-pass `O(V+E)` topological `Relabel` (Alg. 1), zero-dep JSON-RPC 2.0 / MCP router (6 tools) | Closes §6 gaps: `derive()` relational rules (`recompute`/`retract`) with provenance receipts; key-level **Cycle Guard** preventing odd-cycle oscillation exposed by `relabel_naive_sweep()`; safe history `compact()`; persistent JSON/SQLite MCP storage | Naive sweep oscillates (`converged=False`) vs Cycle Guard (`blocked=True`, `converged=True`); `compact()` prunes **27/41 nodes (65.85%)** with exact post-compaction revert; persistent stdio MCP restart revert verified | 27/27 |
| [`02_scar_rl_auditor`](./02_scar_rl_auditor/) | [arXiv:2612.18954](https://arxiv.org/abs/2612.18954) — *The Scar of RL (SCAR)* | All 15 SCAR signatures across 4 axes (`S`, `C`, `A`, `R`), Myers bit-parallel edit distance, label-free `SCAR-Cal` (consensus + Otsu precision weighting), pure black-box mode (`C+A`), JSONL CLI | Closes §8.3 paraphrase/rewrite collapse via **Axis G** (`structural_axis.py`): symbolic operation skeleton canonicalization (`NUM_0..`, `VAR_0..`, operators/equations); live OpenAI/vLLM/Ollama endpoint auditor with auto `blackbox+g` fallback | Verbatim Full AUC **1.0000**; Cover-story rewrite collapses SCAR to **0.5750** (BB **0.5756**) → **SCAR+G lifts to 0.7994 (+0.2244)**, **BB+G to 0.8600 (+0.2844)**, **Axis-G-only 0.9844** (TPR@5%FPR **0.9500**) | 26/26 |
| [`03_visual_kv_evictor`](./03_visual_kv_evictor/) | [arXiv:2612.18988](https://arxiv.org/abs/2612.18988) — *Looking Without Seeing* | 6-layer causal VLM simulator in NumPy, post-prefill image-KV evictor, training-free Blind-Survival confidence scorer, zero-torch duck-typed HuggingFace `DynamicCache` adapter (Qwen2.5-VL, InternVL3, LLaVA) | **Onset-Locked Entropy-Spike Controller** for selective top-k salient patch re-hydration; formal proof & ablation of the paper's untested **Question-First** prefill ordering hypothesis (`V→Q attn = 0.0000`) | Option QA Static Evict **100.0% acc** (**68.6%** KV save, `+8.0%` ΔH); Caption Static Evict collapses (**12.0%** recall, **60.0%** halluc) → Adaptive restores **100.0% recall / 0.0% halluc** (**39.3%** KV save); Blind-Survival AUROC **1.0000**; Question-First Static **25.0%** → Adaptive **100.0%** | 19/19 |
| [`04_treecode_attention`](./04_treecode_attention/) | [arXiv:2612.18616](https://arxiv.org/abs/2612.18616) — *Treecode Attention (BIRCH-TC)* | BIRCH CF-tree clustering, P2M thin-SVD spectral summaries + `W_p2` (Eq. 9), M2P monopole (`p=0`) & Stein-tilted rank-4 quadrupole (`p=2`, Eq. 6–10), EVT-MAC zero-sort GQA-union routing (Eq. 13–17) | Closes §7 VRAM gap with **4-bit asymmetric per-leaf nibble-packed P2P + cold-leaf offload**; stress-tests EVT-MAC (`β=2.2`) on an **adversarial decoy-cluster needle** (`z=7.75σ`) & fixes it via **1-float-per-leaf Adaptive Outlier Guard** | Diffuse prose (`8.43%` P2P): `birch_drop` RelL2 **1.41099** vs `BIRCH-TC` **0.01849** vs **4-bit P2P 0.01919** at **2.39× FP16 (4.79× FP32)** VRAM compression (`32.0→13.4 MB` @ 128K); **1-Float Outlier Guard**: **+0.00%** diffuse P2P overhead (`8.43%` vs Samuelson `11.39%`) while lifting adversarial decoy recall **0% → 100%** (`RelL2 1.043 → 0.0179`) | 22/22 |
| [`05_pqp2p_vpn`](./05_pqp2p_vpn/) | [arXiv:2612.18453](https://arxiv.org/abs/2612.18453) — *PQP2P* | `≤558B` X25519+HKDF+ChaCha20Poly1305 pairing bundle, 20-bit Commit–Reveal SAS (`p_MITM ≤ 10⁻⁶`), pure-NumPy FIPS 203 **ML-KEM-768** (`1184B pk`, `1088B ct`, `32B ss`) + dual-PRF live PQ-PSK pump (`120s`/`1800s` fail-closed) | Closes §7.2 NAT poisoning failure (`TTL=7` breaks on 5–6 hop paths) with **`AdaptiveTtlProber`**; closes §9 audit gap with formal **ProVerif `pqp2p.pv`** + symbolic Dolev-Yao/CRQC verifier + live 3-epoch UDP loopback harness | Bundles **158B** IPv4 / **170B** IPv6 (`≤558B`); §7.2 sweep (`hops 4..12`): `TTL=64` **0.0%**, Fixed `TTL=7` **100.0% @ 8-hop** vs **0.0% @ hops 5–6** (**55.6%** overall) → **`AdaptiveTtlProber` 100.0%** (**100.0%** ICMP blackhole); Audit **5/5 PASS**; Live UDP loopback **3 epochs / 11,844B / 22 dgrams** (`3.42 ms/rekey`), tamper dropped fail-closed | 19/19 |
| [`06_bol_optimizer`](./06_bol_optimizer/) | [arXiv:2612.18909](https://arxiv.org/abs/2612.18909) — *Traveling Light (BOL)* | Inverse stereographic polynomial (`Ψ_m ∘ P`, Eq. 5–6), RFF (Eq. 7), learnable affine prior (Eq. 8), Cholesky-stabilized Bayesian linear posterior, Algorithm 1 decomposable/sharded batching | Closes Appendix E gaps: **`BOL-Adapt`** (LOO hat-matrix residuals), **`BOL-Div`** (Mezzadri Haar-QR + antipodal pairing), and combined **`BOL-AdaptDiv`** (antithetic zero-drift schedule) packaged as Ask/Tell `bol-opt` library & CLI | High-D (`N=4000, d=24, q=16`): GP-BO **1.5989** → Vanilla **1.0313** → **`BOL-Div` 0.3428** (**3.71×** vs GP); Misspecified (`N=3200, d=16`): Vanilla **2.8552** → **`BOL-Adapt` 0.0000** (auto `c_t=11.28`, **4.26×**) & **`BOL-AdaptDiv` 0.0000** (**3.94×** vs GP, High-D Div **4.054**) | 24/24 |

---

## Phase 2 Deliverables: Packages, Live Harnesses & Upstream Packets

### Installable Packages (Live on PyPI, SPDX `MIT`)
- **[`receipts-ledger-mcp==0.2.0`](https://pypi.org/project/receipts-ledger-mcp/)** (`pip install receipts-ledger-mcp` | import `receipts_mcp` | CLI `receipts-mcp`) — Zero-dependency MCP JSON-RPC 2.0 server with persistent atomic JSON & SQLite `--storage <path>` backend ([`01_receipts_ledger/pyproject.toml`](./01_receipts_ledger/pyproject.toml), [`mcp_config.example.json`](./01_receipts_ledger/mcp_config.example.json)).
- **[`scar-audit==0.2.0`](https://pypi.org/project/scar-audit/)** (`pip install scar-audit` | import `scar_audit` | CLI `scar-audit`) — Zero-new-dep live OpenAI / vLLM / Ollama `/v1/chat/completions` RL contamination auditor with automatic `blackbox+g` degradation and JSON/Markdown reporting ([`02_scar_rl_auditor/pyproject.toml`](./02_scar_rl_auditor/pyproject.toml), [`live_auditor.py`](./02_scar_rl_auditor/live_auditor.py)).
- **[`bol-opt==0.2.0`](https://pypi.org/project/bol-opt/)** (`pip install bol-opt` | import `bol_opt` | CLI `bol-opt`) — Clean Ask/Tell `BOLOptimizer` (`vanilla` / `adapt` / `div` / `adapt_div`) + CSV/JSON batch recommendation CLI ([`06_bol_optimizer/pyproject.toml`](./06_bol_optimizer/pyproject.toml), [`api.py`](./06_bol_optimizer/api.py), [`cli.py`](./06_bol_optimizer/cli.py)).

```bash
pip install receipts-ledger-mcp scar-audit bol-opt
```

### Live Harnesses & Verification Scripts
- **Live OpenAI-Compatible Endpoint Auditor**: [`02_scar_rl_auditor/live_auditor.py`](./02_scar_rl_auditor/live_auditor.py) — Samples rollouts via stdlib `urllib.request` (`--base-url`, `--model`, `--api-key-env`, `--rollouts`).
- **Question-First VLM Ablation Harness**: [`03_visual_kv_evictor/ablation_question_first.py`](./03_visual_kv_evictor/ablation_question_first.py) — Ready-to-run HuggingFace ablation script for Qwen2.5-VL / InternVL3 / LLaVA with zero-GPU `--dry-run` simulator mode.
- **Live Two-Peer UDP Loopback Harness**: [`05_pqp2p_vpn/udp_harness.py`](./05_pqp2p_vpn/udp_harness.py) — Transmits `<=558B` pairing bundles, Commit-Reveal SAS, and 3 rotating `X25519 + ML-KEM-768` PSK epochs over `SOCK_DGRAM` sockets with live tamper-drop verification.
- **ProVerif Runner**: [`05_pqp2p_vpn/verify_proverif.sh`](./05_pqp2p_vpn/verify_proverif.sh) — Auto-detects local `proverif` → Docker ProVerif → companion Python symbolic Dolev-Yao/CRQC auditor (`--symbolic-only`).

### Upstream PR / Technical Note Packets
- [`03_visual_kv_evictor/UPSTREAM_NOTE_QUESTION_FIRST.md`](./03_visual_kv_evictor/UPSTREAM_NOTE_QUESTION_FIRST.md) — Formal causal-mask proof (`V→Q = 0` + Data Processing Inequality) & mitigation brief for `Mahyar-GH79/looking-without-seeing`.
- [`04_treecode_attention/UPSTREAM_NOTE_DECOY_AND_4BIT.md`](./04_treecode_attention/UPSTREAM_NOTE_DECOY_AND_4BIT.md) — Decoy-cluster mean-dilution issue, 1-float-per-leaf Adaptive Outlier Guard patch, and 4-bit P2P + cold-leaf offload brief for `gitlab.inria.fr/bramas/treecode-attention`.
- [`05_pqp2p_vpn/UPSTREAM_AUDIT_PACKET.md`](./05_pqp2p_vpn/UPSTREAM_AUDIT_PACKET.md) — Formal ProVerif audit (`pqp2p.pv`, queries Q1–Q4) closing §9 and `AdaptiveTtlProber` design closing §7.2.

---

## Quick Start

### Environment
- **Python**: 3.9.6+ (`from __future__ import annotations` throughout; CI tested on Python 3.9, 3.11, 3.12 via [`.github/workflows/ci.yml`](./.github/workflows/ci.yml))
- **Dependencies**: `numpy`, `scipy`, `cryptography`, and Python standard library

### Run All Unit Tests (137 tests)
```bash
python3 run_all_tests.py
```
Optional flags: `-v` / `--verbose` for per-test output; `--lab <substring>` to filter (e.g., `python3 run_all_tests.py --lab 04`).

### Run All Demos & Regenerate `benchmark_results.json`
```bash
python3 run_all_demos.py
```

### Smoke-Test Phase 2 Harnesses & Tools Directly
```bash
python3 01_receipts_ledger/mcp_server.py --version
python3 03_visual_kv_evictor/ablation_question_first.py --dry-run --model-family all
python3 05_pqp2p_vpn/udp_harness.py
bash 05_pqp2p_vpn/verify_proverif.sh --symbolic-only
```

---

## Root Files

- [`run_all_tests.py`](./run_all_tests.py) — Unified `unittest` discovery runner across all 6 labs with isolated imports, Phase 2 artifact verification, summary table, and exit code `0` iff all pass.
- [`run_all_demos.py`](./run_all_demos.py) — Unified demo orchestrator producing the cross-paper findings dashboard and [`benchmark_results.json`](./benchmark_results.json).
- [`benchmark_results.json`](./benchmark_results.json) — Machine-readable snapshot of verified metrics, Phase 2 deliverable inventory, and full per-lab demo outputs.
- [`.github/workflows/ci.yml`](./.github/workflows/ci.yml) — GitHub Actions CI matrix (Python 3.9, 3.11, 3.12) running all tests, demos, and Phase 2 smoke checks.
- [`.gitignore`](./.gitignore) — Standard Python, build, cache, and local database ignore rules.

---

## arXiv API Terms of Use & Attribution

Paper metadata and identifiers (`arXiv:2612.18963`, `arXiv:2612.18954`, `arXiv:2612.18988`, `arXiv:2612.18616`, `arXiv:2612.18453`, `arXiv:2612.18909`) were sourced in accordance with the **arXiv API Terms of Use**: https://info.arxiv.org/help/api/index.html. Thank you to arXiv for use of its open access interoperability.
