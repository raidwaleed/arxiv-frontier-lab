# RunPod Real-GPU Validation Kit

Turnkey, zero-friction **RunPod Real-GPU Validation Kit** to obtain 100% real-GPU, real-model empirical evidence and verify our two upstream patches (`treecode-attention` & `looking-without-seeing`) on a single **RTX 4090 (24 GB, ~$0.40/hr)** or **A100 (80 GB)** Pod.

---

## What This Kit Validates

| Component | Real Model / Dataset | What It Proves | Output Artifact |
| :--- | :--- | :--- | :--- |
| **`01_validate_treecode_gpu.py`** | **`Qwen/Qwen2.5-7B-Instruct`** (4k–16k post-RoPE KV) + patched upstream Triton kernel | 1-Float Radial Crest-Factor Outlier Guard rescues Decoy-Cluster (Samuelson dilution) **and** 5th-PC orthogonal needles (`0% → 100%` recall) with ~0% prose overhead + 4-Bit P2P VRAM compression + live Triton kernel µs latency | `treecode_gpu_results.json` |
| **`02_validate_question_first_vlm.py`** | **`Qwen/Qwen2.5-VL-3B-Instruct`** (or `7B`) on deterministic 30-item PIL VQA (plus optional `--dataset aokvqa`/`mmstar`) | Tests *Looking Without Seeing*'s untested Discussion hypothesis: `[Q, I, G]` forces `V→Q == 0`, collapses QA accuracy & spikes `ΔH` under static post-prefill eviction, while `QuestionFirstGuard` & Adaptive Re-hydration restore full accuracy | `vlm_question_first_results.json` |
| **`03_validate_bol_real_datasets.py`** | **MoleculeNet ESOL** (1,128 molecules), **UCI Concrete** (1,030 mixes), **NASA Airfoil** (1,503 assays), 10 seeds | Benchmarks `Vanilla BOL`, `BOL-Adapt`, `BOL-Div`, `BOL-AdaptDiv` vs Kriging Believer `GP-BO` and `Random Search` on real scientific tabular pools | `bol_real_results.json` |
| **`patches/treecode_outlier_guard.patch`** | `gitlab.inria.fr/bramas/treecode-attention` | Clean `git apply` patch adding 1-float `r_max_eff` to `birch_treecode.py`, `gpu_birch_builder.py`, and Triton kernels in `triton_treecode.py` | Verified via `git apply --check` |
| **`patches/looking_without_seeing_question_first.patch`** | `github.com/Mahyar-GH79/looking-without-seeing` | Clean `git apply` patch adding `experiments/question_first_knockout.py` matching `src/runner.py` conventions | Verified via `git apply --check` |

---

## Option A — Fully Automated 1-Command Launch via RunPod REST v2 API (Recommended)

`launch_runpod_api.py` uses **zero external dependencies** (pure Python stdlib + `ssh`/`scp`/`ssh-keygen`), talks directly to RunPod's live **REST v2 API (`https://api.runpod.io/v2/pods`)** using `Authorization: Bearer` (with automatic macOS Keychain TLS `curl -K -` fallback + GraphQL fallback), deploys an ephemeral SSH key, uploads the lab files, runs the full GPU suite, downloads `runpod_results.tar.gz`, and **guarantees Pod deletion/termination inside `finally:` + `SIGINT`/`SIGTERM` handlers** so no GPU is ever left running.

```bash
# 1. Provide your RunPod API key via env var OR ~/.runpod/config.toml OR ~/.runpod/api_key
export RUNPOD_API_KEY="rpa_..."

# 2. Optional offline dry-run first (verifies GraphQL payloads & bundle without spending $0.01)
python3 runpod/launch_runpod_api.py --dry-run

# 3a. Fast RTX 4090 smoke run (~5 min, ~$0.04)
python3 runpod/launch_runpod_api.py --quick --output-tar runpod_results_quick.tar.gz

# 3b. Full RTX 4090 / A100 publication run (~15 min, ~$0.12)
python3 runpod/launch_runpod_api.py --output-tar runpod_results.tar.gz
```

---

## Option B — Manual RunPod Pod Setup (Web Terminal or SSH)

### 1. Recommended Pod Configuration
- **GPU:** `1× NVIDIA GeForce RTX 4090 (24 GB)` (~`$0.40/hr`, fits both `Qwen2.5-7B-Instruct` and `Qwen2.5-VL-3B-Instruct` comfortably) or `1× NVIDIA A100 80GB PCIe` (if also running `Qwen2.5-VL-7B-Instruct` at 16k).
- **Template / Docker Image:** `runpod/pytorch:2.4.0-py3.11-cuda12.4.1-devel-ubuntu22.04` (RunPod PyTorch 2.4+ official template).
- **Container Disk:** `40 GB` (covers HuggingFace model weights + upstream clones).
- **Expose TCP Port:** `22` (for direct SSH / `scp`).

### 2. Upload & Run in One Command
From your laptop (replace `<POD_IP>` and `<POD_PORT>` from RunPod's **Connect → SSH over exposed TCP** panel):

```bash
# Pack only the needed directories (~160 KB) and copy to the Pod
tar -czf /tmp/arxiv_frontier_lab.tar.gz \
  runpod 03_visual_kv_evictor 04_treecode_attention 06_bol_optimizer
scp -P <POD_PORT> /tmp/arxiv_frontier_lab.tar.gz root@<POD_IP>:/workspace/

# SSH into the Pod and run the turnkey script (add --quick for a ~5 min smoke run)
ssh -p <POD_PORT> root@<POD_IP> \
  "mkdir -p /workspace/arxiv-frontier-lab && tar -xzf /workspace/arxiv_frontier_lab.tar.gz -C /workspace/arxiv-frontier-lab && cd /workspace/arxiv-frontier-lab && bash runpod/run_all_on_runpod.sh"
```

### 3. Retrieve Results Archive via `scp`
```bash
scp -P <POD_PORT> root@<POD_IP>:/workspace/arxiv-frontier-lab/runpod_results.tar.gz ./runpod_results.tar.gz
tar -xzf runpod_results.tar.gz
```
Remember to **Terminate** the Pod in the RunPod console once `runpod_results.tar.gz` is downloaded!

---

## Local Zero-GPU Dry-Run & Unit Test Verification

All scripts are Python 3.9.6+ compatible with **zero top-level `torch`/`transformers`/`triton` imports**, so you can verify everything locally on macOS/Linux without a GPU:

```bash
python3 -m unittest discover -s runpod -v
python3 runpod/01_validate_treecode_gpu.py --dry-run --output /tmp/treecode_dry.json
python3 runpod/02_validate_question_first_vlm.py --dry-run --output /tmp/vlm_dry.json
python3 runpod/03_validate_bol_real_datasets.py --dry-run --output /tmp/bol_dry.json
python3 runpod/launch_runpod_api.py --dry-run
bash -n runpod/run_all_on_runpod.sh
```
