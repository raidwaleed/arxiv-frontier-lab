# Lab 03: Visual KV Evictor & Onset-Locked Entropy Controller

**Paper:** [arXiv:2612.18988](https://arxiv.org/abs/2612.18988) — *"Looking Without Seeing: Visual Grounding Is Frozen at the Prompt in Vision-Language Models"*

## Core Idea & Mechanistic Findings

In standard Vision-Language Models (VLMs) formatted as `[IMAGE_TOKENS, QUESTION_TOKENS, GENERATED_TOKENS]`, causal self-attention allows mid-depth question tokens to absorb and **freeze** task-relevant visual evidence during prefill. This creates two starkly different decode-time regimes:

1. **Option-based QA (`Image-First`)**: Visual grounding locks into mid-depth question anchors at prefill. Evicting all image KV entries post-prefill cuts decode KV cache memory by **68.6%** (69.1% prefill visual fraction) while keeping accuracy intact (`100.0%`) and raising next-token Shannon entropy by only **+8.0%**.
2. **Dense Captioning**: A generic captioning prompt cannot pre-freeze every spatial object at prefill; each generated phrase requires fresh decode-time patch reads. Static post-prefill eviction spikes next-token entropy (**+355.5%**) and causes object hallucination rate to surge (**0.0% → 60.0%**).
3. **Untested Discussion Variation (`Question-First` Ordering `[QUESTION_TOKENS, IMAGE_TOKENS, GENERATED_TOKENS]`)**: As a straightforward consequence of causal masking, putting the question before the image zeroes mid-depth `QUESTION -> IMAGE` attention (`0.0000`) and frozen grounding norm (`0.000`). In the zero-tail toy simulator, Full KV retains `20/20` accuracy while static post-prefill eviction drops to `25.0%` (`5/20`, `+194.7%` entropy). On real `Qwen/Qwen2.5-VL-3B-Instruct` (`n = 30` self-generated geometric scenes; see [`../papers/03_question_first_vlm/main.tex`](../papers/03_question_first_vlm/main.tex)), Question-First Full KV drops to `66.67%` (`20/30`) and Static Eviction drops further to `30.00%` (`9/30`).

## Architecture & Novel Extensions

| File | Responsibility |
| :--- | :--- |
| `vlm_simulator.py` | 6-layer multi-head causal self-attention VLM in NumPy with unified weights across QA, Dense Captioning, and toggleable `question_first=True/False`, plus physical `KVCache` byte accounting. |
| `adaptive_kv.py` | **Post-Prefill Image-KV Evictor** (physical KV compaction + host offload), **Onset-Locked Entropy-Spike Controller** (`Delta_H` monitor triggering selective top-25% salient patch re-hydration & hallucination warnings), and training-free **Blind-Survival Confidence Scorer** (agreement + `D_KL(P_sighted \|\| P_blinded)`). |
| `hf_adapter.py` | Zero-top-level-torch-import duck-typed adapter for HuggingFace `DynamicCache` (v4.4x/v4.5x) and legacy tuple `past_key_values` across **Qwen2.5-VL**, **InternVL3**, and **LLaVA**, including an automatic `Question-First` safety guard. |
| `ablation_question_first.py` | Ready-to-run Question-First vs Image-First HuggingFace ablation CLI (zero top-level `torch`/`transformers`; supports `--dry-run` via simulator + `MockDynamicCache` and live HF mode for Qwen2.5-VL / InternVL3 / LLaVA). |
| `UPSTREAM_NOTE_QUESTION_FIRST.md` | Lab technical note summarizing the causal-masking derivation, real `Qwen2.5-VL-3B` `n=30` measurement (with caveats), and toy simulator cross-check (concise author draft is in `../runpod/upstream/looking_without_seeing_note.md`). |
| `demo.py` | End-to-end benchmark (`<2s`) exposing `run_demo() -> dict`. |
| `test_lab.py` | `unittest` suite verifying causal masking, exact KV-cache vs uncached equivalence, regimes, Question-First hypothesis, evictor savings, AUROC, HF adapter hooks, and `--dry-run` CLI ablation. |

## Verified Benchmark Results (`python3 demo.py`, ~1.3s)

### 1. Option-based QA vs Dense Captioning (96 image + 43 text = 69.1% visual prefill)

| Task & Policy | Acc / Recall | Hallucination | Mean Entropy (`ΔH%`) | Decode KV Savings | Re-hydration |
| :--- | :---: | :---: | :---: | :---: | :---: |
| QA \| Full KV | 100.0% | — | 0.599 (`+0.0%`) | 0.0% | 0% |
| QA \| Static Eviction | 100.0% | — | 0.646 (`+8.0%`) | **68.6%** | 0% |
| QA \| Adaptive Eviction | **100.0%** | — | 0.646 (`+8.0%`) | **68.6%** | **0%** |
| Caption \| Full KV | 100.0% | 0.0% | 0.598 (`+0.0%`) | 0.0% | 0% |
| Caption \| Static Eviction | 12.0% | **60.0%** | 2.722 (`+355.5%`) | 67.6% | 0% |
| Caption \| Adaptive Eviction | **100.0%** | **0.0%** | 0.580 (`-2.9%`) | **39.3%** | **100%** (onset step 1) |

*Note:* Selective re-hydration restores only the top 28% most salient visual patches (capturing all object patches while keeping noisy background patches evicted), eliminating hallucinations while still saving **39.3%** KV cache memory on Dense Captioning and slightly denoising softmax entropy (`0.580` vs `0.598`).

### 2. Training-Free Blind-Survival Confidence (Mixed-Difficulty QA, N=40)

- **Sighted Accuracy:** `67.5%`
- **Blind-Survival AUROC:** **`1.0000`**
- **Mean `D_KL(P_sighted || P_blinded)`:** `0.00140` (correct) vs `0.00590` (incorrect) — **4.2× higher KL shift on errors**
- **Sighted-Blinded Agreement:** `100.0%` (correct) vs `92.3%` (incorrect)

### 3. Untested Discussion Hypothesis: Question-First vs Image-First QA

| Ordering | Mid-Depth V→Q Attn | Frozen Norm | Full KV Acc | Static Evict Acc (`ΔH%`) | Adaptive Acc (KV Save) |
| :--- | :---: | :---: | :---: | :---: | :---: |
| Image-First `[IMG, Q, GEN]` | `0.9990` | `2.082` | 100.0% | 100.0% (`+8.0%`) | 100.0% (`68.6%`) |
| Question-First `[Q, IMG, GEN]` | **`0.0000`** | **`0.000`** | 100.0% | **25.0%** (`+194.7%`) | **100.0%** (`49.3%`) |

## Usage

```bash
python3 -m unittest discover -s /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/03_visual_kv_evictor -v
python3 /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/03_visual_kv_evictor/demo.py
python3 /Users/a2251/.gemini/antigravity/scratch/arxiv-frontier-lab/03_visual_kv_evictor/ablation_question_first.py --dry-run --model-family all
```
