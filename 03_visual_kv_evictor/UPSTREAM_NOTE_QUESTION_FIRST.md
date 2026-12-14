# Lab 03 Technical Note: Question-First Ordering Under Post-Prefill Visual KV Eviction

**Reference Repository:** `Mahyar-GH79/looking-without-seeing`
**Reference Paper:** [arXiv:2612.18988](https://arxiv.org/abs/2612.18988) — *"Looking Without Seeing: Visual Grounding Is Frozen at the Prompt in Vision-Language Models"* (Ghazanfari, Heidari Sorkhehdizaj, & Wei, 2026)
**Concise Upstream Note Draft (for sending):** [`../runpod/upstream/looking_without_seeing_note.md`](../runpod/upstream/looking_without_seeing_note.md)
**Full Technical Note (LaTeX):** [`../papers/03_question_first_vlm/main.tex`](../papers/03_question_first_vlm/main.tex)
**Companion Code:** [`ablation_question_first.py`](./ablation_question_first.py), [`hf_adapter.py`](./hf_adapter.py), [`adaptive_kv.py`](./adaptive_kv.py), [`vlm_simulator.py`](./vlm_simulator.py)

---

## 1. Context and Scope

In the Discussion of *Looking Without Seeing* (`arXiv:2612.18988`), the authors note that they did not test Question-First ordering (`[Q, I, G]`), where question tokens precede image tokens.

In a standard decoder-only VLM with lower-triangular causal self-attention, the interaction between Question-First ordering and post-prefill image-KV eviction is an **expected consequence of causal masking**, not an architectural surprise: question tokens placed before the image cannot attend to image patches, so deleting image KV states after prefill leaves no image information stored in the question span. This note records the causal-masking derivation, our small-scale RTX 4090 measurement on `Qwen/Qwen2.5-VL-3B-Instruct` (`n=30` self-generated geometric scenes), and the deterministic 6-layer toy simulator cross-check (`demo.py` / `ablation_question_first.py --dry-run`).

---

## 2. Causal-Masking Derivation (`[Q, I, G]` vs `[I, Q, G]`)

Let a decoder-only VLM with $L$ causal self-attention layers and $H$ heads process contiguous token index sets $I$ (image patch tokens, $|I| = n_I$), $Q$ (question tokens, $|Q| = n_Q$), and $G$ (generated tokens, $|G| = n_G$). At every layer $\ell \in \{1, \dots, L\}$ and head $h \in \{1, \dots, H\}$, causal masking sets $M_{ij} = 0$ for $j \le i$ and $M_{ij} = -\infty$ for $j > i$:
$$A^{(\ell, h)}_{ij} = \operatorname{softmax}_j\!\left(\frac{q^{(\ell,h)\top}_i k^{(\ell,h)}_j}{\sqrt{d_h}} + M_{ij}\right), \qquad A^{(\ell,h)}_{ij} = 0 \;\;\forall\, j > i.$$

### Proposition 1 (Zero `V -> Q` Flow Under Question-First — Consequence of Causal Masking)

Under Question-First ordering $[Q, I, G]$, every question index $q \in Q$ precedes every image patch index $v \in I$ ($q < v$). Therefore:
1. $A^{(\ell, h)}_{q, v} = 0$ for all $\ell, h$, $q \in Q$, and $v \in I$.
2. By induction on layer depth $\ell$, the question hidden states and KV projections do not depend on $I$:
   $$\frac{\partial \left(K^{(\ell)}_Q, V^{(\ell)}_Q\right)}{\partial I} \equiv 0 \qquad \forall\,\ell \in \{1, \dots, L\}.$$

### Proposition 2 (Mutual Information Collapse Without Post-Image Tokens)

In $[Q, I, G]$ with no trailing post-image tokens, image tokens can attend to earlier question tokens ($v > q$), writing question-conditioned visual features into $(K^{(\ell)}_I, V^{(\ell)}_I)$.
- **Full-KV Decode:** Generated tokens $g_t \in G$ satisfy $g_t > v$ and can attend to $(K^{(\ell)}_I, V^{(\ell)}_I)$.
- **Post-Prefill Image-KV Eviction:** Evicting all image indices $I$ leaves only $(K^{(\ell)}_Q, V^{(\ell)}_Q)$ and prior generated tokens $G_{<t}$. By Proposition 1 and the Data Processing Inequality, for every step $t \ge 1$:
  $$I\!\left(g_t;\, I \;\middle|\; K_Q, V_Q\right) = 0.$$
  On balanced $K$-option QA with no text-only shortcuts, blinded decode cannot exceed chance ($1/K = 25\%$ for $K=4$). Note that real instruction-tuned VLMs append a short post-image assistant chat header (`3–5` tokens) that can still carry coarse global image gist.

---

## 3. Measurements

### 3.1 Real `Qwen/Qwen2.5-VL-3B-Instruct` Pilot Measurement (RTX 4090, `n = 30` self-generated items)

Archived in [`../runpod/runpod_results/vlm_question_first_results.json`](../runpod/runpod_results/vlm_question_first_results.json) (`bfloat16`, eager attention, `n = 30` self-generated `384x384` geometric 4-option scenes — **not** a standard public VQA benchmark):

| Prompt Ordering | Policy | Mid-Depth `V->Q` | QA Accuracy | Mean Entropy (`Delta H`) | Decode KV Savings | Re-hydration |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| Image-First `[I, Q, G]` | Full KV | `0.0860` | `96.67%` (`29/30`) | `0.6241` (`+0.00%`) | `0.00%` | `0/30` |
| Image-First `[I, Q, G]` | Static Eviction | `0.0860` | `90.00%` (`27/30`) | `0.5309` (`-14.93%`) | `75.21%` | `0/30` |
| Image-First `[I, Q, G]` | `QuestionFirstGuard` | `0.0860` | `90.00%` (`27/30`) | `0.5309` (`-14.93%`) | `75.21%` | `0/30` (`0/30` flagged) |
| Image-First `[I, Q, G]` | `Adaptive` (uncalibrated) | `0.0860` | `90.00%` (`27/30`) | `0.6184` (`-0.91%`) | `0.00%` | `30/30` (false triggers) |
| Question-First `[Q, I, G]` | Full KV | `0.0000` | `66.67%` (`20/30`) | `0.4910` (`+0.00%`) | `0.00%` | `0/30` |
| Question-First `[Q, I, G]` | Static Eviction | `0.0000` | `30.00%` (`9/30`, `-36.67 pts`) | `0.6511` (`+32.60%`) | `75.21%` | `0/30` |
| Question-First `[Q, I, G]` | `QuestionFirstGuard` | `0.0000` | `66.67%` (`20/30`) | `0.4910` (`+0.00%`) | `0.00%` | `0/30` (`30/30` flagged) |
| Question-First `[Q, I, G]` | `Adaptive` (uncalibrated) | `0.0000` | `60.00%` (`18/30`) | `0.5198` (`+5.86%`) | `10.00%` | `26/30` (`86.67%`) |

Key caveats from the real-model measurement:
- Even with Full KV, Question-First starts lower (`20/30` vs `29/30`), consistent with prior literature on prompt-order sensitivity in VLMs (e.g., Wardle & Susnjak, 2025; Abhinandan et al., 2026).
- Under Question-First Static Eviction, `spatial_relation` (`0/7`) and `quadrant_color` (`0/7`) drop to `0/14`, while `shape_color` retains `6/8` (likely via the `3–5` post-image assistant template tokens).
- While `QuestionFirstGuard` flags `30/30` Question-First and `0/30` Image-First prompts cleanly, our uncalibrated reactive `Adaptive` heuristic false-triggered on `30/30` Image-First prompts (`0.00%` KV savings) because boilerplate first-token prefill entropy is lower than later answer tokens.
- Larger evaluations on standard public benchmarks (A-OKVQA, MMStar, `n >= 500`) across multiple VLM families are still needed.

### 3.2 Zero-GPU Toy Simulator Cross-Check (`demo.py` & `ablation_question_first.py --dry-run`)

The 6-layer NumPy causal toy simulator (`96` image + `43` text tokens = `69.06%` visual prefill, `N = 20`, zero trailing template tokens; `benchmark_results.json`) illustrates the zero-tail limit of Proposition 2:

| Prompt Ordering | Policy | Mid-Depth `V->Q` | Frozen Norm | QA Accuracy | Mean Entropy (`Delta H`) | Decode KV Savings | Re-hydration |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Image-First `[I, Q, G]` | Full KV | `0.9990` | `2.0818` | `20/20` | `0.5987` (`+0.00%`) | `0.00%` | `0/20` |
| Image-First `[I, Q, G]` | Static / Adaptive | `0.9990` | `2.0818` | `20/20` | `0.6463` (`+7.95%`) | `68.57%` | `0/20` |
| Question-First `[Q, I, G]` | Full KV | `0.0000` | `0.0000` | `20/20` | `0.4631` (`+0.00%`) | `0.00%` | `0/20` |
| Question-First `[Q, I, G]` | Static Eviction | `0.0000` | `0.0000` | `25.0%` (`5/20`) | `1.3648` (`+194.69%`) | `68.57%` | `0/20` |
| Question-First `[Q, I, G]` | Adaptive (Salient) | `0.0000` | `0.0000` | `20/20` | `0.4575` (`-1.21%`) | `49.29%` | `20/20` |

---

## 4. Implemented Safeguards (`hf_adapter.py` & `adaptive_kv.py`)

1. **`QuestionFirstGuard` (prefill token-order check):** `VisualTokenSpanLocator.locate(input_ids)` locates model-family visual delimiters (`<|vision_start|>/<|image_pad|>` for Qwen2.5-VL, `<img>/<IMG_CONTEXT>` for InternVL3, `<image>` for LLaVA) and flags `is_question_first = (leading_text > trailing_text) and (trailing_text < min_trailing_question_tokens)`. When `block_question_first_eviction=True`, eviction is skipped before decode. Note this simple token-count rule does not cover very short questions (`< 12` tokens) or multi-image interleaved prompts.
2. **`OnsetLockedEntropyController` (reactive entropy heuristic):** Monitors decode Shannon entropy relative to prefill (`Delta_H > 0.35` nats and `rel_delta > 35%`) to re-hydrate offloaded visual slices. Works on the toy simulator (`0/20` Image-First false triggers) but **requires baseline calibration on real VLMs**, where it false-triggered on `30/30` Image-First prompts in our `Qwen2.5-VL-3B` run.

---

## 5. Reproduction Commands

```bash
# 1. Zero-GPU dry-run ablation (toy simulator + MockDynamicCache across Qwen2.5-VL / InternVL3 / LLaVA)
python3 ablation_question_first.py --dry-run --model-family all

# 2. Live HuggingFace GPU evaluation script (requires torch, transformers, Pillow)
python3 ../runpod/02_validate_question_first_vlm.py --dry-run --output /tmp/vlm_dry.json
```
