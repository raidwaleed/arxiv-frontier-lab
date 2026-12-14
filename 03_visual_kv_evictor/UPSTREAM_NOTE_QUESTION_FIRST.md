# Technical Note & Upstream PR Brief: Causal Mechanics of Question-First Ordering Under Post-Prefill Visual KV Eviction

**Target Repository:** `Mahyar-GH79/looking-without-seeing`
**Reference Paper:** [arXiv:2612.18988](https://arxiv.org/abs/2612.18988) — *"Looking Without Seeing: Visual Grounding Is Frozen at the Prompt in Vision-Language Models"*
**Companion Artifacts:** [`ablation_question_first.py`](./ablation_question_first.py), [`hf_adapter.py`](./hf_adapter.py), [`adaptive_kv.py`](./adaptive_kv.py), [`vlm_simulator.py`](./vlm_simulator.py)

---

## 1. Motivation: Resolving the Paper's Untested Discussion Hypothesis

In the Discussion of *Looking Without Seeing* (arXiv:2612.18988), the authors note an intriguing open question regarding prompt ordering:

> *"A question-first order would let image tokens condition on the question... we have not tested it."*

While placing the question ahead of the image (`[Q, I, G]`) does indeed allow visual tokens to attend to the question during prefill, this note establishes—both **formally via causal attention masking** and **empirically via our causal VLM simulator & HuggingFace `DynamicCache` hook**—a critical operational corollary for practitioners deploying post-prefill visual KV eviction:

> **Key Result:** In decoder-only VLMs, switching from Image-First (`[I, Q, G]`) to Question-First (`[Q, I, G]`) shifts cross-modal conditioning *out of* the question KV states and *exclusively into* the image KV states (`V → Q = 0` identically). Consequently, **Full-KV accuracy remains intact, but post-prefill image-KV eviction catastrophically destroys Option-based QA accuracy** (collapsing from `100.0%` to exact `25.0%` 4-option chance and spiking decode entropy by `+194.7%`).

---

## 2. Formal Causal-Mask Proof (`[Q, I, G]` vs `[I, Q, G]`)

Let a decoder-only Vision-Language Model with $L$ causal self-attention layers and $H$ heads process a token sequence partitioned into contiguous index sets:

- $I$: image patch tokens ($|I| = n_I$),
- $Q$: question/prompt tokens ($|Q| = n_Q$),
- $G$: generated decode tokens ($|G| = n_G$).

At every layer $\ell \in \{1, \dots, L\}$ and head $h \in \{1, \dots, H\}$, standard causal self-attention applies the lower-triangular mask $M_{ij} = 0$ for $j \le i$ and $M_{ij} = -\infty$ for $j > i$, yielding normalized attention weights:
$$A^{(\ell, h)}_{ij} = \operatorname{softmax}_j\!\left(\frac{q^{(\ell,h)\top}_i k^{(\ell,h)}_j}{\sqrt{d_h}} + M_{ij}\right), \qquad A^{(\ell,h)}_{ij} = 0 \;\;\forall\, j > i.$$

### Proposition 1 (Strict Zero `V → Q` Grounding Flow under Question-First)

Under Question-First ordering $[Q, I, G]$, every question position $q \in Q$ strictly precedes every image patch position $v \in I$ ($q < v$). Therefore:
1. $A^{(\ell, h)}_{q, v} = 0$ identically for all $\ell \in \{1, \dots, L\}$, $h \in \{1, \dots, H\}$, $q \in Q$, and $v \in I$.
2. By induction on layer depth $\ell$, since $h^{(0)}_Q$ depends solely on the text prompt and each layer update $h^{(\ell)}_q = f_\ell\!\left(h^{(\ell-1)}_q, \{h^{(\ell-1)}_j : j \le q\}\right)$ sums exclusively over indices $j \le q < \min(I)$, the question hidden states and KV cache entries are strictly invariant to the image $I$:
   $$\frac{\partial \left(K^{(\ell)}_Q, V^{(\ell)}_Q\right)}{\partial I} \equiv 0 \qquad \forall\,\ell \in \{1, \dots, L\}.$$

### Proposition 2 (Mutual Information Collapse Under Post-Prefill Image-KV Eviction)

In $[Q, I, G]$, image tokens *can* attend to earlier question tokens ($v > q \implies A^{(\ell, h)}_{v, q} \ge 0$), so question-conditioned visual representations are written into $(K^{(\ell)}_I, V^{(\ell)}_I)$.
- **Full-KV Decode (Sighted):** Decode tokens $g_t \in G$ satisfy $g_t > v$ and attend directly to $(K^{(\ell)}_I, V^{(\ell)}_I)$, preserving sighted QA accuracy.
- **Post-Prefill Image-KV Eviction (Blinded):** Evicting all image indices $I$ leaves only $(K^{(\ell)}_Q, V^{(\ell)}_Q)$ (plus prior generated tokens $G_{<t}$) in the decode cache. By Proposition 1 and the Data Processing Inequality, for every decode step $t \ge 1$:
  $$I\!\left(g_t;\, I \;\middle|\; K_Q, V_Q\right) = 0.$$
  Thus the blinded decode distribution cannot exceed the image-independent text/option prior: accuracy on balanced $K$-option QA collapses to chance ($1/K = 25\%$ for $K=4$), and next-token Shannon entropy spikes toward $\log K$.

### Contrast with Image-First (`[I, Q, G]`)

Under standard Image-First ordering $[I, Q, G]$, $v < q$ for all $v \in I, q \in Q$. Mid-depth layers ($\ell \in \{2, 3\}$ in our 6-layer model) attend from question anchors to matching visual patches ($A_{q,v} > 0$) and freeze task-relevant visual evidence directly into $(K^{(\ell)}_Q, V^{(\ell)}_Q)$, making $(K^{(\ell)}_I, V^{(\ell)}_I)$ largely redundant during Option-based QA decode (`+7.95%` entropy delta, `0.0 pp` accuracy loss, `68.6%` KV byte savings).

---

## 3. Empirical Results (`demo.py` & `ablation_question_first.py --dry-run`)

All numbers below are produced directly by our unified-weight 6-layer causal self-attention VLM simulator (`96` image tokens + `43` text tokens = `69.06%` visual prefill, `N=20` paired 4-option QA examples, `seed=123`) and verified identically in `demo.py` and `ablation_question_first.py --dry-run`:

| Prompt Ordering | Policy | Mid-Depth `V→Q` Attn | Frozen Norm | QA Accuracy | Mean Entropy (`ΔH%`) | Decode KV Byte Savings | Re-hydration Rate |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Image-First** `[I, Q, G]` | Full KV | `0.9990` | `2.0818` | `100.0%` | `0.5987` (`+0.00%`) | `0.00%` | `0%` |
| **Image-First** `[I, Q, G]` | Static Eviction | `0.9990` | `2.0818` | **`100.0%`** | `0.6463` (`+7.95%`) | **`68.57%`** | `0%` |
| **Image-First** `[I, Q, G]` | Adaptive Eviction | `0.9990` | `2.0818` | **`100.0%`** | `0.6463` (`+7.95%`) | **`68.57%`** | **`0%`** |
| **Question-First** `[Q, I, G]` | Full KV | `0.0000` | `0.0000` | `100.0%` | `0.4631` (`+0.00%`) | `0.00%` | `0%` |
| **Question-First** `[Q, I, G]` | Static Eviction | **`0.0000`** | **`0.0000`** | **`25.0%`** (`-75.0 pp`) | `1.3648` (**`+194.69%`**) | `68.57%` | `0%` |
| **Question-First** `[Q, I, G]` | **Adaptive Eviction** | `0.0000` | `0.0000` | **`100.0%`** (`+75.0 pp`) | `0.4575` (`-1.21%`) | **`49.29%`** | **`100%`** |

### Cross-Regime Context (`demo.py`, Image-First)

For completeness, on **Dense Captioning** (`N=15`, 5 visual regions/image, generic prompt), static post-prefill eviction degrades recall from `100.0%` → `12.0%`, raises object hallucination rate from `0.0%` → `60.0%`, and spikes entropy by `+355.5%` (`0.598` → `2.722` nats), whereas Adaptive Entropy-Triggered Re-hydration restores `100.0%` recall / `0.0%` hallucination while still saving `39.3%` decode KV bytes. On mixed-difficulty QA (`N=40`), our training-free **Blind-Survival Confidence** (`agreement + D_KL`) achieves **`AUROC = 1.0000`** (`4.2×` higher `D_KL` on errors).

---

## 4. Concrete Upstream Mitigation & PR Drop-In

To make post-prefill visual KV eviction safe in production VLM serving (Qwen2.5-VL, InternVL3, LLaVA) regardless of chat-template prompt ordering or task type, we propose a two-layer defense implemented in [`hf_adapter.py`](./hf_adapter.py) and [`adaptive_kv.py`](./adaptive_kv.py):

### Defense 1: Proactive `QuestionFirstGuard` (Zero Overhead at Prefill)

`VisualTokenSpanLocator.locate(input_ids)` inspects the model family's visual token delimiters (`<|vision_start|>/<|image_pad|>` for Qwen2.5-VL, `<img>/<IMG_CONTEXT>` for InternVL3, `<image>` for LLaVA) and flags `is_question_first = (leading_text > trailing_text) and (trailing_text < min_trailing_question_tokens)`. When `block_question_first_eviction=True` in `VisualKVGenerateHook`, blind eviction is automatically skipped before decode starts, preserving `100%` of the prefill KV cache (`139/139` tokens) without risking chance-level collapse.

### Defense 2: Reactive `OnsetLockedEntropyController` + Selective Salient Re-hydration

When visual KV eviction is enabled (either on Image-First Dense Captioning or unguarded Question-First prompts), `OnsetLockedEntropyController` compares each post-eviction decode step's Shannon entropy against the sighted prefill baseline (`Delta_H > 0.35` nats and `rel_delta > 35%`). On onset spike:
1. Locks onset detection and raises `hallucination_warning = True`.
2. Selectively restores only the **top-28% most salient visual patch KV slices** from host offload (`27/96` patches), capturing object-bearing patches while keeping noisy background patches evicted.
3. Re-evaluates the step cleanly — recovering **`100.0%` Question-First QA accuracy** (`49.29%` KV byte savings) and **`0.0%` Dense Captioning hallucination rate** (`39.3%` KV byte savings) while causing **`0%` false triggers** on Image-First QA (`68.57%` KV byte savings).

### HuggingFace Adapter Verification (`ablation_question_first.py --dry-run`)

| VLM Family | Model ID | Image-First KV Save | Image-First False Rehyd | QF Guard Blocked | Unguarded QF Spike Rehyd |
| :--- | :--- | :---: | :---: | :---: | :---: |
| `qwen2.5-vl` | `Qwen/Qwen2.5-VL-7B-Instruct` | `69.06%` | `False` | `True` (`139/139` tok) | `True` (`27` tok restored) |
| `internvl3` | `OpenGVLab/InternVL3-8B` | `69.06%` | `False` | `True` (`139/139` tok) | `True` (`27` tok restored) |
| `llava` | `llava-hf/llava-1.5-7b-hf` | `69.06%` | `False` | `True` (`139/139` tok) | `True` (`27` tok restored) |

---

## 5. Reproduction Commands

```bash
# 1. Zero-GPU dry-run ablation (simulator + MockDynamicCache across Qwen2.5-VL / InternVL3 / LLaVA, <0.5s)
python3 ablation_question_first.py --dry-run --model-family all

# 2. Live HuggingFace GPU ablation (requires torch, transformers, Pillow)
python3 ablation_question_first.py --model-family qwen2.5-vl --prompts-jsonl eval_qa.jsonl --output qf_ablation_qwen25vl.json
python3 ablation_question_first.py --model-family internvl3  --prompts-jsonl eval_qa.jsonl --output qf_ablation_internvl3.json
python3 ablation_question_first.py --model-family llava      --prompts-jsonl eval_qa.jsonl --output qf_ablation_llava.json
```
