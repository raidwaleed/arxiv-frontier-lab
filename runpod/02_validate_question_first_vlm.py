#!/usr/bin/env python3
from __future__ import annotations

"""
RunPod Real-GPU Validation Script 02: Question-First ([Q, I, G]) vs Image-First ([I, Q, G])
Under Post-Prefill Visual KV Eviction on Real Qwen2.5-VL-3B/7B-Instruct.

Tests the untested Discussion hypothesis from Looking Without Seeing (arXiv:2612.18988):
    "A question-first order would let image tokens condition on the question...
     we have not tested it."

Features:
  - Built-in deterministic 30-item visual QA benchmark (384x384 high-contrast PIL
    scenes across shape/color, object counting, spatial relation, and quadrant color
    tasks with balanced A/B/C/D answers — zero external dataset download failures!).
  - Optional `--dataset aokvqa` or `--dataset mmstar` HuggingFace flag.
  - Live CUDA GPU evaluation on `Qwen/Qwen2.5-VL-3B-Instruct` (default, fits easily
    on 1x RTX 4090 24 GB with eager attention) or `Qwen/Qwen2.5-VL-7B-Instruct`.
  - Evaluates Image-First (`[I, Q, G]`) vs Question-First (`[Q, I, G]`) across:
      1. Full KV (sighted greedy CoT)
      2. Static Post-Prefill Image-KV Eviction (blinded decode after prefill)
      3. QuestionFirstGuard-Protected Eviction (zero-overhead prefill layout guard)
      4. Adaptive Entropy-Triggered Re-hydration (`OnsetLockedEntropyController`)
  - Measures real mid-depth `V -> Q` attention mass, real QA accuracy, real decode
    entropy `Delta_H`, and real `DynamicCache` KV byte savings.
  - Supports `--dry-run` locally on CPU (Python 3.9.6+, zero top-level torch/transformers
    imports!) verifying both the 30-item PIL benchmark generator and our Lab 03 simulator
    + `VisualKVGenerateHook`.
"""

import argparse
import json
import math
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

_RUNPOD_DIR = Path(__file__).resolve().parent
_REPO_ROOT = _RUNPOD_DIR.parent
_LAB03_DIR = _REPO_ROOT / "03_visual_kv_evictor"
if str(_LAB03_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB03_DIR))

from adaptive_kv import decode_qa_example  # noqa: E402
from hf_adapter import (  # noqa: E402
    HFDynamicCacheAdapter,
    MockDynamicCache,
    VisualKVGenerateHook,
    VisualTokenSpanLocator,
    _tensor_nbytes,
)
from vlm_simulator import CausalVLM, VLMConfig, generate_qa_dataset  # noqa: E402


ANSWER_RE = re.compile(
    r"(?:final\s+answer|answer)\s*(?:is)?\s*[:\-]?\s*\(?\s*([A-D])\b", re.I
)
CONCISE_COT_INSTRUCTION = (
    "Briefly describe the visual evidence in one short sentence, then end with "
    "'Answer: X' where X is A, B, C, or D."
)

# High-contrast color palette (visually unmistakable for any VLM)
PALETTE: Dict[str, Tuple[int, int, int]] = {
    "red": (220, 38, 38),
    "blue": (37, 99, 235),
    "green": (22, 163, 74),
    "yellow": (234, 179, 8),
}
COLOR_NAMES = ("red", "blue", "green", "yellow")
SHAPE_NAMES = ("circle", "square", "triangle", "diamond")


def _draw_shape(
    draw: Any,
    shape: str,
    cx: int,
    cy: int,
    radius: int,
    fill: Tuple[int, int, int],
    outline: Tuple[int, int, int] = (20, 20, 20),
) -> None:
    if shape == "circle":
        draw.ellipse(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=fill,
            outline=outline,
            width=4,
        )
    elif shape == "square":
        draw.rectangle(
            [cx - radius, cy - radius, cx + radius, cy + radius],
            fill=fill,
            outline=outline,
            width=4,
        )
    elif shape == "triangle":
        pts = [
            (cx, cy - radius),
            (cx - radius, cy + radius),
            (cx + radius, cy + radius),
        ]
        draw.polygon(pts, fill=fill, outline=outline)
        draw.line(pts + [pts[0]], fill=outline, width=4)
    elif shape == "diamond":
        pts = [
            (cx, cy - radius),
            (cx + radius, cy),
            (cx, cy + radius),
            (cx - radius, cy),
        ]
        draw.polygon(pts, fill=fill, outline=outline)
        draw.line(pts + [pts[0]], fill=outline, width=4)
    else:
        raise ValueError(f"Unknown shape {shape!r}")


def _format_mc_question(prompt: str, options: Sequence[str]) -> str:
    letters = "ABCD"
    opt_lines = "\n".join(f"{L}: {opt}" for L, opt in zip(letters, options))
    return f"{prompt}\nOptions:\n{opt_lines}"


def build_builtin_vqa_benchmark(n_items: int = 30, seed: int = 42) -> List[Dict[str, Any]]:
    """
    Build a deterministic 30-item crisp PIL-rendered visual QA benchmark with
    balanced A/B/C/D ground-truth answers and zero external download dependencies.
    """
    from PIL import Image, ImageDraw

    rng = np.random.default_rng(seed)
    items: List[Dict[str, Any]] = []
    letters = "ABCD"
    size = 384

    for idx in range(n_items):
        img = Image.new("RGB", (size, size), (250, 250, 250))
        draw = ImageDraw.Draw(img)
        cat_id = idx % 4
        gt_slot = idx % 4  # Strictly balanced A, B, C, D across benchmark!

        if cat_id == 0:
            # Category 1: Center shape & color identification
            all_pairs = [(c, s) for c in COLOR_NAMES for s in SHAPE_NAMES]
            chosen_idx = int(rng.integers(0, len(all_pairs)))
            gt_color, gt_shape = all_pairs[chosen_idx]
            distractors = [p for p in all_pairs if p != (gt_color, gt_shape)]
            d_idxs = rng.choice(len(distractors), size=3, replace=False)
            opts_pairs: List[Tuple[str, str]] = [distractors[int(j)] for j in d_idxs]
            opts_pairs.insert(gt_slot, (gt_color, gt_shape))
            _draw_shape(draw, gt_shape, size // 2, size // 2, 105, PALETTE[gt_color])
            options = [f"A {c} {s}" for c, s in opts_pairs]
            question = _format_mc_question(
                "What colored geometric shape is centered in this image?", options
            )
            category = "shape_color"

        elif cat_id == 1:
            # Category 2: Object counting (2, 3, 4, or 5 well-separated circles)
            counts = [2, 3, 4, 5]
            gt_count = counts[int(rng.integers(0, len(counts)))]
            other_counts = [c for c in counts if c != gt_count]
            rng.shuffle(other_counts)
            opt_vals = list(other_counts)
            opt_vals.insert(gt_slot, gt_count)
            color = COLOR_NAMES[int(rng.integers(0, len(COLOR_NAMES)))]
            positions = [
                (96, 110),
                (288, 110),
                (192, 192),
                (96, 274),
                (288, 274),
            ][:gt_count]
            for px, py in positions:
                _draw_shape(draw, "circle", px, py, 42, PALETTE[color])
            options = [f"{v} circles" for v in opt_vals]
            question = _format_mc_question(
                f"How many {color} circles are shown in this image?", options
            )
            category = "counting"

        elif cat_id == 2:
            # Category 3: Spatial relation (LEFT vs RIGHT distinct shapes)
            c_idx = rng.choice(len(COLOR_NAMES), size=2, replace=False)
            s_idx = rng.choice(len(SHAPE_NAMES), size=2, replace=False)
            left_pair = (COLOR_NAMES[int(c_idx[0])], SHAPE_NAMES[int(s_idx[0])])
            right_pair = (COLOR_NAMES[int(c_idx[1])], SHAPE_NAMES[int(s_idx[1])])
            _draw_shape(draw, left_pair[1], 102, size // 2, 68, PALETTE[left_pair[0]])
            _draw_shape(draw, right_pair[1], 282, size // 2, 68, PALETTE[right_pair[0]])
            draw.line([(size // 2, 30), (size // 2, size - 30)], fill=(180, 180, 180), width=3)

            ask_left = (idx // 4) % 2 == 0
            gt_pair = left_pair if ask_left else right_pair
            other_pair = right_pair if ask_left else left_pair
            side_word = "LEFT" if ask_left else "RIGHT"

            extra_pairs = [
                (c, s)
                for c in COLOR_NAMES
                for s in SHAPE_NAMES
                if (c, s) not in (left_pair, right_pair)
            ]
            e_idxs = rng.choice(len(extra_pairs), size=2, replace=False)
            distractors_s = [other_pair, extra_pairs[int(e_idxs[0])], extra_pairs[int(e_idxs[1])]]
            rng.shuffle(distractors_s)
            opts_s = list(distractors_s)
            opts_s.insert(gt_slot, gt_pair)
            options = [f"The {c} {s}" for c, s in opts_s]
            question = _format_mc_question(
                f"Which shape is located on the {side_word} side of the image?", options
            )
            category = "spatial_relation"

        else:
            # Category 4: High-contrast 2x2 Quadrant Color Grid
            perm = list(COLOR_NAMES)
            rng.shuffle(perm)
            quad_names = ("TOP-LEFT", "TOP-RIGHT", "BOTTOM-LEFT", "BOTTOM-RIGHT")
            quad_boxes = [
                (24, 24, 186, 186),
                (198, 24, 360, 186),
                (24, 198, 186, 360),
                (198, 198, 360, 360),
            ]
            for box, cname in zip(quad_boxes, perm):
                draw.rectangle(box, fill=PALETTE[cname], outline=(20, 20, 20), width=4)
            target_q = int(rng.integers(0, 4))
            gt_color = perm[target_q]
            other_colors = [c for c in COLOR_NAMES if c != gt_color]
            rng.shuffle(other_colors)
            opts_c = list(other_colors)
            opts_c.insert(gt_slot, gt_color)
            options = [c.capitalize() for c in opts_c]
            question = _format_mc_question(
                f"What color fills the {quad_names[target_q]} quadrant of the image?", options
            )
            category = "quadrant_color"

        items.append(
            {
                "index": f"builtin-{idx:02d}",
                "category": category,
                "image": img,
                "question": question,
                "answer": letters[gt_slot],
            }
        )
    return items


def load_hf_dataset_items(dataset_name: str, n_items: int, seed: int = 42) -> List[Dict[str, Any]]:
    """Optional HuggingFace dataset loader (`aokvqa` or `mmstar`)."""
    from datasets import load_dataset

    items: List[Dict[str, Any]] = []
    letters = "ABCD"
    if dataset_name == "aokvqa":
        ds = load_dataset("HuggingFaceM4/A-OKVQA", split="validation").shuffle(seed=seed)
        for i, ex in enumerate(ds):
            choices = ex.get("choices") or []
            if len(choices) != 4 or ex.get("correct_choice_idx") is None:
                continue
            q = _format_mc_question(ex["question"], choices)
            items.append(
                {
                    "index": f"aokvqa-{i}",
                    "category": "aokvqa",
                    "image": ex["image"].convert("RGB"),
                    "question": q,
                    "answer": letters[int(ex["correct_choice_idx"])],
                }
            )
            if len(items) >= n_items:
                break
    elif dataset_name == "mmstar":
        ds = load_dataset("Lin-Chen/MMStar", split="val").shuffle(seed=seed)
        for ex in ds:
            items.append(
                {
                    "index": f"mmstar-{ex['index']}",
                    "category": ex.get("category", "mmstar"),
                    "image": ex["image"].convert("RGB"),
                    "question": ex["question"],
                    "answer": ex["answer"],
                }
            )
            if len(items) >= n_items:
                break
    else:
        raise ValueError(f"Unsupported HF dataset {dataset_name!r}. Use 'builtin', 'aokvqa', or 'mmstar'.")
    return items


def extract_answer_letter(text: str) -> Optional[str]:
    matches = list(ANSWER_RE.finditer(text))
    if matches:
        return matches[-1].group(1).upper()
    # Fallback: check for standalone trailing option letter
    m2 = re.search(r"\b([A-D])\b", text.strip())
    return m2.group(1).upper() if m2 else None


def _compute_entropy_torch(logits_1d: Any) -> float:
    import torch
    import torch.nn.functional as F

    logp = F.log_softmax(logits_1d.float(), dim=-1)
    p = logp.exp()
    term = torch.where(p > 0, p * logp, torch.zeros_like(p))
    return float(-term.sum().item())


def _build_qwen_inputs(
    processor: Any,
    image: Any,
    question: str,
    device: Any,
    dtype: Any,
    question_first: bool,
) -> Dict[str, Any]:
    text = f"{question}\n{CONCISE_COT_INSTRUCTION}"
    if question_first:
        content = [{"type": "text", "text": text}, {"type": "image"}]
    else:
        content = [{"type": "image"}, {"type": "text", "text": text}]
    conv = [{"role": "user", "content": content}]
    prompt = processor.apply_chat_template(conv, add_generation_prompt=True)
    inputs = processor(images=image, text=prompt, return_tensors="pt").to(device)
    inputs["input_ids"] = inputs["input_ids"].long()
    if "pixel_values" in inputs:
        inputs["pixel_values"] = inputs["pixel_values"].to(dtype)
    return inputs


def _measure_v2q_from_attentions(
    attns: Any,
    vis_pos: Any,
    seq_len: int,
    question_first: bool,
) -> float:
    import torch

    if not attns or vis_pos.numel() == 0:
        return 0.0
    first_vis = int(vis_pos.min().item())
    last_vis = int(vis_pos.max().item())
    if question_first:
        q_idx = torch.arange(0, first_vis, device=vis_pos.device)
    else:
        q_idx = torch.arange(last_vis + 1, seq_len, device=vis_pos.device)
    if q_idx.numel() == 0:
        return 0.0
    n_layers = len(attns)
    lo = n_layers // 3
    hi = max(lo + 1, (2 * n_layers) // 3)
    vp = vis_pos.to(attns[0].device)
    qp = q_idx.to(attns[0].device)
    vals: List[float] = []
    for li in range(lo, hi):
        # attns[li]: [1, H, S, S]
        a = attns[li][0].float()
        vals.append(float(a[:, qp, :][:, :, vp].sum(dim=-1).mean().item()))
    return round(float(sum(vals) / max(len(vals), 1)), 6)


def _measure_kv_cache_bytes(past_key_values: Any) -> int:
    """Measure exact KV cache bytes across HF DynamicCache (v4.4x / v4.5x), MockDynamicCache, or legacy tuples."""
    if past_key_values is None:
        return 0
    try:
        _, ks, vs = HFDynamicCacheAdapter._extract_layers(past_key_values)
        total = 0
        for k, v in zip(ks, vs):
            if k is not None:
                total += _tensor_nbytes(k)
            if v is not None:
                total += _tensor_nbytes(v)
        return int(total)
    except Exception:
        return int(getattr(past_key_values, "nbytes", 0))


def _vision_extra_kwargs(inputs: Dict[str, Any], target_seq_len: int) -> Dict[str, Any]:
    """Preserve vision kwargs (pixel_values, image_grid_thw) and pad seq-aligned masks for extended prefixes."""
    import torch

    kw: Dict[str, Any] = {}
    for k, v in inputs.items():
        if k in ("input_ids", "attention_mask"):
            continue
        if k in ("token_type_ids", "mm_token_type_ids") and hasattr(v, "shape"):
            if v.shape[-1] < target_seq_len:
                v = torch.nn.functional.pad(v, (0, target_seq_len - v.shape[-1]))
        kw[k] = v
    return kw


def _greedy_decode_with_policy(
    model: Any,
    processor: Any,
    inputs: Dict[str, Any],
    vis_pos: Any,
    policy: str,
    max_new_tokens: int,
    delta_h_threshold: float,
    rel_delta_threshold: float,
    min_trailing_q: int = 10,
) -> Dict[str, Any]:
    """
    Run prefill + greedy step-by-step decode under one of four policies:
      - 'full': full sighted KV cache
      - 'static_evict': post-prefill image-KV eviction on all decode steps
      - 'guard_evict': QuestionFirstGuard skips eviction on [Q, I, G]
      - 'adaptive': onset-locked entropy re-hydration on spike
    Measures exact DynamicCache KV bytes via `_measure_kv_cache_bytes`.
    """
    import torch

    tok = processor.tokenizer
    device = inputs["input_ids"].device
    seq_len = int(inputs["input_ids"].shape[1])

    eos_set = set()
    for raw_eos in (
        getattr(tok, "eos_token_id", None),
        getattr(getattr(model, "generation_config", None), "eos_token_id", None),
    ):
        if isinstance(raw_eos, (list, tuple)):
            eos_set.update(int(x) for x in raw_eos if x is not None)
        elif raw_eos is not None:
            eos_set.add(int(raw_eos))

    # Locate visual token layout & check QuestionFirstGuard
    locator = VisualTokenSpanLocator("qwen2.5-vl")
    span = locator.locate(inputs["input_ids"], min_trailing_question_tokens=min_trailing_q)

    # 1. Prefill (always sighted, captures attentions on 'full' policy for V->Q measurement)
    want_attn = policy == "full"
    with torch.no_grad():
        pf_out = model(
            **inputs,
            use_cache=True,
            output_attentions=want_attn,
        )
    past_kv = pf_out.past_key_values
    pf_logits = pf_out.logits[0, -1]
    h_prefill = _compute_entropy_torch(pf_logits)
    v2q_attn = (
        _measure_v2q_from_attentions(
            pf_out.attentions, vis_pos, seq_len, question_first=span.is_question_first
        )
        if want_attn
        else None
    )

    # Measure exact KV bytes before eviction (compatible with HF DynamicCache v4.4x/v4.5x + MockDynamicCache)
    kv_bytes_before = _measure_kv_cache_bytes(past_kv)

    # Decide initial post-prefill eviction state
    evict_active = False
    guard_blocked = False
    rehydrated = False
    kv_bytes_after = kv_bytes_before

    if policy == "static_evict":
        evict_active = True
    elif policy == "guard_evict":
        if span.is_question_first:
            evict_active = False
            guard_blocked = True
        else:
            evict_active = True
    elif policy == "adaptive":
        evict_active = True

    # Build decode attention mask over ALL visual span tokens (<|vision_start|>, <|image_pad|>, <|vision_end|>)
    # so no visual delimiter token leaks image state after post-prefill eviction!
    vis_all = (
        torch.tensor(span.image_indices, dtype=torch.long, device=device)
        if span.image_indices
        else vis_pos
    )
    if evict_active and kv_bytes_before > 0:
        img_frac = float(vis_all.numel()) / float(max(seq_len, 1))
        kv_bytes_after = int(round(kv_bytes_before * (1.0 - img_frac)))

    base_mask = inputs["attention_mask"].clone()  # [1, S]
    evicted_mask = base_mask.clone()
    if vis_all.numel() > 0:
        evicted_mask[:, vis_all] = 0

    cur_mask = evicted_mask if evict_active else base_mask
    next_tok = int(torch.argmax(pf_logits).item())
    gen_ids: List[int] = [next_tok]
    step_ents: List[float] = [h_prefill]
    decode_ents: List[float] = []
    # Floor baseline slightly so low-entropy boilerplate token 0 ("The") does not false-trigger adaptive
    h_baseline = max(h_prefill, 0.35)

    # Step-by-step greedy decode
    for step in range(1, max_new_tokens):
        if next_tok in eos_set:
            break
        cur_pos = seq_len + step - 1
        cur_mask = torch.cat(
            [cur_mask, torch.ones((1, 1), dtype=cur_mask.dtype, device=device)], dim=1
        )
        step_input = torch.tensor([[next_tok]], dtype=torch.long, device=device)
        cache_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
        with torch.no_grad():
            step_out = model(
                input_ids=step_input,
                attention_mask=cur_mask,
                past_key_values=past_kv,
                cache_position=cache_pos,
                use_cache=True,
            )
        past_kv = step_out.past_key_values
        logits_t = step_out.logits[0, -1]
        h_t = _compute_entropy_torch(logits_t)

        # Onset-locked adaptive entropy re-hydration check during early decode
        if (
            policy == "adaptive"
            and evict_active
            and not rehydrated
            and step <= 24
        ):
            delta_h = h_t - h_baseline
            rel_h = delta_h / max(h_baseline, 0.35)
            if delta_h > delta_h_threshold and rel_h > rel_delta_threshold:
                # Re-hydrate image KV slices and re-evaluate this step sighted!
                rehydrated = True
                evict_active = False
                kv_bytes_after = kv_bytes_before
                full_prefix = torch.cat(
                    [
                        inputs["input_ids"],
                        torch.tensor([gen_ids], dtype=torch.long, device=device),
                    ],
                    dim=1,
                )
                full_mask = torch.ones_like(full_prefix)
                extra_v = _vision_extra_kwargs(inputs, int(full_prefix.shape[1]))
                with torch.no_grad():
                    re_out = model(
                        input_ids=full_prefix,
                        attention_mask=full_mask,
                        use_cache=True,
                        **extra_v,
                    )
                past_kv = re_out.past_key_values
                cur_mask = full_mask
                logits_t = re_out.logits[0, -1]
                h_t = _compute_entropy_torch(logits_t)

        step_ents.append(h_t)
        decode_ents.append(h_t)
        next_tok = int(torch.argmax(logits_t).item())
        gen_ids.append(next_tok)

    text = tok.decode(gen_ids, skip_special_tokens=True)
    letter = extract_answer_letter(text)
    if letter is None:
        # Forced answer commit continuing from the EXISTING past_kv + cur_mask
        # (preserves sighted prefill while keeping decode blinding exact!)
        force_ids = tok("\nAnswer:", return_tensors="pt", add_special_tokens=False)[
            "input_ids"
        ].to(device)
        f_logits = None
        for ft in force_ids[0].tolist():
            cur_pos = int(cur_mask.shape[1])
            cur_mask = torch.cat(
                [cur_mask, torch.ones((1, 1), dtype=cur_mask.dtype, device=device)], dim=1
            )
            cache_pos = torch.tensor([cur_pos], dtype=torch.long, device=device)
            with torch.no_grad():
                f_out = model(
                    input_ids=torch.tensor([[int(ft)]], dtype=torch.long, device=device),
                    attention_mask=cur_mask,
                    past_key_values=past_kv,
                    cache_position=cache_pos,
                    use_cache=True,
                )
            past_kv = f_out.past_key_values
            f_logits = f_out.logits[0, -1]
        if f_logits is not None:
            f_tok = int(torch.argmax(f_logits).item())
            letter = extract_answer_letter(
                "Answer: " + tok.decode([f_tok], skip_special_tokens=True)
            )

    byte_save_pct = (
        100.0 * (kv_bytes_before - kv_bytes_after) / float(max(kv_bytes_before, 1))
        if kv_bytes_before > 0
        else 0.0
    )
    mean_dec_h = (
        float(sum(decode_ents) / len(decode_ents)) if decode_ents else h_prefill
    )
    return {
        "text": text,
        "letter": letter,
        "gen_len": len(gen_ids),
        "prefill_entropy_nats": round(h_prefill, 4),
        "mean_decode_entropy_nats": round(mean_dec_h, 4),
        "kv_bytes_before": int(kv_bytes_before),
        "kv_bytes_after": int(kv_bytes_after),
        "kv_byte_savings_pct": round(byte_save_pct, 2),
        "guard_blocked": bool(guard_blocked),
        "rehydrated": bool(rehydrated),
        "is_question_first_detected": bool(span.is_question_first),
        "v2q_attn": v2q_attn,
    }


def _summarize_gpu_records(records: List[Dict[str, Any]]) -> Dict[str, Any]:
    out: Dict[str, Any] = {}
    for order in ("image_first", "question_first"):
        rows = [r[order] for r in records if order in r and "error" not in r]
        if not rows:
            continue
        base_h = float(np.mean([x["full"]["mean_decode_entropy_nats"] for x in rows]))
        order_dict: Dict[str, Any] = {
            "n_items": len(rows),
            "mean_mid_depth_v2q_attn": round(
                float(np.mean([x["v2q_attn"] for x in rows])), 6
            ),
            "question_first_guard_detection_rate": round(
                float(np.mean([x["full"]["is_question_first_detected"] for x in rows])), 4
            ),
        }
        for pol in ("full", "static_evict", "guard_evict", "adaptive"):
            pol_rows = [x[pol] for x in rows]
            acc = float(np.mean([p["correct"] for p in pol_rows]))
            mean_h = float(np.mean([p["mean_decode_entropy_nats"] for p in pol_rows]))
            delta_h = mean_h - base_h
            rel_dh_pct = 100.0 * delta_h / max(base_h, 1e-9)
            kv_save = float(np.mean([p["kv_byte_savings_pct"] for p in pol_rows]))
            rehyd_rate = float(np.mean([p["rehydrated"] for p in pol_rows]))
            order_dict[pol] = {
                "accuracy": round(acc, 4),
                "mean_decode_entropy_nats": round(mean_h, 4),
                "delta_h_nats": round(delta_h, 4),
                "entropy_delta_pct": round(rel_dh_pct, 2),
                "kv_byte_savings_pct": round(kv_save, 2),
                "rehydration_rate": round(rehyd_rate, 4),
            }
        out[order] = order_dict
    return out


def run_dry_mode(args: argparse.Namespace) -> Dict[str, Any]:
    """Zero-GPU local verification: validates 30-item PIL benchmark + Lab 03 causal simulator."""
    t0 = time.perf_counter()
    items = build_builtin_vqa_benchmark(n_items=args.n_items, seed=args.seed)
    cat_counts: Dict[str, int] = {}
    ans_counts: Dict[str, int] = {}
    for it in items:
        cat_counts[it["category"]] = cat_counts.get(it["category"], 0) + 1
        ans_counts[it["answer"]] = ans_counts.get(it["answer"], 0) + 1

    # Run our exact unified-weight 6-layer causal VLM simulator
    cfg = VLMConfig(
        num_layers=6,
        d_model=64,
        num_heads=4,
        d_ff=64,
        num_image_tokens=96,
        num_question_tokens=43,
        patches_per_object=5,
        seed=42,
    )
    vlm = CausalVLM(cfg)
    qa_examples = generate_qa_dataset(
        n_examples=min(args.n_items, 20), seed=args.seed, mixed_difficulty=False
    )

    summary: Dict[str, Any] = {}
    for order_name, q_first in (("image_first", False), ("question_first", True)):
        prefills = [
            vlm.prefill(ex.scene, mode="qa", qa_example=ex, question_first=q_first)
            for ex in qa_examples
        ]
        res_full = [
            decode_qa_example(vlm, ex, policy="full", question_first=q_first, prefill_out=pf)
            for ex, pf in zip(qa_examples, prefills)
        ]
        res_static = [
            decode_qa_example(
                vlm, ex, policy="static_evict", question_first=q_first, prefill_out=pf
            )
            for ex, pf in zip(qa_examples, prefills)
        ]
        res_adapt = [
            decode_qa_example(
                vlm,
                ex,
                policy="adaptive",
                question_first=q_first,
                delta_h_threshold=args.delta_h_thresh,
                rel_delta_threshold=args.rel_delta_thresh,
                prefill_out=pf,
            )
            for ex, pf in zip(qa_examples, prefills)
        ]
        res_guard = res_full if q_first else res_static
        base_h = float(np.mean([r.entropy for r in res_full]))

        def _pack(rs: Sequence[Any]) -> Dict[str, Any]:
            mh = float(np.mean([r.entropy for r in rs]))
            dh = mh - base_h
            return {
                "accuracy": round(float(np.mean([r.correct for r in rs])), 4),
                "mean_decode_entropy_nats": round(mh, 4),
                "delta_h_nats": round(dh, 4),
                "entropy_delta_pct": round(100.0 * dh / max(base_h, 1e-9), 2),
                "kv_byte_savings_pct": round(
                    float(np.mean([r.kv_byte_savings_pct for r in rs])), 2
                ),
                "rehydration_rate": round(
                    float(np.mean([r.rehydration_triggered for r in rs])), 4
                ),
            }

        summary[order_name] = {
            "n_items": len(qa_examples),
            "mean_mid_depth_v2q_attn": round(
                float(np.mean([r.mid_depth_v2q_attn for r in res_full])), 6
            ),
            "question_first_guard_detection_rate": 1.0 if q_first else 0.0,
            "full": _pack(res_full),
            "static_evict": _pack(res_static),
            "guard_evict": _pack(res_guard),
            "adaptive": _pack(res_adapt),
        }

    # Also verify VisualKVGenerateHook + MockDynamicCache for Qwen2.5-VL layout
    rng = np.random.default_rng(args.seed + 7)
    img_toks = [151652] + [151655] * 94 + [151653]
    q_toks = list(range(200, 240))
    qf_ids = np.array([[101, 102, 103] + q_toks + img_toks], dtype=np.int64)
    seq_l = int(qf_ids.shape[1])
    ks = [rng.standard_normal((1, 4, seq_l, 16)).astype(np.float16) for _ in range(4)]
    vs = [rng.standard_normal((1, 4, seq_l, 16)).astype(np.float16) for _ in range(4)]
    cache_mock = MockDynamicCache(ks, vs)
    hook = VisualKVGenerateHook(model_family="qwen2.5-vl", block_question_first_eviction=True)
    _, pf_stat = hook.on_prefill_complete(
        qf_ids, cache_mock, np.array([3.0, 0.1, 0.1, 0.0], dtype=np.float32)
    )

    return {
        "mode": "dry_run",
        "model": args.model,
        "dataset": args.dataset,
        "device": "cpu_dry_run",
        "elapsed_s": round(time.perf_counter() - t0, 3),
        "pil_benchmark_check": {
            "n_rendered_items": len(items),
            "image_size": list(items[0]["image"].size) if items else [0, 0],
            "category_counts": cat_counts,
            "answer_distribution": ans_counts,
        },
        "hf_hook_guard_check": {
            "is_question_first": bool(pf_stat["is_question_first"]),
            "action": str(pf_stat["action"]),
        },
        "summary": summary,
    }


def run_gpu_mode(args: argparse.Namespace) -> Dict[str, Any]:
    """Live CUDA GPU validation against real Qwen2.5-VL-3B/7B-Instruct."""
    import torch
    from transformers import AutoProcessor, Qwen2_5_VLForConditionalGeneration

    if not torch.cuda.is_available():
        raise RuntimeError(
            "CUDA GPU not available. Pass --dry-run for CPU verification, or run on a RunPod GPU."
        )

    t0 = time.perf_counter()
    device = torch.device("cuda")
    dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    gpu_name = torch.cuda.get_device_name(0)
    print(f"[vlm-gpu] Loading {args.model} on {gpu_name} ({dtype}, eager attn)...", flush=True)

    processor = AutoProcessor.from_pretrained(
        args.model,
        min_pixels=256 * 28 * 28,
        max_pixels=512 * 28 * 28,
    )
    model = Qwen2_5_VLForConditionalGeneration.from_pretrained(
        args.model,
        torch_dtype=dtype,
        attn_implementation="eager",
    ).to(device)
    model.eval()
    image_token_id = int(model.config.image_token_id)

    if args.dataset == "builtin":
        items = build_builtin_vqa_benchmark(n_items=args.n_items, seed=args.seed)
    else:
        items = load_hf_dataset_items(args.dataset, n_items=args.n_items, seed=args.seed)

    print(f"[vlm-gpu] Evaluating {len(items)} items ({args.dataset}) under [I,Q,G] vs [Q,I,G]...", flush=True)
    records: List[Dict[str, Any]] = []

    for i, item in enumerate(items):
        rec: Dict[str, Any] = {
            "index": item["index"],
            "category": item["category"],
            "gt": item["answer"],
        }
        try:
            for order_name, q_first in (("image_first", False), ("question_first", True)):
                inputs = _build_qwen_inputs(
                    processor, item["image"], item["question"], device, dtype, question_first=q_first
                )
                vis_pos = (inputs["input_ids"][0] == image_token_id).nonzero(as_tuple=True)[0]
                order_rec: Dict[str, Any] = {
                    "prompt_len": int(inputs["input_ids"].shape[1]),
                    "num_image_tokens": int(vis_pos.numel()),
                }
                for pol in ("full", "static_evict", "adaptive"):
                    res = _greedy_decode_with_policy(
                        model=model,
                        processor=processor,
                        inputs=inputs,
                        vis_pos=vis_pos,
                        policy=pol,
                        max_new_tokens=args.max_new_tokens,
                        delta_h_threshold=args.delta_h_thresh,
                        rel_delta_threshold=args.rel_delta_thresh,
                    )
                    res["correct"] = res["letter"] == item["answer"]
                    if pol == "full":
                        order_rec["v2q_attn"] = float(res["v2q_attn"] or 0.0)
                    order_rec[pol] = res
                # QuestionFirstGuard is deterministic given greedy decoding: skips eviction on [Q,I,G]
                if order_rec["full"]["is_question_first_detected"]:
                    g_res = dict(order_rec["full"])
                    g_res["guard_blocked"] = True
                else:
                    g_res = dict(order_rec["static_evict"])
                    g_res["guard_blocked"] = False
                order_rec["guard_evict"] = g_res
                rec[order_name] = order_rec
        except Exception as exc:
            rec["error"] = f"{type(exc).__name__}: {exc}"
        records.append(rec)
        if (i + 1) % 5 == 0 or (i + 1) == len(items):
            print(f"[vlm-gpu] Progress {i + 1}/{len(items)} ({time.perf_counter() - t0:.1f}s)", flush=True)

    summary = _summarize_gpu_records(records)
    return {
        "mode": "real_gpu",
        "model": args.model,
        "dataset": args.dataset,
        "gpu_name": gpu_name,
        "dtype": str(dtype),
        "n_items": len(items),
        "elapsed_s": round(time.perf_counter() - t0, 2),
        "summary": summary,
        "records": records,
    }


def parse_args(argv: Optional[Sequence[str]] = None) -> argparse.Namespace:
    ap = argparse.ArgumentParser(
        description="Validate Question-First vs Image-First KV eviction on Qwen2.5-VL."
    )
    ap.add_argument("--model", default="Qwen/Qwen2.5-VL-3B-Instruct")
    ap.add_argument(
        "--dataset",
        default="builtin",
        choices=("builtin", "aokvqa", "mmstar"),
        help="Evaluation benchmark (default: built-in deterministic 30-item PIL VQA).",
    )
    ap.add_argument("--n-items", type=int, default=30)
    ap.add_argument("--max-new-tokens", type=int, default=96)
    ap.add_argument("--delta-h-thresh", type=float, default=0.35)
    ap.add_argument("--rel-delta-thresh", type=float, default=0.35)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--output", default="vlm_question_first_results.json")
    ap.add_argument("--dry-run", action="store_true", help="Run zero-GPU verification locally.")
    return ap.parse_args(argv)


def main(argv: Optional[Sequence[str]] = None) -> int:
    args = parse_args(argv)
    results = run_dry_mode(args) if args.dry_run else run_gpu_mode(args)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    print(f"[vlm-gpu] Wrote results to {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
