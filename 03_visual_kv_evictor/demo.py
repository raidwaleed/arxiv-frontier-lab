from __future__ import annotations

"""
Runnable end-to-end benchmark & demonstration for Lab 03:
arXiv:2612.18988 ("Looking Without Seeing: Visual Grounding Is Frozen at the
Prompt in Vision-Language Models").

Exposes `run_demo() -> dict` (<5s) comparing:
  1. Option-based QA vs Dense Captioning under Full KV, Static Eviction, and
     Adaptive Entropy-Triggered Eviction.
  2. Training-free Blind-Survival Confidence AUROC (agreement + KL divergence).
  3. Untested Discussion Hypothesis: Question-First vs Image-First Prefill Ordering.
  4. Zero-torch-import HuggingFace DynamicCache adapter verification for
     Qwen2.5-VL, InternVL3, and LLaVA.
"""

import os
import sys
import time
from typing import Any, Dict, List

import numpy as np

_LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from adaptive_kv import (  # noqa: E402
    BlindSurvivalConfidenceScorer,
    CaptionDecodeResult,
    QADecodeResult,
    decode_caption_example,
    decode_qa_example,
)
from hf_adapter import (  # noqa: E402
    MODEL_SPECS,
    MockDynamicCache,
    VisualKVGenerateHook,
)
from vlm_simulator import (  # noqa: E402
    CausalVLM,
    VLMConfig,
    generate_caption_dataset,
    generate_qa_dataset,
)


def _summarize_qa(
    results: List[QADecodeResult],
    full_mean_entropy: float,
) -> Dict[str, Any]:
    mean_ent = float(np.mean([r.entropy for r in results]))
    ent_delta_pct = (
        100.0 * (mean_ent - full_mean_entropy) / max(full_mean_entropy, 1e-9)
    )
    return {
        "accuracy": round(float(np.mean([r.correct for r in results])), 4),
        "mean_entropy_nats": round(mean_ent, 4),
        "entropy_delta_pct": round(float(ent_delta_pct), 2),
        "kv_token_savings_pct": round(float(np.mean([r.kv_token_savings_pct for r in results])), 2),
        "kv_byte_savings_pct": round(float(np.mean([r.kv_byte_savings_pct for r in results])), 2),
        "rehydration_rate": round(float(np.mean([r.rehydration_triggered for r in results])), 4),
        "hallucination_warning_rate": round(
            float(np.mean([r.hallucination_warning for r in results])), 4
        ),
        "mid_depth_v2q_attn": round(float(np.mean([r.mid_depth_v2q_attn for r in results])), 4),
        "frozen_grounding_norm": round(
            float(np.mean([r.frozen_grounding_norm for r in results])), 4
        ),
    }


def _summarize_caption(
    results: List[CaptionDecodeResult],
    full_mean_entropy: float,
) -> Dict[str, Any]:
    mean_ent = float(np.mean([r.mean_entropy for r in results]))
    ent_delta_pct = (
        100.0 * (mean_ent - full_mean_entropy) / max(full_mean_entropy, 1e-9)
    )
    onset_steps = [r.onset_step for r in results if r.onset_step is not None]
    return {
        "object_recall": round(float(np.mean([r.recall for r in results])), 4),
        "hallucination_rate": round(float(np.mean([r.hallucination_rate for r in results])), 4),
        "mean_entropy_nats": round(mean_ent, 4),
        "entropy_delta_pct": round(float(ent_delta_pct), 2),
        "kv_token_savings_pct": round(float(np.mean([r.kv_token_savings_pct for r in results])), 2),
        "kv_byte_savings_pct": round(float(np.mean([r.kv_byte_savings_pct for r in results])), 2),
        "rehydration_rate": round(float(np.mean([r.rehydration_triggered for r in results])), 4),
        "hallucination_warning_rate": round(
            float(np.mean([r.hallucination_warning for r in results])), 4
        ),
        "mean_onset_step": round(float(np.mean(onset_steps)), 2) if onset_steps else None,
    }


def _verify_hf_adapters() -> Dict[str, Any]:
    """Run zero-torch-import smoke verification across Qwen2.5-VL, InternVL3, and LLaVA."""
    rng = np.random.default_rng(2026)
    summary: Dict[str, Any] = {}

    for family, spec in MODEL_SPECS.items():
        # Construct realistic 69% image-token prompt: 138 image + 62 text = 200 tokens
        n_img_body = 136 if spec.vision_start_id is not None else 138
        img_tokens: List[int] = []
        if spec.vision_start_id is not None:
            img_tokens.append(spec.vision_start_id)
        img_tokens.extend([spec.image_token_id] * n_img_body)
        if spec.vision_end_id is not None:
            img_tokens.append(spec.vision_end_id)

        prefix_tokens = [101, 102, 103, 104]
        question_tokens = list(range(200, 258))  # 58 trailing question tokens
        image_first_ids = np.array([prefix_tokens + img_tokens + question_tokens], dtype=np.int64)
        question_first_ids = np.array([prefix_tokens + question_tokens + img_tokens], dtype=np.int64)

        seq_len = image_first_ids.shape[1]
        # 4-layer mock DynamicCache [B=1, H=4, T=200, D=16]
        k_list = [rng.standard_normal((1, 4, seq_len, 16)).astype(np.float16) for _ in range(4)]
        v_list = [rng.standard_normal((1, 4, seq_len, 16)).astype(np.float16) for _ in range(4)]
        cache_if = MockDynamicCache(k_list, v_list)

        hook_if = VisualKVGenerateHook(model_family=family)
        sharp_logits = np.array([4.0, 0.2, 0.1, 0.0, -0.2, -0.3], dtype=np.float32)
        cache_if, pf_info = hook_if.on_prefill_complete(image_first_ids, cache_if, sharp_logits)

        # Simulate entropy spike during captioning decode -> triggers selective re-hydration
        flat_logits = np.array([0.2, 0.15, 0.1, 0.05, 0.0, -0.05], dtype=np.float32)
        cache_if, dec_info = hook_if.on_decode_step(1, flat_logits, cache_if)

        # Verify Question-First guard skips blind eviction
        cache_qf = MockDynamicCache(
            [k.copy() for k in k_list], [v.copy() for v in v_list]
        )
        hook_qf = VisualKVGenerateHook(model_family=family, block_question_first_eviction=True)
        _, qf_info = hook_qf.on_prefill_complete(question_first_ids, cache_qf, sharp_logits)

        summary[family] = {
            "prefill_byte_savings_pct": round(float(pf_info["byte_savings_pct"]), 2),
            "rehydrated_on_spike": bool(dec_info["rehydrated"]),
            "rehydrated_tokens": int(dec_info["rehydrated_tokens"]),
            "question_first_guard_blocked": bool(
                qf_info["action"] == "eviction_skipped_question_first_guard"
            ),
        }
    return summary


def run_demo(verbose: bool = True) -> Dict[str, Any]:
    """Execute all Lab 03 benchmarks and return structured JSON-safe results dict."""
    t0 = time.perf_counter()

    config = VLMConfig(
        num_layers=6,
        d_model=64,
        num_heads=4,
        d_ff=64,
        num_image_tokens=96,  # 96 / (96 + 43) = 69.06% image tokens
        num_question_tokens=43,
        patches_per_object=5,
        seed=42,
    )
    vlm = CausalVLM(config)

    # ------------------------------------------------------------------
    # 1. Option-based QA (Image-First) & Question-First Ordering Test
    # ------------------------------------------------------------------
    qa_examples = generate_qa_dataset(n_examples=20, seed=123, mixed_difficulty=False)

    # Pre-compute deterministic prefills once per ordering for exact paired comparison
    qa_prefills_if = [
        vlm.prefill(ex.scene, mode="qa", qa_example=ex, question_first=False)
        for ex in qa_examples
    ]
    qa_prefills_qf = [
        vlm.prefill(ex.scene, mode="qa", qa_example=ex, question_first=True)
        for ex in qa_examples
    ]

    qa_if_full = [
        decode_qa_example(vlm, ex, policy="full", question_first=False, prefill_out=pf)
        for ex, pf in zip(qa_examples, qa_prefills_if)
    ]
    qa_if_static = [
        decode_qa_example(vlm, ex, policy="static_evict", question_first=False, prefill_out=pf)
        for ex, pf in zip(qa_examples, qa_prefills_if)
    ]
    qa_if_adaptive = [
        decode_qa_example(vlm, ex, policy="adaptive", question_first=False, prefill_out=pf)
        for ex, pf in zip(qa_examples, qa_prefills_if)
    ]

    qa_qf_full = [
        decode_qa_example(vlm, ex, policy="full", question_first=True, prefill_out=pf)
        for ex, pf in zip(qa_examples, qa_prefills_qf)
    ]
    qa_qf_static = [
        decode_qa_example(vlm, ex, policy="static_evict", question_first=True, prefill_out=pf)
        for ex, pf in zip(qa_examples, qa_prefills_qf)
    ]
    qa_qf_adaptive = [
        decode_qa_example(vlm, ex, policy="adaptive", question_first=True, prefill_out=pf)
        for ex, pf in zip(qa_examples, qa_prefills_qf)
    ]

    qa_if_base_h = float(np.mean([r.entropy for r in qa_if_full]))
    qa_qf_base_h = float(np.mean([r.entropy for r in qa_qf_full]))

    qa_image_first_summary = {
        "full_kv": _summarize_qa(qa_if_full, qa_if_base_h),
        "static_eviction": _summarize_qa(qa_if_static, qa_if_base_h),
        "adaptive_eviction": _summarize_qa(qa_if_adaptive, qa_if_base_h),
    }
    qa_question_first_summary = {
        "full_kv": _summarize_qa(qa_qf_full, qa_qf_base_h),
        "static_eviction": _summarize_qa(qa_qf_static, qa_qf_base_h),
        "adaptive_eviction": _summarize_qa(qa_qf_adaptive, qa_qf_base_h),
    }

    # ------------------------------------------------------------------
    # 2. Dense Captioning (Image-First)
    # ------------------------------------------------------------------
    cap_examples = generate_caption_dataset(n_examples=15, seed=456)
    cap_prefills = [
        vlm.prefill(ex.scene, mode="caption", question_first=False)
        for ex in cap_examples
    ]
    cap_full = [
        decode_caption_example(vlm, ex, policy="full", prefill_out=pf)
        for ex, pf in zip(cap_examples, cap_prefills)
    ]
    cap_static = [
        decode_caption_example(vlm, ex, policy="static_evict", prefill_out=pf)
        for ex, pf in zip(cap_examples, cap_prefills)
    ]
    cap_adaptive = [
        decode_caption_example(vlm, ex, policy="adaptive", prefill_out=pf)
        for ex, pf in zip(cap_examples, cap_prefills)
    ]

    cap_base_h = float(np.mean([r.mean_entropy for r in cap_full]))
    captioning_summary = {
        "full_kv": _summarize_caption(cap_full, cap_base_h),
        "static_eviction": _summarize_caption(cap_static, cap_base_h),
        "adaptive_eviction": _summarize_caption(cap_adaptive, cap_base_h),
    }

    # ------------------------------------------------------------------
    # 3. Blind-Survival Confidence AUROC (Mixed-Difficulty QA)
    # ------------------------------------------------------------------
    mixed_qa = generate_qa_dataset(n_examples=40, seed=777, mixed_difficulty=True)
    scorer = BlindSurvivalConfidenceScorer()
    bs_raw = scorer.evaluate_dataset(vlm, mixed_qa, question_first=False)
    blind_survival_summary = {k: round(float(v), 4) for k, v in bs_raw.items()}

    # ------------------------------------------------------------------
    # 4. HuggingFace DynamicCache Adapter Verification
    # ------------------------------------------------------------------
    hf_adapter_summary = _verify_hf_adapters()

    elapsed_s = round(time.perf_counter() - t0, 3)

    results: Dict[str, Any] = {
        "paper": "arXiv:2612.18988",
        "title": "Looking Without Seeing: Visual Grounding Is Frozen at the Prompt in Vision-Language Models",
        "config": {
            "num_layers": config.num_layers,
            "d_model": config.d_model,
            "num_heads": config.num_heads,
            "num_image_tokens": config.num_image_tokens,
            "num_question_tokens": config.num_question_tokens,
            "image_prefill_fraction_pct": round(
                100.0 * config.num_image_tokens / (config.num_image_tokens + config.num_question_tokens),
                2,
            ),
        },
        "option_qa_image_first": qa_image_first_summary,
        "dense_captioning": captioning_summary,
        "question_first_hypothesis": {
            "image_first_qa": qa_image_first_summary,
            "question_first_qa": qa_question_first_summary,
        },
        "blind_survival_confidence": blind_survival_summary,
        "hf_adapter_verification": hf_adapter_summary,
        "runtime_seconds": elapsed_s,
    }

    if verbose:
        _print_report(results)

    return results


def _print_report(res: Dict[str, Any]) -> None:
    print("=" * 78)
    print("LAB 03: VISUAL KV EVICTOR & ONSET-LOCKED ENTROPY CONTROLLER (arXiv:2612.18988)")
    print("=" * 78)
    cfg = res["config"]
    print(
        f"Simulator: {cfg['num_layers']}L causal VLM | d={cfg['d_model']} | "
        f"{cfg['num_image_tokens']} img + {cfg['num_question_tokens']} text tokens "
        f"({cfg['image_prefill_fraction_pct']:.1f}% visual prefill)"
    )

    print("\n[1] REGIME COMPARISON: Option-based QA vs Dense Captioning (Image-First)")
    print("-" * 78)
    print(f"{'Task & Policy':<28} {'Acc/Rec':>8} {'Halluc':>8} {'H (dH%)':>15} {'KV Save':>9} {'Rehyd':>7}")
    print("-" * 78)
    for label, pol in [
        ("QA  | Full KV", res["option_qa_image_first"]["full_kv"]),
        ("QA  | Static Eviction", res["option_qa_image_first"]["static_eviction"]),
        ("QA  | Adaptive Eviction", res["option_qa_image_first"]["adaptive_eviction"]),
    ]:
        h_str = f"{pol['mean_entropy_nats']:.3f} ({pol['entropy_delta_pct']:+.1f}%)"
        print(
            f"{label:<28} {pol['accuracy']:>7.1%} {'  -':>8} {h_str:>15} "
            f"{pol['kv_byte_savings_pct']:>8.1f}% {pol['rehydration_rate']:>6.0%}"
        )
    print("-" * 78)
    for label, pol in [
        ("CAP | Full KV", res["dense_captioning"]["full_kv"]),
        ("CAP | Static Eviction", res["dense_captioning"]["static_eviction"]),
        ("CAP | Adaptive Eviction", res["dense_captioning"]["adaptive_eviction"]),
    ]:
        h_str = f"{pol['mean_entropy_nats']:.3f} ({pol['entropy_delta_pct']:+.1f}%)"
        print(
            f"{label:<28} {pol['object_recall']:>7.1%} {pol['hallucination_rate']:>7.1%} "
            f"{h_str:>15} {pol['kv_byte_savings_pct']:>8.1f}% {pol['rehydration_rate']:>6.0%}"
        )

    print("\n[2] TRAINING-FREE BLIND-SURVIVAL CONFIDENCE SCORER (Mixed-Difficulty QA)")
    print("-" * 78)
    bs = res["blind_survival_confidence"]
    print(
        f"  Sighted Accuracy : {bs['sighted_accuracy']:.1%} (N={int(bs['num_examples'])})\n"
        f"  Blind-Survival AUROC : {bs['blind_survival_auroc']:.4f}\n"
        f"  Mean KL(Sighted||Blinded): correct={bs['mean_kl_correct']:.5f} vs incorrect={bs['mean_kl_incorrect']:.5f}\n"
        f"  Sighted-Blinded Agreement: correct={bs['agreement_correct']:.1%} vs incorrect={bs['agreement_incorrect']:.1%}"
    )

    print("\n[3] UNTESTED DISCUSSION HYPOTHESIS: Question-First vs Image-First Ordering")
    print("-" * 78)
    imf = res["question_first_hypothesis"]["image_first_qa"]
    qf = res["question_first_hypothesis"]["question_first_qa"]
    print(
        f"  Image-First    [IMG, Q, GEN]: mid-depth V->Q attn={imf['full_kv']['mid_depth_v2q_attn']:.4f}, "
        f"frozen_norm={imf['full_kv']['frozen_grounding_norm']:.3f}\n"
        f"    -> Full KV acc={imf['full_kv']['accuracy']:.1%} | "
        f"Static Evict acc={imf['static_eviction']['accuracy']:.1%} (dH={imf['static_eviction']['entropy_delta_pct']:+.1f}%) | "
        f"Adaptive acc={imf['adaptive_eviction']['accuracy']:.1%} (KV save={imf['adaptive_eviction']['kv_byte_savings_pct']:.1f}%)"
    )
    print(
        f"  Question-First [Q, IMG, GEN]: mid-depth V->Q attn={qf['full_kv']['mid_depth_v2q_attn']:.4f}, "
        f"frozen_norm={qf['full_kv']['frozen_grounding_norm']:.3f}\n"
        f"    -> Full KV acc={qf['full_kv']['accuracy']:.1%} | "
        f"Static Evict acc={qf['static_eviction']['accuracy']:.1%} (dH={qf['static_eviction']['entropy_delta_pct']:+.1f}%) | "
        f"Adaptive acc={qf['adaptive_eviction']['accuracy']:.1%} (rehyd={qf['adaptive_eviction']['rehydration_rate']:.0%}, KV save={qf['adaptive_eviction']['kv_byte_savings_pct']:.1f}%)"
    )

    print("\n[4] HUGGINGFACE DYNAMICCACHE ADAPTER (Zero Top-Level Torch Imports)")
    print("-" * 78)
    for fam, info in res["hf_adapter_verification"].items():
        print(
            f"  {fam:<12}: prefill KV save={info['prefill_byte_savings_pct']:5.1f}% | "
            f"spike rehydration={info['rehydrated_on_spike']} ({info['rehydrated_tokens']} tok) | "
            f"QF guard={info['question_first_guard_blocked']}"
        )

    print("=" * 78)
    print(f"Completed in {res['runtime_seconds']:.3f}s")


if __name__ == "__main__":
    run_demo(verbose=True)
