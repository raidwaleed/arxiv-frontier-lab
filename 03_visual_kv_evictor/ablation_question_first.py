from __future__ import annotations

"""
Ready-to-run Question-First vs Image-First prefill ordering ablation script for
`Mahyar-GH79/looking-without-seeing` (arXiv:2612.18988).

Tests the paper's untested Discussion hypothesis:
  "A question-first order would let image tokens condition on the question...
   we have not tested it."

Modes:
  1. `--dry-run` (zero GPU / zero torch required):
       Runs the full paired `[IMG, Q, GEN]` vs `[Q, IMG, GEN]` ablation using
       `CausalVLM` + `adaptive_kv` + `HFDynamicCacheAdapter` (`MockDynamicCache`)
       across Qwen2.5-VL, InternVL3, and LLaVA prompt layouts.
  2. Live HuggingFace mode (without `--dry-run`):
       Lazily imports `torch` and `transformers`, loads the target VLM, runs
       paired Image-First and Question-First prompts under Full KV, Static
       Eviction, and Adaptive Entropy-Triggered Eviction + QuestionFirstGuard,
       and emits the identical JSON schema.

Zero top-level `torch` or `transformers` imports; Python 3.9.6 compatible.
"""

import argparse
import json
import os
import sys
import time
from typing import Any, Dict, List, Optional, Sequence

import numpy as np

_LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from adaptive_kv import QADecodeResult, decode_qa_example  # noqa: E402
from hf_adapter import (  # noqa: E402
    MODEL_SPECS,
    MockDynamicCache,
    VisualKVGenerateHook,
)
from vlm_simulator import (  # noqa: E402
    CausalVLM,
    VLMConfig,
    generate_qa_dataset,
    shannon_entropy,
    softmax,
)


DEFAULT_MODEL_IDS: Dict[str, str] = {
    "qwen2.5-vl": "Qwen/Qwen2.5-VL-7B-Instruct",
    "internvl3": "OpenGVLab/InternVL3-8B",
    "llava": "llava-hf/llava-1.5-7b-hf",
}


def _summarize_qa_policy(
    results: Sequence[QADecodeResult],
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
        "kv_token_savings_pct": round(
            float(np.mean([r.kv_token_savings_pct for r in results])), 2
        ),
        "kv_byte_savings_pct": round(
            float(np.mean([r.kv_byte_savings_pct for r in results])), 2
        ),
        "rehydration_rate": round(
            float(np.mean([r.rehydration_triggered for r in results])), 4
        ),
        "hallucination_warning_rate": round(
            float(np.mean([r.hallucination_warning for r in results])), 4
        ),
        "mid_depth_v2q_attn": round(
            float(np.mean([r.mid_depth_v2q_attn for r in results])), 4
        ),
        "frozen_grounding_norm": round(
            float(np.mean([r.frozen_grounding_norm for r in results])), 4
        ),
    }


def _run_hf_mock_family_check(
    families: Sequence[str],
    delta_h_threshold: float,
    rehydrate_ratio: float,
    seed: int,
) -> Dict[str, Any]:
    """
    Validate `VisualKVGenerateHook` + `MockDynamicCache` on both Image-First
    and Question-First token layouts for the requested VLM family/families.
    """
    rng = np.random.default_rng(seed + 2026)
    out: Dict[str, Any] = {}

    for family in families:
        spec = MODEL_SPECS[family]
        # 96 image tokens + 43 text tokens = 139 total (69.06% image tokens)
        n_img_body = 94 if spec.vision_start_id is not None else 96
        img_tokens: List[int] = []
        if spec.vision_start_id is not None:
            img_tokens.append(spec.vision_start_id)
        img_tokens.extend([spec.image_token_id] * n_img_body)
        if spec.vision_end_id is not None:
            img_tokens.append(spec.vision_end_id)

        prefix_tokens = [101, 102, 103]
        question_tokens = list(range(200, 240))  # 40 question tokens
        image_first_ids = np.array(
            [prefix_tokens + img_tokens + question_tokens], dtype=np.int64
        )
        question_first_ids = np.array(
            [prefix_tokens + question_tokens + img_tokens], dtype=np.int64
        )
        seq_len = int(image_first_ids.shape[1])

        ks = [rng.standard_normal((1, 4, seq_len, 16)).astype(np.float16) for _ in range(4)]
        vs = [rng.standard_normal((1, 4, seq_len, 16)).astype(np.float16) for _ in range(4)]

        sharp_logits = np.array([3.2, 0.2, 0.1, 0.0], dtype=np.float32)
        flat_logits = np.array([0.1, 0.05, 0.0, -0.05], dtype=np.float32)

        # 1. Image-First: post-prefill eviction succeeds (~69% savings), QA stays quiet
        cache_if = MockDynamicCache([k.copy() for k in ks], [v.copy() for v in vs])
        hook_if = VisualKVGenerateHook(
            model_family=family,
            delta_h_threshold=delta_h_threshold,
            rel_delta_threshold=delta_h_threshold,
            rehydrate_top_k_ratio=rehydrate_ratio,
            block_question_first_eviction=True,
        )
        cache_if, pf_if = hook_if.on_prefill_complete(image_first_ids, cache_if, sharp_logits)
        # Mild +7% entropy shift (frozen grounding intact) -> no rehydration
        mild_logits = np.array([3.05, 0.2, 0.1, 0.0], dtype=np.float32)
        cache_if, dec_if = hook_if.on_decode_step(1, mild_logits, cache_if)

        # 2. Question-First WITH guard enabled -> blocks blind eviction upfront
        cache_qf_guard = MockDynamicCache([k.copy() for k in ks], [v.copy() for v in vs])
        hook_qf_guard = VisualKVGenerateHook(
            model_family=family,
            delta_h_threshold=delta_h_threshold,
            rel_delta_threshold=delta_h_threshold,
            rehydrate_top_k_ratio=rehydrate_ratio,
            block_question_first_eviction=True,
        )
        cache_qf_guard, pf_qf_guard = hook_qf_guard.on_prefill_complete(
            question_first_ids, cache_qf_guard, sharp_logits
        )

        # 3. Question-First WITHOUT guard (unguarded eviction + adaptive rescue on spike)
        cache_qf_adapt = MockDynamicCache([k.copy() for k in ks], [v.copy() for v in vs])
        hook_qf_adapt = VisualKVGenerateHook(
            model_family=family,
            delta_h_threshold=delta_h_threshold,
            rel_delta_threshold=delta_h_threshold,
            rehydrate_top_k_ratio=rehydrate_ratio,
            block_question_first_eviction=False,
        )
        cache_qf_adapt, pf_qf_adapt = hook_qf_adapt.on_prefill_complete(
            question_first_ids, cache_qf_adapt, sharp_logits
        )
        cache_qf_adapt, dec_qf_adapt = hook_qf_adapt.on_decode_step(1, flat_logits, cache_qf_adapt)

        out[family] = {
            "model_id": DEFAULT_MODEL_IDS[family],
            "image_first": {
                "prefill_byte_savings_pct": round(float(pf_if["byte_savings_pct"]), 2),
                "evicted_tokens": int(pf_if["evicted_tokens"]),
                "false_rehydration_triggered": bool(dec_if["rehydrated"]),
                "active_seq_len_after_decode": int(cache_if.get_seq_length()),
            },
            "question_first_with_guard": {
                "guard_blocked_eviction": bool(
                    pf_qf_guard["action"] == "eviction_skipped_question_first_guard"
                ),
                "is_question_first_detected": bool(pf_qf_guard["is_question_first"]),
                "active_seq_len_preserved": int(cache_qf_guard.get_seq_length()),
            },
            "question_first_unguarded_adaptive": {
                "initial_byte_savings_pct": round(float(pf_qf_adapt["byte_savings_pct"]), 2),
                "rehydrated_on_entropy_spike": bool(dec_qf_adapt["rehydrated"]),
                "rehydrated_tokens": int(dec_qf_adapt["rehydrated_tokens"]),
                "hallucination_warning": bool(dec_qf_adapt["hallucination_warning"]),
                "active_seq_len_after_rehydration": int(cache_qf_adapt.get_seq_length()),
            },
        }
    return out


def _run_dry_ablation(
    families: Sequence[str],
    n_examples: int,
    seed: int,
    delta_h_threshold: float,
    rehydrate_ratio: float,
) -> Dict[str, Any]:
    """Run paired Image-First vs Question-First ablation using CausalVLM + MockDynamicCache."""
    t0 = time.perf_counter()

    config = VLMConfig(
        num_layers=6,
        d_model=64,
        num_heads=4,
        d_ff=64,
        num_image_tokens=96,
        num_question_tokens=43,
        patches_per_object=5,
        seed=42,
    )
    vlm = CausalVLM(config)
    qa_examples = generate_qa_dataset(n_examples=n_examples, seed=seed, mixed_difficulty=False)

    prefills_if = [
        vlm.prefill(ex.scene, mode="qa", qa_example=ex, question_first=False)
        for ex in qa_examples
    ]
    prefills_qf = [
        vlm.prefill(ex.scene, mode="qa", qa_example=ex, question_first=True)
        for ex in qa_examples
    ]

    if_full = [
        decode_qa_example(
            vlm, ex, policy="full", question_first=False, prefill_out=pf
        )
        for ex, pf in zip(qa_examples, prefills_if)
    ]
    if_static = [
        decode_qa_example(
            vlm, ex, policy="static_evict", question_first=False, prefill_out=pf
        )
        for ex, pf in zip(qa_examples, prefills_if)
    ]
    if_adaptive = [
        decode_qa_example(
            vlm,
            ex,
            policy="adaptive",
            question_first=False,
            delta_h_threshold=delta_h_threshold,
            rel_delta_threshold=delta_h_threshold,
            rehydrate_top_k_ratio=rehydrate_ratio,
            prefill_out=pf,
        )
        for ex, pf in zip(qa_examples, prefills_if)
    ]

    qf_full = [
        decode_qa_example(
            vlm, ex, policy="full", question_first=True, prefill_out=pf
        )
        for ex, pf in zip(qa_examples, prefills_qf)
    ]
    qf_static = [
        decode_qa_example(
            vlm, ex, policy="static_evict", question_first=True, prefill_out=pf
        )
        for ex, pf in zip(qa_examples, prefills_qf)
    ]
    qf_adaptive = [
        decode_qa_example(
            vlm,
            ex,
            policy="adaptive",
            question_first=True,
            delta_h_threshold=delta_h_threshold,
            rel_delta_threshold=delta_h_threshold,
            rehydrate_top_k_ratio=rehydrate_ratio,
            prefill_out=pf,
        )
        for ex, pf in zip(qa_examples, prefills_qf)
    ]

    if_base_h = float(np.mean([r.entropy for r in if_full]))
    qf_base_h = float(np.mean([r.entropy for r in qf_full]))

    image_first_summary = {
        "full_kv": _summarize_qa_policy(if_full, if_base_h),
        "static_eviction": _summarize_qa_policy(if_static, if_base_h),
        "adaptive_eviction": _summarize_qa_policy(if_adaptive, if_base_h),
    }
    question_first_summary = {
        "full_kv": _summarize_qa_policy(qf_full, qf_base_h),
        "static_eviction": _summarize_qa_policy(qf_static, qf_base_h),
        "adaptive_eviction": _summarize_qa_policy(qf_adaptive, qf_base_h),
    }

    hf_checks = _run_hf_mock_family_check(
        families=families,
        delta_h_threshold=delta_h_threshold,
        rehydrate_ratio=rehydrate_ratio,
        seed=seed,
    )

    # Quantitative causal-proof assertions summary
    causal_proof = {
        "image_first_v2q_attn": image_first_summary["full_kv"]["mid_depth_v2q_attn"],
        "question_first_v2q_attn": question_first_summary["full_kv"]["mid_depth_v2q_attn"],
        "image_first_frozen_norm": image_first_summary["full_kv"]["frozen_grounding_norm"],
        "question_first_frozen_norm": question_first_summary["full_kv"]["frozen_grounding_norm"],
        "static_eviction_accuracy_drop_pp": round(
            100.0
            * (
                image_first_summary["static_eviction"]["accuracy"]
                - question_first_summary["static_eviction"]["accuracy"]
            ),
            2,
        ),
        "adaptive_recovery_accuracy_gain_pp": round(
            100.0
            * (
                question_first_summary["adaptive_eviction"]["accuracy"]
                - question_first_summary["static_eviction"]["accuracy"]
            ),
            2,
        ),
    }

    return {
        "mode": "dry_run",
        "paper": "arXiv:2612.18988",
        "upstream_repo": "Mahyar-GH79/looking-without-seeing",
        "n_examples": n_examples,
        "seed": seed,
        "config": {
            "num_layers": config.num_layers,
            "d_model": config.d_model,
            "num_heads": config.num_heads,
            "num_image_tokens": config.num_image_tokens,
            "num_question_tokens": config.num_question_tokens,
            "image_prefill_fraction_pct": round(
                100.0
                * config.num_image_tokens
                / (config.num_image_tokens + config.num_question_tokens),
                2,
            ),
            "delta_h_threshold": delta_h_threshold,
            "rehydrate_top_k_ratio": rehydrate_ratio,
        },
        "image_first_qa": image_first_summary,
        "question_first_qa": question_first_summary,
        "causal_proof_summary": causal_proof,
        "hf_adapter_checks": hf_checks,
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }


def _run_hf_live_ablation(
    model_family: str,
    model_id: str,
    delta_h_threshold: float,
    rehydrate_ratio: float,
    prompts_path: Optional[str] = None,
) -> Dict[str, Any]:
    """
    Live HuggingFace ablation runner for Qwen2.5-VL / InternVL3 / LLaVA.
    Lazily imports `torch`, `transformers`, and `PIL` ONLY when invoked without
    `--dry-run`.
    """
    try:
        import torch  # type: ignore[import-not-found]
        from PIL import Image  # type: ignore[import-not-found]
        from transformers import (  # type: ignore[import-not-found]
            AutoModelForVision2Seq,
            AutoProcessor,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Live HuggingFace mode requires `torch`, `transformers`, and `Pillow`. "
            "Pass `--dry-run` to execute the zero-GPU simulator + MockDynamicCache ablation."
        ) from exc

    t0 = time.perf_counter()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    dtype = torch.bfloat16 if device == "cuda" else torch.float32

    processor = AutoProcessor.from_pretrained(model_id, trust_remote_code=True)
    model = AutoModelForVision2Seq.from_pretrained(
        model_id,
        torch_dtype=dtype,
        device_map="auto" if device == "cuda" else None,
        trust_remote_code=True,
    )
    model.eval()

    # Load user JSONL prompts or build a minimal synthetic RGB sanity prompt
    samples: List[Dict[str, Any]] = []
    if prompts_path is not None:
        with open(prompts_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    samples.append(json.loads(line))
    else:
        samples.append(
            {
                "image": Image.fromarray(
                    np.full((224, 224, 3), fill_value=[200, 40, 40], dtype=np.uint8)
                ),
                "question": "What dominant color is shown? Options: (A) Red (B) Blue (C) Green (D) Yellow. Answer:",
                "answer": "A",
            }
        )

    def _eval_ordering(question_first: bool, policy: str) -> Dict[str, Any]:
        entropies: List[float] = []
        savings: List[float] = []
        rehyd_flags: List[bool] = []
        guard_flags: List[bool] = []

        for sample in samples:
            img = (
                Image.open(sample["image_path"]).convert("RGB")
                if "image_path" in sample
                else sample["image"]
            )
            q_text = sample["question"]
            if question_first:
                text = f"{q_text}\n<image>\n"
            else:
                text = f"<image>\n{q_text}"

            inputs = processor(text=text, images=img, return_tensors="pt").to(model.device)
            with torch.no_grad():
                pf_out = model(**inputs, use_cache=True)
                pkv = pf_out.past_key_values
                pf_logits = pf_out.logits[:, -1, :]

                hook = VisualKVGenerateHook(
                    model_family=model_family,
                    delta_h_threshold=delta_h_threshold,
                    rel_delta_threshold=delta_h_threshold,
                    rehydrate_top_k_ratio=rehydrate_ratio,
                    block_question_first_eviction=(policy == "adaptive_guarded"),
                )

                if policy == "full":
                    savings.append(0.0)
                    rehyd_flags.append(False)
                    guard_flags.append(False)
                else:
                    pkv, pf_info = hook.on_prefill_complete(
                        inputs["input_ids"], pkv, pf_logits
                    )
                    savings.append(float(pf_info.get("byte_savings_pct", 0.0)))
                    guard_flags.append(
                        pf_info.get("action") == "eviction_skipped_question_first_guard"
                    )

                next_tok = torch.argmax(pf_logits, dim=-1, keepdim=True)
                dec_out = model(input_ids=next_tok, past_key_values=pkv, use_cache=True)
                dec_logits = dec_out.logits[0, -1, :].detach().float().cpu().numpy()
                ent = shannon_entropy(softmax(dec_logits))

                rehydrated = False
                if policy in ("adaptive", "adaptive_guarded") and not guard_flags[-1]:
                    pkv, dec_info = hook.on_decode_step(1, dec_logits, dec_out.past_key_values)
                    rehydrated = bool(dec_info["rehydrated"])
                rehyd_flags.append(rehydrated)
                entropies.append(ent)

        return {
            "mean_entropy_nats": round(float(np.mean(entropies)), 4),
            "kv_byte_savings_pct": round(float(np.mean(savings)), 2),
            "rehydration_rate": round(float(np.mean(rehyd_flags)), 4),
            "guard_blocked_rate": round(float(np.mean(guard_flags)), 4),
        }

    return {
        "mode": "hf_live",
        "paper": "arXiv:2612.18988",
        "model_family": model_family,
        "model_id": model_id,
        "n_examples": len(samples),
        "image_first_qa": {
            "full_kv": _eval_ordering(False, "full"),
            "static_eviction": _eval_ordering(False, "static"),
            "adaptive_eviction": _eval_ordering(False, "adaptive_guarded"),
        },
        "question_first_qa": {
            "full_kv": _eval_ordering(True, "full"),
            "static_eviction": _eval_ordering(True, "static"),
            "adaptive_guarded": _eval_ordering(True, "adaptive_guarded"),
            "adaptive_unguarded": _eval_ordering(True, "adaptive"),
        },
        "runtime_seconds": round(time.perf_counter() - t0, 3),
    }


def run_ablation(
    dry_run: bool = True,
    model_family: str = "all",
    model_id: Optional[str] = None,
    n_examples: int = 20,
    seed: int = 123,
    delta_h_threshold: float = 0.35,
    rehydrate_ratio: float = 0.28,
    prompts_path: Optional[str] = None,
) -> Dict[str, Any]:
    """Programmatic entrypoint for Question-First vs Image-First ablation."""
    if dry_run:
        if model_family == "all":
            families: List[str] = list(MODEL_SPECS.keys())
        elif model_family.lower() in MODEL_SPECS:
            families = [model_family.lower()]
        else:
            raise ValueError(
                f"Unknown model_family '{model_family}'. "
                f"Choose from 'all' or {sorted(MODEL_SPECS.keys())}."
            )
        return _run_dry_ablation(
            families=families,
            n_examples=n_examples,
            seed=seed,
            delta_h_threshold=delta_h_threshold,
            rehydrate_ratio=rehydrate_ratio,
        )

    fam_key = "qwen2.5-vl" if model_family == "all" else model_family.lower()
    if fam_key not in MODEL_SPECS:
        raise ValueError(f"Unknown model_family '{model_family}'.")
    resolved_model_id = model_id or DEFAULT_MODEL_IDS[fam_key]
    return _run_hf_live_ablation(
        model_family=fam_key,
        model_id=resolved_model_id,
        delta_h_threshold=delta_h_threshold,
        rehydrate_ratio=rehydrate_ratio,
        prompts_path=prompts_path,
    )


def _build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=(
            "Question-First vs Image-First prefill ordering ablation for "
            "arXiv:2612.18988 (Mahyar-GH79/looking-without-seeing)."
        )
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Run zero-GPU ablation via CausalVLM simulator + MockDynamicCache.",
    )
    parser.add_argument(
        "--model-family",
        type=str,
        default="all",
        choices=["all", "qwen2.5-vl", "internvl3", "llava"],
        help="Target VLM family (default: all in --dry-run, qwen2.5-vl in live mode).",
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Optional HuggingFace model repo ID override for live mode.",
    )
    parser.add_argument(
        "--prompts-jsonl",
        type=str,
        default=None,
        help="Optional JSONL file of {image_path, question, answer} records for live mode.",
    )
    parser.add_argument(
        "--n-examples",
        type=int,
        default=20,
        help="Number of paired QA examples for --dry-run (default: 20).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=123,
        help="Random seed for paired QA dataset generation (default: 123).",
    )
    parser.add_argument(
        "--delta-h-threshold",
        type=float,
        default=0.35,
        help="Onset-Locked Entropy Controller Delta_H threshold (default: 0.35).",
    )
    parser.add_argument(
        "--rehydrate-ratio",
        type=float,
        default=0.28,
        help="Top-k salient image patch fraction restored on entropy spike (default: 0.28).",
    )
    parser.add_argument(
        "--output",
        type=str,
        default=None,
        help="Optional path to write JSON results.",
    )
    parser.add_argument(
        "--quiet",
        action="store_true",
        help="Suppress JSON stdout dump (useful with --output).",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = _build_arg_parser()
    args = parser.parse_args(argv)
    results = run_ablation(
        dry_run=args.dry_run,
        model_family=args.model_family,
        model_id=args.model_id,
        n_examples=args.n_examples,
        seed=args.seed,
        delta_h_threshold=args.delta_h_threshold,
        rehydrate_ratio=args.rehydrate_ratio,
        prompts_path=args.prompts_jsonl,
    )
    payload = json.dumps(results, indent=2)
    if args.output:
        with open(args.output, "w", encoding="utf-8") as f:
            f.write(payload + "\n")
    if not args.quiet:
        print(payload)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
