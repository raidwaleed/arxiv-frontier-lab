from __future__ import annotations

"""
Comprehensive unittest suite for Lab 03 (`03_visual_kv_evictor`):
arXiv:2612.18988 ("Looking Without Seeing: Visual Grounding Is Frozen at the
Prompt in Vision-Language Models").
"""

import ast
import json
import os
import subprocess
import sys
import tempfile
import time
import unittest
from types import SimpleNamespace

import numpy as np

_LAB_DIR = os.path.dirname(os.path.abspath(__file__))
if _LAB_DIR not in sys.path:
    sys.path.insert(0, _LAB_DIR)

from ablation_question_first import run_ablation  # noqa: E402
from adaptive_kv import (  # noqa: E402
    BlindSurvivalConfidenceScorer,
    OnsetLockedEntropyController,
    PostPrefillImageKVEvictor,
    compute_auroc,
    decode_caption_example,
    decode_qa_example,
)
from demo import run_demo  # noqa: E402
from hf_adapter import (  # noqa: E402
    MODEL_SPECS,
    HFDynamicCacheAdapter,
    MockDynamicCache,
    VisualKVGenerateHook,
    VisualTokenSpanLocator,
)
from vlm_simulator import (  # noqa: E402
    CausalVLM,
    VLMConfig,
    generate_caption_dataset,
    generate_qa_dataset,
    kl_divergence,
    shannon_entropy,
    softmax,
)


class TestStaticHygiene(unittest.TestCase):
    """Verify Python 3.9.6 compatibility and zero forbidden top-level imports."""

    def test_future_annotations_and_no_forbidden_top_level_imports(self) -> None:
        forbidden = {"torch", "transformers", "pytest", "sklearn"}
        py_files = [
            "vlm_simulator.py",
            "adaptive_kv.py",
            "hf_adapter.py",
            "ablation_question_first.py",
            "demo.py",
            "test_lab.py",
        ]
        for fname in py_files:
            path = os.path.join(_LAB_DIR, fname)
            with open(path, "r", encoding="utf-8") as f:
                source = f.read()
            tree = ast.parse(source, filename=fname)

            # Verify `from __future__ import annotations` at top
            has_future = any(
                isinstance(node, ast.ImportFrom)
                and node.module == "__future__"
                and any(alias.name == "annotations" for alias in node.names)
                for node in tree.body[:4]
            )
            self.assertTrue(has_future, f"{fname} missing `from __future__ import annotations`")

            # Verify zero forbidden top-level imports
            for node in tree.body:
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        self.assertNotIn(root, forbidden, f"Forbidden top-level import {root} in {fname}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    self.assertNotIn(root, forbidden, f"Forbidden top-level from-import {root} in {fname}")


class TestCausalVLMSimulator(unittest.TestCase):
    """Verify mathematical faithfulness of causal attention, KV caching, and regimes."""

    def setUp(self) -> None:
        self.config = VLMConfig(
            num_layers=6,
            d_model=64,
            num_heads=4,
            d_ff=64,
            num_image_tokens=96,
            num_question_tokens=43,
            patches_per_object=5,
            seed=42,
        )
        self.vlm = CausalVLM(self.config)

    def test_causal_mask_zeroes_future_attention(self) -> None:
        """Strictly verify causal mask: position i NEVER attends to j > i."""
        qa = generate_qa_dataset(1, seed=10)[0]
        img_x, _, _ = self.vlm._encode_image_patches(qa.scene)
        q_x, _ = self.vlm._encode_qa_question(qa)
        X = np.concatenate([img_x, q_x], axis=0)
        h = X
        for layer in self.vlm.layers:
            h, _, _, attn = layer.forward_prefill(h, return_attn=True)
            self.assertIsNotNone(attn)
            assert attn is not None
            upper = np.triu(attn, k=1)
            self.assertLess(float(np.max(np.abs(upper))), 1e-7)
            row_sums = np.sum(attn, axis=-1)
            np.testing.assert_allclose(row_sums, np.ones_like(row_sums), atol=1e-5)

    def test_kv_cache_matches_uncached_full_forward_pass(self) -> None:
        """Incremental KV-cached decode must match full uncached sequence pass exactly."""
        qa = generate_qa_dataset(1, seed=99)[0]
        for qf in (False, True):
            pf = self.vlm.prefill(qa.scene, mode="qa", qa_example=qa, question_first=qf)
            x_dec = self.vlm.build_decode_token(qa.target_region, mode="qa")
            logits_cached, _, _ = self.vlm.decode_step(
                x_dec, pf.kv_cache.clone(), commit_to_cache=True
            )

            img_x, _, _ = self.vlm._encode_image_patches(qa.scene)
            q_x, _ = self.vlm._encode_qa_question(qa)
            X_prefix = np.concatenate([q_x, img_x], axis=0) if qf else np.concatenate([img_x, q_x], axis=0)
            X_full = np.concatenate([X_prefix, x_dec], axis=0)
            logits_uncached = self.vlm.forward_full_sequence_uncached(X_full)[-1]

            np.testing.assert_allclose(logits_cached, logits_uncached, atol=1e-4, rtol=1e-4)

    def test_multi_step_caption_kv_cache_equivalence(self) -> None:
        """Multi-step incremental caption decode matches full uncached forward pass."""
        cap = generate_caption_dataset(1, seed=55)[0]
        pf = self.vlm.prefill(cap.scene, mode="caption", question_first=False)
        kv = pf.kv_cache.clone()
        img_x, _, _ = self.vlm._encode_image_patches(cap.scene)
        q_x, _ = self.vlm._encode_caption_prompt()
        X_running = np.concatenate([img_x, q_x], axis=0)

        prev: list[int] = []
        for reg in cap.target_regions[:3]:
            x_dec = self.vlm.build_decode_token(reg, mode="caption", prev_object_ids=prev)
            logits_cached, probs, _ = self.vlm.decode_step(x_dec, kv, commit_to_cache=True)
            X_running = np.concatenate([X_running, x_dec], axis=0)
            logits_uncached = self.vlm.forward_full_sequence_uncached(X_running)[-1]
            np.testing.assert_allclose(logits_cached, logits_uncached, atol=1e-4, rtol=1e-4)
            prev.append(int(np.argmax(probs)))

    def test_qa_regime_survives_decode_blinding(self) -> None:
        """Option-based QA (Image-First): blinding preserves accuracy and raises entropy ~+6%."""
        qas = generate_qa_dataset(16, seed=123, mixed_difficulty=False)
        res_full = [decode_qa_example(self.vlm, ex, policy="full", question_first=False) for ex in qas]
        res_blind = [
            decode_qa_example(self.vlm, ex, policy="static_evict", question_first=False) for ex in qas
        ]
        acc_full = float(np.mean([r.correct for r in res_full]))
        acc_blind = float(np.mean([r.correct for r in res_blind]))
        h_full = float(np.mean([r.entropy for r in res_full]))
        h_blind = float(np.mean([r.entropy for r in res_blind]))
        rel_delta_pct = 100.0 * (h_blind - h_full) / h_full

        self.assertGreaterEqual(acc_full, 0.90)
        self.assertGreaterEqual(acc_blind, 0.90)
        self.assertLessEqual(abs(acc_full - acc_blind), 0.05)
        self.assertGreater(rel_delta_pct, 2.0)
        self.assertLess(rel_delta_pct, 15.0)  # Near paper's ~+6%
        self.assertGreater(float(np.mean([r.mid_depth_v2q_attn for r in res_full])), 0.90)
        self.assertGreater(float(np.mean([r.frozen_grounding_norm for r in res_full])), 1.0)

    def test_dense_captioning_breaks_under_static_blinding(self) -> None:
        """Dense Captioning: blinding spikes entropy >+50% and surges hallucination rate."""
        caps = generate_caption_dataset(12, seed=456)
        res_full = [decode_caption_example(self.vlm, ex, policy="full") for ex in caps]
        res_blind = [decode_caption_example(self.vlm, ex, policy="static_evict") for ex in caps]

        h_full = float(np.mean([r.mean_entropy for r in res_full]))
        h_blind = float(np.mean([r.mean_entropy for r in res_blind]))
        rel_delta_pct = 100.0 * (h_blind - h_full) / h_full
        hall_full = float(np.mean([r.hallucination_rate for r in res_full]))
        hall_blind = float(np.mean([r.hallucination_rate for r in res_blind]))

        self.assertGreater(rel_delta_pct, 50.0)
        self.assertLess(hall_full, 0.10)
        self.assertGreater(hall_blind, 0.40)

    def test_question_first_hypothesis_breaks_qa_freezing(self) -> None:
        """
        Untested Discussion Hypothesis: under `question_first=True`, causal mask
        blocks visual->question freezing (`v2q_attn == 0.0`, `frozen_norm == 0.0`),
        so Full KV remains accurate while Static Eviction collapses QA accuracy.
        """
        qas = generate_qa_dataset(16, seed=123, mixed_difficulty=False)
        res_full = [decode_qa_example(self.vlm, ex, policy="full", question_first=True) for ex in qas]
        res_blind = [
            decode_qa_example(self.vlm, ex, policy="static_evict", question_first=True) for ex in qas
        ]
        res_adapt = [
            decode_qa_example(self.vlm, ex, policy="adaptive", question_first=True) for ex in qas
        ]

        # Exact zero visual->question attention and zero frozen grounding norm
        self.assertAlmostEqual(float(np.mean([r.mid_depth_v2q_attn for r in res_full])), 0.0, places=6)
        self.assertAlmostEqual(float(np.mean([r.frozen_grounding_norm for r in res_full])), 0.0, places=6)

        # Full KV succeeds; Static Eviction collapses toward 25% chance; Adaptive rescues!
        self.assertGreaterEqual(float(np.mean([r.correct for r in res_full])), 0.90)
        self.assertLessEqual(float(np.mean([r.correct for r in res_blind])), 0.45)
        self.assertGreaterEqual(float(np.mean([r.correct for r in res_adapt])), 0.90)
        self.assertGreaterEqual(float(np.mean([r.rehydration_triggered for r in res_adapt])), 0.90)


class TestAdaptiveKVAndScorer(unittest.TestCase):
    """Verify PostPrefillImageKVEvictor, OnsetLockedEntropyController, and Blind-Survival AUROC."""

    def setUp(self) -> None:
        self.vlm = CausalVLM(VLMConfig(num_image_tokens=138, num_question_tokens=62, patches_per_object=6))

    def test_evictor_exact_token_and_byte_savings(self) -> None:
        """Evictor physically shrinks KV arrays by exact ~69% and supports selective re-hydration."""
        qa = generate_qa_dataset(1, seed=7)[0]
        pf = self.vlm.prefill(qa.scene, mode="qa", qa_example=qa, question_first=False)
        full_bytes = pf.kv_cache.nbytes
        full_tokens = pf.kv_cache.seq_len
        self.assertEqual(full_tokens, 200)

        evictor = PostPrefillImageKVEvictor(rehydrate_top_k_ratio=0.25)
        active_kv, stats = evictor.evict(pf.kv_cache)

        self.assertEqual(active_kv.seq_len, 62)
        self.assertEqual(active_kv.num_image_tokens, 0)
        self.assertAlmostEqual(stats.prefill_token_savings_pct, 69.0, places=2)
        self.assertAlmostEqual(stats.prefill_byte_savings_pct, 69.0, places=2)
        self.assertLess(active_kv.nbytes, full_bytes)
        self.assertEqual(active_kv.nbytes, stats.active_bytes_after_eviction)

        # Selective re-hydration restores top 25% of 138 = 35 salient image patches
        rehyd_kv, n_restored = evictor.rehydrate_selective(active_kv)
        self.assertEqual(n_restored, 35)
        self.assertEqual(rehyd_kv.seq_len, 62 + 35)
        self.assertEqual(rehyd_kv.num_image_tokens, 35)
        # Original ordering preserved (monotonic increasing original_indices)
        self.assertEqual(rehyd_kv.original_indices, sorted(rehyd_kv.original_indices))

    def test_onset_locked_controller_state_machine(self) -> None:
        """Controller stays quiet on small deltas, locks onset & warns on large spikes."""
        ctrl = OnsetLockedEntropyController(delta_h_threshold=0.35, rel_delta_threshold=0.35)
        d0 = ctrl.observe(step=0, current_entropy=0.60)
        self.assertFalse(d0.should_rehydrate)
        self.assertFalse(d0.hallucination_warning)

        # Small QA-like +6% increase -> nominal
        d1 = ctrl.observe(step=1, current_entropy=0.64)
        self.assertFalse(d1.should_rehydrate)
        self.assertFalse(d1.hallucination_warning)

        # Large Captioning-like spike -> onset locked + re-hydration + warning
        d2 = ctrl.observe(step=2, current_entropy=1.80)
        self.assertTrue(d2.should_rehydrate)
        self.assertTrue(d2.hallucination_warning)
        self.assertEqual(ctrl.onset_step, 2)

        # Already onset-locked -> does not double-trigger re-hydration
        d3 = ctrl.observe(step=3, current_entropy=1.75)
        self.assertFalse(d3.should_rehydrate)
        self.assertTrue(d3.hallucination_warning)

    def test_adaptive_eviction_rescues_captioning_while_saving_kv(self) -> None:
        """Adaptive controller rescues captioning hallucination while retaining >35% KV savings."""
        caps = generate_caption_dataset(10, seed=456)
        res_static = [decode_caption_example(self.vlm, ex, policy="static_evict") for ex in caps]
        res_adapt = [decode_caption_example(self.vlm, ex, policy="adaptive") for ex in caps]

        hall_static = float(np.mean([r.hallucination_rate for r in res_static]))
        hall_adapt = float(np.mean([r.hallucination_rate for r in res_adapt]))
        kv_save_adapt = float(np.mean([r.kv_byte_savings_pct for r in res_adapt]))

        self.assertGreater(hall_static, 0.40)
        self.assertLess(hall_adapt, 0.05)
        self.assertGreater(kv_save_adapt, 35.0)
        self.assertTrue(all(r.rehydration_triggered for r in res_adapt))
        self.assertTrue(all(r.hallucination_warning for r in res_adapt))

    def test_blind_survival_confidence_auroc(self) -> None:
        """Training-free Blind-Survival Confidence achieves strong AUROC (>0.80) on mixed QA."""
        mixed = generate_qa_dataset(40, seed=777, mixed_difficulty=True)
        scorer = BlindSurvivalConfidenceScorer()
        metrics = scorer.evaluate_dataset(self.vlm, mixed)

        self.assertGreater(metrics["blind_survival_auroc"], 0.80)
        self.assertLess(metrics["mean_kl_correct"], metrics["mean_kl_incorrect"])
        self.assertGreater(metrics["mean_confidence_correct"], metrics["mean_confidence_incorrect"])

    def test_compute_auroc_exact_properties(self) -> None:
        self.assertAlmostEqual(compute_auroc([0, 0, 1, 1], [0.1, 0.2, 0.8, 0.9]), 1.0)
        self.assertAlmostEqual(compute_auroc([0, 0, 1, 1], [0.9, 0.8, 0.2, 0.1]), 0.0)
        self.assertAlmostEqual(compute_auroc([0, 1, 0, 1], [0.5, 0.5, 0.5, 0.5]), 0.5)


class TestHuggingFaceAdapter(unittest.TestCase):
    """Verify zero-torch-import HF DynamicCache / legacy tuple adapter & decode hook."""

    def _build_prompt_ids(self, family: str, question_first: bool = False) -> np.ndarray:
        spec = MODEL_SPECS[family]
        n_body = 136 if spec.vision_start_id is not None else 138
        img = []
        if spec.vision_start_id is not None:
            img.append(spec.vision_start_id)
        img.extend([spec.image_token_id] * n_body)
        if spec.vision_end_id is not None:
            img.append(spec.vision_end_id)
        prefix = [1, 2, 3, 4]
        question = list(range(100, 158))
        seq = (prefix + question + img) if question_first else (prefix + img + question)
        return np.array([seq], dtype=np.int64)

    def test_span_locator_all_vlm_families(self) -> None:
        for family in ("qwen2.5-vl", "internvl3", "llava"):
            loc = VisualTokenSpanLocator(family)
            span_if = loc.locate(self._build_prompt_ids(family, question_first=False))
            span_qf = loc.locate(self._build_prompt_ids(family, question_first=True))
            self.assertEqual(span_if.num_image_tokens, 138)
            self.assertAlmostEqual(span_if.image_fraction, 0.69, places=2)
            self.assertFalse(span_if.is_question_first)
            self.assertTrue(span_qf.is_question_first)

    def test_dynamic_cache_and_legacy_tuple_eviction_and_rehydration(self) -> None:
        rng = np.random.default_rng(7)
        ids = self._build_prompt_ids("qwen2.5-vl", question_first=False)
        span = VisualTokenSpanLocator("qwen2.5-vl").locate(ids)

        # Test MockDynamicCache (transformers v4.4x layout)
        ks = [rng.standard_normal((1, 4, 200, 16)).astype(np.float16) for _ in range(3)]
        vs = [rng.standard_normal((1, 4, 200, 16)).astype(np.float16) for _ in range(3)]
        cache = MockDynamicCache(ks, vs)
        adapter = HFDynamicCacheAdapter()
        cache, info = adapter.evict_image_tokens(cache, span)
        self.assertEqual(cache.get_seq_length(), 62)
        self.assertAlmostEqual(info["byte_savings_pct"], 69.0, places=2)
        cache, restored = adapter.rehydrate_image_tokens(cache, top_k_ratio=0.25)
        self.assertEqual(restored, 35)
        self.assertEqual(cache.get_seq_length(), 97)

        # Test legacy tuple past_key_values layout
        legacy = tuple((k.copy(), v.copy()) for k, v in zip(ks, vs))
        adapter2 = HFDynamicCacheAdapter()
        legacy_evicted, info2 = adapter2.evict_image_tokens(legacy, span)
        self.assertEqual(legacy_evicted[0][0].shape[2], 62)
        self.assertAlmostEqual(info2["byte_savings_pct"], 69.0, places=2)
        legacy_rehyd, restored2 = adapter2.rehydrate_image_tokens(legacy_evicted, top_k_ratio=0.25)
        self.assertEqual(restored2, 35)
        self.assertEqual(legacy_rehyd[0][0].shape[2], 97)

    def test_generate_hook_and_forward_hook_callback(self) -> None:
        rng = np.random.default_rng(11)
        ids = self._build_prompt_ids("internvl3", question_first=False)
        ks = [rng.standard_normal((1, 4, 200, 16)).astype(np.float16) for _ in range(2)]
        vs = [rng.standard_normal((1, 4, 200, 16)).astype(np.float16) for _ in range(2)]
        cache = MockDynamicCache(ks, vs)

        hook = VisualKVGenerateHook(model_family="internvl3", delta_h_threshold=0.35)
        cb = hook.make_forward_hook(lambda: ids)

        # Prefill output: sharp logits
        out_pf = SimpleNamespace(
            logits=np.array([[[4.0, 0.1, 0.0, -0.2, -0.3]]], dtype=np.float32),
            past_key_values=cache,
        )
        cb(None, (), out_pf)
        self.assertEqual(out_pf.past_key_values.get_seq_length(), 62)

        # Decode step 1: flat high-entropy logits -> triggers re-hydration in-place!
        out_dec = SimpleNamespace(
            logits=np.array([[[0.1, 0.05, 0.0, -0.05, -0.1]]], dtype=np.float32),
            past_key_values=out_pf.past_key_values,
        )
        cb(None, (), out_dec)
        self.assertEqual(out_dec.past_key_values.get_seq_length(), 97)
        self.assertTrue(hook.controller.hallucination_warning)


class TestDemoRunner(unittest.TestCase):
    """Verify `demo.run_demo()` returns valid JSON-serializable dict within <5s."""

    def test_run_demo_contract_and_speed(self) -> None:
        t0 = time.perf_counter()
        res = run_demo(verbose=False)
        elapsed = time.perf_counter() - t0

        self.assertIsInstance(res, dict)
        self.assertLess(elapsed, 5.0)
        # Must be cleanly JSON-serializable for cross-lab integration
        serialized = json.dumps(res)
        self.assertGreater(len(serialized), 200)

        # Verify headline findings hold
        qa_static = res["option_qa_image_first"]["static_eviction"]
        cap_static = res["dense_captioning"]["static_eviction"]
        cap_adapt = res["dense_captioning"]["adaptive_eviction"]
        qf_static = res["question_first_hypothesis"]["question_first_qa"]["static_eviction"]
        qf_adapt = res["question_first_hypothesis"]["question_first_qa"]["adaptive_eviction"]
        auroc = res["blind_survival_confidence"]["blind_survival_auroc"]

        self.assertGreaterEqual(qa_static["kv_byte_savings_pct"], 65.0)
        self.assertGreaterEqual(qa_static["accuracy"], 0.90)
        self.assertGreater(cap_static["entropy_delta_pct"], 50.0)
        self.assertGreater(cap_static["hallucination_rate"], 0.40)
        self.assertLess(cap_adapt["hallucination_rate"], 0.10)
        self.assertLess(qf_static["accuracy"], 0.45)
        self.assertGreaterEqual(qf_adapt["accuracy"], 0.90)
        self.assertGreater(auroc, 0.80)


class TestQuestionFirstAblation(unittest.TestCase):
    """Verify Phase 2 upstream ablation script (`--dry-run`) and technical note."""

    def test_dry_run_agrees_with_demo_metrics(self) -> None:
        """`run_ablation(dry_run=True)` matches `demo.run_demo()` Question-First metrics."""
        ablation = run_ablation(dry_run=True, model_family="all", n_examples=20, seed=123)
        demo_res = run_demo(verbose=False)

        self.assertEqual(ablation["mode"], "dry_run")
        self.assertLess(ablation["runtime_seconds"], 5.0)
        # Valid JSON serialization
        self.assertGreater(len(json.dumps(ablation)), 300)

        # Exact metric agreement with demo.py on paired Image-First & Question-First QA
        demo_if = demo_res["question_first_hypothesis"]["image_first_qa"]
        demo_qf = demo_res["question_first_hypothesis"]["question_first_qa"]
        for pol in ("full_kv", "static_eviction", "adaptive_eviction"):
            self.assertEqual(ablation["image_first_qa"][pol], demo_if[pol])
            self.assertEqual(ablation["question_first_qa"][pol], demo_qf[pol])

        # Verify causal proof summary numbers
        proof = ablation["causal_proof_summary"]
        self.assertGreater(proof["image_first_v2q_attn"], 0.95)
        self.assertEqual(proof["question_first_v2q_attn"], 0.0)
        self.assertGreater(proof["image_first_frozen_norm"], 1.5)
        self.assertEqual(proof["question_first_frozen_norm"], 0.0)
        self.assertGreaterEqual(proof["static_eviction_accuracy_drop_pp"], 50.0)
        self.assertGreaterEqual(proof["adaptive_recovery_accuracy_gain_pp"], 50.0)

    def test_cli_dry_run_subprocess_json_and_hf_guards(self) -> None:
        """CLI `ablation_question_first.py --dry-run` exits 0 and emits valid JSON."""
        script = os.path.join(_LAB_DIR, "ablation_question_first.py")
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = os.path.join(tmpdir, "qf_ablation.json")
            proc = subprocess.run(
                [
                    sys.executable,
                    script,
                    "--dry-run",
                    "--model-family",
                    "all",
                    "--output",
                    out_path,
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            self.assertEqual(proc.returncode, 0, f"stderr: {proc.stderr}")
            stdout_data = json.loads(proc.stdout)
            with open(out_path, "r", encoding="utf-8") as f:
                file_data = json.load(f)
            self.assertEqual(stdout_data["image_first_qa"], file_data["image_first_qa"])
            self.assertEqual(stdout_data["question_first_qa"], file_data["question_first_qa"])

            # Verify HF MockDynamicCache checks across Qwen2.5-VL, InternVL3, LLaVA
            hf_checks = file_data["hf_adapter_checks"]
            for fam in ("qwen2.5-vl", "internvl3", "llava"):
                self.assertIn(fam, hf_checks)
                fam_res = hf_checks[fam]
                self.assertGreaterEqual(fam_res["image_first"]["prefill_byte_savings_pct"], 68.0)
                self.assertFalse(fam_res["image_first"]["false_rehydration_triggered"])
                self.assertTrue(fam_res["question_first_with_guard"]["guard_blocked_eviction"])
                self.assertTrue(fam_res["question_first_with_guard"]["is_question_first_detected"])
                self.assertTrue(
                    fam_res["question_first_unguarded_adaptive"]["rehydrated_on_entropy_spike"]
                )
                self.assertTrue(
                    fam_res["question_first_unguarded_adaptive"]["hallucination_warning"]
                )

    def test_upstream_note_exists_and_documents_proof(self) -> None:
        """Verify UPSTREAM_NOTE_QUESTION_FIRST.md exists and contains key findings."""
        note_path = os.path.join(_LAB_DIR, "UPSTREAM_NOTE_QUESTION_FIRST.md")
        self.assertTrue(os.path.isfile(note_path))
        with open(note_path, "r", encoding="utf-8") as f:
            content = f.read()
        for expected in (
            "Mahyar-GH79/looking-without-seeing",
            "arXiv:2612.18988",
            "Proposition 1",
            "Proposition 2",
            "QuestionFirstGuard",
            "OnsetLockedEntropyController",
            "ablation_question_first.py --dry-run",
            "68.57%",
            "25.0%",
        ):
            self.assertIn(expected, content)


if __name__ == "__main__":
    unittest.main()
