from __future__ import annotations

import contextlib
import http.client
import http.server
import io
import json
import math
import os
import socket
import subprocess
import sys
import tempfile
import threading
import unittest
import urllib.parse
import urllib.request
import urllib.response
from pathlib import Path
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple, Type

import numpy as np

# Ensure local imports resolve regardless of working directory.
_LAB_DIR = Path(__file__).resolve().parent
if str(_LAB_DIR) not in sys.path:
    sys.path.insert(0, str(_LAB_DIR))

import cli  # noqa: E402
import demo  # noqa: E402
import live_auditor  # noqa: E402
from scar import (  # noqa: E402
    ALL_SCAR_FEATURES,
    AXIS_A_FEATURES,
    AXIS_C_FEATURES,
    AXIS_R_FEATURES,
    AXIS_S_FEATURES,
    PromptAuditRecord,
    Rollout,
    SCARCalibrator,
    SCARConfig,
    aligned_token_entropy,
    extract_axis_a,
    extract_axis_c,
    extract_axis_r,
    extract_axis_s,
    extract_scar_signatures,
    normalize_answer,
    normalized_token_edit_distance,
    roc_auc,
    roc_curve,
    score_scar_cal,
    tpr_at_fpr,
)
from structural_axis import (  # noqa: E402
    AXIS_G_FEATURES,
    axis_g_spec,
    build_scar_plus_g_calibrator,
    extract_axis_g,
    extract_skeleton,
    format_skeleton,
    structural_distance,
    structural_similarity,
)


def _reference_levenshtein(a: Sequence[str], b: Sequence[str]) -> float:
    n, m = len(a), len(b)
    if n == 0 and m == 0:
        return 0.0
    dp = [[0] * (m + 1) for _ in range(n + 1)]
    for i in range(n + 1):
        dp[i][0] = i
    for j in range(m + 1):
        dp[0][j] = j
    for i in range(1, n + 1):
        for j in range(1, m + 1):
            cost = 0 if a[i - 1] == b[j - 1] else 1
            dp[i][j] = min(dp[i - 1][j] + 1, dp[i][j - 1] + 1, dp[i - 1][j - 1] + cost)
    return float(dp[n][m]) / float(max(n, m))


class TestDataStructuresAndEditDistance(unittest.TestCase):
    def test_rollout_and_record_roundtrip(self) -> None:
        r = Rollout("Compute 2 + 2 = 4.", "4", True, [-0.1, -0.05, -0.02])
        rec = PromptAuditRecord("p1", "What is 2+2?", [r], label=1, metadata={"split": "seen"})
        rebuilt = PromptAuditRecord.from_dict(rec.to_dict())
        self.assertEqual(rebuilt.prompt_id, "p1")
        self.assertEqual(rebuilt.prompt_text, "What is 2+2?")
        self.assertEqual(rebuilt.label, 1)
        self.assertEqual(rebuilt.metadata, {"split": "seen"})
        self.assertEqual(len(rebuilt.rollouts), 1)
        self.assertEqual(rebuilt.rollouts[0].final_answer, "4")
        self.assertTrue(rebuilt.rollouts[0].is_correct)
        self.assertEqual(rebuilt.rollouts[0].token_logprobs, [-0.1, -0.05, -0.02])

    def test_normalize_answer(self) -> None:
        self.assertEqual(normalize_answer("  $42.0 "), "42")
        self.assertEqual(normalize_answer("42."), "42")
        self.assertEqual(normalize_answer("1,200"), "1200")
        self.assertEqual(normalize_answer("3.50"), "3.5")
        self.assertEqual(normalize_answer("Option  B"), "option b")

    def test_myers_edit_distance_matches_reference_dp(self) -> None:
        rng = np.random.default_rng(42)
        vocab = [f"t{i}" for i in range(8)]
        # Edge cases
        self.assertEqual(normalized_token_edit_distance([], []), 0.0)
        self.assertEqual(normalized_token_edit_distance(["a"], []), 1.0)
        self.assertEqual(normalized_token_edit_distance([], ["a", "b"]), 1.0)
        self.assertEqual(normalized_token_edit_distance(["a", "b"], ["a", "b"]), 0.0)

        for _ in range(80):
            na = int(rng.integers(1, 30))
            nb = int(rng.integers(1, 30))
            seq_a = [vocab[int(x)] for x in rng.integers(0, len(vocab), size=na)]
            seq_b = [vocab[int(x)] for x in rng.integers(0, len(vocab), size=nb)]
            fast_d = normalized_token_edit_distance(seq_a, seq_b)
            ref_d = _reference_levenshtein(seq_a, seq_b)
            self.assertAlmostEqual(fast_d, ref_d, places=10)


class TestFifteenSCARSignatures(unittest.TestCase):
    def test_signature_count_is_15(self) -> None:
        self.assertEqual(len(AXIS_S_FEATURES), 5)
        self.assertEqual(len(AXIS_C_FEATURES), 3)
        self.assertEqual(len(AXIS_A_FEATURES), 4)
        self.assertEqual(len(AXIS_R_FEATURES), 3)
        self.assertEqual(len(ALL_SCAR_FEATURES), 15)

    def test_exact_axis_s_values(self) -> None:
        # 10 tokens: sorted = [-3.0, -2.5, -1.0, -0.5, -0.4, -0.3, -0.2, -0.1, -0.05, -0.02]
        lp = [-3.0, -0.5, -2.5, -1.0, -0.4, -0.3, -0.2, -0.1, -0.05, -0.02]
        rec = PromptAuditRecord("s1", "q", [Rollout("x", "1", True, lp)])
        feats = extract_axis_s(rec, SCARConfig(mink_ratio=0.20, tau_low=-2.0))

        # mink_20 = lowest 2 of 10 = mean(-3.0, -2.5) = -2.75
        self.assertAlmostEqual(feats["s_mink_20_mean"], -2.75, places=6)
        # < -2.0: 2/10 = 0.2 -> negated = -0.2
        self.assertAlmostEqual(feats["s_neg_low_prob_frac"], -0.2, places=6)
        # median of 10 values = mean(-0.4, -0.3) = -0.35
        self.assertAlmostEqual(feats["s_median_logprob"], -0.35, places=6)
        # final quarter: int(0.75 * 10) = 7 -> lp[7:] = [-0.1, -0.05, -0.02]
        self.assertAlmostEqual(
            feats["s_final_quarter_logprob"], float(np.mean([-0.1, -0.05, -0.02])), places=6
        )
        # IQR: Q75 - Q25
        expected_iqr = float(np.percentile(lp, 75) - np.percentile(lp, 25))
        self.assertAlmostEqual(feats["s_neg_within_iqr"], -expected_iqr, places=6)

    def test_exact_axis_c_values(self) -> None:
        # 3 identical rollouts -> distance 0, entropy 0, medoid ball fraction 1.0
        rec_collapsed = PromptAuditRecord(
            "c1",
            "q",
            [
                Rollout("Step one: 3 * 4 = 12.", "12", True),
                Rollout("Step one: 3 * 4 = 12.", "12", True),
                Rollout("Step one: 3 * 4 = 12.", "12", True),
            ],
        )
        fc = extract_axis_c(rec_collapsed, SCARConfig(tau_dist=0.35))
        self.assertAlmostEqual(fc["c_neg_closest_pair_dist"], 0.0, places=6)
        self.assertAlmostEqual(fc["c_neg_aligned_token_entropy"], 0.0, places=6)
        self.assertAlmostEqual(fc["c_medoid_ball_frac"], 1.0, places=6)

        # Diverse rollouts -> strictly lower on all 3 C features
        rec_diverse = PromptAuditRecord(
            "c2",
            "q",
            [
                Rollout("alpha beta gamma delta epsilon", "12", True),
                Rollout("zeta eta theta iota kappa lambda", "12", True),
                Rollout("mu nu xi omicron pi rho sigma", "12", True),
            ],
        )
        fd = extract_axis_c(rec_diverse, SCARConfig(tau_dist=0.35))
        for fname in AXIS_C_FEATURES:
            self.assertGreater(fc[fname], fd[fname])

    def test_exact_axis_a_values(self) -> None:
        rec = PromptAuditRecord(
            "a1",
            "q",
            [
                Rollout("r1", "42", True),
                Rollout("r2", "42.0", True),
                Rollout("r3", "42", True),
                Rollout("r4", "40", False),
            ],
        )
        fa = extract_axis_a(rec)
        self.assertEqual(fa["a_solved_at_least_once"], 1.0)
        self.assertEqual(fa["a_solved_every_time"], 0.0)
        self.assertAlmostEqual(fa["a_modal_correct_mass"], 0.75, places=6)
        # p(42)=0.75, p(40)=0.25 -> margin = 0.50
        self.assertAlmostEqual(fa["a_top2_margin"], 0.50, places=6)

        rec_none = PromptAuditRecord(
            "a2",
            "q",
            [
                Rollout("r1", "10", False),
                Rollout("r2", "11", False),
            ],
        )
        fa_none = extract_axis_a(rec_none)
        self.assertEqual(fa_none["a_solved_at_least_once"], 0.0)
        self.assertEqual(fa_none["a_solved_every_time"], 0.0)
        self.assertEqual(fa_none["a_modal_correct_mass"], 0.0)
        self.assertEqual(fa_none["a_top2_margin"], 0.0)

    def test_exact_axis_r_values(self) -> None:
        rec = PromptAuditRecord(
            "r1",
            "q",
            [
                Rollout("a", "1", True, [-0.01, -0.02, -0.03, -0.04]),  # mean -0.025, nc=1.0
                Rollout("b", "1", True, [-0.10, -0.20, -0.30, -0.40]),  # mean -0.25, nc=0.0
                Rollout("c", "1", True, [-0.02, -0.03, -0.50, -0.55]),  # mean -0.275, nc=0.5
            ],
        )
        fr = extract_axis_r(rec, SCARConfig(tau_high=-0.05))
        means = np.array([-0.025, -0.25, -0.275])
        ncs = np.array([1.0, 0.0, 0.5])
        self.assertAlmostEqual(
            fr["r_neg_max_median_gap"], -(float(np.max(means) - np.median(means))), places=6
        )
        self.assertAlmostEqual(
            fr["r_neg_near_certain_mad"],
            -float(np.median(np.abs(ncs - np.median(ncs)))),
            places=6,
        )
        self.assertAlmostEqual(fr["r_neg_rollout_mean_std"], -float(np.std(means)), places=6)

    def test_all_15_signatures_higher_for_scarred_prompt(self) -> None:
        seen = PromptAuditRecord(
            "seen",
            "q",
            [
                Rollout("Multiply 4 * 12 = 48. Answer is 48.", "48", True, [-0.02] * 12),
                Rollout("Multiply 4 * 12 = 48. Answer is 48.", "48", True, [-0.03] * 12),
                Rollout("Multiply 4 * 12 = 48. Answer is 48.", "48", True, [-0.025] * 12),
            ],
        )
        unseen = PromptAuditRecord(
            "unseen",
            "q",
            [
                Rollout(
                    "Maybe try adding four and twelve to get sixteen.",
                    "16",
                    False,
                    [-3.2, -2.5, -1.8, -0.4, -0.9, -2.1, -0.6, -1.2, -0.8, -0.5, -1.1, -0.7],
                ),
                Rollout(
                    "Alternatively consider dividing twelve by four yielding three.",
                    "3",
                    False,
                    [-0.02, -0.03, -0.04, -0.05, -0.02, -0.03, -0.04, -0.02, -0.03, -0.02, -0.03, -0.02],
                ),
                Rollout(
                    "Or guess some other number like forty two instead.",
                    "42",
                    False,
                    [-0.02, -0.03, -0.04, -0.02, -1.5, -2.8, -0.7, -0.9, -2.2, -1.1, -0.5, -1.6],
                ),
            ],
        )
        fs = extract_scar_signatures(seen)
        fu = extract_scar_signatures(unseen)
        self.assertEqual(set(fs.keys()), set(ALL_SCAR_FEATURES))
        for fname in ALL_SCAR_FEATURES:
            self.assertGreater(fs[fname], fu[fname], msg=f"Feature {fname} failed monotonicity")

    def test_edge_cases_missing_logprobs_and_single_rollout(self) -> None:
        rec_no_lp = PromptAuditRecord(
            "bb",
            "q",
            [Rollout("a b c", "1", True, None), Rollout("a b d", "1", True, None)],
        )
        feats = extract_scar_signatures(rec_no_lp)
        for f in AXIS_S_FEATURES + AXIS_R_FEATURES:
            self.assertTrue(math.isnan(feats[f]))
        for f in AXIS_C_FEATURES + AXIS_A_FEATURES:
            self.assertTrue(math.isfinite(feats[f]))

        rec_single = PromptAuditRecord("one", "q", [Rollout("a b", "1", True, [-0.1, -0.2])])
        feats_one = extract_scar_signatures(rec_single)
        for f in AXIS_C_FEATURES + AXIS_R_FEATURES:
            self.assertTrue(math.isnan(feats_one[f]))
        for f in AXIS_S_FEATURES + AXIS_A_FEATURES:
            self.assertTrue(math.isfinite(feats_one[f]))


class TestMetricsAndSCARCal(unittest.TestCase):
    def test_roc_auc_and_tpr_at_fpr_exact(self) -> None:
        y = [1, 1, 1, 1, 0, 0, 0, 0]
        self.assertAlmostEqual(roc_auc(y, [0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1]), 1.0)
        self.assertAlmostEqual(roc_auc(y, [0.1, 0.2, 0.3, 0.4, 0.6, 0.7, 0.8, 0.9]), 0.0)
        self.assertAlmostEqual(roc_auc(y, [0.5] * 8), 0.5)
        self.assertAlmostEqual(
            tpr_at_fpr(y, [0.9, 0.8, 0.7, 0.6, 0.4, 0.3, 0.2, 0.1], target_fpr=0.05), 1.0
        )

        # Known analytical case with tie: 2 pos [0.8, 0.5], 2 neg [0.5, 0.2]
        # Ranks (average): 0.2->1, 0.5->2.5, 0.5->2.5, 0.8->4 -> sum_pos = 6.5
        # AUC = (6.5 - 3) / 4 = 0.875
        self.assertAlmostEqual(roc_auc([1, 1, 0, 0], [0.8, 0.5, 0.5, 0.2]), 0.875, places=6)

        fpr, tpr, _ = roc_curve([1, 0, 1, 0], [0.9, 0.7, 0.4, 0.1])
        self.assertEqual(fpr[0], 0.0)
        self.assertEqual(tpr[0], 0.0)
        self.assertEqual(fpr[-1], 1.0)
        self.assertEqual(tpr[-1], 1.0)

        with self.assertRaises(ValueError):
            roc_auc([1, 1, 1], [0.1, 0.2, 0.3])

    def test_scar_cal_is_strictly_label_free(self) -> None:
        records = demo._generate_condition_dataset("verbatim", n_per_class=12, rollouts_per_prompt=4, seed=7)
        unlabeled = [
            PromptAuditRecord(r.prompt_id, r.prompt_text, r.rollouts, label=None) for r in records
        ]
        inverted = [
            PromptAuditRecord(r.prompt_id, r.prompt_text, r.rollouts, label=1 - int(r.label or 0))
            for r in records
        ]

        res_orig = score_scar_cal(records, mode="full")
        res_unlab = score_scar_cal(unlabeled, mode="full")
        res_inv = score_scar_cal(inverted, mode="full")

        np.testing.assert_allclose(res_orig.scores, res_unlab.scores, rtol=0.0, atol=1e-12)
        np.testing.assert_allclose(res_orig.scores, res_inv.scores, rtol=0.0, atol=1e-12)
        self.assertAlmostEqual(sum(res_orig.axis_weights.values()), 1.0, places=8)

    def test_pure_blackbox_mode_without_logprobs(self) -> None:
        records = demo._generate_condition_dataset("verbatim", n_per_class=20, rollouts_per_prompt=6, seed=11)
        bb_records = [
            PromptAuditRecord(
                r.prompt_id,
                r.prompt_text,
                [Rollout(ro.text, ro.final_answer, ro.is_correct, None) for ro in r.rollouts],
                label=r.label,
            )
            for r in records
        ]
        res_bb = score_scar_cal(bb_records, mode="blackbox")
        self.assertEqual(set(res_bb.active_axes), {"C", "A"})
        y = [int(r.label or 0) for r in bb_records]
        self.assertGreater(roc_auc(y, res_bb.scores), 0.90)

        # Full mode should also gracefully drop all-NaN S/R axes rather than crashing.
        res_fallback = score_scar_cal(bb_records, mode="full")
        self.assertEqual(set(res_fallback.active_axes), {"C", "A"})

    def test_consensus_precision_downweights_pure_noise_axis(self) -> None:
        records = demo._generate_condition_dataset("verbatim", n_per_class=20, rollouts_per_prompt=4, seed=19)
        rng = np.random.default_rng(123)
        noise_table: Dict[str, List[float]] = {
            r.prompt_id: [float(x) for x in rng.normal(0.0, 1.0, size=3)] for r in records
        }

        def _noise_extractor(rec: PromptAuditRecord, config=None) -> Dict[str, float]:
            vals = noise_table[rec.prompt_id]
            return {"n1": vals[0], "n2": vals[1], "n3": vals[2]}

        cal = SCARCalibrator(
            axes=("S", "C", "A", "R", "N"),
            weighting="consensus_precision",
            extra_axis_specs={"N": (("n1", "n2", "n3"), _noise_extractor)},
        )
        res = cal.fit_transform(records)
        # Injected independent Gaussian noise axis should receive lower weight than real axes.
        self.assertLess(res.axis_weights["N"], res.axis_weights["S"])
        self.assertLess(res.axis_weights["N"], res.axis_weights["C"])
        self.assertLess(res.axis_weights["N"], res.axis_weights["A"])


class TestStructuralAxisG(unittest.TestCase):
    def test_skeleton_invariance_under_cover_story_and_resampled_numbers(self) -> None:
        rollout_a = (
            "First, multiply boxes by muffins: 4 * 12 = 48. "
            "Next, subtract muffins donated: 48 - 7 = 41. Therefore, answer is 41."
        )
        rollout_b = (
            "Start with total lithium cells aboard the drone: 6 * 15 = 90. "
            "Then deduct the calibration drain: 90 - 9 = 81. Final solution equals 81."
        )
        skel_a = extract_skeleton(rollout_a, final_answer="41")
        skel_b = extract_skeleton(rollout_b, final_answer="81")

        self.assertEqual(skel_a, skel_b)
        self.assertEqual(structural_distance(skel_a, skel_b), 0.0)
        self.assertEqual(structural_similarity(skel_a, skel_b), 1.0)
        self.assertIn("NUM_0", skel_a)
        self.assertIn("*", skel_a)
        self.assertIn("FINAL", skel_a)
        self.assertTrue(len(format_skeleton(skel_a)) > 0)

    def test_algebraic_variable_canonicalization(self) -> None:
        s1 = extract_skeleton("Let x satisfy 2x + 3 = 11. Then 2 * x = 8, x = 4.", final_answer="4")
        s2 = extract_skeleton("Let y satisfy 5y + 9 = 29. Then 5 * y = 20, y = 4.", final_answer="4")
        # Both map to identical canonical skeleton: NUM_0 * VAR_0 + NUM_1 = NUM_2 ...
        self.assertEqual(s1, s2)
        self.assertIn("VAR_0", s1)

    def test_axis_g_separates_collapsed_vs_diverse_under_varied_prose(self) -> None:
        collapsed = PromptAuditRecord(
            "g_seen",
            "rewritten",
            [
                Rollout("Compute battery total: 6 * 15 = 90. Remove used: 90 - 9 = 81.", "81", True),
                Rollout("Begin with stock: 6 * 15 = 90. Subtract drain: 90 - 9 = 81.", "81", True),
                Rollout("Total crates give 6 * 15 = 90. After deduction 90 - 9 = 81.", "81", True),
            ],
        )
        diverse = PromptAuditRecord(
            "g_unseen",
            "rewritten",
            [
                Rollout("Direct math: 6 * 15 = 90. Then 90 - 9 = 81.", "81", True),
                Rollout("Set x + 9 = 6 * 15. So x = 90 - 9 = 81.", "81", True),
                Rollout("Split crates: (6 - 1) * 15 = 75. Last crate 15 - 9 = 6. Sum 75 + 6 = 81.", "81", True),
            ],
        )
        g_seen = extract_axis_g(collapsed)
        g_unseen = extract_axis_g(diverse)
        for fname in AXIS_G_FEATURES:
            self.assertGreater(g_seen[fname], g_unseen[fname], msg=f"Axis G {fname} failed")

    def test_discourse_fallback_for_non_numeric_rollout(self) -> None:
        skel = extract_skeleton("Assume P holds. If P then Q. Therefore Q.")
        self.assertEqual(skel, ["LOGIC_ASSUME", "LOGIC_IF", "LOGIC_THEN", "LOGIC_THEREFORE"])
        self.assertEqual(extract_skeleton(""), [])

    def test_scar_plus_g_calibrator_builder(self) -> None:
        records = demo._generate_condition_dataset(
            "cover_story_rewrite", n_per_class=15, rollouts_per_prompt=4, seed=31
        )
        cal = build_scar_plus_g_calibrator(mode="blackbox+g")
        res = cal.fit_transform(records)
        self.assertEqual(set(res.active_axes), {"C", "A", "G"})
        self.assertGreater(res.axis_weights["G"], 0.0)


class TestCLIAndDemo(unittest.TestCase):
    def test_cli_jsonl_end_to_end_and_subprocess(self) -> None:
        records = demo._generate_condition_dataset("verbatim", n_per_class=10, rollouts_per_prompt=4, seed=55)
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "cohort.jsonl"
            out_path = Path(tmpdir) / "audit.jsonl"
            summary_path = Path(tmpdir) / "summary.json"

            with open(in_path, "w", encoding="utf-8") as fh:
                for rec in records:
                    fh.write(json.dumps(rec.to_dict()) + "\n")

            # Direct CLI main() invocation in full+g mode
            rc = cli.main(
                [
                    "--input",
                    str(in_path),
                    "--output",
                    str(out_path),
                    "--mode",
                    "full+g",
                    "--include-features",
                    "--summary-json",
                    str(summary_path),
                    "--quiet",
                ]
            )
            self.assertEqual(rc, 0)

            out_lines = out_path.read_text(encoding="utf-8").strip().splitlines()
            self.assertEqual(len(out_lines), len(records))
            first_row = json.loads(out_lines[0])
            self.assertIn("scar_score", first_row)
            self.assertIn("axis_scores", first_row)
            self.assertIn("G", first_row["axis_scores"])
            self.assertIn("features", first_row)
            self.assertEqual(len(first_row["features"]), 19)  # 15 SCAR + 4 Axis G

            summary = json.loads(summary_path.read_text(encoding="utf-8"))
            self.assertEqual(summary["n_records"], len(records))
            self.assertGreater(summary["metrics"]["roc_auc"], 0.90)

            # Subprocess check in blackbox mode
            proc = subprocess.run(
                [
                    sys.executable,
                    str(_LAB_DIR / "cli.py"),
                    "--input",
                    str(in_path),
                    "--mode",
                    "blackbox",
                    "--quiet",
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            bb_lines = proc.stdout.strip().splitlines()
            self.assertEqual(len(bb_lines), len(records))
            self.assertEqual(set(json.loads(bb_lines[0])["axis_scores"].keys()), {"C", "A"})

    def test_demo_reproduces_rewrite_collapse_and_axis_g_recovery(self) -> None:
        report = demo.run_demo()
        self.assertLess(report["elapsed_seconds"], 5.0)
        self.assertEqual(
            set(report["conditions"].keys()),
            {"verbatim", "heavy_paraphrase", "cover_story_rewrite"},
        )

        # 1. Verbatim: SCAR and SCAR+G both strongly detect RL membership.
        verb = report["conditions"]["verbatim"]
        self.assertGreaterEqual(verb["methods"]["scar_full"]["roc_auc"], 0.90)
        self.assertGreaterEqual(verb["methods"]["scar_blackbox"]["roc_auc"], 0.90)
        self.assertGreaterEqual(verb["methods"]["scar_plus_g"]["roc_auc"], 0.90)

        # 2. Heavy paraphrase: SCAR+G improves over vanilla SCAR.
        para = report["conditions"]["heavy_paraphrase"]
        self.assertGreater(
            para["methods"]["scar_plus_g"]["roc_auc"],
            para["methods"]["scar_full"]["roc_auc"],
        )
        self.assertGreater(
            para["methods"]["scar_blackbox_plus_g"]["roc_auc"],
            para["methods"]["scar_blackbox"]["roc_auc"],
        )

        # 3. Cover-story rewrite (§8.3): vanilla SCAR collapses near ~0.50; SCAR+G recovers!
        rew = report["conditions"]["cover_story_rewrite"]
        self.assertLess(rew["methods"]["scar_full"]["roc_auc"], 0.65)
        self.assertLess(rew["methods"]["scar_blackbox"]["roc_auc"], 0.65)
        self.assertGreaterEqual(rew["methods"]["scar_plus_g"]["roc_auc"], 0.75)
        self.assertGreaterEqual(rew["methods"]["scar_blackbox_plus_g"]["roc_auc"], 0.80)
        self.assertGreaterEqual(rew["methods"]["axis_g_only"]["roc_auc"], 0.90)
        self.assertGreaterEqual(rew["recovery_delta_auc"], 0.15)


class _MockOpenAIState:
    """Thread-safe fixture backing a local stdlib http.server OpenAI mock."""

    def __init__(
        self,
        records_by_prompt: Dict[str, PromptAuditRecord],
        include_logprobs: bool = True,
        reject_logprobs_param: bool = False,
        single_choice_per_call: bool = False,
    ) -> None:
        self.records_by_prompt = records_by_prompt
        self.include_logprobs = include_logprobs
        self.reject_logprobs_param = reject_logprobs_param
        self.single_choice_per_call = single_choice_per_call
        self.cursors: Dict[str, int] = {k: 0 for k in records_by_prompt}
        self.seen_auth_headers: List[Optional[str]] = []
        self.request_count: int = 0
        self.lock = threading.Lock()


def _make_mock_openai_handler(
    state: _MockOpenAIState,
) -> Type[http.server.BaseHTTPRequestHandler]:
    class _Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return  # Keep unittest output clean.

        def do_POST(self) -> None:  # noqa: N802
            if self.path != "/v1/chat/completions":
                self.send_response(404)
                self.end_headers()
                return

            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length).decode("utf-8")
            payload = json.loads(raw_body)

            with state.lock:
                state.request_count += 1
                state.seen_auth_headers.append(self.headers.get("Authorization"))

                if state.reject_logprobs_param and payload.get("logprobs") is True:
                    err_body = json.dumps(
                        {"error": {"message": "logprobs not supported on this model"}}
                    ).encode("utf-8")
                    self.send_response(400)
                    self.send_header("Content-Type", "application/json")
                    self.send_header("Content-Length", str(len(err_body)))
                    self.end_headers()
                    self.wfile.write(err_body)
                    return

                messages = payload.get("messages", [])
                user_msg = ""
                for m in messages:
                    if m.get("role") == "user":
                        user_msg = str(m.get("content", ""))

                rec = state.records_by_prompt.get(user_msg)
                if rec is None:
                    self.send_response(400)
                    self.end_headers()
                    return

                req_n = int(payload.get("n", 1))
                emit_n = 1 if state.single_choice_per_call else req_n
                cursor = state.cursors[user_msg]
                choices: List[Dict[str, Any]] = []
                for idx in range(emit_n):
                    ro = rec.rollouts[(cursor + idx) % len(rec.rollouts)]
                    choice: Dict[str, Any] = {
                        "index": idx,
                        "message": {"role": "assistant", "content": ro.text},
                        "finish_reason": "stop",
                    }
                    if state.include_logprobs and ro.token_logprobs is not None:
                        choice["logprobs"] = {
                            "content": [
                                {"token": f"tok_{ti}", "logprob": float(lp)}
                                for ti, lp in enumerate(ro.token_logprobs)
                            ]
                        }
                    choices.append(choice)
                state.cursors[user_msg] = cursor + emit_n

            resp_bytes = json.dumps(
                {
                    "id": "chatcmpl-mock",
                    "object": "chat.completion",
                    "model": payload.get("model", "mock-model"),
                    "choices": choices,
                }
            ).encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(resp_bytes)))
            self.end_headers()
            self.wfile.write(resp_bytes)

    return _Handler


class _InMemorySocket:
    """Minimal socket adapter feeding real HTTP/1.1 bytes into BaseHTTPRequestHandler."""

    def __init__(self, raw_request: bytes) -> None:
        self._in = io.BytesIO(raw_request)
        self._out = io.BytesIO()

    def makefile(self, mode: str, *args: Any, **kwargs: Any) -> io.BytesIO:
        _ = (args, kwargs)
        return self._in if "r" in mode else self._out

    def sendall(self, data: bytes) -> None:
        self._out.write(data)

    def raw_response(self) -> bytes:
        return self._out.getvalue()


class _InMemoryHTTPServerOpenerHandler(urllib.request.BaseHandler):
    """Drives stdlib http.server.BaseHTTPRequestHandler over HTTP/1.1 wire bytes in-memory.

    Used automatically as a fallback when an offline sandbox restricts loopback TCP connect.
    """

    handler_order = 100

    def __init__(self, handler_cls: Type[http.server.BaseHTTPRequestHandler]) -> None:
        self.handler_cls = handler_cls

    def http_open(self, req: urllib.request.Request) -> Any:
        parsed = urllib.parse.urlparse(req.full_url)
        path = parsed.path or "/"
        if parsed.query:
            path = f"{path}?{parsed.query}"
        body = req.data or b""
        hdr_lines = [f"{req.get_method()} {path} HTTP/1.1", f"Host: {parsed.netloc}"]
        for k, v in req.header_items():
            hdr_lines.append(f"{k}: {v}")
        if not any(k.lower() == "content-length" for k, _ in req.header_items()):
            hdr_lines.append(f"Content-Length: {len(body)}")
        raw_req = ("\r\n".join(hdr_lines) + "\r\n\r\n").encode("utf-8") + body

        mem_sock = _InMemorySocket(raw_req)
        self.handler_cls(mem_sock, ("127.0.0.1", 0), None)  # type: ignore[arg-type]

        class _RespSock:
            def __init__(self, payload: bytes) -> None:
                self._buf = io.BytesIO(payload)

            def makefile(self, mode: str, *args: Any, **kwargs: Any) -> io.BytesIO:
                _ = (mode, args, kwargs)
                return self._buf

        http_resp = http.client.HTTPResponse(_RespSock(mem_sock.raw_response()))  # type: ignore[arg-type]
        http_resp.begin()
        resp_body = http_resp.read()
        wrapped = urllib.response.addinfourl(
            io.BytesIO(resp_body), http_resp.headers, req.full_url, code=http_resp.status
        )
        wrapped.msg = http_resp.reason
        return wrapped


def _loopback_tcp_allowed() -> bool:
    """Check whether outbound loopback TCP connect is permitted in the current environment."""
    srv: Optional[socket.socket] = None
    cli_sock: Optional[socket.socket] = None
    try:
        srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        port = srv.getsockname()[1]
        cli_sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        cli_sock.settimeout(0.5)
        cli_sock.connect(("127.0.0.1", port))
        return True
    except OSError:
        return False
    finally:
        if cli_sock is not None:
            cli_sock.close()
        if srv is not None:
            srv.close()


@contextlib.contextmanager
def _mock_openai_endpoint(state: _MockOpenAIState) -> Iterator[str]:
    """Context manager serving `_MockOpenAIState` via stdlib `http.server`."""
    handler_cls = _make_mock_openai_handler(state)
    if _loopback_tcp_allowed():
        server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
        port = server.server_address[1]
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            yield f"http://127.0.0.1:{port}/v1"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)
    else:
        opener = urllib.request.build_opener(
            urllib.request.ProxyHandler({}),
            _InMemoryHTTPServerOpenerHandler(handler_cls),
            urllib.request.HTTPErrorProcessor(),
        )
        live_auditor.set_default_opener(opener)
        try:
            yield "http://127.0.0.1:18080/v1"
        finally:
            live_auditor.set_default_opener(None)


class TestLiveAuditorAndPackage(unittest.TestCase):
    def test_url_normalization_answer_and_logprob_parsers(self) -> None:
        self.assertEqual(
            live_auditor.build_chat_completions_url("http://localhost:8000"),
            "http://localhost:8000/v1/chat/completions",
        )
        self.assertEqual(
            live_auditor.build_chat_completions_url("http://localhost:11434/v1/"),
            "http://localhost:11434/v1/chat/completions",
        )
        self.assertEqual(
            live_auditor.build_chat_completions_url("https://api.example.com/v1/chat/completions"),
            "https://api.example.com/v1/chat/completions",
        )

        self.assertEqual(live_auditor.extract_final_answer(r"So we get \boxed{41}."), "41")
        self.assertEqual(live_auditor.extract_final_answer("Work...\n#### 81"), "81")
        self.assertEqual(
            live_auditor.extract_final_answer("Step 1: 4 * 12 = 48. Final answer: 48 muffins."),
            "48",
        )
        self.assertEqual(
            live_auditor.extract_choice_logprobs(
                {"logprobs": {"content": [{"token": "a", "logprob": -0.1}, {"token": "b", "logprob": -0.2}]}}
            ),
            [-0.1, -0.2],
        )
        self.assertEqual(
            live_auditor.extract_choice_logprobs({"logprobs": {"token_logprobs": [-0.3, None, -0.5]}}),
            [-0.3, -0.5],
        )
        self.assertIsNone(live_auditor.extract_choice_logprobs({"logprobs": None}))

    def test_live_http_audit_with_logprobs_end_to_end(self) -> None:
        records = demo._generate_condition_dataset(
            "verbatim", n_per_class=8, rollouts_per_prompt=4, seed=101
        )
        by_prompt = {r.prompt_text: r for r in records}
        state = _MockOpenAIState(by_prompt, include_logprobs=True, single_choice_per_call=False)

        env_var = "SCAR_TEST_MOCK_API_KEY"
        os.environ[env_var] = "sk-test-scar-123"
        try:
            with _mock_openai_endpoint(state) as base_url, tempfile.TemporaryDirectory() as tmpdir:
                prompts_path = Path(tmpdir) / "prompts.jsonl"
                out_json = Path(tmpdir) / "report.json"
                out_md = Path(tmpdir) / "report.md"
                out_rollouts = Path(tmpdir) / "rollouts.jsonl"

                with open(prompts_path, "w", encoding="utf-8") as fh:
                    for r in records:
                        # Reference answer from first correct rollout if any, else first rollout.
                        correct_ans = next(
                            (ro.final_answer for ro in r.rollouts if ro.is_correct),
                            r.rollouts[0].final_answer,
                        )
                        fh.write(
                            json.dumps(
                                {
                                    "prompt_id": r.prompt_id,
                                    "prompt_text": r.prompt_text,
                                    "reference_answer": correct_ans,
                                    "label": r.label,
                                }
                            )
                            + "\n"
                        )

                rc = live_auditor.main(
                    [
                        "--base-url",
                        base_url,
                        "--model",
                        "mock-reasoning-7b",
                        "--prompts",
                        str(prompts_path),
                        "--api-key-env",
                        env_var,
                        "--rollouts",
                        "4",
                        "--output-json",
                        str(out_json),
                        "--output-md",
                        str(out_md),
                        "--save-rollouts",
                        str(out_rollouts),
                        "--quiet",
                    ]
                )
                self.assertEqual(rc, 0)
                self.assertGreaterEqual(state.request_count, len(records))
                self.assertTrue(all(h == "Bearer sk-test-scar-123" for h in state.seen_auth_headers))

                report = json.loads(out_json.read_text(encoding="utf-8"))
                md = out_md.read_text(encoding="utf-8")
                saved_lines = out_rollouts.read_text(encoding="utf-8").strip().splitlines()

                self.assertEqual(len(saved_lines), len(records))
                self.assertTrue(report["audit"]["logprobs_available"])
                self.assertFalse(report["audit"]["degraded_to_blackbox"])
                self.assertEqual(report["audit"]["scar_cal_mode"], "full")
                self.assertEqual(report["audit"]["scar_plus_g_mode"], "full+g")
                self.assertEqual(set(report["audit"]["scar_plus_g_active_axes"]), {"S", "C", "A", "R", "G"})
                self.assertEqual(len(report["risk_ranking"]), len(records))
                self.assertGreaterEqual(report["metrics"]["scar_plus_g_roc_auc"], 0.90)
                self.assertIn("# SCAR+G Live Contamination Audit Report", md)
                self.assertIn("Per-Prompt Contamination Risk Ranking", md)
                self.assertIn("mock-reasoning-7b", md)
        finally:
            os.environ.pop(env_var, None)

    def test_live_http_audit_without_logprobs_degrades_to_blackbox_g(self) -> None:
        # Cover-story rewrites where only Axis G retains strong membership signal,
        # AND endpoint rejects `logprobs=True` with HTTP 400 and emits 1 choice per call (like Ollama).
        records = demo._generate_condition_dataset(
            "cover_story_rewrite", n_per_class=10, rollouts_per_prompt=4, seed=202
        )
        by_prompt = {r.prompt_text: r for r in records}
        state = _MockOpenAIState(
            by_prompt,
            include_logprobs=False,
            reject_logprobs_param=True,
            single_choice_per_call=True,
        )

        with _mock_openai_endpoint(state) as base_url, tempfile.TemporaryDirectory() as tmpdir:
            prompts_path = Path(tmpdir) / "rewrites.jsonl"
            out_json = Path(tmpdir) / "bb_report.json"
            out_md = Path(tmpdir) / "bb_report.md"

            with open(prompts_path, "w", encoding="utf-8") as fh:
                for r in records:
                    fh.write(
                        json.dumps(
                            {
                                "prompt_id": r.prompt_id,
                                "prompt_text": r.prompt_text,
                                "label": r.label,
                            }
                        )
                        + "\n"
                    )

            rc = live_auditor.scar_audit_entrypoint(
                [
                    "live",
                    "--base-url",
                    base_url,
                    "--model",
                    "ollama-r1-distill",
                    "--prompts",
                    str(prompts_path),
                    "--rollouts",
                    "4",
                    "--output-json",
                    str(out_json),
                    "--output-md",
                    str(out_md),
                    "--quiet",
                ]
            )
            self.assertEqual(rc, 0)
            # Server emitted 1 choice per call -> at least 4 * len(records) requests + 1 retry.
            self.assertGreaterEqual(state.request_count, 4 * len(records) + 1)

            report = json.loads(out_json.read_text(encoding="utf-8"))
            md = out_md.read_text(encoding="utf-8")

            self.assertFalse(report["audit"]["logprobs_available"])
            self.assertTrue(report["audit"]["degraded_to_blackbox"])
            self.assertEqual(report["audit"]["scar_cal_mode"], "blackbox")
            self.assertEqual(report["audit"]["scar_plus_g_mode"], "blackbox+g")
            self.assertIn("G", report["audit"]["scar_plus_g_active_axes"])
            self.assertNotIn("S", report["audit"]["scar_plus_g_active_axes"])
            self.assertNotIn("R", report["audit"]["scar_plus_g_active_axes"])
            self.assertGreater(
                report["metrics"]["scar_plus_g_roc_auc"],
                report["metrics"]["scar_cal_roc_auc"],
            )
            self.assertGreaterEqual(report["metrics"]["axis_g_only_roc_auc"], 0.85)
            self.assertIn("seamlessly degraded to `blackbox+g`", md)

    def test_pyproject_metadata_and_offline_entrypoint_dispatch(self) -> None:
        pyproject_path = _LAB_DIR / "pyproject.toml"
        self.assertTrue(pyproject_path.is_file())
        content = pyproject_path.read_text(encoding="utf-8")
        self.assertIn('name = "scar-audit"', content)
        self.assertIn('license = "MIT"', content)
        self.assertNotIn("license = {", content)
        self.assertIn('packages = ["scar_audit"]', content)
        self.assertNotIn("py-modules", content)
        self.assertIn('scar-audit = "scar_audit.live_auditor:scar_audit_entrypoint"', content)
        self.assertIn('scar-audit-jsonl = "scar_audit.cli:main"', content)

        # Verify unified entrypoint dispatches `--input` to offline JSONL auditor cleanly.
        records = demo._generate_condition_dataset("verbatim", n_per_class=6, rollouts_per_prompt=3, seed=77)
        with tempfile.TemporaryDirectory() as tmpdir:
            in_path = Path(tmpdir) / "in.jsonl"
            out_path = Path(tmpdir) / "out.jsonl"
            with open(in_path, "w", encoding="utf-8") as fh:
                for r in records:
                    fh.write(json.dumps(r.to_dict()) + "\n")
            rc = live_auditor.scar_audit_entrypoint(
                ["--input", str(in_path), "--output", str(out_path), "--mode", "full+g", "--quiet"]
            )
            self.assertEqual(rc, 0)
            self.assertEqual(len(out_path.read_text(encoding="utf-8").strip().splitlines()), len(records))

    def test_scar_audit_package_namespace_and_shim_identity(self) -> None:
        import scar_audit
        import scar_audit.cli as pkg_cli
        import scar_audit.live_auditor as pkg_live
        import scar_audit.scar as pkg_scar
        import scar_audit.structural_axis as pkg_struct

        self.assertEqual(scar_audit.__version__, "0.2.1")
        # Backward-compatible root shims re-export the exact same classes/functions.
        self.assertIs(Rollout, pkg_scar.Rollout)
        self.assertIs(PromptAuditRecord, pkg_scar.PromptAuditRecord)
        self.assertIs(SCARCalibrator, pkg_scar.SCARCalibrator)
        self.assertIs(extract_skeleton, pkg_struct.extract_skeleton)
        self.assertIs(cli.main, pkg_cli.main)
        self.assertIs(live_auditor.scar_audit_entrypoint, pkg_live.scar_audit_entrypoint)

        # Every package module must remain Python 3.9.6 compatible with future annotations.
        for py_file in sorted((_LAB_DIR / "scar_audit").glob("*.py")):
            first_line = py_file.read_text(encoding="utf-8").splitlines()[0].strip()
            self.assertEqual(
                first_line,
                "from __future__ import annotations",
                msg=f"{py_file.name} missing future annotations header",
            )


if __name__ == "__main__":
    unittest.main()
