from __future__ import annotations

import ast
import json
import math
import os
import sys
import time
import unittest

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np

from birch_tc import (
    BirchTCConfig,
    BirchTCIndex,
    compute_attention_metrics,
    compute_leaf_summary,
    exact_sdpa,
)
from demo import (
    run_adversarial_decoy_needle_benchmark,
    run_demo,
    run_diffuse_prose_benchmark,
    run_standard_niah_benchmark,
)
from quant_p2p import (
    QuantizedBirchTC,
    dequantize_4bit_asymmetric,
    quantize_4bit_asymmetric,
)


class TestExactSDPA(unittest.TestCase):
    def test_single_and_gqa_shapes_and_stability(self) -> None:
        rng = np.random.default_rng(1)
        N, d, d_v, G = 128, 32, 48, 4
        K = rng.normal(0.0, 1.0, size=(N, d))
        V = rng.normal(0.0, 1.0, size=(N, d_v))
        Q = rng.normal(0.0, 1.0, size=(G, d))

        out_g, log_z_g, w_g = exact_sdpa(Q, K, V)
        self.assertEqual(out_g.shape, (G, d_v))
        self.assertEqual(log_z_g.shape, (G,))
        self.assertEqual(w_g.shape, (G, N))
        np.testing.assert_allclose(w_g.sum(axis=1), np.ones(G), atol=1e-12)

        # Single-query consistency with head 0
        out_0, log_z_0, w_0 = exact_sdpa(Q[0], K, V)
        self.assertEqual(out_0.shape, (d_v,))
        np.testing.assert_allclose(out_0, out_g[0], atol=1e-12)
        np.testing.assert_allclose(float(log_z_0), float(log_z_g[0]), atol=1e-12)
        np.testing.assert_allclose(w_0, w_g[0], atol=1e-12)

        # Numerical stability under large logits (no overflow/NaN)
        out_big, log_z_big, w_big = exact_sdpa(Q[0] * 500.0, K, V)
        self.assertTrue(np.all(np.isfinite(out_big)))
        self.assertTrue(np.isfinite(float(log_z_big)))
        self.assertAlmostEqual(float(w_big.sum()), 1.0, places=12)


class TestP2MAndBirchTree(unittest.TestCase):
    def test_leaf_summary_spectral_identities(self) -> None:
        rng = np.random.default_rng(7)
        n, d, d_v, r = 48, 32, 24, 4
        K_leaf = rng.normal(0.5, 1.2, size=(n, d))
        V_leaf = rng.normal(-0.3, 0.8, size=(n, d_v)) + np.dot(K_leaf[:, :4], rng.normal(size=(4, d_v)))
        indices = np.arange(n, dtype=np.int64)

        summary = compute_leaf_summary(0, K_leaf, V_leaf, indices, rank=r)

        # Mean checks
        np.testing.assert_allclose(summary.mu, K_leaf.mean(axis=0), atol=1e-12)
        np.testing.assert_allclose(summary.v_bar, V_leaf.mean(axis=0), atol=1e-12)

        # Orthonormality U^T U = I_r
        self.assertEqual(summary.U.shape, (d, r))
        np.testing.assert_allclose(np.dot(summary.U.T, summary.U), np.eye(r), atol=1e-11)

        # Eigenvalues match exact top-r eigenvalues of (1/n) dK^T dK
        dK = K_leaf - summary.mu[None, :]
        dV = V_leaf - summary.v_bar[None, :]
        cov = np.dot(dK.T, dK) / float(n)
        eigvals_exact = np.linalg.eigvalsh(cov)[::-1][:r]
        np.testing.assert_allclose(summary.lam, eigvals_exact, atol=1e-10)
        # Verify U are eigenvectors: cov @ U = U @ diag(lam)
        np.testing.assert_allclose(
            np.dot(cov, summary.U),
            summary.U * summary.lam[None, :],
            atol=1e-10,
        )

        # Eq. 9: W_p2 = (1/n) * dV^T @ (dK @ U)
        W_expected = np.dot(dV.T, np.dot(dK, summary.U)) / float(n)
        self.assertEqual(summary.W_p2.shape, (d_v, r))
        np.testing.assert_allclose(summary.W_p2, W_expected, atol=1e-12)

    def test_small_leaf_edge_cases(self) -> None:
        rng = np.random.default_rng(11)
        d, d_v, r = 16, 12, 4
        for n in (1, 2, 3):
            K_leaf = rng.normal(size=(n, d))
            V_leaf = rng.normal(size=(n, d_v))
            idx = np.arange(n, dtype=np.int64)
            summary = compute_leaf_summary(0, K_leaf, V_leaf, idx, rank=r)
            self.assertEqual(summary.U.shape, (d, r))
            self.assertEqual(summary.lam.shape, (r,))
            self.assertEqual(summary.W_p2.shape, (d_v, r))
            np.testing.assert_allclose(np.dot(summary.U.T, summary.U), np.eye(r), atol=1e-11)
            self.assertTrue(np.all(summary.lam >= 0.0))
            if n == 1:
                np.testing.assert_allclose(summary.lam, np.zeros(r), atol=1e-12)
                np.testing.assert_allclose(summary.W_p2, np.zeros((d_v, r)), atol=1e-12)

    def test_birch_partition_invariants_and_incremental_append(self) -> None:
        rng = np.random.default_rng(19)
        N, d = 512, 32
        K = rng.normal(0.0, 1.0, size=(N, d))
        V = rng.normal(0.0, 1.0, size=(N, d))
        cfg = BirchTCConfig(max_leaf_size=32, branching_factor=8, threshold=3.5, rank=4)
        index = BirchTCIndex(cfg).build(K, V)

        # Every leaf satisfies 1 <= n <= max_leaf_size, and token indices partition {0..N-1}
        seen: list[int] = []
        for lf in index.leaves:
            self.assertGreaterEqual(lf.n, 1)
            self.assertLessEqual(lf.n, cfg.max_leaf_size)
            seen.extend(lf.indices.tolist())
        self.assertEqual(len(seen), N)
        self.assertEqual(sorted(seen), list(range(N)))

        # Incremental autoregressive append maintains partition invariant
        for step in range(10):
            new_id = index.append(rng.normal(size=d), rng.normal(size=d))
            self.assertEqual(new_id, N + step)
        self.assertEqual(index.num_tokens, N + 10)
        seen_after: list[int] = []
        for lf in index.leaves:
            self.assertLessEqual(lf.n, cfg.max_leaf_size)
            seen_after.extend(lf.indices.tolist())
        self.assertEqual(sorted(seen_after), list(range(N + 10)))

    def test_config_rejects_leaf_size_above_64(self) -> None:
        with self.assertRaises(ValueError):
            BirchTCConfig(max_leaf_size=65)


class TestM2PAndEVTMAC(unittest.TestCase):
    def test_quadrupole_eq6_to_10_exact_formula_and_clamp(self) -> None:
        rng = np.random.default_rng(23)
        K = rng.normal(0.0, 1.0, size=(64, 32))
        V = rng.normal(0.0, 1.0, size=(64, 32)) + 0.8 * K
        cfg = BirchTCConfig(max_leaf_size=64, threshold=100.0, rank=4, quad_cap=1.5)
        index = BirchTCIndex(cfg).build(K, V)
        self.assertEqual(index.num_leaves, 1)
        lf = index.leaves[0]

        # Moderate query (unclamped)
        q_tilde = rng.normal(0.0, 0.3, size=(1, 32))
        log_z_2, v_2, sigma_sq, c = index.quadrupole_m2p(q_tilde)

        c_ref = np.dot(lf.U.T, q_tilde[0])
        sigma_sq_ref = float(np.sum(lf.lam * (c_ref ** 2)))
        s_mu_ref = float(np.dot(q_tilde[0], lf.mu))
        log_z_ref = math.log(lf.n) + s_mu_ref + min(0.5 * sigma_sq_ref, 1.5)
        v_ref = lf.v_bar + np.dot(lf.W_p2, c_ref)

        np.testing.assert_allclose(c[0, 0], c_ref, atol=1e-12)
        self.assertAlmostEqual(float(sigma_sq[0, 0]), sigma_sq_ref, places=12)
        self.assertAlmostEqual(float(log_z_2[0, 0]), log_z_ref, places=12)
        np.testing.assert_allclose(v_2[0, 0], v_ref, atol=1e-12)

        # Large query triggers quad_cap = 1.5 clamp
        q_huge = q_tilde * 50.0
        log_z_huge, _, sigma_sq_huge, _ = index.quadrupole_m2p(q_huge)
        self.assertGreater(0.5 * float(sigma_sq_huge[0, 0]), 1.5)
        expected_clamped = math.log(lf.n) + float(np.dot(q_huge[0], lf.mu)) + 1.5
        self.assertAlmostEqual(float(log_z_huge[0, 0]), expected_clamped, places=11)

    def test_stein_quadrupole_beats_monopole_on_correlated_cluster(self) -> None:
        rng = np.random.default_rng(31)
        d = 32
        # Build 4 strongly correlated anisotropic clusters
        K_list, V_list = [], []
        for c_id in range(4):
            center = rng.normal(0.0, 2.0, size=d)
            basis, _ = np.linalg.qr(rng.normal(size=(d, 4)))
            z = rng.normal(0.0, 1.0, size=(60, 4)) * np.array([1.0, 0.8, 0.6, 0.4])
            K_c = center[None, :] + np.dot(z, basis.T) + rng.normal(0.0, 0.05, size=(60, d))
            v_proj, _ = np.linalg.qr(rng.normal(size=(d, 4)))
            V_c = rng.normal(0.0, 0.5, size=(1, d)) + np.dot(z, (v_proj * 1.5).T)
            K_list.append(K_c)
            V_list.append(V_c)
        K = np.vstack(K_list)
        V = np.vstack(V_list)

        cfg = BirchTCConfig(max_leaf_size=64, threshold=3.0, rank=4)
        index = BirchTCIndex(cfg).build(K, V)

        err_p0, err_p2 = [], []
        for _ in range(16):
            q = rng.normal(0.0, 1.2, size=d)
            ex_out, _, ex_w = exact_sdpa(q, K, V)
            res_p0 = index.attend(q, mode="pure_monopole")
            res_p2 = index.attend(q, mode="pure_quadrupole")
            err_p0.append(compute_attention_metrics(ex_out, ex_w, res_p0, index.leaves)["rel_l2_error"])
            err_p2.append(compute_attention_metrics(ex_out, ex_w, res_p2, index.leaves)["rel_l2_error"])

        self.assertLess(float(np.mean(err_p2)), 0.5 * float(np.mean(err_p0)))

    def test_evt_mac_threshold_scaling_ucb_cap_and_gqa_union(self) -> None:
        cfg = BirchTCConfig(tau_0=0.05, m_ref=64, tau_p2_ratio=0.25, beta=2.2, ucb_cap=9.0)
        index = BirchTCIndex(cfg)

        # Threshold scaling formula: tau_p2p(M) = tau_0 * min(1, (M_ref/M)^0.75)
        t_p2p_32, t_p2_32 = index.compute_thresholds(32)
        self.assertAlmostEqual(t_p2p_32, 0.05, places=12)
        self.assertAlmostEqual(t_p2_32, 0.25 * 0.05, places=12)

        t_p2p_256, t_p2_256 = index.compute_thresholds(256)
        expected_256 = 0.05 * ((64.0 / 256.0) ** 0.75)
        self.assertAlmostEqual(t_p2p_256, expected_256, places=12)
        self.assertAlmostEqual(t_p2_256, 0.25 * expected_256, places=12)

        # Build index and verify GQA-group union & disjoint tier partition
        rng = np.random.default_rng(43)
        K = rng.normal(0.0, 1.5, size=(400, 32))
        V = rng.normal(0.0, 1.0, size=(400, 32))
        index.build(K, V)

        Q = rng.normal(0.0, 3.0, size=(6, 32))  # G=6 GQA query heads
        q_tilde, _ = index._prepare_query(Q)
        routing = index.route_evt_mac(q_tilde)

        # Disjoint & exhaustive partition of all M leaves
        M = index.num_leaves
        total_assigned = routing.p2p_mask.astype(int) + routing.p2_mask.astype(int) + routing.p0_mask.astype(int)
        np.testing.assert_array_equal(total_assigned, np.ones(M, dtype=int))

        # GQA union property: every head's P2P set is a subset of group P2P union
        for g in range(6):
            self.assertTrue(np.all(routing.p2p_mask[routing.per_head_p2p[g]]))
        np.testing.assert_array_equal(routing.p2p_mask, np.any(routing.per_head_p2p, axis=0))

        # UCB cap verification with huge query
        q_huge = q_tilde * 100.0
        routing_huge = index.route_evt_mac(q_huge)
        s_mu_huge = np.dot(q_huge, index.mu_all.T)
        boost = routing_huge.s_ucb - s_mu_huge
        self.assertLessEqual(float(np.max(boost)), cfg.ucb_cap + 1e-11)


class TestQuantizedP2PAndOffload(unittest.TestCase):
    def test_4bit_nibble_pack_unpack_roundtrip_and_edge_cases(self) -> None:
        rng = np.random.default_rng(55)
        # Test both even and odd element counts and constant channels
        for shape in ((64, 64), (17, 13), (1, 9)):
            for gran in ("per_channel", "per_leaf"):
                X = rng.normal(0.0, 2.0, size=shape)
                if shape[1] > 2:
                    X[:, 0] = 3.25  # Constant channel edge case (x_max == x_min)
                qm = quantize_4bit_asymmetric(X, granularity=gran)
                self.assertEqual(qm.packed.dtype, np.uint8)
                self.assertEqual(qm.packed.size, (shape[0] * shape[1] + 1) // 2)
                X_hat = dequantize_4bit_asymmetric(qm)
                self.assertEqual(X_hat.shape, shape)
                self.assertTrue(np.all(np.isfinite(X_hat)))

                # Max quantization error <= half a bin + float16 metadata rounding tolerance
                if gran == "per_channel":
                    spans = X.max(axis=0) - X.min(axis=0)
                    max_err = np.max(np.abs(X - X_hat), axis=0)
                    self.assertTrue(np.all(max_err <= (spans / 30.0) + 2e-2))

    def test_quantized_birch_tc_vram_compression_and_accuracy(self) -> None:
        rng = np.random.default_rng(77)
        N, d = 1024, 64
        # 20 clusters of ~51 tokens with structured cluster means for K and V
        k_centers = rng.normal(0.0, 2.2, size=(20, d))
        v_centers = rng.normal(0.0, 1.5, size=(20, d))
        K = np.vstack([k_centers[i // 52] + rng.normal(0.0, 0.35, size=(1, d)) for i in range(N)])
        V = np.vstack([v_centers[i // 52] + rng.normal(0.0, 0.25, size=(1, d)) for i in range(N)])

        cfg = BirchTCConfig(max_leaf_size=64, threshold=3.2, rank=4)
        index = BirchTCIndex(cfg).build(K, V)
        q_engine = QuantizedBirchTC(index, granularity="per_channel")

        # Run 8 GQA queries
        errs_fp32, errs_q4, kl_q4 = [], [], []
        for _ in range(8):
            Q = rng.normal(0.0, 1.5, size=(4, d))
            ex_out, _, ex_w = exact_sdpa(Q, K, V)
            res_fp32 = index.attend(Q, mode="birch_tc")
            res_q4 = q_engine.attend(Q)
            errs_fp32.append(compute_attention_metrics(ex_out, ex_w, res_fp32, index.leaves)["rel_l2_error"])
            m_q4 = compute_attention_metrics(ex_out, ex_w, res_q4, index.leaves)
            errs_q4.append(m_q4["rel_l2_error"])
            kl_q4.append(m_q4["leaf_kl_div"])

        mean_fp32 = float(np.mean(errs_fp32))
        mean_q4 = float(np.mean(errs_q4))
        self.assertLess(mean_q4, 0.05)
        self.assertLess(abs(mean_q4 - mean_fp32), 0.015)
        self.assertLess(float(np.mean(kl_q4)), 0.01)

        vram = q_engine.estimate_vram_footprint(hot_fraction=0.25)
        # Vanilla BIRCH-TC exceeds FP32/FP16 KV (Section 7 gap)
        self.assertGreater(vram["vanilla_overhead_vs_fp32"], 1.0)
        self.assertGreater(vram["vanilla_overhead_vs_fp16"], 1.0)
        # 4-bit P2P compresses KV by > 5.5x vs FP32 and total VRAM (incl. summaries) by > 3.5x
        self.assertGreater(vram["quant_kv_compression_vs_fp32"], 5.5)
        self.assertGreater(vram["total_compression_vs_fp32"], 3.5)
        # Cold-leaf offload strictly improves VRAM over all-resident 4-bit P2P
        self.assertGreater(vram["offload_compression_vs_fp32"], vram["total_compression_vs_fp32"])
        self.assertGreater(vram["offloaded_host_ram_bytes"], 0.0)

    def test_pure_4bit_p2p_vs_fp32_exact_sdpa(self) -> None:
        """Force all leaves to P2P (tau_0=1e-9) to isolate pure 4-bit quantization error."""
        rng = np.random.default_rng(88)
        N, d = 256, 64
        centers = rng.normal(0.0, 2.0, size=(8, d))
        v_centers = rng.normal(0.0, 1.5, size=(8, d))
        K = np.vstack([centers[i // 32] + rng.normal(0.0, 0.25, size=(1, d)) for i in range(N)])
        V = np.vstack([v_centers[i // 32] + rng.normal(0.0, 0.25, size=(1, d)) for i in range(N)])

        cfg = BirchTCConfig(max_leaf_size=64, threshold=2.5, rank=4, tau_0=1e-9)
        index = BirchTCIndex(cfg).build(K, V)
        q_engine = QuantizedBirchTC(index, granularity="per_channel")

        Q = rng.normal(0.0, 1.2, size=(4, d))
        ex_out, _, ex_w = exact_sdpa(Q, K, V)
        res_fp32 = index.attend(Q, mode="birch_tc")
        res_q4 = q_engine.attend(Q)

        # FP32 all-P2P must match exact SDPA to machine precision
        np.testing.assert_allclose(res_fp32.output, ex_out, atol=1e-11)
        # 4-bit all-P2P must have tiny L2 and KL error vs FP32 exact SDPA
        m_q4 = compute_attention_metrics(ex_out, ex_w, res_q4, index.leaves)
        self.assertAlmostEqual(m_q4["p2p_leaf_fraction"], 1.0, places=6)
        self.assertLess(m_q4["rel_l2_error"], 0.025)
        self.assertLess(m_q4["leaf_kl_div"], 0.005)

    def test_birch_drop_empty_p2p_fallback(self) -> None:
        rng = np.random.default_rng(99)
        K = rng.normal(0.0, 1.0, size=(128, 32))
        V = rng.normal(0.0, 1.0, size=(128, 32))
        cfg = BirchTCConfig(max_leaf_size=32, threshold=2.0, tau_0=0.9999)
        index = BirchTCIndex(cfg).build(K, V)
        Q = rng.normal(0.0, 0.5, size=(2, 32))
        res = index.attend(Q, mode="birch_drop")
        self.assertTrue(np.all(np.isfinite(res.output)))
        self.assertGreater(res.p2p_leaf_fraction, 0.0)


class TestEnvironmentCompliance(unittest.TestCase):
    def test_future_annotations_and_clean_imports(self) -> None:
        forbidden_roots = {"torch", "pytest", "sklearn"}
        for fname in ("birch_tc.py", "quant_p2p.py", "demo.py", "test_lab.py"):
            path = os.path.join(_THIS_DIR, fname)
            with open(path, "r", encoding="utf-8") as fh:
                src = fh.read()
            self.assertTrue(
                src.lstrip().startswith("from __future__ import annotations"),
                f"{fname} must start with 'from __future__ import annotations'",
            )
            tree = ast.parse(src, filename=fname)
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        root = alias.name.split(".")[0]
                        self.assertNotIn(root, forbidden_roots, f"Forbidden import '{root}' in {fname}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    root = node.module.split(".")[0]
                    self.assertNotIn(root, forbidden_roots, f"Forbidden import '{root}' in {fname}")


class TestEndToEndBenchmarks(unittest.TestCase):
    def test_diffuse_prose_ordering(self) -> None:
        res = run_diffuse_prose_benchmark(seed=42)
        m = res["methods"]
        # BIRCH-TC strictly beats both Hard Pruning (Birch-drop) and Monopole-only
        self.assertLess(m["birch_tc"]["rel_l2_error"], m["monopole"]["rel_l2_error"])
        self.assertLess(m["birch_tc"]["leaf_kl_div"], m["monopole"]["leaf_kl_div"])
        self.assertLess(m["monopole"]["rel_l2_error"], m["birch_drop"]["rel_l2_error"])
        # 4-bit P2P stays close to FP32 BIRCH-TC while compressing VRAM
        self.assertLess(m["birch_tc_4bit_p2p"]["rel_l2_error"], 0.05)
        self.assertGreater(res["vram"]["offload_compression_vs_fp32"], 4.0)

    def test_standard_niah_high_recall(self) -> None:
        res = run_standard_niah_benchmark(seed=101)
        self.assertGreater(res["needle_true_attention_mass"], 0.80)
        self.assertAlmostEqual(res["needle_p2p_recall"], 1.0, places=6)
        self.assertLess(res["methods"]["birch_tc"]["rel_l2_error"], 0.02)
        self.assertLess(res["methods"]["birch_tc_4bit_p2p"]["rel_l2_error"], 0.02)

    def test_adversarial_decoy_needle_exposes_evt_mac_dilution(self) -> None:
        res = run_adversarial_decoy_needle_benchmark(seed=2026)
        # Needle genuinely absorbed into a large low-variance decoy leaf
        self.assertGreaterEqual(res["needle_leaf_size"], 32)
        self.assertGreater(res["needle_z_score"], 5.0)
        self.assertGreater(res["needle_true_attention_mass"], 0.50)
        # Standard EVT-MAC beta=2.2 fails to route the decoy leaf to P2P
        self.assertLess(res["needle_p2p_recall"], 0.5)
        self.assertGreater(res["methods"]["birch_tc"]["rel_l2_error"], 0.5)
        # 1-float Adaptive Outlier Guard restores 100% P2P recall and low L2 error
        og = res["outlier_guard_mitigation"]
        self.assertAlmostEqual(og["needle_p2p_recall"], 1.0, places=6)
        self.assertLess(og["rel_l2_error"], 0.05)
        # Samuelson bound beta=sqrt(n-1) also recovers the needle
        sam = res["samuelson_beta_mitigation"]
        self.assertAlmostEqual(sam["needle_p2p_recall"], 1.0, places=6)
        self.assertLess(sam["rel_l2_error"], 0.05)

    def test_run_demo_contract_and_speed(self) -> None:
        t0 = time.perf_counter()
        out = run_demo()
        elapsed = time.perf_counter() - t0
        self.assertIsInstance(out, dict)
        self.assertLess(elapsed, 5.0)
        self.assertEqual(out["paper"], "arXiv:2612.18616")
        self.assertIn("scenarios", out)
        for key in ("diffuse_prose", "standard_niah", "adversarial_decoy_needle"):
            self.assertIn(key, out["scenarios"])
            self.assertIn("birch_tc_outlier_guard", out["scenarios"][key]["methods"])
        # Must be cleanly JSON-serializable
        encoded = json.dumps(out)
        self.assertGreater(len(encoded), 100)


class TestAdaptiveOutlierGuard(unittest.TestCase):
    def test_leaf_summary_r_max_and_crest_factor(self) -> None:
        rng = np.random.default_rng(123)
        d = 64
        # Tight 63-point decoy cluster + 1 outlier at distance 4.0
        K_decoy = rng.normal(0.0, 0.05, size=(63, d))
        k_out = np.zeros((1, d), dtype=np.float64)
        k_out[0, 0] = 4.0
        K_leaf = np.vstack([K_decoy, k_out])
        V_leaf = rng.normal(0.0, 1.0, size=(64, d))

        summary = compute_leaf_summary(0, K_leaf, V_leaf, np.arange(64), rank=4)
        dK = K_leaf - K_leaf.mean(axis=0, keepdims=True)
        expected_rmax = float(np.max(np.linalg.norm(dK, axis=1)))
        self.assertAlmostEqual(summary.r_max, expected_rmax, places=11)
        self.assertGreater(summary.crest_factor, 4.5)
        self.assertGreater(summary.r_max_eff, 1.5)

        # Single-token leaf edge case: r_max == 0, r_max_eff == 0
        s1 = compute_leaf_summary(1, K_leaf[:1], V_leaf[:1], np.array([0]), rank=4)
        self.assertEqual(s1.r_max, 0.0)
        self.assertEqual(s1.r_max_eff, 0.0)
        self.assertEqual(s1.crest_factor, 0.0)

    def test_config_flag_matches_mode_override(self) -> None:
        rng = np.random.default_rng(321)
        K = rng.normal(0.0, 1.5, size=(256, 32))
        K[-1] = K[0] + 5.0 * np.eye(32)[0]
        V = rng.normal(0.0, 1.0, size=(256, 32))
        Q = rng.normal(0.0, 2.0, size=(4, 32))

        idx_off = BirchTCIndex(BirchTCConfig(max_leaf_size=64, threshold=4.0, use_outlier_guard=False)).build(K, V)
        idx_on = BirchTCIndex(BirchTCConfig(max_leaf_size=64, threshold=4.0, use_outlier_guard=True)).build(K, V)

        res_mode = idx_off.attend(Q, mode="birch_tc_outlier_guard")
        res_cfg = idx_on.attend(Q, mode="birch_tc")
        np.testing.assert_allclose(res_mode.output, res_cfg.output, atol=1e-12)
        assert res_mode.routing is not None and res_cfg.routing is not None
        np.testing.assert_array_equal(res_mode.routing.p2p_mask, res_cfg.routing.p2p_mask)

    def test_outlier_guard_keeps_diffuse_p2p_lean_vs_samuelson(self) -> None:
        dp = run_diffuse_prose_benchmark(seed=42)
        m = dp["methods"]
        # Guard must keep diffuse P2P strictly below blanket Samuelson and near vanilla
        self.assertLess(
            m["birch_tc_outlier_guard"]["p2p_token_fraction"],
            m["samuelson_beta"]["p2p_token_fraction"],
        )
        self.assertLessEqual(
            m["birch_tc_outlier_guard"]["p2p_token_fraction"] - m["birch_tc"]["p2p_token_fraction"],
            0.01,
        )
        self.assertLess(
            m["birch_tc_outlier_guard"]["rel_l2_error"],
            m["samuelson_beta"]["rel_l2_error"],
        )

    def test_outlier_guard_catches_hidden_5th_pc_needle(self) -> None:
        """Needle placed in the 5th principal component (orthogonal to top-r=4 U, so sigma_hat=0)."""
        rng = np.random.default_rng(777)
        d = 64
        # Build 12 normal haystack leaves
        K_parts, V_parts = [], []
        basis_all, _ = np.linalg.qr(rng.normal(size=(d, d)))
        for c in range(12):
            center = 5.0 * basis_all[:, c]
            K_parts.append(center[None, :] + rng.normal(0.0, 0.2, size=(50, d)))
            V_parts.append(rng.normal(0.0, 0.5, size=(50, d)))

        # Build 1 decoy leaf of 64 keys whose top-4 variance lives in basis[:, 20:24] (exact var 0.28 each),
        # while 1 hidden needle sits along basis[:, 24] (5th PC -> strictly orthogonal to top-4 U, sigma_hat=0!)
        decoy_center = 5.0 * basis_all[:, 19]
        z4_raw = rng.normal(0.0, 1.0, size=(63, 4))
        z4_raw -= z4_raw.mean(axis=0, keepdims=True)
        q4, _ = np.linalg.qr(z4_raw)
        # Scale each of the 4 orthonormal columns so (1/64) ||col||^2 = 0.28 > 3.8^2/64 = 0.225
        z4 = q4 * math.sqrt(64.0 * 0.28)
        K_dec = decoy_center[None, :] + np.dot(z4, basis_all[:, 20:24].T)
        u_hidden = basis_all[:, 24]
        k_needle = decoy_center + 3.8 * u_hidden
        v_needle = 12.0 * basis_all[:, 30]
        K_dec_full = np.vstack([K_dec, k_needle[None, :]])
        V_dec_full = np.vstack([rng.normal(0.0, 0.2, size=(63, d)), v_needle[None, :]])

        K = np.vstack(K_parts + [K_dec_full])
        V = np.vstack(V_parts + [V_dec_full])
        needle_idx = K.shape[0] - 1

        cfg = BirchTCConfig(max_leaf_size=64, threshold=1.8, rank=4, beta=2.2, tau_0=0.05)
        index = BirchTCIndex(cfg).build(K, V)
        needle_lid = next(lf.leaf_id for lf in index.leaves if needle_idx in lf.indices)

        # Query aligned with hidden 5th PC + warm haystack cluster 0
        q = (3.2 * math.sqrt(d)) * u_hidden + (1.1 * math.sqrt(d)) * basis_all[:, 0]
        q_tilde, _ = index._prepare_query(q)
        ex_out, _, ex_w = exact_sdpa(q, K, V)
        self.assertGreater(float(ex_w[needle_idx]), 0.70)

        # Verify top-4 spectral sigma_hat along u_hidden is strictly ~0 (pure 5th PC!)
        _, _, sigma_sq, _ = index.quadrupole_m2p(q_tilde)
        self.assertLess(float(sigma_sq[0, needle_lid]), 1e-10)

        # Vanilla rank-4 EVT-MAC misses the 5th-PC needle
        r_van = index.route_evt_mac(q_tilde, use_outlier_guard=False)
        self.assertFalse(bool(r_van.p2p_mask[needle_lid]))

        # 1-float Adaptive Outlier Guard catches it via full-space r_max_eff
        r_og = index.route_evt_mac(q_tilde, use_outlier_guard=True)
        self.assertTrue(bool(r_og.p2p_mask[needle_lid]))
        res_og = index.attend(q, mode="birch_tc_outlier_guard")
        m_og = compute_attention_metrics(ex_out, ex_w, res_og, index.leaves)
        self.assertLess(m_og["rel_l2_error"], 0.02)

    def test_outlier_guard_high_norm_real_llm_5th_pc_scale(self) -> None:
        """Real Qwen2.5-7B-Instruct logit regime (s_needle - s_mu ~ 60 > 9.0, rank-4 sigma=0)."""
        rng = np.random.default_rng(2026)
        d = 128
        basis_all, _ = np.linalg.qr(rng.normal(size=(d, d)))

        # 16 normal real-LLM-scale haystack leaves (norm ~ 20, low crest < 2.45)
        K_parts, V_parts = [], []
        for c in range(16):
            center = 20.0 * basis_all[:, c]
            K_parts.append(center[None, :] + rng.normal(0.0, 0.35, size=(50, d)))
            V_parts.append(rng.normal(0.0, 0.5, size=(50, d)))

        # Decoy leaf with 4 strong axes + 1 hidden 5th-PC needle (r_max ~ 32, crest ~ 3.1 > 2.45)
        decoy_center = 90.0 * basis_all[:, 25]
        delta_5 = 32.0
        sigma_axis = 0.145 * delta_5
        signs = np.zeros((63, 4), dtype=np.float64)
        for j in range(63):
            for a in range(4):
                signs[j, a] = 1.0 if ((j >> a) & 1) == 0 else -1.0
        signs -= signs.mean(axis=0, keepdims=True)
        for a in range(4):
            signs[:, a] *= sigma_axis / float(np.std(signs[:, a]))
        K_dec = decoy_center[None, :] + np.dot(signs, basis_all[:, 26:30].T)
        u_hidden = basis_all[:, 30]
        k_needle = decoy_center + delta_5 * u_hidden
        v_needle = 15.0 * basis_all[:, 40]
        K_dec_full = np.vstack([K_dec, k_needle[None, :]])
        V_dec_full = np.vstack([rng.normal(0.0, 0.2, size=(63, d)), v_needle[None, :]])

        K = np.vstack(K_parts + [K_dec_full])
        V = np.vstack(V_parts + [V_dec_full])
        needle_idx = K.shape[0] - 1

        cfg = BirchTCConfig(max_leaf_size=64, threshold=12.0, rank=4, beta=2.2, tau_0=0.05)
        index = BirchTCIndex(cfg).build(K, V)
        needle_lid = next(lf.leaf_id for lf in index.leaves if needle_idx in lf.indices)
        needle_lf = index.leaves[needle_lid]
        self.assertEqual(needle_lf.n, 64)
        self.assertGreater(needle_lf.crest_factor, 2.95)
        # Normal haystack leaves must NOT trigger the guard
        normal_triggers = sum(
            1 for lf in index.leaves if lf.leaf_id != needle_lid and lf.r_max_eff > 0.0
        )
        self.assertEqual(normal_triggers, 0)

        # Query matching real Qwen2.5-7B logits: s_mu ~ -11, bg_max ~ +15, s_needle ~ +55 (delta ~ 66 > 9.0!)
        q = (
            (2.1 * math.sqrt(d)) * u_hidden
            - (0.12 * math.sqrt(d)) * basis_all[:, 25]
            + (0.75 * math.sqrt(d)) * basis_all[:, 0]
        )
        q_tilde, _ = index._prepare_query(q)
        s_mu = float(np.dot(needle_lf.mu, q_tilde[0]))
        s_needle = float(np.dot(k_needle, q_tilde[0]))
        self.assertGreater(s_needle - s_mu, 55.0)
        ex_out, _, ex_w = exact_sdpa(q, K, V)
        self.assertGreater(float(ex_w[needle_idx]), 0.99)

        # Confirm rank-4 sigma_hat is strictly 0
        _, _, sigma_sq, _ = index.quadrupole_m2p(q_tilde)
        self.assertLess(float(sigma_sq[0, needle_lid]), 1e-10)

        # With the old shared ucb_cap=9.0 on outlier boost, real-LLM scale gets choked!
        index.config.outlier_ucb_cap = 9.0
        r_old_cap = index.route_evt_mac(q_tilde, use_outlier_guard=True)
        self.assertFalse(bool(r_old_cap.p2p_mask[needle_lid]))

        # With separate crest-triggered outlier_ucb_cap=80.0 (default), 100% rescue!
        index.config.outlier_ucb_cap = 80.0
        r_new_cap = index.route_evt_mac(q_tilde, use_outlier_guard=True)
        self.assertTrue(bool(r_new_cap.p2p_mask[needle_lid]))
        res_og = index.attend(q, mode="birch_tc_outlier_guard")
        m_og = compute_attention_metrics(ex_out, ex_w, res_og, index.leaves)
        self.assertLess(m_og["rel_l2_error"], 0.02)

    def test_quantized_birch_tc_with_outlier_guard_and_summary_accounting(self) -> None:
        rng = np.random.default_rng(909)
        d = 64
        K_hay = rng.normal(0.0, 1.2, size=(256, d))
        V_hay = rng.normal(0.0, 0.5, size=(256, d))
        idx_plain = BirchTCIndex(BirchTCConfig(max_leaf_size=64, threshold=4.0, use_outlier_guard=False)).build(K_hay, V_hay)
        idx_guard = BirchTCIndex(BirchTCConfig(max_leaf_size=64, threshold=4.0, use_outlier_guard=True)).build(K_hay, V_hay)
        q_plain = QuantizedBirchTC(idx_plain)
        q_guard = QuantizedBirchTC(idx_guard)
        # Exactly 1 extra FP16 float (2 bytes) per leaf
        self.assertEqual(
            q_guard.summary_nbytes(dtype_bytes=2) - q_plain.summary_nbytes(dtype_bytes=2),
            2 * idx_guard.num_leaves,
        )
        # Verify upstream PR note packet exists and documents both contributions
        note_path = os.path.join(_THIS_DIR, "UPSTREAM_NOTE_DECOY_AND_4BIT.md")
        self.assertTrue(os.path.isfile(note_path))
        with open(note_path, "r", encoding="utf-8") as fh:
            note_txt = fh.read()
        self.assertIn("gitlab.inria.fr/bramas/treecode-attention", note_txt)
        self.assertIn("r_{\\max,\\text{eff}", note_txt)
        self.assertIn("2.39", note_txt)


if __name__ == "__main__":
    unittest.main()
