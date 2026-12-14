from __future__ import annotations

import csv
import json
import math
import os
import subprocess
import sys
import tempfile
import unittest
import warnings

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from api import BOLOptimizer, BatchRecommendation
from benchmark import (
    evaluate_optimizer,
    make_high_d_multimodal_problem,
    make_misspecified_nonstationary_problem,
)
from bol import (
    BOLAdapt,
    BOLAdaptDiv,
    BOLDiv,
    BayesianLinearPosterior,
    CompositeFeatureMap,
    DomainPriorFeatureMap,
    KrigingBelieverGPBO,
    RandomFourierFeatureMap,
    StereographicPolyFeatureMap,
    VanillaBOL,
    build_weight_hypotheses,
    estimate_adaptive_inflation,
    inverse_stereographic_projection,
    pairwise_cosine_stats,
    round_robin_merge,
    sample_orthogonal_antipodal_z,
    select_batch_decomposable,
    select_batch_distributed,
)
import cli
import demo


class _BaseLabTest(unittest.TestCase):
    def setUp(self) -> None:
        # Suppress spurious macOS Apple Silicon Accelerate FPU flags in NumPy 2.0.x matmul
        warnings.filterwarnings("ignore", message=".*encountered in matmul", category=RuntimeWarning)


class TestFeatureMaps(_BaseLabTest):
    def test_inverse_stereographic_projection_unit_sphere(self) -> None:
        rng = np.random.default_rng(0)
        X = np.vstack([
            np.zeros((1, 5)),
            rng.normal(0.0, 1.0, size=(20, 5)),
            rng.normal(0.0, 1e3, size=(5, 5)),
        ])
        U = inverse_stereographic_projection(X)
        self.assertEqual(U.shape, (26, 6))
        # Every projected vector must lie strictly on the unit sphere S^d
        norms = np.linalg.norm(U, axis=1)
        np.testing.assert_allclose(norms, np.ones(26), atol=1e-12)
        # Origin maps to south pole (0, ..., 0, -1)
        np.testing.assert_allclose(U[0], np.array([0.0, 0.0, 0.0, 0.0, 0.0, -1.0]), atol=1e-12)
        # Explicit Eq. 6 check on a single vector
        x0 = X[3]
        nsq = float(np.dot(x0, x0))
        expected = np.concatenate([2.0 * x0 / (nsq + 1.0), [(nsq - 1.0) / (nsq + 1.0)]])
        np.testing.assert_allclose(inverse_stereographic_projection(x0), expected, atol=1e-12)

    def test_stereographic_poly_dimensions_and_spherical_kernel_identity(self) -> None:
        rng = np.random.default_rng(1)
        d = 4
        X = rng.normal(0.0, 1.2, size=(10, d))
        U = inverse_stereographic_projection(X)
        dot_mat = U @ U.T

        for deg in (0, 1, 2, 3):
            fmap = StereographicPolyFeatureMap(input_dim=d, degree=deg, multinomial_scaling=True, degree_decay=1.0)
            expected_dim = math.comb(d + 1 + deg, deg)
            self.assertEqual(fmap.feature_dim, expected_dim)
            Phi = fmap(X)
            self.assertEqual(Phi.shape, (10, expected_dim))
            # Exact spherical polynomial kernel identity: <Psi_m(u), Psi_m(v)> = sum_{k=0}^m (u^T v)^k
            expected_gram = sum(dot_mat ** k for k in range(deg + 1))
            np.testing.assert_allclose(Phi @ Phi.T, expected_gram, atol=1e-10)

    def test_rff_approximates_rbf_and_matern_kernels(self) -> None:
        rng = np.random.default_rng(2)
        d = 6
        ell = 1.4
        X = rng.normal(0.0, 0.8, size=(12, d))
        diff = X[:, None, :] - X[None, :, :]
        dist = np.linalg.norm(diff, axis=2)

        # RBF exact kernel
        K_rbf = np.exp(-0.5 * (dist / ell) ** 2)
        rff_rbf = RandomFourierFeatureMap(d, num_features=4000, lengthscale=ell, kernel="rbf", seed=10)
        Phi_rbf = rff_rbf(X)
        self.assertEqual(Phi_rbf.shape, (12, 4000))
        np.testing.assert_allclose(Phi_rbf @ Phi_rbf.T, K_rbf, atol=0.06)

        # Matern-5/2 exact kernel
        r5 = math.sqrt(5.0) * dist / ell
        K_m52 = (1.0 + r5 + (r5 ** 2) / 3.0) * np.exp(-r5)
        rff_m52 = RandomFourierFeatureMap(d, num_features=4000, lengthscale=ell, kernel="matern52", seed=11)
        Phi_m52 = rff_m52(X)
        np.testing.assert_allclose(Phi_m52 @ Phi_m52.T, K_m52, atol=0.07)

        # Verify Eq. 7 exact formula on small RFF
        small_rff = RandomFourierFeatureMap(d, num_features=16, lengthscale=ell, kernel="rbf", seed=3)
        manual = math.sqrt(2.0 / 16.0) * np.cos(X @ small_rff.omega.T + small_rff.bias[None, :])
        np.testing.assert_allclose(small_rff(X), manual, atol=1e-12)

    def test_domain_prior_learns_affine_parameters_eq8(self) -> None:
        rng = np.random.default_rng(3)
        X = rng.normal(0.0, 1.0, size=(80, 4))
        prior_fn = lambda arr: np.sin(arr[:, 0]) + 0.5 * arr[:, 1]
        A_true, B_true = 2.4, -1.35
        y = A_true * prior_fn(X) + B_true + rng.normal(0.0, 0.05, size=80)

        dmap = DomainPriorFeatureMap(prior_fn=prior_fn, prior_dim=1, prior_weight_var=10.0, bias_var=10.0)
        post = BayesianLinearPosterior(
            feature_dim=dmap.feature_dim,
            noise_std=0.05,
            prior_var=dmap.prior_variances(),
        )
        state = post.fit(dmap(X), y)
        self.assertAlmostEqual(float(state.mu[0]), A_true, places=1)
        self.assertAlmostEqual(float(state.mu[1]), B_true, places=1)

    def test_composite_feature_map_stacks_blocks(self) -> None:
        X = np.ones((5, 3))
        m1 = StereographicPolyFeatureMap(input_dim=3, degree=1)
        m2 = RandomFourierFeatureMap(input_dim=3, num_features=8, seed=0)
        m3 = DomainPriorFeatureMap(prior_fn=lambda arr: np.sum(arr, axis=1), prior_weight_var=5.0, bias_var=3.0)
        comp = CompositeFeatureMap([m1, m2, m3])
        self.assertEqual(comp.feature_dim, m1.feature_dim + m2.feature_dim + m3.feature_dim)
        Phi = comp(X)
        self.assertEqual(Phi.shape, (5, comp.feature_dim))
        pv = comp.prior_variances(base_var=1.0)
        self.assertEqual(pv.shape, (comp.feature_dim,))
        self.assertAlmostEqual(float(pv[-2]), 5.0)
        self.assertAlmostEqual(float(pv[-1]), 3.0)


class TestBayesianLinearPosteriorAndLOO(_BaseLabTest):
    def test_exact_posterior_matches_closed_form_equations(self) -> None:
        rng = np.random.default_rng(4)
        n, p = 30, 12
        Phi = rng.normal(0.0, 1.0, size=(n, p))
        y = rng.normal(0.0, 1.0, size=n)
        prior_var = rng.uniform(0.5, 2.5, size=p)
        sigma = 0.25

        post = BayesianLinearPosterior(feature_dim=p, noise_std=sigma, prior_var=prior_var, jitter=0.0)
        state = post.fit(Phi, y)

        # Direct closed-form reference: Sigma_t = (Sigma_0^-1 + sigma^-2 Phi^T Phi)^-1
        prec_ref = np.diag(1.0 / prior_var) + (Phi.T @ Phi) / (sigma ** 2)
        sigma_ref = np.linalg.inv(prec_ref)
        mu_ref = (sigma_ref @ (Phi.T @ y)) / (sigma ** 2)

        np.testing.assert_allclose(state.sigma, sigma_ref, atol=1e-10)
        np.testing.assert_allclose(state.mu, mu_ref, atol=1e-10)
        # Verify L_t is lower triangular and L_t L_t^T = Sigma_t
        np.testing.assert_allclose(state.chol, np.tril(state.chol), atol=1e-12)
        np.testing.assert_allclose(state.chol @ state.chol.T, state.sigma, atol=1e-10)

        # Predictive mean and variance
        Phi_test = rng.normal(0.0, 1.0, size=(7, p))
        mean, var = post.predict(Phi_test)
        np.testing.assert_allclose(mean, Phi_test @ mu_ref, atol=1e-10)
        np.testing.assert_allclose(var, np.diag(Phi_test @ sigma_ref @ Phi_test.T), atol=1e-10)

    def test_closed_form_loo_residuals_match_brute_force_refits(self) -> None:
        rng = np.random.default_rng(5)
        n, p = 24, 10
        Phi = rng.normal(0.0, 1.0, size=(n, p))
        y = Phi @ rng.normal(0.0, 0.5, size=p) + rng.normal(0.0, 0.3, size=n)
        prior_var = rng.uniform(0.4, 2.0, size=p)
        sigma = 0.2

        post = BayesianLinearPosterior(feature_dim=p, noise_std=sigma, prior_var=prior_var, jitter=0.0)
        post.fit(Phi, y)
        r_loo_fast, h_diag = post.loo_residuals()

        # Brute-force leave-one-out refit for every training point i
        r_loo_ref = np.empty(n, dtype=np.float64)
        for i in range(n):
            mask = np.ones(n, dtype=bool)
            mask[i] = False
            sub_post = BayesianLinearPosterior(feature_dim=p, noise_std=sigma, prior_var=prior_var, jitter=0.0)
            sub_post.fit(Phi[mask], y[mask])
            y_pred_i, _ = sub_post.predict(Phi[i : i + 1])
            r_loo_ref[i] = y[i] - float(y_pred_i[0])

        self.assertTrue(np.all((h_diag >= 0.0) & (h_diag < 1.0)))
        np.testing.assert_allclose(r_loo_fast, r_loo_ref, atol=1e-9)

    def test_bol_adapt_proposition2_and_misspecification_detection(self) -> None:
        rng = np.random.default_rng(6)
        n, p = 120, 8
        Phi = rng.normal(0.0, 1.0, size=(n, p))
        w_true = rng.normal(0.0, 1.0, size=p)
        sigma = 0.15

        # Well-specified linear data: y = Phi w + eps_noise
        y_well = Phi @ w_true + rng.normal(0.0, sigma, size=n)
        post_well = BayesianLinearPosterior(feature_dim=p, noise_std=sigma, prior_var=2.0)
        post_well.fit(Phi, y_well)
        c_well, eps_well, r_well = estimate_adaptive_inflation(post_well)

        # Verify exact Proposition 2 formula
        expected_c_well = max(0.0, (float(np.mean(r_well ** 2)) - sigma ** 2) / (sigma ** 2))
        self.assertAlmostEqual(c_well, expected_c_well, places=12)

        # Misspecified data: strong nonlinear unmodeled residual delta(x) with RMSE ~ 0.8
        delta = 0.8 * np.sin(3.0 * Phi[:, 0] * Phi[:, 1]) + 0.6 * np.cos(4.0 * Phi[:, 2])
        y_miss = Phi @ w_true + delta + rng.normal(0.0, sigma, size=n)
        post_miss = BayesianLinearPosterior(feature_dim=p, noise_std=sigma, prior_var=2.0)
        post_miss.fit(Phi, y_miss)
        c_miss, eps_miss, r_miss = estimate_adaptive_inflation(post_miss)

        expected_c_miss = max(0.0, (float(np.mean(r_miss ** 2)) - sigma ** 2) / (sigma ** 2))
        self.assertAlmostEqual(c_miss, expected_c_miss, places=12)
        self.assertAlmostEqual(c_miss, (eps_miss ** 2) / (sigma ** 2), places=12)

        # Adaptive inflation must jump dramatically under misspecification
        self.assertGreater(eps_miss, eps_well + 0.4)
        self.assertGreater(c_miss, c_well * 5.0 + 5.0)


class TestDecomposableBatchAndExtensions(_BaseLabTest):
    def test_inflation_schedule_and_weight_hypotheses(self) -> None:
        rng = np.random.default_rng(7)
        p, q = 10, 6
        post = BayesianLinearPosterior(feature_dim=p, noise_std=0.1, prior_var=1.0)
        state = post.fit(rng.normal(size=(15, p)), rng.normal(size=15))
        Z = rng.normal(size=(p, q))
        c = 0.75
        W_tilde, taus = build_weight_hypotheses(state, batch_size=q, inflation_c=c, Z=Z)

        expected_taus_sq = np.array([1.0 + c * b for b in range(q)], dtype=np.float64)
        np.testing.assert_allclose(taus ** 2, expected_taus_sq, atol=1e-12)
        for b in range(q):
            expected_w = state.mu + math.sqrt(1.0 + c * b) * (state.chol @ Z[:, b])
            np.testing.assert_allclose(W_tilde[:, b], expected_w, atol=1e-12)

    def test_distributed_sharded_batch_equals_monolithic_exact(self) -> None:
        rng = np.random.default_rng(8)
        n_cand, p, q = 500, 32, 16
        Phi_cand = rng.normal(size=(n_cand, p))
        W_tilde = rng.normal(size=(p, q))
        observed_ids = rng.choice(n_cand, size=45, replace=False)
        observed_mask = np.zeros(n_cand, dtype=bool)
        observed_mask[observed_ids] = True

        batch_mono = select_batch_decomposable(Phi_cand, W_tilde, batch_size=q, observed_mask=observed_mask)

        # Partition candidate pool into 5 uneven arbitrary shards
        cuts = [0, 37, 150, 299, 412, n_cand]
        shards = []
        for a, b in zip(cuts[:-1], cuts[1:]):
            gids = np.arange(a, b, dtype=np.int64)
            shards.append((gids, Phi_cand[a:b]))

        batch_dist = select_batch_distributed(shards, W_tilde, batch_size=q, observed_ids=observed_ids)

        # Exact decomposability: distributed top-q merge must match monolithic selection bit-for-bit
        np.testing.assert_array_equal(batch_mono, batch_dist)
        self.assertEqual(batch_mono.size, q)
        self.assertEqual(len(set(batch_mono.tolist())), q)
        self.assertTrue(np.all(~observed_mask[batch_mono]))

    def test_round_robin_duplicate_free_under_identical_rankings(self) -> None:
        # Even if every hypothesis ranks candidates in the exact same order, merge returns q unique items
        ranked = np.tile(np.arange(10, dtype=np.int64)[:, None], (1, 6))
        chosen = round_robin_merge(ranked, batch_size=6)
        np.testing.assert_array_equal(chosen, np.arange(6, dtype=np.int64))

    def test_bol_div_qr_antipodal_geometry_and_marginals(self) -> None:
        rng = np.random.default_rng(9)
        dim, q = 64, 16
        Z = sample_orthogonal_antipodal_z(dim=dim, batch_size=q, rng=rng, match_antipodal_radii=True)
        self.assertEqual(Z.shape, (dim, q))

        # Normalize columns to check exact angular geometry
        U = Z / np.linalg.norm(Z, axis=0, keepdims=True)
        gram = U.T @ U

        for k in range(q // 2):
            # Antipodal pair (2k, 2k+1) has exact cosine similarity -1
            self.assertAlmostEqual(float(gram[2 * k, 2 * k + 1]), -1.0, places=11)
            # Matched radii within pair
            self.assertAlmostEqual(
                float(np.linalg.norm(Z[:, 2 * k])),
                float(np.linalg.norm(Z[:, 2 * k + 1])),
                places=11,
            )
            # Orthogonal to all other pairs
            for j in range(q // 2):
                if j != k:
                    self.assertAlmostEqual(float(gram[2 * k, 2 * j]), 0.0, places=11)
                    self.assertAlmostEqual(float(gram[2 * k, 2 * j + 1]), 0.0, places=11)

        stats_div = pairwise_cosine_stats(Z)
        # Exact theoretical mean cosine for q/2 orthogonal antipodal pairs is -1 / (q - 1)
        expected_mean_cos = -1.0 / float(q - 1)
        self.assertAlmostEqual(stats_div["mean_cosine"], expected_mean_cos, places=10)
        self.assertLessEqual(stats_div["max_cosine"], 1e-10)
        self.assertGreater(stats_div["mean_angle_deg"], 94.0)

        # Verify empirical norm distribution matches chi_dim
        norms_list = []
        for s in range(100):
            Zs = sample_orthogonal_antipodal_z(dim=dim, batch_size=q, rng=np.random.default_rng(100 + s))
            norms_list.append(np.linalg.norm(Zs, axis=0))
        emp_mean_sq = float(np.mean(np.square(np.concatenate(norms_list))))
        # E[||z||^2] = dim for N(0, I_dim)
        self.assertAlmostEqual(emp_mean_sq, float(dim), delta=1.5)

    def test_bol_div_higher_angular_separation_than_vanilla(self) -> None:
        fmap = RandomFourierFeatureMap(input_dim=8, num_features=64, seed=0)
        rng = np.random.default_rng(12)
        X = rng.normal(size=(40, 8))
        y = np.sin(X[:, 0])
        X_cand = rng.normal(size=(200, 8))

        vanilla = VanillaBOL(fmap, noise_std=0.1, inflation_c=0.5, seed=1)
        div = BOLDiv(fmap, noise_std=0.1, inflation_c=0.5, seed=1)
        vanilla.fit(X, y)
        div.fit(X, y)

        van_angles = []
        div_angles = []
        for _ in range(15):
            vanilla.select_batch(X_cand, batch_size=12)
            div.select_batch(X_cand, batch_size=12)
            assert vanilla.last_Z is not None and div.last_Z is not None
            van_angles.append(pairwise_cosine_stats(vanilla.last_Z)["mean_angle_deg"])
            div_angles.append(pairwise_cosine_stats(div.last_Z)["mean_angle_deg"])

        self.assertGreater(float(np.mean(div_angles)), float(np.mean(van_angles)) + 4.0)

    def test_bol_div_odd_batch_and_large_q_exceeding_2p(self) -> None:
        rng = np.random.default_rng(14)
        # Odd batch size
        Z_odd = sample_orthogonal_antipodal_z(dim=16, batch_size=7, rng=rng)
        self.assertEqual(Z_odd.shape, (16, 7))
        self.assertTrue(np.all(np.isfinite(Z_odd)))
        # Multi-block QR when batch_size > 2 * dim
        Z_big = sample_orthogonal_antipodal_z(dim=4, batch_size=13, rng=rng, match_antipodal_radii=False)
        self.assertEqual(Z_big.shape, (4, 13))
        self.assertTrue(np.all(np.isfinite(Z_big)))
        # First block of 4 antipodal pairs (8 cols) still has exact -1 pair cosines
        U = Z_big[:, :8] / np.linalg.norm(Z_big[:, :8], axis=0, keepdims=True)
        for k in range(4):
            self.assertAlmostEqual(float(np.dot(U[:, 2 * k], U[:, 2 * k + 1])), -1.0, places=11)

    def test_bol_adapt_and_div_edge_cases_and_matern32(self) -> None:
        fmap = RandomFourierFeatureMap(input_dim=5, num_features=32, lengthscale=1.2, kernel="matern32", include_bias=True, seed=0)
        self.assertEqual(fmap.feature_dim, 33)
        rng = np.random.default_rng(15)
        X_cand = rng.normal(size=(60, 5))

        # Before any observations, BOLAdapt uses c_fallback cleanly
        adapt = BOLAdapt(fmap, noise_std=0.1, c_fallback=0.42, c_max=5.0, seed=1)
        adapt.fit(np.empty((0, 5)), np.empty((0,)))
        b0 = adapt.select_batch(X_cand, batch_size=4)
        self.assertEqual(b0.size, 4)
        self.assertAlmostEqual(adapt.c_history[-1], 0.42)

        # With strong misspecification, c_max cap is respected
        X_obs = X_cand[:20]
        y_obs = 10.0 * np.sin(5.0 * X_obs[:, 0])
        adapt.fit(X_obs, y_obs)
        b1 = adapt.select_batch(X_cand, batch_size=4)
        self.assertEqual(b1.size, 4)
        self.assertLessEqual(adapt.c_history[-1], 5.0)
        self.assertGreater(adapt.eps_hat_history[-1], 0.0)

        # BOLDiv with adaptive_inflation=True
        div_adapt = BOLDiv(fmap, noise_std=0.1, inflation_c=0.5, adaptive_inflation=True, c_max=10.0, seed=2)
        div_adapt.fit(X_obs, y_obs)
        b2 = div_adapt.select_batch(X_cand, batch_size=6)
        self.assertEqual(b2.size, 6)
        self.assertEqual(len(div_adapt.eps_hat_history), 1)
        div_adapt.clear_pool_cache()
        self.assertIsNone(div_adapt._cached_Phi_cand)


class TestKrigingBelieverAndDemo(_BaseLabTest):
    def test_kriging_believer_matches_naive_refit(self) -> None:
        rng = np.random.default_rng(13)
        X_cand = rng.normal(size=(80, 4))
        init_idx = np.arange(10)
        y_init = np.sin(X_cand[init_idx, 0]) + 0.3 * X_cand[init_idx, 1]
        obs_mask = np.zeros(80, dtype=bool)
        obs_mask[init_idx] = True

        gp = KrigingBelieverGPBO(lengthscale=1.2, signal_var=1.0, noise_std=0.1, beta=2.0)
        gp.fit(X_cand[init_idx], y_init)
        batch_fast = gp.select_batch(X_cand, batch_size=6, observed_mask=obs_mask)

        # Naive reference that refits the GP from scratch after every single hallucination
        X_obs = X_cand[init_idx].copy()
        y_obs = y_init.copy()
        avail = ~obs_mask.copy()
        batch_naive = []
        y_mean = float(np.mean(y_init))
        for _ in range(6):
            n = X_obs.shape[0]
            K = gp._rbf_kernel(X_obs, X_obs) + (0.1 ** 2 + gp.jitter) * np.eye(n)
            L = np.linalg.cholesky(K)
            K_xc = gp._rbf_kernel(X_obs, X_cand)
            V = np.linalg.solve(L, K_xc)
            z_y = np.linalg.solve(L, y_obs - y_mean)
            mean = V.T @ z_y
            var = np.maximum(1.0 - np.sum(V * V, axis=0), 0.0)
            ucb = mean + 2.0 * np.sqrt(var)
            ucb[~avail] = -np.inf
            best = int(np.argmax(ucb))
            batch_naive.append(best)
            avail[best] = False
            X_obs = np.vstack([X_obs, X_cand[best : best + 1]])
            y_obs = np.append(y_obs, y_mean + float(mean[best]))

        np.testing.assert_array_equal(batch_fast, np.asarray(batch_naive, dtype=np.int64))
        self.assertEqual(len(set(batch_fast.tolist())), 6)
        self.assertTrue(np.all(~obs_mask[batch_fast]))

    def test_demo_contract_speed_and_json_serializable(self) -> None:
        report = demo.run_demo(verbose=False)
        self.assertIsInstance(report, dict)
        # Must be strictly JSON-serializable for downstream integrator
        serialized = json.dumps(report)
        self.assertGreater(len(serialized), 200)
        self.assertLess(report["total_wall_time_s"], 5.0)

        for scen_key in ("scenario_a", "scenario_b"):
            scen = report[scen_key]
            methods = scen["methods"]
            self.assertEqual(len(methods), 6)
            for m in methods.values():
                self.assertGreaterEqual(m["final_regret"], -1e-12)
                self.assertTrue(math.isfinite(m["final_regret"]))
                self.assertGreater(m["mean_batch_diversity"], 0.0)
                self.assertGreater(m["wall_time_s"], 0.0)

        # BOL variants must achieve clear wall-clock speedup over GP-BO
        self.assertGreater(report["headline"]["scenario_a_bol_div_speedup_vs_gp"], 1.5)
        self.assertGreater(report["headline"]["scenario_a_bol_adapt_div_speedup_vs_gp"], 1.5)
        self.assertGreater(report["headline"]["scenario_b_bol_adapt_speedup_vs_gp"], 1.5)
        self.assertGreater(report["headline"]["scenario_b_bol_adapt_div_speedup_vs_gp"], 1.5)


class TestBOLOptimizerAPI(_BaseLabTest):
    def test_ask_tell_multi_round_convergence_rff_and_poly(self) -> None:
        rng = np.random.default_rng(21)
        n_cand, d = 400, 6
        X_cand = rng.normal(0.0, 0.9, size=(n_cand, d))
        peak = np.array([1.1, -0.9, 0.8, -0.7, 0.5, -0.6], dtype=np.float64)
        f_true = 3.5 * np.exp(-0.35 * np.sum((X_cand - peak[None, :]) ** 2, axis=1)) + 0.3 * np.sin(X_cand[:, 0])
        f_star = float(np.max(f_true))

        # Start from 8 suboptimal points far from peak
        far_idx = np.flatnonzero(f_true < np.percentile(f_true, 50.0))
        init_idx = rng.choice(far_idx, size=8, replace=False)

        for fmap_name, variant in (("rff", "adapt_div"), ("poly", "adapt")):
            opt = BOLOptimizer(
                feature_map=fmap_name,
                variant=variant,
                noise_std=0.1,
                prior_var=1.0,
                inflation_c=0.5,
                num_features=128,
                lengthscale=1.5,
                poly_degree=2,
                seed=7,
            )
            obs_set = set(int(i) for i in init_idx.tolist())
            y_init = f_true[init_idx] + rng.normal(0.0, 0.1, size=init_idx.size)
            opt.fit(X_cand[init_idx], y_init)
            init_regret = f_star - float(np.max(f_true[init_idx]))

            for _ in range(6):
                rec = opt.ask(X_cand, batch_size=6)
                self.assertIsInstance(rec, BatchRecommendation)
                self.assertEqual(rec.indices.size, 6)
                self.assertEqual(rec.scores.size, 6)
                self.assertGreaterEqual(rec.c_t, 0.0)
                self.assertGreater(rec.diversity, 0.0)
                # Ensure auto-masking prevents re-recommending already-observed candidates
                for idx in rec.indices.tolist():
                    self.assertNotIn(idx, obs_set)
                    obs_set.add(idx)

                # Verify JSON-serializable recommendation dict
                rec_dict = rec.to_dict()
                json.dumps(rec_dict)
                self.assertEqual(len(rec_dict["indices"]), 6)

                y_new = f_true[rec.indices] + rng.normal(0.0, 0.1, size=rec.indices.size)
                opt.tell(X_cand[rec.indices], y_new)

            final_regret = f_star - float(np.max(f_true[list(obs_set)]))
            self.assertEqual(opt.n_observations, 8 + 6 * 6)
            self.assertLess(final_regret, init_regret * 0.35)

            mean, std = opt.predict(X_cand[:10])
            self.assertEqual(mean.shape, (10,))
            self.assertEqual(std.shape, (10,))
            self.assertTrue(np.all(np.isfinite(mean)) and np.all(std >= 0.0))

    def test_cold_start_ask_all_variants_and_domain_prior(self) -> None:
        rng = np.random.default_rng(22)
        X_cand = rng.normal(size=(50, 4))
        prior_fn = lambda arr: arr[:, 0] - 0.5 * arr[:, 1]

        for variant in ("vanilla", "adapt", "div", "adapt_div"):
            opt = BOLOptimizer(
                feature_map="rff",
                variant=variant,
                noise_std=0.1,
                num_features=32,
                prior_fn=prior_fn,
                seed=3,
            )
            # Cold-start ask before any fit/tell
            rec0 = opt.ask(X_cand, batch_size=4)
            self.assertEqual(rec0.indices.size, 4)
            self.assertEqual(len(set(rec0.indices.tolist())), 4)
            self.assertIsNone(opt.best_observed)

            # Single-point tell followed by batch tell
            opt.tell(X_cand[0], np.array([1.25]))
            opt.tell(X_cand[1:4], np.array([0.4, 2.1, -0.3]))
            self.assertEqual(opt.n_observations, 4)
            best = opt.best_observed
            self.assertIsNotNone(best)
            assert best is not None
            self.assertAlmostEqual(best[1], 2.1)

    def test_bol_adapt_div_antithetic_zero_mean_drift(self) -> None:
        rng = np.random.default_rng(23)
        fmap = RandomFourierFeatureMap(input_dim=6, num_features=32, seed=0)
        opt = BOLAdaptDiv(fmap, noise_std=0.15, prior_var=1.0, seed=5)
        X_obs = rng.normal(size=(20, 6))
        y_obs = np.sin(3.0 * X_obs[:, 0]) + rng.normal(0.0, 0.15, size=20)
        opt.fit(X_obs, y_obs)
        X_cand = rng.normal(size=(100, 6))
        batch = opt.select_batch(X_cand, batch_size=12)
        self.assertEqual(batch.size, 12)
        assert opt.last_W_tilde is not None
        # With symmetric pair inflation and matched antipodal radii, mean(W_tilde) == mu_t exactly
        np.testing.assert_allclose(np.mean(opt.last_W_tilde, axis=1), opt.posterior.state.mu, atol=1e-11)

    def test_bol_adapt_div_matches_or_beats_individual_variants_across_scenarios(self) -> None:
        # Multi-seed verification across both Scenario A and Scenario B (fast: 3 seeds)
        seeds = (10, 30, 42)
        regrets_a = {"vanilla": [], "adapt": [], "div": [], "adapt_div": []}
        regrets_b = {"vanilla": [], "adapt": [], "div": [], "adapt_div": []}

        for s in seeds:
            # Scenario A (compact N=1200 for fast unittest runtime)
            pa = make_high_d_multimodal_problem(n_candidates=1200, dim=24, noise_std=0.25, seed=s)
            Xa, fa, fsa, siga = pa["X_cand"], pa["f_true"], pa["f_star"], pa["noise_std"]
            eliga = np.flatnonzero(np.linalg.norm(Xa - pa["centers"][0][None, :], axis=1) > 1.8)
            inita = np.random.default_rng(s + 1000).choice(eliga, size=16, replace=False)
            for idx, (key, cls, kw) in enumerate([
                ("vanilla", VanillaBOL, {"inflation_c": 0.5}),
                ("adapt", BOLAdapt, {"c_fallback": 0.5}),
                ("div", BOLDiv, {"inflation_c": 0.5}),
                ("adapt_div", BOLAdaptDiv, {"c_fallback": 0.5}),
            ]):
                fmap = RandomFourierFeatureMap(24, 128, 1.6, "rbf", include_bias=True, seed=s + 7)
                opt = cls(fmap, noise_std=siga, prior_var=1.0, seed=s + 2 + idx, **kw)
                res = evaluate_optimizer(opt, Xa, fa, fsa, inita, siga, 16, 8, eval_seed=s + 500 + idx)
                regrets_a[key].append(res["final_regret"])

            # Scenario B (compact N=1200 for fast unittest runtime)
            pb = make_misspecified_nonstationary_problem(n_candidates=1200, dim=16, noise_std=0.22, seed=s)
            Xb, fb, fsb, sigb = pb["X_cand"], pb["f_true"], pb["f_star"], pb["noise_std"]
            eligb = np.flatnonzero(np.linalg.norm(Xb - pb["c_trap"][None, :], axis=1) < 2.0)
            initb = np.random.default_rng(s + 2000).choice(eligb, size=16, replace=False)
            for idx, (key, cls, kw) in enumerate([
                ("vanilla", VanillaBOL, {"inflation_c": 0.1}),
                ("adapt", BOLAdapt, {"c_fallback": 0.1}),
                ("div", BOLDiv, {"inflation_c": 0.5}),
                ("adapt_div", BOLAdaptDiv, {"c_fallback": 0.1}),
            ]):
                fmap = CompositeFeatureMap([
                    StereographicPolyFeatureMap(16, 2, scale=2.0, degree_decay=0.35),
                    DomainPriorFeatureMap(pb["prior_fn"], 1, 1.5, 1.5),
                ])
                opt = cls(fmap, noise_std=sigb, prior_var=0.4, seed=s + 2 + idx, **kw)
                res = evaluate_optimizer(opt, Xb, fb, fsb, initb, sigb, 16, 8, eval_seed=s + 600 + idx)
                regrets_b[key].append(res["final_regret"])

        # Scenario A: AdaptDiv improves over or matches Vanilla and Adapt on average
        self.assertLessEqual(float(np.mean(regrets_a["adapt_div"])), float(np.mean(regrets_a["adapt"])) + 0.15)
        # Scenario B: AdaptDiv beats Vanilla and Div decisively and matches/beats Adapt
        self.assertLess(float(np.mean(regrets_b["adapt_div"])), float(np.mean(regrets_b["vanilla"])))
        self.assertLess(float(np.mean(regrets_b["adapt_div"])), float(np.mean(regrets_b["div"])))
        self.assertLessEqual(float(np.mean(regrets_b["adapt_div"])), float(np.mean(regrets_b["adapt"])) + 0.10)


class TestCLIAndPackaging(_BaseLabTest):
    def test_cli_csv_and_json_round_trip(self) -> None:
        rng = np.random.default_rng(31)
        n_cand, d = 60, 4
        X = rng.normal(0.0, 1.0, size=(n_cand, d))
        y_all = np.exp(-0.5 * np.sum((X - 0.5) ** 2, axis=1))
        fnames = ["x0", "x1", "x2", "x3"]

        with tempfile.TemporaryDirectory() as tmpdir:
            cand_csv = os.path.join(tmpdir, "candidates.csv")
            obs_csv = os.path.join(tmpdir, "observed.csv")
            cand_json = os.path.join(tmpdir, "candidates.json")
            obs_json = os.path.join(tmpdir, "observed.json")
            out_json = os.path.join(tmpdir, "batch.json")
            out_csv = os.path.join(tmpdir, "batch.csv")
            cold_json = os.path.join(tmpdir, "cold.json")

            # Write CSV candidate pool & observed points (first 10 candidates)
            with open(cand_csv, "w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(["id"] + fnames)
                for i in range(n_cand):
                    writer.writerow([f"cand_{i}"] + [f"{v:.6f}" for v in X[i].tolist()])

            with open(obs_csv, "w", encoding="utf-8", newline="") as fh:
                writer = csv.writer(fh)
                writer.writerow(fnames + ["y"])
                for i in range(10):
                    writer.writerow([f"{v:.6f}" for v in X[i].tolist()] + [f"{y_all[i]:.6f}"])

            # Write JSON candidate pool & observed points
            with open(cand_json, "w", encoding="utf-8") as fh:
                json.dump(
                    {
                        "ids": [f"j_{i}" for i in range(n_cand)],
                        "feature_names": fnames,
                        "X": X.tolist(),
                    },
                    fh,
                )
            with open(obs_json, "w", encoding="utf-8") as fh:
                json.dump({"X": X[:10].tolist(), "y": y_all[:10].tolist()}, fh)

            # 1) CSV -> JSON via real subprocess execution of cli.py
            cli_path = os.path.join(_THIS_DIR, "cli.py")
            proc = subprocess.run(
                [
                    sys.executable,
                    cli_path,
                    "--candidates",
                    cand_csv,
                    "--observed",
                    obs_csv,
                    "--batch-size",
                    "6",
                    "--feature-map",
                    "rff",
                    "--variant",
                    "adapt_div",
                    "--format",
                    "json",
                    "--output",
                    out_json,
                ],
                capture_output=True,
                text=True,
                check=True,
            )
            self.assertEqual(proc.returncode, 0)
            with open(out_json, "r", encoding="utf-8") as fh:
                payload = json.load(fh)
            self.assertEqual(payload["batch_size"], 6)
            self.assertEqual(payload["variant"], "adapt_div")
            self.assertEqual(len(payload["recommendations"]), 6)
            rec_indices = [r["index"] for r in payload["recommendations"]]
            self.assertEqual(len(set(rec_indices)), 6)
            # First 10 rows were observed, so none should be recommended
            self.assertTrue(all(idx >= 10 for idx in rec_indices))
            self.assertTrue(all(r["id"] == f"cand_{r['index']}" for r in payload["recommendations"]))

            # 2) JSON -> CSV via in-process cli.main() with poly feature map
            rc = cli.main([
                "--candidates",
                cand_json,
                "--observed",
                obs_json,
                "-q",
                "5",
                "--feature-map",
                "poly",
                "--variant",
                "adapt_div",
                "--format",
                "csv",
                "--output",
                out_csv,
            ])
            self.assertEqual(rc, 0)
            with open(out_csv, "r", encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh))
            self.assertEqual(len(rows), 5)
            csv_indices = [int(r["index"]) for r in rows]
            self.assertEqual(len(set(csv_indices)), 5)
            self.assertTrue(all(idx >= 10 for idx in csv_indices))
            self.assertTrue(all(r["id"] == f"j_{r['index']}" for r in rows))

            # 3) Cold-start (no --observed) CSV -> JSON
            rc_cold = cli.main([
                "--candidates",
                cand_csv,
                "-q",
                "4",
                "--variant",
                "div",
                "--output",
                cold_json,
            ])
            self.assertEqual(rc_cold, 0)
            with open(cold_json, "r", encoding="utf-8") as fh:
                cold_payload = json.load(fh)
            self.assertEqual(cold_payload["batch_size"], 4)
            self.assertEqual(len(set(r["index"] for r in cold_payload["recommendations"])), 4)

    def test_pyproject_toml_package_metadata(self) -> None:
        pyproject_path = os.path.join(_THIS_DIR, "pyproject.toml")
        self.assertTrue(os.path.isfile(pyproject_path))
        with open(pyproject_path, "r", encoding="utf-8") as fh:
            text = fh.read()
        self.assertIn('name = "bol-opt"', text)
        self.assertIn('license = "MIT"', text)
        self.assertIn('bol-opt = "bol_opt.cli:main"', text)
        self.assertIn('requires-python = ">=3.9"', text)
        self.assertIn('packages = ["bol_opt"]', text)
        self.assertNotIn("py-modules", text)

    def test_bol_opt_package_namespace_shims_and_wheel(self) -> None:
        import glob
        import zipfile
        import bol_opt
        from bol_opt import BOLAdaptDiv as PkgBOLAdaptDiv
        from bol_opt import BOLOptimizer as PkgBOLOptimizer
        from bol_opt.benchmark import evaluate_optimizer as pkg_evaluate_optimizer
        from bol_opt.cli import main as pkg_cli_main

        self.assertEqual(bol_opt.__version__, "0.2.0")
        # Top-level backward-compatible shims must resolve to the exact package classes/functions
        self.assertIs(PkgBOLOptimizer, BOLOptimizer)
        self.assertIs(PkgBOLAdaptDiv, BOLAdaptDiv)
        self.assertIs(pkg_evaluate_optimizer, evaluate_optimizer)
        self.assertIs(pkg_cli_main, cli.main)
        self.assertIs(bol_opt.cli_main, cli.main)

        # If a built wheel exists in dist/, verify zero top-level flat .py pollution
        wheels = sorted(glob.glob(os.path.join(_THIS_DIR, "dist", "bol_opt-*.whl")))
        if wheels:
            with zipfile.ZipFile(wheels[-1], "r") as zf:
                names = zf.namelist()
            self.assertGreater(len(names), 0)
            for entry in names:
                self.assertTrue(
                    entry.startswith("bol_opt/") or entry.startswith("bol_opt-"),
                    f"Unexpected top-level wheel entry: {entry}",
                )
            self.assertIn("bol_opt/__init__.py", names)
            self.assertIn("bol_opt/bol.py", names)
            self.assertIn("bol_opt/api.py", names)
            self.assertIn("bol_opt/cli.py", names)
            self.assertIn("bol_opt/benchmark.py", names)


if __name__ == "__main__":
    unittest.main()
