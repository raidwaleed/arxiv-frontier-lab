from __future__ import annotations

import ast
import json
import math
import os
import sys
import time
import unittest
from typing import List

import numpy as np

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from adaptive_scheduler import (
    EffectivenessScheduler,
    benchmark_path_schedulers,
    evaluate_particle_samples,
    sample_ode_euler,
    sample_ode_heun,
    sample_reverse_sde,
)
import demo as lab_demo
from jump_theory import (
    DDPMPath,
    DTMPath,
    GaussianMixture,
    GeneratorMatchingPath,
    RectifiedFlowPath,
    build_all_families,
    make_1d_bimodal_ensemble,
    make_1d_grid,
    make_ramachandran_grid,
    make_trp_cage_ensemble,
    profile_trajectory,
)


class TestJumpProcessTheory(unittest.TestCase):
    """Verify exact equations of arXiv:2612.18355 on both 1D and 2D grids."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.target_2d = make_trp_cage_ensemble()
        cls.grid_2d = make_ramachandran_grid(n=48)
        cls.t_grid = np.linspace(0.0, 1.0, 101, dtype=np.float64)
        cls.families = build_all_families(target=cls.target_2d, sigma0=2.0)
        cls.profiles = {
            k: path.profile(cls.grid_2d, cls.t_grid, use_analytic_dt=True)
            for k, path in cls.families.items()
        }

    def test_grid_and_ensemble_normalization(self) -> None:
        g1 = make_1d_grid(low=-5.0, high=5.0, n=128)
        self.assertEqual(g1.ndim, 1)
        self.assertEqual(g1.shape, (128,))
        p1 = make_1d_bimodal_ensemble().grid_density(g1)
        self.assertAlmostEqual(float(np.sum(p1) * g1.cell_volume), 1.0, places=12)

        p2 = self.target_2d.grid_density(self.grid_2d)
        self.assertEqual(p2.shape, self.grid_2d.shape)
        self.assertAlmostEqual(float(np.sum(p2) * self.grid_2d.cell_volume), 1.0, places=12)
        self.assertTrue(np.all(p2 > 0.0))

    def test_eq16_eq22_eq23_temporal_score_split(self) -> None:
        for key, prof in self.profiles.items():
            # s_t = s_t^+ - s_t^-, |s_t| = s_t^+ + s_t^-, s_t^+ >= 0, s_t^- >= 0
            self.assertTrue(np.all(prof.s_pos >= 0.0), msg=key)
            self.assertTrue(np.all(prof.s_neg >= 0.0), msg=key)
            np.testing.assert_allclose(prof.s_t, prof.s_pos - prof.s_neg, atol=1e-13, rtol=1e-13)
            np.testing.assert_allclose(
                np.abs(prof.s_t), prof.s_pos + prof.s_neg, atol=1e-13, rtol=1e-13
            )
            # Disjoint support: s_pos * s_neg == 0 everywhere
            self.assertEqual(float(np.max(prof.s_pos * prof.s_neg)), 0.0, msg=key)

    def test_eq20_probability_conservation_and_eq30_activity_balance(self) -> None:
        for key, prof in self.profiles.items():
            max_cons = float(np.max(np.abs(prof.conservation_residual)))
            max_bal = float(np.max(np.abs(prof.A_pos - prof.A_neg)))
            self.assertLess(max_cons, 1e-12, msg=f"{key} violated Eq. 20: {max_cons}")
            self.assertLess(max_bal, 1e-12, msg=f"{key} violated Eq. 30: {max_bal}")
            self.assertTrue(np.all(prof.A >= 0.0), msg=key)

    def test_eq31_eq32_source_destination_normalization(self) -> None:
        dv = self.grid_2d.cell_volume
        for key, prof in self.profiles.items():
            active = prof.A > 1e-10
            self.assertTrue(np.any(active), msg=key)
            mass_neg = np.sum(prof.rho_neg[active], axis=(1, 2)) * dv
            mass_pos = np.sum(prof.rho_pos[active], axis=(1, 2)) * dv
            np.testing.assert_allclose(mass_neg, 1.0, atol=1e-12, err_msg=f"{key} rho_neg")
            np.testing.assert_allclose(mass_pos, 1.0, atol=1e-12, err_msg=f"{key} rho_pos")
            self.assertTrue(np.all(prof.rho_neg >= 0.0), msg=key)
            self.assertTrue(np.all(prof.rho_pos >= 0.0), msg=key)

    def test_eq1_exact_kl_rate_factorization_pointwise_and_integral(self) -> None:
        for key, prof in self.profiles.items():
            # 1. Analytic pointwise identity d/dt D_KL == -A(t) * G(t) to machine precision
            abs_err = float(np.max(np.abs(prof.dkl_dt_analytic - prof.kl_rate_product)))
            self.assertLess(abs_err, 1e-12, msg=f"{key} exact factorization err={abs_err}")

            # 2. Non-circular check against independent spline derivative of scalar KL(t)
            summary = prof.summary()
            self.assertLess(
                summary["numeric_factorization_rel_error"],
                1.5e-2,
                msg=f"{key} non-circular spline rel err too high",
            )

            # 3. Fundamental theorem of calculus: KL(0) - KL(1) == int_0^1 A(t) G(t) dt
            self.assertLess(
                summary["integral_kl_rel_error"],
                2e-3,
                msg=f"{key} integral KL mismatch: {summary['integral_kl_rel_error']}",
            )
            self.assertGreater(summary["kl_initial"], 2.0, msg=key)
            self.assertLess(summary["kl_final"], 1e-12, msg=key)

    def test_model_agnostic_blackbox_1d_and_2d_profiling(self) -> None:
        # 1D black-box trajectory (no analytic dp_dt supplied, pure spline differentiation)
        grid_1d = make_1d_grid(low=-5.0, high=5.0, n=200)
        target_1d = make_1d_bimodal_ensemble()
        t_grid = np.linspace(0.0, 1.0, 101, dtype=np.float64)
        rf_1d = RectifiedFlowPath(target_1d, sigma0=1.8)
        p_traj_1d, _ = rf_1d.marginal_trajectory(grid_1d, t_grid)
        p_data_1d = target_1d.grid_density(grid_1d)

        prof_spline = profile_trajectory(
            t_grid, p_traj_1d, p_data_1d, grid_1d.cell_volume, dp_dt_traj=None, derivative_method="spline"
        )
        prof_grad = profile_trajectory(
            t_grid, p_traj_1d, p_data_1d, grid_1d.cell_volume, dp_dt_traj=None, derivative_method="gradient"
        )
        for label, prof in (("spline", prof_spline), ("gradient", prof_grad)):
            s = prof.summary()
            self.assertLess(s["max_conservation_error"], 1e-12, msg=label)
            self.assertLess(s["max_activity_balance_error"], 1e-12, msg=label)
            self.assertLess(s["max_factorization_abs_error"], 1e-12, msg=label)
            self.assertLess(s["integral_kl_rel_error"], 5e-3, msg=label)

        # 2D black-box trajectory without dp_dt matches analytic profile tightly in interior
        # and within 2.5% even at the t=1 spline boundary
        p_traj_2d, _ = self.families["ddpm_cosine"].marginal_trajectory(self.grid_2d, self.t_grid)
        p_data_2d = self.target_2d.grid_density(self.grid_2d)
        prof_bb = profile_trajectory(
            self.t_grid, p_traj_2d, p_data_2d, self.grid_2d.cell_volume, dp_dt_traj=None
        )
        np.testing.assert_allclose(
            prof_bb.A[1:-1], self.profiles["ddpm_cosine"].A[1:-1], rtol=5e-3, atol=5e-3
        )
        np.testing.assert_allclose(
            prof_bb.A, self.profiles["ddpm_cosine"].A, rtol=2.5e-2, atol=1e-2
        )
        np.testing.assert_allclose(
            prof_bb.W[1:-1], self.profiles["ddpm_cosine"].W[1:-1], rtol=5e-3, atol=2e-2
        )

    def test_pure_jump_linear_gm_exact_constant_activity_and_positive_effectiveness(self) -> None:
        # For pure-jump linear convex mixture p_t = (1-t)p_0 + t p_data:
        # dp_t/dt = p_data - p_0 => A(t) == TV(p_0, p_data) identically and G(t) >= 0 everywhere!
        gm_lin = GeneratorMatchingPath(
            self.target_2d, sigma0=2.0, jump_weight=1.0, jump_schedule="linear"
        )
        prof = gm_lin.profile(self.grid_2d, self.t_grid, use_analytic_dt=True)
        np.testing.assert_allclose(prof.A, prof.tv_distance, rtol=1e-12, atol=1e-12)
        self.assertTrue(np.all(prof.G >= -1e-12))
        self.assertFalse(prof.summary()["has_negative_effectiveness"])
        self.assertAlmostEqual(prof.summary()["excess_transport_ratio"], 1.0, places=12)

    def test_tv_lower_bound_and_pure_jump_gm_saturation(self) -> None:
        # Every family obeys int_0^1 A(t) dt >= TV(p_0, p_data)
        for key, prof in self.profiles.items():
            s = prof.summary()
            self.assertGreaterEqual(
                s["excess_transport_ratio"],
                1.0 - 1e-6,
                msg=f"{key} violated TV lower bound",
            )

        # Pure-jump Generator Matching (eta=1.0) saturates TV lower bound: R == 1.000
        gm_pure = GeneratorMatchingPath(
            self.target_2d, sigma0=2.0, jump_weight=1.0, jump_schedule="smoothstep"
        )
        prof_pure = gm_pure.profile(self.grid_2d, self.t_grid, use_analytic_dt=True)
        s_pure = prof_pure.summary()
        self.assertAlmostEqual(s_pure["excess_transport_ratio"], 1.0, places=3)
        # "Not How Much, but Where": GM moves less mass than RF with higher mean effectiveness
        s_gm = self.profiles["generator_matching"].summary()
        s_rf = self.profiles["rectified_flow"].summary()
        self.assertLess(s_gm["total_activity"], s_rf["total_activity"])
        self.assertGreater(s_gm["mean_effectiveness"], s_rf["mean_effectiveness"])
        self.assertGreater(s_pure["mean_effectiveness"], s_gm["mean_effectiveness"])

    def test_time_reparameterization_invariance(self) -> None:
        # DDPM cosine and DDPM linear share the same VP geometric path -> identical G_bar
        s_cos = self.profiles["ddpm_cosine"].summary()
        s_lin = self.profiles["ddpm_linear"].summary()
        self.assertAlmostEqual(s_cos["mean_effectiveness"], s_lin["mean_effectiveness"], delta=0.05)

        # Direct monotone warp t = phi(u) = u^2 on RF trajectory preserves int A dt and G_bar
        u_grid = np.linspace(0.0, 1.0, 121, dtype=np.float64)
        phi_u = u_grid ** 1.6
        dphi_du = 1.6 * np.where(u_grid > 0.0, u_grid ** 0.6, 0.0)
        rf = self.families["rectified_flow"]
        p_warped, dp_dt_warped = rf.marginal_trajectory(self.grid_2d, phi_u)
        dp_du_warped = dp_dt_warped * dphi_du[:, None, None]
        prof_warped = profile_trajectory(
            u_grid,
            p_warped,
            self.target_2d.grid_density(self.grid_2d),
            self.grid_2d.cell_volume,
            dp_dt_traj=dp_du_warped,
            name="RF_warped",
        )
        s_orig = self.profiles["rectified_flow"].summary()
        s_warp = prof_warped.summary()
        self.assertAlmostEqual(s_orig["total_activity"], s_warp["total_activity"], delta=0.02)
        self.assertAlmostEqual(s_orig["mean_effectiveness"], s_warp["mean_effectiveness"], delta=0.03)

    def test_exact_continuity_equation_for_ode_velocity_field(self) -> None:
        # Verify dp_t/dt + div(p_t v_t) == 0 on continuous R^2 for RF, DDPM, and DTM
        rng = np.random.default_rng(7)
        pts = rng.uniform(-2.0, 2.0, size=(25, 2))
        eps = 1e-6
        t_eval = 0.72
        for key in ("rectified_flow", "ddpm_cosine", "dtm"):
            path = self.families[key]
            assert isinstance(path, (RectifiedFlowPath, DDPMPath, DTMPath))

            def eval_p_cont(x: np.ndarray, t: float) -> np.ndarray:
                a, _, b2, _ = path.schedule_coeffs(t)
                covs_t = (a * a) * path.target.covs + b2 * (path.sigma0 ** 2) * np.eye(2)[None, :, :]
                gmm_t = GaussianMixture(
                    weights=path.target.weights,
                    means=a * path.target.means,
                    covs=covs_t,
                    labels=path.target.labels,
                )
                return gmm_t.density(x)

            # Central finite diff dp/dt
            dp_dt = (eval_p_cont(pts, t_eval + eps) - eval_p_cont(pts, t_eval - eps)) / (2.0 * eps)

            # Central finite diff div(p * v)
            div_pv = np.zeros(pts.shape[0], dtype=np.float64)
            for axis in range(2):
                shift = np.zeros_like(pts)
                shift[:, axis] = eps
                p_plus = eval_p_cont(pts + shift, t_eval)
                v_plus, _ = path.velocity_and_score(pts + shift, t_eval)
                p_minus = eval_p_cont(pts - shift, t_eval)
                v_minus, _ = path.velocity_and_score(pts - shift, t_eval)
                div_pv += (p_plus * v_plus[:, axis] - p_minus * v_minus[:, axis]) / (2.0 * eps)

            residual = dp_dt + div_pv
            rel = float(np.max(np.abs(residual)) / max(float(np.max(np.abs(dp_dt))), 1e-12))
            self.assertLess(rel, 1e-5, msg=f"{key} continuity residual rel={rel}")

    def test_all_four_families_distinct_peak_windows(self) -> None:
        # All 4 families have well-defined peak power windows inside (0, 1)
        for key in ("ddpm_cosine", "ddpm_linear", "rectified_flow", "dtm", "generator_matching"):
            s = self.profiles[key].summary()
            self.assertGreater(s["t_peak_power"], 0.50, msg=key)
            self.assertLess(s["t_peak_power"], 1.00, msg=key)
            w_lo, w_hi = s["effective_window_80"]
            self.assertLess(w_lo, w_hi, msg=key)
        # Linear DDPM concentrates later than cosine DDPM and RF
        self.assertGreater(
            self.profiles["ddpm_linear"].summary()["t_peak_power"],
            self.profiles["rectified_flow"].summary()["t_peak_power"],
        )


class TestEffectivenessSchedulerAndBenchmarks(unittest.TestCase):
    """Verify EffectivenessScheduler step allocation and particle ODE/SDE NFE gains."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.target = make_trp_cage_ensemble()
        cls.prof_grid = make_ramachandran_grid(n=48)
        cls.eval_grid = make_ramachandran_grid(n=36)
        cls.t_grid = np.linspace(0.0, 1.0, 101, dtype=np.float64)
        cls.rf = RectifiedFlowPath(cls.target, sigma0=2.0)
        cls.ddpm_cos = DDPMPath(cls.target, sigma0=2.0, schedule="cosine")
        cls.ddpm_lin = DDPMPath(cls.target, sigma0=2.0, schedule="linear")
        cls.prof_rf = cls.rf.profile(cls.prof_grid, cls.t_grid)
        cls.prof_cos = cls.ddpm_cos.profile(cls.prof_grid, cls.t_grid)
        cls.prof_lin = cls.ddpm_lin.profile(cls.prof_grid, cls.t_grid)

    def test_scheduler_knots_monotonic_and_concentrated_in_window(self) -> None:
        sched = EffectivenessScheduler.from_profile(self.prof_cos)
        for strat in ("uniform", "activity", "effectiveness", "effectiveness_raw"):
            for k in (8, 12, 16):
                ts = sched.allocate(k, strategy=strat)
                self.assertEqual(ts.shape, (k + 1,))
                self.assertAlmostEqual(float(ts[0]), 0.0, places=12)
                self.assertAlmostEqual(float(ts[-1]), 1.0, places=12)
                self.assertTrue(np.all(np.diff(ts) > 0.0), msg=f"{strat} K={k}")

        stats_uni = sched.step_allocation_stats(sched.allocate(16, "uniform"))
        stats_eff = sched.step_allocation_stats(sched.allocate(16, "effectiveness"))
        self.assertGreater(
            stats_eff["fraction_steps_in_window"],
            stats_uni["fraction_steps_in_window"],
        )
        self.assertGreater(stats_eff["window_concentration_gain"], 1.3)

    def test_pinsker_vs_raw_w_final_step_resolution(self) -> None:
        # Pinsker-geodesic speed v_W = W / (2 sqrt(R_W + delta)) prevents raw W(t)'s
        # late-step starvation near t -> 1 where W(t) ~ 2c(1 - t) -> 0.
        sched = EffectivenessScheduler.from_profile(self.prof_cos)
        ts_raw = sched.allocate(12, strategy="effectiveness_raw")
        ts_pin = sched.allocate(12, strategy="effectiveness")
        final_dt_raw = float(ts_raw[-1] - ts_raw[-2])
        final_dt_pin = float(ts_pin[-1] - ts_pin[-2])
        self.assertLess(final_dt_pin, final_dt_raw)

        # Verify Pinsker scheduler beats raw W on actual DDPM Cosine Heun K=8 sampling
        rng = np.random.default_rng(123)
        x0 = self.ddpm_cos.sample_prior(4000, rng)
        p_data = self.target.grid_density(self.eval_grid)
        m_raw = evaluate_particle_samples(
            sample_ode_heun(self.ddpm_cos, sched.allocate(8, "effectiveness_raw"), x0),
            self.eval_grid,
            p_data,
        )
        m_pin = evaluate_particle_samples(
            sample_ode_heun(self.ddpm_cos, sched.allocate(8, "effectiveness"), x0),
            self.eval_grid,
            p_data,
        )
        self.assertLess(m_pin["kl_divergence"], m_raw["kl_divergence"])

    def test_profile_trajectory_validation_errors(self) -> None:
        p = np.ones((5, 8), dtype=np.float64)
        p_data = np.ones((8,), dtype=np.float64)
        with self.assertRaises(ValueError):
            profile_trajectory(np.array([0.0, 0.5, 0.5, 1.0, 1.2]), p, p_data, 1.0)
        with self.assertRaises(ValueError):
            profile_trajectory(np.linspace(0.0, 1.0, 5), p, p_data, -0.1)
        with self.assertRaises(ValueError):
            profile_trajectory(
                np.linspace(0.0, 1.0, 5), p, p_data, 1.0, derivative_method="bad_method"
            )

    def test_invalid_inputs_raise_value_error(self) -> None:
        sched = EffectivenessScheduler.from_profile(self.prof_rf)
        with self.assertRaises(ValueError):
            sched.allocate(0, strategy="effectiveness")
        with self.assertRaises(ValueError):
            sched.allocate(8, strategy="nonexistent")
        with self.assertRaises(ValueError):
            DDPMPath(self.target, schedule="exponential")
        with self.assertRaises(ValueError):
            GeneratorMatchingPath(self.target, jump_weight=1.5)

    def test_rf_particle_ode_and_sde_effectiveness_beats_uniform_and_activity(self) -> None:
        bench = benchmark_path_schedulers(
            self.rf,
            self.prof_rf,
            eval_grid=self.eval_grid,
            step_budgets=(8, 12, 16),
            solvers=("euler", "heun", "sde"),
            n_particles=6000,
            seed=42,
        )
        for solver in ("euler", "heun", "sde"):
            for k in (8, 12, 16):
                entry = bench["solvers"][solver][f"K={k}"]
                self.assertLess(
                    entry["effectiveness"]["kl_divergence"],
                    entry["uniform"]["kl_divergence"],
                    msg=f"RF {solver} K={k} Eff vs Uni KL",
                )
                self.assertLess(
                    entry["effectiveness"]["l1_error"],
                    entry["uniform"]["l1_error"],
                    msg=f"RF {solver} K={k} Eff vs Uni L1",
                )
            # At K=8, Effectiveness beats Activity on KL across all 3 solvers
            e8 = bench["solvers"][solver]["K=8"]
            self.assertLess(
                e8["effectiveness"]["kl_divergence"],
                e8["activity"]["kl_divergence"],
                msg=f"RF {solver} K=8 Eff vs Act KL",
            )
            # NFE savings: matches Uniform K=16 at K <= 12
            sav = bench["solvers"][solver]["nfe_savings_vs_uniform_max_k"]
            self.assertIsNotNone(sav["effectiveness_matching_k"])
            self.assertLessEqual(sav["effectiveness_matching_k"], 12)

    def test_ddpm_cosine_and_linear_effectiveness_nfe_savings(self) -> None:
        for path, prof in ((self.ddpm_cos, self.prof_cos), (self.ddpm_lin, self.prof_lin)):
            bench = benchmark_path_schedulers(
                path,
                prof,
                eval_grid=self.eval_grid,
                step_budgets=(8, 12, 16),
                solvers=("euler", "heun", "sde"),
                n_particles=6000,
                seed=42,
            )
            for solver in ("euler", "heun", "sde"):
                for k in (8, 12, 16):
                    entry = bench["solvers"][solver][f"K={k}"]
                    self.assertLess(
                        entry["effectiveness"]["kl_divergence"],
                        entry["uniform"]["kl_divergence"],
                        msg=f"{path.name} {solver} K={k}",
                    )
                    self.assertLess(
                        entry["effectiveness"]["l1_error"],
                        entry["uniform"]["l1_error"],
                        msg=f"{path.name} {solver} K={k} L1",
                    )

            # Heun K=8 Effectiveness dramatically beats BOTH Uniform (>70% KL cut) and Activity
            h8 = bench["solvers"]["heun"]["K=8"]
            self.assertGreater(h8["kl_reduction_vs_uniform_pct"], 70.0, msg=path.name)
            self.assertLess(
                h8["effectiveness"]["kl_divergence"],
                h8["activity"]["kl_divergence"],
                msg=f"{path.name} Heun K=8 vs Act KL",
            )
            self.assertLess(
                h8["effectiveness"]["l1_error"],
                h8["activity"]["l1_error"],
                msg=f"{path.name} Heun K=8 vs Act L1",
            )
            # 2x NFE savings on Heun: K=8 Effectiveness beats K=16 Uniform
            sav_h = bench["solvers"]["heun"]["nfe_savings_vs_uniform_max_k"]
            self.assertEqual(sav_h["effectiveness_matching_k"], 8, msg=path.name)

    def test_high_nfe_particle_samplers_converge_to_target(self) -> None:
        rng = np.random.default_rng(99)
        x0 = self.rf.sample_prior(4000, rng)
        ts = np.linspace(0.0, 1.0, 65, dtype=np.float64)
        p_data = self.target.grid_density(self.eval_grid)

        x_heun = sample_ode_heun(self.rf, ts, x0)
        x_euler = sample_ode_euler(self.rf, ts, x0)
        x_sde = sample_reverse_sde(self.rf, ts, x0, np.random.default_rng(100))

        for label, xs in (("heun", x_heun), ("euler", x_euler), ("sde", x_sde)):
            m = evaluate_particle_samples(xs, self.eval_grid, p_data, self.target)
            self.assertLess(m["kl_divergence"], 0.12, msg=label)
            self.assertLess(m["basin_weight_l1"], 0.05, msg=label)
            self.assertGreater(m["in_bounds_fraction"], 0.96, msg=label)


class TestDemoAndHygiene(unittest.TestCase):
    """Verify demo.py runtime, JSON contract, and Python 3.9.6 source hygiene."""

    def test_demo_run_contract_and_runtime(self) -> None:
        t0 = time.perf_counter()
        result = lab_demo.run_demo()
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 5.0, msg=f"demo.py exceeded 5s budget: {elapsed:.2f}s")

        # Strict JSON serializability
        payload = json.dumps(result)
        parsed = json.loads(payload)
        self.assertEqual(parsed["meta"]["paper_id"], "arXiv:2612.18355")

        # All 4 families + pure-jump present
        for key in ("ddpm_cosine", "ddpm_linear", "rectified_flow", "dtm", "generator_matching"):
            self.assertIn(key, parsed["family_profiles"])
            self.assertLess(
                parsed["family_profiles"][key]["max_factorization_abs_error"], 1e-12
            )

        # Verification metrics pass
        ver = parsed["verification"]
        self.assertLess(ver["max_conservation_error_eq20"], 1e-12)
        self.assertLess(ver["max_activity_balance_error_eq30"], 1e-12)
        self.assertLess(ver["max_exact_factorization_abs_error_eq1"], 1e-12)
        self.assertEqual(ver["scheduler_kl_wins_vs_uniform"], "27/27")

    def test_python39_ast_hygiene_and_no_forbidden_imports(self) -> None:
        forbidden = {"torch", "pytest", "tensorflow", "jax", "cv2"}
        py_files: List[str] = [
            f for f in sorted(os.listdir(_THIS_DIR)) if f.endswith(".py")
        ]
        self.assertGreaterEqual(len(py_files), 4)
        for fname in py_files:
            fpath = os.path.join(_THIS_DIR, fname)
            with open(fpath, "r", encoding="utf-8") as fh:
                src = fh.read()
            tree = ast.parse(src, filename=fname)
            # First executable statement (ignoring module docstring) must be future annotations
            stmts = tree.body
            idx = 0
            if (
                stmts
                and isinstance(stmts[0], ast.Expr)
                and isinstance(stmts[0].value, ast.Constant)
                and isinstance(stmts[0].value.value, str)
            ):
                idx = 1
            self.assertLess(idx, len(stmts), msg=fname)
            first_stmt = stmts[idx]
            self.assertIsInstance(first_stmt, ast.ImportFrom, msg=f"{fname} missing future import")
            self.assertEqual(first_stmt.module, "__future__", msg=fname)
            self.assertTrue(
                any(alias.name == "annotations" for alias in first_stmt.names),
                msg=f"{fname} missing annotations import",
            )
            # No forbidden imports
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertNotIn(top, forbidden, msg=f"{fname} imports {top}")
                elif isinstance(node, ast.ImportFrom) and node.module:
                    top = node.module.split(".")[0]
                    self.assertNotIn(top, forbidden, msg=f"{fname} imports {top}")


if __name__ == "__main__":
    unittest.main(verbosity=2)
