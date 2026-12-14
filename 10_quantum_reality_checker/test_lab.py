from __future__ import annotations

import io
import json
import math
import os
import re
import subprocess
import sys
import tempfile
import time
import unittest
from contextlib import redirect_stdout

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import benchmarks as shim_benchmarks  # noqa: E402
import cli as shim_cli  # noqa: E402
import criterion as shim_criterion  # noqa: E402
import demo  # noqa: E402
import quantum_audit  # noqa: E402
from quantum_audit import (  # noqa: E402
    CIRCUIT_NO_QRAM_G_FLOOR,
    R_IDEAL,
    R_TIME,
    R_WORK,
    audit_claim_dict,
    audit_custom_claim,
    audit_elastic_waves_functional_counterfactual,
    classify_break_even_price,
    compute_readout_bounds,
    deliverable_readout_exponent,
    effective_gate_exponent,
    evaluate_admissibility,
    evaluate_stage1,
    evaluate_stage2,
    femoco_scaling_sensitivity,
    get_benchmark,
    get_benchmark_catalog,
    render_web_calculator_html,
    required_classical_exponent_for_band,
    run_catalog_audit,
)
from quantum_audit import cli as pkg_cli  # noqa: E402


class TestReadoutBoundsEq7(unittest.TestCase):
    def test_deliverable_branch_rule(self) -> None:
        self.assertEqual(deliverable_readout_exponent("functional"), 0.0)
        self.assertEqual(deliverable_readout_exponent("full_vector"), 1.0)
        with self.assertRaises(ValueError):
            deliverable_readout_exponent("unknown_mode")

    def test_exact_eq7_formulas(self) -> None:
        D = 1000.0
        D_eff = 250.0
        p_succ = 0.25
        f = 0.5
        eps = 1e-3
        rb = compute_readout_bounds("full_vector", D, D_eff, p_succ, f, eps)
        expected_samp = D_eff / (p_succ * f * eps * eps)
        expected_coh = math.sqrt((D * D_eff) / (p_succ * f)) / eps
        self.assertEqual(rb.g_R, 1.0)
        self.assertAlmostEqual(rb.sampling_floor, expected_samp, places=6)
        self.assertAlmostEqual(rb.coherent_floor, expected_coh, places=6)
        self.assertEqual(rb.best_mode, "coherent")
        self.assertAlmostEqual(rb.best_floor, expected_coh, places=6)

    def test_sparse_d_eff_sampling_beats_coherent_above_threshold(self) -> None:
        # When D_eff << D and eps is moderate, sampling can beat coherent readout
        D = 1.0e6
        D_eff = 10.0
        p_succ = 0.5
        f = 0.5
        thresh = math.sqrt(D_eff / (D * p_succ * f))  # sqrt(4e-5) ~ 0.00632
        rb_above = compute_readout_bounds("full_vector", D, D_eff, p_succ, f, eps=0.05)
        rb_below = compute_readout_bounds("full_vector", D, D_eff, p_succ, f, eps=1e-4)
        self.assertAlmostEqual(rb_above.coherent_advantage_eps_threshold, thresh, places=9)
        self.assertEqual(rb_above.best_mode, "sampling")
        self.assertEqual(rb_below.best_mode, "coherent")

    def test_invalid_readout_inputs_rejected(self) -> None:
        with self.assertRaises(ValueError):
            compute_readout_bounds("full_vector", D=100.0, D_eff=200.0, p_succ=0.5, f=0.5, eps=1e-3)
        with self.assertRaises(ValueError):
            compute_readout_bounds("functional", D=0.5, D_eff=0.5, p_succ=0.5, f=0.5, eps=1e-3)
        with self.assertRaises(ValueError):
            compute_readout_bounds("functional", D=1.0, D_eff=1.0, p_succ=0.0, f=0.5, eps=1e-3)
        with self.assertRaises(ValueError):
            compute_readout_bounds("functional", D=1.0, D_eff=1.0, p_succ=0.5, f=1.5, eps=1e-3)
        with self.assertRaises(ValueError):
            compute_readout_bounds("functional", D=1.0, D_eff=1.0, p_succ=0.5, f=0.5, eps=0.0)


class TestStage1AndStage2Criterion(unittest.TestCase):
    def test_stage1_classification_pass_marginal_fail(self) -> None:
        s_pass = evaluate_stage1(g_cl=2.0, g_kappa=0.5, g_G=0.5, deliverable="functional")
        self.assertEqual(s_pass.status, "PASS")
        self.assertAlmostEqual(s_pass.exponent_margin, 1.0)

        s_marg = evaluate_stage1(g_cl=1.1, g_kappa=0.5, g_G=0.5, deliverable="functional")
        self.assertEqual(s_marg.status, "MARGINAL")
        self.assertAlmostEqual(s_marg.exponent_margin, 0.1)

        s_eq = evaluate_stage1(g_cl=1.0, g_kappa=0.5, g_G=0.5, deliverable="functional")
        self.assertEqual(s_eq.status, "FAIL_ASYMPTOTIC")
        self.assertFalse(s_eq.passes_strict_inequality)

        s_fail = evaluate_stage1(g_cl=1.2, g_kappa=0.5, g_G=0.5, deliverable="full_vector")
        self.assertEqual(s_fail.status, "FAIL_ASYMPTOTIC")
        self.assertAlmostEqual(s_fail.g_quantum_total, 2.0)

    def test_no_qram_circuit_loading_floor_and_arithmetic_stencil(self) -> None:
        g_eff, applied = effective_gate_exponent(0.0, "circuit_no_qram")
        self.assertEqual(g_eff, CIRCUIT_NO_QRAM_G_FLOOR)
        self.assertTrue(applied)

        g_st, st_applied = effective_gate_exponent(0.0, "arithmetic_stencil")
        self.assertEqual(g_st, 0.0)
        self.assertFalse(st_applied)

        # Claiming g_G=0 without QRAM against g_cl=1.4 with full_vector (g_R=1) must FAIL
        s1 = evaluate_stage1(
            g_cl=1.4,
            g_kappa=0.0,
            g_G=0.0,
            deliverable="full_vector",
            data_loading="circuit_no_qram",
        )
        self.assertTrue(s1.data_loading_floor_applied)
        self.assertEqual(s1.g_G_effective, 0.5)
        self.assertEqual(s1.status, "FAIL_ASYMPTOTIC")

    def test_stage2_hardware_bands_exact_boundaries(self) -> None:
        self.assertEqual(R_IDEAL, 1.0)
        self.assertEqual(R_WORK, 1.4e8)
        self.assertEqual(R_TIME, 3.4e13)

        self.assertEqual(classify_break_even_price(0.999)[0], "IMPOSSIBLE")
        self.assertEqual(classify_break_even_price(1.0)[0], "FAIL_WORK")
        self.assertEqual(classify_break_even_price(1.39e8)[0], "FAIL_WORK")
        self.assertEqual(classify_break_even_price(1.4e8)[0], "PRICE_DECIDED")
        self.assertEqual(classify_break_even_price(1.0e10)[0], "PRICE_DECIDED")
        self.assertEqual(classify_break_even_price(3.39e13)[0], "PRICE_DECIDED")
        self.assertEqual(classify_break_even_price(3.4e13)[0], "PASS_EXASCALE")
        self.assertEqual(classify_break_even_price(1.0e16)[0], "PASS_EXASCALE")

    def test_stage2_crossover_scaling_and_overflow_safety(self) -> None:
        s1 = evaluate_stage1(g_cl=2.0, g_kappa=0.5, g_G=0.5, deliverable="functional")
        s2_coh = evaluate_stage2(s1, eps=1e-3, readout_mode="coherent", C_cl=1e20, G_tot=1e6)
        s2_samp = evaluate_stage2(s1, eps=1e-3, readout_mode="sampling", C_cl=1e20, G_tot=1e6)
        self.assertAlmostEqual(s2_coh.n_star_scaling, 1e3, places=6)
        self.assertAlmostEqual(s2_samp.n_star_scaling, 1e6, places=4)
        self.assertAlmostEqual(s2_coh.r_star, 1e14, places=3)
        self.assertEqual(s2_coh.hardware_band, "PASS_EXASCALE")

        # Tiny delta_g should not raise OverflowError and must remain strict JSON
        s1_tiny = evaluate_stage1(g_cl=1.005, g_kappa=0.5, g_G=0.5, deliverable="functional")
        s2_tiny = evaluate_stage2(s1_tiny, eps=1e-4, readout_mode="sampling")
        self.assertTrue(s2_tiny.crossover_exists)
        self.assertTrue(s2_tiny.n_star_overflow)
        self.assertIsNone(s2_tiny.n_star_scaling)
        self.assertAlmostEqual(s2_tiny.log10_n_star_scaling, 1600.0, places=3)
        json.dumps(s2_tiny.to_dict(), allow_nan=False)

    def test_exponential_claim_disproved_when_gq_positive(self) -> None:
        res = evaluate_admissibility(
            g_cl=3.0,
            g_kappa=1.0,
            g_G=0.0,
            deliverable="functional",
            eps=1e-3,
            C_cl=1e22,
            G_tot=1e8,
            data_loading="arithmetic_stencil",
            claimed_speedup="exponential",
        )
        self.assertEqual(res.stage1.status, "PASS")
        self.assertFalse(res.stage1.exponential_claim_valid)
        self.assertEqual(res.verdict, "FAIL")


class TestPaperBenchmarksCatalog(unittest.TestCase):
    def test_all_five_benchmarks_match_paper_verdicts(self) -> None:
        catalog = run_catalog_audit()
        self.assertEqual(catalog["benchmark_count"], 5)
        self.assertTrue(catalog["all_match_paper_verdicts"])

        verdicts = {
            e["benchmark_id"]: e["computed_verdict"]
            for e in catalog["benchmarks"]
        }
        self.assertEqual(verdicts["ac_power_flow"], "FAIL_ASYMPTOTIC")
        self.assertEqual(verdicts["elastic_waves_1d"], "FAIL")
        self.assertEqual(verdicts["coupled_oscillators"], "PASS")
        self.assertEqual(verdicts["poisson_3d_functional"], "PASS")
        self.assertEqual(verdicts["femoco_76_orbital"], "PRICE_DECIDED")

        # Strict RFC 8259 JSON check (no NaN or Infinity)
        json.dumps(catalog, allow_nan=False)

    def test_ac_power_flow_details(self) -> None:
        spec = get_benchmark("ac_power_flow")
        self.assertEqual(spec.problem_size_n, 9241.0)
        self.assertEqual(spec.deliverable, "full_vector")
        res = spec.audit()
        self.assertEqual(res.stage1.status, "FAIL_ASYMPTOTIC")
        self.assertLess(res.stage1.exponent_margin, 0.0)
        self.assertEqual(res.stage2.hardware_band, "IMPOSSIBLE")
        self.assertLess(res.stage2.r_star, R_IDEAL)
        self.assertEqual(res.verdict, "FAIL_ASYMPTOTIC")

    def test_elastic_waves_1d_disproves_exponential_even_counterfactual(self) -> None:
        spec = get_benchmark("elastic_waves_1d")
        res = spec.audit()
        self.assertEqual(res.verdict, "FAIL")
        self.assertFalse(res.stage1.exponential_claim_valid)
        self.assertEqual(res.stage1.status, "FAIL_ASYMPTOTIC")

        cf = audit_elastic_waves_functional_counterfactual()
        self.assertEqual(cf["verdict"], "FAIL")
        self.assertFalse(cf["exponential_claim_valid"])
        self.assertEqual(cf["hardware_band"], "FAIL_WORK")

    def test_coupled_oscillators_and_3d_poisson_pass_both_stages(self) -> None:
        for bid in ("coupled_oscillators", "poisson_3d_functional"):
            res = get_benchmark(bid).audit()
            self.assertEqual(res.stage1.status, "PASS")
            self.assertEqual(res.stage2.hardware_band, "PASS_EXASCALE")
            self.assertGreaterEqual(res.stage2.r_star, R_TIME)
            self.assertEqual(res.verdict, "PASS")

    def test_femoco_76_and_404_orbital_scaling_sensitivity(self) -> None:
        spec = get_benchmark("femoco_76_orbital")
        self.assertEqual(spec.problem_size_n, 76.0)
        self.assertAlmostEqual(spec.G_tot, 9.99e8, places=2)
        res = spec.audit()
        self.assertEqual(res.verdict, "PRICE_DECIDED")
        self.assertGreater(res.stage2.r_star, R_WORK)
        self.assertLess(res.stage2.r_star, R_TIME)
        self.assertAlmostEqual(math.log10(res.stage2.r_star), 10.0, delta=0.1)

        fem = femoco_scaling_sensitivity()
        self.assertEqual(fem["n_ref"], 76)
        self.assertEqual(fem["n_target"], 404)
        self.assertEqual(fem["ref_hardware_band"], "PRICE_DECIDED")

        # Critical classical exponent for 404-orbital exascale crossover lies in (7, 8)
        g_crit_25 = fem["critical_classical_exponents"]["g_Q=2.5"]
        g_crit_30 = fem["critical_classical_exponents"]["g_Q=3.0"]
        self.assertGreater(g_crit_25, 7.0)
        self.assertLess(g_crit_25, 8.0)
        self.assertGreater(g_crit_30, 7.5)
        self.assertLess(g_crit_30, 8.0)

        # Verify analytical helper agrees
        direct_crit = required_classical_exponent_for_band(
            76.0, 404.0, fem["r_star_ref"], 2.5, R_TIME
        )
        self.assertAlmostEqual(direct_crit, g_crit_25, places=9)

        # Verify N^7 still PRICE_DECIDED while N^8 clears EXASCALE for both g_Q=2.5 and 3.0
        for sc in fem["scenarios"]:
            by_gcl = {row["g_cl"]: row for row in sc["rows"]}
            self.assertFalse(by_gcl[7.0]["clears_exascale"])
            self.assertEqual(by_gcl[7.0]["hardware_band"], "PRICE_DECIDED")
            self.assertTrue(by_gcl[8.0]["clears_exascale"])
            self.assertEqual(by_gcl[8.0]["hardware_band"], "PASS_EXASCALE")

    def test_custom_claim_auditor_and_dict_interface(self) -> None:
        rep = audit_custom_claim(
            g_cl=3.0,
            g_kappa=0.5,
            g_G=0.5,
            deliverable="functional",
            D=1.0,
            D_eff=1.0,
            p_succ=0.5,
            f=0.5,
            eps=1e-3,
            C_cl=1.0e20,
            G_tot=1.0e10,
            data_loading="circuit_no_qram",
        )
        self.assertEqual(rep["verdict"], "PRICE_DECIDED")
        self.assertAlmostEqual(rep["audit"]["stage2"]["r_star"], 1.0e10)
        json.dumps(rep, allow_nan=False)

        rep2 = audit_claim_dict(
            {
                "name": "JSON Test Claim",
                "g_cl": 1.5,
                "g_kappa": 0.5,
                "g_G": 0.5,
                "deliverable": "full_vector",
                "D": 5000,
                "D_eff": 5000,
                "eps": 1e-3,
                "C_cl": 1e8,
                "G_tot": 1e12,
            }
        )
        self.assertEqual(rep2["verdict"], "FAIL_ASYMPTOTIC")


class TestCLIAndWebCalculator(unittest.TestCase):
    def test_cli_catalog_json(self) -> None:
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = pkg_cli.main(["--catalog", "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["benchmark_count"], 5)
        self.assertTrue(parsed["all_match_paper_verdicts"])

    def test_cli_claim_json_inline_and_file(self) -> None:
        claim = {
            "name": "Inline CLI Claim",
            "g_cl": 4.0,
            "g_kappa": 0.5,
            "g_G": 0.0,
            "deliverable": "functional",
            "data_loading": "arithmetic_stencil",
            "eps": 1e-3,
            "C_cl": 1e24,
            "G_tot": 1e9,
        }
        buf = io.StringIO()
        with redirect_stdout(buf):
            rc = pkg_cli.main(["--claim-json", json.dumps(claim), "--json"])
        self.assertEqual(rc, 0)
        parsed = json.loads(buf.getvalue())
        self.assertEqual(parsed["verdict"], "PASS")

        with tempfile.TemporaryDirectory() as tmpdir:
            claim_path = os.path.join(tmpdir, "claim.json")
            with open(claim_path, "w", encoding="utf-8") as fh:
                json.dump(claim, fh)
            buf2 = io.StringIO()
            with redirect_stdout(buf2):
                rc2 = pkg_cli.main(["--claim-json", claim_path, "--json"])
            self.assertEqual(rc2, 0)
            self.assertEqual(json.loads(buf2.getvalue())["verdict"], "PASS")

    def test_cli_export_html_and_standalone_file(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_html = os.path.join(tmpdir, "calc.html")
            buf = io.StringIO()
            with redirect_stdout(buf):
                rc = pkg_cli.main(["--export-html", out_html])
            self.assertEqual(rc, 0)
            self.assertTrue(os.path.isfile(out_html))
            with open(out_html, "r", encoding="utf-8") as fh:
                exported = fh.read()

        repo_html_path = os.path.join(_THIS_DIR, "web_calculator.html")
        self.assertTrue(os.path.isfile(repo_html_path))
        with open(repo_html_path, "r", encoding="utf-8") as fh:
            repo_html = fh.read()
        self.assertEqual(exported, repo_html)
        self.assertEqual(repo_html, render_web_calculator_html())

        # Zero external CDN / network dependencies
        self.assertNotIn("http://", repo_html)
        self.assertNotIn("https://", repo_html)
        # Key UI elements present
        for token in (
            "Quantum Speedup Reality-Checker",
            "svg-plane",
            "svg-gauge",
            "r_work = 1.4e8",
            "r_time = 3.4e13",
            "ac_power_flow",
            "elastic_waves_1d",
            "coupled_oscillators",
            "poisson_3d_functional",
            "femoco_76_orbital",
        ):
            self.assertIn(token, repo_html)

        # Embedded JSON payload parses cleanly and matches catalog count
        m = re.search(r"const CATALOG_DATA = (\{.*?\});\n\n\(function", repo_html, re.S)
        self.assertIsNotNone(m)
        embedded = json.loads(m.group(1))
        self.assertEqual(len(embedded["presets"]), 5)
        self.assertEqual(embedded["constants"]["r_work"], R_WORK)
        self.assertEqual(embedded["constants"]["r_time"], R_TIME)


class TestPackagingShimsAndDemo(unittest.TestCase):
    def test_shims_reexport_package_objects(self) -> None:
        self.assertIs(shim_criterion.evaluate_admissibility, quantum_audit.evaluate_admissibility)
        self.assertIs(shim_benchmarks.run_catalog_audit, quantum_audit.run_catalog_audit)
        self.assertIs(shim_benchmarks.audit_custom_claim, quantum_audit.audit_custom_claim)
        self.assertIs(shim_cli.main, pkg_cli.main)
        self.assertEqual(len(get_benchmark_catalog()), 5)

    def test_pyproject_spdx_and_namespace(self) -> None:
        pyproject_path = os.path.join(_THIS_DIR, "pyproject.toml")
        with open(pyproject_path, "r", encoding="utf-8") as fh:
            content = fh.read()
        self.assertIn('license = "MIT"', content)
        self.assertIn('packages = ["quantum_audit"]', content)
        self.assertIn('quantum-audit = "quantum_audit.cli:main"', content)
        self.assertNotIn("py-modules", content)

    def test_demo_fast_and_json_serializable(self) -> None:
        t0 = time.perf_counter()
        report = demo.run_demo(verbose=False)
        elapsed = time.perf_counter() - t0
        self.assertLess(elapsed, 5.0)
        json.dumps(report, allow_nan=False)
        self.assertTrue(report["headline"]["all_match_paper_verdicts"])
        self.assertEqual(report["headline"]["benchmark_count"], 5)
        self.assertEqual(report["headline"]["femoco_76_band"], "PRICE_DECIDED")
        self.assertTrue(report["headline"]["custom_claim_floor_enforced"])

    def test_cli_shim_subprocess(self) -> None:
        proc = subprocess.run(
            [sys.executable, os.path.join(_THIS_DIR, "cli.py"), "--version"],
            capture_output=True,
            text=True,
            check=True,
        )
        self.assertIn("0.1.0", proc.stdout)


if __name__ == "__main__":
    unittest.main()
