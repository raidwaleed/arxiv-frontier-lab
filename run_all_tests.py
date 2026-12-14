from __future__ import annotations

import argparse
import gc
import io
import os
import sys
import time
import unittest
from dataclasses import dataclass
from typing import List, Optional, Tuple


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# (suite_dir, arxiv_id, short_name, deliverable_label, expected_files)
SUITES: List[Tuple[str, str, str, str, Tuple[str, ...]]] = [
    (
        "01_receipts_ledger",
        "2612.18963",
        "Keep the Receipts (TMS)",
        "receipts-ledger-mcp (PyPI)",
        ("pyproject.toml", "mcp_config.example.json", "receipts_mcp/mcp_server.py"),
    ),
    (
        "02_scar_rl_auditor",
        "2612.18954",
        "SCAR (RL MIA Auditor)",
        "scar-audit (PyPI) + live",
        ("pyproject.toml", "scar_audit/live_auditor.py"),
    ),
    (
        "03_visual_kv_evictor",
        "2612.18988",
        "Looking Without Seeing",
        "ablation + UPSTREAM_NOTE",
        ("ablation_question_first.py", "UPSTREAM_NOTE_QUESTION_FIRST.md"),
    ),
    (
        "04_treecode_attention",
        "2612.18616",
        "Treecode Attention",
        "OutlierGuard + UPSTREAM_NOTE",
        ("birch_tc.py", "UPSTREAM_NOTE_DECOY_AND_4BIT.md"),
    ),
    (
        "05_pqp2p_vpn",
        "2612.18453",
        "PQP2P (PQ VPN + NAT)",
        "udp_harness + UPSTREAM_AUDIT",
        ("udp_harness.py", "UPSTREAM_AUDIT_PACKET.md", "verify_proverif.sh"),
    ),
    (
        "06_bol_optimizer",
        "2612.18909",
        "Traveling Light (BOL)",
        "bol-opt (PyPI) + Ask/Tell",
        ("pyproject.toml", "bol_opt/api.py", "bol_opt/cli.py"),
    ),
    (
        "07_schetech_pcb",
        "2612.19037",
        "SCHetch (PCB CV + ERC)",
        "CV tracer + KiCad exporter",
        ("schematic_api.py", "cv_reconstructor.py", "demo.py"),
    ),
    (
        "08_tame_mcp_guard",
        "2612.18321",
        "TAME (Agent Governance)",
        "tame-mcp-guard + Chaos BFS",
        ("pyproject.toml", "tame_mcp_guard/mcp_proxy.py", "tame_mcp_guard/chaos_checker.py"),
    ),
    (
        "09_jump_kl_profiler",
        "2612.18355",
        "Jump-Process KL Theory",
        "4 families + Eff.Scheduler",
        ("jump_theory.py", "adaptive_scheduler.py", "demo.py"),
    ),
    (
        "10_quantum_reality_checker",
        "2612.18831",
        "Quantum Solver Criterion",
        "quantum-audit + web calc",
        ("pyproject.toml", "quantum_audit/criterion.py", "web_calculator.html"),
    ),
    (
        "papers",
        "workshop",
        "LaTeX Workshop Papers",
        "3 LaTeX drafts + SVG/TikZ",
        (
            "generate_figures.py",
            "03_question_first_vlm/main.tex",
            "04_treecode_decoy_guard/main.tex",
            "06_bol_adapt_div/main.tex",
        ),
    ),
    (
        "runpod",
        "gpu-kit",
        "RunPod Real-GPU Kit",
        "2 patches + 4 scripts + API",
        (
            "patches/treecode_outlier_guard.patch",
            "patches/looking_without_seeing_question_first.patch",
            "01_validate_treecode_gpu.py",
            "02_validate_question_first_vlm.py",
            "03_validate_bol_real_datasets.py",
            "launch_runpod_api.py",
            "run_all_on_runpod.sh",
        ),
    ),
]

PRESERVED_MODULE_PREFIXES = (
    "numpy",
    "scipy",
    "cryptography",
    "PIL",
    "_cffi_backend",
    "cffi",
)


@dataclass
class SuiteTestReport:
    suite_dir: str
    arxiv_id: str
    short_name: str
    deliverable_label: str
    tests_run: int
    passed: int
    failures: int
    errors: int
    skipped: int
    runtime_s: float
    ok: bool
    missing_artifacts: List[str]
    failure_details: List[str]


def _snapshot_modules() -> set:
    return set(sys.modules.keys())


def _is_repo_local_module(mod_name: str, mod: object) -> bool:
    if mod_name.startswith(("_lab_", "_papers_")):
        return True
    mod_file = getattr(mod, "__file__", None)
    if isinstance(mod_file, str):
        try:
            if os.path.abspath(mod_file).startswith(ROOT_DIR + os.sep):
                return True
        except OSError:
            pass
    mod_path = getattr(mod, "__path__", None)
    if mod_path is not None:
        for entry in mod_path:
            if isinstance(entry, str) and os.path.abspath(entry).startswith(ROOT_DIR + os.sep):
                return True
    return False


def _restore_environment(orig_path: List[str], orig_modules: set) -> None:
    sys.path[:] = orig_path
    for mod_name in list(sys.modules.keys()):
        if mod_name in orig_modules:
            continue
        mod = sys.modules.get(mod_name)
        if mod is None or _is_repo_local_module(mod_name, mod):
            del sys.modules[mod_name]


def run_suite_tests(
    suite_dir: str,
    arxiv_id: str,
    short_name: str,
    deliverable_label: str,
    expected_files: Tuple[str, ...],
    verbose: bool = False,
) -> SuiteTestReport:
    abs_suite_dir = os.path.join(ROOT_DIR, suite_dir)
    if not os.path.isdir(abs_suite_dir):
        return SuiteTestReport(
            suite_dir=suite_dir,
            arxiv_id=arxiv_id,
            short_name=short_name,
            deliverable_label=deliverable_label,
            tests_run=0,
            passed=0,
            failures=0,
            errors=1,
            skipped=0,
            runtime_s=0.0,
            ok=False,
            missing_artifacts=list(expected_files),
            failure_details=[f"Suite directory not found: {abs_suite_dir}"],
        )

    missing_artifacts = [
        rel for rel in expected_files if not os.path.isfile(os.path.join(abs_suite_dir, rel))
    ]

    orig_path = list(sys.path)
    orig_modules = _snapshot_modules()
    sys.path.insert(0, abs_suite_dir)
    gc.collect()

    t0 = time.perf_counter()
    failure_details: List[str] = []
    try:
        loader = unittest.TestLoader()
        suite = loader.discover(
            start_dir=abs_suite_dir,
            pattern="test*.py",
            top_level_dir=abs_suite_dir,
        )
        stream = sys.stdout if verbose else io.StringIO()
        if verbose:
            print(f"\n--- Running tests for {suite_dir} ({arxiv_id}) ---")
        runner = unittest.TextTestRunner(
            stream=stream,
            verbosity=2 if verbose else 0,
            warnings="default",
        )
        result = runner.run(suite)
        elapsed = time.perf_counter() - t0

        tests_run = result.testsRun
        n_fail = len(result.failures)
        n_err = len(result.errors)
        n_skip = len(result.skipped)
        n_pass = tests_run - n_fail - n_err - n_skip
        ok = tests_run > 0 and result.wasSuccessful() and not missing_artifacts

        for test_case, tb in result.failures:
            failure_details.append(f"[FAIL] {suite_dir} :: {test_case}\n{tb}")
        for test_case, tb in result.errors:
            failure_details.append(f"[ERROR] {suite_dir} :: {test_case}\n{tb}")
        if tests_run == 0:
            failure_details.append(f"[ERROR] {suite_dir} :: No tests discovered.")
        for rel in missing_artifacts:
            failure_details.append(f"[MISSING ARTIFACT] {suite_dir}/{rel}")

        return SuiteTestReport(
            suite_dir=suite_dir,
            arxiv_id=arxiv_id,
            short_name=short_name,
            deliverable_label=deliverable_label,
            tests_run=tests_run,
            passed=n_pass,
            failures=n_fail,
            errors=n_err,
            skipped=n_skip,
            runtime_s=elapsed,
            ok=ok,
            missing_artifacts=missing_artifacts,
            failure_details=failure_details,
        )
    except Exception as exc:  # pragma: no cover - defensive
        elapsed = time.perf_counter() - t0
        return SuiteTestReport(
            suite_dir=suite_dir,
            arxiv_id=arxiv_id,
            short_name=short_name,
            deliverable_label=deliverable_label,
            tests_run=0,
            passed=0,
            failures=0,
            errors=1,
            skipped=0,
            runtime_s=elapsed,
            ok=False,
            missing_artifacts=missing_artifacts,
            failure_details=[f"[EXCEPTION] {suite_dir}: {exc!r}"],
        )
    finally:
        _restore_environment(orig_path, orig_modules)


def print_summary_table(reports: List[SuiteTestReport], total_wall_s: float) -> None:
    headers = (
        "Suite",
        "arXiv ID",
        "Deliverable",
        "Run",
        "Pass",
        "Fail",
        "Err",
        "Skip",
        "Time(s)",
        "Status",
    )
    rows: List[Tuple[str, ...]] = []
    for r in reports:
        rows.append((
            r.suite_dir,
            r.arxiv_id,
            r.deliverable_label,
            str(r.tests_run),
            str(r.passed),
            str(r.failures),
            str(r.errors),
            str(r.skipped),
            f"{r.runtime_s:.3f}",
            "PASS" if r.ok else "FAIL",
        ))

    tot_run = sum(r.tests_run for r in reports)
    tot_pass = sum(r.passed for r in reports)
    tot_fail = sum(r.failures for r in reports)
    tot_err = sum(r.errors for r in reports)
    tot_skip = sum(r.skipped for r in reports)
    all_ok = all(r.ok for r in reports) and tot_run > 0

    totals_row = (
        "TOTAL",
        f"{len(reports)} suites",
        "10 labs + papers + runpod",
        str(tot_run),
        str(tot_pass),
        str(tot_fail),
        str(tot_err),
        str(tot_skip),
        f"{total_wall_s:.3f}",
        "PASS" if all_ok else "FAIL",
    )

    widths = [
        max(len(headers[i]), len(totals_row[i]), *(len(row[i]) for row in rows))
        for i in range(len(headers))
    ]
    right_align = {3, 4, 5, 6, 7, 8}

    def fmt_row(cols: Tuple[str, ...]) -> str:
        parts = []
        for i, col in enumerate(cols):
            if i in right_align:
                parts.append(col.rjust(widths[i]))
            else:
                parts.append(col.ljust(widths[i]))
        return "| " + " | ".join(parts) + " |"

    sep = "+-" + "-+-".join("-" * w for w in widths) + "-+"
    eq_sep = "+=" + "=+=".join("=" * w for w in widths) + "=+"

    print("\n" + sep)
    print(fmt_row(headers))
    print(eq_sep)
    for row in rows:
        print(fmt_row(row))
    print(sep)
    print(fmt_row(totals_row))
    print(sep)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(
        description="Discover and execute unittest suites across all 10 arXiv Frontier Labs + papers/ + runpod/."
    )
    parser.add_argument(
        "-v",
        "--verbose",
        action="store_true",
        help="Show per-test unittest output.",
    )
    parser.add_argument(
        "--lab",
        type=str,
        default=None,
        help="Optional substring filter to run a subset of suites (e.g. '08', 'quantum', 'papers').",
    )
    args = parser.parse_args(argv)

    selected = [
        item for item in SUITES
        if args.lab is None
        or args.lab.lower() in item[0].lower()
        or args.lab.lower() in item[2].lower()
        or args.lab.lower() in item[3].lower()
    ]
    if not selected:
        print(f"No suites matched filter: {args.lab!r}", file=sys.stderr)
        return 1

    print("=" * 100)
    print(f"arXiv Frontier Lab — Unified Test Runner (Python {sys.version.split()[0]})")
    print("=" * 100)

    t_start = time.perf_counter()
    reports: List[SuiteTestReport] = []
    for suite_dir, arxiv_id, short_name, deliverable_label, expected_files in selected:
        report = run_suite_tests(
            suite_dir,
            arxiv_id,
            short_name,
            deliverable_label,
            expected_files,
            verbose=args.verbose,
        )
        reports.append(report)
    total_wall = time.perf_counter() - t_start

    print_summary_table(reports, total_wall)

    all_failures: List[str] = []
    for r in reports:
        all_failures.extend(r.failure_details)
    if all_failures:
        print("\nFailure / Error Details:")
        for detail in all_failures:
            print(detail)

    all_ok = all(r.ok for r in reports) and sum(r.tests_run for r in reports) > 0
    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
