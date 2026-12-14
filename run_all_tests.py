from __future__ import annotations

import argparse
import io
import os
import sys
import time
import unittest
from dataclasses import dataclass
from typing import List, Optional, Tuple


ROOT_DIR = os.path.dirname(os.path.abspath(__file__))

# (lab_dir, arxiv_id, short_name, phase2_deliverable_label, expected_phase2_files)
LABS: List[Tuple[str, str, str, str, Tuple[str, ...]]] = [
    (
        "01_receipts_ledger",
        "2612.18963",
        "Keep the Receipts (TMS)",
        "receipts-mcp (JSON/SQLite)",
        ("pyproject.toml", "mcp_config.example.json", "mcp_server.py"),
    ),
    (
        "02_scar_rl_auditor",
        "2612.18954",
        "SCAR (RL MIA Auditor)",
        "scar-audit + live_auditor",
        ("pyproject.toml", "live_auditor.py"),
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
        "bol-opt (api.py + cli.py)",
        ("pyproject.toml", "api.py", "cli.py"),
    ),
]

PRESERVED_MODULE_PREFIXES = (
    "numpy",
    "scipy",
    "cryptography",
    "_cffi_backend",
    "cffi",
)


@dataclass
class LabTestReport:
    lab_dir: str
    arxiv_id: str
    short_name: str
    phase2_label: str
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


def _restore_environment(orig_path: List[str], orig_modules: set) -> None:
    sys.path[:] = orig_path
    for mod_name in list(sys.modules.keys()):
        if mod_name in orig_modules:
            continue
        if mod_name.startswith(PRESERVED_MODULE_PREFIXES):
            continue
        del sys.modules[mod_name]


def run_lab_tests(
    lab_dir: str,
    arxiv_id: str,
    short_name: str,
    phase2_label: str,
    expected_files: Tuple[str, ...],
    verbose: bool = False,
) -> LabTestReport:
    abs_lab_dir = os.path.join(ROOT_DIR, lab_dir)
    if not os.path.isdir(abs_lab_dir):
        return LabTestReport(
            lab_dir=lab_dir,
            arxiv_id=arxiv_id,
            short_name=short_name,
            phase2_label=phase2_label,
            tests_run=0,
            passed=0,
            failures=0,
            errors=1,
            skipped=0,
            runtime_s=0.0,
            ok=False,
            missing_artifacts=list(expected_files),
            failure_details=[f"Lab directory not found: {abs_lab_dir}"],
        )

    missing_artifacts = [
        rel for rel in expected_files if not os.path.isfile(os.path.join(abs_lab_dir, rel))
    ]

    orig_path = list(sys.path)
    orig_modules = _snapshot_modules()
    sys.path.insert(0, abs_lab_dir)

    t0 = time.perf_counter()
    failure_details: List[str] = []
    try:
        loader = unittest.TestLoader()
        suite = loader.discover(start_dir=abs_lab_dir, pattern="test*.py", top_level_dir=abs_lab_dir)
        stream = sys.stdout if verbose else io.StringIO()
        if verbose:
            print(f"\n--- Running tests for {lab_dir} (arXiv:{arxiv_id}) ---")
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
            failure_details.append(f"[FAIL] {lab_dir} :: {test_case}\n{tb}")
        for test_case, tb in result.errors:
            failure_details.append(f"[ERROR] {lab_dir} :: {test_case}\n{tb}")
        if tests_run == 0:
            failure_details.append(f"[ERROR] {lab_dir} :: No tests discovered.")
        for rel in missing_artifacts:
            failure_details.append(f"[MISSING ARTIFACT] {lab_dir}/{rel}")

        return LabTestReport(
            lab_dir=lab_dir,
            arxiv_id=arxiv_id,
            short_name=short_name,
            phase2_label=phase2_label,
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
        return LabTestReport(
            lab_dir=lab_dir,
            arxiv_id=arxiv_id,
            short_name=short_name,
            phase2_label=phase2_label,
            tests_run=0,
            passed=0,
            failures=0,
            errors=1,
            skipped=0,
            runtime_s=elapsed,
            ok=False,
            missing_artifacts=missing_artifacts,
            failure_details=[f"[EXCEPTION] {lab_dir}: {exc!r}"],
        )
    finally:
        _restore_environment(orig_path, orig_modules)


def print_summary_table(reports: List[LabTestReport], total_wall_s: float) -> None:
    headers = (
        "Lab",
        "arXiv ID",
        "Phase 2 Deliverable",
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
            r.lab_dir,
            r.arxiv_id,
            r.phase2_label,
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
        f"{len(reports)} labs",
        "3 pkgs + 3 harnesses + 3 PR notes",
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
        description="Discover and execute unittest suites across all 6 arXiv Frontier Labs (Phase 1 + Phase 2)."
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
        help="Optional substring filter to run a subset of labs (e.g. '04' or 'bol').",
    )
    args = parser.parse_args(argv)

    selected = [
        lab for lab in LABS
        if args.lab is None
        or args.lab.lower() in lab[0].lower()
        or args.lab.lower() in lab[2].lower()
        or args.lab.lower() in lab[3].lower()
    ]
    if not selected:
        print(f"No labs matched filter: {args.lab!r}", file=sys.stderr)
        return 1

    print("=" * 96)
    print(f"arXiv Frontier Lab — Unified Test Runner (Python {sys.version.split()[0]})")
    print("=" * 96)

    t_start = time.perf_counter()
    reports: List[LabTestReport] = []
    for lab_dir, arxiv_id, short_name, phase2_label, expected_files in selected:
        report = run_lab_tests(
            lab_dir,
            arxiv_id,
            short_name,
            phase2_label,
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
