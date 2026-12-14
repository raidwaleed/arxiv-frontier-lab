from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict

# Ensure sibling modules resolve cleanly regardless of caller's working directory
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from quantum_audit.benchmarks import (  # noqa: E402
    audit_custom_claim,
    run_catalog_audit,
)
from quantum_audit.cli import format_catalog_table  # noqa: E402
from quantum_audit.html_calculator import export_web_calculator  # noqa: E402


def run_demo(verbose: bool = True) -> Dict[str, Any]:
    """Run the Lab 10 Quantum Speedup Reality-Checker demo and return JSON-serializable metrics."""
    t0 = time.perf_counter()

    catalog_report = run_catalog_audit()

    # Demonstrate custom claim auditor on a realistic adversarial QLS claim:
    # A hypothetical "Quantum CFD Navier-Stokes" claim needing full velocity field
    # and unstructured mesh data without QRAM.
    custom_cfd_audit = audit_custom_claim(
        g_cl=1.2,
        g_kappa=0.5,
        g_G=0.0,  # paper claims g_G=0 without QRAM -> caught by circuit_no_qram floor!
        deliverable="full_vector",
        D=1.0e6,
        D_eff=1.0e6,
        p_succ=0.1,
        f=0.5,
        eps=1e-3,
        C_cl=1.0e10,
        G_tot=1.0e14,
        name="Hypothetical Unstructured-Mesh Quantum CFD (No QRAM)",
        data_loading="circuit_no_qram",
        claimed_speedup="exponential",
    )

    # Refresh standalone web_calculator.html in this lab directory
    html_path = os.path.join(_THIS_DIR, "web_calculator.html")
    exported_path = export_web_calculator(html_path)
    html_bytes = exported_path.stat().st_size

    wall_time_s = time.perf_counter() - t0

    verdicts_by_id: Dict[str, str] = {
        entry["benchmark_id"]: entry["computed_verdict"]
        for entry in catalog_report["benchmarks"]
    }
    fem = catalog_report["femoco_404_scaling"]

    headline = {
        "benchmark_count": catalog_report["benchmark_count"],
        "all_match_paper_verdicts": catalog_report["all_match_paper_verdicts"],
        "verdicts": verdicts_by_id,
        "femoco_76_r_star": float(fem["r_star_ref"]),
        "femoco_76_band": fem["ref_hardware_band"],
        "femoco_404_crit_g_cl_gq25": float(fem["critical_classical_exponents"]["g_Q=2.5"]),
        "femoco_404_crit_g_cl_gq30": float(fem["critical_classical_exponents"]["g_Q=3.0"]),
        "custom_claim_verdict": custom_cfd_audit["verdict"],
        "custom_claim_floor_enforced": bool(
            custom_cfd_audit["audit"]["stage1"]["data_loading_floor_applied"]
        ),
        "web_calculator_bytes": int(html_bytes),
        "wall_time_s": float(wall_time_s),
    }

    report: Dict[str, Any] = {
        "paper": catalog_report["paper"],
        "title": catalog_report["title"],
        "headline": headline,
        "catalog": catalog_report,
        "custom_claim_example": custom_cfd_audit,
        "web_calculator_path": str(exported_path),
        "wall_time_s": float(wall_time_s),
    }

    if verbose:
        print(f"Lab 10 — Quantum Speedup Reality-Checker ({report['paper']})")
        print()
        print(format_catalog_table(catalog_report))
        print()
        print(
            f"Custom claim audit [{custom_cfd_audit['name']}]: "
            f"{custom_cfd_audit['verdict']} "
            f"(no-QRAM floor applied={headline['custom_claim_floor_enforced']})"
        )
        print(f"Standalone Web Calculator: {exported_path} ({html_bytes:,} bytes)")
        print(f"Total demo wall time: {wall_time_s * 1000.0:.2f} ms")

    # Enforce strict RFC 8259 JSON serializability (zero NaN / Infinity)
    json.dumps(report, allow_nan=False)
    return report


if __name__ == "__main__":
    run_demo(verbose=True)
