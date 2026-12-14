from __future__ import annotations

"""Command-line interface for ``quantum-audit`` (arXiv:2612.18831)."""

import argparse
import json
import os
import sys
from typing import Any, Dict, List, Optional, Sequence

from .benchmarks import (
    audit_claim_dict,
    femoco_scaling_sensitivity,
    get_benchmark,
    run_catalog_audit,
)
from .criterion import R_IDEAL, R_TIME, R_WORK
from .html_calculator import export_web_calculator

__version__ = "0.1.0"


def _fmt_sci(val: Optional[float]) -> str:
    if val is None:
        return "n/a"
    return f"{val:.2e}"


def format_catalog_table(report: Dict[str, Any]) -> str:
    """Render a crisp ASCII table of the 5-benchmark paper catalog."""
    lines = [
        f"Quantum Speedup Reality-Checker — {report['paper']}",
        report["title"],
        f"Hardware bands: r_ideal={R_IDEAL:.1f} | r_work={R_WORK:.1e} | r_time={R_TIME:.1e}",
        "",
        f"{'Benchmark':<34} {'g_cl':>5} {'g_Q':>5} {'dg':>6} {'Stage 1':<15} {'r*':>9} {'Verdict':<15}",
        "-" * 96,
    ]
    for entry in report["benchmarks"]:
        s1 = entry["audit"]["stage1"]
        s2 = entry["audit"]["stage2"]
        lines.append(
            f"{entry['short_label']:<34} "
            f"{s1['g_cl']:>5.2f} "
            f"{s1['g_quantum_total']:>5.2f} "
            f"{s1['exponent_margin']:>+6.2f} "
            f"{s1['status']:<15} "
            f"{_fmt_sci(s2['r_star']):>9} "
            f"{entry['computed_verdict']:<15}"
        )

    fem = report["femoco_404_scaling"]
    crit = fem["critical_classical_exponents"]
    crit_str = ", ".join(f"{k} -> g_cl > {v:.2f}" for k, v in crit.items())
    lines.extend(
        [
            "",
            f"FeMoco 76->404 orbital exascale crossover (r* >= {R_TIME:.1e}): {crit_str}",
        ]
    )
    return "\n".join(lines)


def format_claim_report(report: Dict[str, Any]) -> str:
    """Render a readable single-claim audit report."""
    audit = report["audit"]
    ro = audit["readout"]
    s1 = audit["stage1"]
    s2 = audit["stage2"]
    lines = [
        f"Claim: {report['name']}",
        f"VERDICT: {report['verdict']}",
        f"Reason : {report['verdict_reason']}",
        "",
        "Readout Bounds (Eq. 7):",
        f"  deliverable = {ro['deliverable']} (g_R = {ro['g_R']:.1f}), D = {ro['D']:g}, D_eff = {ro['D_eff']:g}, eps = {ro['eps']:.2e}",
        f"  sampling floor = {ro['sampling_floor']:.3e} | coherent floor = {ro['coherent_floor']:.3e} (best: {ro['best_mode']})",
        "",
        "Stage 1 — Exponent Gate (Eq. 8):",
        f"  g_R({s1['g_R']:.2f}) + g_kappa({s1['g_kappa']:.2f}) + g_G({s1['g_G_effective']:.2f}) = {s1['g_quantum_total']:.2f} vs g_cl = {s1['g_cl']:.2f}",
        f"  margin delta_g = {s1['exponent_margin']:+.3f} -> {s1['status']}",
        "",
        "Stage 2 — Size-Precision & Break-Even Price (Eq. 9):",
        f"  crossover scaling n* ~ eps^(-{s2['precision_exponent_p']:.0f}/delta_g): "
        + (
            f"10^{s2['log10_n_star_scaling']:.2f}"
            if s2["log10_n_star_scaling"] is not None
            else "none (fails Stage 1)"
        ),
        f"  r* = {_fmt_sci(s2['r_star'])} -> {s2['hardware_band']} ({s2['band_summary']})",
    ]
    return "\n".join(lines)


def _load_claim_payload(claim_arg: str) -> Dict[str, Any]:
    """Load claim JSON either from a file path or directly from an inline JSON string."""
    stripped = claim_arg.strip()
    if stripped.startswith("{"):
        return json.loads(stripped)
    if os.path.isfile(claim_arg):
        with open(claim_arg, "r", encoding="utf-8") as fh:
            return json.load(fh)
    # Fallback: try parsing as JSON in case of whitespace or error with clear message
    try:
        return json.loads(stripped)
    except json.JSONDecodeError as exc:
        raise FileNotFoundError(
            f"Claim JSON path not found and not valid inline JSON: {claim_arg!r}"
        ) from exc


def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="quantum-audit",
        description=(
            "Quantum Speedup Reality-Checker (arXiv:2612.18831): "
            "Two-Stage Size-Precision Admissibility Criterion for Quantum Linear Solvers."
        ),
    )
    parser.add_argument(
        "--catalog",
        action="store_true",
        help="Audit and display all 5 preloaded arXiv:2612.18831 paper benchmarks.",
    )
    parser.add_argument(
        "--benchmark",
        type=str,
        default=None,
        help="Audit a single paper benchmark by ID (e.g. ac_power_flow, femoco_76_orbital).",
    )
    parser.add_argument(
        "--claim-json",
        type=str,
        default=None,
        help="Audit a custom quantum linear-solver claim from a JSON file path or inline JSON string.",
    )
    parser.add_argument(
        "--femoco-scaling",
        action="store_true",
        help="Display Nitrogenase FeMoco 76 -> 404 orbital exascale crossover sensitivity.",
    )
    parser.add_argument(
        "--export-html",
        type=str,
        default=None,
        help="Export standalone zero-dependency dark-mode web_calculator.html to the specified path.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        dest="as_json",
        help="Emit strict JSON output instead of human-readable tables.",
    )
    parser.add_argument(
        "--version",
        action="version",
        version=f"%(prog)s {__version__}",
    )
    return parser


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(list(argv) if argv is not None else None)

    has_action = any(
        [
            args.catalog,
            args.benchmark is not None,
            args.claim_json is not None,
            args.femoco_scaling,
            args.export_html is not None,
        ]
    )
    if not has_action:
        args.catalog = True

    outputs: List[str] = []

    if args.export_html is not None:
        out_path = export_web_calculator(args.export_html)
        if args.as_json:
            outputs.append(
                json.dumps(
                    {
                        "exported_html": str(out_path.resolve()),
                        "bytes": out_path.stat().st_size,
                    },
                    indent=2,
                    allow_nan=False,
                )
            )
        else:
            outputs.append(
                f"Exported standalone Web Calculator to {out_path} ({out_path.stat().st_size} bytes)."
            )

    if args.catalog:
        report = run_catalog_audit()
        if args.as_json:
            outputs.append(json.dumps(report, indent=2, allow_nan=False))
        else:
            outputs.append(format_catalog_table(report))

    if args.benchmark is not None:
        spec = get_benchmark(args.benchmark)
        res = spec.audit()
        payload = {
            "name": spec.name,
            "benchmark_id": spec.benchmark_id,
            "paper_verdict": spec.paper_verdict,
            "verdict": res.verdict,
            "verdict_reason": res.verdict_reason,
            "audit": res.to_dict(),
        }
        if args.as_json:
            outputs.append(json.dumps(payload, indent=2, allow_nan=False))
        else:
            outputs.append(format_claim_report(payload))

    if args.femoco_scaling:
        fem = femoco_scaling_sensitivity()
        if args.as_json:
            outputs.append(json.dumps(fem, indent=2, allow_nan=False))
        else:
            lines = [
                f"Nitrogenase FeMoco Scaling Sensitivity ({fem['n_ref']} -> {fem['n_target']} orbitals):",
                f"Reference ({fem['n_ref']} orb): G_tot={fem['G_tot_ref']:.2e}, C_cl={fem['C_cl_ref']:.2e}, "
                f"r*={fem['r_star_ref']:.2e} ({fem['ref_hardware_band']})",
            ]
            for sc in fem["scenarios"]:
                lines.append(
                    f"\n  g_Q = {sc['g_Q']:.1f}  |  exascale crossover requires g_cl > "
                    f"{sc['critical_g_cl_for_exascale']:.2f}"
                )
                for r in sc["rows"]:
                    lines.append(
                        f"    N^{r['g_cl']:.1f}: r*(404) = {r['r_star_404']:.2e}  [{r['hardware_band']}]"
                    )
            outputs.append("\n".join(lines))

    if args.claim_json is not None:
        raw_payload = _load_claim_payload(args.claim_json)
        claim_report = audit_claim_dict(raw_payload)
        if args.as_json:
            outputs.append(json.dumps(claim_report, indent=2, allow_nan=False))
        else:
            outputs.append(format_claim_report(claim_report))

    sys.stdout.write("\n\n".join(outputs) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
