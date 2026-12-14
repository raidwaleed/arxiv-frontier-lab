from __future__ import annotations

import json
import os
import sys
from typing import Any, Dict

# Ensure sibling modules resolve cleanly regardless of caller's working directory
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from benchmark import run_all_benchmarks


def _format_scenario_table(scen: Dict[str, Any]) -> str:
    cfg = scen["config"]
    lines = [
        f"=== {scen['scenario']} ===",
        (
            f"Pool N={cfg['N']}, d={cfg['d']}, q={cfg['q']}, "
            f"rounds={cfg['n_rounds']} (init={cfg['n_init']}), "
            f"f*={cfg['f_star']:.3f} | Map: {cfg['feature_map']}"
        ),
        f"{'Method':<26} {'Regret':>9} {'Best f':>9} {'Div(L2)':>9} {'Time(ms)':>10} {'Speedup':>9}",
        "-" * 78,
    ]
    for name, m in scen["methods"].items():
        time_ms = m["wall_time_s"] * 1000.0
        extra = ""
        if "mean_eps_hat" in m and name.startswith("BOL-AdaptDiv"):
            extra = (
                f"  [c_t={m['mean_c_t']:.2f}, eps={m['mean_eps_hat']:.2f}, "
                f"ang={m['mean_hyp_angle_deg']:.1f}deg]"
            )
        elif "mean_eps_hat" in m:
            extra = f"  [c_t={m['mean_c_t']:.2f}, eps={m['mean_eps_hat']:.2f}]"
        elif "mean_hyp_angle_deg" in m and name.startswith("BOL-Div"):
            extra = f"  [ang={m['mean_hyp_angle_deg']:.1f}deg, cos={m['mean_hyp_cosine']:.3f}]"
        elif "mean_hyp_angle_deg" in m and name.startswith("Vanilla BOL"):
            extra = f"  [ang={m['mean_hyp_angle_deg']:.1f}deg, cos={m['mean_hyp_cosine']:.3f}]"
        lines.append(
            f"{name:<26} {m['final_regret']:>9.4f} {m['best_value']:>9.4f} "
            f"{m['mean_batch_diversity']:>9.3f} {time_ms:>10.2f} {m['speedup_vs_gp']:>8.1f}x{extra}"
        )
    return "\n".join(lines)


def run_demo(verbose: bool = True) -> Dict[str, Any]:
    """Run the BOL benchmark suite and return JSON-serializable summary metrics."""
    report = run_all_benchmarks()

    # Extract concise headline metrics for downstream dashboards
    a_methods = report["scenario_a"]["methods"]
    b_methods = report["scenario_b"]["methods"]

    headline = {
        "scenario_a_gp_regret": float(a_methods["GP-BO (Kriging Believer)"]["final_regret"]),
        "scenario_a_vanilla_bol_regret": float(a_methods["Vanilla BOL (c=0.5)"]["final_regret"]),
        "scenario_a_bol_adapt_regret": float(a_methods["BOL-Adapt"]["final_regret"]),
        "scenario_a_bol_div_regret": float(a_methods["BOL-Div"]["final_regret"]),
        "scenario_a_bol_adapt_div_regret": float(a_methods["BOL-AdaptDiv"]["final_regret"]),
        "scenario_a_bol_div_speedup_vs_gp": float(a_methods["BOL-Div"]["speedup_vs_gp"]),
        "scenario_a_bol_adapt_div_speedup_vs_gp": float(a_methods["BOL-AdaptDiv"]["speedup_vs_gp"]),
        "scenario_a_bol_div_diversity": float(a_methods["BOL-Div"]["mean_batch_diversity"]),
        "scenario_a_bol_adapt_div_diversity": float(a_methods["BOL-AdaptDiv"]["mean_batch_diversity"]),
        "scenario_a_vanilla_bol_diversity": float(a_methods["Vanilla BOL (c=0.5)"]["mean_batch_diversity"]),
        "scenario_b_vanilla_bol_regret": float(b_methods["Vanilla BOL (c=0.1)"]["final_regret"]),
        "scenario_b_bol_adapt_regret": float(b_methods["BOL-Adapt"]["final_regret"]),
        "scenario_b_bol_div_regret": float(b_methods["BOL-Div"]["final_regret"]),
        "scenario_b_bol_adapt_div_regret": float(b_methods["BOL-AdaptDiv"]["final_regret"]),
        "scenario_b_bol_adapt_mean_c_t": float(b_methods["BOL-Adapt"]["mean_c_t"]),
        "scenario_b_bol_adapt_mean_eps_hat": float(b_methods["BOL-Adapt"]["mean_eps_hat"]),
        "scenario_b_bol_adapt_speedup_vs_gp": float(b_methods["BOL-Adapt"]["speedup_vs_gp"]),
        "scenario_b_bol_adapt_div_speedup_vs_gp": float(b_methods["BOL-AdaptDiv"]["speedup_vs_gp"]),
        "total_wall_time_s": float(report["total_wall_time_s"]),
    }
    report["headline"] = headline

    if verbose:
        print(f"Lab 06 — {report['title']} ({report['paper']})")
        print()
        print(_format_scenario_table(report["scenario_a"]))
        print()
        print(_format_scenario_table(report["scenario_b"]))
        print()
        print(f"Total benchmark wall time: {report['total_wall_time_s']:.3f}s")

    # Verify JSON-serializability before returning
    json.dumps(report)
    return report


if __name__ == "__main__":
    run_demo(verbose=True)
