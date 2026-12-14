from __future__ import annotations

import json
import os
import sys
import time
from typing import Any, Dict

# Ensure local sibling imports work cleanly whether executed directly or imported via spec.
_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

import numpy as np

from adaptive_scheduler import benchmark_path_schedulers
from jump_theory import (
    GeneratorMatchingPath,
    LinearGaussianInterpolantPath,
    build_all_families,
    make_ramachandran_grid,
    make_trp_cage_ensemble,
)


def run_demo() -> Dict[str, Any]:
    """Run the Jump-Process KL Profiler & EffectivenessScheduler benchmark suite.

    Returns a strictly JSON-serializable dictionary covering:
      1. Exact KL rate factorization d/dt D_KL(p_t || p_data) == -A(t) * G(t)
         and conservation checks across all 4 generative families on the
         2D Trp-cage Ramachandran ensemble [-pi, pi]^2.
      2. Model-agnostic peak effectiveness windows t_peak and "Not How Much,
         but Where" efficiency comparison (total activity vs mean effectiveness).
      3. EffectivenessScheduler particle ODE/SDE benchmarks (Uniform vs
         Activity-Weighted A(t) vs Effectiveness-Weighted W(t) = A(t)*max(G(t),0))
         at fixed small NFE budgets K = 8, 12, 16 on Rectified Flow & DDPM.
    """
    t0 = time.perf_counter()

    target = make_trp_cage_ensemble()
    prof_grid = make_ramachandran_grid(n=48)
    eval_grid = make_ramachandran_grid(n=36)
    t_grid = np.linspace(0.0, 1.0, 101, dtype=np.float64)

    families = build_all_families(target=target, sigma0=2.0)
    # Include the pure-jump Generator Matching limit to verify TV-bound saturation
    families["generator_matching_pure_jump"] = GeneratorMatchingPath(
        target=target, sigma0=2.0, jump_weight=1.0, jump_schedule="smoothstep"
    )

    profiles = {}
    family_summaries: Dict[str, Dict[str, Any]] = {}
    for key, path in families.items():
        prof = path.profile(prof_grid, t_grid, use_analytic_dt=True)
        profiles[key] = prof
        family_summaries[key] = prof.summary()

    # Benchmark EffectivenessScheduler on actual particle ODE (Euler, Heun) & Reverse SDE
    scheduler_benchmarks: Dict[str, Dict[str, Any]] = {}
    for key in ("rectified_flow", "ddpm_cosine", "ddpm_linear"):
        path = families[key]
        assert isinstance(path, LinearGaussianInterpolantPath)
        scheduler_benchmarks[key] = benchmark_path_schedulers(
            path=path,
            profile=profiles[key],
            eval_grid=eval_grid,
            step_budgets=(8, 12, 16),
            solvers=("euler", "heun", "sde"),
            n_particles=5000,
            seed=42,
            gamma=0.5,
            floor_frac=0.15,
            diffusion_coeff=0.25,
        )

    runtime_s = time.perf_counter() - t0

    # Aggregate headline verification summary
    max_cons_err = max(s["max_conservation_error"] for s in family_summaries.values())
    max_bal_err = max(s["max_activity_balance_error"] for s in family_summaries.values())
    max_exact_factor_err = max(
        s["max_factorization_abs_error"] for s in family_summaries.values()
    )
    max_spline_rel_err = max(
        s["numeric_factorization_rel_error"] for s in family_summaries.values()
    )

    eff_wins_vs_uni = 0
    eff_wins_vs_act = 0
    total_configs = 0
    for bench in scheduler_benchmarks.values():
        for solver_name, solver_data in bench["solvers"].items():
            for k in bench["step_budgets"]:
                entry = solver_data[f"K={k}"]
                total_configs += 1
                if entry["effectiveness"]["kl_divergence"] < entry["uniform"]["kl_divergence"]:
                    eff_wins_vs_uni += 1
                if entry["effectiveness"]["kl_divergence"] < entry["activity"]["kl_divergence"]:
                    eff_wins_vs_act += 1

    return {
        "meta": {
            "paper_id": "arXiv:2612.18355",
            "title": (
                "Not How Much, but Where: A Jump-Process Theory of Probability "
                "Redistribution and Convergence in Generative Models"
            ),
            "domain": "2D Ramachandran dihedral-angle grid [-pi, pi]^2 (Trp-cage ensemble)",
            "profile_grid_shape": list(prof_grid.shape),
            "eval_grid_shape": list(eval_grid.shape),
            "n_time_points": int(t_grid.shape[0]),
            "runtime_s": float(runtime_s),
        },
        "verification": {
            "max_conservation_error_eq20": float(max_cons_err),
            "max_activity_balance_error_eq30": float(max_bal_err),
            "max_exact_factorization_abs_error_eq1": float(max_exact_factor_err),
            "max_noncircular_spline_rel_error": float(max_spline_rel_err),
            "gm_pure_jump_excess_transport_ratio": float(
                family_summaries["generator_matching_pure_jump"]["excess_transport_ratio"]
            ),
            "scheduler_kl_wins_vs_uniform": f"{eff_wins_vs_uni}/{total_configs}",
            "scheduler_kl_wins_vs_activity": f"{eff_wins_vs_act}/{total_configs}",
        },
        "family_profiles": family_summaries,
        "scheduler_benchmarks": scheduler_benchmarks,
    }


def _print_report(result: Dict[str, Any]) -> None:
    meta = result["meta"]
    ver = result["verification"]
    print("=" * 98)
    print(f"Lab 09 — Jump-Process KL Profiler & EffectivenessScheduler ({meta['paper_id']})")
    print(f"Domain: {meta['domain']} | Runtime: {meta['runtime_s']:.2f}s")
    print("=" * 98)

    print("\n1. Exact Jump-Process KL Rate Factorization (d/dt D_KL = -A(t)G(t)) across 4 Families:")
    hdr = (
        f"{'Family':<36s} | {'KL drop':>7s} | {'int A':>6s} | {'R=A/TV':>6s} | "
        f"{'G_bar':>5s} | {'t_peak(W)':>9s} | {'80% Win':>13s} | {'RelErr':>8s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for key in (
        "ddpm_cosine",
        "ddpm_linear",
        "rectified_flow",
        "dtm",
        "generator_matching",
        "generator_matching_pure_jump",
    ):
        s = result["family_profiles"][key]
        w_lo, w_hi = s["effective_window_80"]
        print(
            f"{s['name']:<36s} | {s['kl_drop']:7.3f} | {s['total_activity']:6.3f} | "
            f"{s['excess_transport_ratio']:5.2f}x | {s['mean_effectiveness']:5.2f} | "
            f"{s['t_peak_power']:9.3f} | [{w_lo:4.2f}, {w_hi:4.2f}] | "
            f"{s['numeric_factorization_rel_error']:8.2e}"
        )
    print(
        f"Max conservation err (Eq.20): {ver['max_conservation_error_eq20']:.2e} | "
        f"Max |A+ - A-| (Eq.30): {ver['max_activity_balance_error_eq30']:.2e} | "
        f"Max exact |dKL/dt + AG| (Eq.1): {ver['max_exact_factorization_abs_error_eq1']:.2e}"
    )

    print("\n2. EffectivenessScheduler Benchmark (Uniform vs Activity A(t) vs Effectiveness W(t)):")
    for fam_key, bench in result["scheduler_benchmarks"].items():
        mc_kl = bench["mc_target_floor"]["kl_divergence"]
        mc_l1 = bench["mc_target_floor"]["l1_error"]
        print(f"\n  [{bench['path_name']}] (N={bench['n_particles']}, MC floor KL={mc_kl:.4f}, L1={mc_l1:.4f})")
        for solver in ("euler", "heun", "sde"):
            sdata = bench["solvers"][solver]
            sav = sdata["nfe_savings_vs_uniform_max_k"]
            for k in bench["step_budgets"]:
                e = sdata[f"K={k}"]
                print(
                    f"    {solver:<5s} K={k:2d} | "
                    f"Uni KL={e['uniform']['kl_divergence']:.4f} L1={e['uniform']['l1_error']:.4f} | "
                    f"Act KL={e['activity']['kl_divergence']:.4f} L1={e['activity']['l1_error']:.4f} | "
                    f"Eff KL={e['effectiveness']['kl_divergence']:.4f} L1={e['effectiveness']['l1_error']:.4f} "
                    f"(vs Uni: {e['kl_reduction_vs_uniform_pct']:+5.1f}% KL)"
                )
            print(
                f"      -> NFE savings vs Uniform K={sav['uniform_k']}: "
                f"Eff matches at K={sav['effectiveness_matching_k']} ({sav['nfe_speedup']:.2f}x NFE)"
            )
    print(
        f"\nHeadline Scheduler Win Rate (KL): "
        f"vs Uniform = {ver['scheduler_kl_wins_vs_uniform']}, "
        f"vs Activity = {ver['scheduler_kl_wins_vs_activity']}"
    )


if __name__ == "__main__":
    out = run_demo()
    # Ensure strict JSON serializability
    json.dumps(out)
    _print_report(out)
