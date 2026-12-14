from __future__ import annotations

"""Audit Catalog of all 5 benchmarks from arXiv:2612.18831 plus custom claim auditor.

Preloaded Benchmarks:
1. ``ac_power_flow``: AC Power Flow (up to 9,241 buses, Carleman lift) -> ``FAIL_ASYMPTOTIC``
2. ``elastic_waves_1d``: 1D Elastic Waves (claimed exponential speedup) -> ``FAIL``
3. ``coupled_oscillators``: Coupled Classical Oscillators -> ``PASS``
4. ``poisson_3d_functional``: 3D Poisson Functional (linear elements, closed-form source) -> ``PASS``
5. ``femoco_76_orbital``: Nitrogenase FeMoco (76-orbital, 9.99e8 Toffolis -> r* ~ 1e10) -> ``PRICE_DECIDED``
   plus ``femoco_scaling_sensitivity()`` for the 76 -> 404 orbital exascale crossover (> N^7 to N^8).
"""

import math
from dataclasses import asdict, dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .criterion import (
    DEFAULT_MARGINAL_MARGIN,
    R_IDEAL,
    R_TIME,
    R_WORK,
    AdmissibilityResult,
    classify_break_even_price,
    evaluate_admissibility,
    required_classical_exponent_for_band,
)


@dataclass(frozen=True)
class BenchmarkSpec:
    """Input specification for one benchmark in the arXiv:2612.18831 audit catalog."""

    benchmark_id: str
    name: str
    short_label: str
    domain: str
    paper_verdict: str
    summary: str
    problem_size_n: float
    size_unit: str
    g_cl: float
    g_kappa: float
    g_G: float
    deliverable: str
    data_loading: str
    claimed_speedup: str
    readout_mode: str
    D: float
    D_eff: float
    p_succ: float
    f: float
    eps: float
    C_cl: float
    G_tot: float
    notes: str

    def to_dict(self) -> Dict[str, Any]:
        return asdict(self)

    def audit(self) -> AdmissibilityResult:
        """Evaluate this benchmark through the exact Two-Stage Criterion."""
        return evaluate_admissibility(
            g_cl=self.g_cl,
            g_kappa=self.g_kappa,
            g_G=self.g_G,
            deliverable=self.deliverable,
            D=self.D,
            D_eff=self.D_eff,
            p_succ=self.p_succ,
            f=self.f,
            eps=self.eps,
            C_cl=self.C_cl,
            G_tot=self.G_tot,
            data_loading=self.data_loading,
            readout_mode=self.readout_mode,
            claimed_speedup=self.claimed_speedup,
        )


# ---------------------------------------------------------------------------
# Preloaded Audit Catalog: All 5 Paper Benchmarks (arXiv:2612.18831)
# ---------------------------------------------------------------------------
BENCHMARK_CATALOG: Tuple[BenchmarkSpec, ...] = (
    BenchmarkSpec(
        benchmark_id="ac_power_flow",
        name="AC Power Flow (9,241 Buses, Carleman Lift)",
        short_label="AC Power Flow",
        domain="Power Systems / Nonlinear PDE-Algebraic",
        paper_verdict="FAIL_ASYMPTOTIC",
        summary=(
            "Nonlinear AC power flow up to 9,241 buses via Carleman linearization. "
            "Requires full bus voltage/angle readout (g_R=1.0), non-QRAM admittance "
            "data loading (g_G>=0.5), and Carleman-lifted conditioning (g_kappa=0.5), "
            "yielding g_Q=2.0 >= g_cl=1.1 against near-linear classical sparse Newton-Raphson."
        ),
        problem_size_n=9241.0,
        size_unit="buses",
        g_cl=1.1,
        g_kappa=0.5,
        g_G=0.5,
        deliverable="full_vector",
        data_loading="circuit_no_qram",
        claimed_speedup="polynomial",
        readout_mode="coherent",
        D=9241.0,
        D_eff=9241.0,
        p_succ=0.1,
        f=0.5,
        eps=1e-4,
        C_cl=5.0e7,
        G_tot=2.5e13,
        notes=(
            "Carleman truncation increases dimension while planar grid sparsity allows "
            "classical sparse Newton-Raphson in ~O(N^1.1). Full-vector readout alone "
            "exhausts almost the entire classical exponent budget."
        ),
    ),
    BenchmarkSpec(
        benchmark_id="elastic_waves_1d",
        name="1D Elastic Waves (Claimed Exponential Speedup)",
        short_label="1D Elastic Waves",
        domain="Elastodynamics / Wave Propagation",
        paper_verdict="FAIL",
        summary=(
            "Disproves claimed exponential speedup for 1D elastic wave simulation: "
            "1D wave/CFL conditioning imposes g_kappa=1.0 (at most polynomial even for "
            "a scalar functional on a uniform grid), and wavefield readout (g_R=1.0) "
            "+ heterogeneous loading (g_G>=0.5) violate Eq. (8) against O(N^2) 1D FDTD."
        ),
        problem_size_n=1.0e4,
        size_unit="grid points",
        g_cl=2.0,
        g_kappa=1.0,
        g_G=0.5,
        deliverable="full_vector",
        data_loading="circuit_no_qram",
        claimed_speedup="exponential",
        readout_mode="coherent",
        D=1.0e4,
        D_eff=1.0e4,
        p_succ=0.2,
        f=0.5,
        eps=1e-3,
        C_cl=1.0e9,
        G_tot=5.0e12,
        notes=(
            "Exponential speedup requires g_Q = 0; even stripping full-vector readout "
            "and heterogeneous loading leaves g_kappa = 1.0 > 0 (at most quadratic "
            "polynomial speedup, which still fails Stage 2 work-band break-even)."
        ),
    ),
    BenchmarkSpec(
        benchmark_id="coupled_oscillators",
        name="Coupled Classical Oscillators",
        short_label="Coupled Oscillators",
        domain="Classical Mechanics / Sparse Hamiltonian Dynamics",
        paper_verdict="PASS",
        summary=(
            "Sparse network of N=2^65 coupled harmonic oscillators with arithmetic "
            "coupling oracle (g_G=0.0), polylogarithmic evolution time (g_kappa=0.0), "
            "and scalar kinetic-energy functional deliverable (g_R=0.0). Passes both "
            "Stage 1 (delta_g=1.0) and Stage 2 exascale break-even (r* > r_time)."
        ),
        problem_size_n=float(2 ** 65),
        size_unit="oscillators",
        g_cl=1.0,
        g_kappa=0.0,
        g_G=0.0,
        deliverable="functional",
        data_loading="arithmetic_stencil",
        claimed_speedup="exponential",
        readout_mode="coherent",
        D=1.0,
        D_eff=1.0,
        p_succ=0.5,
        f=0.5,
        eps=1e-3,
        C_cl=3.69e23,
        G_tot=1.0e9,
        notes=(
            "Archetypal admissible benchmark: closed-form sparse coupling avoids QRAM "
            "data loading and scalar energy readout keeps g_R = 0."
        ),
    ),
    BenchmarkSpec(
        benchmark_id="poisson_3d_functional",
        name="3D Poisson Functional (Linear Elements, Closed-Form Source)",
        short_label="3D Poisson Functional",
        domain="Elliptic PDE / Finite Elements",
        paper_verdict="PASS",
        summary=(
            "3D Poisson equation discretized with linear finite elements and closed-form "
            "analytic source (g_G=0.0) targeting a scalar flux/energy functional (g_R=0.0). "
            "With hierarchical/BPX preconditioning (g_kappa=0.0; even unpreconditioned "
            "3D kappa~N^(2/3) passes Stage 1 with delta_g=1/3), 3D mesh scaling N~eps^(-3/2) "
            "clears n*~eps^(-1) and reaches exascale break-even at ~73 logical qubits."
        ),
        problem_size_n=1.0e22,
        size_unit="3D FEM DoFs",
        g_cl=1.0,
        g_kappa=0.0,
        g_G=0.0,
        deliverable="functional",
        data_loading="arithmetic_stencil",
        claimed_speedup="polynomial",
        readout_mode="coherent",
        D=1.0,
        D_eff=1.0,
        p_succ=0.5,
        f=0.5,
        eps=1e-4,
        C_cl=5.0e23,
        G_tot=5.0e9,
        notes=(
            "Contrast across dimensions for linear elements: 3D satisfies both "
            "g_kappa < g_cl (even unpreconditioned 2/3 < 1) and N(eps)~eps^(-3/2) >> "
            "n*(eps)~eps^(-1) under preconditioned coherent readout."
        ),
    ),
    BenchmarkSpec(
        benchmark_id="femoco_76_orbital",
        name="Nitrogenase FeMoco (76-Orbital Active Space)",
        short_label="Nitrogenase FeMoco (76)",
        domain="Quantum Chemistry / Electronic Structure",
        paper_verdict="PRICE_DECIDED",
        summary=(
            "76-orbital FeMoco ground-state energy functional requiring 9.99e8 logical "
            "Toffolis at chemical accuracy (eps=1.6e-3 Ha). Against C_cl~1e19 ops, "
            "break-even price r* ~ 1.0e10 sits strictly between r_work (1.4e8) and "
            "r_time (3.4e13) — price-decided. Scaling to 404 orbitals requires classical "
            "cost > N^7 to N^8 to cross exascale wall-clock r_time."
        ),
        problem_size_n=76.0,
        size_unit="spatial orbitals",
        g_cl=7.0,
        g_kappa=1.5,
        g_G=1.0,
        deliverable="functional",
        data_loading="custom",
        claimed_speedup="polynomial",
        readout_mode="coherent",
        D=1.0,
        D_eff=1.0,
        p_succ=0.5,
        f=0.8,
        eps=1.6e-3,
        C_cl=1.0e19,
        G_tot=9.99e8,
        notes=(
            "THC block-encoding scales as g_Q ~ 2.5 (g_kappa=1.5, g_G=1.0) to 3.0. "
            "Passes Stage 1 decisively against O(N^7) CCSD(T), but Stage 2 sits in the "
            "hardware price-decided window [1.4e8, 3.4e13)."
        ),
    ),
)

_BENCHMARK_INDEX: Dict[str, BenchmarkSpec] = {
    b.benchmark_id: b for b in BENCHMARK_CATALOG
}


def get_benchmark_catalog() -> List[BenchmarkSpec]:
    """Return the ordered list of all 5 paper benchmarks."""
    return list(BENCHMARK_CATALOG)


def get_benchmark(benchmark_id: str) -> BenchmarkSpec:
    """Look up a benchmark specification by ID (case-insensitive)."""
    key = benchmark_id.strip().lower()
    if key not in _BENCHMARK_INDEX:
        available = ", ".join(sorted(_BENCHMARK_INDEX.keys()))
        raise KeyError(f"Unknown benchmark {benchmark_id!r}; available: {available}.")
    return _BENCHMARK_INDEX[key]


def audit_elastic_waves_functional_counterfactual() -> Dict[str, Any]:
    """Audit the idealized functional/uniform counterfactual for 1D Elastic Waves.

    Even if full-vector readout (g_R=1 -> 0) and heterogeneous loading (g_G=0.5 -> 0)
    are removed, 1D wave propagation conditioning g_kappa=1.0 still disproves the
    claimed exponential speedup (at most quadratic polynomial vs O(N^2) FDTD) and
    fails Stage 2 work-band break-even at practical sizes.
    """
    res = evaluate_admissibility(
        g_cl=2.0,
        g_kappa=1.0,
        g_G=0.0,
        deliverable="functional",
        D=1.0,
        D_eff=1.0,
        p_succ=0.5,
        f=0.5,
        eps=1e-3,
        C_cl=1.0e9,
        G_tot=1.0e7,
        data_loading="arithmetic_stencil",
        readout_mode="coherent",
        claimed_speedup="exponential",
    )
    return {
        "scenario": "1D Elastic Waves — Idealized Functional + Uniform Stencil Counterfactual",
        "verdict": res.verdict,
        "exponential_claim_valid": res.stage1.exponential_claim_valid,
        "stage1_status": res.stage1.status,
        "exponent_margin": res.stage1.exponent_margin,
        "r_star": res.stage2.r_star,
        "hardware_band": res.stage2.hardware_band,
        "verdict_reason": res.verdict_reason,
    }


def femoco_scaling_sensitivity(
    n_ref: int = 76,
    n_target: int = 404,
    G_tot_ref: float = 9.99e8,
    C_cl_ref: float = 1.0e19,
    quantum_exponents: Sequence[float] = (2.5, 3.0),
    classical_exponents: Sequence[float] = (5.0, 6.0, 7.0, 7.5, 8.0, 9.0),
) -> Dict[str, Any]:
    """Evaluate Nitrogenase FeMoco 76 -> 404 orbital scaling sensitivity.

    Anchors at the 76-orbital reference (9.99e8 Toffolis, C_cl ~ 1e19 ops,
    r* ~ 1.001e10 price-decided between r_work=1.4e8 and r_time=3.4e13), then
    scales to 404 orbitals under ``r*(N) = r*(76) * (N / 76)^(g_cl - g_Q)`` to
    show that reaching exascale wall-clock advantage (r* >= 3.4e13) requires
    classical scaling ``g_cl > 7`` to ``8`` (specifically ~7.37 at g_Q=2.5 and
    ~7.87 at g_Q=3.0).
    """
    if n_ref <= 0 or n_target <= n_ref:
        raise ValueError(f"Expected 0 < n_ref < n_target, got {n_ref}, {n_target}.")
    if G_tot_ref <= 0.0 or C_cl_ref <= 0.0:
        raise ValueError("G_tot_ref and C_cl_ref must be positive.")

    scale_ratio = float(n_target) / float(n_ref)
    r_star_ref = float(C_cl_ref) / float(G_tot_ref)
    ref_band, ref_band_summary = classify_break_even_price(r_star_ref)

    critical_classical_exponents: Dict[str, float] = {}
    scenarios: List[Dict[str, Any]] = []

    for g_q in quantum_exponents:
        g_q_f = float(g_q)
        g_cl_crit_exascale = required_classical_exponent_for_band(
            n_ref=float(n_ref),
            n_target=float(n_target),
            r_star_ref=r_star_ref,
            g_quantum=g_q_f,
            target_band=R_TIME,
        )
        critical_classical_exponents[f"g_Q={g_q_f:.1f}"] = g_cl_crit_exascale

        rows: List[Dict[str, Any]] = []
        for g_cl in classical_exponents:
            g_cl_f = float(g_cl)
            G_tot_t = float(G_tot_ref) * (scale_ratio ** g_q_f)
            C_cl_t = float(C_cl_ref) * (scale_ratio ** g_cl_f)
            r_star_t = C_cl_t / G_tot_t
            band_t, _ = classify_break_even_price(r_star_t)
            rows.append(
                {
                    "g_cl": g_cl_f,
                    "g_Q": g_q_f,
                    "delta_g": g_cl_f - g_q_f,
                    "C_cl_404": C_cl_t,
                    "G_tot_404": G_tot_t,
                    "r_star_404": r_star_t,
                    "log10_r_star_404": math.log10(r_star_t),
                    "hardware_band": band_t,
                    "clears_exascale": r_star_t >= R_TIME,
                }
            )
        scenarios.append(
            {
                "g_Q": g_q_f,
                "critical_g_cl_for_exascale": g_cl_crit_exascale,
                "rows": rows,
            }
        )

    crit_values = list(critical_classical_exponents.values())
    return {
        "n_ref": int(n_ref),
        "n_target": int(n_target),
        "orbital_ratio": scale_ratio,
        "G_tot_ref": float(G_tot_ref),
        "C_cl_ref": float(C_cl_ref),
        "r_star_ref": r_star_ref,
        "log10_r_star_ref": math.log10(r_star_ref),
        "ref_hardware_band": ref_band,
        "ref_band_summary": ref_band_summary,
        "r_work": R_WORK,
        "r_time": R_TIME,
        "r_ideal": R_IDEAL,
        "critical_classical_exponents": critical_classical_exponents,
        "exascale_required_g_cl_range": [min(crit_values), max(crit_values)],
        "scenarios": scenarios,
    }


def run_catalog_audit() -> Dict[str, Any]:
    """Run the Two-Stage Admissibility audit across all 5 preloaded paper benchmarks."""
    entries: List[Dict[str, Any]] = []
    verdict_counts: Dict[str, int] = {}
    all_match_paper = True

    for spec in BENCHMARK_CATALOG:
        result = spec.audit()
        matches = result.verdict == spec.paper_verdict
        if not matches:
            all_match_paper = False
        verdict_counts[result.verdict] = verdict_counts.get(result.verdict, 0) + 1
        entries.append(
            {
                "benchmark_id": spec.benchmark_id,
                "name": spec.name,
                "short_label": spec.short_label,
                "domain": spec.domain,
                "paper_verdict": spec.paper_verdict,
                "computed_verdict": result.verdict,
                "matches_paper_verdict": matches,
                "spec": spec.to_dict(),
                "audit": result.to_dict(),
            }
        )

    return {
        "paper": "arXiv:2612.18831",
        "title": "A Size-precision Admissibility Criterion for Quantum Advantage in Quantum Linear Solvers",
        "benchmark_count": len(entries),
        "all_match_paper_verdicts": all_match_paper,
        "verdict_counts": verdict_counts,
        "benchmarks": entries,
        "elastic_waves_counterfactual": audit_elastic_waves_functional_counterfactual(),
        "femoco_404_scaling": femoco_scaling_sensitivity(),
    }


def audit_custom_claim(
    g_cl: float,
    g_kappa: float,
    g_G: float,
    deliverable: str = "functional",
    D: float = 1.0,
    D_eff: float = 1.0,
    p_succ: float = 1.0,
    f: float = 1.0,
    eps: float = 1e-3,
    C_cl: Optional[float] = None,
    G_tot: Optional[float] = None,
    *,
    name: str = "Custom Quantum Linear-Solver Claim",
    data_loading: str = "custom",
    readout_mode: str = "auto",
    claimed_speedup: str = "polynomial",
    precision_exponent_p: Optional[float] = None,
    marginal_margin: float = DEFAULT_MARGINAL_MARGIN,
) -> Dict[str, Any]:
    """Audit any custom quantum linear-solver paper claim and return a JSON-ready report.

    Directly accepts the standard parameter tuple
    ``(g_cl, g_kappa, g_G, deliverable, D, D_eff, p_succ, f, eps, C_cl, G_tot)``
    plus optional metadata and data-loading / speedup assumptions.
    """
    result = evaluate_admissibility(
        g_cl=g_cl,
        g_kappa=g_kappa,
        g_G=g_G,
        deliverable=deliverable,
        D=D,
        D_eff=D_eff,
        p_succ=p_succ,
        f=f,
        eps=eps,
        C_cl=C_cl,
        G_tot=G_tot,
        data_loading=data_loading,
        readout_mode=readout_mode,
        claimed_speedup=claimed_speedup,
        precision_exponent_p=precision_exponent_p,
        marginal_margin=marginal_margin,
    )
    return {
        "name": name,
        "verdict": result.verdict,
        "verdict_reason": result.verdict_reason,
        "inputs": {
            "g_cl": float(g_cl),
            "g_kappa": float(g_kappa),
            "g_G": float(g_G),
            "deliverable": deliverable,
            "data_loading": data_loading,
            "claimed_speedup": claimed_speedup,
            "readout_mode": readout_mode,
            "D": float(D),
            "D_eff": float(D_eff),
            "p_succ": float(p_succ),
            "f": float(f),
            "eps": float(eps),
            "C_cl": float(C_cl) if C_cl is not None else None,
            "G_tot": float(G_tot) if G_tot is not None else None,
        },
        "audit": result.to_dict(),
    }


def audit_claim_dict(payload: Dict[str, Any]) -> Dict[str, Any]:
    """Audit a custom claim loaded from a JSON object (used by the CLI)."""
    if not isinstance(payload, dict):
        raise ValueError("Claim JSON payload must be a JSON object (dict).")
    required = ("g_cl", "g_kappa", "g_G")
    missing = [k for k in required if k not in payload]
    if missing:
        raise ValueError(f"Claim JSON missing required key(s): {', '.join(missing)}.")

    deliverable = str(payload.get("deliverable", "functional"))
    default_d = 1.0 if deliverable.strip().lower() == "functional" else 1000.0
    D_val = float(payload.get("D", default_d))
    D_eff_val = float(payload.get("D_eff", D_val))

    return audit_custom_claim(
        g_cl=float(payload["g_cl"]),
        g_kappa=float(payload["g_kappa"]),
        g_G=float(payload["g_G"]),
        deliverable=deliverable,
        D=D_val,
        D_eff=D_eff_val,
        p_succ=float(payload.get("p_succ", 1.0)),
        f=float(payload.get("f", 1.0)),
        eps=float(payload.get("eps", 1e-3)),
        C_cl=float(payload["C_cl"]) if payload.get("C_cl") is not None else None,
        G_tot=float(payload["G_tot"]) if payload.get("G_tot") is not None else None,
        name=str(payload.get("name", "Custom Quantum Linear-Solver Claim")),
        data_loading=str(payload.get("data_loading", "custom")),
        readout_mode=str(payload.get("readout_mode", "auto")),
        claimed_speedup=str(payload.get("claimed_speedup", "polynomial")),
        precision_exponent_p=(
            float(payload["precision_exponent_p"])
            if payload.get("precision_exponent_p") is not None
            else None
        ),
        marginal_margin=float(payload.get("marginal_margin", DEFAULT_MARGINAL_MARGIN)),
    )
