from __future__ import annotations

"""quantum_audit: Two-Stage Size-Precision Admissibility Criterion (arXiv:2612.18831)."""

from .benchmarks import (
    BENCHMARK_CATALOG,
    BenchmarkSpec,
    audit_claim_dict,
    audit_custom_claim,
    audit_elastic_waves_functional_counterfactual,
    femoco_scaling_sensitivity,
    get_benchmark,
    get_benchmark_catalog,
    run_catalog_audit,
)
from .criterion import (
    CIRCUIT_NO_QRAM_G_FLOOR,
    DEFAULT_MARGINAL_MARGIN,
    HARDWARE_BANDS,
    R_IDEAL,
    R_TIME,
    R_WORK,
    AdmissibilityResult,
    ReadoutBounds,
    Stage1Result,
    Stage2Result,
    classify_break_even_price,
    compute_readout_bounds,
    deliverable_readout_exponent,
    effective_gate_exponent,
    evaluate_admissibility,
    evaluate_stage1,
    evaluate_stage2,
    required_classical_exponent_for_band,
)
from .html_calculator import (
    build_calculator_payload,
    export_web_calculator,
    render_web_calculator_html,
)

__version__ = "0.1.0"

__all__ = [
    "__version__",
    "R_IDEAL",
    "R_WORK",
    "R_TIME",
    "HARDWARE_BANDS",
    "DEFAULT_MARGINAL_MARGIN",
    "CIRCUIT_NO_QRAM_G_FLOOR",
    "ReadoutBounds",
    "Stage1Result",
    "Stage2Result",
    "AdmissibilityResult",
    "deliverable_readout_exponent",
    "effective_gate_exponent",
    "compute_readout_bounds",
    "evaluate_stage1",
    "classify_break_even_price",
    "evaluate_stage2",
    "evaluate_admissibility",
    "required_classical_exponent_for_band",
    "BenchmarkSpec",
    "BENCHMARK_CATALOG",
    "get_benchmark_catalog",
    "get_benchmark",
    "audit_elastic_waves_functional_counterfactual",
    "femoco_scaling_sensitivity",
    "run_catalog_audit",
    "audit_custom_claim",
    "audit_claim_dict",
    "build_calculator_payload",
    "render_web_calculator_html",
    "export_web_calculator",
]
