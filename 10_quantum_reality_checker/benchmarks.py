from __future__ import annotations

"""Backward-compatible top-level shim re-exporting ``quantum_audit.benchmarks``."""

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from quantum_audit.benchmarks import (  # noqa: E402, F401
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
