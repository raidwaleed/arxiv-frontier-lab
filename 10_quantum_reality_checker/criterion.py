from __future__ import annotations

"""Backward-compatible top-level shim re-exporting ``quantum_audit.criterion``."""

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from quantum_audit.criterion import (  # noqa: E402, F401
    CIRCUIT_NO_QRAM_G_FLOOR,
    DEFAULT_MARGINAL_MARGIN,
    HARDWARE_BANDS,
    R_IDEAL,
    R_TIME,
    R_WORK,
    VALID_CLAIMED_SPEEDUPS,
    VALID_DATA_LOADING,
    VALID_DELIVERABLES,
    VALID_READOUT_MODES,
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
