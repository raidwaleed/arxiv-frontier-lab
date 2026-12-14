from __future__ import annotations

"""Backward-compatible top-level shim re-exporting ``bol_opt.benchmark``."""

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from bol_opt.benchmark import (  # noqa: E402, F401
    batch_pairwise_distance,
    evaluate_optimizer,
    make_high_d_multimodal_problem,
    make_misspecified_nonstationary_problem,
    run_all_benchmarks,
    run_scenario_a,
    run_scenario_b,
)
