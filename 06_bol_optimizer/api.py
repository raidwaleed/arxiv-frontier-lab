from __future__ import annotations

"""Backward-compatible top-level shim re-exporting ``bol_opt.api``."""

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from bol_opt.api import BOLOptimizer, BatchRecommendation  # noqa: E402, F401
