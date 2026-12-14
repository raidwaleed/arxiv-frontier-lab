from __future__ import annotations

"""Backward-compatible top-level shim re-exporting ``bol_opt.cli``."""

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from bol_opt.cli import (  # noqa: E402, F401
    build_arg_parser,
    format_recommendation_csv,
    format_recommendation_json,
    load_candidates,
    load_observations,
    main,
)

if __name__ == "__main__":
    raise SystemExit(main())
