from __future__ import annotations

"""Backward-compatible top-level shim re-exporting ``quantum_audit.cli``."""

import os
import sys

_THIS_DIR = os.path.dirname(os.path.abspath(__file__))
if _THIS_DIR not in sys.path:
    sys.path.insert(0, _THIS_DIR)

from quantum_audit.cli import (  # noqa: E402, F401
    __version__,
    build_arg_parser,
    format_catalog_table,
    format_claim_report,
    main,
)

if __name__ == "__main__":
    raise SystemExit(main())
