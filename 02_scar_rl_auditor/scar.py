from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scar_audit import scar as _impl  # noqa: E402
from scar_audit.scar import *  # noqa: E402, F401, F403


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)
