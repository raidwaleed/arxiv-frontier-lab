from __future__ import annotations

import sys
from pathlib import Path
from typing import Any

_ROOT = str(Path(__file__).resolve().parent)
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from scar_audit import live_auditor as _impl  # noqa: E402
from scar_audit.live_auditor import *  # noqa: E402, F401, F403
from scar_audit.live_auditor import main, scar_audit_entrypoint  # noqa: E402


def __getattr__(name: str) -> Any:
    return getattr(_impl, name)


if __name__ == "__main__":
    raise SystemExit(scar_audit_entrypoint())
