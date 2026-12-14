#!/usr/bin/env bash
# ==============================================================================
# PQP2P Formal Verification Runner (arXiv:2612.18453, Section 9 Audit Packet)
#
# Usage:
#   ./verify_proverif.sh                  # Auto-detect local proverif -> Docker -> Python symbolic audit
#   ./verify_proverif.sh --local          # Require local `proverif` binary
#   ./verify_proverif.sh --docker         # Run ProVerif via Docker image (PROVERIF_IMAGE)
#   ./verify_proverif.sh --symbolic-only  # Run companion Python symbolic Dolev-Yao/CRQC auditor only
# ==============================================================================
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PV_FILE="${SCRIPT_DIR}/pqp2p.pv"
PROVERIF_IMAGE="${PROVERIF_IMAGE:-ghcr.io/inria-prosecco/proverif:latest}"
MODE="auto"

for arg in "$@"; do
  case "$arg" in
    --local) MODE="local" ;;
    --docker) MODE="docker" ;;
    --symbolic-only) MODE="symbolic" ;;
    -h|--help)
      sed -n '2,10p' "$0"
      exit 0
      ;;
    *)
      echo "Unknown option: $arg" >&2
      exit 2
      ;;
  esac
done

if [[ ! -f "${PV_FILE}" ]]; then
  echo "ERROR: ProVerif specification not found at ${PV_FILE}" >&2
  exit 1
fi

run_symbolic() {
  echo "[pqp2p-audit] Running Python symbolic Dolev-Yao + CRQC + pqp2p.pv static auditor..."
  python3 -c "
import json, sys
sys.path.insert(0, '${SCRIPT_DIR}')
import security_audit
res = security_audit.run_full_security_audit()
print(json.dumps(res, indent=2))
if not res['all_passed']:
    sys.exit(1)
"
}

run_local_proverif() {
  echo "[pqp2p-audit] Running local ProVerif on ${PV_FILE}..."
  proverif "${PV_FILE}"
}

run_docker_proverif() {
  echo "[pqp2p-audit] Running ProVerif via Docker image ${PROVERIF_IMAGE}..."
  docker run --rm -v "${SCRIPT_DIR}:/work:ro" -w /work "${PROVERIF_IMAGE}" proverif /work/pqp2p.pv
}

case "${MODE}" in
  local)
    command -v proverif >/dev/null 2>&1 || {
      echo "ERROR: 'proverif' not found on PATH. Install via 'opam install proverif' or use --docker." >&2
      exit 1
    }
    run_local_proverif
    run_symbolic
    ;;
  docker)
    command -v docker >/dev/null 2>&1 || {
      echo "ERROR: 'docker' not found on PATH." >&2
      exit 1
    }
    run_docker_proverif
    run_symbolic
    ;;
  symbolic)
    run_symbolic
    ;;
  auto)
    if command -v proverif >/dev/null 2>&1; then
      run_local_proverif
    elif command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
      run_docker_proverif
    else
      echo "[pqp2p-audit] Neither local 'proverif' nor a running Docker daemon was detected."
      echo "[pqp2p-audit] To execute ProVerif directly on a workstation/CI runner:"
      echo "    opam install proverif && proverif \"${PV_FILE}\""
      echo "  or via Docker:"
      echo "    docker run --rm -v \"${SCRIPT_DIR}:/work:ro\" -w /work ${PROVERIF_IMAGE} proverif /work/pqp2p.pv"
      echo ""
    fi
    run_symbolic
    ;;
esac
