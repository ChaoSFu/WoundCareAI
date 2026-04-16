#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON_BIN="${MEDSAM2_PYTHON_BIN:-$ROOT_DIR/.venvs/medsam2/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "MedSAM2 environment python not found: $PYTHON_BIN" >&2
  echo "Set MEDSAM2_PYTHON_BIN or create .venvs/medsam2 first." >&2
  exit 1
fi

cd "$ROOT_DIR"
exec "$PYTHON_BIN" "$@"
