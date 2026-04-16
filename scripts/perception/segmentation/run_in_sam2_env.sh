#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON_BIN="${SAM2_PYTHON_BIN:-$ROOT_DIR/.venvs/sam2/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "SAM2 environment python not found: $PYTHON_BIN" >&2
  echo "Set SAM2_PYTHON_BIN or create .venvs/sam2 first." >&2
  exit 1
fi

cd "$ROOT_DIR"
exec "$PYTHON_BIN" "$@"
