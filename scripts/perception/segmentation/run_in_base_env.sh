#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
PYTHON_BIN="${BASE_PYTHON_BIN:-$ROOT_DIR/.venvs/base/bin/python}"

if [[ ! -x "$PYTHON_BIN" ]]; then
  echo "Base environment python not found: $PYTHON_BIN" >&2
  echo "Set BASE_PYTHON_BIN or create .venvs/base first." >&2
  exit 1
fi

cd "$ROOT_DIR"
exec "$PYTHON_BIN" "$@"
