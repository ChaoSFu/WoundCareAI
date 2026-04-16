#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CONDA_EXE_BIN="${CONDA_EXE:-$(command -v conda || true)}"
CONDA_ENV_NAME="${BASE_CONDA_ENV:-wound-base}"
PYTHON_BIN="${BASE_PYTHON_BIN:-}"

cd "$ROOT_DIR"

if [[ -n "$PYTHON_BIN" ]]; then
  if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "Base environment python not found: $PYTHON_BIN" >&2
    exit 1
  fi
  exec "$PYTHON_BIN" "$@"
fi

if [[ -z "$CONDA_EXE_BIN" ]]; then
  echo "conda command not found. Please load conda first or set BASE_PYTHON_BIN." >&2
  exit 1
fi

exec "$CONDA_EXE_BIN" run --no-capture-output -n "$CONDA_ENV_NAME" python "$@"
