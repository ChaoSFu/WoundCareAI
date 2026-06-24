#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
CONDA_EXE_BIN="${CONDA_EXE:-$(command -v conda || true)}"
CONDA_ENV_NAME="${MEDSAM2_CONDA_ENV:-wound-medsam2}"
PYTHON_BIN="${MEDSAM2_PYTHON_BIN:-}"

cd "$ROOT_DIR"

if [[ -n "${VIRTUAL_ENV:-}" ]]; then
  VENV_BIN_PATH="${VIRTUAL_ENV%/}/bin"
  PATH=":${PATH}:"
  PATH="${PATH//:${VENV_BIN_PATH}:/:}"
  PATH="${PATH#:}"
  PATH="${PATH%:}"
  unset VIRTUAL_ENV
fi
unset PYTHONPATH
unset PYTHONHOME

if [[ -n "$PYTHON_BIN" ]]; then
  if [[ ! -x "$PYTHON_BIN" ]]; then
    echo "MedSAM2 environment python not found: $PYTHON_BIN" >&2
    exit 1
  fi
  exec "$PYTHON_BIN" "$@"
fi

if [[ -z "$CONDA_EXE_BIN" ]]; then
  echo "conda command not found. Please load conda first or set MEDSAM2_PYTHON_BIN." >&2
  exit 1
fi

exec "$CONDA_EXE_BIN" run --no-capture-output -n "$CONDA_ENV_NAME" python "$@"
