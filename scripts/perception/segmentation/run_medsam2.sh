#!/usr/bin/env bash
set -euo pipefail

ROOT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
exec "$ROOT_DIR/scripts/perception/segmentation/run_in_medsam2_env.sh" \
  "$ROOT_DIR/scripts/perception/segmentation/run_preannotation_medsam2.py" "$@"
