#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

"${ROOT_DIR}/scripts/perception/segmentation/run_in_base_env.sh" \
  "${ROOT_DIR}/scripts/perception/segmentation/launch_prompt_annotator.py" "$@"
