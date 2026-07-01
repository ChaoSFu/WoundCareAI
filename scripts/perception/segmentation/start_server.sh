#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"

cd "$ROOT_DIR"

HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-7861}"
BASE_CONDA_ENV="${BASE_CONDA_ENV:-wound-base}"
SAM2_CONDA_ENV="${SAM2_CONDA_ENV:-wound-sam2-official}"
SAM2_DEVICE="${SAM2_DEVICE:-cuda}"

MANIFEST="${MANIFEST:-data/processed/segmentation/manifest_web.csv}"
PROMPTS_JSON="${PROMPTS_JSON:-data/processed/segmentation/prompts_web.json}"
REFINED_OUTPUT_DIR="${REFINED_OUTPUT_DIR:-data/processed/segmentation/refined_masks_web}"
IMPORT_OUTPUT_DIR="${IMPORT_OUTPUT_DIR:-data/processed/segmentation/imported_images}"
QUANT_DIR="${QUANT_DIR:-data/processed/quantification}"
STORAGE_CONFIG="${STORAGE_CONFIG:-configs/storage.yaml}"

SAM2_CHECKPOINT="${SAM2_CHECKPOINT:-/data/models_home/sam2/checkpoints/sam2.1_hiera_large.pt}"
SAM2_MODEL_CONFIG="${SAM2_MODEL_CONFIG:-/data/code/external/sam2/sam2/configs/sam2.1/sam2.1_hiera_l.yaml}"

SAM2_OUTPUT_DIR="${SAM2_OUTPUT_DIR:-data/processed/segmentation/preannotations/sam2_prompted}"
SAM2_METADATA_DIR="${SAM2_METADATA_DIR:-data/processed/segmentation/preannotations/sam2_prompted_metadata}"
SAM2_RESULTS_JSON="${SAM2_RESULTS_JSON:-data/processed/segmentation/preannotations/sam2_prompted_web_results.json}"

require_file() {
  local label="$1"
  local path="$2"
  if [[ ! -f "$path" ]]; then
    echo "Missing ${label}: ${path}" >&2
    exit 1
  fi
}

require_dir_parent() {
  local path="$1"
  mkdir -p "$(dirname "$path")"
}

require_file "manifest" "$MANIFEST"
require_file "prompts JSON" "$PROMPTS_JSON"
require_file "SAM2 checkpoint" "$SAM2_CHECKPOINT"
require_file "SAM2 model config" "$SAM2_MODEL_CONFIG"
require_file "storage config" "$STORAGE_CONFIG"

mkdir -p "$REFINED_OUTPUT_DIR" "$IMPORT_OUTPUT_DIR" "$QUANT_DIR" "$SAM2_OUTPUT_DIR" "$SAM2_METADATA_DIR"
require_dir_parent "$SAM2_RESULTS_JSON"

export BASE_CONDA_ENV
export SAM2_CONDA_ENV
export SAM2_CHECKPOINT
export SAM2_MODEL_CONFIG
export SAM2_DEVICE
export WOUNDCARE_STORAGE_CONFIG="${WOUNDCARE_STORAGE_CONFIG:-$STORAGE_CONFIG}"

cat <<EOF
Starting WoundCareAI annotation server
  host:              ${HOST}
  port:              ${PORT}
  base env:          ${BASE_CONDA_ENV}
  sam2 env:          ${SAM2_CONDA_ENV}
  sam2 device:       ${SAM2_DEVICE}
  sam2 checkpoint:   ${SAM2_CHECKPOINT}
  sam2 model config: ${SAM2_MODEL_CONFIG}
  manifest:          ${MANIFEST}
  prompts:           ${PROMPTS_JSON}
  storage config:    ${WOUNDCARE_STORAGE_CONFIG}
EOF

exec "${SCRIPT_DIR}/launch_prompt_annotator.sh" \
  --manifest "$MANIFEST" \
  --prompts-json "$PROMPTS_JSON" \
  --refined-output-dir "$REFINED_OUTPUT_DIR" \
  --sam2-conda-env "$SAM2_CONDA_ENV" \
  --sam2-checkpoint "$SAM2_CHECKPOINT" \
  --sam2-model-config "$SAM2_MODEL_CONFIG" \
  --sam2-device "$SAM2_DEVICE" \
  --sam2-output-dir "$SAM2_OUTPUT_DIR" \
  --sam2-metadata-dir "$SAM2_METADATA_DIR" \
  --sam2-results-json "$SAM2_RESULTS_JSON" \
  --import-output-dir "$IMPORT_OUTPUT_DIR" \
  --quant-dir "$QUANT_DIR" \
  --storage-config "$WOUNDCARE_STORAGE_CONFIG" \
  --host "$HOST" \
  --port "$PORT" \
  "$@"
