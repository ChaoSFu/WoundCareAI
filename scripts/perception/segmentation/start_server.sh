#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/../../.." && pwd)"
ACTION="${1:-start}"

if [[ "$ACTION" == "start" || "$ACTION" == "restart" || "$ACTION" == "stop" || "$ACTION" == "status" ]]; then
  shift || true
else
  ACTION="start"
fi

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
MODEL_CONFIG="${MODEL_CONFIG:-configs/model.yaml}"
LLM_BASE_URL="${LLM_BASE_URL:-http://127.0.0.1:8001/v1}"
LLM_MODEL="${LLM_MODEL:-qwen-vl-wound}"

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

port_pids() {
  if command -v lsof >/dev/null 2>&1; then
    lsof -tiTCP:"$PORT" -sTCP:LISTEN 2>/dev/null || true
    return
  fi
  if command -v ss >/dev/null 2>&1; then
    ss -ltnp "sport = :${PORT}" 2>/dev/null \
      | sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p' \
      | sort -u
    return
  fi
  if command -v fuser >/dev/null 2>&1; then
    fuser -n tcp "$PORT" 2>/dev/null || true
  fi
}

stop_server() {
  local pids
  pids="$(port_pids | tr '\n' ' ' | xargs || true)"
  if [[ -z "$pids" ]]; then
    echo "No WoundCareAI server process is listening on port ${PORT}."
    return 0
  fi

  echo "Stopping process(es) listening on port ${PORT}: ${pids}"
  kill $pids 2>/dev/null || true
  sleep 1

  local remaining
  remaining="$(port_pids | tr '\n' ' ' | xargs || true)"
  if [[ -n "$remaining" ]]; then
    echo "Process(es) still running, sending SIGKILL: ${remaining}"
    kill -9 $remaining 2>/dev/null || true
  fi
}

if [[ "$ACTION" == "status" ]]; then
  pids="$(port_pids | tr '\n' ' ' | xargs || true)"
  if [[ -z "$pids" ]]; then
    echo "No process is listening on port ${PORT}."
  else
    echo "Process(es) listening on port ${PORT}: ${pids}"
  fi
  exit 0
fi

if [[ "$ACTION" == "stop" || "$ACTION" == "restart" ]]; then
  stop_server
  if [[ "$ACTION" == "stop" ]]; then
    exit 0
  fi
fi

require_file "manifest" "$MANIFEST"
require_file "prompts JSON" "$PROMPTS_JSON"
require_file "SAM2 checkpoint" "$SAM2_CHECKPOINT"
require_file "SAM2 model config" "$SAM2_MODEL_CONFIG"
require_file "storage config" "$STORAGE_CONFIG"
require_file "model config" "$MODEL_CONFIG"

mkdir -p "$REFINED_OUTPUT_DIR" "$IMPORT_OUTPUT_DIR" "$QUANT_DIR" "$SAM2_OUTPUT_DIR" "$SAM2_METADATA_DIR"
require_dir_parent "$SAM2_RESULTS_JSON"

export BASE_CONDA_ENV
export SAM2_CONDA_ENV
export SAM2_CHECKPOINT
export SAM2_MODEL_CONFIG
export SAM2_DEVICE
export WOUNDCARE_STORAGE_CONFIG="${WOUNDCARE_STORAGE_CONFIG:-$STORAGE_CONFIG}"
export WOUNDCARE_MODEL_CONFIG="${WOUNDCARE_MODEL_CONFIG:-$MODEL_CONFIG}"
export WOUNDCARE_LLM_BASE_URL="${WOUNDCARE_LLM_BASE_URL:-$LLM_BASE_URL}"
export WOUNDCARE_LLM_MODEL="${WOUNDCARE_LLM_MODEL:-$LLM_MODEL}"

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
  model config:      ${WOUNDCARE_MODEL_CONFIG}
  llm base url:      ${WOUNDCARE_LLM_BASE_URL}
  llm model:         ${WOUNDCARE_LLM_MODEL}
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
  --model-config "$WOUNDCARE_MODEL_CONFIG" \
  --host "$HOST" \
  --port "$PORT" \
  "$@"
