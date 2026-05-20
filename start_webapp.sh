#!/usr/bin/env bash
# Quick-start script for the WoundCareAI annotation webapp.
# Run from the project root: ./start_webapp.sh
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# ── SAM2 configuration ────────────────────────────────────────────────────────
# Adjust the checkpoint path or set SAM2_CHECKPOINT in your environment to
# override. Use tiny/small/base_plus/large depending on speed vs. accuracy need.
: "${SAM2_CHECKPOINT:=${HOME}/code/external/sam2/checkpoints/sam2.1_hiera_small.pt}"
export SAM2_CHECKPOINT

# ── Default paths ─────────────────────────────────────────────────────────────
MANIFEST="${SCRIPT_DIR}/data/processed/segmentation/manifest_web.csv"
PROMPTS_JSON="${SCRIPT_DIR}/data/processed/segmentation/prompts.json"

# ── Launch ────────────────────────────────────────────────────────────────────
echo "SAM2 checkpoint : ${SAM2_CHECKPOINT}"
echo "Manifest        : ${MANIFEST}"
echo "Prompts JSON    : ${PROMPTS_JSON}"
echo ""

"${SCRIPT_DIR}/scripts/perception/segmentation/launch_prompt_annotator.sh" \
  --manifest "${MANIFEST}" \
  --prompts-json "${PROMPTS_JSON}" \
  "$@"
