#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
ROOT_DIR="$(cd "${SCRIPT_DIR}/.." && pwd)"
ACTION="${1:-status}"

SERVICE_USER="${WOUNDCARE_SERVICE_USER:-${SUDO_USER:-${USER}}}"
SERVICE_GROUP="${WOUNDCARE_SERVICE_GROUP:-${SERVICE_USER}}"
SERVICE_ROOT="${WOUNDCARE_SERVICE_ROOT:-${ROOT_DIR}}"
ENV_DIR="${WOUNDCARE_ENV_DIR:-/etc/woundcareai}"
ENV_FILE="${WOUNDCARE_ENV_FILE:-${ENV_DIR}/woundcareai.env}"
QWEN_UNIT="${WOUNDCARE_QWEN_UNIT:-woundcare-qwen.service}"
WEB_UNIT="${WOUNDCARE_WEB_UNIT:-woundcare-web.service}"

QWEN_MODEL="${QWEN_MODEL:-/data/models_home/qwen/Qwen3.6-35B-A3B}"
QWEN_SERVED_MODEL_NAME="${QWEN_SERVED_MODEL_NAME:-qwen-vl-wound}"
LLM_CONDA_ENV="${LLM_CONDA_ENV:-wound-qwen}"
QWEN_MAX_MODEL_LEN="${QWEN_MAX_MODEL_LEN:-32768}"
QWEN_GPU_MEMORY_UTILIZATION="${QWEN_GPU_MEMORY_UTILIZATION:-0.90}"
QWEN_MAX_NUM_SEQS="${QWEN_MAX_NUM_SEQS:-64}"

WOUNDCARE_LLM_BASE_URL="${WOUNDCARE_LLM_BASE_URL:-http://127.0.0.1:8001/v1}"
WOUNDCARE_LLM_MODEL="${WOUNDCARE_LLM_MODEL:-qwen-vl-wound}"
WOUNDCARE_INTERVIEW_PROJECT_ROOT="${WOUNDCARE_INTERVIEW_PROJECT_ROOT:-${SERVICE_ROOT}}"
WOUNDCARE_INTERVIEW_UPLOAD_TMP="${WOUNDCARE_INTERVIEW_UPLOAD_TMP:-/data/tmp/woundcare-interviews}"
WOUNDCARE_ASR_PYTHON="${WOUNDCARE_ASR_PYTHON:-/data/conda_envs/envs/wound-asr/bin/python}"
WOUNDCARE_ASR_BACKEND="${WOUNDCARE_ASR_BACKEND:-qwen3-asr}"
WOUNDCARE_ASR_MODEL_DIR="${WOUNDCARE_ASR_MODEL_DIR:-/data/models_home/asr/Qwen3-ASR-1.7B}"
WOUNDCARE_ASR_ALIGNER_DIR="${WOUNDCARE_ASR_ALIGNER_DIR:-/data/models_home/asr/Qwen3-ForcedAligner-0.6B}"
WOUNDCARE_ASR_DEVICE="${WOUNDCARE_ASR_DEVICE:-cuda}"
WOUNDCARE_ASR_GPU_MEMORY_UTILIZATION="${WOUNDCARE_ASR_GPU_MEMORY_UTILIZATION:-0.7}"
HOST="${HOST:-127.0.0.1}"
PORT="${PORT:-7861}"
LLM_HOST="${LLM_HOST:-127.0.0.1}"
LLM_PORT="${LLM_PORT:-8001}"

BASE_CONDA_ENV="${BASE_CONDA_ENV:-wound-base}"
SAM2_CONDA_ENV="${SAM2_CONDA_ENV:-wound-sam2-official}"
SAM2_DEVICE="${SAM2_DEVICE:-cuda}"

SAM2_CHECKPOINT="${SAM2_CHECKPOINT:-/data/models_home/sam2/checkpoints/sam2.1_hiera_large.pt}"
SAM2_MODEL_CONFIG="${SAM2_MODEL_CONFIG:-/data/code/external/sam2/sam2/configs/sam2.1/sam2.1_hiera_l.yaml}"

need_root() {
  if [[ "${EUID}" -ne 0 ]]; then
    echo "This action needs sudo. Re-run as:" >&2
    echo "  sudo $0 ${ACTION}" >&2
    exit 1
  fi
}

write_env_file() {
  mkdir -p "$ENV_DIR"
  cat > "$ENV_FILE" <<EOF
PATH=/home/${SERVICE_USER}/miniconda3/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin

QWEN_MODEL=${QWEN_MODEL}
QWEN_SERVED_MODEL_NAME=${QWEN_SERVED_MODEL_NAME}
LLM_CONDA_ENV=${LLM_CONDA_ENV}
QWEN_MAX_MODEL_LEN=${QWEN_MAX_MODEL_LEN}
QWEN_GPU_MEMORY_UTILIZATION=${QWEN_GPU_MEMORY_UTILIZATION}
QWEN_MAX_NUM_SEQS=${QWEN_MAX_NUM_SEQS}
LLM_HOST=${LLM_HOST}
LLM_PORT=${LLM_PORT}

BASE_CONDA_ENV=${BASE_CONDA_ENV}
SAM2_CONDA_ENV=${SAM2_CONDA_ENV}
SAM2_DEVICE=${SAM2_DEVICE}
SAM2_CHECKPOINT=${SAM2_CHECKPOINT}
SAM2_MODEL_CONFIG=${SAM2_MODEL_CONFIG}
HOST=${HOST}
PORT=${PORT}

WOUNDCARE_LLM_BASE_URL=${WOUNDCARE_LLM_BASE_URL}
WOUNDCARE_LLM_MODEL=${WOUNDCARE_LLM_MODEL}
WOUNDCARE_INTERVIEW_PROJECT_ROOT=${WOUNDCARE_INTERVIEW_PROJECT_ROOT}
WOUNDCARE_INTERVIEW_UPLOAD_TMP=${WOUNDCARE_INTERVIEW_UPLOAD_TMP}
WOUNDCARE_ASR_PYTHON=${WOUNDCARE_ASR_PYTHON}
WOUNDCARE_ASR_BACKEND=${WOUNDCARE_ASR_BACKEND}
WOUNDCARE_ASR_MODEL_DIR=${WOUNDCARE_ASR_MODEL_DIR}
WOUNDCARE_ASR_ALIGNER_DIR=${WOUNDCARE_ASR_ALIGNER_DIR}
WOUNDCARE_ASR_DEVICE=${WOUNDCARE_ASR_DEVICE}
WOUNDCARE_ASR_GPU_MEMORY_UTILIZATION=${WOUNDCARE_ASR_GPU_MEMORY_UTILIZATION}
EOF
}

write_qwen_unit() {
  cat > "/etc/systemd/system/${QWEN_UNIT}" <<EOF
[Unit]
Description=WoundCareAI Qwen vLLM Server
After=network-online.target
Wants=network-online.target

[Service]
Type=forking
User=${SERVICE_USER}
Group=${SERVICE_GROUP}
WorkingDirectory=${SERVICE_ROOT}
EnvironmentFile=${ENV_FILE}
PIDFile=/tmp/woundcareai-qwen-${LLM_PORT}.pid
ExecStart=${SERVICE_ROOT}/scripts/llm/start_qwen_server.sh start
ExecStop=${SERVICE_ROOT}/scripts/llm/start_qwen_server.sh stop
ExecReload=${SERVICE_ROOT}/scripts/llm/start_qwen_server.sh restart
Restart=on-failure
RestartSec=20
TimeoutStartSec=1800
TimeoutStopSec=120

[Install]
WantedBy=multi-user.target
EOF
}

write_web_unit() {
  cat > "/etc/systemd/system/${WEB_UNIT}" <<EOF
[Unit]
Description=WoundCareAI Web Server
After=network-online.target postgresql.service ${QWEN_UNIT}
Wants=network-online.target ${QWEN_UNIT}
Requires=postgresql.service

[Service]
Type=simple
User=${SERVICE_USER}
Group=${SERVICE_GROUP}
WorkingDirectory=${SERVICE_ROOT}
EnvironmentFile=${ENV_FILE}
ExecStart=${SERVICE_ROOT}/scripts/perception/segmentation/start_server.sh start
ExecStop=${SERVICE_ROOT}/scripts/perception/segmentation/start_server.sh stop
Restart=on-failure
RestartSec=10
TimeoutStartSec=300
TimeoutStopSec=60

[Install]
WantedBy=multi-user.target
EOF
}

install_units() {
  need_root
  write_env_file
  write_qwen_unit
  write_web_unit
  systemctl daemon-reload
  systemctl enable "$QWEN_UNIT" "$WEB_UNIT"
  echo "Installed and enabled WoundCareAI services."
  echo "  env:  ${ENV_FILE}"
  echo "  qwen: /etc/systemd/system/${QWEN_UNIT}"
  echo "  web:  /etc/systemd/system/${WEB_UNIT}"
}

start_units() {
  need_root
  systemctl start "$QWEN_UNIT"
  systemctl start "$WEB_UNIT"
}

stop_units() {
  need_root
  systemctl stop "$WEB_UNIT" || true
  systemctl stop "$QWEN_UNIT" || true
}

restart_units() {
  need_root
  systemctl restart "$QWEN_UNIT"
  systemctl restart "$WEB_UNIT"
}

status_units() {
  systemctl status "$QWEN_UNIT" --no-pager || true
  systemctl status "$WEB_UNIT" --no-pager || true
  echo
  "${SERVICE_ROOT}/scripts/llm/start_qwen_server.sh" status || true
  "${SERVICE_ROOT}/scripts/perception/segmentation/start_server.sh" status || true
}

logs_units() {
  journalctl -u "$QWEN_UNIT" -u "$WEB_UNIT" -f
}

smoke_test() {
  echo "Checking Qwen API..."
  curl -fsS "http://${LLM_HOST}:${LLM_PORT}/v1/models" >/dev/null
  echo "  ok: http://${LLM_HOST}:${LLM_PORT}/v1/models"
  echo "Checking WoundCareAI API..."
  curl -fsS "http://${HOST}:${PORT}/api/records" >/dev/null
  echo "  ok: http://${HOST}:${PORT}/api/records"
}

usage() {
  cat <<EOF
Usage: $0 <install|start|stop|restart|status|logs|test>

Common first-time setup:
  sudo $0 install
  sudo $0 start

Daily operations:
  sudo $0 restart
  $0 status
  $0 logs
  $0 test

Override examples:
  WOUNDCARE_SERVICE_ROOT=/home/chao/code/WoundCareAI sudo -E $0 install
  QWEN_MAX_MODEL_LEN=65536 sudo -E $0 install
EOF
}

case "$ACTION" in
  install)
    install_units
    ;;
  start)
    start_units
    ;;
  stop)
    stop_units
    ;;
  restart)
    restart_units
    ;;
  status)
    status_units
    ;;
  logs)
    logs_units
    ;;
  test)
    smoke_test
    ;;
  *)
    usage
    exit 2
    ;;
esac
