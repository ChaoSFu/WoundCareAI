#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:-start}"
if [[ "$ACTION" == "start" || "$ACTION" == "restart" || "$ACTION" == "stop" || "$ACTION" == "status" ]]; then
  shift || true
else
  ACTION="start"
fi

LLM_HOST="${LLM_HOST:-127.0.0.1}"
LLM_PORT="${LLM_PORT:-8001}"
LLM_CONDA_ENV="${LLM_CONDA_ENV:-wound-qwen}"
QWEN_MODEL="${QWEN_MODEL:-Qwen/Qwen2.5-7B-Instruct}"
QWEN_SERVED_MODEL_NAME="${QWEN_SERVED_MODEL_NAME:-qwen-wound}"
QWEN_GPU_MEMORY_UTILIZATION="${QWEN_GPU_MEMORY_UTILIZATION:-0.82}"
QWEN_MAX_MODEL_LEN="${QWEN_MAX_MODEL_LEN:-8192}"
QWEN_EXTRA_ARGS="${QWEN_EXTRA_ARGS:-}"
SKIP_QWEN_CUDA_CHECK="${SKIP_QWEN_CUDA_CHECK:-0}"

port_pids() {
  if command -v lsof >/dev/null 2>&1; then
    lsof -tiTCP:"$LLM_PORT" -sTCP:LISTEN 2>/dev/null || true
    return
  fi
  if command -v ss >/dev/null 2>&1; then
    ss -ltnp "sport = :${LLM_PORT}" 2>/dev/null \
      | sed -n 's/.*pid=\([0-9][0-9]*\).*/\1/p' \
      | sort -u
  fi
}

stop_server() {
  local pids
  pids="$(port_pids | tr '\n' ' ' | xargs || true)"
  if [[ -z "$pids" ]]; then
    echo "No Qwen server process is listening on port ${LLM_PORT}."
    return 0
  fi
  echo "Stopping Qwen process(es) on port ${LLM_PORT}: ${pids}"
  kill $pids 2>/dev/null || true
  sleep 1
  pids="$(port_pids | tr '\n' ' ' | xargs || true)"
  if [[ -n "$pids" ]]; then
    echo "Process(es) still running, sending SIGKILL: ${pids}"
    kill -9 $pids 2>/dev/null || true
  fi
}

configure_cuda_home() {
  if [[ -n "${CUDA_HOME:-}" ]]; then
    echo "Using CUDA_HOME from environment: ${CUDA_HOME}"
    return 0
  fi

  local detected_cuda_home
  detected_cuda_home="$(
    conda run --no-capture-output -n "$LLM_CONDA_ENV" python - <<'PY' 2>/dev/null || true
from pathlib import Path
import os
import site
import sys

def emit_cuda_home(nvcc_path: Path) -> None:
    if nvcc_path.parent.name == "bin":
        print(nvcc_path.parent.parent)
    else:
        print(nvcc_path.parent)

for root in site.getsitepackages() + [site.getusersitepackages()]:
    candidate = Path(root) / "nvidia" / "cuda_nvcc"
    if (candidate / "bin" / "nvcc").exists():
        print(candidate)
        sys.exit(0)

conda_prefix = os.environ.get("CONDA_PREFIX")
if conda_prefix:
    prefix = Path(conda_prefix)
    for nvcc_path in prefix.rglob("nvcc"):
        if nvcc_path.is_file():
            emit_cuda_home(nvcc_path)
            sys.exit(0)
PY
  )"
  detected_cuda_home="$(printf '%s' "$detected_cuda_home" | tail -n 1)"
  if [[ -z "$detected_cuda_home" ]]; then
    return 0
  fi

  export CUDA_HOME="$detected_cuda_home"
  export PATH="${CUDA_HOME}/bin:${PATH}"
  echo "Detected CUDA_HOME for JIT kernels: ${CUDA_HOME}"
}

preflight_cuda_runtime() {
  if [[ "$SKIP_QWEN_CUDA_CHECK" == "1" ]]; then
    echo "Skipping Qwen CUDA preflight check."
    return 0
  fi

  echo "Checking Qwen CUDA runtime in conda env: ${LLM_CONDA_ENV}"
  conda run --no-capture-output -n "$LLM_CONDA_ENV" python - <<'PY'
import sys

try:
    import torch
except Exception as exc:
    print(f"Unable to import torch in the Qwen environment: {exc}")
    sys.exit(10)

print(f"  torch:        {torch.__version__}")
print(f"  torch CUDA:   {torch.version.cuda}")

try:
    cuda_available = torch.cuda.is_available()
except RuntimeError as exc:
    print("CUDA runtime check failed before vLLM could start.")
    print(f"  reason: {exc}")
    print("  hint: install a PyTorch/vLLM build compatible with the current NVIDIA driver,")
    print("        or upgrade the NVIDIA driver before starting this model server.")
    sys.exit(11)

print(f"  CUDA usable:  {cuda_available}")
if not cuda_available:
    print("CUDA is not available in the Qwen environment.")
    print("  hint: check nvidia-smi, the active driver, and the installed PyTorch CUDA build.")
    sys.exit(12)

try:
    print(f"  GPU:          {torch.cuda.get_device_name(0)}")
except Exception:
    pass
PY
}

if [[ "$ACTION" == "status" ]]; then
  pids="$(port_pids | tr '\n' ' ' | xargs || true)"
  if [[ -z "$pids" ]]; then
    echo "No process is listening on Qwen port ${LLM_PORT}."
  else
    echo "Process(es) listening on Qwen port ${LLM_PORT}: ${pids}"
  fi
  exit 0
fi

if [[ "$ACTION" == "stop" || "$ACTION" == "restart" ]]; then
  stop_server
  if [[ "$ACTION" == "stop" ]]; then
    exit 0
  fi
fi

cat <<EOF
Starting Qwen OpenAI-compatible server
  host:          ${LLM_HOST}
  port:          ${LLM_PORT}
  conda env:     ${LLM_CONDA_ENV}
  model:         ${QWEN_MODEL}
  served name:   ${QWEN_SERVED_MODEL_NAME}
  max len:       ${QWEN_MAX_MODEL_LEN}
EOF

configure_cuda_home
preflight_cuda_runtime

exec conda run --no-capture-output -n "$LLM_CONDA_ENV" \
  python -m vllm.entrypoints.openai.api_server \
    --host "$LLM_HOST" \
    --port "$LLM_PORT" \
    --model "$QWEN_MODEL" \
    --served-model-name "$QWEN_SERVED_MODEL_NAME" \
    --gpu-memory-utilization "$QWEN_GPU_MEMORY_UTILIZATION" \
    --max-model-len "$QWEN_MAX_MODEL_LEN" \
    $QWEN_EXTRA_ARGS
