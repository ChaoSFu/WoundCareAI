#!/usr/bin/env bash
set -euo pipefail

ACTION="${1:-start}"
if [[ "$ACTION" == "preflight" ]]; then
  ACTION="check"
fi
if [[ "$ACTION" == "start" || "$ACTION" == "restart" || "$ACTION" == "stop" || "$ACTION" == "status" || "$ACTION" == "check" ]]; then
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
# Qwen3.6 A3B is a hybrid/Mamba-style model in vLLM. The vLLM default
# max_num_seqs=256 can exceed available Mamba cache blocks on one A100 80GB
# after loading the 35B checkpoint, so keep a conservative clinical default.
QWEN_MAX_NUM_SEQS="${QWEN_MAX_NUM_SEQS:-64}"
QWEN_EXTRA_ARGS="${QWEN_EXTRA_ARGS:-}"
SKIP_QWEN_CUDA_CHECK="${SKIP_QWEN_CUDA_CHECK:-0}"
SKIP_QWEN_JIT_CHECK="${SKIP_QWEN_JIT_CHECK:-0}"
LLM_CONDA_PREFIX=""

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

print_start_config() {
  cat <<EOF
Starting Qwen OpenAI-compatible server
  host:          ${LLM_HOST}
  port:          ${LLM_PORT}
  conda env:     ${LLM_CONDA_ENV}
  model:         ${QWEN_MODEL}
  served name:   ${QWEN_SERVED_MODEL_NAME}
  max len:       ${QWEN_MAX_MODEL_LEN}
  max seqs:      ${QWEN_MAX_NUM_SEQS}
EOF
}

configure_conda_path() {
  LLM_CONDA_PREFIX="$(
    conda run --no-capture-output -n "$LLM_CONDA_ENV" python - <<'PY' 2>/dev/null
import sys
print(sys.prefix)
PY
  )"
  LLM_CONDA_PREFIX="$(printf '%s' "$LLM_CONDA_PREFIX" | tail -n 1)"
  if [[ -z "$LLM_CONDA_PREFIX" ]]; then
    echo "Unable to resolve conda env prefix for ${LLM_CONDA_ENV}."
    return 10
  fi
  export PATH="${LLM_CONDA_PREFIX}/bin:${PATH}"
  echo "Resolved conda env prefix: ${LLM_CONDA_PREFIX}"
}

configure_cuda_home() {
  if [[ -n "${CUDA_HOME:-}" ]]; then
    export PATH="${CUDA_HOME}/bin:${PATH}"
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

configure_cuda_libraries() {
  local cuda_library_dirs
  cuda_library_dirs="$(
    conda run --no-capture-output -n "$LLM_CONDA_ENV" python - <<'PY' 2>/dev/null || true
from pathlib import Path
import os
import site
import sys

search_roots = [Path(root) for root in site.getsitepackages()]
user_site = site.getusersitepackages()
if user_site:
    search_roots.append(Path(user_site))
conda_prefix = os.environ.get("CONDA_PREFIX")
if conda_prefix:
    search_roots.append(Path(conda_prefix))
for system_dir in (
    "/usr/lib/x86_64-linux-gnu",
    "/usr/lib64",
    "/usr/lib",
    "/usr/local/cuda/lib64",
    "/usr/local/cuda/lib64/stubs",
):
    search_roots.append(Path(system_dir))

seen = set()
candidate_dirs = []

def remember(directory: Path) -> None:
    directory = directory.resolve()
    if not directory.exists():
        return
    directory_text = str(directory)
    if directory_text in seen:
        return
    seen.add(directory_text)
    candidate_dirs.append(directory_text)

cuda_home = os.environ.get("CUDA_HOME")
if cuda_home:
    for relative in ("lib64", "lib", "lib64/stubs"):
        directory = Path(cuda_home) / relative
        remember(directory)

for root in search_roots:
    if not root.exists():
        continue
    for pattern in ("libcudart.so*", "libcuda.so*"):
        for library in root.rglob(pattern):
            if library.is_file() or library.is_symlink():
                remember(library.parent)

compat_dir_text = os.environ.get("QWEN_CUDA_COMPAT_LIB_DIR", "")
if compat_dir_text:
    compat_dir = Path(compat_dir_text)
else:
    cache_root = Path(os.environ.get("XDG_CACHE_HOME", Path.home() / ".cache"))
    compat_dir = cache_root / "woundcareai" / "qwen-cuda-jit-libs"
compat_dir.mkdir(parents=True, exist_ok=True)

def existing_exact(name: str) -> bool:
    return any((Path(directory) / name).exists() for directory in candidate_dirs)

def find_versioned(name: str) -> Path | None:
    matches = []
    for directory in candidate_dirs:
        matches.extend(Path(directory).glob(f"{name}.*"))
    matches = [
        path.resolve()
        for path in matches
        if (path.is_file() or path.is_symlink()) and not str(path).endswith(".a")
    ]
    if not matches:
        return None
    # Prefer real driver/runtime libraries over CUDA stubs when both are present.
    non_stub_matches = [path for path in matches if "stubs" not in path.parts]
    return sorted(non_stub_matches or matches, key=lambda path: str(path))[-1]

compat_needed = False
for library_name in ("libcudart.so", "libcuda.so"):
    if existing_exact(library_name):
        continue
    target = find_versioned(library_name)
    if not target:
        continue
    link = compat_dir / library_name
    try:
        if link.exists() or link.is_symlink():
            if link.resolve() != target:
                link.unlink()
        if not link.exists():
            link.symlink_to(target)
        compat_needed = True
    except OSError as exc:
        print(f"Unable to create CUDA compatibility link {link} -> {target}: {exc}", file=sys.stderr)

printed = set()
if compat_needed:
    print(compat_dir)
    printed.add(str(compat_dir))
for directory in candidate_dirs:
    if directory not in printed:
        print(directory)
PY
  )"
  if [[ -z "$cuda_library_dirs" ]]; then
    return 0
  fi

  local joined_dirs=""
  while IFS= read -r library_dir; do
    [[ -z "$library_dir" ]] && continue
    if [[ -z "$joined_dirs" ]]; then
      joined_dirs="$library_dir"
    else
      joined_dirs="${joined_dirs}:${library_dir}"
    fi
  done <<< "$cuda_library_dirs"
  if [[ -z "$joined_dirs" ]]; then
    return 0
  fi

  export LIBRARY_PATH="${joined_dirs}${LIBRARY_PATH:+:${LIBRARY_PATH}}"
  export LD_LIBRARY_PATH="${joined_dirs}${LD_LIBRARY_PATH:+:${LD_LIBRARY_PATH}}"
  echo "Detected CUDA runtime libraries for JIT kernels: ${joined_dirs}"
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

preflight_qwen_jit_runtime() {
  if [[ "$SKIP_QWEN_JIT_CHECK" == "1" ]]; then
    echo "Skipping Qwen JIT preflight check."
    return 0
  fi

  echo "Checking Qwen JIT compiler/linker path"
  if ! command -v nvcc >/dev/null 2>&1; then
    echo "nvcc was not found on PATH."
    echo "  hint: install nvidia-cuda-nvcc in ${LLM_CONDA_ENV}, or set CUDA_HOME manually."
    return 13
  fi
  if ! command -v ninja >/dev/null 2>&1; then
    echo "ninja was not found on PATH."
    echo "  hint: install ninja in ${LLM_CONDA_ENV}."
    return 13
  fi
  nvcc --version | sed 's/^/  /'

  local tmpdir
  local linker_dirs=()
  tmpdir="$(mktemp -d)"
  trap 'rm -rf "$tmpdir"' RETURN
  cat > "${tmpdir}/qwen_jit_check.cu" <<'CU'
#include <cuda_runtime.h>

extern "C" __global__ void qwen_jit_check_kernel(float *x) {
  const int idx = blockIdx.x * blockDim.x + threadIdx.x;
  if (idx == 0) {
    x[idx] = 1.0f;
  }
}
CU

  IFS=':' read -r -a linker_dirs <<< "${LIBRARY_PATH:-}"
  local linker_flags=()
  for library_dir in "${linker_dirs[@]}"; do
    [[ -n "$library_dir" ]] && linker_flags+=("-L${library_dir}")
  done

  nvcc \
    --generate-dependencies-with-compile \
    -gencode=arch=compute_80,code=sm_80 \
    -std=c++17 \
    --compiler-options=-fPIC \
    -c "${tmpdir}/qwen_jit_check.cu" \
    -o "${tmpdir}/qwen_jit_check.cuda.o" >/dev/null
  c++ "${tmpdir}/qwen_jit_check.cuda.o" "${linker_flags[@]}" -shared -lcudart -lcuda -o "${tmpdir}/qwen_jit_check.so"
  rm -rf "$tmpdir"
  trap - RETURN
  echo "  CUDA JIT compile/link: ok"

  echo "Checking FlashInfer sampling JIT cache"
  conda run --no-capture-output -n "$LLM_CONDA_ENV" python - <<'PY'
import sys
import traceback

try:
    import flashinfer.sampling as sampling
    sampling.get_sampling_module()
except Exception as exc:
    print("FlashInfer sampling JIT check failed before model loading.")
    print(f"  reason: {exc}")
    traceback.print_exc(limit=8)
    sys.exit(14)

print("  FlashInfer sampling JIT: ok")
PY
}

run_preflight_checks() {
  configure_conda_path
  configure_cuda_home
  configure_cuda_libraries
  preflight_cuda_runtime
  preflight_qwen_jit_runtime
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

print_start_config
run_preflight_checks

if [[ "$ACTION" == "check" ]]; then
  echo "Qwen server preflight checks passed. Model loading was not started."
  exit 0
fi

exec conda run --no-capture-output -n "$LLM_CONDA_ENV" \
  python -m vllm.entrypoints.openai.api_server \
    --host "$LLM_HOST" \
    --port "$LLM_PORT" \
    --model "$QWEN_MODEL" \
    --served-model-name "$QWEN_SERVED_MODEL_NAME" \
    --gpu-memory-utilization "$QWEN_GPU_MEMORY_UTILIZATION" \
    --max-model-len "$QWEN_MAX_MODEL_LEN" \
    --max-num-seqs "$QWEN_MAX_NUM_SEQS" \
    $QWEN_EXTRA_ARGS
