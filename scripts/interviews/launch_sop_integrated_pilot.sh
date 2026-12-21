#!/usr/bin/env bash
set -euo pipefail
umask 077

mode=${1:-}
if [[ "$mode" != start && "$mode" != resume && "$mode" != status ]]; then
  printf '用法: %s {start|resume|status} /data/code/WoundCareAI\n' "$0" >&2
  printf '11病例扩展请使用同目录的 launch_sop_integrated_full.sh\n' >&2
  exit 2
fi

repo=${2:-/data/code/WoundCareAI}
code="$(cd "$(dirname "$0")/../.." && pwd)"
py=/data/conda_envs/envs/wound-asr/bin/python
base="$repo/data/processed/interviews/sop_evaluation"
job="$base/controlled-v2.6.1-integrated"
out="$job/pilot-4x6"
log="$job/pilot.log"
pid_file="$job/pilot.pid"

is_running() {
  local pid
  [[ -s "$pid_file" ]] || return 1
  read -r pid < "$pid_file"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null &&
    [[ "$(ps -ww -p "$pid" -o args=)" == *sop_mechanism_v2_integrated.py*"$out"* ]]
}

if [[ "$mode" == status ]]; then
  if is_running; then
    printf '运行中 PID %s\n' "$(cat "$pid_file")"
  else
    printf '后台进程当前未运行\n'
  fi
  if [[ -d "$out/evaluation" ]]; then
    printf '评分检查点 %s / 24\n' "$(find "$out/evaluation" -maxdepth 1 -name '*.json' -type f | wc -l | tr -d ' ')"
  fi
  [[ ! -f "$log" ]] || tail -n 30 "$log"
  [[ ! -f "$out/report.md" ]] || printf '%s\n' "$out/report.md"
  exit 0
fi

mkdir -p "$job"
exec 9>"$job/launch.lock"
flock -n 9 || { printf '已有启动操作在进行\n' >&2; exit 1; }
if is_running; then
  printf '已有后台进程运行，PID %s\n' "$(cat "$pid_file")"
  exit 0
fi

extra=()
if [[ "$mode" == resume ]]; then
  if [[ ! -s "$out/experiment_plan.json" ]]; then
    printf '没有已保存计划，请使用 start\n' >&2
    exit 1
  fi
  extra=(--resume)
elif [[ -e "$out/experiment_plan.json" ]]; then
  printf '已存在实验计划，请使用 resume\n' >&2
  exit 1
fi

nohup "$py" -u "$code/scripts/interviews/sop_mechanism_v2_integrated.py" \
  --project-root "$repo" \
  --comparison-dir "$repo/data/processed/interviews/demo_2026_11_17_all/review/sop_comparisons/2026-12-10-03819e4a" \
  --original-run-dir "$base/20261210-20261216-pair-v1" \
  --protocol-source "$base/controlled-v2.6-intent-20261220-222026/pilot-4x6" \
  --intent-study "$base/intent-study-20261220-221230" \
  --protocol-regression "$base/intent-protocol-regression-20261221-105549" \
  --attribute-regression "$base/intent-attribute-recheck-20261221-113614" \
  --out "$out" "${extra[@]}" < /dev/null >> "$log" 2>&1 9>&- &
printf '%s\n' "$!" > "$pid_file"
printf '已启动 PID %s\n日志 %s\n' "$!" "$log"
