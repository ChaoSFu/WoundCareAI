#!/usr/bin/env bash
set -euo pipefail
umask 077

mode=${1:-}
repo=${2:-/data/code/WoundCareAI}
code="$(cd "$(dirname "$0")/../.." && pwd)"
script="$code/scripts/interviews/launch_sop_integrated_full.sh"
py=/data/conda_envs/envs/wound-asr/bin/python
base="$repo/data/processed/interviews/sop_evaluation"
job="$base/controlled-v2.6.1-integrated-extension"
pilot="$base/controlled-v2.6.1-integrated/pilot-4x6"
review="$job/pilot-auxiliary-review"
out="$job/full-11x6"
key="$job/frozen-key-questions.json"
comparison="$repo/data/processed/interviews/demo_2026_11_17_all/review/sop_comparisons/2026-12-10-03819e4a"
original="$base/20261210-20261216-pair-v1"
log="$job/job.log"
pidfile="$job/job.pid"
reason=${3:-}

if [[ "$mode" == _worker_p0 || "$mode" == _worker_full || "$mode" == _worker_independent ]]; then
  review_args=()
  run_args=(--accepted-pilot "$pilot/report.json" --pilot-auxiliary "$review")
  if [[ "$mode" == _worker_independent ]]; then
    review_args=(--freeze-only)
    run_args=(--independent-cohort-reason "$reason")
    out="$job/independent-11x6"
  fi
  "$py" -u "$code/scripts/interviews/sop_mechanism_v2_pilot_review.py" \
    --project-root "$repo" --comparison-dir "$comparison" --original-run-dir "$original" \
    --pilot "$pilot" --key-questions "$key" --out "$review" "${review_args[@]}"
  if [[ "$mode" == _worker_p0 ]]; then
    exit 0
  fi
  extra=()
  if [[ -f "$out/experiment_plan.json" ]]; then
    extra=(--resume)
  fi
  exec "$py" -u "$code/scripts/interviews/sop_mechanism_v2_integrated.py" \
    --phase full --project-root "$repo" --comparison-dir "$comparison" --original-run-dir "$original" \
    --protocol-source "$base/controlled-v2.6-intent-20261220-222026/pilot-4x6" \
    --intent-study "$base/intent-study-20261220-221230" \
    --protocol-regression "$base/intent-protocol-regression-20261221-105549" \
    --attribute-regression "$base/intent-attribute-recheck-20261221-113614" \
    --key-questions "$key" --out "$out" "${run_args[@]}" "${extra[@]}"
fi

running() {
  local pid args
  [[ -s "$pidfile" ]] || return 1
  read -r pid < "$pidfile"
  [[ "$pid" =~ ^[0-9]+$ ]] && kill -0 "$pid" 2>/dev/null || return 1
  args="$(ps -ww -p "$pid" -o args=)"
  [[ "$args" == *"$script"*"_worker_"*"$repo"* || "$args" == *sop_mechanism_v2_integrated.py*"$job/"* ]]
}

case "$mode" in
  status)
    if running; then
      printf '运行中 PID %s\n' "$(cat "$pidfile")"
    else
      printf '后台进程当前未运行\n'
    fi
    if [[ -d "$review/scenes" ]]; then
      printf 'P0 复评检查点 %s / 24\n' "$(find "$review/scenes" -maxdepth 1 -type f -name '*.json' | wc -l | tr -d ' ')"
    fi
    if [[ -d "$out/evaluation" ]]; then
      printf '合计评分检查点 %s / 66\n' "$(find "$out/evaluation" -maxdepth 1 -type f -name '*.json' | wc -l | tr -d ' ')"
    fi
    if [[ -d "$job/independent-11x6/evaluation" ]]; then
      printf '独立评分检查点 %s / 66\n' "$(find "$job/independent-11x6/evaluation" -maxdepth 1 -type f -name '*.json' | wc -l | tr -d ' ')"
    fi
    [[ ! -f "$log" ]] || tail -n 24 "$log"
    ;;
  p0|start|resume|independent)
    mkdir -p "$job"
    exec 9>"$job/launch.lock"
    flock -n 9 || { printf '已有启动操作在进行\n' >&2; exit 1; }
    if running; then
      printf '已有后台进程运行，PID %s\n' "$(cat "$pidfile")"
      exit 0
    fi
    if [[ "$mode" == start && -e "$out/experiment_plan.json" ]]; then
      printf '已存在完整试跑计划，请使用 resume\n' >&2
      exit 1
    fi
    worker=_worker_full
    if [[ "$mode" == p0 ]]; then
      worker=_worker_p0
    elif [[ "$mode" == independent ]]; then
      [[ -n "$reason" ]] || { printf '须提供无法复用的具体兼容性原因\n' >&2; exit 1; }
      worker=_worker_independent
    fi
    [[ -s "$pilot/report.json" ]] || { printf '原24场报告尚未落盘\n' >&2; exit 1; }
    nohup bash "$script" "$worker" "$repo" "$reason" < /dev/null >> "$log" 2>&1 9>&- &
    printf '%s\n' "$!" > "$pidfile"
    printf '已启动 PID %s\n日志 %s\n' "$!" "$log"
    ;;
  *)
    printf '用法: %s {p0|start|resume|status|independent} /data/code/WoundCareAI [独立运行原因]\n' "$0" >&2
    exit 2
    ;;
esac
