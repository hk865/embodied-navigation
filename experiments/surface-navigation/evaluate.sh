#!/usr/bin/env bash
# 各阶段只作用于指定的派生目录。录包读取、几何重建和独立真值评分由调用方分别选择环境。
set -euo pipefail
if (( $# < 3 || $# > 4 )); then
    echo "用法: $0 阶段 实走目录 新评测根 [另一趟已评分目录]" >&2
    exit 2
fi
action=$1
run=$2
out="$3/$(basename "$run")"
trial=experiments/surface-navigation
robot=experiments/isaac-robot-reconstruction
export PYTHONPATH="$PWD/src:$PWD/$trial:$PWD/experiments/continuous-surface-feedback:$PWD/$robot:$PWD/experiments/isaac-surface-reconstruction:${PYTHONPATH:-}"
arms=(post anchor final)
case "$action" in
    geometry|appearance|ablation)
        [[ -f "${4:?需独立参考趟}/scoring/synchronized/withheld.json" && ! "$4" -ef "$out" ]] || exit 2 ;;
esac
case "$action" in
    record)
        mkdir -p "$3"
        mkdir "$out"
        for step in record associate sources; do
            python3 -B "$trial/measure_drive.py" "$run" "$out" "$step" --region -9 -9 -1 11 25 4
        done ;;
    mesh)
        for step in field fit; do bash "$trial/rebuild.sh" "$out" "$step" "${arms[@]}"; done ;;
    reference)
        python -B "$robot/physical_audit.py" "$run" "$out/sensors" "$out/survey" "$out/scoring"
        python -B - "$out" <<'PY'
from pathlib import Path
import sys
from score_channel import assemble

out = Path(sys.argv[1])
assemble(out/"scoring", out/"survey", out/"sensors", compare_replay=False)
PY
        ;;
    control)
        python -B "$trial/score_drive.py" "$run" "$out"
        python -B "$trial/control_effects.py" "$run" "$out" ;;
    verify)
        python3 -B "$trial/verify_drive.py" "$run" "$out" "$3/timing/$(basename "$run").npz" ;;
    geometry)
        bash "$trial/rebuild.sh" "$out" score "${arms[@]}"
        python -B "$trial/cross_score.py" "$4" "$out"
        python -B "$trial/mapstore_quality.py" "$4" "$out" ;;
    ablation)
        bash "$trial/rebuild.sh" "$out" rays "${arms[@]}"
        for step in field compact smooth rays; do
            python -B "$trial/cross_score.py" "$4" "$out" --surface "$step"
        done ;;
    appearance)
        for arm in "${arms[@]}"; do
            bash "$trial/rebuild.sh" "$out" appearance "$arm"
            python -B "$trial/score_export.py" "$4" "$out" "$arm"
        done ;;
    *) echo "未知阶段 $action" >&2; exit 2 ;;
esac
