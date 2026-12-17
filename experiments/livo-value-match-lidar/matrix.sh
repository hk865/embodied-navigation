#!/usr/bin/env bash
# 同一组核串行执行，避免同域互扰。完整性检查由公共评分器执行。
set -eo pipefail
e=experiments/livo-value-evidence
ex=experiments/livo-value-match-lidar
source "$e/env.sh"
out=$(realpath "$1")
[[ "$out" == "$data"/runs/* ]] || exit 1
export TMPDIR="$out" ROS_DOMAIN_ID=164
base="$out/base"
refs="$data/runs/livo-replay-evidence/20261216-sensors"
case "${2:-matrix}" in
    matrix) runs="$out/matrix"; score="$out"; duration=45; sequences=(Dynamic01 Dynamic03 Corridor02 Hilti_Exp18) ;;
    long) runs="$out/long"; score="$out/long"; duration=120; sequences=(Corridor02) ;;
    *) exit 2 ;;
esac
for seq in "${sequences[@]}"; do
    work="$runs/$seq"
    mkdir -p "$work"
    if [[ "$seq" == Dynamic01 || "$duration" == 120 ]]; then
        bash "$e/replay.sh" "$base" "$base/frozen/baseline" "$work/control" "$seq" "$duration" 164 4-7
    fi
    groups=()
    for mode in full uniform information risk; do
        test "$(df -B1 --output=avail "$out" | tail -1)" -ge 85899345920
        test "$(du -sb "$out" | cut -f1)" -lt 2800000000
        echo "$seq $mode"
        bash "$e/replay.sh" "$base" "$base/frozen/selection" "$work/$mode" "$seq" "$duration" 164 4-7 \
            --extra "$ex/$mode.yaml"
        groups+=("$mode=$work/$mode")
        if [[ -d "$work/control" && "$mode" == full ]]; then
            for f in windows.csv aft_mapped_to_init.tum post_vio_odometry.tum image_updates.csv planes.bin; do
                cmp "$work/control/$f" "$work/full/$f"
            done
        fi
    done
    case "$seq" in
        Corridor02) ref="$refs/M3DGR_Corridor02" ;;
        Hilti_Exp18) ref="$refs/Hilti_Exp18" ;;
        *) ref="$data/cache/slam_baselines/M3DGR_$seq" ;;
    esac
    PYTHONPATH=src python3 -B "$e/score.py" "$seq" "$ref" "$score/$seq.json" "${groups[@]}"
done
