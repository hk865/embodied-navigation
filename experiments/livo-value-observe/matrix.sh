#!/usr/bin/env bash
# 同序列各臂同核组，原生对照与不干预的旁观臂先比对。
set -eo pipefail
out=$1
seq=$2
cpu=$3
domain=$4
seconds=$5
e=experiments/livo-value-evidence
d=experiments/livo-value-observe
source "$e/env.sh"
dir="$out/matrix/$seq"
if [ "$seconds" != 45 ]; then dir="$out/long/$seq"; fi
mkdir -p "$dir"
args=()
for arm in raw A B C D E; do
    lib=observe
    if [[ $arm == raw ]]; then lib=control; fi
    bash "$e/replay.sh" "$out/base" "$out/base/frozen/$lib" "$dir/$arm" "$seq" "$seconds" "$domain" "$cpu" --extra "$d/$arm.yaml" > "$dir/$arm.log" 2>&1
    echo "$seq $arm $seconds"
    if [[ $arm == A ]]; then
        for item in aft_mapped_to_init.tum post_vio_odometry.tum windows.csv image_updates.csv planes.bin; do
            cmp "$dir/A/$item" "$dir/raw/$item"
        done
    fi
    args+=("$arm=$dir/$arm")
done
sensors="$data/cache/slam_baselines/M3DGR_$seq"
if [[ $seq == Corridor02 || $seq == Hilti_Exp18 ]]; then
    sensors="$data/runs/livo-replay-evidence/20261216-sensors/M3DGR_${seq}"
    if [[ $seq == Hilti_Exp18 ]]; then sensors="$data/runs/livo-replay-evidence/20261216-sensors/$seq"; fi
fi
PYTHONPATH=src python3 -B "$e/score.py" "$seq" "$sensors" "$dir/pose.json" "${args[@]}"
if [[ $seconds == 120 ]]; then
    PYTHONPATH=src python3 -B "$d/opposed.py" "$data/runs/livo-temporal-ghost-geometry/20261216-corridor" "$dir/direction.json" "${args[@]}"
fi
