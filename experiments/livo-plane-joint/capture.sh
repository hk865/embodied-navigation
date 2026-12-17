#!/usr/bin/env bash
# 保留短窗去畸变点的最小冻结输入，确认采集不影响原前端。
set -eo pipefail
u=$(realpath "$1")
e=experiments/livo-value-evidence
source "$e/env.sh"
[[ "$u" == "$data"/runs/* ]] || exit 1
for seq in Dynamic01 Dynamic03; do
    dir="$u/matrix/$seq"
    mkdir -p "$dir"
    if [[ ! -e "$dir/ref/receipt.json" ]]; then
        flock "$u/replay.lock" bash "$e/replay.sh" "$u/base" "$u/base/frozen/control" "$dir/ref" "$seq" 30 181 0-3 > "$dir/ref.log" 2>&1
    fi
    echo "return_mode: 1" >"$dir/capture.yaml"
    flock "$u/replay.lock" bash "$e/replay.sh" "$u/base" "$u/base/frozen/returns" "$dir/capture" "$seq" 30 181 0-3 --extra "$dir/capture.yaml" >"$dir/capture.log" 2>&1
    for f in windows.csv image_updates.csv aft_mapped_to_init.tum post_vio_odometry.tum planes.bin; do
        cmp "$dir/ref/$f" "$dir/capture/$f"
    done
    du -h "$dir/capture/xyz.bin"
done
