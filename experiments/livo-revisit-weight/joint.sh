#!/usr/bin/env bash
# 先核对原三臂在追加库上等价，再测联合权重。所有实验使用同一可执行文件和核组。
set -eo pipefail
out=$1
d=experiments/livo-revisit-weight
e=experiments/livo-value-evidence
source "$e/env.sh"
for seq in Dynamic03 Dynamic01; do
    dir="$out/joint/matrix/$seq"
    mkdir -p "$dir"
    for arm in A B C D E; do
        echo "$seq $arm"
        bash "$e/replay.sh" "$out/base" "$out/base/frozen/joint" "$dir/$arm" "$seq" 30 176 0-3 --extra "$d/$arm.yaml" > "$dir/$arm.log" 2>&1
        if [[ "$arm" == [ABC] ]]; then
            for name in windows.csv image_updates.csv aft_mapped_to_init.tum post_vio_odometry.tum planes.bin; do
                cmp "$out/matrix/$seq/$arm/$name" "$dir/$arm/$name"
            done
        fi
    done
done
