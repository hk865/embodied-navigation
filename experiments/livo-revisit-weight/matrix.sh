#!/usr/bin/env bash
# 采用同一核组串行回放各臂，控制库与纯旁观必须逐字节相同。
set -eo pipefail
out=$1
d=experiments/livo-revisit-weight
e=experiments/livo-value-evidence
source "$e/env.sh"
for seq in Dynamic03 Dynamic01; do
    dir="$out/matrix/$seq"
    mkdir -p "$dir"
    if [[ ! -f "$dir/ref/receipt.json" ]]; then
        bash "$e/replay.sh" "$out/base" "$out/base/frozen/control" "$dir/ref" "$seq" 30 176 0-3 > "$dir/ref.log" 2>&1
    fi
    for arm in A B C; do
        echo "$seq $arm"
        bash "$e/replay.sh" "$out/base" "$out/base/frozen/revisit" "$dir/$arm" "$seq" 30 176 0-3 --extra "$d/$arm.yaml" > "$dir/$arm.log" 2>&1
        if [[ "$arm" == A ]]; then
            for name in windows.csv image_updates.csv aft_mapped_to_init.tum post_vio_odometry.tum planes.bin; do
                cmp "$dir/ref/$name" "$dir/A/$name"
            done
        fi
    done
    PYTHONPATH=src python3 -B "$d/evaluate.py" "$data" "$out" "$seq"
done
