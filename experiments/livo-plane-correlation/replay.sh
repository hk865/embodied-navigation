#!/usr/bin/env bash
# 所有工作树逐次排队共用同一核组。控制与旁观五项不一致时停止比较。
set -eo pipefail
e=experiments/livo-value-evidence
source "$e/env.sh"
out=$(realpath "$1")
[[ "$out" == "$data"/runs/* ]] || exit 1
lock="${2:?需要跨分支回放锁}"
for seq in Dynamic03 Dynamic01; do
    dir="$out/matrix/$seq"
    mkdir -p "$dir"
    if [[ ! -f "$dir/ref/receipt.json" ]]; then
        flock "$lock" bash "$e/replay.sh" "$out/base" "$out/base/frozen/control" "$dir/ref" "$seq" 30 178 0-3 >"$dir/ref.log" 2>&1
    fi
    if [[ $3 == control ]]; then continue; fi
    for arm in P0 C T; do
        case "$arm" in
            P0) mode=0;;
            C) mode=1;;
            T) mode=2;;
        esac
        printf 'correlation_mode: %s\n' "$mode" >"$dir/$arm.yaml"
        flock "$lock" bash "$e/replay.sh" "$out/base" "$out/base/frozen/correlation" "$dir/$arm" "$seq" 30 178 0-3 --extra "$dir/$arm.yaml" >"$dir/$arm.log" 2>&1
        if [[ "$arm" == P0 ]]; then
            for name in windows.csv image_updates.csv aft_mapped_to_init.tum post_vio_odometry.tum planes.bin; do
                cmp "$dir/ref/$name" "$dir/P0/$name"
            done
        fi
    done
done
