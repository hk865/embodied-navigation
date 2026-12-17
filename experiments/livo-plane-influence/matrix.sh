#!/usr/bin/env bash
# 共用一把锁串行送入三个工作树的 MCAP，硬件、时长和线程固定。
set -eo pipefail
e=experiments/livo-value-evidence
source "$e/env.sh"
out=$(realpath "$1")
[[ "$out" == "$data"/runs/* ]] || exit 1
lock="$data/runs/livo-plane-joint/20261217-paired/replay.lock"
for arm in ref I0 IS IH; do
    lib=influence
    case "$arm" in
        ref) lib=control ;;
        I0) mode=0 ;;
        IS) mode=1 ;;
        IH) mode=2 ;;
    esac
    for seq in Dynamic03 Dynamic01; do
        dir="$out/matrix/$seq"
        mkdir -p "$dir"
        options=()
        if [[ "$arm" != ref ]]; then
            printf 'influence_mode: %d\n' "$mode" > "$dir/$arm.yaml"
            options=(--extra "$dir/$arm.yaml")
        fi
        if [[ "$arm" == I0 ]]; then
            while [[ ! -s "$out/base/frozen/influence/sources.sha256" ]]; do if [[ $SECONDS -gt 240 ]]; then exit 1; fi; sleep 2; done
        fi
        echo "$seq $arm"
        flock "$lock" bash "$e/replay.sh" "$out/base" "$out/base/frozen/$lib" "$dir/$arm" "$seq" 30 179 0-3 "${options[@]}" > "$dir/$arm.log" 2>&1
        if [[ "$arm" == I0 ]]; then
            for name in windows.csv image_updates.csv aft_mapped_to_init.tum post_vio_odometry.tum planes.bin; do
                cmp "$dir/ref/$name" "$dir/I0/$name"
            done
        fi
    done
done
