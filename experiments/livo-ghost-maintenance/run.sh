#!/usr/bin/env bash
# 同一个短窗、同一组大核、同一把锁。每个实验进程以本臂目录为工作目录。
set -eo pipefail
g=experiments/livo-ghost-maintenance
e=experiments/livo-value-evidence
source "$e/env.sh"
out=$(realpath "$1")
[[ "$out" == "$data"/runs/* ]] || exit 1
prefix=$2
domain=$3
field=$4
previous="$data/runs/livo-plane-joint/20261217-paired"
shared="$data/runs/livo-ghost-maintenance/20261217-history"
lib="$out/base/frozen/maintenance"
test -f "$lib/libfast_livo2_core.so"
mkdir -p "$shared"
g++ -std=c++17 -O3 -fPIC -shared src/embodied_navigation/localization_mapping/_cpp/livo_experiment/render_leaves.cpp -o "$out/render.so"
for group in O S; do
    for seq in Dynamic01 Dynamic03; do
        dir="$out/$group/matrix/$seq"
        mkdir -p "$dir"
        old="$previous/matrix/$seq/ref"
        if [[ "$group" == S ]]; then old="$previous/matrix/$seq/S2"; fi
        for mode in 0 1 2; do
            arm="$prefix$mode"
            if [[ "$mode" == 0 ]]; then arm=ref; fi
            echo "$group $seq $arm"
            if [[ ! -e "$dir/$arm/receipt.json" ]]; then
                test ! -e "$dir/$arm"
                {
                    printf '%s: %d\n' "$field" "$mode"
                    if [[ -n "$5" ]]; then printf '%s: "%s"\n' "$5" "$dir/$arm/maintenance.csv"; fi
                    if [[ "$group" == S ]]; then
                        printf 'return_mode: 2\ninject_panel: true\nlabels: "%s"\n' "$previous/masks/$seq-S.bin"
                    fi
                } >"$dir/$arm.yaml"
                flock "$shared/replay.lock" bash "$e/replay.sh" "$out/base" "$lib" "$dir/$arm" "$seq" 30 "$domain" 0-3 --extra "$dir/$arm.yaml" > "$dir/$arm.log" 2>&1
            fi
            if [[ "$mode" == 0 ]]; then
                for f in windows.csv image_updates.csv aft_mapped_to_init.tum post_vio_odometry.tum planes.bin; do
                    cmp "$dir/ref/$f" "$old/$f"
                done
            fi
        done
        PYTHONPATH="src:$PYTHONPATH" taskset -c 8-15 python3 -B "$g/score.py" "$data" "$out" "$group" "$seq" "$prefix" "$field" "$5"
    done
done
du -sh "$out"
