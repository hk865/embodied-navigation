#!/usr/bin/env bash
# 真实人像和受控注入分别比较，同一冻结点号贯穿所有干预。
set -eo pipefail
u=$(realpath "$1")
e=experiments/livo-value-evidence
source "$e/env.sh"
[[ "$u" == "$data"/runs/* ]] || exit 1
kinds=(R S)
if [[ "$2" == --approach ]]; then kinds=(N); fi
for seq in Dynamic01 Dynamic03; do
    dir="$u/matrix/$seq"
    for kind in "${kinds[@]}"; do
        inject=false
        if [[ "$kind" != R ]]; then inject=true; fi
        for action in 2 3 4 5 6 7; do
            arm="$kind$action"
            echo "$seq $arm"
            printf 'return_mode: %d\ninject_panel: %s\nlabels: "%s"\n' "$action" "$inject" "$u/masks/$seq-$kind.bin" >"$dir/$arm.yaml"
            flock "$u/replay.lock" bash "$e/replay.sh" "$u/base" "$u/base/frozen/returns" "$dir/$arm" "$seq" 30 181 0-3 --extra "$dir/$arm.yaml" > "$dir/$arm.log" 2>&1
            if [[ "$arm" == R2 ]]; then
                for f in windows.csv image_updates.csv aft_mapped_to_init.tum post_vio_odometry.tum planes.bin; do cmp "$dir/ref/$f" "$dir/$arm/$f"; done
            fi
        done
    done
done
