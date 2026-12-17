#!/usr/bin/env bash
# 三位依次为同面协方差、受影响面的选择性降权、历史创新额外方差。
set -eo pipefail
u=$(realpath "$1")
old=$(realpath "$2")
e=experiments/livo-value-evidence
source "$e/env.sh"
[[ "$u" == "$data"/runs/* ]] || exit 1
mkdir "$u/models"
cp "$old/models/"{Dynamic01.txt,Dynamic03.txt,scores.json} "$u/models/"
for arm in J000 J100 J010 J001 J110 J101 J011 J111; do
    for seq in Dynamic01 Dynamic03; do
        dir="$u/matrix/$seq"
        echo "$seq $arm"
        c=${arm:1:1}
        i=-1
        if [[ ${arm:2:1} == 1 ]]; then i=1; fi
        printf 'correlation_mode: %d\ninfluence_mode: %d\n' "$c" "$i" >"$dir/$arm.yaml"
        if [[ ${arm:3:1} == 1 ]]; then
            printf 'quality_mode: 5\nquality_model: "%s"\n' "$u/models/$seq.txt" >>"$dir/$arm.yaml"
        fi
        flock "$u/replay.lock" bash "$e/replay.sh" "$u/base" "$u/combined/frozen/joint" "$dir/$arm" "$seq" 30 181 0-3 --extra "$dir/$arm.yaml" >"$dir/$arm.log" 2>&1
        if [[ "$arm" == J000 ]]; then
            for f in windows.csv image_updates.csv aft_mapped_to_init.tum post_vio_odometry.tum planes.bin; do cmp "$dir/ref/$f" "$dir/$arm/$f"; done
        fi
    done
done
