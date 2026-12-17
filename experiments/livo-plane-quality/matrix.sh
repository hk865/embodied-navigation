#!/usr/bin/env bash
# 两段先验旁观都通过等价检查后，才允许用对方的数据训练。
set -eo pipefail
dst=$(realpath "$1")
e=experiments/livo-value-evidence
p=experiments/livo-plane-quality
source "$e/env.sh"
[[ "$dst" == "$data"/runs/* ]] || exit 1
for seq in Dynamic03 Dynamic01; do
    dir="$dst/matrix/$seq"
    mkdir -p "$dir"
    if [[ ! -f "$dir/ref/receipt.json" ]]; then
        bash "$e/replay.sh" "$dst/base" "$dst/base/frozen/control" "$dir/ref" "$seq" 30 177 0-3 > "$dir/ref.log" 2>&1
    fi
    echo "$seq P0"
    bash "$e/replay.sh" "$dst/base" "$dst/base/frozen/quality" "$dir/P0" "$seq" 30 177 0-3 > "$dir/P0.log" 2>&1
    for name in windows.csv image_updates.csv aft_mapped_to_init.tum post_vio_odometry.tum planes.bin; do
        cmp "$dir/ref/$name" "$dir/P0/$name"
    done
done
python3 -B "$p/calibrate.py" "$dst"
for seq in Dynamic03 Dynamic01; do
    dir="$dst/matrix/$seq"
    for arm in PR P1 P2 P3 P4 P5; do
        mode=${arm#P}
        if [[ $arm == PR ]]; then mode=6; fi
        printf 'quality_mode: %s\nquality_model: "%s"\n' "$mode" "$dst/models/$seq.txt" > "$dir/$arm.yaml"
        echo "$seq $arm"
        bash "$e/replay.sh" "$dst/base" "$dst/base/frozen/quality" "$dir/$arm" "$seq" 30 177 0-3 --extra "$dir/$arm.yaml" > "$dir/$arm.log" 2>&1
    done
    PYTHONPATH=src python3 -B "$p/evaluate.py" "$data" "$dst" "$seq"
done
