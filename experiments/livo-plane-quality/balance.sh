#!/usr/bin/env bash
# 重用 P 的控制与旁观，不更动原有评分分母。
set -eo pipefail
dst=$(realpath "$1")
e=experiments/livo-value-evidence
p=experiments/livo-plane-quality
source "$e/env.sh"
[[ "$dst" == "$data"/runs/* ]] || exit 1
python3 -B "$p/fit_balance.py" "$dst"
for seq in Dynamic03 Dynamic01; do
    dir="$dst/matrix/$seq"
    echo "$seq Q0"
    bash "$e/replay.sh" "$dst/base" "$dst/base/frozen/balance" "$dir/Q0" "$seq" 30 177 0-3 > "$dir/Q0.log" 2>&1
    for name in windows.csv image_updates.csv aft_mapped_to_init.tum post_vio_odometry.tum planes.bin quality.csv groups.csv matched_planes.csv; do
        cmp "$dir/P0/$name" "$dir/Q0/$name"
    done
done
for seq in Dynamic03 Dynamic01; do
    dir="$dst/matrix/$seq"
    mode=0
    for arm in QN QP QG QH; do
        mode=$((mode+1))
        printf 'balance_mode: %s\nquality_model: "%s"\n' "$mode" "$dst/balance/$seq.txt" > "$dir/$arm.yaml"
        echo "$seq $arm"
        bash "$e/replay.sh" "$dst/base" "$dst/base/frozen/balance" "$dir/$arm" "$seq" 30 177 0-3 --extra "$dir/$arm.yaml" > "$dir/$arm.log" 2>&1
    done
    PYTHONPATH=src python3 -B "$p/evaluate.py" --balance "$data" "$dst" "$seq"
done
