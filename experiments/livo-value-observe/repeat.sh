#!/usr/bin/env bash
# 固定同一组核和同一版库，核对失败轨迹与试配轨迹能否逐字节重现。
set -eo pipefail
out=$1
e=experiments/livo-value-evidence
d=experiments/livo-value-observe
source "$e/env.sh"
base="$out/repeat/Corridor02"
mkdir -p "$base"
for arm in D E; do
    bash "$e/replay.sh" "$out/base" "$out/base/frozen/observe" "$base/$arm" Corridor02 120 173 8-11 --extra "$d/$arm.yaml" > "$base/$arm.log" 2>&1
    for f in windows.csv aft_mapped_to_init.tum post_vio_odometry.tum planes.bin decisions.csv;do
        if cmp -s "$base/$arm/$f" "$out/long/Corridor02/$arm/$f"; then echo "$arm $f identical"; else echo "$arm $f different"; fi
    done
done
PYTHONPATH=src python3 -B "$d/opposed.py" "$data/runs/livo-temporal-ghost-geometry/20261216-corridor" "$base/direction.json" A="$out/long/Corridor02/A" D="$base/D" E="$base/E"
