#!/usr/bin/env bash
# 同核型独立组检查走廊方向，不改固定的资格库。
set -eo pipefail
out=$1
e=experiments/livo-value-evidence
d=experiments/livo-value-observe
source "$e/env.sh"
base="$out/recheck/Corridor02"
mkdir -p "$base"
for arm in A D E; do
    bash "$e/replay.sh" "$out/base" "$out/base/frozen/observe" "$base/$arm" Corridor02 120 175 0-3 --extra "$d/$arm.yaml" > "$base/$arm.log" 2>&1
done
PYTHONPATH=src python3 -B "$d/opposed.py" "$data/runs/livo-temporal-ghost-geometry/20261216-corridor" "$base/direction.json" A="$base/A" D="$base/D" E="$base/E"
