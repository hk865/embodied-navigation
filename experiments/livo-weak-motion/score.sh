#!/usr/bin/env bash
# 同一输入、同一核型核验传感器和首发，按固定的一秒留出射线复评。
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
root=$(realpath "${1:?需要本组运行目录}")
joint=$(realpath "${2:?需要联合前端工作树}")
cpu=${3:?需要核型}
shift 3
source .env.local
runs="$PROJECT_DATA_ROOT/embodied-navigation/runs"
base="$runs/livo-joint-frontend/20261216-closed-loop"
history="$runs/livo-ghost-frontend/20261216-causal"
pack="$runs/livo-replay-evidence/20261216-sensors"
cache="$PROJECT_DATA_ROOT/embodied-navigation/cache/slam_baselines"
seq=Corridor02
export PYTHONPATH="$joint/src:$PYTHONPATH"
case "$cpu" in
    P) cpus=4-7; parent=cross-P ;;
    E) cpus=8,13-15; parent=matrix ;;
    *) exit 2 ;;
esac
score="$root/scores"
if [[ "$*" == conflict:dynamic ]]; then
    seq=Dynamic01
    taskset -c "$cpus" python3 -B "$joint/experiments/livo-joint-frontend/variants.py" \
        "$base" "$cache" "$pack" "$score" "$seq" "$cpu" \
        "dynamic=$history/dev2-temporal-$cpu/$seq/11W" \
        "conflict-dynamic=$root/conflict-dynamic-$cpu/$seq/11W"
    exit
fi
extra=()
for item in "$@"; do
    IFS=: read -r policy family <<< "$item"
    case "$family" in
        full|watch) arm=11W ;;
        grid) arm=00G ;;
        *) exit 2 ;;
    esac
    group="$policy-$family-$cpu"
    extra+=("$policy-$family=$root/$group/$seq/$arm")
done
taskset -c "$cpus" python3 -B "$joint/experiments/livo-joint-frontend/variants.py" \
    "$base" "$cache" "$pack" "$score" "$seq" "$cpu" \
    "full=$history/channels-full-$cpu/$seq/11W" \
    "watch=$history/channels-watch-$cpu/$seq/11W" \
    "grid=$base/$parent/$seq/00G" "${extra[@]}"
