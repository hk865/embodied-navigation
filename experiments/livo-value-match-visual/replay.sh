#!/usr/bin/env bash
# 同域串行运行，先确认全量旁观臂与相同输入的公共控制库等价，再改变求解掩码。
set -eo pipefail
e=experiments/livo-value-evidence
x=experiments/livo-value-match-visual
source "$e/env.sh"
out=$(realpath "$1")
duration=${2:-45}
sequences=(Dynamic01 Dynamic03 Corridor02 Hilti_Exp18)
dest="$out"
if [[ "$duration" != 45 ]]; then
    dest="$out/corridor-$duration"
    mkdir "$dest"
    sequences=(Corridor02)
fi
control=${3:-control}
replay_arm() {
    local library=$1 arm=$2
    shift 2
    /usr/bin/time -v -o "$dest/$seq-$arm.cost" bash "$e/replay.sh" "$out/base" \
        "$out/base/frozen/$library" "$dest/$seq/$arm" "$seq" "$duration" 165 8-11 "$@"
}
for seq in "${sequences[@]}"; do
    if [[ ! -e "$dest/$seq/sparse/receipt.json" ]]; then
        replay_arm "$control" sparse
    fi
    replay_arm select all --extra "$x/all.yaml"
    for item in windows.csv image_updates.csv aft_mapped_to_init.tum post_vio_odometry.tum planes.bin; do
        cmp "$dest/$seq/sparse/$item" "$dest/$seq/all/$item"
    done
done
for seq in "${sequences[@]}"; do
    for arm in uniform weak view; do
        replay_arm select "$arm" --extra "$x/$arm.yaml"
    done
done
