#!/usr/bin/env bash
# 顺序运行，所有臂共享同一类物理核和串行入口。候选库包含原顺序的等价性臂。
set -eo pipefail
e=experiments/livo-value-evidence
a=experiments/livo-map-commit-order
source "$e/env.sh"
out=$(realpath "${1:?需要独立批次目录}")
[[ "$out" == "$data"/runs/* ]] || exit 1
export TMPDIR="$out"
replay_case() {
    local seq=$1 key=$2 span=$3 sub=$4
    local target="$out/$sub/$seq/$key" lib="$out/base/frozen"
    local -a opts=()
    if [[ $key = early ]]; then
        lib="$lib/control"
    else
        lib="$lib/candidate"
        local mode=$key
        [[ "$mode" == audit ]] && mode=early
        opts=(--extra "$a/$mode.yaml")
    fi
    bash "$e/replay.sh" "$out/base" "$lib" "$target" "$seq" "$span" 163 0-3 "${opts[@]}" \
        > "$out/$sub-$seq-$key.log" 2>&1
    tail -n1 "$out/$sub-$seq-$key.log"
}
for key in "${@:2}"; do
    if [[ $key == corridor ]]; then
        for arm in early audit late preview; do
            replay_case Corridor02 "$arm" 120 long
        done
    else
        for seq in Dynamic01 Dynamic03 Corridor02 Hilti_Exp18; do
            replay_case "$seq" "$key" 45 matrix
        done
    fi
done
