#!/usr/bin/env bash
# 按内核报告的实际核型补全两组矩阵，分开核对核型和单次调度差异。
set -eo pipefail
out=$1
e=experiments/livo-value-evidence
d=experiments/livo-value-observe
source "$e/env.sh"
cat /sys/bus/event_source/devices/{cpu_core,cpu_atom}/cpus > "$out/cores.txt"
function check_group() {
    local base="$out/$1/Corridor02"
    local cpu=$2 domain=$3
    shift 3
    mkdir -p "$base"
    local args=()
    for arm in "$@"; do
        bash "$e/replay.sh" "$out/base" "$out/base/frozen/observe" "$base/$arm" Corridor02 120 "$domain" "$cpu" --extra "$d/$arm.yaml" > "$base/$arm.log" 2>&1
    done
    for arm in A B C D E;do
        if [[ -d "$base/$arm" ]]; then args+=("$arm=$base/$arm"); fi
    done
    PYTHONPATH=src python3 -B "$d/opposed.py" "$data/runs/livo-temporal-ghost-geometry/20261216-corridor" "$base/combined.json" "${args[@]}"
}
check_group recheck 0-3 175 B C & a=$!
check_group same 12-15 177 A D E & b=$!
wait "$a"
wait "$b"
