#!/usr/bin/env bash
# 从实际读取的传感器相邻目录取得对应的位置或端点参考。
set -eo pipefail
e=experiments/livo-value-evidence
x=experiments/livo-value-match-visual
source "$e/env.sh"
out=$(realpath "$1")
[[ "$out" == "$data"/runs/* ]] || exit 1
export PYTHONPATH="src:$PYTHONPATH"
for seq in Dynamic01 Dynamic03 Corridor02 Hilti_Exp18 corridor-120/Corridor02; do
    result="$out/$seq"
    groups=()
    for arm in sparse all uniform weak view; do
        groups+=("$arm=$result/$arm")
    done
    source_dir=$(python3 -B -c 'import json,sys,pathlib; print(pathlib.Path(json.load(open(sys.argv[1]))["data"]).parent)' "$result/sparse/receipt.json")
    python3 -B "$e/score.py" "${seq##*/}" "$source_dir" "$result/score.json" "${groups[@]}"
done
python3 -B "$x/opposed.py" "$data/runs/livo-temporal-ghost-geometry/20261216-corridor" \
    "$result/direction.json" "${groups[@]}"
python3 -B "$x/audit.py" "$out"
