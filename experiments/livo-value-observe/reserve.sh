#!/usr/bin/env bash
# 只在候选冻结后运行。第二个参数为包含留出渲染评分的公共检出。
set -eo pipefail
out=$1
reference=$2
e=experiments/livo-value-evidence
d=experiments/livo-value-observe
source "$e/env.sh"
base="$out/reserve/Dynamic02"
mkdir -p "$base"
source "$out/base/install/local_setup.bash"
export ROS_DOMAIN_ID=176
sensors="$data/runs/livo-replay-evidence/20261216-sensors/M3DGR_Dynamic02"
template="$data/runs/livo-joint-frontend/20261216-closed-loop/orig-P/Dynamic02/00O"
for arm in A E; do
    taskset -c 4-7 /usr/bin/python3 -B "$e/launch.py" --install "$out/base/install" --library "$out/base/frozen/observe" --bag "$sensors/sensors_livo_10hz_mcap" --template "$template" --output "$base/$arm" --arm ref --seconds 45 --extra "$d/$arm.yaml" > "$base/$arm.log" 2>&1
done
PYTHONPATH=src python3 -B "$e/score.py" Dynamic02 "$sensors" "$base/pose.json" A="$base/A" E="$base/E"
PYTHONPATH="$reference/src" python3 -B "$d/holdout.py" "$data" "$base"
