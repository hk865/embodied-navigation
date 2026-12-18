#!/usr/bin/env bash
# 已有 ROS 2 Jazzy 开发环境即可。只编译并调用算子，不启动 ROS 节点。
set -euo pipefail
taskset -pc 8-11 $$ >/dev/null
export PROJECT_DATA_ROOT
PROJECT_DATA_ROOT="$(sed -n 's/^PROJECT_DATA_ROOT=//p' .env.local)"
project="$PROJECT_DATA_ROOT/embodied-navigation"
test -r "$project/AGENTS.md"
findmnt -T "$project" -n -o SOURCE,FSTYPE
df -h "$project"
experiment=experiments/surface-scale-occupancy
layer=src/embodied_navigation/localization_mapping
parent="$project/runs/surface-scale-occupancy"
mkdir -p "$parent"
out="$(mktemp -d "$parent/$(date +%Y%m%d)-XXXXXXXX")"
echo "$out"
export TMPDIR="$out" OPENBLAS_NUM_THREADS=1
# 固定观测流读者版本，不依赖其他工作树当前是否有未提交改动。
git archive 7e4bc58 "$layer/unified_map_core" | tar -x -C "$out"
make -f "$experiment/Makefile" -j3 reader="$out/$layer/unified_map_core" out="$out" \
    "$out/probe" "$out/export_observations" > "$out/build.log" 2>&1
"$out/export_observations" "$project/runs/unified-surface-observation/m3dgr_d01/observations.umcobs" > "$out/d01.xyz"
"$out/export_observations" "$project/runs/m3dgr-dynamic03-outdoor-ablation/arm2_stage1_hook1/observations.umcobs" > "$out/d03.xyz"
bash "$experiment/execute.sh" "$out"
python3 -B "$experiment/analyze.py" "$out" "$PROJECT_DATA_ROOT" | tee "$out/summary.log"
