#!/usr/bin/env bash
# 同一时刻只运行一份仿真。数据、日志和接收回执均在数据卷内。
set -eo pipefail
source .env.local
export PROJECT_DATA_ROOT
data="$PROJECT_DATA_ROOT/embodied-navigation"
run=$(realpath "$1")
zone=$2
mode=$3
[[ "$run" == "$data"/runs/* && "$(findmnt -T "$data" -n -o TARGET)" != / ]] || exit 1
test "$(df -B1 --output=avail "$data" |tail -1)" -ge 85899345920
test "$(du -sB1 "$run" |cut -f1)" -lt 963641344
out="$run/input/$zone-$mode"
mkdir "$out"
src="$PWD/experiments/livo-isaac-walk"
export PYTHONPATH="$PWD/src:$src:$src/motion:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
git rev-parse HEAD > "$out/code.sha"
git status --short > "$out/status"
cd "$out"
timeout 135 "${ISAAC_SIM_ROOT:-$HOME/isaacsim}/python.sh" -B "$src/motion/drive.py" "$data" "$zone" "$mode" > capture.log 2>&1
test -f complete
