#!/usr/bin/env bash
# 只在配置的数据卷新目录采集，运行时不修改场景文件。
set -eo pipefail
source .env.local
export PROJECT_DATA_ROOT
data="$PROJECT_DATA_ROOT/embodied-navigation"
out=$(realpath -m "$1")
shift
[[ "$out" == "$data"/runs/* && "$(findmnt -T "$data" -n -o TARGET)" != / ]] || exit 1
test "$(df -B1 --output=avail "$data" |tail -1)" -ge 85899345920
mkdir "$out"
src="$PWD/experiments/livo-isaac-walk"
export PYTHONPATH="$PWD/src:$src:$PYTHONPATH" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1
git rev-parse HEAD > "$out/code.sha"
git status --short > "$out/status"
cd "$out"
"${ISAAC_SIM_ROOT:-$HOME/isaacsim}/python.sh" "$src/office_capture.py" "$data" "$out" "$@" > "$out/capture.log" 2>&1
test -f "$out/success"
