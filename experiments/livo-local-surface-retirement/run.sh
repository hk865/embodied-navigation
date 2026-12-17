#!/usr/bin/env bash
# 统一用原来固定机位的编译、配置和评分入口。只接收新的数据卷输出目录。
set -eo pipefail
source experiments/livo-value-evidence/env.sh
out=$(realpath -m "${1:?指定新的运行目录}")
here=experiments/livo-local-surface-retirement
walk=experiments/livo-isaac-walk
base="$data/runs/livo-surface-retirement/20261217-history/base"
office="$data/runs/livo-isaac-walk/20261217-office"
[[ "$out" == "$data"/runs/livo-local-surface-retirement/* && ! -e "$out/map" ]]
findmnt -T "$data"
df -h "$data"
test "$(df -B1 --output=avail "$data" | tail -1)" -ge 107374182400
mkdir -p "$out"
export TMPDIR="$out" OMP_NUM_THREADS=1
export PYTHONPATH="src:$walk:$PYTHONPATH" LD_LIBRARY_PATH="$base/frozen/maintenance:$LD_LIBRARY_PATH"
bash "$walk/map_run.sh" "$out" "$base" --build "$here/trace.cpp"
python3 -B "$walk/map_test.py" "$out/map"
python3 -B "$here/test_local.py" "$out/map"
if [[ "${2:-}" == --test ]]; then exit 0; fi
python3 -B "$here/score.py" "$office" "$base" "$out"
