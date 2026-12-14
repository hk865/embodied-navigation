#!/usr/bin/env bash
# 冻结此处复用的合成实验及核心源码。所有构建与评测产物置于独立数据卷。
set -eo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
cd "$repo"
source .env.local
set -u
data="$PROJECT_DATA_ROOT/embodied-navigation"
findmnt -T "$data"
df -h "$data"
base="$data/runs/temporal-visibility"
mkdir -p "$base"
run=$(mktemp -d "$base/span-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "$run"
exp=experiments/temporal-visibility
core=src/embodied_navigation/localization_mapping/unified_map_core
mkdir "$run/source"
cp --parents "$exp"/{benchmark.hpp,span.cpp,span.sh} \
  "$core/src"/{temporal_visibility,reversible_voxel_map,selection_and_zupt}.cpp \
  "$core/include/embodied_navigation/unified_map_core"/{temporal_visibility,reversible_voxel_map,selection_and_zupt}.hpp "$run/source"
git status --short --untracked-files=all > "$run/status.txt"
git branch --show-current > "$run/branch.txt"
git rev-parse HEAD > "$run/commit.txt"
cd "$run"
TMPDIR="$run" g++ -std=c++17 -O3 -pipe -I/usr/include/eigen3 -I"source/$core/include" \
  "source/$exp/span.cpp" "source/$core/src/"{temporal_visibility,reversible_voxel_map,selection_and_zupt}.cpp \
  -o span
./span
python3 -B - <<'PY'
import csv
import hashlib
import json
from pathlib import Path
import subprocess

rows = list(csv.DictReader(Path('span.csv').read_text().splitlines()))
diag = list(csv.DictReader(Path('spectrum.csv').read_text().splitlines()))
assert len(rows) == 44 and len(diag) == 132
for start in range(0, len(rows), 4):
    block = rows[start:start+4]
    assert [r['arm'] for r in block] == ['causal','joint_1','joint_2','joint_3']
    for keys in ['ss sd su','ds dd du']:
        assert len({sum(int(r[k]) for k in keys.split()) for r in block}) == 1
    for row in block:
        assert int(row['centers']) == 9
        assert all(int(row[k]) <= int(block[0][k]) for k in ['ds','ss'])
        assert sorted(int(d['seed']) for d in diag if (d['arm'], d['scene']) ==
                      (row['arm'], row['scene'])) == [17,42,87]
sources = {str(p): hashlib.sha256(p.read_bytes()).hexdigest() for p in Path('source').rglob('*') if p.is_file()}
manifest = dict(branch=Path('branch.txt').read_text().strip(), commit=Path('commit.txt').read_text().strip(),
                changes=Path('status.txt').read_text(), frozen_sources_sha256=sources,
                compiler=subprocess.getoutput('g++ --version | head -1'),
                inputs='合成首回波，无实包，外参恒等，世界系米，10 Hz 纳秒时间戳',
                truth='模拟射线首个命中的表面类别和法向，仅供评分',
                verification='共同中心帧、真值分母、逐种子弱向记录齐全，步长 1 与既有交集逐点一致',
                results=['span.csv','spectrum.csv'], report='experiments/temporal-visibility/SPAN.md',
                reproduce='bash experiments/temporal-visibility/span.sh',
                backup='数据卷本次运行目录 source/ 冻结全部输入，可重建', status='completed')
Path('manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
PY
cat span.csv
