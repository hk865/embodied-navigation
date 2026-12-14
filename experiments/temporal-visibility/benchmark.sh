#!/usr/bin/env bash
# 实验目录只保存定义。编译文件、结果表与收据一律进入独立数据卷。
set -eo pipefail
repo=$(git -C "$(dirname "$0")" rev-parse --show-toplevel)
source "$repo/.env.local"
set -u
data="$PROJECT_DATA_ROOT/embodied-navigation"
findmnt -T "$data"
df -h "$data"
test "$#" -le 1
if [[ $# == 1 ]]; then
  set -- "$(realpath -e "$1")"
fi
mkdir -p "$data/runs/temporal-visibility"
run=$(mktemp -d "$data/runs/temporal-visibility/geometry-$(date -u +%Y%m%dT%H%M%SZ)-XXXXXX")
echo "$run"
# 冻结影响本次构建的文件，确保并行开发期间可精确核查。
cd "$repo"
path=src/embodied_navigation/localization_mapping/unified_map_core
dest=experiments/temporal-visibility
mkdir "$run/source"
cp --parents "$dest"/benchmark.{cpp,hpp,sh} \
  "$path/src"/{temporal_visibility,reversible_voxel_map,selection_and_zupt}.cpp \
  "$path/include/embodied_navigation/unified_map_core"/{temporal_visibility,reversible_voxel_map,selection_and_zupt}.hpp "$run/source"
git status --short --untracked-files=all > "$run/status.txt"
git rev-parse HEAD > "$run/commit.txt"
cd "$run"
core="source/$path"
exp="source/$dest"
TMPDIR="$run" g++ -std=c++17 -O3 -pipe -I/usr/include/eigen3 -I"$core/include" \
  "$exp/benchmark.cpp" "$core/src/"{temporal_visibility,reversible_voxel_map,selection_and_zupt}.cpp \
  -o benchmark
./benchmark "$@"
python3 -B - "$repo" "$data" "$@" <<'PY'
import csv
import hashlib
import json
from pathlib import Path
import subprocess
import sys

repo, data = map(Path, sys.argv[1:3])
def git(*args):
    return subprocess.check_output(['git', '-C', repo, *args], text=True).strip()

def digest(path):
    result = hashlib.sha256()
    with path.open('rb') as f:
        for block in iter(lambda: f.read(1 << 20), b''):
            result.update(block)
    return result.hexdigest()

source_tree = Path('source')
core = source_tree / 'src/embodied_navigation/localization_mapping/unified_map_core'
exp = source_tree / 'experiments/temporal-visibility'
files = [exp / 'benchmark.cpp', exp / 'benchmark.hpp', exp / 'benchmark.sh', *core.rglob('*.cpp'), *core.rglob('*.hpp')]
frozen = {str(f.relative_to(source_tree)): digest(f) for f in files}
source = Path(sys.argv[3]) if len(sys.argv) > 3 else None
if source is not None:
    frozen[str(source.relative_to(data) if data in source.parents else source.name)] = digest(source)
scores = list(csv.DictReader(Path('geometry.csv').read_text().splitlines()))
for start in range(0, len(scores), 4):
    rows = scores[start:start+4]
    assert [r['arm'] for r in rows] == ['causal','window','joint','endpoints']
    for keys in ['ss sd su','ds dd du','raw_s raw_d raw_u','tested_s tested_d tested_u','repeat_s repeat_d repeat_u']:
        assert len({sum(int(r[k]) for k in keys.split()) for r in rows}) == 1
    assert len({r['centers'] for r in rows}) == 1
    assert len({r['holdout'] for r in rows}) == 1
    for category in ['ss', 'ds', 'raw_s']:
        a,b,j,e = [int(r[category]) for r in rows]
        assert e <= j <= min(a,b)
manifest = dict(branch=git('branch','--show-current'), commit=Path('commit.txt').read_text().strip(),
                changes=Path('status.txt').read_text(), frozen_sources='source/',
                compiler=subprocess.getoutput('g++ --version | head -1'), inputs_sha256=frozen,
                input='synthetic' if not source else 'synthetic + pre-registered scans',
                calibration='合成恒等外参。预录点云与原点已在同一局部坐标系，标定沿用采集端。',
                time='合成 10 Hz，预录使用扫描纳秒戳', truth='合成射线类别，实包无逐点真值',
                results=['geometry.csv','spectrum.csv'], report='experiments/temporal-visibility/GEOMETRY.md',
                reproduce='bash experiments/temporal-visibility/benchmark.sh [scans.bin]',
                verification='逐场景四臂中心帧、真值与重复性类别总数一致',
                backup='合成可重建，原始录包、配置与实包输入留在数据卷', status='completed')
Path('manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
PY
cat geometry.csv
