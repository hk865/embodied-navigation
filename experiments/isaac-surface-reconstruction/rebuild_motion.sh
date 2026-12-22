#!/usr/bin/env bash
# 在新目录里只用入选的激光与彩色图重建。参数依次是解释器、输入、输出、网格间距、简化比例和局部帧数。
set -euo pipefail
py=$1
src=$2
dst=$3
pitch=$4
ratio=$5
window=$6
code=$(dirname "$(realpath "$0")")
export PYTHONPATH="$code/../../src:$code:${PYTHONPATH:-}"
findmnt -T "$(dirname "$dst")"
df -h "$(dirname "$dst")"
mkdir "$dst"
"$py" -B - "$src" "$dst/raw" <<'PY'
from pathlib import Path
import sys
import shutil
from observations import Training

original, output = map(Path, sys.argv[1:])
keys = Training.open(original).keys
output.mkdir()
for key in ("training", "sweeps", "stamps"):
    shutil.copyfile(original/(key+".json"), output/(key+".json"))
for folder, ext in (("laser", ".npz"), ("rgb", ".png")):
    (output/folder).mkdir()
    for key in keys:
        file = Path(folder)/(key+ext)
        shutil.copyfile(original/file, output/file)
PY
for name in raw local final
do
    if [ "$name" != raw ]
    then
        "$py" -B "$code/sweep_alignment.py" "$dst/raw" "$poses/thin.json" "$dst/$name" --window "$window"
    fi
    poses="$dst/poses_$name"
    "$py" -B "$code/pose_loop.py" "$dst/$name" "$poses"
    "$py" -B "$code/plane_feedback.py" "$dst/$name" "$poses"
done
"$py" -B "$code/reconstruct.py" "$dst/final" "$dst/geometry" --poses "$poses/thin.json" --pitch "$pitch" --sensor laser
"$py" -B "$code/surface_adjust.py" "$dst/final" "$dst/geometry" "$dst/adjust" --poses "$poses/thin.json" --ratio "$ratio"
