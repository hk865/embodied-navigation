#!/usr/bin/env bash
# 单一根目录复现。只有通过冻结模型与掩码哈希核对后才执行干预。
set -eo pipefail
m=experiments/livo-plane-joint
e=experiments/livo-value-evidence
x=src/embodied_navigation/localization_mapping/_cpp/livo_experiment
source "$e/env.sh"
u="$data/runs/livo-plane-joint/${1:?请给出新的运行编号}"
old=${2:-"$data/runs/livo-revisit-weight/20261217-plane-quality"}
findmnt -T "$data"
df -h "$data"
[[ "$1" != */* ]] && test -f "$old/models/scores.json" || exit 1
mkdir -p "$data/runs/livo-plane-joint"
mkdir "$u" "$u/masks"
git rev-parse HEAD > "$u/reproduction.sha"
if [[ -n "$3" ]]; then
    cp "$3"/{Dynamic01.npz,Dynamic03.npz,detector.json} "$u/masks/"
else
    "$data/envs/vision-tools/bin/python" -B "$m/people.py" "$data" --out "$u/masks"
fi
python3 -B - "$u/masks" "$old/models" <<'PY'
import hashlib,json,sys
from pathlib import Path
m,p=map(Path,sys.argv[1:])
for seq in ("Dynamic01","Dynamic03"):
    for path,expected in ((m/(seq+".npz"),json.loads((m/"detector.json").read_text())[seq]["sha256"]),
                          (p/(seq+".txt"),json.loads((p/"scores.json").read_text())["results"][seq]["model_sha256"])):
        if hashlib.sha256(path.read_bytes()).hexdigest()!=expected:
            raise ValueError(path)
PY
g++ -std=c++17 -O3 -fPIC -shared "$x/render_leaves.cpp" -o "$u/render.so"
bash "$e/build.sh" "$u/base" 4
bash "$m/build.sh" "$u/base"
bash "$m/capture.sh" "$u"
python3 -B "$m/labels.py" "$u"
bash "$m/returns.sh" "$u"
bash "$e/build.sh" "$u/combined" 4
bash "$m/build_joint.sh" "$u/combined"
bash "$m/joint.sh" "$u" "$old"
python3 -B "$m/labels.py" "$u" --approach
bash "$m/returns.sh" "$u" --approach
for seq in Dynamic01 Dynamic03; do
    for group in R S J N; do
        PYTHONPATH=src python3 -B "$m/evaluate.py" "$data" "$u" "$seq" "$group"
    done
done
PYTHONPATH=src python3 -B "$m/audit.py" "$u"
