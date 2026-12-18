#!/usr/bin/env bash
# 在几何实验工作树根执行。调用现有 00O 数据与只读评分器，不发起前端回放。
set -euo pipefail
joint_tree="${1:?需要联合工作树或其最小评分代码副本}"
run_id="${2:?需要数据卷上的全新运行标识}"
performance="${3:-5,6}"
efficiency="${4:-14,15}"
project="$(sed -n 's/^PROJECT_DATA_ROOT=//p' .env.local)/embodied-navigation"
joint="$project/runs/livo-joint-frontend/20261216-closed-loop"
sensors="$project/runs/livo-replay-evidence/20261216-sensors"
matrix="$joint/matrix"
out="$project/runs/livo-temporal-ghost-geometry/$run_id"
test -f "$project/AGENTS.md"
test -f "$joint/render.so"
test -f "$joint_tree/src/embodied_navigation/localization_mapping/livo_research/map_query.py"
findmnt -T "$project"
df -h "$project"
mkdir "$out"
mkdir "$out/tmp"
export TMPDIR="$out/tmp" MPLCONFIGDIR="$out/matplotlib"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src
for sequence in Dynamic01 Dynamic03 Corridor02 Hilti_Exp18; do
    cpu="${performance##*,}"
    if [[ "$sequence" == Hilti_Exp18 ]]; then cpu="${efficiency##*,}"; fi
    taskset -c "$cpu" python3 -B scripts/eval_temporal_ghost.py \
        "$matrix" "$out" "$sequence" > "$out/$sequence.log"
    for flags in '' '--additional'; do
        taskset -c "$cpu" python3 -B scripts/eval_temporal_ghost_holdout.py \
            "$joint_tree" "$joint" "$sensors" "$out" "$sequence" ${flags:+"$flags"}
    done
done
taskset -c "${performance##*,}" python3 -B scripts/profile_temporal_ghost.py "$matrix" "$out" long
taskset -c "$performance" python3 -B scripts/profile_temporal_ghost.py "$matrix" "$out" performance
taskset -c "$efficiency" python3 -B scripts/profile_temporal_ghost.py "$matrix" "$out" efficiency
taskset -c "${performance##*,}" python3 -B scripts/summarize_temporal_ghost.py "$matrix" "$out" --figures
python3 -B -m unittest discover -s tests/unit -p test_temporal_ghost.py -v > "$out/tests.log" 2>&1
python3 -B -m unittest discover -s tests/unit -p test_architecture_guards.py -v > "$out/guards.log" 2>&1
git rev-parse HEAD > "$out/source.sha"
git status --short --branch > "$out/status.txt"
find "$out" -type f \( -name '*.npz' -o -name '*.json' -o -name '*.png' \) -print0 \
    | sort -z | xargs -0 sha256sum > "$out/results.sha256"
