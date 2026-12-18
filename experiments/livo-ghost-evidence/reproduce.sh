#!/usr/bin/env bash
# 从已有开发集的冻结回放复算证据，不启动前端。需要显式给出联合评分源码和新运行名。
set -euo pipefail
source_tree=$(realpath "${1:?请给出联合评分工作树}")
name=${2:?请给出新的运行名}
case "$name" in */*|.|..) echo '运行名不能是路径' >&2; exit 2 ;; esac
PROJECT_DATA_ROOT=$(sed -n 's/^PROJECT_DATA_ROOT=//p' .env.local)
runs="${PROJECT_DATA_ROOT:?缺数据根}/embodied-navigation/runs"
joint="$runs/livo-joint-frontend/20261216-closed-loop"
frontend="$runs/livo-ghost-frontend/20261216-causal"
auxiliary="$runs/livo-replay-evidence/20261216-sensors"
out="$runs/livo-ghost-evidence/$name"
report=experiments/livo-ghost-evidence
findmnt -T "$runs"
df -h "$runs"
mkdir "$out"
mkdir "$out"/{cache,tests,protocol}
cp "$report"/{PROTOCOL,EVENTS,REVISIT,SUPPLEMENT,PAIRED}.md "$out/protocol/"
sha256sum "$report"/{PROTOCOL,EVENTS,REVISIT,SUPPLEMENT,PAIRED}.md > "$out/protocol/check.sha256"
date --iso-8601=seconds > "$out/protocol/replay_at.txt"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 PYTHONPATH=src
export TMPDIR="$out/tests" MPLCONFIGDIR="$out/cache"
query=(--source-tree "$source_tree" --auxiliary "$auxiliary")
score_history() {
    python3 -B scripts/audit_livo_ghost_evidence.py --joint "$joint" --cpu "$cpu" --sequence "$seq" "$@"
}
score_measurements() {
    local panel="$1" base="$2" sample="$3"
    python3 -B scripts/check_livo_ghost_holdout.py "${query[@]}" --joint "$joint" \
        --panel "$panel/$cpu/$seq" --sample "$sample" --destination "$base/$cpu/$seq/$sample"
}
for seq in Dynamic01 Dynamic03 Corridor02 Hilti_Exp18; do
    cpu=P
    if [[ "$seq" == Hilti_Exp18 ]]; then cpu=E; fi
    score_history --arms 00O --samples deciles centers all --destination "$out/reference"
    for cpu in P E; do
        score_history --samples deciles all --destination "$out/panels"
        for sample in deciles all; do
            score_measurements "$out/panels" "$out/holdout" "$sample"
        done
        probe=orig-P
        if [[ "$cpu" == E ]]; then probe=raw; fi
        score_history --arms 00O --samples deciles all --reuse "$out" \
            --recorded "$joint/$probe/$seq/00O" --destination "$out/recorded"
        score_measurements "$out/recorded" "$out/recorded-holdout" all
    done
done
cpu=P
for seq in Dynamic01 Dynamic03 Corridor02; do
    trials=(dev2-guarded-P dev2-temporal-P dev2-groups-P dev2-views-P)
    if [[ "$seq" == Dynamic01 ]]; then
        trials=(dev-guarded-P dev-temporal-P dev2-groups-P dev2-views-P)
    fi
    for trial in "${trials[@]}"; do
        dest="$out/candidates/$trial"
        folder="$frontend/$trial/$seq/00O"
        score_history --arms 00O --samples deciles all --reuse "$out" \
            --candidate "$folder" --destination "$dest/panels"
        for sample in deciles all; do
            score_measurements "$dest/panels" "$dest/holdout" "$sample"
        done
        python3 -B scripts/check_livo_retired_events.py "${query[@]}" --folder "$folder" \
            --sequence "$seq" --destination "$dest/events/$cpu/$seq"
    done
done
python3 -B scripts/plot_livo_ghost_geometry.py "${query[@]}" --results "$out"
summary=(--results "$out" --source-tree "$source_tree" --frontend "$frontend")
python3 -B scripts/summarize_livo_ghost_evidence.py "${summary[@]}" --destination "$out/summary"
python3 -B scripts/summarize_livo_ghost_evidence.py "${summary[@]}" --paired-only --destination "$out/paired"
bash "$report/seal.sh" "$out" "$source_tree"
