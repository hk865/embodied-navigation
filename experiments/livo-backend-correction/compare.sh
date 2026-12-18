#!/usr/bin/env bash
# 在仓库根启动。每组物化独立配置，所有优化和评分使用相同的基线工具。
set -euo pipefail
source_run="${1:?需要指定原始采集目录}"
out="${2:?需要指定独立输出目录}"
phase="${3:-arms}"
case "$phase" in
    arms) names=(graph loop ba both) ;;
    terminal) names=(graph loop) ;;
    *) echo "invalid phase $phase" >&2; exit 2 ;;
esac
config=configs/localization_mapping/slam_combined_lidar_gravity_ba.json
export PYTHONPATH="$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export XDG_CACHE_HOME="$out/cache" TMPDIR="$out/tmp"
mkdir -p "$out/tmp"
mkdir "$out/$phase"
python3 - "$config" "$source_run" "$out/$phase" "${names[@]}" <<'PY'
import json
import os
import pathlib
import sys

from embodied_navigation.localization_mapping.backend.accel import get_accel_status

assert get_accel_status()[0], get_accel_status()
config, source, target = map(pathlib.Path, sys.argv[1:4])
n = len(json.loads((source / "map/map.json").read_text())["keyframes"])
for name in sys.argv[4:]:
    cfg = json.loads(config.read_text())
    cfg["planar_ba_enabled"] = name in ("ba", "both")
    if name in ("graph", "ba"):
        cfg["exclude_recent"] = n
    if target.name == "terminal":
        cfg.update(planar_ba_enabled=True, planar_ba_every=0, planar_ba_global_every=0)
    (target / f"{name}.json").write_text(json.dumps(cfg, indent=2) + "\n")
(target / "cpu.txt").write_text("\n".join(map(str, sorted(os.sched_getaffinity(0)))) + "\n")
PY
mapfile -t cores < "$out/$phase/cpu.txt"
pids=()
for name in "${names[@]}"; do
    core="${cores[${#pids[@]} % ${#cores[@]}]}"
    taskset -c "$core" python3 -B scripts/eval_slam_backend.py \
        --map-dir "$source_run/map" --truth "$source_run/capture/truth_scoring_stream.jsonl" \
        --preflight-json "$source_run/observer/preflight.json" --config "$out/$phase/$name.json" \
        --output-dir "$out/$phase/$name" > "$out/$phase/$name.log" 2>&1 &
    pids+=("$!")
done
rc=0
for pid in "${pids[@]}"; do wait "$pid" || rc=1; done
exit "$rc"
