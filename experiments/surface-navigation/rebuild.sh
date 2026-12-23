#!/usr/bin/env bash
# 使用同一批激光束分别重建，评分文件只能在网格封存后打开。
set -euo pipefail
out=$1
step=$2
shift 2
u=experiments/isaac-surface-reconstruction
for arm in "$@"; do
    source_dir="$out/measured/$arm"
    model="$out/models/$arm"
    poses="$source_dir/camera.json"
    case "$step" in
        field)
            mkdir -p "$model"
            flock /dev/shm/embodied-navigation-gpu-all.lock python -B "$u/reconstruct.py" "$source_dir" \
                "$model/field" --poses "$poses" --sensor laser --pitch .03 ;;
        fit|rays)
            extra=()
            if [[ "$step" == rays ]]; then extra=(--continuity 0); fi
            python -B "$u/surface_adjust.py" "$source_dir" "$model/field" "$model/$step" \
                --poses "$poses" --ratio .25 "${extra[@]}"
            if [[ "$step" == rays ]]; then
                python -B - "$model" <<'PY'
from pathlib import Path
import sys
import numpy as np

root = Path(sys.argv[1])
with np.load(root/"fit/compact.npz") as ref, np.load(root/"rays/compact.npz") as other:
    for key in ("vertices", "faces"):
        np.testing.assert_array_equal(other[key], ref[key])
PY
            fi ;;
        appearance)
            look="$out/appearance/$arm"
            exposure="$source_dir/exposure.json"
            (
                flock 8
                python -B "$u/bind_disks.py" "$source_dir" "$model/fit/refined.npz" "$look" \
                    --poses "$exposure" --spacing .019
                python -B "$u/texture_atlas.py" "$source_dir" "$look" "$exposure" "$look/baked" --spacing .0069
            ) 8>/dev/shm/embodied-navigation-gpu-all.lock
            python -B "$u/atlas_filter.py" "$look/baked" "$look/filtered"
            python -B "$u/export_scene.py" "$look/delivery" --binding "$look" --atlas "$look/filtered" ;;
        score)
            python -B "$u/assessment.py" "$out/scoring/synchronized" "$out/comparison/$arm" \
                "$model/field/surface.npz" "$model/fit/refined.npz" --step 2 ;;
        *) exit 2 ;;
    esac
done
