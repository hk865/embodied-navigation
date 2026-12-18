#!/usr/bin/env bash
# 在主题工作树中运行，先加载本机 ROS 2 Jazzy 及 rosbags 的 Python 运行环境。
set -eo pipefail
source .env.local
run_id="${1:?请传新的数据卷实验目录名}"
if [[ ! "$run_id" =~ ^[a-zA-Z0-9][a-zA-Z0-9_-]*$ ]]; then
    echo "实验目录名不合法" >&2
    exit 2
fi
data="${PROJECT_DATA_ROOT:?}/embodied-navigation"
raw="$PROJECT_DATA_ROOT/SLAM/M3DGR"
ref="$data/cache/slam_baselines/M3DGR_Dynamic01"
caldir="$data/runs/20261213-verified-map-e2e-validation/m3dgr_cross_calib"
hil="$data/runs/pose-information-budget/20261216-mars-hk01/audit/hilti"
mt="$data/runs/unified-map-live-frontend/m3dgr_d01/baseline_fast_livo2_livo"
hb="exp18_corridor_lower_gallery_2"
prior="$data/runs/livo-replay-evidence/20261216-sensors"
run="$data/runs/livo-replay-evidence/$run_id"
hs="$run/Hilti_Exp18"
findmnt -T "$data"
df -h "$data"
mountpoint -q "$(findmnt -T "$data" -no TARGET)" && [[ "$(findmnt -T "$data" -no TARGET)" != "/" ]] || exit 2
mkdir "$run"
mkdir "$run/tmp" "$run/log" "$hs"
export PYTHONPATH="$PWD/src:${PYTHONPATH:-}" TMPDIR="$run/tmp" ROS_HOME="$run/tmp" ROS_LOG_DIR="$run/log"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
python3 -B -c 'import cv2, rosbags, rosbag2_py, scipy, yaml'
cp -r "$prior/Hilti_Exp18/calibration" "$hs/"
python3 -B scripts/prepare_livo_replay.py "$raw/Dynamic01.bag" "$run/verify-Dynamic01" \
    --reference "$ref/sensors_livo_10hz_mcap"
for name in Dynamic02 Corridor02; do
    python3 -B scripts/prepare_livo_replay.py "$raw/$name.bag" "$run/M3DGR_$name"
    python3 -B scripts/prepare_livo_replay.py "$raw/$name.bag" "$run/verify-$name" \
        --reference "$run/M3DGR_$name/sensors_livo_10hz_mcap"
done
cp "$raw/Dynamic02.txt" "$run/M3DGR_Dynamic02/gt.tum"
python3 -B scripts/prepare_hilti_replay.py --bag "$hil/$hb.bag" --cache "$hil/extracted/full" \
    --calibration "$hs/calibration" --template "$mt" --output "$hs"
python3 -B scripts/audit_livo_references.py --m3dgr "$raw" --dynamic-cache "$ref" \
    --outdoor-cache "$data/cache/slam_baselines/M3DGR_Dynamic03" --mount "$caldir/dynamic02_vrpn_calib.json" \
    --hilti-cache "$hil/extracted/full" --hilti-calibration "$hs/calibration" --run "$run"
python3 -B scripts/prepare_avia_holdout.py "$raw" "$run" Dynamic01 Dynamic03 Corridor02 Dynamic02
python3 -B scripts/audit_livo_depth.py "$raw" "$run"
python3 -B scripts/audit_hilti_timing.py --bag "$hil/$hb.bag" --cache "$hil/extracted/full" \
    --calibration "$hs/calibration" --output "$hs"
python3 -B "experiments/livo-replay-evidence/checksums.py" "$data" "$run" "$raw" "$hil" "$caldir" "$mt"
