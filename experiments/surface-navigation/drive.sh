#!/usr/bin/env bash
# 一次运行一个 ROS 域和一台 Isaac 仿真。控制器仅由仓库原生启动器启动。
set -eo pipefail
if (( $# != 10 )); then
    echo "用法: $0 工作目录 任务名 ROS域 控制源 实测来源 冻结地图 退化保护工作树 原生构建 SCAN安装 时长" >&2
    exit 2
fi
root=$1
mission=$2
export ROS_DOMAIN_ID=$3 BUILD_PREFIX=$8 SPEED_MPS=0.70 DURATION_SIM_S=${10}
unset PRIOR_MAP
scan=$9
inputs="$root/$mission-input"
[[ -d "$root" && ! -e "$root/$mission" && ! -e "$inputs" ]] || exit 2
findmnt -T "$root" -no SOURCE,FSTYPE
df -h "$root"
source /opt/ros/jazzy/setup.bash
export ROS_LOG_DIR="$root/logs/$mission-ros"
export PYTHONPATH="$PWD/src:$BUILD_PREFIX/install/ros/lib/python3.12/site-packages:$PYTHONPATH"
export LD_LIBRARY_PATH="$BUILD_PREFIX/install/ros/lib:$LD_LIBRARY_PATH"
export AMENT_PREFIX_PATH="$BUILD_PREFIX/install/ros:$AMENT_PREFIX_PATH"
mkdir "$inputs"
printf '%s\n' "$ROS_DOMAIN_ID" > "$inputs/domain.txt"
git rev-parse HEAD > "$inputs/revision.txt"
git status --short > "$inputs/status.txt"
git diff HEAD --binary > "$inputs/mission.patch"
git ls-files --others --exclude-standard -z -- src scripts experiments/surface-navigation \
    experiments/isaac-robot-reconstruction tests/unit/test_surface_navigation.py \
    | tar -czf "$inputs/additions.tar.gz" --null -T -
sha256sum "$BUILD_PREFIX/install/ros/lib/libfast_livo2_core.so" "$scan/lib/scan_planner/scan_planner_node" > "$inputs/native.sha256"
python3 -B - "$inputs" "$4" "$5" "$6" "$7" "${10}" <<'PY'
from pathlib import Path
import sys

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from embodied_navigation.simulation.dynanav.pct_scan_worker import scan_source_digest

out, control, source, model, guard, duration = sys.argv[1:]
mount = load_json(Path(source)/"replication"/"sensors"/"mount.json")
revision = load_json(Path(model)/"models"/"ABC"/"layers.json")["revision"]
atomic_write_json(Path(out)/"surface.json", dict(control=control, revision=revision, source=source,
                  model=model, guard=guard, mount=mount, scan_digest=scan_source_digest(),
                  sensor_writer="experiments/surface-navigation/sensor_writer.xml"), indent=2)
atomic_write_json(Path(out)/"profile.json", dict(reference_depth_frames=int(float(duration)*10), interactive_pause=True))
PY
export ROS_LOCALHOST_ONLY=1
rx="$PWD/configs/simulation/dynanav/observer_udp_rx4m.xml"
topics=(/clock /dynanav/camera /dynanav/camera_info /dynanav/imu /dynanav/lidar_rtx/complete_scan
        /dynanav/rtx_livo/post_vio_odometry /dynanav/rtx_livo/aft_mapped_to_init
        /dynanav/backend/corrected_odometry /dynanav/backend/status
        /dynanav/surface/anchor /dynanav/surface/tracking /dynanav/surface/inertial)
FASTRTPS_DEFAULT_PROFILES_FILE="$rx" ros2 bag record -o "$inputs/bag" -s mcap \
    --storage-preset-profile zstd_fast --disable-keyboard-controls --topics "${topics[@]}" >"$inputs/bag.log" 2>&1 &
bag=$!
FASTRTPS_DEFAULT_PROFILES_FILE="$rx" python3 .agents/skills/dynanav-explore/scripts/record_current_lio_cloud.py \
    --run-id "$mission" --output-dir "$inputs/cloud" --budget-wall-s 5400 --save-every-wall-s 5 >"$inputs/cloud.log" 2>&1 &
viewer=$!
end_inputs() {
    local status=$? bag_status reader_status
    set +e
    if kill -0 "$bag" 2>/dev/null; then kill -TERM "$bag"; fi
    mkdir -p "$inputs/cloud"
    touch "$inputs/cloud/stop_recorder"
    wait "$bag"
    bag_status=$?
    echo "$bag_status" > "$inputs/bag.rc"
    wait "$viewer"
    reader_status=$?
    echo "$reader_status" > "$inputs/cloud.rc"
    df -h "$root"
    if (( status )); then exit "$status"; fi
    if (( bag_status )); then exit "$bag_status"; fi
    exit "$reader_status"
}
trap end_inputs EXIT
sleep 1
kill -0 "$bag" "$viewer"
DYNANAV_RECORD_RELIABLE=1 FASTLIVO_REPLAY_RELIABLE=1 flock -n /dev/shm/embodied-navigation-gpu-all.lock \
    bash scripts/run_dynanav_native_exploration.sh "$root/$mission" --scan-prefix "$scan" \
        --experiment-config "$inputs/profile.json" --surface-profile "$inputs/surface.json"
