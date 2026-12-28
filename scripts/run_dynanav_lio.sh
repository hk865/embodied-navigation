#!/usr/bin/env bash
# Start an isolated RGB-D or explicit RTX LiDAR/IMU observer. Never starts a simulator.
set -euo pipefail

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_dir=$(CDPATH= cd -- "$script_dir/.." && pwd -P)
builtin source "$script_dir/dynanav_lio_options.bash"
if [[ -n ${PROJECT_DATA_ROOT:-} ]]; then
    project_data="${PROJECT_DATA_ROOT%/}/embodied-navigation"
elif [[ -n $binary_prefix ]]; then
    project_data=$(dirname -- "$(dirname -- "$(realpath -m -- "$binary_prefix")")")
else
    printf 'Set PROJECT_DATA_ROOT or pass --binary-prefix explicitly.\n' >&2
    exit 2
fi
binary_prefix=${binary_prefix:-"$project_data/build_cache/dynanav_post_vio_20261109T052245Z"}
dependency_prefix=${dependency_prefix:-"$project_data/build_cache/native_validation_20261108T124116Z/project/install/ros"}
binary_prefix=$(realpath -m -- "$binary_prefix")
dependency_prefix=$(realpath -m -- "$dependency_prefix")
install_prefix="$binary_prefix/install/ros"
runner="$install_prefix/lib/fast_livo2_ros/fastlivo_mapping"
core="$install_prefix/lib/libfast_livo2_core.so"
config_dir=${config_dir:-"$repo_dir/configs/simulation/dynanav"}
parameters="$config_dir/fastlivo_${mode}.yaml"
camera="$config_dir/camera_rgbd.yaml"
sensor_parameters=""
if [[ $lidar_topic == /dynanav/lidar_rtx ]]; then
    sensor_parameters="$config_dir/fastlivo_rtx_os1_32.yaml"
fi
if [[ -n $parameter_override ]]; then
    [[ -f $parameter_override && -r $parameter_override ]] || { printf 'Unreadable parameter override: %s\n' "$parameter_override" >&2; exit 2; }
    parameter_override=$(realpath -- "$parameter_override")
fi
[[ -r /opt/ros/jazzy/setup.bash ]] || { printf 'Missing ROS Jazzy setup.bash\n' >&2; exit 2; }
# ROS setup scripts do not promise compatibility with nounset.
set +u
source /opt/ros/jazzy/setup.bash
set -u
export LD_LIBRARY_PATH="$install_prefix/lib:$dependency_prefix/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export AMENT_PREFIX_PATH="$install_prefix:$dependency_prefix${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
export ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-91}

preflight_status=0
preflight_json=$(python3 -B "$script_dir/dynanav_lio_checks.py" preflight "$runner" "$core" "$parameters" "$camera" "$dependency_prefix" "$parameter_override" "$mode" "$capture_result" "$camera_blackboard" "$observer_namespace" "$lidar_topic" "$script_dir" "$observer_transport" "$observer_transport_source" "$sensor_parameters") || preflight_status=$?
printf '%s\n' "$preflight_json"
((preflight_status == 0)) || exit "$preflight_status"
if $check_only; then
    exit 0
fi
[[ -n $output_dir ]] || { printf 'A new --output-dir is required.\n' >&2; exit 2; }
[[ ! -e $output_dir && ! -L $output_dir ]] || { printf 'Output already exists: %s\n' "$output_dir" >&2; exit 2; }
output_dir=$(realpath -m -- "$output_dir")
project_data=$(realpath -m -- "$project_data")
case "$output_dir/" in
    "$project_data/"*) ;;
    *) printf 'Output must be under project data root: %s\n' "$project_data" >&2; exit 2 ;;
esac
mkdir -p -- "$(dirname -- "$output_dir")"
mkdir -- "$output_dir"
# 只在本启动器内导出，且位于只读 --check 返回之后。
# 不要把此 profile 导出到 supervisor 或 publisher 的环境。
selected_profile=$(python3 -c 'import json,sys; print(json.loads(sys.argv[1])["observer_transport"]["profile"] or "")' "$preflight_json")
if [[ -n $selected_profile ]]; then
    export FASTRTPS_DEFAULT_PROFILES_FILE="$selected_profile"
fi
export DEMO_RUN_DIR="$output_dir"
export ROS_LOG_DIR="$output_dir/ros_logs"
# 逐点诊断没有容量上界。正式采集只留日志和状态。
unset FASTLIVO_DIAGNOSTIC_DIR
export FASTLIVO_PIPELINE_MODE=serial
export FASTLIVO_SERIAL_IMU_PRIORITY=0
mkdir -- "$ROS_LOG_DIR"
printf '%s\n' "$preflight_json" >"$output_dir/preflight.json"

command=("${mapper_task[@]}" "$runner" --ros-args --params-file "$parameters")
calibration_file=""
if [[ $mode == livo ]]; then
    calibration_file="$output_dir/capture_calibration.yaml"
    python3 - "$calibration_file" "$preflight_json" <<'PY'
import json
from pathlib import Path
import sys
import yaml

calibration = json.loads(sys.argv[2])["camera_calibration"]["parameters"]
Path(sys.argv[1]).write_text(yaml.safe_dump({"/**": {"ros__parameters": calibration}}, sort_keys=False))
PY
    command+=(--params-file "$camera")
fi
if [[ -n $sensor_parameters ]]; then
    command+=(--params-file "$sensor_parameters")
fi
if [[ -n $parameter_override ]]; then
    command+=(--params-file "$parameter_override")
fi
if [[ $mode == livo ]]; then
    command+=(--params-file "$calibration_file")
fi
command+=(-r "__node:=dynanav_${mode}_observer" -r "__ns:=$observer_namespace")
# Keep every native absolute output in the observer namespace, including the
# MAVROS pose output. Explicit --slam-reference may consume isolated odometry.
for topic in cloud_registered_full cloud_registered visualization_marker cloud_visual_sub_map_before \
             cloud_effected Laser_map aft_mapped_to_init path planner_normal voxels dyn_obj \
             dyn_obj_removed dyn_obj_dbg_hist mavros/vision_pose/pose rgb_img LIVO2/imu_propagate planes; do
    command+=(-r "/$topic:=$observer_namespace/$topic")
done
if [[ $lidar_topic != /dynanav/lidar_static ]]; then
    command+=(-r "/dynanav/lidar_static:=$lidar_topic")
fi
if [[ $mode == livo ]]; then
    command+=(-r "/post_vio_odometry:=$observer_namespace/post_vio_odometry"
              -r "/post_vio_odometry_status:=$observer_namespace/post_vio_odometry_status")
fi
if [[ $observer_namespace != /dynanav/lio_observer ]]; then
    command+=(-r "/tf:=$observer_namespace/tf")
fi
blackboard_command=("$camera_blackboard" --ros-args --params-file "$camera")
if [[ $mode == livo ]]; then
    blackboard_command+=(--params-file "$calibration_file" -r __node:=parameter_blackboard -r "__ns:=$observer_namespace")
fi
python3 -B "$script_dir/dynanav_lio_checks.py" launch "$output_dir" "$runner" "$core" "$parameters" "$dependency_prefix" "$parameter_override" "$mode" "$preflight_json" "$camera" "$calibration_file" "${command[@]}"
printf 'Starting %s observer; log: %s/runner.log\n' "$mode" "$output_dir" >&2

# Preserve legacy RGB-D LIO lifecycle. RTX LIO uses the same owned-process
# readiness handshake as LIVO so capture can wait for actual subscriptions.
if [[ $mode == lio && $lidar_topic != /dynanav/lidar_rtx ]]; then
    exec "${command[@]}" >"$output_dir/runner.log" 2>&1
fi

# Only PIDs created below belong to this launcher. Never use a process-name kill.
blackboard_pid=""
mapper_pid=""
cleanup_owned_children() {
    local status=$?
    trap - EXIT
    # Further cancellation must not abort cleanup or the terminal receipt.
    trap '' INT TERM
    for child in "$mapper_pid" "$blackboard_pid"; do
        [[ -n $child ]] || continue
        kill -TERM "$child" 2>/dev/null || true
    done
    local deadline=$((SECONDS + 5))
    while (( SECONDS < deadline )); do
        local alive=false
        for child in "$mapper_pid" "$blackboard_pid"; do
            [[ -n $child ]] || continue
            if kill -0 "$child" 2>/dev/null; then alive=true; fi
        done
        $alive || break
        sleep 0.1
    done
    for child in "$mapper_pid" "$blackboard_pid"; do
        [[ -n $child ]] || continue
        kill -KILL "$child" 2>/dev/null || true
        wait "$child" 2>/dev/null || true
    done
    python3 - "$output_dir" "$status" "$mapper_pid" "$blackboard_pid" <<'PYRECEIPT'
import json
from pathlib import Path
import sys
output = Path(sys.argv[1])
receipt = {"state": "stopped", "exit_code": int(sys.argv[2]),
           "mapper_pid": int(sys.argv[3]) if sys.argv[3] else None,
           "blackboard_pid": int(sys.argv[4]) if sys.argv[4] else None}
(output / "ready.json").unlink(missing_ok=True)
temporary = output / "shutdown.json.tmp"
temporary.write_text(json.dumps(receipt, indent=2) + "\n")
temporary.replace(output / "shutdown.json")
PYRECEIPT
    exit "$status"
}
trap cleanup_owned_children EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
if [[ $mode == livo ]]; then
"${blackboard_command[@]}" >"$output_dir/camera_parameters.log" 2>&1 &
blackboard_pid=$!
printf 'Waiting up to 10s for owned camera parameter service.\n' >&2
PYTHONPATH="$repo_dir/src${PYTHONPATH:+:$PYTHONPATH}" python3 - "$output_dir/camera_parameter_ready.json" "$preflight_json" <<'PY'
import sys
from embodied_navigation.localization_mapping.livo_launch import verify_camera
verify_camera(sys.argv)
PY
kill -0 "$blackboard_pid" 2>/dev/null || { printf 'Owned camera parameter server exited.\n' >&2; exit 1; }
fi
printf 'Starting mapper and verifying sensor subscriptions.\n' >&2
"${command[@]}" >"$output_dir/runner.log" 2>&1 &
mapper_pid=$!
# 溯源记录写在启动前，必须再等实际订阅就绪的原子回执，不能要求先有传感器帧。
python3 - "$output_dir" "$preflight_json" "$mapper_pid" "$blackboard_pid" <<'PYREADY'
import json
import os
from pathlib import Path
import sys
import time
import rclpy
from rclpy.node import NodeNameNonExistentError

output = Path(sys.argv[1])
preflight = json.loads(sys.argv[2])
pids = [int(pid) for pid in sys.argv[3:] if pid]
namespace = preflight["observer_namespace"]
name = "dynanav_" + preflight["mode"] + "_observer"
complete_scan_mode = preflight.get("complete_scan_watermark_requested", False)
if complete_scan_mode and not preflight.get("subscribed_lidar_topic"):
    raise SystemExit("complete scan readiness requires explicit subscribed_lidar_topic")
# Off mode deliberately keeps the original raw-topic lookup, including legacy
# internal preflight fixtures with no certified-subscription metadata.
lidar_subscription = (preflight["subscribed_lidar_topic"] if complete_scan_mode
                      else preflight["lidar_input_topic"])
expected = {lidar_subscription, "/dynanav/imu"}
if preflight["mode"] == "livo":
    expected.add("/dynanav/camera")
rclpy.init(args=[])
node = rclpy.create_node("dynanav_observer_readiness_check")
try:
    deadline = time.monotonic() + 10.0
    while time.monotonic() < deadline:
        for index, pid in enumerate(pids):
            role = "mapper" if index == 0 else "camera parameter server"
            log = "runner.log" if index == 0 else "camera_parameters.log"
            exited = f"owned {role} exited before sensor readiness (pid={pid}); see {output / log}"
            try:
                os.kill(pid, 0)
                # kill(0) also succeeds for a child waiting to be reaped; the
                # process can disappear between this call and the /proc read.
                stat = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            except (ProcessLookupError, FileNotFoundError):
                raise RuntimeError(exited) from None
            if stat[0] in ("Z", "X"):
                raise RuntimeError(exited)
        try:
            subscription_types = dict(node.get_subscriber_names_and_types_by_node(name, namespace))
        except NodeNameNonExistentError:
            subscription_types = {}
        subscriptions = set(subscription_types)
        # Certified ingress must expose its actual typed DDS subscription. Raw
        # mode keeps the original topic-set check with no new type requirement.
        typed_ready = (not complete_scan_mode
                       or set(subscription_types.get(lidar_subscription, []))
                       == {"dynanav_sensor_msgs/msg/CompleteLidarScan"})
        if expected <= subscriptions and typed_ready:
            receipt = {"state": "ready", "mapper_pid": pids[0],
                       "blackboard_pid": pids[1] if len(pids) > 1 else None,
                       "verified_sensor_subscriptions": sorted(expected),
                       "scope": "input subscriptions available; estimator not initialized"}
            temporary = output / "ready.json.tmp"
            temporary.write_text(json.dumps(receipt, indent=2) + "\n")
            temporary.replace(output / "ready.json")
            break
        rclpy.spin_once(node, timeout_sec=0.1)
    else:
        raise RuntimeError("mapper input subscriptions not ready within 10s")
except RuntimeError as error:
    raise SystemExit(str(error)) from None
finally:
    node.destroy_node()
    rclpy.shutdown()
PYREADY
status=0
if [[ -n $blackboard_pid ]]; then
    # Either owned process dying invalidates the observer, including exit 0.
    wait -n "$mapper_pid" "$blackboard_pid" || status=$?
else
    wait "$mapper_pid" || status=$?
fi
((status != 0)) || status=1
exit "$status"
