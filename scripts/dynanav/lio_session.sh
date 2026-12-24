# 通过预检后创建独立运行目录，冻结参数、传输配置和观测命令。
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
# 原生逐点诊断没有总容量限制，常规启动仅保留状态和 ROS 日志。
unset FASTLIVO_DIAGNOSTIC_DIR
export FASTLIVO_PIPELINE_MODE=serial
export FASTLIVO_SERIAL_IMU_PRIORITY=0
mkdir -- "$ROS_LOG_DIR"
printf '%s\n' "$preflight_json" >"$output_dir/preflight.json"

command=("$runner" --ros-args --params-file "$parameters")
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
# 原生输出及 MAVROS 位姿均留在观测命名空间，可通过 --slam-reference 单独消费。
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
python3 - "$output_dir" "$runner" "$core" "$parameters" "$dependency_prefix" "$parameter_override" "$mode" "$preflight_json" "$camera" "$calibration_file" "${command[@]}" <<'PY'
import hashlib
import json
import os
from pathlib import Path
import sys

output, runner, core, parameters, dependencies = map(Path, sys.argv[1:6])
override = Path(sys.argv[6]) if sys.argv[6] else None
mode = sys.argv[7]
preflight = json.loads(sys.argv[8])
camera = Path(sys.argv[9])
calibration_file = Path(sys.argv[10]) if sys.argv[10] else None
receipt = {
    "schema": "dynanav_lio_observer_launch/v1",
    "observer_transport": preflight["observer_transport"],
    "command": sys.argv[11:], "ros_domain_id": os.environ["ROS_DOMAIN_ID"],
    "runner": str(runner), "core": str(core), "dependency_prefix": str(dependencies),
    "runner_sha256": hashlib.sha256(runner.read_bytes()).hexdigest(),
    "core_sha256": hashlib.sha256(core.read_bytes()).hexdigest(),
    "parameter_sha256": hashlib.sha256(parameters.read_bytes()).hexdigest(),
    "parameter_override": ({"path": str(override),
                             "sha256": hashlib.sha256(override.read_bytes()).hexdigest()}
                            if override is not None else None),
    "lidar_input_topic": preflight["lidar_input_topic"],
    "lidar_input_scope": preflight["lidar_input_scope"],
    "complete_scan_watermark_requested": preflight["complete_scan_watermark_requested"],
    "subscribed_lidar_topic": preflight["subscribed_lidar_topic"],
    "sensor_inputs": [preflight["subscribed_lidar_topic"], "/dynanav/imu"] + (["/dynanav/camera"] if mode == "livo" else []),
    "clock_input": "/clock", "ground_truth_input": False,
    "navigation_command_output": False,
    "mode": "explicit_opt_in_ONLY_LIO" if mode == "lio" else "explicit_RGB_assisted_LIVO",
    "camera_used": mode == "livo", "VIO_dynamic_mask_implemented": False,
    "camera_usage_scope": "RGB subscription enabled; actual retained visual EKF updates require diagnostics/snapshot evidence" if mode == "livo" else "Image subscription disabled",
    "visual_update_verified": False,
    "camera_calibration": preflight["camera_calibration"],
    "camera_parameter_service": preflight["camera_parameter_service"],
    "observer_namespace": preflight["observer_namespace"],
    "tf_output_topic": preflight["tf_output_topic"],
    "post_vio_odometry_enabled": preflight["post_vio_odometry_enabled"],
    "post_vio_output_capability_present": preflight["post_vio_output_capability_present"],
    "navigation_pose_topic": preflight["navigation_pose_topic"],
    "navigation_pose_source": preflight["navigation_pose_source"],
    "post_vio_status_topic": preflight["post_vio_status_topic"],
    "post_vio_output_contract": preflight["post_vio_output_contract"],
    "camera_config_sha256": hashlib.sha256(camera.read_bytes()).hexdigest() if mode == "livo" else None,
    "capture_calibration_sha256": hashlib.sha256(calibration_file.read_bytes()).hexdigest() if calibration_file else None,
    "visual_parameters_source": "native defaults explicitly selected as experiment settings; no accuracy acceptance claim" if mode == "livo" else None,
    "measurement_source": preflight["measurement_source"],
    "lidar_sensor_parameters": preflight["lidar_sensor_parameters"],
    "lidar_point_contract": preflight["lidar_point_contract"],
    "ouster_opt_in_parameter_present": preflight["ouster_opt_in_parameter_present"],
    "scope": "Launch receipt, not evidence of estimator initialization or route completion",
}
(output / "launch.json").write_text(json.dumps(receipt, indent=2) + "\n")
PY
printf 'Starting %s observer; log: %s/runner.log\n' "$mode" "$output_dir" >&2
