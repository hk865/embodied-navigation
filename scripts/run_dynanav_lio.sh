#!/usr/bin/env bash
# 单独启动深度相机或旋转雷达与惯性观测进程，不启动仿真器。
set -euo pipefail

usage() {
    cat <<'EOF'
用法  run_dynanav_lio.sh --output-dir NEW_DIRECTORY [--binary-prefix PREFIX] [--parameter-override FILE]
      run_dynanav_lio.sh --mode livo --capture-result RESULT_JSON --output-dir NEW_DIRECTORY
      run_dynanav_lio.sh --check [--mode lio|livo] [--capture-result RESULT_JSON]

可选参数
  --observer-namespace /dynanav/lio_observer
  --observer-transport auto|baseline
  --lidar-topic /dynanav/lidar_perception_filtered
  --config-dir DIRECTORY                     默认 configs/simulation/dynanav

PREFIX 应为包含 install/ros 的构建根目录。缺省时按 PROJECT_DATA_ROOT 定位已核验的构建缓存。
--parameter-override 追加第二份 ROS 参数文件，观测输入和模式仍由启动器确定。
默认命名空间为 /dynanav/lio_observer。其他命名空间会隔离包括 /tf 在内的原生输出。
--lidar-topic 可指定以下输入
  /dynanav/lidar_static                旧静态真值对照
  /dynanav/lidar_perception_filtered   在线学习过滤的临时候选
  /dynanav/lidar_filtered              静态场景深度点云，位于惯性系，不含真值几何
  /dynanav/lidar_rtx                   旋转雷达的逐束回波

RTX 自动追加 fastlivo_rtx_os1_32.yaml，使用 Ouster OS1 Rev6 的 32 线、10 Hz、类型 3、
逐点 t/ring 和单位惯性外参。请用 --binary-prefix 明确选择支持 common.allow_ouster_lidar
的构建根目录。启动器不会自动替换旧构建前缀，其他传感器输入和估计模式保持固定。

--mode 默认为 lio。livo 在观测命名空间内另起 parameter_blackboard，仅读取
--capture-result 的 sensor_installation 标定，启用 /dynanav/camera。实际是否使用视觉观测
需要用原生诊断或快照核实。--dependency-prefix 指定已有的 ROS 依赖目录，内含 lib 与 share。
ROS_DOMAIN_ID 默认为 91。

--observer-transport 优先使用显式参数，其次沿用 DYNANAV_OBSERVER_TRANSPORT，默认 auto。
仅在 LIVO 或显式 RTX、使用 rmw_fastrtps_cpp 和 UDPv4 且没有已有 DDS 配置时，
auto 选择随附的 4 MiB 接收配置。RTX 交付与套接字缓冲仍需在线验证。baseline 保留继承的配置。
传输设置仅作用于观测进程树，不改仿真发布端。
--check 只检查文件、摘要和动态依赖，不创建运行目录或启动 ROS、建图、相机服务与仿真器。
EOF
}

binary_prefix=""
dependency_prefix=""
output_dir=""
parameter_override=""
config_dir=""
mode=lio
observer_namespace=/dynanav/lio_observer
lidar_topic=/dynanav/lidar_static
capture_result=""
camera_blackboard=/opt/ros/jazzy/lib/demo_nodes_cpp/parameter_blackboard
observer_transport=${DYNANAV_OBSERVER_TRANSPORT:-auto}
observer_transport_source=default
[[ -z ${DYNANAV_OBSERVER_TRANSPORT:-} ]] || observer_transport_source=environment
check_only=false
while (($#)); do
    case "$1" in
        --binary-prefix|--dependency-prefix|--output-dir|--parameter-override|--config-dir|--mode|--capture-result|--camera-blackboard|--observer-namespace|--lidar-topic|--observer-transport)
            (($# >= 2)) || { printf 'Missing value for %s\n' "$1" >&2; exit 2; }
            case "$1" in
                --binary-prefix) binary_prefix=$2 ;;
                --dependency-prefix) dependency_prefix=$2 ;;
                --output-dir) output_dir=$2 ;;
                --parameter-override) parameter_override=$2 ;;
                --config-dir) config_dir=$2 ;;
                --mode) mode=$2 ;;
                --observer-transport) observer_transport=$2; observer_transport_source=cli ;;
                --observer-namespace) observer_namespace=$2 ;;
                --lidar-topic) lidar_topic=$2 ;;
                --capture-result) capture_result=$2 ;;
                --camera-blackboard) camera_blackboard=$2 ;;
            esac
            shift 2 ;;
        --check) check_only=true; shift ;;
        --help|-h) usage; exit 0 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ $observer_namespace =~ ^(/[a-zA-Z_][a-zA-Z0-9_]*)+$ ]] || { printf 'Observer namespace must be an absolute non-root ROS namespace without trailing slash.\n' >&2; exit 2; }
# 静态深度点云是采集端在惯性系的在线输出，独立旋转雷达含逐束时戳，二者禁止互相冒充。
[[ $lidar_topic == /dynanav/lidar_static || $lidar_topic == /dynanav/lidar_perception_filtered || $lidar_topic == /dynanav/lidar_filtered || $lidar_topic == /dynanav/lidar_rtx ]] || { printf 'Unsupported explicit lidar input topic.\n' >&2; exit 2; }
[[ $mode == lio || $mode == livo ]] || { printf 'Mode must be lio or livo.\n' >&2; exit 2; }
if [[ $mode == livo ]]; then
    [[ -n $capture_result && -r $capture_result ]] || { printf 'LIVO requires readable --capture-result calibration.\n' >&2; exit 2; }
    capture_result=$(realpath -- "$capture_result")
elif [[ -n $capture_result ]]; then
    printf '%s\n' '--capture-result applies only to --mode livo.' >&2
    exit 2
fi

script_dir=$(CDPATH= cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd -P)
repo_dir=$(CDPATH= cd -- "$script_dir/.." && pwd -P)
source "$script_dir/dynanav/lio_preflight.sh"
source "$script_dir/dynanav/lio_session.sh"
# 保留深度相机的原有生命周期。旋转雷达和视觉联合模式都等待实际订阅就绪。
if [[ $mode == lio && $lidar_topic != /dynanav/lidar_rtx ]]; then
    exec "${command[@]}" >"$output_dir/runner.log" 2>&1
fi

# 只处理本启动器创建的进程，不按进程名全局结束任务。
blackboard_pid=""
mapper_pid=""
cleanup_owned_children() {
    local status=$?
    trap - EXIT
    # 清理及写退出收据期间不再接收二次取消。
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
python3 - "$output_dir/camera_parameter_ready.json" "$preflight_json" <<'PY'
import json
from pathlib import Path
import sys
import rclpy
from rcl_interfaces.srv import GetParameters

preflight = json.loads(sys.argv[2])
expected = preflight["camera_calibration"]["parameters"]
service = preflight["camera_parameter_service"]
names = ["cam_model", "cam_width", "cam_height", "scale", "cam_fx", "cam_fy", "cam_cx", "cam_cy"]
rclpy.init(args=[])
node = rclpy.create_node("dynanav_owned_camera_parameter_check")
try:
    client = node.create_client(GetParameters, service)
    if not client.wait_for_service(timeout_sec=8.0):
        raise RuntimeError("camera parameter service not ready within 8s: " + service)
    request = GetParameters.Request()
    request.names = names
    future = client.call_async(request)
    rclpy.spin_until_future_complete(node, future, timeout_sec=2.0)
    if not future.done() or future.exception() is not None:
        raise RuntimeError("camera parameter request failed/timed out")
    values = future.result().values
    actual = {}
    for name, value in zip(names, values, strict=True):
        fields = {2: "integer_value", 3: "double_value", 4: "string_value"}
        if value.type not in fields:
            raise RuntimeError("camera parameter has unexpected type: " + name)
        actual[name] = getattr(value, fields[value.type])
        if actual[name] != expected[name]:
            raise RuntimeError("camera parameter value mismatch: " + name)
    Path(sys.argv[1]).write_text(json.dumps({"service": service, "verified_parameters": actual}, indent=2) + "\n")
finally:
    node.destroy_node()
    rclpy.shutdown()
PY
kill -0 "$blackboard_pid" 2>/dev/null || { printf 'Owned camera parameter server exited.\n' >&2; exit 1; }
fi
printf 'Starting mapper and verifying sensor subscriptions.\n' >&2
"${command[@]}" >"$output_dir/runner.log" 2>&1 &
mapper_pid=$!
# 启动前先记录来源，进程建立输入订阅后才原子发布就绪凭据，此时尚不需要传感器数据。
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
# 未启用整扫证书时保持原话题查询，兼容没有证书订阅元数据的旧预检。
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
                # 等待回收的子进程也可能通过存活探测，读取进程状态时它可能已经退出。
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
        # 整扫证书须核验实际订阅的消息类型，原始模式继续只检查话题集合。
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
    # 任一受管进程退出都使观测链失效，即使退出码为零。
    wait -n "$mapper_pid" "$blackboard_pid" || status=$?
else
    wait "$mapper_pid" || status=$?
fi
((status != 0)) || status=1
exit "$status"
