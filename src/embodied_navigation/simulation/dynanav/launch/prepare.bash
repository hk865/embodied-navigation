# 解析原生仿真选项并检查预算和待冻结的参数。只在启动器当前进程中执行。
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-219}"
# 默认端口映射下，超过 232 的域号会超出 UDP 端口上限。
[[ "$ROS_DOMAIN_ID" =~ ^[0-9]+$ && "$ROS_DOMAIN_ID" -le 232 ]] || {
    echo "ROS_DOMAIN_ID must be within 0..232 for this Fast DDS port map"; exit 2;
}
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp FASTDDS_BUILTIN_TRANSPORTS=UDPv4
export PYTHONDONTWRITEBYTECODE=1 DYNANAV_RTX_COMPLETE_SCAN=1
BUILD="${BUILD_PREFIX:-$PROJECT_DATA_ROOT/embodied-navigation/build_cache/dynanav_complete_scan_20261110T231145Z}"
RUN=""
UNTIL_STOPPED=false
TRUTH_POSE=false
BACKEND_POSE=false
WITH_SLAM_OBSERVER=false
ISAAC_ROOT="$HOME/isaacsim"
SCAN_PREFIX="${SCAN_PREFIX:-$PROJECT_DATA_ROOT/embodied-navigation/build_cache/dynanav_scan_native/install}"
EXPERIMENT_CONFIG=""
LIVO_CONFIG="configs/simulation/dynanav/fastlivo_livo.yaml"
BACKEND_CONFIG="configs/localization_mapping/slam_combined_lidar_gravity_ba.json"
EXTRA_CAPTURE_ARGS=()
EXTRA_PLANNER_ARGS=()
OPERATOR_GRID_ARGS=()
LIO_RESOURCES=()
LIO_CPU=()
HAS_LOCAL_MAP_RADIUS=false
SHUTDOWN_GRACE_S=""
while (($#)); do
    case "$1" in
        --shutdown-grace-s)
            [[ ${2:-} =~ ^(0|[1-9][0-9]{0,8})$ ]] || { echo "Expected nonnegative integer for $1"; exit 2; }
            SHUTDOWN_GRACE_S=$2; shift 2 ;;
        --until-stopped) UNTIL_STOPPED=true; shift ;;
        --truth-pose) TRUTH_POSE=true; shift ;;
        --backend-pose) BACKEND_POSE=true; shift ;;
        --lio-cpu)
            [[ ${2:-} =~ ^(0|[1-9][0-9]*)$ ]] || { echo "前端逻辑核须为非负整数"; exit 2; }
            LIO_CPU=(--mapper-cpu "$2"); shift 2 ;;
        --lio-threads)
            [[ ${2:-} =~ ^[1-9][0-9]*$ ]] || { echo "前端线程数须为正整数"; exit 2; }
            LIO_RESOURCES=(env OMP_THREAD_LIMIT="$2" OMP_NUM_THREADS="$2" OPENCV_FOR_THREADS_NUM="$2"); shift 2 ;;
        --operator-resolution-m)
            (($# >= 2)) || { echo "缺少人审地图栅格分辨率"; exit 2; }
            # 仅影响人审导出的分辨率。沿用原有地图容量限制，不改变规划器或运动控制。
            python3 -c 'import sys; sys.exit(not .02 <= float(sys.argv[1]) <= .5)' "$2" || exit 2
            OPERATOR_GRID_ARGS=(--resolution "$2"); shift 2 ;;
        --with-slam-observer) WITH_SLAM_OBSERVER=true; shift ;;
        --scan-prefix)
            (($# >= 2)) || { echo "Missing value for --scan-prefix"; exit 2; }
            SCAN_PREFIX=$2; shift 2 ;;
        --isaac-root)
            (($# >= 2)) || { echo "Missing value for --isaac-root"; exit 2; }
            if [[ "$2" = /* ]]; then
                ISAAC_ROOT=$2
            else
                ISAAC_ROOT="$CALLER_PWD/$2"
            fi
            shift 2 ;;
        --experiment-config|--livo-config|--backend-config)
            (($# >= 2)) || { echo "Missing value for $1"; exit 2; }
            config_path=$2
            [[ $config_path = /* ]] || config_path="$CALLER_PWD/$config_path"
            case "$1" in
                --experiment-config)
                    [[ -f "$config_path" ]] || { echo "Experiment config not found: $config_path"; exit 2; }
                    EXPERIMENT_CONFIG=$config_path
                    EXTRA_CAPTURE_ARGS+=(--experiment "$EXPERIMENT_CONFIG") ;;
                --livo-config)
                    [[ -f "$config_path" ]] || { echo "LIVO config not found: $config_path"; exit 2; }
                    LIVO_CONFIG=$config_path ;;
                --backend-config)
                    [[ -f "$config_path" ]] || { echo "Backend config not found: $config_path"; exit 2; }
                    BACKEND_CONFIG=$config_path ;;
            esac
            shift 2 ;;
        --pct-max-grid-cells|--local-map-window-s|--local-map-radius-m|--local-recovery-window-s)
            (($# >= 2)) || { echo "Missing value for $1"; exit 2; }
            if [[ "$1" == "--local-map-radius-m" ]]; then
                HAS_LOCAL_MAP_RADIUS=true
            fi
            EXTRA_PLANNER_ARGS+=("$1" "$2"); shift 2 ;;
        --overview-eye-base|--overview-focus-base)
            (($# >= 4)) || { echo "Missing XYZ values for $1"; exit 2; }
            EXTRA_CAPTURE_ARGS+=("$1" "$2" "$3" "$4"); shift 4 ;;
        --*) echo "Unknown argument: $1"; exit 2 ;;
        *)
            [[ -z "$RUN" ]] || { echo "Only one run directory may be supplied"; exit 2; }
            RUN=$1; shift ;;
    esac
done
if ! $HAS_LOCAL_MAP_RADIUS; then
    EXTRA_PLANNER_ARGS+=(--local-map-radius-m 25.0)
fi
RUN="${RUN:-$PROJECT_DATA_ROOT/embodied-navigation/runs/native-exploration/$(date -u +%Y%m%dT%H%M%SZ)}"
CAL="${CAPTURE_CALIBRATION:-$PROJECT_DATA_ROOT/embodied-navigation/experiments/rtx_lidar_integration_20261110T213000Z/capture14/result.json}"
SCENE="${SIMULATION_SCENE:-$PROJECT_DATA_ROOT/embodied-navigation/build_cache/offline_office_freeze_20261111T030623Z/office_deinstanced_flattened.usdc}"
DURATION="${DURATION_SIM_S:-300}"
SPEED="${SPEED_MPS:-1.0}"
NAVIGATION_BACKEND="${NAVIGATION_BACKEND:-pct_scan}"
# 名义支撑高度叠加已记录的惯导安装高度。此值只描述机器人尺寸。
PCT_BODY_SUPPORT_OFFSET_M="${PCT_BODY_SUPPORT_OFFSET_M:-0.3148910446837544}"
# 雷达盲区只根据本轮已观测地面估计，推断支撑不能当作自由空间观测。
PCT_START_BLIND_RADIUS_M="${PCT_START_BLIND_RADIUS_M:-1.5}"
[[ "$NAVIGATION_BACKEND" == pct_scan || "$NAVIGATION_BACKEND" == native_route ]] || {
    echo "NAVIGATION_BACKEND must be pct_scan or native_route"; exit 2;
}
# 有限采集保留时长和渲染预算。交互模式通过原生停车、失败或撤销终止。
WALL_TIMEOUT_S=0
CAPTURE_PREFIX=()
if $UNTIL_STOPPED; then
    EXTRA_CAPTURE_ARGS+=(--until-stopped)
else
    EXTRA_CAPTURE_ARGS+=(--duration "$DURATION")
    WALL_TIMEOUT_S="$(python3 - "$DURATION" <<'PY_BUDGET'
import math
import sys

duration = float(sys.argv[1])
if not math.isfinite(duration) or not 8 <= duration <= 1800:
    raise SystemExit("Native exploration duration must be finite and within 8..1800 s")
print(max(900, math.ceil(3 * duration)))
PY_BUDGET
)"
    CAPTURE_PREFIX=(timeout --signal=TERM --kill-after=20s "$WALL_TIMEOUT_S")
fi
if $TRUTH_POSE && $BACKEND_POSE; then
    echo "--truth-pose and --backend-pose are mutually exclusive"; exit 2
fi
RUN_SLAM=true
if $TRUTH_POSE && ! $WITH_SLAM_OBSERVER; then
    RUN_SLAM=false
fi
BACKEND_SUMMARY=""
STAGED_BACKEND_CONFIG=""
if $RUN_SLAM; then
    [[ -f "$LIVO_CONFIG" ]] || { echo "LIVO config not found: $LIVO_CONFIG"; exit 2; }
    [[ -f "$BACKEND_CONFIG" ]] || { echo "Backend config not found: $BACKEND_CONFIG"; exit 2; }
    trap 'rm -f "${STAGED_BACKEND_CONFIG:-}"' EXIT
    STAGED_BACKEND_CONFIG="$(mktemp)"
    cp -- "$BACKEND_CONFIG" "$STAGED_BACKEND_CONFIG"
    BACKEND_SUMMARY="$(python3 - "$STAGED_BACKEND_CONFIG" "$BACKEND_CONFIG" <<'PY_BACKEND_CFG'
import sys
from embodied_navigation.localization_mapping.backend.backend import BackendConfig

try:
    cfg = BackendConfig.from_json(sys.argv[1])
except Exception as exc:
    print(f"Invalid backend config ({sys.argv[2]}): {exc}", file=sys.stderr)
    raise SystemExit(2)
print(f"planar_ba={cfg.planar_ba_enabled} floor_gravity_world_calibration={cfg.floor_gravity_world_calibration}")
PY_BACKEND_CFG
)" || exit 2
fi
[[ -x "$ISAAC_ROOT/python.sh" ]] || {
    echo "Isaac Sim launcher not executable at $ISAAC_ROOT/python.sh (pass --isaac-root DIRECTORY)"; exit 2
}
export ISAAC_SIM_ROOT="$ISAAC_ROOT"
[[ ! -e "$RUN" ]] || { echo "Use a new run directory"; exit 2; }
mkdir -p "$RUN"
