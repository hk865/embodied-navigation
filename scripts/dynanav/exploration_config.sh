# 由原生探索启动器加载，解析本次命令、运行预算和后端配置，在占用仿真资源前完成预检。
BUILD="${BUILD_PREFIX:-$PROJECT_DATA_ROOT/embodied-navigation/build_cache/dynanav_complete_scan_20261110T231145Z}"
RUN=""
UNTIL_STOPPED=false
TRUTH_POSE=false
BACKEND_POSE=false
WITH_SLAM_OBSERVER=false
ISAAC_ROOT="$HOME/isaacsim"
SCAN_PREFIX="${SCAN_PREFIX:-$PROJECT_DATA_ROOT/embodied-navigation/build_cache/dynanav_scan_native/install}"
LIVO_CONFIG="configs/simulation/dynanav/fastlivo_livo.yaml"
BACKEND_CONFIG="configs/localization_mapping/slam_combined_lidar_gravity_ba.json"
SURFACE_PROFILE=""
EXPERIMENT_PROFILE=""
SURFACE=""
RECONSTRUCTION_FRAMES=0
EXTRA_CAPTURE_ARGS=()
EXTRA_PLANNER_ARGS=()
HAS_LOCAL_MAP_RADIUS=false
SHUTDOWN_GRACE_S=""
while (($#)); do
    case "$1" in
        --shutdown-grace-s)
            [[ ${2:-} =~ ^(0|[1-9][0-9]{0,8})$ ]] || { echo "Expected nonnegative integer for $1"; exit 2; }
            SHUTDOWN_GRACE_S=$2; shift 2 ;;
        --reconstruction-frames)
            [[ ${2:-} =~ ^[1-9][0-9]{0,8}$ ]] || { echo "Expected positive frame count for $1"; exit 2; }
            RECONSTRUCTION_FRAMES=$2; shift 2 ;;
        --until-stopped) UNTIL_STOPPED=true; shift ;;
        --truth-pose) TRUTH_POSE=true; shift ;;
        --backend-pose) BACKEND_POSE=true; shift ;;
        --with-slam-observer) WITH_SLAM_OBSERVER=true; shift ;;
        --scan-prefix)
            (($# >= 2)) || { echo "Missing value for --scan-prefix"; exit 2; }
            SCAN_PREFIX=$2; shift 2 ;;
        --isaac-root|--experiment-config|--livo-config|--backend-config|--surface-profile)
            (($# >= 2)) || { echo "Missing value for $1"; exit 2; }
            input_path=$2
            [[ "$input_path" = /* ]] || input_path="$CALLER_PWD/$input_path"
            case "$1" in
                --isaac-root) ISAAC_ROOT=$input_path ;;
                --surface-profile) SURFACE_PROFILE=$input_path ;;
                --experiment-config)
                    [[ -f "$input_path" ]] || { echo "Experiment config not found: $input_path"; exit 2; }
                    EXPERIMENT_PROFILE=$input_path ;;
                --livo-config)
                    [[ -f "$input_path" ]] || { echo "LIVO config not found: $input_path"; exit 2; }
                    LIVO_CONFIG=$input_path ;;
                --backend-config)
                    [[ -f "$input_path" ]] || { echo "Backend config not found: $input_path"; exit 2; }
                    BACKEND_CONFIG=$input_path ;;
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
# 机身支撑高度加惯性器件安装高度是机器人自身偏置，不含场景地面高程。
PCT_BODY_SUPPORT_OFFSET_M="${PCT_BODY_SUPPORT_OFFSET_M:-0.3148910446837544}"
# 仅按本代周边实测地面推断近身盲区支撑，并标为推断而非实测空闲。
PCT_START_BLIND_RADIUS_M="${PCT_START_BLIND_RADIUS_M:-1.5}"
[[ "$NAVIGATION_BACKEND" == pct_scan || "$NAVIGATION_BACKEND" == native_route ]] || {
    echo "NAVIGATION_BACKEND must be pct_scan or native_route"; exit 2;
}
# 定长采集使用既有预算。交互常驻模式由正常停止、错误或取消结束。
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
[[ -z "$SURFACE_PROFILE" ]] || source experiments/surface-navigation/launcher.sh
RUN_SLAM=true
if $TRUTH_POSE && ! $WITH_SLAM_OBSERVER; then
    RUN_SLAM=false
fi
if (( RECONSTRUCTION_FRAMES > 0 )) && ! $RUN_SLAM; then
    echo "--reconstruction-frames requires a SLAM observer"; exit 2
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

freeze_exploration_config() {
    # 冻结运行日志配置，启动定位时一并复制前后端配置。
    mkdir "$RUN/configuration"
    if [[ -n "$EXPERIMENT_PROFILE" ]]; then
        cp -- "$EXPERIMENT_PROFILE" "$RUN/configuration/experiment.json"
    fi
    if [[ -n "$EXPERIMENT_PROFILE" || -n "$SURFACE_PROFILE" ]]; then
        EXTRA_CAPTURE_ARGS+=(--experiment "$RUN/configuration/experiment.json")
    fi
    printf '%s\n' '{"head_bytes":4194304,"tail_bytes":29360128,"error_head_bytes":4194304,"error_tail_bytes":12582912}' \
        > "$RUN/configuration/capture_log.json"
    if $RUN_SLAM; then
        cp -- "$LIVO_CONFIG" "$RUN/configuration/fastlivo_livo.yaml"
        cp -- configs/simulation/dynanav/camera_rgbd.yaml \
            configs/simulation/dynanav/fastlivo_rtx_os1_32.yaml "$RUN/configuration/"
        mv -- "$STAGED_BACKEND_CONFIG" "$RUN/configuration/slam_backend_config.json"
        STAGED_BACKEND_CONFIG=""
        printf 'backend_config source=%s %s %s\n' "$BACKEND_CONFIG" "$BACKEND_SUMMARY" "$(date -u +%FT%T.%NZ)" >> "$RUN/lifecycle.log"
        echo "SLAM backend config: $BACKEND_CONFIG ($BACKEND_SUMMARY)"
        if [[ "$BACKEND_SUMMARY" == *"floor_gravity_world_calibration=True"* ]]; then
            echo "Note: floor_gravity_world_calibration=True assumes a flat starting floor; pass --backend-config configs/localization_mapping/slam_combined_lidar_ba_outdoor.json on sloped terrain."
        fi
    fi
    # 定位模式与真值对照均使用当前构建提供的整扫消息类型。
    export PYTHONPATH="$BUILD/install/ros/lib/python3.12/site-packages:$PYTHONPATH"
    export LD_LIBRARY_PATH="$BUILD/install/ros/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
    export AMENT_PREFIX_PATH="$BUILD/install/ros${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
    OBSERVER_PREFIX=()
    [[ -z "$SURFACE_PROFILE" ]] || prepare_surface
}
