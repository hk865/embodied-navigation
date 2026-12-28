# 前端只读参数和运行参数，由原生观察器启动器装入当前命令环境。
usage() {
    cat <<'EOF'
Usage: run_dynanav_lio.sh --output-dir NEW_DIRECTORY [--binary-prefix PREFIX] [--parameter-override FILE] [--mapper-cpu CPU]
       run_dynanav_lio.sh --mode livo --capture-result RESULT_JSON --output-dir NEW_DIRECTORY
       run_dynanav_lio.sh --check [--mode lio|livo] [--capture-result RESULT_JSON]
       Optional: --observer-namespace /dynanav/lio_observer   # 默认值
       Optional: --observer-transport auto|baseline   # 默认使用 DYNANAV_OBSERVER_TRANSPORT 或 auto
       Optional: --lidar-topic /dynanav/lidar_perception_filtered
       Optional: --config-dir DIRECTORY   # 默认使用 configs/simulation/dynanav

PREFIX contains install/ros. PROJECT_DATA_ROOT can supply the verified, fixed
build-cache default. --parameter-override appends a second ROS parameter file
for estimation experiments; observer input/mode selectors stay fixed.
--observer-namespace defaults to /dynanav/lio_observer. Explicit other namespaces
isolate every native output, including /tf. --lidar-topic explicitly selects the
legacy oracle-static cloud (/dynanav/lidar_static), the online learned-filtered
temporary candidates (/dynanav/lidar_perception_filtered), or the raw static-scene
depth cloud published by the capture (/dynanav/lidar_filtered, IMU frame, no
ground-truth geometry), or real rotating RTX returns (/dynanav/lidar_rtx).
RTX automatically appends fastlivo_rtx_os1_32.yaml: official Ouster OS1 Rev6,
32 channels at 10 Hz, type 3, per-return t/ring and identity IMU extrinsics.
RTX also requires a native core exposing common.allow_ouster_lidar. Select that
build explicitly with --binary-prefix BUILD_ROOT (which contains install/ros,
not install/ros itself); the legacy default prefix is never switched silently.
Other absolute sensor inputs and estimation modes stay fixed.
--mode defaults to lio. livo additionally starts its own parameter_blackboard
in the observer namespace and reads only sensor_installation calibration from
--capture-result. It enables actual /dynanav/camera input; visual updates still
need native diagnostics/snapshots to establish that observations were used.
--dependency-prefix can select the existing ROS dependency
prefix (the directory containing lib and share). ROS_DOMAIN_ID defaults to 91.
--observer-transport auto selects the bundled 4 MiB UDP receive profile only
for LIVO or explicit RTX LiDAR with rmw_fastrtps_cpp/UDPv4 and no existing DDS
configuration. RTX delivery and socket buffers still require runtime verification.
baseline preserves the inherited environment without adding a profile. This
launcher changes only its observer process tree, never the Isaac publisher.
--check inspects files, hashes and dynamic dependencies without creating a run
directory or starting ROS, a mapper, a camera service, or a simulator.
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
mapper_task=()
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
        --mapper-cpu)
            [[ ${2:-} =~ ^(0|[1-9][0-9]*)$ ]] || { echo "前端逻辑核须为非负整数" >&2; exit 2; }
            mapper_task=(taskset --cpu-list "$2"); shift 2 ;;
        --check) check_only=true; shift ;;
        --help|-h) usage; exit 0 ;;
        *) printf 'Unknown argument: %s\n' "$1" >&2; usage >&2; exit 2 ;;
    esac
done
[[ $observer_namespace =~ ^(/[a-zA-Z_][a-zA-Z0-9_]*)+$ ]] || { printf 'Observer namespace must be an absolute non-root ROS namespace without trailing slash.\n' >&2; exit 2; }
# 深度派生云使用惯导系，不含真值。独立的旋转雷达有逐束时戳，两者不能互换。
[[ $lidar_topic == /dynanav/lidar_static || $lidar_topic == /dynanav/lidar_perception_filtered || $lidar_topic == /dynanav/lidar_filtered || $lidar_topic == /dynanav/lidar_rtx ]] || { printf 'Unsupported explicit lidar input topic.\n' >&2; exit 2; }
[[ $mode == lio || $mode == livo ]] || { printf 'Mode must be lio or livo.\n' >&2; exit 2; }
if [[ $mode == livo ]]; then
    [[ -n $capture_result && -r $capture_result ]] || { printf 'LIVO requires readable --capture-result calibration.\n' >&2; exit 2; }
    capture_result=$(realpath -- "$capture_result")
elif [[ -n $capture_result ]]; then
    printf '%s\n' '--capture-result applies only to --mode livo.' >&2
    exit 2
fi
