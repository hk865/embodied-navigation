#!/usr/bin/env bash
# Live RTX + PCT global / native SCAN local planning (RoboGauge executes body commands).
# Default: live FAST-LIVO2 post-VIO + backend SLAM.
# --truth-pose: bypasses SLAM and drives PCT + SCAN with simulation_truth go2_imu poses + 200 Hz deskewed RTX.
set -Eeo pipefail
for argument in "$@"; do
    if [[ "$argument" == --help || "$argument" == -h ]]; then
        cat <<'EOF'
Usage: run_dynanav_native_exploration.sh [NEW_RUN_DIRECTORY] [--until-stopped] [--backend-pose] [--truth-pose] [--with-slam-observer] [--verified-map-bridge] [--frontend fast_livo2|live_frontend] [--frontend-prefix DIR] [--scan-prefix INSTALL_DIRECTORY] [--isaac-root DIRECTORY] [--pct-max-grid-cells COUNT] [--local-map-window-s SECONDS] [--local-map-radius-m METERS] [--local-recovery-window-s SECONDS] [--overview-eye-base X Y Z] [--overview-focus-base X Y Z] [--experiment-config JSON_PATH] [--livo-config YAML_PATH] [--backend-config JSON_PATH] [--shutdown-grace-s SECONDS]
Defaults: --shutdown-grace-s 20,10,90; --backend-config slam_combined_lidar_gravity_ba.json (outdoor slopes: slam_combined_lidar_ba_outdoor.json; relative paths resolve vs caller's PWD)
EOF
        exit 0
    fi
done
CALLER_PWD="$PWD"
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
set -a; source .env.local; set +a
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
export ROS_DOMAIN_ID="${ROS_DOMAIN_ID:-219}"
# Fast DDS UDP ports exceed uint16 above domain 232 with the default port map.
[[ "$ROS_DOMAIN_ID" =~ ^[0-9]+$ && "$ROS_DOMAIN_ID" -le 232 ]] || {
    echo "ROS_DOMAIN_ID must be within 0..232 for this Fast DDS port map"; exit 2;
}
export RMW_IMPLEMENTATION=rmw_fastrtps_cpp FASTDDS_BUILTIN_TRANSPORTS=UDPv4
export PYTHONDONTWRITEBYTECODE=1 DYNANAV_RTX_COMPLETE_SCAN=1
BUILD="${BUILD_PREFIX:-$PROJECT_DATA_ROOT/embodied-navigation/build_cache/dynanav_complete_scan_20261110T231145Z}"
RUN=""
UNTIL_STOPPED=false; TRUTH_POSE=false; BACKEND_POSE=false; WITH_SLAM_OBSERVER=false; VERIFIED_MAP_BRIDGE=false
ISAAC_ROOT="$HOME/isaacsim"
SCAN_PREFIX="${SCAN_PREFIX:-$PROJECT_DATA_ROOT/embodied-navigation/build_cache/dynanav_scan_native/install}"
EXPERIMENT_CONFIG=""
FRONTEND="fast_livo2"; FRONTEND_PREFIX=""; LVFT_SHM=""
LIVO_CONFIG="configs/simulation/dynanav/fastlivo_livo.yaml"
BACKEND_CONFIG="configs/localization_mapping/slam_combined_lidar_gravity_ba.json"
EXTRA_CAPTURE_ARGS=()
EXTRA_PLANNER_ARGS=()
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
        --with-slam-observer) WITH_SLAM_OBSERVER=true; shift ;;
        --verified-map-bridge) VERIFIED_MAP_BRIDGE=true; shift ;;
        --frontend)
            (($# >= 2)) || { echo "Missing value for --frontend"; exit 2; }
            [[ "$2" == fast_livo2 || "$2" == live_frontend ]] || { echo "Unsupported --frontend: $2"; exit 2; }
            FRONTEND=$2; shift 2 ;;
        --frontend-prefix)
            (($# >= 2)) || { echo "Missing value for --frontend-prefix"; exit 2; }
            [[ "$2" = /* ]] && FRONTEND_PREFIX=$2 || FRONTEND_PREFIX="$CALLER_PWD/$2"; shift 2 ;;
        --scan-prefix)
            (($# >= 2)) || { echo "Missing value for --scan-prefix"; exit 2; }
            SCAN_PREFIX=$2; shift 2 ;;
        --isaac-root)
            (($# >= 2)) || { echo "Missing value for --isaac-root"; exit 2; }
            [[ "$2" = /* ]] && ISAAC_ROOT=$2 || ISAAC_ROOT="$CALLER_PWD/$2"; shift 2 ;;
        --experiment-config)
            (($# >= 2)) || { echo "Missing value for --experiment-config"; exit 2; }
            [[ "$2" = /* ]] && EXPERIMENT_CONFIG=$2 || EXPERIMENT_CONFIG="$CALLER_PWD/$2"
            [[ -f "$EXPERIMENT_CONFIG" ]] || { echo "Experiment config not found: $EXPERIMENT_CONFIG"; exit 2; }
            EXTRA_CAPTURE_ARGS+=(--experiment "$EXPERIMENT_CONFIG"); shift 2 ;;
        --livo-config)
            (($# >= 2)) || { echo "Missing value for --livo-config"; exit 2; }
            if [[ "$2" = /* ]]; then
                LIVO_CONFIG=$2
            else
                LIVO_CONFIG="$CALLER_PWD/$2"
            fi
            [[ -f "$LIVO_CONFIG" ]] || { echo "LIVO config not found: $LIVO_CONFIG"; exit 2; }
            shift 2 ;;
        --backend-config)
            (($# >= 2)) || { echo "Missing value for --backend-config"; exit 2; }
            if [[ "$2" = /* ]]; then
                BACKEND_CONFIG=$2
            else
                BACKEND_CONFIG="$CALLER_PWD/$2"
            fi
            [[ -f "$BACKEND_CONFIG" ]] || { echo "Backend config not found: $BACKEND_CONFIG"; exit 2; }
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
# Nominal Go2 base-support height plus the recorded go2_imu mount z. This is
# a robot offset, not a measured floor elevation or a scene-map input.
PCT_BODY_SUPPORT_OFFSET_M="${PCT_BODY_SUPPORT_OFFSET_M:-0.3148910446837544}"
# The robot's RTX blind ring is modelled only from this generation's surrounding
# measured floor. Provenance labels inferred support; it is not observed FREE.
PCT_START_BLIND_RADIUS_M="${PCT_START_BLIND_RADIUS_M:-1.5}"
[[ "$NAVIGATION_BACKEND" == pct_scan || "$NAVIGATION_BACKEND" == native_route ]] || {
    echo "NAVIGATION_BACKEND must be pct_scan or native_route"; exit 2;
}
# Finite captures retain their original renderer/map budgets. An interactive
# until-stopped capture ends through the native stop/failure/cancellation path.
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
exec 9>/tmp/embodied-navigation-isaac-exclusive.lock
flock -n 9 || { echo "An experiment already owns the simulator"; exit 3; }
if pgrep -f '^([^[:space:]]*/kit/python/bin/python3|[^[:space:]]*/kit/kit|[^[:space:]]*/fastlivo_mapping)([[:space:]]|$)' >/dev/null; then
    echo "A simulator or estimator is already running; left it unchanged"; exit 4
fi
# Freeze run logging config; SLAM YAML/JSON configs are copied whenever SLAM runs.
mkdir "$RUN/configuration"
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
# BUILD provides dynanav_sensor_msgs (CompleteLidarScan) required by DYNANAV_RTX_COMPLETE_SCAN=1
# in both SLAM and --truth-pose modes.
export PYTHONPATH="$BUILD/install/ros/lib/python3.12/site-packages:$PYTHONPATH"
export LD_LIBRARY_PATH="$BUILD/install/ros/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export AMENT_PREFIX_PATH="$BUILD/install/ros${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
source "$BUILD/capture_message_env.sh"
PIDS=(); CAP=""
owned_child_running() {
    [[ " $(jobs -pr | tr '\n' ' ') " == *" $1 "* ]]
}
# 统一使用 pidfd_open + /proc 二次校验清理后端进程组，避免按数字 PID/PGID 复用误杀。
reap_pgid_processes() {
    local target_pgid=$1 mode=$2 run_map=$3 launcher_pid=${4:-0}
    command python3 - "$target_pgid" "$mode" "$run_map" "$launcher_pid" <<'PY_REAP_PGID'
import os
import pathlib
import signal
import sys
import time

target_pgid = int(sys.argv[1])
mode = sys.argv[2]
run_map_bytes = os.fsencode(sys.argv[3]) if len(sys.argv) > 3 and sys.argv[3] else b""
launcher_pid = int(sys.argv[4]) if len(sys.argv) > 4 else 0
my_pid = os.getpid()
proc_root = pathlib.Path("/proc")
deadline = time.monotonic() + 2.0
clean_rounds = 0


def _read_proc_state_pgid(proc_entry: pathlib.Path) -> tuple[str, int, int] | None:
    try:
        stat = (proc_entry / "stat").read_text()
        after = stat[stat.rindex(")") + 2 :].split()
        return after[0], int(after[1]), int(after[2])
    except (FileNotFoundError, PermissionError, ProcessLookupError, ValueError, IndexError):
        return None


def _has_run_map_cmdline(proc_entry: pathlib.Path) -> bool:
    if not run_map_bytes:
        return False
    try:
        cmdline = (proc_entry / "cmdline").read_bytes()
    except (FileNotFoundError, PermissionError, ProcessLookupError):
        return False
    return run_map_bytes in cmdline.split(b"\0")


while True:
    members: dict[int, int] = {}
    for entry in proc_root.iterdir():
        if not entry.name.isdigit():
            continue
        pid = int(entry.name)
        if pid == my_pid:
            continue
        info = _read_proc_state_pgid(entry)
        if info is None:
            continue
        state, ppid, proc_pgid = info
        if state != "Z" and proc_pgid == target_pgid:
            members[pid] = ppid

    seeds: set[int] = set()
    owned_active: set[int] = set()
    sup_owned = mode == "owned" and members.get(target_pgid) == launcher_pid
    if mode == "supervisor":
        targets = [pid for pid in members if pid != target_pgid]
    elif sup_owned:
        descendants = [pid for pid in members if pid != target_pgid]
        targets = descendants if descendants else [target_pgid]
    else:
        seeds = {pid for pid in members if _has_run_map_cmdline(proc_root / str(pid))}
        owned_active = set(seeds)
        frontier = list(seeds)
        while frontier:
            parent = frontier.pop()
            for child_pid, child_ppid in members.items():
                if child_ppid == parent and child_pid not in owned_active:
                    owned_active.add(child_pid)
                    frontier.append(child_pid)
        descendants = [pid for pid in owned_active if pid not in seeds]
        parent_pids = {members[pid] for pid in owned_active if pid in members}
        leaves = [pid for pid in descendants if pid not in parent_pids]
        targets = sorted(leaves) if leaves else (sorted(descendants) if descendants else sorted(seeds))

    if not targets:
        clean_rounds += 1
        if clean_rounds >= 2:
            break
        continue

    if time.monotonic() >= deadline:
        print(
            f"timed out reaping PGID {target_pgid} ({mode}): remaining {targets}",
            file=sys.stderr,
        )
        sys.exit(1)

    clean_rounds = 0
    for pid in targets:
        fd = None
        try:
            fd = os.pidfd_open(pid)
            info = _read_proc_state_pgid(proc_root / str(pid))
            if info is None:
                continue
            state, ppid, proc_pgid = info
            if state == "Z" or proc_pgid != target_pgid:
                continue
            if sup_owned and pid == target_pgid and ppid != launcher_pid:
                continue
            if not sup_owned and mode != "supervisor":
                if pid in seeds:
                    if not _has_run_map_cmdline(proc_root / str(pid)):
                        continue
                elif ppid not in owned_active:
                    continue
            signal.pidfd_send_signal(fd, signal.SIGKILL)
        except ProcessLookupError:
            continue
        except PermissionError as exc:
            print(f"failed to reap PGID {target_pgid} pid {pid}: {exc}", file=sys.stderr)
            sys.exit(1)
        finally:
            if fd is not None:
                os.close(fd)

    time.sleep(0.01)
PY_REAP_PGID
}
# The logger owns a separate capture session. Recover only that run's group,
# including when the logger dies before it can forward a termination signal.
capture_group() {
    python3 - "$RUN" "$1" <<'PY_CAPTURE_GROUP'
import json
import os
from pathlib import Path
import signal
import sys
run = Path(sys.argv[1])
try:
    pid = json.loads((run / "capture_logs/summary.json").read_text())["child_pid"]
    command = Path(f"/proc/{pid}/cmdline").read_bytes().split(b"\0")
    if str(run / "capture").encode() not in command or os.getpgid(pid) != pid:
        raise ProcessLookupError("capture ownership no longer matches")
    os.killpg(pid, 0 if sys.argv[2] == "check" else getattr(signal, sys.argv[2]))
except (OSError, ValueError, KeyError, TypeError):
    sys.exit(1)
PY_CAPTURE_GROUP
}
cleanup() {
    local status=$? deadline pid child_status backend_exit=0
    trap - EXIT
    trap '' INT TERM HUP
    rm -f "${STAGED_BACKEND_CONFIG:-}"
    # Leave the measurement chain alive while native terminal parking runs.
    if [[ -n "$CAP" ]] && { owned_child_running "$CAP" || capture_group check; }; then
        if [[ -d "$RUN/capture/interactive" ]]; then
            timeout 5 python3 scripts/explore_waypoint_client.py stop --run-dir "$RUN/capture" \
                >> "$RUN/lifecycle.log" 2>&1 || true
            deadline=$((SECONDS + 20))
            if [[ -n "$SHUTDOWN_GRACE_S" ]]; then deadline=$((SECONDS + SHUTDOWN_GRACE_S)); fi
            while ((SECONDS < deadline)); do
                if ! owned_child_running "$CAP" && ! capture_group check; then break; fi
                sleep .2
            done
        fi
    fi
    capture_group SIGTERM 2>/dev/null || true
    # Terminate non-backend sidecars (including FAST-LIVO2 observer) first so the
    # observer can flush final keyframes before the SLAM backend drains and saves.
    for pid in "${PIDS[@]}"; do
        [[ -n "$BACKEND" && "$pid" == "$BACKEND" ]] && continue
        owned_child_running "$pid" && kill -TERM "$pid" 2>/dev/null || true
    done
    deadline=$((SECONDS + 10))
    if [[ -n "$SHUTDOWN_GRACE_S" ]]; then deadline=$((SECONDS + SHUTDOWN_GRACE_S)); fi
    while ((SECONDS < deadline)); do
        other_alive=false
        for pid in "${PIDS[@]}"; do
            [[ -n "$BACKEND" && "$pid" == "$BACKEND" ]] && continue
            if owned_child_running "$pid"; then other_alive=true; break; fi
        done
        $other_alive || break
        sleep .2
    done
    capture_group SIGKILL 2>/dev/null || true
    for pid in "${PIDS[@]}"; do
        [[ -n "$BACKEND" && "$pid" == "$BACKEND" ]] && continue
        owned_child_running "$pid" && kill -KILL "$pid" 2>/dev/null || true
    done
    if [[ -n "$BACKEND" ]]; then
        if owned_child_running "$BACKEND"; then
            kill -TERM "$BACKEND" 2>/dev/null || true
            # 留足退出缓冲，确保监督子进程等待 node.py 完成在途回调排空、finalize() 全局平面 BA
            # （outer_rounds=2, iterations=8）以及原子 save_map() 落盘，不被过早 SIGKILL 截断。
            deadline=$((SECONDS + 90))
            if [[ -n "$SHUTDOWN_GRACE_S" ]]; then deadline=$((SECONDS + SHUTDOWN_GRACE_S)); fi
            while ((SECONDS < deadline)) && owned_child_running "$BACKEND"; do sleep .2; done
            if owned_child_running "$BACKEND"; then
                # 仅当监督进程仍为我方未收割子进程且 pidfd+/proc 二次核对通过时才强杀进程组。
                if ! reap_pgid_processes "$BACKEND" owned "$RUN/map" "$$"; then
                    echo "Failed to reap timed-out backend PGID $BACKEND" >&2
                    if ((status == 0)); then status=1; fi
                fi
            fi
        fi
        if ! owned_child_running "$BACKEND"; then
            # 若监督进程已于 cleanup() 前或宽限期内提前退出/被外部 SIGKILL，按 PGID + cmdline("$RUN/map") 兜底清扫。
            if ! reap_pgid_processes "$BACKEND" escaped "$RUN/map" "$$"; then
                echo "Failed to reap escaped backend PGID $BACKEND" >&2
                if ((status == 0)); then status=1; fi
            fi
        fi
    fi
    for pid in "${PIDS[@]}"; do
        child_status=0
        wait "$pid" 2>/dev/null || child_status=$?
        if [[ "$pid" == "$CAP" && ! -f "$RUN/capture_exit.txt" ]]; then
            printf '%s\n' "$child_status" > "$RUN/capture_exit.txt" 2>/dev/null || true
        elif [[ -n "$BACKEND" && "$pid" == "$BACKEND" ]]; then
            backend_exit=$child_status
            printf '%s\n' "$backend_exit" > "$RUN/backend_exit.txt" 2>/dev/null || {
                echo "Failed to write $RUN/backend_exit.txt" >&2
                if ((status == 0)); then status=1; fi
            }
        fi
    done
    if [[ -n "$BACKEND" ]]; then
        if ((backend_exit != 0)); then
            printf 'backend_failed exit=%s %s\n' "$backend_exit" "$(date -u +%FT%T.%NZ)" >> "$RUN/lifecycle.log" 2>/dev/null || true
            echo "SLAM backend failed (exit=$backend_exit)" >&2
            if ((status == 0)); then
                status=$backend_exit
            fi
        elif ((status == 0)) && [[ ! -f "$RUN/map/map.json" || ! -s "$RUN/map/map.json" ]]; then
            printf 'backend_map_missing %s\n' "$(date -u +%FT%T.%NZ)" >> "$RUN/lifecycle.log" 2>/dev/null || true
            echo "SLAM backend exited 0 without saving $RUN/map/map.json" >&2
            status=8
        fi
    fi
    [[ -z "${LVFT_SHM:-}" ]] || unlink -- "$LVFT_SHM" 2>/dev/null || true
    printf 'cleanup %s status=%s\n' "$(date -u +%FT%T.%NZ)" "$status" >> "$RUN/lifecycle.log" 2>/dev/null || true
    exit "$status"
}
trap cleanup EXIT
trap 'exit 130' INT
trap 'exit 143' TERM
trap 'exit 129' HUP
if [[ "$NAVIGATION_BACKEND" == pct_scan ]]; then
    /usr/bin/python3 scripts/run_dynanav_pct_scan.py --run-dir "$RUN/capture" \
        --scan-prefix "$SCAN_PREFIX" --speed "$SPEED" --build-scan --build-only "${EXTRA_PLANNER_ARGS[@]}" \
        > "$RUN/planner_build.log" 2>&1
    set +u
    source "$SCAN_PREFIX/setup.bash"
    set -u
fi
printf '%s\n' "$RUN" > /tmp/embodied-navigation-native-exploration-current
OBS=""
BACKEND=""
if $TRUTH_POSE; then
    CAPTURE_POSE_SOURCE="simulation_truth"
    CAPTURE_ODOM_TOPIC="/dynanav/truth/control_odometry"
    PLANNER_POSE_ARGS=(
        --pose-source simulation_truth
        --cloud-topic /dynanav/truth/cloud_deskewed
        --lio-topic /dynanav/truth/imu_odometry
        --vio-topic /dynanav/truth/control_odometry
    )
    MAP_SOURCE_ARGS=(
        --cloud-topic /dynanav/truth/cloud_deskewed
        --odometry-topic /dynanav/truth/imu_odometry
        --pose-source simulation_truth
        --cloud-semantics lio_deskewed_map
    )
elif $BACKEND_POSE; then
    CAPTURE_POSE_SOURCE="backend_corrected"
    CAPTURE_ODOM_TOPIC="/dynanav/backend/corrected_odometry"
    PLANNER_POSE_ARGS=(
        --pose-source backend_corrected
        --vio-topic /dynanav/backend/corrected_odometry
        --raw-vio-topic /dynanav/rtx_livo/post_vio_odometry
    )
    MAP_SOURCE_ARGS=(
        --cloud-topic /dynanav/rtx_livo/cloud_registered_full
        --odometry-topic /dynanav/rtx_livo/aft_mapped_to_init
        --pose-source lio_estimate
        --cloud-semantics lio_deskewed_map
        --binary-prefix "$BUILD"
    )
else
    CAPTURE_POSE_SOURCE="livo_post_vio"
    CAPTURE_ODOM_TOPIC="/dynanav/rtx_livo/post_vio_odometry"
    PLANNER_POSE_ARGS=()
    MAP_SOURCE_ARGS=(
        --cloud-topic /dynanav/rtx_livo/cloud_registered_full
        --odometry-topic /dynanav/rtx_livo/aft_mapped_to_init
        --pose-source lio_estimate
        --cloud-semantics lio_deskewed_map
        --binary-prefix "$BUILD"
    )
fi
if $RUN_SLAM; then
    LVFT_SHM="/dev/shm/dynanav_${BASHPID}_$(date +%s%N)_lvft.shm"
    printf '/**:\n  ros__parameters:\n    common:\n      same_pair_vio_handoff: true\n      complete_scan_watermark: true\n    backend.snapshot_directory: "%s"\n' \
        "$RUN/observer/native_keyframes" > "$RUN/handoff_parameters.yaml"
    if [[ "$FRONTEND" == live_frontend ]]; then
        printf '    live_map.frontend_features_shm: "%s"\n    control.soft_zupt_enabled: true\n' "$LVFT_SHM" >> "$RUN/handoff_parameters.yaml"
    fi
    LIO_EXTRA_ARGS=(--frontend "$FRONTEND")
    [[ -n "$FRONTEND_PREFIX" ]] && LIO_EXTRA_ARGS+=(--frontend-prefix "$FRONTEND_PREFIX")
    bash scripts/run_dynanav_lio.sh --binary-prefix "$BUILD" --mode livo "${LIO_EXTRA_ARGS[@]}" \
        --config-dir "$RUN/configuration" \
        --capture-result "$CAL" --observer-namespace /dynanav/rtx_livo \
        --output-dir "$RUN/observer" --lidar-topic /dynanav/lidar_rtx \
        --parameter-override "$RUN/handoff_parameters.yaml" > "$RUN/observer.log" 2>&1 9>&- &
    OBS=$!; PIDS+=("$OBS")
    for _ in $(seq 1 200); do
        [[ -f "$RUN/observer/ready.json" ]] && break
        kill -0 "$OBS" 2>/dev/null || { echo "Estimator exited"; exit 5; }
        sleep .1
    done
    [[ -f "$RUN/observer/ready.json" ]] || { echo "Estimator startup timed out"; exit 6; }
    # Point-cloud SLAM backend: loop closure / prior-map relocalization, publishes
    # map->dynanav_lio_map and /dynanav/backend/corrected_odometry. PRIOR_MAP is an optional saved map directory.
    BACKEND_ARGS=(--spool "$RUN/observer/native_keyframes" --namespace /dynanav/backend
        --odometry-topic /dynanav/rtx_livo/post_vio_odometry --odom-frame dynanav_lio_map
        --save-map "$RUN/map" --config "$RUN/configuration/slam_backend_config.json"
        --status-file "$RUN/backend_status.json")
    if $VERIFIED_MAP_BRIDGE; then
        BACKEND_ARGS+=(--verified-map-dir "$RUN/verified_map" --map-id "$(basename "$RUN")"
            --session-id "session_0" --planner-mailbox "$RUN/capture/interactive"
            --frontend-features-shm "$LVFT_SHM")
    fi
    if [[ -n "${PRIOR_MAP:-}" ]]; then BACKEND_ARGS+=(--prior-map "$PRIOR_MAP"); fi
    # 独立进程组启动轻量监督子进程持有 PGID 并拉起后端，避免同组 SIGINT/SIGTERM 抢在观察者刷出末帧前打断后端，
    # 且由监督子进程在 node.py 退出后立即清扫本 PGID 残余子孙进程，消除按数字 PGID 误杀新进程组的复用窗口。
    SIGNAL_RECEIVED=""
    trap 'SIGNAL_RECEIVED=130' INT
    trap 'SIGNAL_RECEIVED=143' TERM
    trap 'SIGNAL_RECEIVED=129' HUP
    set -m
    (
        trap - EXIT
        backend_child=""
        sup_sig=""
        sup_interrupted=0
        trap 'sup_sig=TERM; sup_interrupted=1; [[ -n "$backend_child" ]] && kill -TERM "$backend_child" 2>/dev/null || true' TERM
        trap 'sup_sig=INT; sup_interrupted=1; [[ -n "$backend_child" ]] && kill -TERM "$backend_child" 2>/dev/null || true' INT
        trap 'sup_sig=HUP; sup_interrupted=1; [[ -n "$backend_child" ]] && kill -TERM "$backend_child" 2>/dev/null || true' HUP
        python3 -m embodied_navigation.localization_mapping.backend.node "${BACKEND_ARGS[@]}" \
            > "$RUN/backend.log" 2>&1 &
        backend_child=$!
        if [[ -n "$sup_sig" ]]; then
            kill -TERM "$backend_child" 2>/dev/null || true
        fi
        backend_rc=0
        while true; do
            sup_interrupted=0
            set +e
            wait "$backend_child"
            rc=$?
            set -e
            if ((sup_interrupted)); then
                continue
            fi
            backend_rc=$rc
            backend_child=""
            break
        done
        backend_child=""
        trap '' TERM INT HUP
        reap_rc=0
        set +e
        reap_pgid_processes "$BASHPID" supervisor "$RUN/map" "$$"
        reap_rc=$?
        set -e
        if ((backend_rc != 0)); then
            exit "$backend_rc"
        fi
        exit "$reap_rc"
    ) 9>&- &
    BACKEND=$!; PIDS+=("$BACKEND")
    set +m
    trap 'exit 130' INT
    trap 'exit 143' TERM
    trap 'exit 129' HUP
    if [[ -n "$SIGNAL_RECEIVED" ]]; then
        exit "$SIGNAL_RECEIVED"
    fi
fi
# Default mode renders sensor physics only (no truth passed to planner/follower);
# --truth-pose explicitly publishes /dynanav/truth/* for SLAM-free PCT+SCAN verification.
/usr/bin/python3 scripts/run_with_bounded_log.py \
    --config "$RUN/configuration/capture_log.json" --output-dir "$RUN/capture_logs" -- \
    "${CAPTURE_PREFIX[@]}" "$ISAAC_ROOT/python.sh" \
    scripts/run_dynanav_experiment.py --output "$RUN/capture" --scene "$SCENE" \
    --capture-log-config "$RUN/configuration/capture_log.json" \
    --point-cloud-source rtx_lidar --semantic-provider none --interactive \
    --interactive-pose-source "$CAPTURE_POSE_SOURCE" --interactive-controller "$NAVIGATION_BACKEND" --frontend "$FRONTEND" \
    --odometry-topic "$CAPTURE_ODOM_TOPIC" --render-backend fabric \
    --spawn-yaw "${SPAWN_YAW_RAD:-0}" --speed "$SPEED" "${EXTRA_CAPTURE_ARGS[@]}" \
    > "$RUN/capture.log" 2>&1 9>&- &
CAP=$!; PIDS=("$CAP" "${PIDS[@]}")
printf '%s\n' "${PIDS[@]}" > "$RUN/owned_pids.txt"
for _ in $(seq 1 900); do
    if $RUN_SLAM; then
        for pid in "$OBS" "$BACKEND"; do
            owned_child_running "$pid" || { echo "Owned dependency exited during capture startup: $pid"; exit 7; }
        done
    fi
    [[ -d "$RUN/capture/interactive" ]] && break
    if ! kill -0 "$CAP" 2>/dev/null; then
        set +e; wait "$CAP"; CODE=$?; set -e
        echo "$CODE" > "$RUN/capture_exit.txt" 2>/dev/null || true
        exit "$CODE"
    fi
    sleep .1
done
if [[ "$NAVIGATION_BACKEND" == pct_scan ]]; then
    /usr/bin/python3 scripts/run_dynanav_pct_scan.py --run-dir "$RUN/capture" \
        --scan-prefix "$SCAN_PREFIX" --speed "$SPEED" --body-support-offset "$PCT_BODY_SUPPORT_OFFSET_M" --pct-start-blind-radius "$PCT_START_BLIND_RADIUS_M" \
        "${PLANNER_POSE_ARGS[@]}" "${EXTRA_PLANNER_ARGS[@]}" \
        > "$RUN/planner.log" 2>&1 9>&- &
    PLANNER=$!; PIDS+=("$PLANNER")
fi
python3 scripts/explore_waypoint_client.py map --run-dir "$RUN/capture" \
    "${MAP_SOURCE_ARGS[@]}" \
    --imu-mount 0.020153064280748367 0 -0.005108955316245556 \
    --extrinsic-translation 0.020153064280748367 0 -0.005108955316245556 \
    --extrinsic-quaternion 0 0 0 1 --sensor-frame go2_imu --base-frame go2_base \
    --duration "$WALL_TIMEOUT_S" --snapshot-interval 1 \
    --export-grid "$RUN/operator_grid" > "$RUN/map.log" 2>&1 9>&- &
MAP=$!; PIDS+=("$MAP")
printf '%s\n' "${PIDS[@]}" > "$RUN/owned_pids.txt"
echo "Live exploration: $RUN"
# A dead observer or planner must not leave an until-stopped capture idling.
while owned_child_running "$CAP"; do
    for pid in "${PIDS[@]}"; do
        [[ "$pid" == "$CAP" ]] && continue
        if ! owned_child_running "$pid"; then
            printf 'owned_child_exited pid=%s %s\n' "$pid" "$(date -u +%FT%T.%NZ)" >> "$RUN/lifecycle.log"
            exit 7
        fi
    done
    sleep .2
done
set +e; wait "$CAP"; CODE=$?; set -e
echo "$CODE" > "$RUN/capture_exit.txt" 2>/dev/null || true
printf 'capture_exit %s %s\n' "$CODE" "$(date -u +%FT%T.%NZ)" >> "$RUN/lifecycle.log" 2>/dev/null || true
exit "$CODE"
