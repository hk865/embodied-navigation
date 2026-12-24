# 仅回收本次启动器拥有的进程，并保留终端停车和后端保存的宽限时间。
# 采集日志器拥有独立会话，意外退出时也只回收这次采集的进程组。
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

run_exploration_capture() {
    # 默认只渲染传感器物理量，只有显式真值对照才能向规划和控制提供仿真位姿。
    /usr/bin/python3 scripts/run_with_bounded_log.py \
        --config "$RUN/configuration/capture_log.json" --output-dir "$RUN/capture_logs" -- \
        "${CAPTURE_PREFIX[@]}" "$ISAAC_ROOT/python.sh" \
        scripts/run_dynanav_experiment.py --output "$RUN/capture" --scene "$SCENE" \
        --capture-log-config "$RUN/configuration/capture_log.json" \
        --point-cloud-source rtx_lidar --semantic-provider none --interactive \
        --interactive-pose-source "$CAPTURE_POSE_SOURCE" --interactive-controller "$NAVIGATION_BACKEND" \
        --odometry-topic "$CAPTURE_ODOM_TOPIC" --render-backend fabric \
        --spawn-yaw "${SPAWN_YAW_RAD:-0}" --speed "$SPEED" "${EXTRA_CAPTURE_ARGS[@]}" \
        > "$RUN/capture.log" 2>&1 9>&- &
    CAP=$!; PIDS=("$CAP" "${PIDS[@]}")
    printf '%s\n' "${PIDS[@]}" > "$RUN/owned_pids.txt"
    for _ in $(seq 1 900); do
        if $RUN_SLAM; then
            for pid in "$OBS" "$BACKEND" ${SURFACE:+"$SURFACE"}; do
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
    # 观测或规划进程退出时，不能让常驻采集继续空转。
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
}
