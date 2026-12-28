# 由原生启动器调用，使用本次已冻结的配置和现有进程组清理函数。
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
    # 同一覆盖文件启用后端逐帧取走的有界关键帧快照。
    printf '/**:\n  ros__parameters:\n    common:\n      same_pair_vio_handoff: true\n      complete_scan_watermark: true\n    backend.snapshot_directory: "%s"\n' \
        "$RUN/observer/native_keyframes" > "$RUN/handoff_parameters.yaml"
    "${LIO_RESOURCES[@]}" bash scripts/run_dynanav_lio.sh "${LIO_CPU[@]}" --binary-prefix "$BUILD" --mode livo \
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
    # 后端发布闭环或先验重定位后的变换与校正里程计。可选的先验地图必须显式指定。
    BACKEND_ARGS=(--spool "$RUN/observer/native_keyframes" --namespace /dynanav/backend
        --odometry-topic /dynanav/rtx_livo/post_vio_odometry --odom-frame dynanav_lio_map
        --save-map "$RUN/map" --config "$RUN/configuration/slam_backend_config.json"
        --status-file "$RUN/backend_status.json")
    if [[ -n "${PRIOR_MAP:-}" ]]; then
        BACKEND_ARGS+=(--prior-map "$PRIOR_MAP")
    fi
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
# 默认只渲染物理传感器。独立真值诊断模式才发布真值用于规划验证。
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
    "${MAP_SOURCE_ARGS[@]}" "${OPERATOR_GRID_ARGS[@]}" \
    --imu-mount 0.020153064280748367 0 -0.005108955316245556 \
    --extrinsic-translation 0.020153064280748367 0 -0.005108955316245556 \
    --extrinsic-quaternion 0 0 0 1 --sensor-frame go2_imu --base-frame go2_base \
    --duration "$WALL_TIMEOUT_S" --snapshot-interval 1 \
    --export-grid "$RUN/operator_grid" > "$RUN/map.log" 2>&1 9>&- &
MAP=$!; PIDS+=("$MAP")
printf '%s\n' "${PIDS[@]}" > "$RUN/owned_pids.txt"
