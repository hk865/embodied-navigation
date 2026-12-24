# 按已冻结的配置连接定位源、地图观测、原生前端与后端监督进程。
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
else
    if $BACKEND_POSE; then
        CAPTURE_POSE_SOURCE="backend_corrected"
        CAPTURE_ODOM_TOPIC="/dynanav/backend/corrected_odometry"
        PLANNER_POSE_ARGS=(--pose-source backend_corrected --vio-topic "$CAPTURE_ODOM_TOPIC"
                           --raw-vio-topic /dynanav/rtx_livo/post_vio_odometry)
    else
        CAPTURE_POSE_SOURCE="livo_post_vio"
        CAPTURE_ODOM_TOPIC="/dynanav/rtx_livo/post_vio_odometry"
        PLANNER_POSE_ARGS=()
    fi
    MAP_SOURCE_ARGS=(
        --cloud-topic /dynanav/rtx_livo/cloud_registered_full
        --odometry-topic /dynanav/rtx_livo/aft_mapped_to_init
        --pose-source lio_estimate
        --cloud-semantics lio_deskewed_map
        --binary-prefix "$BUILD"
    )
fi
if $RUN_SLAM; then
    # 同一份覆盖配置还启用限量关键帧导出，由后端消费并清理。
    printf '/**:\n  ros__parameters:\n    common:\n      same_pair_vio_handoff: true\n      complete_scan_watermark: true\n    backend.snapshot_directory: "%s"\n' \
        "$RUN/observer/native_keyframes" > "$RUN/handoff_parameters.yaml"
    if (( RECONSTRUCTION_FRAMES > 0 )); then
        printf '    backend.reconstruction_frames: %s\n' "$RECONSTRUCTION_FRAMES" >> "$RUN/handoff_parameters.yaml"
    fi
    "${OBSERVER_PREFIX[@]}" bash scripts/run_dynanav_lio.sh --binary-prefix "$BUILD" --mode livo \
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
    # 点云后端执行回环或先验地图重定位，发布地图换系和校正里程计。PRIOR_MAP 可选。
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
