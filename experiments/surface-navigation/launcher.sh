#!/usr/bin/env bash
# 由原生启动器按显式配置载入，沿用同一运行目录、依赖监控及退出清理。
if $TRUTH_POSE || $BACKEND_POSE; then
    echo "表面实验需单独指定测量控制源"; exit 2
fi
[[ -f "$SURFACE_PROFILE" ]] || { echo "找不到表面实验配置"; exit 2; }

prepare_surface() {
    local profile="$RUN/configuration/surface.json"
    cp -- "$SURFACE_PROFILE" "$profile"
    SURFACE_CONTROL=$(/usr/bin/python3 - "$profile" <<'PY'
import json
from pathlib import Path
import shutil
import sys

profile = Path(sys.argv[1])
settings = json.loads(profile.read_text())
if settings.get("sensor_writer"):
    shutil.copyfile(settings["sensor_writer"], profile.with_name("sensor_writer.xml"))
print(settings["control"])
PY
)
    [[ "$SURFACE_CONTROL" =~ ^(native|anchor|tracking|inertial)$ ]] || { echo "未知控制源"; exit 2; }
    # 只给 Isaac 的传感器写端加载该配置，保留前端、控制和录包各自的接收配置。
    if [[ -f "$RUN/configuration/sensor_writer.xml" ]]; then
        CAPTURE_PREFIX+=(env "FASTRTPS_DEFAULT_PROFILES_FILE=$RUN/configuration/sensor_writer.xml")
    fi
    ROS_PY_PATH=$PYTHONPATH
    ROS_LIB_PATH=$LD_LIBRARY_PATH
}

launch_surface() {
    local roots="$PWD/experiments"
    local raw="/dynanav/rtx_livo/post_vio_odometry"
    local align="/dynanav/surface/anchor"
    if [[ "$SURFACE_CONTROL" != native ]]; then
        if [[ "$SURFACE_CONTROL" == inertial ]]; then align=$raw; fi
        CAPTURE_POSE_SOURCE=backend_corrected
        CAPTURE_ODOM_TOPIC="/dynanav/surface/$SURFACE_CONTROL"
        PLANNER_POSE_ARGS=(--pose-source "$CAPTURE_POSE_SOURCE" --vio-topic "$CAPTURE_ODOM_TOPIC"
                           --raw-vio-topic "$raw" --alignment-topic "$align")
    fi
    # 使用系统 ROS 的数值库。仿真器的 Python 依赖只留在原来的进程链中。
    PYTHONPATH="$roots/isaac-surface-reconstruction:$roots/isaac-robot-reconstruction:$roots/continuous-surface-feedback:$ROS_PY_PATH" \
        LD_LIBRARY_PATH="$ROS_LIB_PATH" FASTRTPS_DEFAULT_PROFILES_FILE="$PWD/configs/simulation/dynanav/observer_udp_rx4m.xml" \
        /usr/bin/python3 -B "$roots/surface-navigation/live_feed.py" "$RUN/configuration/surface.json" \
        > "$RUN/surface.log" 2>&1 9>&- &
    SURFACE=$!
    PIDS+=("$SURFACE")
    for _ in $(seq 1 300); do
        owned_child_running "$SURFACE" || { echo "表面定位进程启动失败"; exit 7; }
        [[ -f "$RUN/surface/ready.json" ]] && return 0
        sleep .1
    done
    echo "未收到表面定位就绪回执"; exit 7
}
