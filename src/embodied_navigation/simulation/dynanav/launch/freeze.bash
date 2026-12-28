# 获得独占锁后冻结本次源文件，准备消息定义及日志进程的所有权检查。
# 先冻结日志预算，启用定位建图时同时复制标定文件和参数。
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
# 所有模式都从同一构建前缀读取完整扫描消息定义。
export PYTHONPATH="$BUILD/install/ros/lib/python3.12/site-packages:$PYTHONPATH"
export LD_LIBRARY_PATH="$BUILD/install/ros/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
export AMENT_PREFIX_PATH="$BUILD/install/ros${AMENT_PREFIX_PATH:+:$AMENT_PREFIX_PATH}"
source "$BUILD/capture_message_env.sh"
# 采集日志进程创建独立进程组，若意外退出，只接管本次运行的采集组。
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
