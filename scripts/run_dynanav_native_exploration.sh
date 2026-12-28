#!/usr/bin/env bash
# 原生 RTX、PCT 与 SCAN 由本启动器管理，机身指令仍由 RoboGauge 执行。
# 默认采用真实前端的视觉更新后位姿和建图后端。
# 真值诊断需要独立显式指定，使用仿真去畸变和仿真位姿。
set -Eeo pipefail
for argument in "$@"; do
    if [[ "$argument" == --help || "$argument" == -h ]]; then
        cat <<'EOF'
Usage: run_dynanav_native_exploration.sh [NEW_RUN_DIRECTORY] [--until-stopped] [--backend-pose] [--truth-pose] [--with-slam-observer] [--scan-prefix INSTALL_DIRECTORY] [--isaac-root DIRECTORY] [--pct-max-grid-cells COUNT] [--local-map-window-s SECONDS] [--local-map-radius-m METERS] [--local-recovery-window-s SECONDS] [--overview-eye-base X Y Z] [--overview-focus-base X Y Z] [--experiment-config JSON_PATH] [--livo-config YAML_PATH] [--backend-config JSON_PATH] [--operator-resolution-m METERS] [--lio-threads COUNT] [--lio-cpu CPU] [--shutdown-grace-s SECONDS]
Defaults:
  --shutdown-grace-s SECONDS
                   覆盖停靠、辅助进程退出和后端保存的宽限秒数，默认分别是 20、10、90。
  --backend-config configs/localization_mapping/slam_combined_lidar_gravity_ba.json
                   室内重力校准和滑窗、全局平面优化，室外坡地用 configs/localization_mapping/slam_combined_lidar_ba_outdoor.json。相对路径从调用方当前目录（caller's PWD）解析。
EOF
        exit 0
    fi
done
CALLER_PWD="$PWD"
cd "$(dirname "$0")/.."
source /opt/ros/jazzy/setup.bash
set -a; source .env.local; set +a
export PYTHONPATH="$PWD/src${PYTHONPATH:+:$PYTHONPATH}"
# 以当前源码包定位同版的启动片段。读取脚本必须在本进程内，以保留文件锁和进程所有权。
launcher_dir="$(command python3 -B -P -c 'from pathlib import Path; from embodied_navigation.simulation import dynanav; print(Path(dynanav.__file__).resolve().parent / "launch")')"
builtin source "$launcher_dir/prepare.bash"
exec 9>/tmp/embodied-navigation-isaac-exclusive.lock
flock -n 9 || { echo "An experiment already owns the simulator"; exit 3; }
if pgrep -f '^([^[:space:]]*/kit/python/bin/python3|[^[:space:]]*/kit/kit|[^[:space:]]*/fastlivo_mapping)([[:space:]]|$)' >/dev/null; then
    echo "A simulator or estimator is already running; left it unchanged"; exit 4
fi
builtin source "$launcher_dir/freeze.bash"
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
cleanup() {
    local status=$? deadline pid child_status backend_exit=0
    trap - EXIT
    trap '' INT TERM HUP
    rm -f "${STAGED_BACKEND_CONFIG:-}"
    # 终端停车期间测量链仍须运行。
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
    # 先终止前端等辅助进程，给后端留出排空和保存时间。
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
builtin source "$launcher_dir/wiring.bash"
echo "Live exploration: $RUN"
# 任一辅助进程退出都不能让交互采集在原地空转。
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
