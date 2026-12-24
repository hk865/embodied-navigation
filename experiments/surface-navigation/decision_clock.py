"""在原生动作结束后的读图间隙使用物理暂停。没有速度接口，也不生成任何目标。"""

import argparse
from pathlib import Path
import time

from embodied_navigation.common.runtime_io import atomic_write_json, load_json


def idle(observation):
    """判断动作已结束、速度请求归零且机体已站稳。"""
    actions = observation["waypoints"]
    return (observation["status"] == "idle" and actions["active_seq"] is None and not actions["queued"]
            and observation["pose"]["fresh"] and not any(observation["command"]["last_request"]))


def wait_for(read, timeout):
    """在规定时限内等待读图所需的状态。"""
    until = time.monotonic()+timeout
    while time.monotonic() < until:
        try:
            if value := read():
                return value
        except FileNotFoundError:
            pass
        time.sleep(.05)
    raise TimeoutError("未取得原生暂停回执或新的空闲位姿，请检查原生收据")


def change(run, pause):
    """在未执行动作的读图阶段请求暂停或恢复物理步进。"""
    box = run/"capture"/"interactive"

    def observation():
        return load_json(box/"observation.json")

    if pause:
        def ready():
            row = observation()
            return row if row["sim_s"] >= 14. and idle(row) else None

        start = wait_for(ready, 160)
        # 在上个动作终结后继续站稳，给实测图和控制器留出新观测。
        def settled():
            row = ready()
            return row and row["sim_s"] >= start["sim_s"]+2.

        wait_for(settled, 10)
    previous = observation()
    atomic_write_json(box/"pause_request.json", dict(paused=pause, reason="waypoint_review"))
    wait_for(lambda: load_json(box/"pause_status.json")["paused"] is pause, 6)
    if not pause:
        # 暂停期间没有时钟推进，恢复后必须等待新的传感器样本，沿用原生新鲜度判定。
        def updated():
            row = observation()
            return idle(row) and row["odom_stamp_s"] > previous["sim_s"] and row["sim_s"] >= previous["sim_s"]+1.

        wait_for(updated, 10)
    print("暂停读图" if pause else "已恢复", observation()["sim_s"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("run", type=Path)
    cli.add_argument("action", choices=("pause", "resume"))
    args = cli.parse_args()
    change(args.run, args.action == "pause")
