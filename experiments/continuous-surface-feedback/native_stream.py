"""从原始 MCAP 逐包驱动隔离的原生三路回调，不订阅历史里程计或地图快照。"""

import argparse
from collections import Counter
import hashlib
import os
from pathlib import Path
import struct
import subprocess
import time

from ament_index_python.packages import get_package_prefix
import numpy as np
import yaml

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from read_recording import COMPLETE_SCAN_TOPIC, open_recording
from visits import BAGS, MAPS, VISITS

CHANNELS = {"/dynanav/imu": 1, COMPLETE_SCAN_TOPIC: 2, "/dynanav/camera": 3}


def packets(bag, writer, limit, bridge=None):
    """按记录端顺序直通 CDR，避免再次编码源时间戳。短跑时由接收端在规定帧数关闭管道。"""
    reader = open_recording(bag, CHANNELS)
    hashes = hashlib.sha256()
    counts = Counter()
    while reader.has_next():
        topic, data, received = reader.read_next()
        if bridge is not None and bridge.pacing is not None:
            bridge.pacing.send(received, topic == "/dynanav/imu")
        head = struct.pack("<II", CHANNELS[topic], len(data))
        try:
            for block in (head, data):
                # 无缓冲管道在大帧传输过程中收到信号时可能只写出一部分。
                tail = memoryview(block)
                while tail:
                    tail = tail[writer.write(tail):]
        except BrokenPipeError:
            if not limit:
                raise
            break
        counts[topic] += 1
        hashes.update(head)
        hashes.update(data)
        if bridge is not None:
            bridge.advance(topic, data)
            if bridge.pacing is not None:
                bridge.pacing.confirm()
            if limit and len(bridge.rows) == limit:
                break
    return dict(sent=dict(counts), digest=hashes.hexdigest())


def parameters(mission, out, namespace):
    """从本次任务配置生成隔离命名空间下的原生回放参数。"""
    spec = load_json(mission/"observer"/"launch.json")
    files = [mission/"configuration"/name for name in ("fastlivo_livo.yaml", "camera_rgbd.yaml",
                                                       "fastlivo_rtx_os1_32.yaml")]
    pair = yaml.safe_load((mission/"handoff_parameters.yaml").read_text())["/**"]["ros__parameters"]["common"]
    # 只接入原先同帧移交与认证扫描选项，不在回放时打开旧的快照输出目录。
    handoff = out/"pair.yaml"
    handoff.write_text(yaml.safe_dump({"/**": {"ros__parameters": {"common": pair}}}))
    files += [handoff, mission/"observer"/"capture_calibration.yaml"]
    if sha256_file(files[-1]) != spec["capture_calibration_sha256"]:
        raise ValueError("相机标定与原始启动收据不符")
    args = ["--ros-args"]
    for file in files:
        args.extend(["--params-file", str(file)])
    args += ["-r", "__ns:="+namespace]
    # 只复用原始话题映射的名称，新的命名空间和独立通信域隔离所有原生输出。
    for entry in spec["command"]:
        if entry.startswith("/") and ":=" in entry:
            topic = entry.split(":=", 1)[0]
            args += ["-r", topic+":="+namespace+topic]
    camera = ["--ros-args", "--params-file", str(files[1]), "--params-file", str(files[-1]),
              "-r", "__ns:="+namespace, "-r", "__node:=parameter_blackboard"]
    return args, camera, {p.name: sha256_file(p) for p in files}


def run_trial(source, build, prior, visit, arm, out, domain, limit=0, bridge=None):
    """用同一批传感器消息运行指定原生对照臂并保存收据。"""
    meta = load_json(prior.with_suffix(".json"))
    if visit in meta["map"] or meta["map"] not in MAPS or meta["sha256"] != sha256_file(prior):
        raise ValueError("冻结图版本不符或包含本趟输入")
    target = "original" if arm == "original" else "instrumented"
    binary = build/target
    record = load_json(build/"build.json")
    if sha256_file(binary) != record["binaries"][target]:
        raise ValueError("原生程序与编译收据不同")
    out.mkdir(parents=True, exist_ok=False)
    ros = out/"ros"
    ros.mkdir()
    args, camera, calibration = parameters(source/VISITS[visit]/"mission", out, f"/surface_test_{os.getpid()}")
    env = dict(os.environ, ROS_DOMAIN_ID=str(domain), ROS_AUTOMATIC_DISCOVERY_RANGE="LOCALHOST",
               ROS_LOG_DIR=str(ros), DEMO_RUN_DIR=str(out))
    server = Path(get_package_prefix("demo_nodes_cpp"))/"lib"/"demo_nodes_cpp"/"parameter_blackboard"
    mode = arm if arm != "original" else "local"
    channels = (bridge.client.fileno(),) if bridge is not None else ()
    command = [str(binary), mode, str(prior), str(limit), *map(str, channels), *args]
    begin = time.monotonic()
    with (out/"console.log").open("wb") as log:
        board = subprocess.Popen([str(server), *camera], stdout=log, stderr=log, env=env, cwd=out)
        try:
            with subprocess.Popen(command, stdin=subprocess.PIPE, stdout=log, stderr=log, env=env,
                                  cwd=out, bufsize=0, pass_fds=channels) as proc:
                if bridge is not None:
                    bridge.client.close()
                try:
                    stream = packets(source/(BAGS[visit]+"-input")/"bag", proc.stdin, limit, bridge)
                finally:
                    if bridge is not None:
                        bridge.server.close()
                proc.stdin.close()
                if proc.wait(timeout=60):
                    raise RuntimeError("原生回放未完成，请查看本臂控制台")
        finally:
            board.terminate()
            board.wait(timeout=15)
    path = out/"states.txt"
    rows = np.loadtxt(path, ndmin=2)
    if (np.diff(rows[:, 0]) <= 0).any() or not np.isfinite(rows).all() or (limit and len(rows) != limit):
        raise ValueError("原生输出不完整")
    selection = np.loadtxt(out/"selection.txt", ndmin=2)
    if len(selection) != len(rows) or (selection[:, 0] > rows[:, 4]).any():
        raise ValueError("选择计数与估计帧不对应")
    summary = dict(arm=arm, map=meta["map"], selection=sha256_file(out/"selection.txt"),
                   guard=selection.sum(0).astype(int).tolist(), visit=visit, prior=meta["sha256"], calibration=calibration,
                   binary=record["binaries"][target], sha256=sha256_file(path), stream=stream, frames=len(rows),
                   wall_s=time.monotonic()-begin, cpu=sorted(os.sched_getaffinity(0)),
                   events=int(rows[-1, 1]), used=rows[:, 3:8].sum(0).astype(int).tolist(),
                   p95_ms=np.percentile(rows[:, [2, 8]], 95, axis=0).tolist())
    if (out/"times.txt").is_file():
        times = np.loadtxt(out/"times.txt", ndmin=2)
        summary["times"] = sha256_file(out/"times.txt")
        active = times[:, 0] > 0
        if arm in ("drift", "timed_map", "timed_budget", "averaged",
                   "velocity_map", "velocity_local", "velocity_budget", "velocity_mean"):
            np.testing.assert_array_equal(times[:, 0], rows[:, 4])
            if active.any():
                summary["interval"] = np.percentile(times[active, 1:], [0, 50, 100], axis=0).tolist()
    if bridge is not None:
        summary["handoff"] = bridge.finish(out, rows)
    atomic_write_json(out/"result.json", summary, indent=2)
    print(visit, arm, len(rows), summary["used"], summary["p95_ms"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "build", "prior"):
        parser.add_argument(name, type=lambda p: Path(p).resolve())
    parser.add_argument("visit", choices=VISITS)
    parser.add_argument("arm", choices=("original", "local", "map", "vision", "both", "budget", "blend", "sparse_blend",
                                         "drift", "timed_map", "timed_budget", "averaged",
                                         "velocity_map", "velocity_local", "velocity_budget", "velocity_mean"))
    parser.add_argument("out", type=lambda p: Path(p).resolve())
    parser.add_argument("--domain", type=int, required=True)
    parser.add_argument("--limit", type=int, default=0)
    run_trial(**vars(parser.parse_args()))
