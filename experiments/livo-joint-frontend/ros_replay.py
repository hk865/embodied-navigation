"""原 ROS 发布订阅复核。以相同单组配置清空串行回放入口并独立抓取实际发布位姿。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import struct
import subprocess
import time

import numpy as np
import rclpy
import rosbag2_py as bag
import yaml
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, Imu, PointCloud2
from std_msgs.msg import String


def fingerprint(file):
    with file.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def capture(args, output, settings, processes):
    names = [settings[k + "_topic"] for k in ("imu", "lid", "img")]
    if not settings["img_en"]:
        names.pop()
    rclpy.init(args=[])
    node = rclpy.create_node("reference_capture")
    pubs = {n: node.create_publisher(cls, n, 256)
            for n, cls in zip(names, (Imu, PointCloud2, Image))}
    tracks = {k: [] for k in ("aft_mapped_to_init", "post_vio_odometry")}
    if not settings["img_en"]:
        del tracks["post_vio_odometry"]
    status = []

    def save_pose(key, msg):
        t = msg.header.stamp
        p, q = msg.pose.pose.position, msg.pose.pose.orientation
        xyzq = " ".join(f"{v:.17g}" for v in (p.x, p.y, p.z, q.x, q.y, q.z, q.w))
        tracks[key].append(f"{t.sec}.{t.nanosec:09d} {xyzq}\n")

    subs = [node.create_subscription(Odometry, "/" + k,
                                     lambda msg, k=k: save_pose(k, msg), 512) for k in tracks]
    if settings["img_en"]:
        subs.append(node.create_subscription(String, "/post_vio_odometry_status",
                                         lambda msg: status.append(msg.data), 512))

    def spin_to(deadline):
        while (left := deadline - time.monotonic()) > 0:
            if any(p.poll() is not None for p in processes):
                raise RuntimeError("child exited during replay")
            rclpy.spin_once(node, timeout_sec=min(0.025, left))

    reader = bag.SequentialReader()
    reader.open(bag.StorageOptions(uri=str(args.bag), storage_id="mcap"), bag.ConverterOptions("", ""))
    reader.set_filter(bag.StorageFilter(topics=names))
    deadline = time.monotonic() + 20
    while not (all(p.get_subscription_count() == 1 for p in pubs.values()) and
               all(s.get_publisher_count() == 1 for s in subs)):
        if time.monotonic() > deadline:
            raise RuntimeError("topic endpoints missing or ambiguous")
        spin_to(time.monotonic() + 0.1)
    spin_to(time.monotonic() + 0.5)
    loaded = Path(f"/proc/{processes[-1].pid}/maps").read_text()
    library = args.root / "frozen" / args.library / "libfast_livo2_core.so"
    if str(library) not in loaded:
        raise RuntimeError("library path did not match requested variant")
    counts = dict.fromkeys(names, 0)
    digest = hashlib.sha256()
    first = None
    lag = []
    while reader.has_next():
        topic, raw, stamp = reader.read_next()
        if first is None:
            first, start = stamp, time.monotonic()
        if args.seconds and stamp - first >= round(args.seconds * 1e9):
            break
        target = start + (stamp - first) * 1e-9 / args.rate
        spin_to(target)
        lag.append(time.monotonic() - target)
        pubs[topic].publish(raw)
        counts[topic] += 1
        digest.update(struct.pack("<qBI", stamp, names.index(topic), len(raw)))
        digest.update(raw)
    spin_to(time.monotonic() + 4)
    for key, rows in tracks.items():
        (output / ("received_" + key + ".tum")).write_text("".join(rows))
    (output / "status.jsonl").write_text("".join(s + "\n" for s in status))
    node.destroy_node()
    rclpy.shutdown()
    return dict(inputs=counts, input_sha=digest.hexdigest(), first_ns=first,
                lag_p99_ms=1000 * sorted(lag)[int(len(lag)*0.99)],
                outputs={k: len(v) for k, v in tracks.items()}, status=len(status),
                applied=sum(json.loads(row)["visual_update_applied"] for row in status),
                library_sha=fingerprint(library))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("root", "bag", "template"):
        parser.add_argument("--" + key, type=Path, required=True)
    parser.add_argument("--library", required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--seconds", type=float, default=0)
    parser.add_argument("--rate", type=float, default=0.75)
    args = parser.parse_args()
    output = args.root / args.label
    output.mkdir(parents=True, exist_ok=False)
    for key in ("camera.yaml", "transport.xml"):
        shutil.copyfile(args.template / key, output / key)
    cfg = yaml.safe_load((args.template / "frontend.yaml").read_text())
    params = cfg["/**"]["ros__parameters"]
    params["experiment"]["mcap"] = ""
    (output / "frontend.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    exe = args.root / "install/fast_livo2_ros/lib/fast_livo2_ros/fastlivo_mapping"
    server = Path(shutil.which("ros2")).parents[1] / "lib/demo_nodes_cpp/parameter_blackboard"
    commands = [[server, "--ros-args", "--params-file", "camera.yaml"],
                [exe, "--ros-args", "--params-file", "frontend.yaml", "--params-file", "camera.yaml"]]
    record = dict(vars(args), complete=False, cpu=sorted(os.sched_getaffinity(0)), exe=fingerprint(exe),
                  domain=os.environ["ROS_DOMAIN_ID"])
    processes = []
    try:
        for name, cmd in zip(("camera", "frontend"), commands):
            with (output / (name + ".log")).open("w") as f:
                processes.append(subprocess.Popen(cmd, cwd=output, stdout=f, stderr=subprocess.STDOUT))
            time.sleep(0.25)
        record.update(capture(args, output, params["common"], processes))
        record["published"] = True
    finally:
        for proc in reversed(processes):
            if proc.poll() is None:
                proc.send_signal(signal.SIGINT)
                try:
                    proc.wait(timeout=8)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        record["exits"] = [p.returncode for p in processes]
        if record.get("published") and record["exits"] == [0, 0]:
            for key in record["outputs"]:
                send = np.loadtxt(output/(key+".tum"), ndmin=2)
                receive = np.loadtxt(output/("received_"+key+".tum"), ndmin=2)
                record["same_"+key] = bool(np.array_equal(send, receive))
                reference = np.loadtxt(args.template/(key+".tum"), ndmin=2)
                record["same_serial_"+key] = bool(np.array_equal(send, reference))
            record["same_windows"] = (fingerprint(output/"windows.csv") ==
                                      fingerprint(args.template/"windows.csv"))
            record["complete"] = (record["same_aft_mapped_to_init"] and
                                  record["same_post_vio_odometry"] and
                                  record["status"] == record["outputs"]["post_vio_odometry"])
        (output / "receipt.json").write_text(json.dumps(record, indent=2, default=str) + "\n")
        print(record)
    if not record["complete"]:
        raise RuntimeError("ROS capture incomplete")


if __name__ == "__main__":
    main()
