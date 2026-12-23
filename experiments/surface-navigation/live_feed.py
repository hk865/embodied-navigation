"""连续面复访的在线发布器。输入为当前三路传感器和原生视觉后里程计，输出独立测量话题。"""

from collections import Counter
from functools import partial
from pathlib import Path
import signal
import sys
from time import monotonic_ns

import cv2
import numpy as np
import rclpy
from rclpy.qos import QoSProfile, ReliabilityPolicy
from rclpy.signals import SignalHandlerOptions
from nav_msgs.msg import Odometry

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.backend.node import pose_matrix, write_pose
from feedback import ARMS, CausalFeedback
from live_surface import LiveSurface, IMU, POST, TYPES
from observable_map import FrozenSurface, read_guard
from online_prediction import InertialFollower
from pose_continuity import MotionContinuity
from read_recording import message_stamp_ns
from replay_feedback import write_trace
from tracking_clock import recent_anchor

OUTPUTS = {name: "/dynanav/surface/"+name for name in ("anchor", "inertial", "tracking")}


def odometry(stamp, parent, child, matrix):
    msg = Odometry()
    msg.header.stamp = stamp
    msg.header.frame_id = parent
    msg.child_frame_id = child
    write_pose(msg.pose.pose, matrix)
    return msg


class Listener:
    def __init__(self, system, node):
        self.system = system
        self.node = node
        self.publishers = {k: node.create_publisher(Odometry, topic, 32) for k, topic in OUTPUTS.items()}
        self.filters = {k: (InertialFollower(), MotionContinuity()) for k in ("inertial", "tracking")}
        self.counts = Counter()
        self.rows, self.poses, self.camera, self.predicted = [], [], [], []
        self.raw, self.child = None, None
        self.last_imu = -1
        # 采集器使用可靠传感器发布。原生里程计单独兼容尽力交付的前端。
        for name, cls in TYPES.items():
            policy = ReliabilityPolicy.BEST_EFFORT if name == POST else ReliabilityPolicy.RELIABLE
            node.create_subscription(cls, name, partial(self.receive, name),
                                     QoSProfile(depth=256, reliability=policy))

    def receive(self, topic, message):
        arrived = monotonic_ns()
        self.counts[topic] += 1
        if topic == IMU:
            if message_stamp_ns(message) <= self.last_imu:
                self.counts["old_imu"] += 1
                return
            self.last_imu = message_stamp_ns(message)
        if topic == POST and self.rows and message_stamp_ns(message) <= self.rows[-1]["stamp"]:
            self.counts["old_post"] += 1
            return
        result = self.system.push(topic, message)
        if topic == IMU:
            self.predict(message)
        elif result:
            pose, camera, row = result
            world = pose_matrix(pose.pose)
            self.raw, self.child = message.header.frame_id, message.child_frame_id
            anchor = odometry(message.header.stamp, pose.header.frame_id, self.child, world)
            self.publishers["anchor"].publish(anchor)
            self.filters["tracking"][0].correct(row["stamp"], world)
            self.filters["inertial"][0].correct(row["stamp"], self.system.history[-1][1])
            row.update(arrived=arrived, published=monotonic_ns(), last_imu=self.last_imu)
            self.rows.append(row)
            self.poses.append(world)
            self.camera.append(camera)
            if len(self.rows) % 100 == 0:
                print(len(self.rows), row["stamp"], self.counts, Counter(r["state"] for r in self.rows), flush=True)

    def predict(self, message):
        stamp, _, sample = self.system.imu[-1]
        sample = np.asarray(sample)
        now = monotonic_ns()
        indices = []
        for name, (follower, blend) in self.filters.items():
            target = follower.step(stamp, sample)
            if target is None or follower.velocity is None:
                self.counts[name+"_cold"] += 1
                continue
            row = self.rows[follower.active]
            if not recent_anchor(stamp-row["stamp"], now-row["arrived"]):
                self.counts[name+"_expired"] += 1
                continue
            # 断流时停止发布，恢复后从新解重启，避免用末速度跨越空白区间。
            if blend.stamp is not None and stamp-blend.stamp > 250_000_000:
                blend.previous = None
            matrix = blend.step(stamp, sample[:3], target, follower.velocity)
            frame = "surface_map" if name == "tracking" else self.raw
            self.publishers[name].publish(odometry(message.header.stamp, frame, self.child, matrix))
            self.counts[name] += 1
            indices.append(follower.active)
        if indices:
            self.predicted.append((stamp, *indices, monotonic_ns()))

    def finish(self, out, inputs):
        if self.rows:
            write_trace(out, "feedback", self.rows, self.poses, self.camera, inputs)
            np.save(out/"indices.npy", np.asarray(self.predicted, dtype=np.int64))
        atomic_write_json(out/"closed.json", dict(messages=dict(self.counts), anchors=len(self.rows),
                          high_rate=len(self.predicted), **inputs), indent=2)


def run(path):
    cfg = load_json(path)
    out = path.parents[1]/"surface"
    out.mkdir()
    cv2.setNumThreads(1)
    model = Path(cfg["model"])
    sys.path.append(str(model/"packages"))
    surface = FrozenSurface(Path(cfg["source"]), model, "ABC")
    if surface.revision != cfg["revision"]:
        raise ValueError("定位地图已发生变化")
    estimator = CausalFeedback(surface, read_guard(Path(cfg["guard"])), ARMS["sweep"])
    inputs = dict(arm="sweep", revision=surface.revision, control=cfg["control"], outputs=OUTPUTS,
                  inputs=list(TYPES), settings=sha256_file(path))
    rclpy.init(args=[], signal_handler_options=SignalHandlerOptions.NO)
    node = rclpy.create_node("surface_localization")
    listener = Listener(LiveSurface(estimator, cfg["mount"], 2304), node)
    stopping = False

    def stop(*_):
        nonlocal stopping
        stopping = True

    for event in (signal.SIGTERM, signal.SIGINT):
        signal.signal(event, stop)
    atomic_write_json(out/"ready.json", inputs, indent=2)
    try:
        while not stopping and rclpy.ok():
            rclpy.spin_once(node, timeout_sec=.1)
    finally:
        node.destroy_node()
        rclpy.shutdown()
        listener.finish(out, inputs)


if __name__ == "__main__":
    run(Path(sys.argv[1]))
