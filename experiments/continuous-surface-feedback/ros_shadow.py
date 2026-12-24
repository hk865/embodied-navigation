"""从实收 MCAP 到隔离 ROS 2 回调再到位姿订阅者，按记录端时间节拍核验有限队列。"""

import argparse
from functools import partial
import os
from pathlib import Path
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped

from embodied_navigation.common.runtime_io import load_json
from replay_clock import ReplayClock
from replay_feedback import write_trace
from feedback import ARMS, CausalFeedback
from live_surface import LiveSurface, TYPES, POST
from embodied_navigation.localization_mapping.backend.node import pose_matrix
from observable_map import FrozenSurface, read_guard
from photometric_factors import PatchLibrary
from read_recording import arrivals, message_stamp_ns
from visits import BAGS, MAPS, VISITS


def wait_until(node, ready):
    """驱动隔离节点处理回调，等待发布订阅链路就绪。"""
    limit = time.monotonic()+10.
    while not ready():
        rclpy.spin_once(node, timeout_sec=.03)
        if time.monotonic() >= limit:
            raise TimeoutError("隔离 ROS 消息未在测试期限内到达")


class IsolatedTest:
    """发送端、估计器和订阅端使用进程专用话题。不发布 TF、里程计替代品或速度。"""

    def __init__(self, system):
        self.system = system
        self.node = rclpy.create_node("surface_shadow", namespace=f"/surface_test_{os.getpid()}")
        self.senders = {}
        self.results, self.rows, self.cameras = [], [], []
        self.count = 0
        for topic, cls in TYPES.items():
            key = topic.lstrip("/")
            self.node.create_subscription(cls, key, partial(self.receive, topic), 10)
            self.senders[topic] = self.node.create_publisher(cls, key, 10)
        self.publisher = self.node.create_publisher(PoseStamped, "estimated_pose", 10)
        self.node.create_subscription(PoseStamped, "estimated_pose", self.observe, 10)

    def receive(self, topic, msg):
        """将订阅到的实测消息交给表面估计器。"""
        result = self.system.push(topic, msg)
        self.count += 1
        if result:
            output, camera, values = result
            self.rows.append(values)
            self.cameras.append(camera)
            self.publisher.publish(output)

    def observe(self, msg):
        """记录独立订阅端实际收到的位姿。"""
        now = time.perf_counter_ns()
        row = self.rows[-1]
        if message_stamp_ns(msg) != row["stamp"] or msg.header.frame_id != "surface_map":
            raise ValueError("订阅到的输出与原生里程计时刻或固定地图坐标系不符")
        self.results.append(pose_matrix(msg.pose))
        row.update(delivery_ms=(now-self.sent)/1.e6, schedule_ms=(now-self.due)/1.e6)

    def feed(self, bag, rate, limit):
        """逐事件有序发出并等待接收，保留积压量。控制重放时钟，不跳过过载帧。"""
        publishers = [*self.senders.values(), self.publisher]
        wait_until(self.node, lambda: all(p.get_subscription_count() == 1 for p in publishers))
        clock = ReplayClock(rate)
        for i, (topic, msg, received) in enumerate(arrivals(bag, TYPES)):
            self.due = clock.release(received)
            previous = len(self.results)
            self.sent = time.perf_counter_ns()
            self.senders[topic].publish(msg)
            wait_until(self.node, lambda: self.count == i+1)
            if topic == POST:
                wait_until(self.node, lambda: len(self.results) == previous+1)
                if len(self.results) % 500 == 0:
                    print(len(self.results), (time.perf_counter_ns()-clock.start)*1.e-9, flush=True)
                if limit and len(self.results) >= limit:
                    break


def launch(source, run, guard_root, name, visit, arm, out, domain, rate, limit):
    """在隔离域内按记录节拍回放并核验实际交付。"""
    if visit in name:
        raise ValueError("复访输入与冻结图必须独立")
    cv2.setNumThreads(1)
    surface = FrozenSurface(source, run, name, original=arm == "mesh")
    mount = load_json(source/VISITS[visit]/"sensors"/"mount.json")
    policy = ARMS[arm]
    lib = None
    if policy.photo != "none":
        lib = PatchLibrary(surface, run/"models"/name, mount["camera_intrinsics"])
    estimator = CausalFeedback(surface, read_guard(guard_root), policy, lib)
    rclpy.init(args=[], domain_id=domain)
    test = IsolatedTest(LiveSurface(estimator, mount, 2304))
    try:
        test.feed(source/(BAGS[visit]+"-input")/"bag", rate, limit)
    finally:
        test.node.destroy_node()
        rclpy.shutdown()
    timing = {k: np.percentile([row[k] for row in test.rows], [50, 95, 99, 100]).tolist()
              for k in ("delivery_ms", "schedule_ms")}
    extra = dict(visit=visit, map=name, arm=arm, revision=surface.revision,
                 rate=rate, transport="ros", events=test.count, **timing)
    write_trace(out, visit, test.rows, test.results, test.cameras, extra)
    print(extra, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for item in ("source", "run", "guard_root"):
        parser.add_argument(item, type=Path)
    parser.add_argument("name", choices=MAPS)
    parser.add_argument("visit", choices=VISITS)
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--domain", type=int, required=True)
    parser.add_argument("--rate", type=float, default=1.)
    parser.add_argument("--limit", type=int)
    launch(**vars(parser.parse_args()))
