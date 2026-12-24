"""同一时钟下并行运行原生激光视觉估计和独立的惯导监听器，隔离验证 ROS 位姿发布。"""

import argparse
from functools import partial
import hashlib
import os
from pathlib import Path
import socket
import struct
import subprocess
import sys
from time import perf_counter_ns

import numpy as np
import rclpy
from geometry_msgs.msg import PoseStamped

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.localization_mapping.backend.node import pose_matrix, write_pose
from inertial_support import IMU_PERIOD_NS
from live_surface import IMU
from map_bridge import Coordinator, EVENT, PACKET, replay
from online_prediction import InertialFollower
from pose_continuity import MotionContinuity
from read_recording import message_stamp_ns
from replay_clock import ReplayClock
from ros_shadow import wait_until
from visits import VISITS


def append_sample(digest, stamp, sample):
    """按采样时刻和惯性测量值更新输入摘要。"""
    digest.update(struct.pack("<q6d", stamp, *sample))


class PublishCorrection(Coordinator):
    """用单向本地套接字递交已完成的地图位姿。监听器不能回写滤波器。"""

    def __init__(self, *args, sender):
        super().__init__(*args)
        self.sender = sender
        self.measurements = hashlib.sha256()

    def advance(self, topic, data):
        """处理一条实收消息并在帧边界交付校正。"""
        if self.live.event == 0:
            self.sender.sendall(EVENT.pack(self.pacing.clock.start))
        first = len(self.rows)
        super().advance(topic, data)
        for i in range(first, len(self.rows)):
            self.sender.sendall(PACKET.pack(self.rows[i]["stamp"], perf_counter_ns(), *self.states[i][:3].ravel()))
        if topic == IMU:
            stamp, _, sample = self.live.imu[-1]
            append_sample(self.measurements, stamp, sample)

    def finish(self, out, table):
        """封存逐帧校正及对应原生状态。"""
        self.sender.shutdown(socket.SHUT_WR)
        summary = super().finish(out, table)
        summary["imu_stream"] = self.measurements.hexdigest()
        return summary


class InertialPublisher:
    """独立接收惯性流，按有效锚点传播并交付高频位姿。"""
    def __init__(self, receiver, continuous):
        self.reader = receiver
        self.node = rclpy.create_node("inertial_prediction", namespace=f"/prediction_test_{os.getpid()}")
        self.publisher = self.node.create_publisher(PoseStamped, "estimated_pose", 10)
        self.node.create_subscription(PoseStamped, "estimated_pose", self.receive, 10)
        self.filter = InertialFollower()
        self.continuity = MotionContinuity() if continuous else None
        self.corrections, self.outputs, self.timing = [], [], []
        self.measures = hashlib.sha256()

    def receive(self, msg):
        """接收并记录传给传播器的惯性样本。"""
        received = perf_counter_ns()
        if message_stamp_ns(msg) != self.stamp or msg.header.frame_id != "surface_map":
            raise ValueError("订阅位姿时刻或坐标系不符")
        self.outputs.append(pose_matrix(msg.pose))
        self.timing.append((self.stamp, self.filter.active, self.filter.velocity is not None,
                            self.due, self.begin, self.sent, received))

    def drain(self, finish):
        """按顺序排空可交付样本，结束时处理剩余队列。"""
        while True:
            try:
                packet = self.reader.recv(PACKET.size+1, 0 if finish else socket.MSG_DONTWAIT)
            except BlockingIOError:
                return
            if not packet:
                return
            stamp, issued, *coordinates = PACKET.unpack(packet)
            received = perf_counter_ns()
            pose = np.eye(4)
            pose[:3] = np.reshape(coordinates, (3, 4))
            self.corrections.append((stamp, issued, received))
            self.filter.correct(stamp, pose)

    def run(self, sensor, out, end):
        """运行惯性订阅和预测发布，保存收发时序。"""
        with np.load(sensor) as data:
            stamps, samples = data["stamp_ns"], data["samples"]
        wait_until(self.node, lambda: self.publisher.get_subscription_count() == 1)
        self.reader.sendall(b"ready")
        clock = ReplayClock(1.)
        clock.start, = EVENT.unpack(self.reader.recv(EVENT.size))
        clock.origin = 0
        for i, (stamp, sample) in enumerate(zip(stamps, samples)):
            if end and i >= end:
                break
            self.due = clock.release(i*IMU_PERIOD_NS)
            self.stamp, self.begin = int(stamp), perf_counter_ns()
            self.drain(False)
            pose = self.filter.step(self.stamp, sample)
            append_sample(self.measures, self.stamp, sample)
            if pose is None:
                continue
            if self.continuity is not None:
                pose = self.continuity.step(self.stamp, sample[:3], pose, self.filter.velocity)
            message = PoseStamped()
            message.header.frame_id = "surface_map"
            message.header.stamp.sec, message.header.stamp.nanosec = divmod(self.stamp, 1_000_000_000)
            write_pose(message.pose, pose)
            size = len(self.outputs)
            self.sent = perf_counter_ns()
            self.publisher.publish(message)
            wait_until(self.node, lambda: len(self.outputs) > size)
        self.drain(True)
        target = out/"listener.npz"
        np.savez_compressed(target, corrections=np.asarray(self.corrections), start=clock.start,
                            timing=np.asarray(self.timing, np.int64), outputs=np.asarray(self.outputs))
        result = dict(imu=sha256_file(sensor), measured=self.measures.hexdigest(), sha256=sha256_file(target),
                      corrected=len(self.corrections), published=len(self.timing))
        if self.continuity is not None:
            result["decay_s"] = self.continuity.decay_s
        atomic_write_json(out/"listener.json", result, indent=2)
        print(result, flush=True)


def start(source, run, guard, build, visit, out, domain, cpu, channel, key, limit, continuous):
    """在同一时钟下协调原生估计与独立惯性发布进程。"""
    if channel is not None:
        rclpy.init(args=[], domain_id=domain)
        with socket.socket(fileno=channel) as receiver:
            node = InertialPublisher(receiver, continuous)
            try:
                node.run(source/VISITS[visit]/"sensors"/"imu.npz", out, limit)
            finally:
                node.node.destroy_node()
                rclpy.shutdown()
        return
    sender, child = socket.socketpair(type=socket.SOCK_SEQPACKET)
    with sender, child:
        command = ["taskset", "-c", cpu, sys.executable, "-B", __file__, *sys.argv[1:],
                   "--channel", str(child.fileno())]
        with subprocess.Popen(command, pass_fds=(child.fileno(),)) as listener:
            child.close()
            try:
                if sender.recv(16) != b"ready":
                    raise RuntimeError("惯导监听器启动失败")
                # 短测对两端分别限制 IMU 样本数与原生位姿数，不用于整段评分。
                count = max(5, limit//20-43) if limit else 0
                replay(source, run, guard, build, visit, key, out, domain, count, "imu",
                       coordinator=partial(PublishCorrection, sender=sender))
                if listener.wait():
                    raise RuntimeError("惯导监听器未正常结束")
            finally:
                if listener.poll() is None:
                    listener.terminate()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "run", "guard", "build", "visit", "out"):
        parser.add_argument(name, type=str if name == "visit" else Path)
    parser.add_argument("--domain", type=int, required=True)
    parser.add_argument("--cpu", required=True)
    parser.add_argument("--channel", type=int)
    parser.add_argument("--key", choices=("output", "budget_fixed"), default="budget_fixed")
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--continuous", action="store_true")
    start(**vars(parser.parse_args()))
