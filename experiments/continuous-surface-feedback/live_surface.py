"""面向原生 ROS 消息的帧边界适配。只有有限时域的传感器队列，不访问轨迹文件。"""

from collections import deque
from time import perf_counter_ns

import numpy as np
from geometry_msgs.msg import PoseStamped
from nav_msgs.msg import Odometry
from sensor_msgs.msg import Image, Imu
from dynanav_sensor_msgs.msg import CompleteLidarScan

from embodied_navigation.common.geometry.rigid import inverse_transform
from embodied_navigation.localization_mapping.backend.node import write_pose
from arrival_stream import Observation, causal_knots, installation, recent_ticks, sample_scan
from read_recording import COMPLETE_SCAN_TOPIC, message_stamp_ns, raw_packet, imu_sample, rgb_pixels, pose_input
from shutter import exposure_pose

POST = "/dynanav/rtx_livo/post_vio_odometry"
CAMERA = "/dynanav/camera"
IMU = "/dynanav/imu"
TYPES = {IMU: Imu, CAMERA: Image, COMPLETE_SCAN_TOPIC: CompleteLidarScan, POST: Odometry}


class LiveSurface:
    """在收到视觉后状态时立即作决策。晚到的扫描与漏掉的物理步不得回改已经发出的位姿。"""

    def __init__(self, estimator, mount, budget):
        self.estimator = estimator
        self.extrinsic, self.lever, _ = installation(mount)
        self.budget = budget
        self.history = deque(maxlen=4)
        self.imu = deque(maxlen=256)
        self.scans = deque(maxlen=16)
        self.images = deque(maxlen=16)
        self.event = 0
        self.index = 0

    @staticmethod
    def same_stamp(queue, stamp, event):
        """从已到达事件中反查同戳样本，容许一纳秒的舍入差。"""
        # 实时队列可能在一个消息缺失后才补到旧帧，因此不假定本地时间戳有序。
        return next((row for row in reversed(queue) if row[1] <= event and abs(row[0]-stamp) <= 1), None)

    def observation(self):
        """取当前帧可见的相机、激光和惯性数据，缺测时保留原因。"""
        stamp, native = self.history[-1]
        common = (stamp, native, self.extrinsic, None, None, None)
        if len(self.history) < 4:
            return Observation(*common, "initial", -1, self.event)
        times = recent_ticks([x[0] for x in self.history])
        if times is None:
            return Observation(*common, "gap", -1, self.event)
        body = np.stack([x[1] for x in self.history])
        clock = np.asarray([(t, 0, e) for t, e, _ in self.imu], np.int64).reshape(-1, 3)
        samples = np.asarray([a for _, _, a in self.imu])
        knots, latest = causal_knots(times, body, clock, samples, self.event)
        if knots is None:
            return Observation(*common, "imu", -1, self.event)
        camera = inverse_transform(native) @ exposure_pose(knots @ self.extrinsic, 3)
        image = self.same_stamp(self.images, times[-1], self.event)
        rgb = None
        if image is not None:
            latest = max(latest, image[1])
            rgb = rgb_pixels(image[2])
        scan = self.same_stamp(self.scans, times[-1], self.event)
        if scan is None:
            return Observation(stamp, native, camera, rgb, None, None, "scan", latest, self.event)
        fit, check = sample_scan(raw_packet(scan[2]), times, knots, native, self.lever, self.index, self.budget)
        return Observation(stamp, native, camera, rgb, fit, check, "ready", max(latest, scan[1]), self.event)

    def push(self, topic, msg):
        """按接收顺序缓存消息，只在视觉后里程计到达时产出估计。"""
        self.event += 1
        if topic == IMU:
            self.imu.append((message_stamp_ns(msg), self.event, imu_sample(msg)))
        elif topic == CAMERA:
            self.images.append((message_stamp_ns(msg), self.event, msg))
        elif topic == COMPLETE_SCAN_TOPIC:
            self.scans.append((msg.source_end_ns, self.event, msg))
        elif topic == POST:
            pose, camera, values = self.estimate_at(message_stamp_ns(msg), pose_input(msg))
            message = PoseStamped()
            message.header.frame_id = "surface_map"
            message.header.stamp = msg.header.stamp
            write_pose(message.pose, pose)
            return message, camera, values
        return None

    def estimate_at(self, stamp, native):
        """接收消息或同进程回放送达的最新原生状态，保持相同的观测选择和验收逻辑。"""
        begin = perf_counter_ns()
        self.history.append((stamp, native))
        obs = self.observation()
        read = perf_counter_ns()
        pose, decision = self.estimator.update(obs)
        self.index += 1
        values = dict(stamp=obs.stamp_ns, available=obs.max_event, trigger=obs.event, **vars(decision),
                      read_ms=(read-begin)/1.e6, runtime_ms=(perf_counter_ns()-begin)/1.e6)
        return pose, pose @ obs.T_body_camera, values
