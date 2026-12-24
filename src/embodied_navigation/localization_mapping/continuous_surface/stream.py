"""把消息流适配为有界因果窗口，在线发布与离线复核共用相同的观测选择。"""

from collections import deque
from time import perf_counter_ns

import numpy as np

from embodied_navigation.common.geometry.rigid import inverse_transform, pose_transform
from embodied_navigation.simulation.dynanav.capture.lidar import COMPLETE_SCAN_TOPIC, OUSTER_DTYPE
from embodied_navigation.simulation.dynanav.rtx_deskewed_perception import message_stamp_ns
from .observations import (
    Observation, causal_knots, exposure_pose, installation, recent_ticks, sample_scan,
)

POST = "/dynanav/rtx_livo/post_vio_odometry"
CAMERA = "/dynanav/camera"
IMU = "/dynanav/imu"


def raw_packet(msg):
    """保留未做运动补偿的 IMU 坐标端点、束时、线号和原始强度。"""
    if msg.cloud.point_step != OUSTER_DTYPE.itemsize or msg.cloud.is_bigendian:
        raise ValueError("不支持的原始雷达布局")
    packet = np.frombuffer(msg.cloud.data, dtype=OUSTER_DTYPE)
    xyz = np.column_stack([packet[k] for k in ("x", "y", "z")])
    return dict(xyz=xyz, t=packet["t"], ring=packet["ring"], intensity=packet["intensity"],
                start=msg.source_start_ns, end=msg.source_end_ns, frame_start=msg.coordinate_frame_start_ns)


def imu_sample(msg):
    """按角速度、线加速度的顺序取出六轴测量。"""
    g, a = msg.angular_velocity, msg.linear_acceleration
    return [g.x, g.y, g.z, a.x, a.y, a.z]


def rgb_pixels(msg):
    """将原始三通道图像缓冲区解释为彩色像素数组。"""
    if msg.encoding != "rgb8" or msg.step != msg.width*3:
        raise ValueError(f"unexpected RGB format: {msg.encoding}, step={msg.step}")
    return np.frombuffer(msg.data, dtype=np.uint8).reshape(msg.height, msg.width, 3)


def pose_input(message):
    """原生里程计在离线和回调侧共用同一四元数归一化及坐标约定。"""
    p, q = message.pose.pose.position, message.pose.pose.orientation
    return pose_transform([p.x, p.y, p.z], [q.w, q.x, q.y, q.z])


def message_types():
    """只在订阅消息时加载中间件，纯数值回放无需安装消息包。"""
    from dynanav_sensor_msgs.msg import CompleteLidarScan
    from nav_msgs.msg import Odometry
    from sensor_msgs.msg import Image, Imu

    return {IMU: Imu, CAMERA: Image, COMPLETE_SCAN_TOPIC: CompleteLidarScan, POST: Odometry}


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
            from geometry_msgs.msg import PoseStamped
            from ..backend.node import write_pose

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
