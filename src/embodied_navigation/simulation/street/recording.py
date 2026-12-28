"""街角同步传感器的 ROS 2 录包与落盘校验。仅写白名单消息，不读取世界变换。"""

from __future__ import annotations

import math
from itertools import zip_longest
from pathlib import Path

import numpy as np


def matched_rows(*streams):
    """同步耗尽多个观测流，兼容旧版解释器。任一尾段有多帧或缺帧都须报错。"""
    absent = object()
    for row in zip_longest(*streams, fillvalue=absent):
        if any(value is absent for value in row):
            raise ValueError("观测流长度不一致")
        yield row


def decode_bgra(image) -> np.ndarray:
    """按原始高、宽、四通道解读图像字节，保留 BGRA 排列。"""
    return np.frombuffer(image.raw_data, dtype=np.uint8).reshape(image.height, image.width, 4)


def decode_depth(depth) -> np.ndarray:
    """按 CARLA 原始 BGRA 字节序解码米制深度，保留量程端点供回放检查。"""
    bgra = decode_bgra(depth)
    codes = bgra[:, :, 0].astype("<f4")
    codes *= 256
    codes += bgra[:, :, 1]
    codes *= 256
    codes += bgra[:, :, 2]
    codes *= 1000.0 / (2**24 - 1)
    return codes


def _synchronized_stamp(rgb, depth, lidar, imu) -> int:
    """拒绝回调延迟造成的跨帧配对及内参不一致的彩色、深度帧。"""
    for sample in (depth, lidar, imu):
        if sample.frame != rgb.frame or sample.timestamp != rgb.timestamp:
            raise ValueError("sensor_frame_or_timestamp_mismatch")
    if (rgb.width, rgb.height, rgb.fov) != (depth.width, depth.height, depth.fov):
        raise ValueError("rgb_depth_calibration_mismatch")
    return round(rgb.timestamp * 1_000_000_000)


def _sensor_arrays(rgb, depth, lidar, imu):
    """左手系转右手系。点与加速度乘反射矩阵，角速度为轴向量，另乘行列式。"""
    color = np.ascontiguousarray(decode_bgra(rgb)[:, :, 2::-1])
    meters = decode_depth(depth)
    xyzi = np.frombuffer(lidar.raw_data, dtype="<f4").reshape(-1, 4).copy()
    xyzi[:, 1] *= -1
    a, w = imu.accelerometer, imu.gyroscope
    return color, meters, xyzi, (a.x, -a.y, a.z), (-w.x, w.y, -w.z)


def _topics():
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2

    return {
        "/clock": Clock,
        "/street/rgb": Image,
        "/street/depth": Image,
        "/street/camera_info": CameraInfo,
        "/street/lidar": PointCloud2,
        "/street/imu": Imu,
    }


def ros_message_type(cls) -> str:
    return f"{cls.__module__.split('.')[0]}/msg/{cls.__name__}"


def _messages(stamp_ns, rgb, color, meters, xyzi, acceleration, gyro):
    from builtin_interfaces.msg import Time
    from geometry_msgs.msg import Vector3
    from rosgraph_msgs.msg import Clock
    from sensor_msgs.msg import CameraInfo, Image, Imu, PointCloud2, PointField
    from std_msgs.msg import Header

    sec, ns = divmod(stamp_ns, 1_000_000_000)
    stamp = Time(sec=sec, nanosec=ns)
    # 雷达和惯导共心同向，采用前左上坐标。光学系为右下前。
    rig = Header(stamp=stamp, frame_id="street_rig")
    optical = Header(stamp=stamp, frame_id="street_camera_optical")
    yield "/clock", Clock(clock=stamp)
    width, height = rgb.width, rgb.height
    for topic, encoding, array in (
        ("/street/rgb", "rgb8", color),
        ("/street/depth", "32FC1", meters),
    ):
        yield topic, Image(
            header=optical, width=width, height=height,
            encoding=encoding, step=array.strides[0], data=array.tobytes(),
        )
    cx, cy = width / 2, height / 2
    f = cx / math.tan(math.radians(rgb.fov) / 2)
    yield "/street/camera_info", CameraInfo(
        header=optical, width=width, height=height,
        distortion_model="plumb_bob", d=[0.0] * 5,
        k=[f, 0.0, cx, 0.0, f, cy, 0.0, 0.0, 1.0],
        r=[1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0],
        p=[f, 0.0, cx, 0.0, 0.0, f, cy, 0.0, 0.0, 0.0, 1.0, 0.0],
    )
    # 普通射线雷达仅提供这四列，禁止补造线号、发射时刻或完整扫描认证。
    fields = [
        PointField(name=name, offset=4 * i, datatype=PointField.FLOAT32, count=1)
        for i, name in enumerate(("x", "y", "z", "intensity"))
    ]
    yield "/street/lidar", PointCloud2(
        header=rig, height=1, width=len(xyzi), fields=fields, point_step=16,
        row_step=xyzi.nbytes, data=xyzi.tobytes(), is_dense=bool(np.isfinite(xyzi).all()),
    )
    msg = Imu(header=rig)
    msg.orientation_covariance[0] = -1.0
    msg.linear_acceleration = Vector3(x=acceleration[0], y=acceleration[1], z=acceleration[2])
    msg.angular_velocity = Vector3(x=gyro[0], y=gyro[1], z=gyro[2])
    yield "/street/imu", msg


class SensorBag:
    """把完全同步的传感器组写入独立 MCAP。调用方在关闭后再做回读验收。"""

    def __init__(self, path: Path, storage_config: Path | None = None):
        self.path = path
        self.storage_config = storage_config
        self._last_frame = self._last_stamp = -1

    def __enter__(self):
        import rosbag2_py as bag

        self._writer = bag.SequentialWriter()
        options = bag.StorageOptions(uri=str(self.path), storage_id="mcap")
        if self.storage_config:
            options.storage_config_uri = str(self.storage_config)
        self._writer.open(options, bag.ConverterOptions())
        try:
            for i, (topic, cls) in enumerate(_topics().items()):
                self._writer.create_topic(bag.TopicMetadata(
                    id=i, name=topic, type=ros_message_type(cls), serialization_format="cdr",
                ))
        except Exception:
            self._writer.close()
            raise
        return self

    def __exit__(self, exc_type, exc_value, traceback):
        self._writer.close()

    def write(self, rgb, depth, lidar, imu) -> dict:
        """以仿真时间同时标记袋内记录和消息头。返回可直接写入收据的测量统计。"""
        from rclpy.serialization import serialize_message

        stamp = _synchronized_stamp(rgb, depth, lidar, imu)
        if rgb.frame <= self._last_frame or stamp <= self._last_stamp:
            raise ValueError("sensor_frame_or_timestamp_not_increasing")
        arrays = _sensor_arrays(rgb, depth, lidar, imu)
        color, meters, xyzi, acceleration, _ = arrays
        visible = meters[(meters > 0) & (meters < 1000)]
        if not visible.size:
            raise ValueError("no_in_range_depth")
        for topic, message in _messages(stamp, rgb, *arrays):
            self._writer.write(topic, serialize_message(message), stamp)
        self._last_frame, self._last_stamp = rgb.frame, stamp
        return {
            "stamp_ns": stamp,
            "points": len(xyzi),
            "depth_median_m": float(np.median(visible)),
            "rgb_std": float(color.std()),
            "accel_z": float(acceleration[2]),
        }


def exact_groups(messages, topics, stamp_of):
    """原生包索引为接收墙钟。允许不同话题交错，逐话题递增，且按消息头纳秒严格交集。"""
    previous = {name: -1 for name in topics}
    pending = {}
    for name, msg, _ in messages:
        stamp = stamp_of(name, msg)
        if name not in previous or stamp <= previous[name]:
            raise ValueError("非许可话题、重复或逆序的消息")
        previous[name] = stamp
        group = pending.setdefault(stamp, {})
        group[name] = msg
        first = min(pending)
        if any(t > first and topic not in pending[first] for topic, t in previous.items()):
            raise ValueError(f"同步观测缺帧 {first}")
        if len(pending) > 32:
            raise ValueError("观测中断，配对积压超过三秒")
        if group.keys() == previous.keys():
            yield stamp, pending.pop(stamp)
    if pending:
        raise ValueError("录制结束时有未配齐的观测")


def read_whitelist(path: Path, topics, *, with_cdr=False):
    """整包核对话题、类型和序列化格式。按需在消息处同时返回原始 CDR，默认三元组不变。"""
    import rosbag2_py as bag
    from rclpy.serialization import deserialize_message

    reader = bag.SequentialReader()
    reader.open(bag.StorageOptions(uri=str(path), storage_id="mcap"), bag.ConverterOptions())
    try:
        expected = {topic: (ros_message_type(cls), "cdr") for topic, cls in topics.items()}
        actual = {m.name: (m.type, m.serialization_format) for m in reader.get_all_topics_and_types()}
        if actual != expected:
            raise ValueError(f"bag_topic_mismatch: {actual}")
        while reader.has_next():
            topic, data, ns = reader.read_next()
            msg = deserialize_message(data, topics[topic])
            yield topic, (msg, data) if with_cdr else msg, ns
    finally:
        reader.close()


def sensor_frames(path: Path):
    """CARLA 使用仿真时间作录包索引。每组内恰有六条消息。"""
    topics = _topics()
    stamp = None
    group = {}
    for topic, msg, ns in read_whitelist(path, topics):
        source = msg.clock if topic == "/clock" else msg.header.stamp
        if source.sec * 1_000_000_000 + source.nanosec != ns:
            raise ValueError(f"bag_header_mismatch: {topic}")
        if stamp is not None and ns != stamp:
            if ns <= stamp or group.keys() != topics.keys():
                raise ValueError("bag_sensor_coverage_mismatch")
            yield stamp, group
            group = {}
        if topic in group:
            raise ValueError("bag_duplicate_topic_in_frame")
        stamp = ns
        group[topic] = msg
    if group.keys() != topics.keys():
        raise ValueError("bag_sensor_coverage_mismatch")
    yield stamp, group


def audit_bag(path: Path, frames: int) -> dict[str, int]:
    """只计完整且每路恰好一条、时间严格递增的采样组。"""
    count = sum(1 for _ in sensor_frames(path))
    if count != frames:
        raise ValueError("bag_clock_mismatch")
    return {topic: count for topic in _topics()}
