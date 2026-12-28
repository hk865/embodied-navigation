"""在线只读街区前视和自车栅格。仅依赖三个测量话题和显式惯导安装平移。"""

from __future__ import annotations

from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import dataclass
import math
import os
from pathlib import Path
import signal
import tempfile
import time

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from embodied_navigation.perception.street import GRID_SIDE, lio_measurement
from embodied_navigation.project import data_root
from embodied_navigation.simulation.dynanav.rtx_deskewed_perception import message_stamp_ns
from embodied_navigation.simulation.street.rtx_audit import LIO_CLOUD, LIO_ODOMETRY, RGB
from embodied_navigation.visualization.street_bev import observation_packet


TOPICS = (RGB, LIO_CLOUD, LIO_ODOMETRY)
DIRECTIONS = ("front", "left", "back", "right")
NS = 1_000_000_000


@dataclass(frozen=True)
class ObservationOptions:
    """刷新频率和静默期限使用单调墙钟，采样间隔使用原始传感器时戳。"""

    output: Path
    domain: int
    imu_mount: tuple[float, float, float]
    max_hz: float = 2.0
    stale_s: float = 1.5
    archive_every_s: float = 1.0
    archive_count: int = 120
    duration_s: float | None = None

    def __post_init__(self):
        if type(self.domain) is not int or not 0 <= self.domain <= 232:
            raise ValueError("需要明确的有效 ROS 域")
        if np.shape(self.imu_mount) != (3,) or not np.isfinite(self.imu_mount).all():
            raise ValueError("必须显式提供三个有限的惯导安装偏移，单位米")
        values = [self.max_hz, self.stale_s, self.archive_every_s]
        if self.duration_s is not None:
            values.append(self.duration_s)
        if not all(math.isfinite(v) and v > 0 for v in values):
            raise ValueError("采样频率、时间预算与期限须为有限正数")
        if type(self.archive_count) is not int or self.archive_count < 0:
            raise ValueError("保留量为非负整数，零表示只保留最新帧")


def observation_folder(output):
    """访问范围收窄至本工程本次运行下的独立传感器目录，不跟随目录跳转。"""
    folder = Path(output).absolute()
    parts = folder.relative_to(data_root() / "runs").parts
    if (len(parts) != 4 or parts[-2:] != ("measured", "egoview")
            or folder.resolve() != folder or not folder.parent.parent.is_dir()):
        raise ValueError("输出必须是已有运行目录下的 measured/egoview")
    return folder


@dataclass(frozen=True)
class Frame:
    stamp_ns: int
    first_arrival_ns: int
    messages: tuple


class ExactTriples:
    """三流取纳秒交集。在线允许预热、停流和缺帧，绝不复用邻帧补洞。"""

    def __init__(self):
        self.received = dict.fromkeys(TOPICS, 0)
        self.rejected = dict.fromkeys(TOPICS, 0)
        self.unpaired = dict.fromkeys(TOPICS, 0)
        self.previous = dict.fromkeys(TOPICS, -1)
        self.discarded = Counter()
        self.pending = {}
        self.matched = 0

    def discard(self, stamp, reason):
        self.discarded[reason] += 1
        for topic in self.pending.pop(stamp)[1]:
            self.unpaired[topic] += 1

    def receive(self, topic, message, now_ns):
        if topic not in TOPICS:
            raise ValueError("只允许前视、去畸变点云和同阶段里程计")
        self.received[topic] += 1
        try:
            stamp = message_stamp_ns(message)
            if message.header.stamp.nanosec >= NS or stamp <= self.previous[topic]:
                raise ValueError("重复、倒退或未归一化的时戳")
        except (ValueError, TypeError, OverflowError, AttributeError):
            self.rejected[topic] += 1
            return None
        self.previous[topic] = stamp
        start, group = self.pending.setdefault(stamp, (now_ns, {}))
        group[topic] = message
        # 每路递增，缺失的那路一旦越过某时戳，该组就不可能再配齐。
        for key, (_, partial) in list(self.pending.items()):
            if any(t not in partial and seen > key for t, seen in self.previous.items()):
                self.discard(key, "advanced")
        if len(group) == len(TOPICS):
            self.pending.pop(stamp)
            self.matched += 1
            return Frame(stamp, start, tuple(group[t] for t in TOPICS))
        # 原生雷达约 10 Hz。单路长时间静默也不能持续积压图像和点云。
        if len(self.pending) > 32:
            self.discard(min(self.pending), "capacity")
        return None

    def finish(self):
        for key in list(self.pending):
            self.discard(key, "shutdown")


def coverage_counts(cells):
    """按格心将整幅切片均分为前、左、后、右。各行依次统计未知、地面回波、障碍回波。"""
    if cells.shape != (GRID_SIDE, GRID_SIDE) or cells.dtype != np.int8 or cells.min() < -1 or cells.max() > 1:
        raise ValueError("栅格必须是标准三态切片")
    y, x = np.ogrid[:GRID_SIDE, :GRID_SIDE]
    s, d = GRID_SIDE - 1 - y - x, x - y
    sectors = np.select([(s > 0) & (d >= 0), (s >= 0) & (d < 0), (s < 0) & (d <= 0)], [0, 1, 2], default=3)
    return np.bincount((3 * sectors + cells + 1).ravel(), minlength=12).reshape(4, 3)


def coverage_table(counts):
    return {name: dict(unknown=int(u), ground=int(g), obstacle=int(o),
                       unknown_fraction=float(u / (u + g + o)) if u + g + o else None)
            for name, (u, g, o) in zip(DIRECTIONS, counts)}


@contextmanager
def _atomic_binary(path):
    handle = tempfile.NamedTemporaryFile(dir=path.parent, prefix=".frame-", delete=False)
    try:
        with handle:
            yield handle
        os.replace(handle.name, path)
    finally:
        Path(handle.name).unlink(missing_ok=True)


class FrameStore:
    """单工作线程执行几何和写盘。档案与最新帧共用不可变内容，替换最新帧不会改写旧档案。"""

    def __init__(self, options):
        self.options = options
        self.folder = folder = observation_folder(options.output)
        folder.mkdir(mode=0o700, parents=True, exist_ok=True)
        if any(folder.iterdir()):
            raise FileExistsError("拒绝复用已有观测或未封存的工作目录")
        self.samples = folder / "samples"
        self.samples.mkdir(mode=0o700)
        self.started = time.monotonic_ns()
        self.directories = (folder.stat(), self.samples.stat())
        self.kept = deque()
        self.last_sample = None
        self.written = 0

    def check_directories(self):
        """文件原子替换不防父目录被换成链接，写入前核对本轮占用的两个目录。"""
        for expected, path in zip(self.directories, (self.folder, self.samples)):
            if path.resolve() != path or not os.path.samestat(path.stat(), expected):
                raise RuntimeError("运行期间传感器输出目录被替换")

    def render(self, frame):
        from PIL import Image

        try:
            rgb, cloud, odometry = frame.messages
            if rgb.is_bigendian or not rgb.height or not rgb.width:
                raise ValueError("原生前视图尺寸或字节序错误")
            view = observation_packet(lio_measurement(rgb, cloud, odometry, self.options.imu_mount))
        except (ValueError, TypeError, OverflowError, AttributeError):
            return None
        # 只投递双联图与测量统计，不透传原图、点云、里程计或任意消息字段。
        stamp = view["stamp_ns"]
        rgb_ns, cloud_ns, odometry_ns = (message_stamp_ns(msg) for msg in frame.messages)
        cells, picture = view["local_occupancy"], view["front_bev_rgb"]
        counts = coverage_counts(cells)
        expires = frame.first_arrival_ns + round(self.options.stale_s * NS)
        self.check_directories()
        bundle = self.folder / "latest.npz"
        with _atomic_binary(bundle) as out:
            np.savez(out, front_bev_rgb=picture, local_occupancy=cells, stamp_ns=stamp,
                     rgb_stamp_ns=rgb_ns, lio_cloud_stamp_ns=cloud_ns, lio_odometry_stamp_ns=odometry_ns,
                     started_monotonic_ns=self.started, first_arrival_monotonic_ns=frame.first_arrival_ns,
                     resolution_m=view["resolution_m"], coverage_counts=counts, valid_until_monotonic_ns=expires)
        with _atomic_binary(self.folder / "latest.png") as out:
            Image.fromarray(picture).save(out, format="PNG", compress_level=1)
        if self.options.archive_count and (self.last_sample is None or
                stamp - self.last_sample >= round(self.options.archive_every_s * NS)):
            sample = self.samples / f"{stamp}.npz"
            os.link(bundle, sample)
            self.kept.append(sample)
            self.last_sample = stamp
            self.written += 1
            if len(self.kept) > self.options.archive_count:
                self.kept.popleft().unlink()
        return stamp, expires, counts, frame.first_arrival_ns


def read_latest(output, *, started_monotonic_ns=None):
    """受限读取端只返回同一帧的四项观测和覆盖计数。进程失联或替换中间态返回无观测。"""
    folder = observation_folder(output)
    index, payload = folder / "latest.json", folder / "latest.npz"
    if index.is_symlink() or payload.is_symlink():
        raise ValueError("观测不得从其它目录重定向")
    if not index.exists():
        return None
    status = load_json(index)
    # 调用方可固定从本轮启动收据获得的时间戳；旧轮写入的有效期不能自动续给新轮。
    started = status["started_monotonic_ns"]
    if status["stale"] is not False or (started_monotonic_ns is not None and started_monotonic_ns != started):
        return None
    with np.load(payload, allow_pickle=False) as item:
        stamp, deadline = int(item["stamp_ns"]), int(item["valid_until_monotonic_ns"])
        arrival = int(item["first_arrival_monotonic_ns"])
        if (any(int(item[k]) != stamp for k in ("rgb_stamp_ns", "lio_cloud_stamp_ns", "lio_odometry_stamp_ns"))
                or int(item["started_monotonic_ns"]) != started or arrival != status["first_arrival_monotonic_ns"]
                or stamp != status["stamp_ns"] or deadline != status["valid_until_monotonic_ns"]):
            return None
        picture, grid = item["front_bev_rgb"], item["local_occupancy"]
        counts, scale = item["coverage_counts"], float(item["resolution_m"])
    if (picture.shape != (2 * GRID_SIDE, 4 * GRID_SIDE, 3) or picture.dtype != np.uint8
            or scale != 0.10 or not np.array_equal(counts, coverage_counts(grid))):
        raise ValueError("观测视图与占据切片契约不符")
    # 解码期间若已切换双联图或收到停机信号，本次快照直接放弃。
    if load_json(index) != status or not started <= arrival <= time.monotonic_ns() < deadline:
        return None
    return dict(front_bev_rgb=picture, local_occupancy=grid, stamp_ns=stamp,
                resolution_m=scale, coverage_counts=counts)


class ObservationPump:
    """每次最多一帧处理、一帧候选，消息回调不做图像编码、地面拟合或磁盘操作。"""

    def __init__(self, options):
        self.options = options
        self.store = FrameStore(options)
        self.sync = ExactTriples()
        self.pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="egoview")
        self.newest = self.active = None
        self.started = self.next_render = self.next_receipt = self.store.started
        self.last_arrival = dict.fromkeys(TOPICS, self.started)
        self.max_gap = dict.fromkeys(TOPICS, 0)
        self.last = self.first = self.last_status = None
        self.rendered = self.invalid = self.superseded = self.stale_frames = 0
        self.counts = np.zeros((4, 3), dtype=np.int64)

    def receive(self, topic, message):
        now = time.monotonic_ns()
        frame = self.sync.receive(topic, message, now)
        self.max_gap[topic] = max(self.max_gap[topic], now - self.last_arrival[topic])
        self.last_arrival[topic] = now
        if frame is not None:
            self.superseded += self.newest is not None
            self.newest = frame

    def _expired(self, now):
        if self.last is None:
            return True
        stamp, expires, _, _ = self.last
        return now >= expires or max(self.sync.previous.values()) - stamp >= round(self.options.stale_s * NS)

    def _collect(self):
        task, self.active = self.active, None
        result = task.result()
        if result is None:
            self.invalid += 1
            return
        self.last = result
        if self.first is None:
            self.first = result[0]
        self.rendered += 1
        self.counts += result[2]
        self.stale_frames += self._expired(time.monotonic_ns())

    def _report(self, now, reason=None):
        stale = bool(reason) or self._expired(now)
        stamp, deadline, counts, arrival = self.last if self.last else (None, None, self.counts, None)
        if (stamp, stale) != self.last_status or reason is not None or now >= self.next_receipt:
            self.store.check_directories()
        if (stamp, stale) != self.last_status:
            atomic_write_json(self.store.folder / "latest.json", dict(stamp_ns=stamp, stale=stale,
                              started_monotonic_ns=self.started, first_arrival_monotonic_ns=arrival,
                              valid_until_monotonic_ns=deadline, coverage=coverage_table(counts)), allow_nan=False)
            self.last_status = stamp, stale
        if reason is None and now < self.next_receipt:
            return None
        self.next_receipt = now + NS
        streams = {}
        for topic, last in self.last_arrival.items():
            silence = now - last
            streams[topic] = dict(received=self.sync.received[topic], rejected_stamp=self.sync.rejected[topic],
                                  unpaired=self.sync.unpaired[topic], silence_s=silence / NS,
                                  longest_silence_s=max(self.max_gap[topic], silence) / NS)
        summary = dict(status=reason or "observing", elapsed_wall_s=(now - self.started) / NS,
                       started_monotonic_ns=self.started, ttl_ns=round(self.options.stale_s * NS),
                       streams=streams, matched=self.sync.matched, discarded_groups=dict(self.sync.discarded),
                       pending_groups=len(self.sync.pending), superseded=self.superseded,
                       invalid_measurements=self.invalid, rendered=self.rendered, stale_at_render=self.stale_frames,
                       first_stamp_ns=self.first, last_stamp_ns=stamp, stale=stale,
                       archive_written=self.store.written, archive_retained=len(self.store.kept),
                       coverage=coverage_table(self.counts))
        atomic_write_json(self.store.folder / "summary.json", summary, allow_nan=False)
        return summary

    def tick(self, source_ready=None):
        if self.active is not None and self.active.done():
            self._collect()
        now = time.monotonic_ns()
        if (self.active is None and self.newest is not None and now >= self.next_render
                and (source_ready is None or source_ready())):
            self.active = self.pool.submit(self.store.render, self.newest)
            self.newest = None
            self.next_render = now + round(NS / self.options.max_hz)
        self._report(now)

    def close(self, reason):
        self.sync.finish()
        self.superseded += self.newest is not None
        self.newest = None
        self.pool.shutdown(wait=True)
        try:
            if self.active is not None:
                self._collect()
        except BaseException:
            self._report(time.monotonic_ns(), "failed")
            raise
        return self._report(time.monotonic_ns(), reason)


class PublisherGuard:
    """同域重叠启动或发布端重启会造成异场配对。只检查三个订阅端点，不导出端点信息。"""

    def __init__(self):
        self.sources = {}
        self._gids = {}

    def check(self, node):
        # 历史端点只用于识别重启。任何一路此刻不可见时，暂缓提交待绘制的同戳帧。
        ready = True
        for topic in TOPICS:
            sources = node.get_publishers_info_by_topic(topic)
            if not sources:
                ready = False
                continue
            if len(sources) != 1:
                raise RuntimeError("同一测量话题存在多个发布者")
            endpoint = sources[0]
            # Jazzy 可先报告 GID，稍后才解析 ROS 名称。首次发现即绑定 GID，名称未就绪时不渲染。
            gid = bytes(endpoint.endpoint_gid)
            if self._gids.setdefault(topic, gid) != gid:
                raise RuntimeError("测量发布者在本轮期间发生改变")
            if endpoint.node_name == "_NODE_NAME_UNKNOWN_" or endpoint.node_namespace == "_NODE_NAMESPACE_UNKNOWN_":
                ready = False
                continue
            source = endpoint.node_namespace, endpoint.node_name, gid
            if self.sources.setdefault(topic, source) != source:
                raise RuntimeError("测量发布者在本轮期间发生改变")
        if LIO_CLOUD in self.sources and LIO_ODOMETRY in self.sources:
            if self.sources[LIO_CLOUD][:2] != self.sources[LIO_ODOMETRY][:2]:
                raise RuntimeError("点云与雷惯位姿来自不同节点")
        return ready


@contextmanager
def sensor_node(domain, receive):
    """显式使用本轮 ROS 域，关闭隐式服务、日志话题和命令行重映射。"""
    from nav_msgs.msg import Odometry
    from rcl_interfaces.msg import ParameterEvent
    from rclpy.context import Context
    from rclpy.node import Node
    from rclpy.parameter import Parameter
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import Image, PointCloud2

    inputs = {RGB: Image, LIO_CLOUD: PointCloud2, LIO_ODOMETRY: Odometry}

    class LocalDeclarations:
        """Jazzy 的节点构造器会记录两个内建参数。只允许本进程声明，不创建 DDS 发布端。"""

        def publish(self, event):
            if (event.changed_parameters or event.deleted_parameters or
                    any(p.name not in ("use_sim_time", "start_type_description_service")
                        for p in event.new_parameters)):
                raise RuntimeError("只读观测器不接受外部参数更改")

    class SensorNode(Node):
        def create_publisher(self, msg_type, topic, *args, **kwargs):
            if msg_type is ParameterEvent and topic == "/parameter_events":
                return LocalDeclarations()
            raise RuntimeError("只读观测器禁止创建发布者")

        def create_subscription(self, msg_type, topic, *args, **kwargs):
            if topic not in inputs or inputs[topic] is not msg_type:
                raise RuntimeError("只读观测器拒绝额外订阅")
            return super().create_subscription(msg_type, topic, *args, **kwargs)

    def listener(topic):
        return lambda message: receive(topic, message)

    context = Context()
    context.init(args=[], domain_id=domain, initialize_logging=False)
    node = None
    try:
        node = SensorNode("street_ego_observer", context=context, cli_args=[], use_global_arguments=False,
                          enable_rosout=False, start_parameter_services=False,
                          parameter_overrides=[Parameter("start_type_description_service", value=False)])
        for topic, kind in inputs.items():
            node.create_subscription(kind, topic, listener(topic), qos_profile_sensor_data)
        if (context.get_domain_id() != domain or list(node.publishers) or list(node.services)
                or sorted(sub.topic_name for sub in node.subscriptions) != sorted(TOPICS)):
            raise RuntimeError("原生观测域或只读端点集合不符")
        yield node
    finally:
        if node is not None:
            node.destroy_node()
        context.try_shutdown()


def observe(options):
    """逐轮独占输出目录，正常信号或预算到期后封存有界采样，并显式将最新帧标记为过期。"""
    from rclpy.executors import SingleThreadedExecutor

    pump = ObservationPump(options)
    guard = PublisherGuard()
    reason = None

    def stop(signum, _frame):
        nonlocal reason
        reason = signal.Signals(signum).name.lower()

    previous = {sig: signal.signal(sig, stop) for sig in (signal.SIGINT, signal.SIGTERM)}
    try:
        pump.tick()
        with sensor_node(options.domain, pump.receive) as node:
            with SingleThreadedExecutor(context=node.context) as executor:
                executor.add_node(node)
                next_check = pump.started
                while reason is None and node.context.ok():
                    now = time.monotonic_ns()
                    if options.duration_s is not None and now - pump.started >= options.duration_s * NS:
                        reason = "duration"
                        break
                    if now >= next_check:
                        guard.check(node)
                        next_check = now + NS
                    executor.spin_once(timeout_sec=0.05)
                    # 即使首批消息先于发现信息到达，也要核实三个端点才能提交渲染。
                    pump.tick(lambda: guard.check(node))
    finally:
        try:
            receipt = pump.close(reason or "failed")
        finally:
            for sig, handler in previous.items():
                signal.signal(sig, handler)
    return receipt
