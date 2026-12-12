"""ROS 2 wrapper: spool -> SlamBackend -> map->odom TF, corrected odometry, status.

    python -m embodied_navigation.localization_mapping.backend.node \\
        --spool <dir> --odometry-topic <topic> --namespace <ns> \\
        [--prior-map <dir>] [--save-map <dir>] [--config <json>] \\
        [--world-frame map] [--odom-frame camera_init]

Every ``--poll-s`` seconds the ready ``kf_*`` directories are ingested in
numeric order and then deleted, so the FAST-LIVO2 exporter never reaches its
``max_ready_directories`` bound. A directory that cannot be decoded is renamed
to ``rejected_kf_*`` (outside that bound) and reported in the status.

Outputs once C = T_world_odom exists: TF ``world_frame -> odom_frame``. Always:
``<ns>/corrected_odometry`` (each input odometry pose left-multiplied by C, or
by identity before the first adoption; twist is body-frame and unchanged) and
``<ns>/status`` (JSON). SIGINT/SIGTERM save the map when ``--save-map`` is set
and exit 0.
"""

from __future__ import annotations

import argparse
import json
import math
import shutil
import signal
import sys
import threading
import time
from pathlib import Path

import numpy as np
import rclpy
from geometry_msgs.msg import TransformStamped
from nav_msgs.msg import Odometry
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.signals import SignalHandlerOptions
from scipy.spatial.transform import Rotation
from std_msgs.msg import String
from tf2_ros import TransformBroadcaster

from embodied_navigation.common.runtime_io import atomic_write_text

from . import accel
from .backend import BackendConfig, SlamBackend
from .keyframes import read_keyframe, ready_directories
from .map_store import MapStore
from .map_core_bridge import MapCoreBridge
from .raw_scan_spool import RawScanSpool
from .odometry_output import corrected_odometry


def _load_pointcloud_types():
    try:
        from sensor_msgs.msg import PointCloud2, PointField
    except ImportError:
        return None, None
    return PointCloud2, PointField


def _global_map_qos():
    try:
        from rclpy.qos import DurabilityPolicy, HistoryPolicy, QoSProfile, ReliabilityPolicy
    except ImportError:
        return 1
    return QoSProfile(
        depth=1,
        history=HistoryPolicy.KEEP_LAST,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )


def pack_pointcloud2_xyz(points: np.ndarray, *, frame_id: str, stamp, PointCloud2, PointField):
    """Pack an (N, 3) float array into a compact XYZ float32 PointCloud2 message."""
    pts = np.asarray(points, dtype=np.float32).reshape(-1, 3)
    if len(pts) > 0:
        finite = np.all(np.isfinite(pts), axis=1)
        if not np.all(finite):
            pts = pts[finite]
    pts = np.ascontiguousarray(pts, dtype="<f4")
    float32_code = getattr(PointField, "FLOAT32", 7)
    msg = PointCloud2()
    msg.header.frame_id = frame_id
    msg.header.stamp = stamp
    msg.height = 1
    msg.width = int(len(pts))
    msg.fields = [
        PointField(name="x", offset=0, datatype=float32_code, count=1),
        PointField(name="y", offset=4, datatype=float32_code, count=1),
        PointField(name="z", offset=8, datatype=float32_code, count=1),
    ]
    msg.is_bigendian = False
    msg.point_step = 12
    msg.row_step = 12 * int(len(pts))
    msg.data = pts.tobytes()
    msg.is_dense = True
    return msg


def parse_args(argv=None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="D-path point-cloud SLAM backend node")
    parser.add_argument("--spool", type=Path, required=True)
    parser.add_argument("--odometry-topic", required=True)
    parser.add_argument("--namespace", required=True)
    parser.add_argument("--prior-map", type=Path)
    parser.add_argument("--save-map", type=Path)
    parser.add_argument("--verified-map-dir", type=Path, help="共享地图的持久事务目录")
    parser.add_argument("--map-id", help="冻结地图身份")
    parser.add_argument("--session-id", help="本次地图会话身份")
    parser.add_argument("--config", type=Path, default=None)
    parser.add_argument("--status-file", type=Path, default=None)
    parser.add_argument("--world-frame", default="map")
    parser.add_argument("--odom-frame", default="camera_init")
    parser.add_argument("--poll-s", type=float, default=0.2)
    parser.add_argument(
        "--global-map-hz",
        type=float,
        default=0.5,
        help="Rate limit (Hz) for publishing deduplicated <namespace>/global_map; 0 disables.",
    )
    parser.add_argument(
        "--global-map-voxel-m",
        type=float,
        default=0.15,
        help="Voxel deduplication size (m) for <namespace>/global_map.",
    )
    args = parser.parse_args(argv)
    if args.verified_map_dir is not None and not (args.map_id and args.session_id):
        parser.error("--verified-map-dir 需要 --map-id 与 --session-id")
    if not math.isfinite(args.global_map_hz) or args.global_map_hz < 0.0:
        parser.error("--global-map-hz must be finite and >= 0")
    if not math.isfinite(args.global_map_voxel_m) or args.global_map_voxel_m <= 0.0:
        parser.error("--global-map-voxel-m must be finite and > 0")
    return args


def pose_matrix(pose) -> np.ndarray:
    T = np.eye(4)
    q = pose.orientation
    T[:3, :3] = Rotation.from_quat([q.x, q.y, q.z, q.w]).as_matrix()
    T[:3, 3] = [pose.position.x, pose.position.y, pose.position.z]
    return T


def write_pose(pose, T: np.ndarray) -> None:
    pose.position.x, pose.position.y, pose.position.z = (float(v) for v in T[:3, 3])
    x, y, z, w = Rotation.from_matrix(T[:3, :3]).as_quat()
    pose.orientation.x, pose.orientation.y, pose.orientation.z, pose.orientation.w = x, y, z, w


class BackendNode(Node):
    def __init__(self, args: argparse.Namespace, backend: SlamBackend):
        super().__init__("slam_backend")
        self.args = args
        self.backend = backend
        self.spool = args.spool.resolve()
        bridge = getattr(backend, "map_bridge", None)
        self.raw_scans = RawScanSpool(self.spool, bridge, backend.config) if bridge is not None else None
        self._frontend_export_state = None
        self._frontend_epoch = None
        self._raw_error = None
        self._last_odom_header = None  # (frame_id, stamp) from incoming odometry
        namespace = args.namespace.rstrip("/")
        self.odometry_pub = self.create_publisher(Odometry, f"{namespace}/corrected_odometry", 10)
        self.status_pub = self.create_publisher(String, f"{namespace}/status", 10)
        self._pc2_type, self._pfield_type = _load_pointcloud_types()
        global_map_hz = float(getattr(args, "global_map_hz", 0.5))
        self.global_map_pub = (
            self.create_publisher(self._pc2_type, f"{namespace}/global_map", _global_map_qos())
            if global_map_hz > 0.0 and self._pc2_type is not None
            else None
        )
        self._last_global_map_publish_s = -math.inf
        self._last_global_map_state: tuple[int, int, int] | None = None
        self._cached_global_map_pts: np.ndarray | None = None
        self._cb_cond = threading.Condition()
        self._active_callbacks = 0
        self._stopping = False
        self._finalize_summary: dict | None = None
        self.tf = TransformBroadcaster(self)
        self.create_subscription(
            Odometry, args.odometry_topic, self.on_odometry, 50, callback_group=MutuallyExclusiveCallbackGroup()
        )
        self._poll_timer = self.create_timer(
            args.poll_s, self.poll, callback_group=MutuallyExclusiveCallbackGroup()
        )
        cfg = backend.config
        cpp_available, cpp_error = accel.get_accel_status()
        config_label = "defaults" if args.config is None else str(args.config)
        self.get_logger().info(
            f"SLAM backend initialized: config={config_label} "
            f"zupt={cfg.zupt_enabled} icp_gravity_sigma_rad={cfg.icp_gravity_sigma_rad} "
            f"graph_gravity_sigma_rad={cfg.graph_gravity_sigma_rad} "
            f"min_loop_travel_m={cfg.min_loop_travel_m} min_loop_spacing_m={cfg.min_loop_spacing_m} "
            f"loop_max_jump_translation_m={cfg.loop_max_jump_translation_m} "
            f"floor_gravity_world_calibration={cfg.floor_gravity_world_calibration} "
            f"planar_ba={cfg.planar_ba_enabled} planar_ba_cpp_available={cpp_available} "
            f"planar_ba_window_size={cfg.planar_ba_window_size} "
            f"planar_ba_every={cfg.planar_ba_every} planar_ba_global_every={cfg.planar_ba_global_every}"
        )
        if cfg.planar_ba_enabled and not cpp_available:
            fallback_desc = (
                f"periodic gravity PGO (gravity_optimize_every={cfg.gravity_optimize_every})"
                if cfg.gravity_optimize_every > 0
                else "loop-closure PGO only (gravity_optimize_every=0)"
            )
            self.get_logger().warning(
                f"Planar BA enabled in config but C++ accelerator is unavailable ({cpp_error}); "
                f"falling back to {fallback_desc}."
            )
        if cfg.floor_gravity_world_calibration:
            self.get_logger().info(
                "Indoor flat-floor gravity world calibration is enabled "
                "(floor_gravity_world_calibration=True); use outdoor preset on sloped terrain."
            )

    def _enter_callback(self) -> bool:
        with self._cb_cond:
            if self._stopping:
                return False
            self._active_callbacks += 1
            return True

    def _exit_callback(self) -> None:
        with self._cb_cond:
            self._active_callbacks -= 1
            if self._active_callbacks == 0:
                self._cb_cond.notify_all()

    def begin_shutdown_and_wait(self) -> None:
        """拒收后续 ROS 回调并等待所有在途 poll/odometry 回调退出。"""
        with self._cb_cond:
            self._stopping = True
            while self._active_callbacks > 0:
                self._cb_cond.wait()

    def on_odometry(self, message: Odometry) -> None:
        if not self._enter_callback():
            return
        try:
            in_frame = message.header.frame_id or self.args.odom_frame
            self._last_odom_header = (in_frame, message.header.stamp)
            raw_pose = pose_matrix(message.pose.pose)
            stamp = message.header.stamp
            stamp_ns = stamp if isinstance(stamp, int) else stamp.sec * 1_000_000_000 + stamp.nanosec
            if self.raw_scans is not None and in_frame == self.args.odom_frame:
                self.raw_scans.add_odometry(stamp_ns, raw_pose)
            world_pose, covariance = corrected_odometry(
                raw_pose, getattr(message.pose, "covariance", None), self.backend.T_world_odom,
                stamp_ns=stamp_ns,
                frame_id=self.args.world_frame, health=self.backend.pose_health)
            if covariance is not None:
                message.pose.covariance = covariance.ravel().tolist()
            write_pose(message.pose.pose, world_pose)
            message.header.frame_id = self.args.world_frame
            self.odometry_pub.publish(message)
        finally:
            self._exit_callback()

    def poll(self) -> None:
        if not self._enter_callback():
            return
        try:
            if self.spool.is_dir():
                for directory in ready_directories(self.spool):
                    if not self.ingest(directory) and directory.exists():
                        break
                self.drain_raw_scans()
            self.publish_tf()
            self.publish_global_map()
            self.publish_status()
        finally:
            self._exit_callback()

    def drain_raw_scans(self, through_ns=None):
        """只从该会话已发布的关键帧建立锚，前端整次扫描读取同一平面视图。"""
        if self.raw_scans is None:
            return
        try:
            self.raw_scans.drain(self.backend.map, through_ns=through_ns)
            self._raw_error = None
        except (OSError, ValueError, RuntimeError) as error:
            self._raw_error = f"{type(error).__name__}: {error}"
            self.get_logger().warning(f"原始采集提交待重试：{self._raw_error}")
        self.export_frontend()

    def export_frontend(self):
        if self.raw_scans is None:
            return
        bridge = self.raw_scans.bridge
        snapshot = bridge.view.latest()
        correction = self.backend.T_world_odom
        transform = np.eye(4) if correction is None else correction
        state = (snapshot.key, self._frontend_epoch, transform.tobytes())
        if state != self._frontend_export_state:
            bridge.export_frontend(self.spool, transform, source_epoch=self._frontend_epoch,
                                   range_sigma_m=self.backend.config.adaptive_geometry.range_sigma_m)
            self._frontend_export_state = state

    def publish_global_map(self, *, force: bool = False) -> bool:
        """按设定频率发布世界系点云，回环或现有位姿图精化后立即刷新。"""
        if self.global_map_pub is None or self._pc2_type is None or self._pfield_type is None:
            return False
        n_kf = len(self.backend.map.keyframes)
        if n_kf == 0:
            return False
        loops = int(self.backend.loop_count)
        state = (n_kf, loops, self.backend.graph_version)
        previous = self._last_global_map_state
        pose_update = previous is not None and (
            loops > previous[1] or (n_kf == previous[0] and state[2] != previous[2])
        )
        now = time.monotonic()
        hz = float(getattr(self.args, "global_map_hz", 0.5))
        min_period_s = 0.0 if hz <= 0.0 else (1.0 / hz)
        if not force and not pose_update:
            if state == self._last_global_map_state:
                return False
            if (now - self._last_global_map_publish_s) < min_period_s:
                return False
        if state != self._last_global_map_state or self._cached_global_map_pts is None:
            voxel_m = float(getattr(self.args, "global_map_voxel_m", 0.15))
            self._cached_global_map_pts = self.backend.map.global_map(voxel_m=voxel_m)
        odom_header = self._last_odom_header
        stamp = odom_header[1] if odom_header is not None else self.get_clock().now().to_msg()
        msg = pack_pointcloud2_xyz(
            self._cached_global_map_pts,
            frame_id=self.args.world_frame,
            stamp=stamp,
            PointCloud2=self._pc2_type,
            PointField=self._pfield_type,
        )
        self.global_map_pub.publish(msg)
        self._last_global_map_publish_s = now
        self._last_global_map_state = state
        return True

    def _quarantine(self, directory: Path) -> None:
        target = directory.with_name("rejected_" + directory.name)
        if not target.exists():
            directory.rename(target)

    def ingest(self, directory: Path) -> bool:
        directory = directory.resolve()
        if directory.parent != self.spool:
            raise RuntimeError(f"refusing to remove {directory} outside {self.spool}")
        try:
            cfg = self.backend.config
            load_visual = cfg.use_visual_retrieval or cfg.use_visual_verification or cfg.color_sc_enabled
            keyframe = read_keyframe(directory, load_visual=load_visual)
        except ValueError as error:
            self.backend.last_error = str(error)
            self._quarantine(directory)
            return False
        self.drain_raw_scans(through_ns=keyframe.stamp_ns - 1)
        event = self.backend.ingest(keyframe)
        if "error" in event:
            self.get_logger().warning(event["error"])
            if not event.get("retryable"):
                self._quarantine(directory)
            return False
        if self.raw_scans is not None:
            self._frontend_epoch = keyframe.key[0]
            if keyframe.key in self.backend.map.keyframes:
                self.raw_scans.register_keyframe(keyframe)
        shutil.rmtree(directory)
        return True

    def publish_tf(self) -> None:
        C = self.backend.T_world_odom
        if C is None:
            return
        odom_header = self._last_odom_header
        message = TransformStamped()
        message.header.stamp = odom_header[1] if odom_header is not None else self.get_clock().now().to_msg()
        message.header.frame_id = self.args.world_frame
        message.child_frame_id = odom_header[0] if odom_header is not None else self.args.odom_frame
        t = message.transform
        t.translation.x, t.translation.y, t.translation.z = (float(v) for v in C[:3, 3])
        x, y, z, w = Rotation.from_matrix(C[:3, :3]).as_quat()
        t.rotation.x, t.rotation.y, t.rotation.z, t.rotation.w = x, y, z, w
        self.tf.sendTransform(message)

    def _status_payload(self) -> str:
        C = self.backend.T_world_odom
        status = {
            "adopted": C is not None,
            "loops": self.backend.loop_count,
            "keyframes": len(self.backend.map.keyframes),
            "last_error": self.backend.last_error,
            "config_path": None if self.args.config is None else str(self.args.config),
            "world_frame": self.args.world_frame,
            "odom_frame": self._last_odom_header[0] if self._last_odom_header is not None else self.args.odom_frame,
            "T_world_odom": None if C is None else C.tolist(),
            "stats": self.backend.observability_stats(),
            "pose_health": self.backend.pose_health.as_dict() if getattr(self.backend, "pose_health", None) else None,
            "raw_scans": ({"pending": self.raw_scans.pending, "committed": self.raw_scans.committed,
                           "last_error": self._raw_error}
                          if self.raw_scans is not None else None),
            "finalize": self._finalize_summary,
        }
        return json.dumps(status, allow_nan=False)

    def write_status_file(self, payload: str | None = None) -> None:
        """将后端状态快照原子写入 ``--status-file``，供运行期与退出收尾后同步统计。"""
        status_file = getattr(self.args, "status_file", None)
        if status_file is None:
            return
        text = self._status_payload() if payload is None else payload
        path = Path(status_file)
        path.parent.mkdir(parents=True, exist_ok=True)
        atomic_write_text(path, text + "\n")

    def publish_status(self) -> None:
        payload = self._status_payload()
        self.status_pub.publish(String(data=payload))
        try:
            self.write_status_file(payload)
        except OSError as error:
            self.get_logger().warning(f"Failed to write runtime status file: {error}")


def main(argv=None) -> int:
    args = parse_args(argv)
    stop = threading.Event()
    signal.signal(signal.SIGINT, lambda *_: stop.set())
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    prior = None if args.prior_map is None else MapStore.load(args.prior_map)
    config = BackendConfig() if args.config is None else BackendConfig.from_json(args.config)
    bridge = None
    if args.verified_map_dir is not None:
        try:
            from ..verified_map import VerifiedMapCore
        except ModuleNotFoundError as error:
            if error.name != "embodied_navigation.localization_mapping.verified_map":
                raise
            print("共享地图实现尚未安装，原始扫描将保留在队列中。", file=sys.stderr)
        else:
            core = VerifiedMapCore(args.map_id, args.session_id, frame_id=args.world_frame,
                                   clock_id="sensor", storage_dir=args.verified_map_dir)
            bridge = MapCoreBridge(core, core)
    backend = SlamBackend(config, prior_map=prior, map_bridge=bridge, frame_id=args.world_frame)
    rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    node = BackendNode(args, backend)
    executor = MultiThreadedExecutor(num_threads=2)
    executor.add_node(node)
    exit_code = 0
    try:
        while not stop.is_set():
            executor.spin_once(timeout_sec=0.1)
    finally:
        try:
            node.begin_shutdown_and_wait()
        except Exception as error:
            err = f"{type(error).__name__}: {error}"
            backend.last_error = err
            print(f"SLAM backend shutdown barrier failed: {err}", file=sys.stderr)
            exit_code = 1

        timer = getattr(node, "_poll_timer", None)
        if timer is not None:
            try:
                if hasattr(timer, "cancel"):
                    timer.cancel()
            except Exception as error:
                err = f"{type(error).__name__}: {error}"
                backend.last_error = err
                print(f"SLAM backend timer cancel failed: {err}", file=sys.stderr)
                exit_code = 1
            try:
                if hasattr(node, "destroy_timer"):
                    node.destroy_timer(timer)
            except Exception as error:
                err = f"{type(error).__name__}: {error}"
                backend.last_error = err
                print(f"SLAM backend timer destroy failed: {err}", file=sys.stderr)
                exit_code = 1

        try:
            executor.shutdown()
        except Exception as error:
            err = f"{type(error).__name__}: {error}"
            backend.last_error = err
            print(f"SLAM backend executor shutdown failed: {err}", file=sys.stderr)
            exit_code = 1

        # 所有在途回调已在 begin_shutdown_and_wait() 退出，主线程逐帧独立保护排空 spool。
        try:
            ready_dirs = ready_directories(node.spool) if node.spool.is_dir() else []
        except Exception as error:
            err = f"{type(error).__name__}: {error}"
            backend.last_error = err
            print(f"SLAM backend spool scan failed: {err}", file=sys.stderr)
            exit_code = 1
            ready_dirs = []
        for directory in ready_dirs:
            try:
                if not node.ingest(directory):
                    print(
                        f"SLAM backend rejected keyframe during shutdown drain: {directory.name}",
                        file=sys.stderr,
                    )
                    exit_code = 1
            except Exception as error:
                err = f"{type(error).__name__}: {error}"
                backend.last_error = err
                print(
                    f"SLAM backend spool drain failed ({directory.name}): {err}",
                    file=sys.stderr,
                )
                exit_code = 1

        try:
            if node.spool.is_dir():
                node.drain_raw_scans()
            if node.raw_scans is not None:
                node.raw_scans.close()
                if node._raw_error:
                    exit_code = 1
        except Exception as error:
            backend.last_error = f"{type(error).__name__}: {error}"
            print(f"原始扫描排空失败，已保留待重试批次：{error}", file=sys.stderr)
            exit_code = 1

        try:
            node.destroy_node()
        except Exception as error:
            err = f"{type(error).__name__}: {error}"
            backend.last_error = err
            print(f"SLAM backend destroy_node failed: {err}", file=sys.stderr)
            exit_code = 1

        try:
            rclpy.shutdown()
        except Exception as error:
            err = f"{type(error).__name__}: {error}"
            backend.last_error = err
            print(f"SLAM backend rclpy shutdown failed: {err}", file=sys.stderr)
            exit_code = 1

        if args.save_map is not None:
            try:
                node._finalize_summary = backend.finalize()
                node.export_frontend()
            except Exception as error:
                err = f"{type(error).__name__}: {error}"
                backend.last_error = err
                node._finalize_summary = {
                    "ran": False,
                    "used_cpp": False,
                    "committed": False,
                    "error": err,
                }
                print(
                    f"SLAM backend finalize() failed; saving current map anyway: {err}",
                    file=sys.stderr,
                )
                exit_code = 1
            try:
                backend.save_map(args.save_map)
            except Exception as error:
                err = f"{type(error).__name__}: {error}"
                backend.last_error = err
                print(f"SLAM backend save_map() failed: {err}", file=sys.stderr)
                exit_code = 1

        try:
            node.write_status_file()
        except Exception as error:
            print(
                f"SLAM backend status file write failed: {type(error).__name__}: {error}",
                file=sys.stderr,
            )
            exit_code = 1
    return exit_code


if __name__ == "__main__":
    raise SystemExit(main())
