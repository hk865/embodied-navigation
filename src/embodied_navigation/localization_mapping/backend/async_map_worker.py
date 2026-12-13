"""将慢速 VerifiedMapCore 入库与共享内存发布从 SLAM 位姿图关键路径异步解耦。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import hashlib
import math
import multiprocessing as mp
from pathlib import Path
import queue
import threading
import time
import types
from typing import Any

import numpy as np

from ...common.geometry.rigid import as_transform, inverse_transform, transform_points, validate_rotation
from ...perception.dynamic_lidar_filter import (
    DynamicLidarFilterConfig,
    Se3Trajectory,
    ray_protection,
    scan_ray_geometry,
)
from .keyframes import Keyframe
from .map_core_bridge import BeamEvidence, build_frame_batch, capture_anchor


@dataclass(frozen=True)
class _PlainPoseHealth:
    """跨进程边界的可序列化位姿健康快照，避免 MappingProxyType 无法 pickle。"""

    needs_active_loop: bool
    valid_until_ns: int | None
    covariance_valid: bool
    degradation_type: str | None
    tracking_status_after_aid: str | None
    T_world_body: tuple[tuple[float, ...], ...]
    payload_dict: dict[str, Any]

    @classmethod
    def from_pose_health(cls, pose_health: Any) -> _PlainPoseHealth | None:
        """从 PoseHealth 实例构造纯 Python 可序列化副本。"""
        if pose_health is None:
            return None
        if isinstance(pose_health, cls):
            return pose_health
        payload = pose_health.as_dict() if hasattr(pose_health, "as_dict") else {}
        t_wb = np.asarray(getattr(pose_health, "T_world_body", np.eye(4)), dtype=np.float64)
        return cls(
            needs_active_loop=bool(getattr(pose_health, "needs_active_loop", False)),
            valid_until_ns=(
                None
                if getattr(pose_health, "valid_until_ns", None) is None
                else int(pose_health.valid_until_ns)
            ),
            covariance_valid=bool(getattr(pose_health, "covariance_valid", False)),
            degradation_type=getattr(pose_health, "degradation_type", None),
            tracking_status_after_aid=getattr(pose_health, "tracking_status_after_aid", None),
            T_world_body=tuple(tuple(float(v) for v in row) for row in t_wb),
            payload_dict=dict(payload),
        )

    def as_dict(self) -> dict[str, Any]:
        """返回与 PoseHealth.as_dict() 一致的普通字典。"""
        return dict(self.payload_dict)


@dataclass(frozen=True)
class _QueuedKeyframe:
    """关键帧异步提交载荷，携带快照副本以隔离开销与线程竞争。"""

    key: tuple
    stamp_ns: int
    available_ns: int
    capture_id: str
    points_lidar: np.ndarray
    T_odom_body: np.ndarray
    T_body_lidar: np.ndarray
    world_poses: dict[tuple, np.ndarray]
    T_world_odom: np.ndarray | None
    pose_health: Any
    dynamic_clusters_body: tuple[np.ndarray, ...] = ()
    dynamic_clusters_odom: tuple[np.ndarray, ...] = ()


class AsyncVerifiedMapWorker:
    """后台工作线程：异步摄入精简射线证据到 VerifiedMapCore 并维护 LVFT/LVPL 共享内存。"""

    def __init__(
        self,
        bridge,
        *,
        config,
        world_frame: str = "map",
        frontend_features_shm: Path | None = None,
        planner_mailbox: Path | None = None,
        planner_slice_interval_s: float = 15.0,
        max_queue: int = 6,
        ray_voxel_m: float = 0.20,
        max_rays: int = 1024,
        heartbeat_period_ns: int = 200_000_000,
    ) -> None:
        self._bridge = bridge
        self._config = config
        self._world_frame = world_frame
        self._lvft_path = None if frontend_features_shm is None else Path(frontend_features_shm)
        self._planner_mailbox = None if planner_mailbox is None else Path(planner_mailbox)
        self._planner_slice_interval_s = float(planner_slice_interval_s)
        self._ray_voxel_m = float(ray_voxel_m)
        self._max_rays = int(max_rays)
        self._heartbeat_period_ns = int(heartbeat_period_ns)
        self._clear_config = DynamicLidarFilterConfig(
            voxel_m=config.dynamic_voxel_m,
            surface_tolerance_m=config.dynamic_surface_tolerance_m,
            vertical_beam_gait_margin_deg=config.dynamic_vertical_beam_gait_margin_deg,
            azimuth_guard_deg=config.dynamic_azimuth_guard_deg,
        )

        self._cond = threading.Condition()
        self._queue: deque[_QueuedKeyframe] = deque()
        self._max_queue = max(1, int(max_queue))
        self._stop = False
        self._stop_deadline: float | None = None
        self._closed = False

        # 运行期最新位姿状态，供后台关键帧后及高频心跳刷新共用。
        self._latest_T_world_odom: np.ndarray | None = None
        self._latest_pose_health = None
        self._latest_odom_stamp_ns: int | None = None
        self._latest_odom_pose_raw: np.ndarray | None = None
        self._latest_world_poses: dict[tuple, np.ndarray] = {}
        self._pending_heartbeat = False

        self._lvft_writer = None
        self._last_lvft_as_of_ns: int = -1
        self._last_lvft_generation: int = 0
        self._last_surfaces: int = 0
        self._last_dynamic_boxes: int = 0
        self._dynamic_boxes_published: int = 0
        # 保留最近 8 个含动态目标的关键帧簇：(frame_kind, kf_key, kf_stamp_ns, available_ns, T_odom_body, boxes)。
        self._recent_dynamic_clusters: deque[
            tuple[str, tuple, int, int, np.ndarray, tuple[np.ndarray, ...]]
        ] = deque(maxlen=8)

        self._planner_bridge = None
        self._last_planner_publish_s: float = -math.inf
        self._planner_published: int = 0
        self._planner_last_error: str | None = None

        self._enqueued: int = 0
        self._processed: int = 0
        self._dropped_backlog: int = 0
        self._last_error: str | None = None

        self._thread = threading.Thread(
            target=self._run,
            name="async_verified_map_worker",
            daemon=True,
        )
        self._thread.start()

    def enqueue_keyframe(
        self,
        keyframe: Keyframe,
        world_poses: dict[tuple, np.ndarray],
        T_world_odom: np.ndarray | None,
        pose_health: Any,
        available_ns: int | None = None,
        dynamic_clusters_body: tuple[np.ndarray, ...] = (),
        dynamic_clusters_odom: tuple[np.ndarray, ...] = (),
    ) -> None:
        """非阻塞提交关键帧证据，队满时丢弃最老未处理关键帧并保留最新世界位姿。"""
        poses_copy = {k: np.array(v, dtype=np.float64, copy=True) for k, v in world_poses.items()}
        T_copy = None if T_world_odom is None else np.array(T_world_odom, dtype=np.float64, copy=True)
        clusters_body_copy = tuple(np.array(box, dtype=np.float64, copy=True) for box in dynamic_clusters_body)
        clusters_odom_copy = tuple(np.array(box, dtype=np.float64, copy=True) for box in dynamic_clusters_odom)
        item = _QueuedKeyframe(
            key=keyframe.key,
            stamp_ns=int(keyframe.stamp_ns),
            available_ns=int(keyframe.stamp_ns if available_ns is None else available_ns),
            capture_id=str(keyframe.capture_id),
            points_lidar=np.array(keyframe.points_lidar, dtype=np.float64, copy=True),
            T_odom_body=np.array(keyframe.T_odom_body, dtype=np.float64, copy=True),
            T_body_lidar=np.array(keyframe.T_body_lidar, dtype=np.float64, copy=True),
            world_poses=poses_copy,
            T_world_odom=T_copy,
            pose_health=pose_health,
            dynamic_clusters_body=clusters_body_copy,
            dynamic_clusters_odom=clusters_odom_copy,
        )
        with self._cond:
            if self._stop or self._closed:
                return
            if len(self._queue) >= self._max_queue:
                self._queue.popleft()
                self._dropped_backlog += 1
            self._queue.append(item)
            self._latest_world_poses = poses_copy
            if clusters_odom_copy:
                self._recent_dynamic_clusters.append(
                    ("odom", keyframe.key, int(keyframe.stamp_ns), item.available_ns, np.array(keyframe.T_odom_body, dtype=np.float64, copy=True), clusters_odom_copy)
                )
            elif clusters_body_copy:
                self._recent_dynamic_clusters.append(
                    ("body", keyframe.key, int(keyframe.stamp_ns), item.available_ns, np.array(keyframe.T_odom_body, dtype=np.float64, copy=True), clusters_body_copy)
                )
            if T_copy is not None:
                self._latest_T_world_odom = T_copy
            if pose_health is not None:
                self._latest_pose_health = pose_health
            self._enqueued += 1
            self._cond.notify()

    def update_runtime_state(
        self,
        *,
        T_world_odom: np.ndarray | None,
        pose_health: Any,
        odom_stamp_ns: int | None,
        odom_pose_raw: np.ndarray | None,
    ) -> None:
        """同步最新里程计戳与校正矩阵，若距上次 LVFT 写入超 0.2s 则唤醒心跳刷新。"""
        with self._cond:
            if self._stop or self._closed:
                return
            if T_world_odom is not None:
                self._latest_T_world_odom = np.array(T_world_odom, dtype=np.float64, copy=True)
            if pose_health is not None:
                self._latest_pose_health = pose_health
            if odom_stamp_ns is not None:
                self._latest_odom_stamp_ns = int(odom_stamp_ns)
            if odom_pose_raw is not None:
                self._latest_odom_pose_raw = np.array(odom_pose_raw, dtype=np.float64, copy=True)
            if (
                self._lvft_path is not None
                and self._latest_odom_stamp_ns is not None
                and self._last_lvft_as_of_ns >= 0
                and self._latest_pose_health is not None
            ):
                target_ns = self._latest_odom_stamp_ns
                if self._latest_pose_health.valid_until_ns is not None:
                    target_ns = min(target_ns, int(self._latest_pose_health.valid_until_ns))
                if (target_ns - self._last_lvft_as_of_ns) >= self._heartbeat_period_ns:
                    self._pending_heartbeat = True
                    self._cond.notify()

    def status(self) -> dict[str, Any]:
        """返回异步工作线程队列与发布状态摘要。"""
        with self._cond:
            return {
                "enqueued": self._enqueued,
                "processed": self._processed,
                "pending": len(self._queue),
                "dropped_backlog": self._dropped_backlog,
                "last_error": self._last_error,
                "last_lvft_generation": self._last_lvft_generation,
                "last_surfaces": self._last_surfaces,
                "last_dynamic_boxes": self._last_dynamic_boxes,
                "dynamic_boxes_published": self._dynamic_boxes_published,
                "planner_published": self._planner_published,
                "planner_last_error": self._planner_last_error,
            }

    def flush_final_poses(
        self,
        world_poses: dict[tuple, np.ndarray],
        T_world_odom: np.ndarray | None,
        pose_health: Any,
    ) -> None:
        """在退出前记录全局 finalize 后的最新位姿供最终异步发布使用。"""
        poses_copy = {k: np.array(v, dtype=np.float64, copy=True) for k, v in world_poses.items()}
        T_copy = None if T_world_odom is None else np.array(T_world_odom, dtype=np.float64, copy=True)
        with self._cond:
            if self._closed:
                return
            self._latest_world_poses = poses_copy
            if T_copy is not None:
                self._latest_T_world_odom = T_copy
            if pose_health is not None:
                self._latest_pose_health = pose_health

    def close(self, *, timeout_s: float = 10.0) -> None:
        """有界排空待处理项后停止线程并关闭共享内存与 VerifiedMapCore。"""
        total = max(0.2, float(timeout_s))
        drain_budget = max(0.1, total - 2.0) if total > 2.5 else total * 0.7
        deadline = time.monotonic() + drain_budget
        with self._cond:
            if self._closed:
                return
            self._stop = True
            self._stop_deadline = deadline
            self._cond.notify_all()
        if self._thread.is_alive():
            self._thread.join(timeout=total)
        with self._cond:
            self._closed = True
        if self._lvft_writer is not None:
            try:
                self._lvft_writer.close()
            finally:
                self._lvft_writer = None
        if self._bridge is not None:
            self._bridge.close()

    def _run(self) -> None:
        while True:
            item = None
            do_heartbeat = False
            with self._cond:
                while not self._queue and not self._pending_heartbeat and not self._stop:
                    self._cond.wait(timeout=0.5)
                if self._stop and self._stop_deadline is not None and time.monotonic() >= self._stop_deadline:
                    return
                # 优先执行 <1ms 的 LVFT 心跳保鲜，避免队列积压饿死前端时效门。
                if self._pending_heartbeat and not self._stop:
                    do_heartbeat = True
                    self._pending_heartbeat = False
                elif self._queue:
                    item = self._queue.popleft()
                elif self._stop:
                    return
            if item is not None:
                try:
                    self._process_keyframe(item)
                except Exception as exc:
                    with self._cond:
                        self._last_error = f"{type(exc).__name__}: {exc}"
            elif do_heartbeat:
                try:
                    self._publish_lvft_heartbeat()
                except Exception as exc:
                    with self._cond:
                        self._last_error = f"{type(exc).__name__}: {exc}"

    def _process_keyframe(self, item: _QueuedKeyframe) -> None:
        pts_lidar = np.asarray(item.points_lidar, dtype=np.float64).reshape(-1, 3)
        if len(pts_lidar) == 0:
            with self._cond:
                self._processed += 1
            return

        current = self._bridge.evidence_view.latest()
        local_id = self._bridge.local_id
        anchor = local_id(capture_anchor(item.key))
        anchor_pose = item.world_poses.get(item.key, item.T_odom_body)

        t_s = float(item.stamp_ns) * 1e-9
        beam_times = np.full(len(pts_lidar), t_s, dtype=np.float64)
        traj = Se3Trajectory([(t_s - 0.005, item.T_odom_body), (t_s, item.T_odom_body)])
        start, end, pose_ref = scan_ray_geometry(pts_lidar, beam_times, traj, item.T_body_lidar, t_s)
        to_ref = inverse_transform(pose_ref)
        origins = transform_points(to_ref, start)
        points = transform_points(to_ref, end)
        limits, unobstructed = ray_protection(end, start, self._clear_config)
        times = np.zeros(len(pts_lidar), dtype=np.int64)
        samples = np.arange(len(pts_lidar), dtype=np.int64)

        range_sigma = self._config.adaptive_geometry.range_sigma_m
        beams = BeamEvidence(points, origins, times, limits, samples, range_sigma, unobstructed)
        calib = hashlib.sha256(np.asarray(item.T_body_lidar, dtype="<f8").tobytes()).hexdigest()
        batch = build_frame_batch(
            current.key,
            local_id(item.capture_id),
            anchor,
            item.stamp_ns,
            max(item.available_ns, current.key.as_of_ns),
            calib,
            beams,
            anchor_pose,
            self._config.surface,
            T_anchor_capture=np.eye(4),
            source_kind="lidar",
            lifecycle=self._bridge.lifecycle,
            max_ray_samples=self._max_rays if self._max_rays > 0 else None,
        )
        self._bridge.submit(batch)

        # 合批提交全部关键帧锚位姿，避免同一帧多次触发 projection 重建。
        latest = self._bridge.evidence_view.latest()
        with self._cond:
            poses_snapshot = self._latest_world_poses or item.world_poses
            T_world_odom = self._latest_T_world_odom if self._latest_T_world_odom is not None else item.T_world_odom
            pose_health = self._latest_pose_health if self._latest_pose_health is not None else item.pose_health
            odom_stamp_ns = self._latest_odom_stamp_ns
            odom_pose_raw = self._latest_odom_pose_raw
        mapped_poses = {local_id(capture_anchor(k)): pose for k, pose in poses_snapshot.items()}
        mapped_poses.setdefault(anchor, anchor_pose)
        pub_stamp = max(item.available_ns, latest.key.as_of_ns)
        self._bridge.publish(mapped_poses, pub_stamp, "causal_online", parent=latest)

        snapshot = self._bridge.reference()
        self._publish_lvft(
            snapshot,
            T_world_odom=T_world_odom,
            pose_health=pose_health,
            odom_stamp_ns=odom_stamp_ns,
            odom_pose_raw=odom_pose_raw,
        )
        self._publish_planner_slice(snapshot, T_world_odom=T_world_odom, pose_health=pose_health)
        with self._cond:
            self._processed += 1
            self._last_error = None

    def _publish_lvft_heartbeat(self) -> None:
        if self._lvft_path is None:
            return
        with self._cond:
            T_world_odom = self._latest_T_world_odom
            pose_health = self._latest_pose_health
            odom_stamp_ns = self._latest_odom_stamp_ns
            odom_pose_raw = self._latest_odom_pose_raw
        snapshot = self._bridge.reference()
        self._publish_lvft(
            snapshot,
            T_world_odom=T_world_odom,
            pose_health=pose_health,
            odom_stamp_ns=odom_stamp_ns,
            odom_pose_raw=odom_pose_raw,
        )

    def _publish_lvft(
        self,
        snapshot,
        *,
        T_world_odom: np.ndarray | None,
        pose_health: Any,
        odom_stamp_ns: int | None,
        odom_pose_raw: np.ndarray | None,
    ) -> None:
        if self._lvft_path is None or (not self._lvft_path.parent.is_dir()):
            return
        from ..verified_map.live_shm import (
            HEALTH_COVARIANCE_VALID,
            HEALTH_DEGRADED_LIDAR,
            HEALTH_DEGRADED_VIO,
            HEALTH_TRANSFORM_INVALID,
        )

        correction = None
        if T_world_odom is not None:
            try:
                correction = as_transform(T_world_odom)
                validate_rotation(correction[:3, :3], "T_world_odom", tolerance=1e-6)
            except ValueError:
                correction = None
        lost = pose_health is not None and bool(getattr(pose_health, "needs_active_loop", False))
        located = correction is not None and not lost
        transform = np.eye(4) if correction is None else correction

        # 当里程计时间戳推进时，在 pose_health.valid_until_ns 上界内同步刷新 LVFT 时戳。
        effective_ns = snapshot.key.as_of_ns
        if odom_stamp_ns is not None:
            target_ns = int(odom_stamp_ns)
            if pose_health is not None and pose_health.valid_until_ns is not None:
                target_ns = min(target_ns, int(pose_health.valid_until_ns))
            if target_ns > effective_ns:
                effective_ns = target_ns

        flags = 0 if located else HEALTH_TRANSFORM_INVALID
        if lost:
            flags |= HEALTH_DEGRADED_VIO
        center = transform[:3, 3]
        if odom_pose_raw is not None:
            center = (transform @ odom_pose_raw)[:3, 3]
        if pose_health is not None:
            within_valid = (
                pose_health.valid_until_ns is None or effective_ns <= pose_health.valid_until_ns
            )
            if located and pose_health.covariance_valid and within_valid:
                flags |= HEALTH_COVARIANCE_VALID
            if getattr(pose_health, "degradation_type", None) == "degraded_lidar":
                flags |= HEALTH_DEGRADED_LIDAR
            if odom_pose_raw is None:
                center = np.asarray(pose_health.T_world_body)[:3, 3]
        center_xyz = tuple(map(float, center))

        extra_dynamic_boxes = []
        if located:
            with self._cond:
                recent_clusters = list(self._recent_dynamic_clusters)
                world_poses_copy = dict(self._latest_world_poses)
            ttl_ns = 1_500_000_000
            for frame_kind, kf_key, kf_stamp_ns, avail_ns, t_odom_body, boxes in recent_clusters:
                # 严格因果边界：未来时刻动态框（kf_stamp_ns > effective_ns 或 avail_ns > effective_ns）绝不泄漏到早期快照。
                if kf_stamp_ns > effective_ns or avail_ns > effective_ns or effective_ns > kf_stamp_ns + ttl_ns:
                    continue
                t_box_to_world = (
                    transform
                    if frame_kind == "odom"
                    else world_poses_copy.get(kf_key, transform @ t_odom_body)
                )
                until_ns = kf_stamp_ns + ttl_ns
                for box in boxes:
                    arr = np.asarray(box, dtype=np.float64)
                    if arr.shape != (2, 3) or not np.all(np.isfinite(arr)):
                        continue
                    lo, hi = arr[0], arr[1]
                    # 将重力对齐 odom 框（或兼容机体系框）的 8 个角点投影到世界系后再取外包，消除机身安装俯角导致的垂向挖洞偏置。
                    corners_src = np.array(
                        [
                            [lo[0] if (m & 1) == 0 else hi[0],
                             lo[1] if (m & 2) == 0 else hi[1],
                             lo[2] if (m & 4) == 0 else hi[2]]
                            for m in range(8)
                        ],
                        dtype=np.float64,
                    )
                    corners_world = transform_points(t_box_to_world, corners_src)
                    # 非对称贴地外扩：水平各外扩 0.12m、顶部外扩 0.12m，底部仅 0.02m 以免挖空行人脚下地面/路沿。
                    pad_lo = np.array([0.12, 0.12, 0.02], dtype=np.float64)
                    pad_hi = np.array([0.12, 0.12, 0.12], dtype=np.float64)
                    extra_dynamic_boxes.append({
                        "bounds_min": np.min(corners_world, axis=0) - pad_lo,
                        "bounds_max": np.max(corners_world, axis=0) + pad_hi,
                        "vel_xyz": (0.0, 0.0, 0.0),
                        "valid_until_ns": until_ns,
                    })

        sigma = self._config.adaptive_geometry.range_sigma_m
        self._lvft_writer = self._bridge.export_frontend_shm(
            self._lvft_path,
            transform,
            center_xyz=center_xyz,
            health_flags=flags,
            range_sigma_m=sigma,
            writer=self._lvft_writer,
            snapshot=snapshot,
            as_of_ns_override=effective_ns,
            extra_dynamic_boxes=extra_dynamic_boxes,
        )
        latest_snap = self._lvft_writer.read_latest()
        with self._cond:
            self._last_lvft_as_of_ns = effective_ns
            if latest_snap is not None:
                self._last_lvft_generation = int(latest_snap["generation"])
                self._last_surfaces = len(latest_snap["surfaces"])
                self._last_dynamic_boxes = len(latest_snap["dynamic_boxes"])
                if self._last_dynamic_boxes > 0:
                    self._dynamic_boxes_published += 1

    def _publish_planner_slice(self, snapshot, *, T_world_odom: np.ndarray | None, pose_health: Any) -> None:
        if self._planner_mailbox is None:
            return
        if not (self._planner_mailbox / "observation.json").is_file():
            return
        has_verified = any(s.state == "verified" for s in snapshot.surfaces)
        has_voxels = any(
            getattr(v, "occupancy", None) == "occupied" and getattr(v, "state", None) != "evicted"
            for v in getattr(snapshot, "voxels", ())
        )
        if not (has_verified or has_voxels):
            return
        now = time.monotonic()
        if (now - self._last_planner_publish_s) < self._planner_slice_interval_s:
            return
        try:
            if self._planner_bridge is None:
                from ...simulation.dynanav.planner_map_bridge import PlannerMapBridge

                self._planner_bridge = PlannerMapBridge(self._planner_mailbox)
            health_payload = None
            if pose_health is not None and (pose_health.covariance_valid or pose_health.needs_active_loop):
                health_payload = pose_health.as_dict()
            deadline = snapshot.key.as_of_ns + round(max(1.0, 2.0 * self._planner_slice_interval_s) * 1e9)
            self._planner_bridge.publish(snapshot, pose_health=health_payload, valid_until_ns=deadline)
            self._last_planner_publish_s = now
            with self._cond:
                self._planner_published += 1
                self._planner_last_error = None
        except (OSError, ValueError, RuntimeError, TypeError) as exc:
            with self._cond:
                self._planner_last_error = f"{type(exc).__name__}: {exc}"


def _process_worker_main(
    verified_map_dir: str,
    map_id: str,
    session_id: str,
    world_frame: str,
    config_path: str | None,
    config_obj: Any,
    frontend_features_shm: str | None,
    planner_mailbox: str | None,
    planner_slice_interval_s: float,
    max_queue: int,
    ray_voxel_m: float,
    max_rays: int,
    heartbeat_period_ns: int,
    cmd_queue: Any,
    status_queue: Any,
) -> None:
    """独立子进程入口：隔离 VerifiedMapCore 纯 Python 计算，消除主进程 GIL 争用。"""
    from .backend import BackendConfig
    from .map_core_bridge import open_runtime_map_bridge
    from ..verified_map import VerifiedMapCore

    def _emit_status(payload: dict[str, Any]) -> None:
        while True:
            try:
                status_queue.put_nowait(payload)
                return
            except queue.Full:
                try:
                    status_queue.get_nowait()
                except queue.Empty:
                    return

    cfg = (
        config_obj
        if config_obj is not None
        else (BackendConfig() if config_path is None else BackendConfig.from_json(Path(config_path)))
    )
    args = types.SimpleNamespace(
        verified_map_dir=Path(verified_map_dir),
        map_id=map_id,
        session_id=session_id,
        world_frame=world_frame,
        prior_map=None,
    )
    bridge = None
    worker = None
    try:
        bridge = open_runtime_map_bridge(args, VerifiedMapCore)
        worker = AsyncVerifiedMapWorker(
            bridge,
            config=cfg,
            world_frame=world_frame,
            frontend_features_shm=None if frontend_features_shm is None else Path(frontend_features_shm),
            planner_mailbox=None if planner_mailbox is None else Path(planner_mailbox),
            planner_slice_interval_s=planner_slice_interval_s,
            max_queue=max_queue,
            ray_voxel_m=ray_voxel_m,
            max_rays=max_rays,
            heartbeat_period_ns=heartbeat_period_ns,
        )
        _emit_status(worker.status())
        last_push_s = time.monotonic()
        close_timeout = 3.0
        running = True
        while running:
            batch = []
            try:
                batch.append(cmd_queue.get(timeout=0.1))
                while len(batch) < 64:
                    batch.append(cmd_queue.get_nowait())
            except queue.Empty:
                pass

            latest_state = None
            for kind, payload in batch:
                if kind == "state":
                    latest_state = payload
                elif kind == "kf":
                    if latest_state is not None:
                        worker.update_runtime_state(**latest_state)
                        latest_state = None
                    worker.enqueue_keyframe(**payload)
                elif kind == "flush":
                    worker.flush_final_poses(**payload)
                elif kind == "close":
                    close_timeout = float(payload)
                    running = False
            if latest_state is not None:
                worker.update_runtime_state(**latest_state)

            now = time.monotonic()
            if (now - last_push_s) >= 0.1 or not running:
                _emit_status(worker.status())
                last_push_s = now

        worker.close(timeout_s=max(0.5, close_timeout - 0.5))
        _emit_status(worker.status())
    except Exception as exc:
        _emit_status({
            "enqueued": 0,
            "processed": 0,
            "pending": 0,
            "dropped_backlog": 0,
            "last_error": f"{type(exc).__name__}: {exc}",
            "last_lvft_generation": 0,
            "last_surfaces": 0,
            "last_dynamic_boxes": 0,
            "dynamic_boxes_published": 0,
            "planner_published": 0,
            "planner_last_error": None,
        })
        if worker is not None:
            worker.close(timeout_s=1.0)
        elif bridge is not None:
            bridge.close()


class ProcessVerifiedMapWorker:
    """多进程封装：与 AsyncVerifiedMapWorker 同接口，将慢速地图校验迁出 BackendNode GIL。"""

    def __init__(
        self,
        *,
        verified_map_dir: Path,
        map_id: str,
        session_id: str,
        world_frame: str = "map",
        config_path: Path | None = None,
        config: Any = None,
        frontend_features_shm: Path | None = None,
        planner_mailbox: Path | None = None,
        planner_slice_interval_s: float = 15.0,
        max_queue: int = 6,
        ray_voxel_m: float = 0.20,
        max_rays: int = 1024,
        heartbeat_period_ns: int = 200_000_000,
    ) -> None:
        ctx = mp.get_context("spawn")
        self._cmd_queue = ctx.Queue(maxsize=256)
        self._status_queue = ctx.Queue(maxsize=4)
        self._lock = threading.Lock()
        self._closed = False
        self._dropped_ipc = 0
        self._cached_status: dict[str, Any] = {
            "enqueued": 0,
            "processed": 0,
            "pending": 0,
            "dropped_backlog": 0,
            "last_error": None,
            "last_lvft_generation": 0,
            "last_surfaces": 0,
            "last_dynamic_boxes": 0,
            "dynamic_boxes_published": 0,
            "planner_published": 0,
            "planner_last_error": None,
        }
        self._proc = ctx.Process(
            target=_process_worker_main,
            args=(
                str(verified_map_dir),
                str(map_id),
                str(session_id),
                str(world_frame),
                None if config_path is None else str(config_path),
                config if config_path is None else None,
                None if frontend_features_shm is None else str(frontend_features_shm),
                None if planner_mailbox is None else str(planner_mailbox),
                float(planner_slice_interval_s),
                int(max_queue),
                float(ray_voxel_m),
                int(max_rays),
                int(heartbeat_period_ns),
                self._cmd_queue,
                self._status_queue,
            ),
            name="verified_map_worker_proc",
            daemon=True,
        )
        self._proc.start()

    def _send(self, kind: str, payload: Any) -> bool:
        try:
            self._cmd_queue.put_nowait((kind, payload))
            return True
        except (queue.Full, ValueError, OSError):
            self._dropped_ipc += 1
            return False

    def _drain_status(self) -> None:
        while True:
            try:
                latest = self._status_queue.get_nowait()
                if isinstance(latest, dict):
                    self._cached_status = latest
            except (queue.Empty, EOFError, ValueError, OSError):
                return

    def enqueue_keyframe(
        self,
        keyframe: Keyframe,
        world_poses: dict[tuple, np.ndarray],
        T_world_odom: np.ndarray | None,
        pose_health: Any,
        available_ns: int | None = None,
        dynamic_clusters_body: tuple[np.ndarray, ...] = (),
        dynamic_clusters_odom: tuple[np.ndarray, ...] = (),
    ) -> None:
        """非阻塞转发关键帧载荷至子进程。"""
        with self._lock:
            if self._closed:
                return
            kf_copy = Keyframe(
                key=keyframe.key,
                stamp_ns=int(keyframe.stamp_ns),
                T_odom_body=np.array(keyframe.T_odom_body, dtype=np.float64, copy=True),
                T_body_lidar=np.array(keyframe.T_body_lidar, dtype=np.float64, copy=True),
                points_lidar=np.array(keyframe.points_lidar, dtype=np.float64, copy=True),
                covariance_6x6=None,
            )
            poses_copy = {k: np.array(v, dtype=np.float64, copy=True) for k, v in world_poses.items()}
            t_copy = None if T_world_odom is None else np.array(T_world_odom, dtype=np.float64, copy=True)
            clusters_body_copy = tuple(np.array(box, dtype=np.float64, copy=True) for box in dynamic_clusters_body)
            clusters_odom_copy = tuple(np.array(box, dtype=np.float64, copy=True) for box in dynamic_clusters_odom)
            self._send("kf", {
                "keyframe": kf_copy,
                "world_poses": poses_copy,
                "T_world_odom": t_copy,
                "pose_health": _PlainPoseHealth.from_pose_health(pose_health),
                "available_ns": available_ns,
                "dynamic_clusters_body": clusters_body_copy,
                "dynamic_clusters_odom": clusters_odom_copy,
            })

    def update_runtime_state(
        self,
        *,
        T_world_odom: np.ndarray | None,
        pose_health: Any,
        odom_stamp_ns: int | None,
        odom_pose_raw: np.ndarray | None,
    ) -> None:
        """非阻塞同步最新里程计戳与校正矩阵至子进程。"""
        with self._lock:
            if self._closed:
                return
            self._send("state", {
                "T_world_odom": None if T_world_odom is None else np.array(T_world_odom, dtype=np.float64, copy=True),
                "pose_health": _PlainPoseHealth.from_pose_health(pose_health),
                "odom_stamp_ns": None if odom_stamp_ns is None else int(odom_stamp_ns),
                "odom_pose_raw": None if odom_pose_raw is None else np.array(odom_pose_raw, dtype=np.float64, copy=True),
            })

    def status(self) -> dict[str, Any]:
        """读取子进程最近上报的工作状态摘要。"""
        with self._lock:
            self._drain_status()
            out = dict(self._cached_status)
            if self._dropped_ipc > 0:
                out["dropped_ipc"] = self._dropped_ipc
            return out

    def flush_final_poses(
        self,
        world_poses: dict[tuple, np.ndarray],
        T_world_odom: np.ndarray | None,
        pose_health: Any,
    ) -> None:
        """通知子进程更新全局 finalize 后的最终位姿。"""
        with self._lock:
            if self._closed:
                return
            poses_copy = {k: np.array(v, dtype=np.float64, copy=True) for k, v in world_poses.items()}
            t_copy = None if T_world_odom is None else np.array(T_world_odom, dtype=np.float64, copy=True)
            self._send("flush", {
                "world_poses": poses_copy,
                "T_world_odom": t_copy,
                "pose_health": _PlainPoseHealth.from_pose_health(pose_health),
            })

    def close(self, *, timeout_s: float = 5.0) -> None:
        """有界等待子进程排空退出；超时后强制终止以防阻塞主节点收尾。"""
        with self._lock:
            if self._closed:
                return
            self._closed = True
        total = max(0.5, float(timeout_s))
        try:
            self._cmd_queue.put(("close", total), timeout=0.5)
        except (queue.Full, ValueError, OSError):
            pass
        self._proc.join(timeout=total)
        if self._proc.is_alive():
            self._proc.terminate()
            self._proc.join(timeout=1.0)
        self._drain_status()
        for q in (self._cmd_queue, self._status_queue):
            try:
                q.close()
                q.join_thread()
            except (ValueError, OSError):
                pass
