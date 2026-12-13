"""在运行邮箱发布不可变地图切片，并为原生 SCAN 生成同源的局部三态块。"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import fields, is_dataclass, asdict
import fcntl
import json
import math
from pathlib import Path
import struct
import tempfile
from typing import Optional, Union

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.verified_map.track_geometry import live_tracks, track_box
from embodied_navigation.planning.map_view import PlannerMapView, SnapshotKey, UnifiedMapView, snapshot_from_dict
from embodied_navigation.planning.scan_handoff import MapSliceCursor, map_token


def _json_record(value):
    if isinstance(value, Iterable) and not isinstance(value, (str, bytes, Mapping)):
        return [_json_record(item) for item in value]
    if is_dataclass(value):
        return {f.name: _json_record(getattr(value, f.name)) for f in fields(value)}
    if isinstance(value, Mapping):
        return {key: _json_record(item) for key, item in value.items()}
    return value


def _compact_voxels(voxels):
    """仅对已验证且绑定连通分量的体素保留证据链，其余候选体素清空 evidence 以压缩切片体积。"""
    compacted = []
    for voxel in voxels:
        if isinstance(voxel, Mapping):
            keep = voxel.get("state") == "verified" and voxel.get("component_id") is not None
            record = {
                key: ([] if (not keep and key == "evidence") else _json_record(val))
                for key, val in voxel.items()
            }
            if not keep and "evidence" not in record:
                record["evidence"] = []
        elif is_dataclass(voxel):
            keep = getattr(voxel, "state", None) == "verified" and getattr(voxel, "component_id", None) is not None
            record = {
                f.name: ([] if (not keep and f.name == "evidence") else _json_record(getattr(voxel, f.name)))
                for f in fields(voxel)
            }
        else:
            record = _json_record(voxel)
            if isinstance(record, dict) and not (
                record.get("state") == "verified" and record.get("component_id") is not None
            ):
                record["evidence"] = []
        compacted.append(record)
    return compacted


def _voxel_segment(voxels, p, q, *, pitch):
    """当切片尚未形成表面列时，沿着支持高度上方体素采样检查静态占据碰撞。"""
    step = max(float(pitch) * 0.5, 0.05)
    dist = float(np.linalg.norm(q - p))
    n_steps = max(1, int(np.ceil(dist / step)))
    for t in np.linspace(0.0, 1.0, n_steps + 1):
        pt = p + t * (q - p)
        for dz in (0.20, 0.45):
            if voxels.label(voxels.cell((float(pt[0]), float(pt[1]), float(pt[2]) + dz))) == "occupied":
                return "static_obstacle"
    return None


class PlannerMapBridge:
    """通过原子替换消费完整快照，断档后可以直接从下一份完整切片恢复。"""

    def __init__(self, mailbox, profile=None, *, source: Optional[Union[UnifiedMapView, str, Path]] = None):
        self.cursor = MapSliceCursor(mailbox)
        self.source = Path(source) if isinstance(source, (str, Path)) else source
        self._source_file = None
        self.view = PlannerMapView() if profile is None else PlannerMapView(profile=profile)
        self.current = None
        self.pose_health = None
        self._payload = None

    def pull(self):
        """从运行配置的文件或只读核心取最新快照，键不变时复用邮箱文件。"""
        if self.source is None:
            return
        if isinstance(self.source, Path):
            if self.source.resolve() == self.cursor.path.resolve():
                self.refresh()
                return
            stat = self.source.stat()
            identity = stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size
            if identity == self._source_file and self.current and self.cursor.matches(asdict(self.current.key)):
                return
            packet = json.loads(self.source.read_bytes())
            if packet.get("run_id", self.cursor.path.parent.parent.name) != self.cursor.path.parent.parent.name:
                raise ValueError("planner_source_run_mismatch")
        else:
            packet = self.source.latest()
            identity = None
        key = asdict(SnapshotKey.from_key(packet["key"] if isinstance(packet, Mapping) else packet.key))
        health = packet.get("pose_health") if isinstance(packet, Mapping) else getattr(packet, "pose_health", None)
        current_key, current_payload = self.cursor.read()
        if current_key and not self.cursor.accepts(key):
            self.refresh()
            return
        if current_key != key or current_payload.get("pose_health") != _json_record(health):
            self.publish(packet, pose_health=health)
        else:
            self.refresh()
        self._source_file = identity

    def publish(self, snapshot, *, pose_health=None):
        # 规划器从不消费逐射线列表，发布前显式置空 rays 并压缩非验证体素 evidence 以免切片膨胀。
        if is_dataclass(snapshot):
            payload = {
                f.name: (
                    []
                    if f.name == "rays"
                    else _compact_voxels(getattr(snapshot, f.name))
                    if f.name == "voxels"
                    else _json_record(getattr(snapshot, f.name))
                )
                for f in fields(snapshot)
            }
        elif isinstance(snapshot, Mapping):
            payload = {
                key: (
                    []
                    if key == "rays"
                    else _compact_voxels(item)
                    if key == "voxels"
                    else _json_record(item)
                )
                for key, item in snapshot.items()
            }
        else:
            payload = _json_record(snapshot)
            if isinstance(payload, dict):
                payload["rays"] = []
                if "voxels" in payload:
                    payload["voxels"] = _compact_voxels(payload["voxels"])
        run_id = self.cursor.path.parent.parent.name
        if payload.get("run_id", run_id) != run_id:
            raise ValueError("planner_source_run_mismatch")
        payload["run_id"] = run_id
        if pose_health is not None:
            payload["pose_health"] = _json_record(pose_health)
        with self.cursor.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current_key, current_payload = self.cursor.read()
            if current_key == payload["key"]:
                if current_payload.get("pose_health") == payload.get("pose_health"):
                    return self.refresh()
                payload = dict(current_payload, pose_health=payload.get("pose_health"))
            if not self.cursor.accepts(payload["key"]):
                raise ValueError("stale_planner_map_publication")
            payload["retired_sessions"] = self.cursor.retired_for(payload["key"])
            atomic_write_json(self.cursor.path, payload, allow_nan=False)
            return self.refresh()

    def refresh(self):
        key, payload = self.cursor.read()
        if key is None:
            return None
        if key is False:
            raise ValueError("planner_map_slice_unavailable")
        if self.current is None or key != asdict(self.current.key) or payload is not self._payload:
            snapshot = snapshot_from_dict(payload)
            self.current = self.view.update(snapshot)
            self.pose_health = getattr(snapshot, "pose_health", None)
            self._payload = payload
        return self.current


LOCAL_EXTENT_M = (5., 5., 2.5)


def _compute_voxel_arrays(snapshot, center_xyz):
    """计算局部 10×10×5 米原始三态体素与三维机身膨胀占据体素。"""
    step = snapshot.voxels.voxel_m
    origin = np.asarray(snapshot.grid_origin_W)
    extent = np.asarray(LOCAL_EXTENT_M)
    center = np.asarray(center_xyz)
    low = np.floor((center - extent - origin) / step).astype(int)
    high = np.ceil((center + extent - origin) / step).astype(int)
    shape = tuple(map(int, high - low))
    if math.prod(shape) > 16_000_000:
        raise ValueError("planner_voxel_block_exceeds_budget")
    raw = np.asarray(snapshot.voxels.block(tuple(low), tuple(high)), dtype=np.int8)
    # 两个圆柱分别在原生端按航向偏置取样；单圆柱保守覆盖边界相交的所有体素。
    radius = .19
    reach = int(math.ceil(radius / step))
    dx, dy = np.ogrid[-reach:reach + 1, -reach:reach + 1]
    footprint = np.hypot(np.maximum(abs(dx) - 1, 0), np.maximum(abs(dy) - 1, 0)) <= radius / step
    up, down = int(math.ceil(.15 / step)), int(math.ceil(.10 / step))
    volume = np.broadcast_to(footprint[:, :, None], (*footprint.shape, up + down + 1))
    # 无论当前切片是否已有零星推广表面列，均按三维列识别地面/台阶踏面，
    # 在踏面上方机身净空带内填充射束间隙 UNKNOWN 为 FREE，遇真实障碍立即截断；
    # 平地、斜坡、上下楼梯及多层楼板统一适用，未观测域仍保留 UNKNOWN，避免局部列推广塌缩体素块。
    sz = raw.shape[2]
    is_occ = raw == 1
    tread = np.zeros_like(is_occ, dtype=bool)
    if sz >= 3:
        tread[:, :, :-2] = is_occ[:, :, :-2] & (~is_occ[:, :, 1:-1]) & (~is_occ[:, :, 2:])
        tread[:, :, -2] = is_occ[:, :, -2] & (~is_occ[:, :, -1])
    elif sz == 2:
        tread[:, :, 0] = is_occ[:, :, 0] & (~is_occ[:, :, 1])
    body_cells = max(4, int(math.ceil(0.65 / step)))
    clear_fill = np.zeros_like(is_occ, dtype=bool)
    open_mask = tread.copy()
    for dz in range(1, body_cells + 1):
        if dz >= sz:
            break
        survived = open_mask[:, :, :-dz] & (~is_occ[:, :, dz:])
        clear_fill[:, :, dz:] |= survived
        open_mask[:, :, :-dz] = survived
    effective = raw.copy()
    effective[clear_fill & (effective == -1)] = 0
    occ_inf = maximum_filter(
        (effective > 0).astype(np.uint8),
        footprint=volume,
        origin=(0, 0, down - (up + down + 1) // 2),
        mode="constant",
        cval=0,
    )
    inflated = np.where(occ_inf > 0, 1, np.where(effective == 0, 0, -1)).astype(np.int8)
    return raw, inflated, origin, low, float(step), shape


def write_voxel_block(path, snapshot, center_xyz):
    """冻结 10×10×5 米原生查询窗；未知格外扩至完整机体查询范围。"""
    raw, inflated, origin, low, step, shape = _compute_voxel_arrays(snapshot, center_xyz)
    header = struct.pack('<4s64s4d3I', b'PLVX', map_token(asdict(snapshot.key)).encode(),
                         *(origin + low * step), step, *shape)
    with Path(path).open('wb') as stream:
        stream.write(header)
        stream.write(raw.tobytes(order='C'))
        stream.write(inflated.tobytes(order='C'))


def _serialize_dynamic_tracks(snapshot):
    """将快照中的动态轨迹转为共享内存字典列表。"""
    tracks = []
    for track, knots in live_tracks(snapshot):
        centers = []
        half_axes = np.full(3, .05)
        for dt_ms in (0, 500, 1000, 1500, 2000, 3000):
            tick = snapshot.key.as_of_ns + dt_ms * 1_000_000
            lower, upper = track_box(knots, track.velocity_W, tick)
            centers.append((lower + upper) * .5)
            half_axes = np.maximum(half_axes, (upper - lower) * .5)
        tracks.append(dict(instance_id=track.instance_id, valid_until_ns=track.valid_until_ns,
                           pos_xyz=centers[0], vel_xyz=track.velocity_W,
                           half_axes=half_axes, forecast_xyz=centers[1:]))
    return tracks


def live_planner_capacity(snapshot):
    """窗口跨过网格边界时每轴最多多占一格，同一分辨率始终复用映射。"""
    step = snapshot.voxels.voxel_m
    return max(600_000, math.prod(math.ceil(2 * extent / step) + 1 for extent in LOCAL_EXTENT_M))


def write_live_planner_shm(shm_path, snapshot, center_xyz, *, reproject_required: bool = False, writer=None):
    """向双缓冲共享内存写入实时三态体素、逐层 2.5D ESDF 与动态轨迹，并返回可复用的写入器。"""
    from embodied_navigation.localization_mapping.verified_map.live_shm import LivePlannerShm

    raw, inflated, origin, low, step, shape = _compute_voxel_arrays(snapshot, center_xyz)
    esdf = np.empty(shape, dtype=np.float32)
    clear_default = np.float32(max(shape[0], shape[1]) * step)
    for z in range(shape[2]):
        layer = inflated[:, :, z]
        if np.any(layer == 1):
            esdf[:, :, z] = distance_transform_edt(layer != 1).astype(np.float32) * np.float32(step)
        else:
            esdf[:, :, z] = clear_default
    key = snapshot.key
    origin_world = origin + low * step
    slot = dict(
        map_token=map_token(asdict(key)),
        pose_revision=key.pose_revision,
        as_of_ns=key.as_of_ns,
        origin_xyz=(float(origin_world[0]), float(origin_world[1]), float(origin_world[2])),
        voxel_m=float(step),
        raw=raw,
        inflated=inflated,
        esdf=esdf,
        tracks=_serialize_dynamic_tracks(snapshot),
        reproject_required=bool(reproject_required),
    )
    capacity = live_planner_capacity(snapshot)
    if writer is not None and writer.max_cells >= capacity:
        writer.write_slot(**slot)
        return writer
    # 首次发布或跨分辨率扩容时，先填满新文件再原子替换。旧读者持有的映射不会被截短。
    path = Path(shm_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=path.parent) as tmp:
        replacement = LivePlannerShm(Path(tmp) / path.name, max_cells=capacity)
        try:
            replacement.write_slot(**slot)
            replacement.path.replace(path)
            replacement.path = path
        except Exception:
            replacement.close()
            raise
    if writer is not None:
        writer.close()
    return replacement


def _static_segment(snapshot, p, q, covariances, extra_radius):
    """沿单段含两端检查支撑、方向边、协方差余量与完整机体扫掠。"""
    from embodied_navigation.planning.reachability import node_clearance

    length = np.linalg.norm(q[:2] - p[:2])
    previous = previous_point = None
    for point in np.linspace(p, q, max(2, math.ceil(length / (snapshot.resolution_m * .4)) + 1)):
        xy = snapshot.cell_xy(*point[:2])
        nodes = snapshot.columns.get(xy, ())
        if not nodes:
            return "unobserved_support"
        node = min(nodes, key=lambda n: abs(n.xyz[2] - point[2]))
        node_id = (*xy, node.surface_id)
        if not node.traversable or not node.footprint.contains(point[:2]):
            return "insufficient_clearance"
        if any(node_clearance(snapshot, node, cov) <= extra_radius for cov in covariances):
            return "localization_margin"
        if abs(node.xyz[2] - point[2]) > max(.05, snapshot.profile.max_step_up_m):
            return "support_height_mismatch"
        if previous is not None:
            if previous != node_id and node_id not in snapshot.neighbors(previous):
                return "unsupported_transition"
            reason = snapshot.sweep_reason(previous_point, point, snapshot.nodes[previous], node)
            if reason:
                return reason
        previous, previous_point = node_id, point
    return None


def check_trajectory(snapshot, body_points, times_s, departure_ns, body_offset, speed, *,
                     pose_health=None, lever_xy=((0., 0.),), extra_radius=0.):
    """将控制轨迹及各段末端的停车包络投回实测支撑，按源时钟检查预测障碍。"""
    from embodied_navigation.planning.dynamic_clearance import (
        DynamicClearance, braking_distance, pose_health_reason, relative_point_covariance,
    )

    if departure_ns < snapshot.key.as_of_ns:
        return "planner_map_pose_mismatch"
    points = np.asarray(body_points, dtype=float) - (0., 0., body_offset)
    times = np.asarray(times_s, dtype=float)
    if (points.ndim != 2 or points.shape != (len(times), 3) or len(times) == 0
            or not np.isfinite(points).all() or not np.isfinite(times).all()
            or (np.diff(times) < 0).any()):
        return "invalid_trajectory"
    if len(points) == 1:
        points = np.repeat(points, 2, axis=0)
        times = np.repeat(times, 2)
    dynamic = DynamicClearance.from_slice(snapshot)
    profile = snapshot.profile
    covariances = ()
    stop = braking_distance(speed, .05, 2.)
    stop_s = .05 + speed / 2. if speed else 0.
    if pose_health is not None:
        for moment in (departure_ns, departure_ns + round((times[-1] + stop_s) * 1e9)):
            reason = pose_health_reason(pose_health, snapshot, moment)
            if reason:
                return reason
        try:
            covariances = tuple(relative_point_covariance(pose_health, (x, y, z))
                                for x, y in lever_xy for z in (-body_offset, profile.height_m - body_offset))
        except ValueError:
            return "unknown_pose_covariance"

    def check_segment(p, q, t0, t1):
        for covariance in covariances or (None,):
            swept = dynamic.sweep(p, q, departure_ns + round(t0 * 1e9), departure_ns + round(t1 * 1e9),
                                  radius_m=profile.radius_m, height_m=profile.height_m,
                                  covariance_W=covariance)
            if swept.status != 'reachable':
                return swept.reason
        if (
            snapshot.columns
            and snapshot.cell_xy(*p[:2]) in snapshot.columns
            and snapshot.cell_xy(*q[:2]) in snapshot.columns
        ):
            reason = _static_segment(snapshot, p, q, covariances, extra_radius)
            if reason != "unobserved_support" or not getattr(snapshot.voxels, "labels", None):
                return reason
        return _voxel_segment(snapshot.voxels, p, q, pitch=snapshot.voxels.voxel_m)

    for p, q, t0, t1 in zip(points, points[1:], times, times[1:]):
        reason = check_segment(p, q, t0, t1)
        if reason:
            return reason
        direction = q - p
        horizontal = np.linalg.norm(direction[:2])
        if stop and horizontal:
            reason = check_segment(q, q + direction * (stop / horizontal), t1, t1 + stop_s)
            if reason:
                return reason
    return None
