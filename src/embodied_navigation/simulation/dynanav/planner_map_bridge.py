"""在运行邮箱发布不可变地图切片，并为原生 SCAN 生成同源的局部三态块。"""
from __future__ import annotations

from collections.abc import Iterable, Mapping
from dataclasses import fields, is_dataclass, asdict, replace
import fcntl
import json
import math
import os
from pathlib import Path
import struct
from typing import Optional, Union

import numpy as np
from scipy.ndimage import distance_transform_edt, maximum_filter

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.planning.distance_fields import swept_volume_reason
from embodied_navigation.planning.dynamic_clearance import DynamicClearance
from embodied_navigation.planning.map_view import PlannerMapView, SnapshotKey, UnifiedMapView, snapshot_from_dict
from embodied_navigation.planning.scan_handoff import MapSliceCursor, map_token


_BLOCK_HEADER = struct.Struct("<4s64s4d3I")


def planner_generation(mailbox, key, *, previous=None, require_live=True, require_block=False):
    """按同一完整切片键检查共享内存与原生块，拒绝跳过的撤回世代及被替换的文件。"""
    from embodied_navigation.localization_mapping.verified_map.live_shm import LivePlannerShm

    path = Path(mailbox) / "live_planner_local.shm"
    block = path.with_name("scan_planner_voxels.bin")
    if not require_live and not previous and not path.exists() and not block.exists():
        return 0
    token = map_token(key)
    reader = LivePlannerShm(path, readonly=True)
    try:
        meta = reader.read_latest(metadata_only=True)
        if (not meta or meta["flags"] or meta["map_token"] != token
                or meta["pose_revision"] != key["pose_revision"] or meta["as_of_ns"] != key["as_of_ns"]):
            return None
        if previous is not None and not meta["last_reproject_generation"] <= previous <= meta["generation"]:
            return None
        if require_block or block.exists():
            with block.open("rb") as stream:
                header = stream.read(_BLOCK_HEADER.size)
                stat = os.fstat(stream.fileno())
            expected = _BLOCK_HEADER.pack(b"PLVX", token.encode(), *meta["origin_xyz"],
                                          meta["voxel_m"], *meta["shape"])
            if (header != expected or stat.st_size != _BLOCK_HEADER.size + 2 * math.prod(meta["shape"])
                    or not os.path.samestat(stat, block.stat())):
                return None
            if reader.read_latest(metadata_only=True) != meta:
                return None
        return meta["generation"]
    except (OSError, ValueError, OverflowError):
        return None
    finally:
        reader.close()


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


def _verify_frozen_geometry(previous, payload):
    """同一切片键只允许刷新定位状态、时限及会话退役记录。"""
    fixed = (previous.keys() | payload.keys()) - {"pose_health", "valid_until_ns", "retired_sessions"}
    if any(payload.get(k) != previous.get(k) for k in fixed):
        raise ValueError("planner_geometry_key_reused")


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

    def is_current(self, snapshot):
        """同键也可更换定位健康度，因此发令与发布前同时复查几何与回执来源。"""
        key, payload = self.cursor.read()
        return self.current is snapshot and key == asdict(snapshot.key) and payload is self._payload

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
            after = self.source.stat()
            if identity != (after.st_dev, after.st_ino, after.st_mtime_ns, after.st_size):
                raise ValueError("planner_map_source_changed")
            if packet.get("run_id", self.cursor.path.parent.parent.name) != self.cursor.path.parent.parent.name:
                raise ValueError("planner_source_run_mismatch")
        else:
            packet = self.source.latest()
            identity = None
        key = asdict(SnapshotKey.from_key(packet["key"] if isinstance(packet, Mapping) else packet.key))
        health = packet.get("pose_health") if isinstance(packet, Mapping) else getattr(packet, "pose_health", None)
        current_key = self.cursor.key()
        if current_key and not self.cursor.accepts(key):
            raise ValueError("stale_planner_map_source")
        self.publish(packet, pose_health=health)
        self._source_file = identity

    def publish(self, snapshot, *, pose_health=None, valid_until_ns=None):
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
        if valid_until_ns is not None:
            payload["valid_until_ns"] = valid_until_ns
        with self.cursor.path.with_suffix(".lock").open("a") as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            current_key, current_payload = self.cursor.read()
            if current_key == payload["key"]:
                _verify_frozen_geometry(current_payload, payload)
                payload.setdefault("valid_until_ns", current_payload.get("valid_until_ns"))
                if all(current_payload.get(k) == payload.get(k) for k in ("pose_health", "valid_until_ns")):
                    return self.refresh()
                payload = dict(current_payload, pose_health=payload.get("pose_health"),
                               valid_until_ns=payload.get("valid_until_ns"))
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
            if self.current is not None and key == asdict(self.current.key):
                _verify_frozen_geometry(self._payload, payload)
            snapshot = snapshot_from_dict(payload)
            self.current = self.view.update(snapshot)
            self.pose_health = getattr(snapshot, "pose_health", None)
            self._payload = payload
        return self.current


def _compute_voxel_arrays(snapshot, center_xyz):
    """计算局部 10×10×5 米原始三态体素与三维机身膨胀占据体素。"""
    step = snapshot.voxels.voxel_m
    origin = np.asarray(snapshot.grid_origin_W)
    extent = np.asarray((5., 5., 2.5))
    center = np.asarray(center_xyz, dtype=float)
    if center.shape != (3,) or not np.isfinite(center).all():
        raise ValueError("invalid_planner_center")
    low = np.floor((center - extent - origin) / step).astype(int)
    high = np.ceil((center + extent - origin) / step).astype(int)
    shape = tuple(map(int, high - low))
    if min(shape) < 1 or math.prod(shape) > 16_000_000:
        raise ValueError("planner_voxel_block_exceeds_budget")
    raw = np.asarray(snapshot.voxels.block(tuple(low), tuple(high)), dtype=np.int8)
    # 两个圆柱分别在原生端按航向偏置取样；单圆柱保守覆盖边界相交的所有体素。
    radius = snapshot.profile.radius_m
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
    header = _BLOCK_HEADER.pack(b'PLVX', map_token(asdict(snapshot.key)).encode(),
                                *(origin + low * step), step, *shape)
    with Path(path).open('wb') as stream:
        stream.write(header)
        stream.write(raw.tobytes(order='C'))
        stream.write(inflated.tobytes(order='C'))
    return raw, inflated, origin, low, step, shape


def _serialize_dynamic_tracks(snapshot):
    """以切片源时刻为基准，将世界系预测盒重采样到共享内存的五个固定时间点。"""
    now = snapshot.key.as_of_ns
    tracks = []
    for prediction in DynamicClearance.from_slice(snapshot).predictions:
        track = prediction.track
        expiry = track.valid_until_ns
        if expiry is not None and expiry < now:
            continue
        boxes = [prediction.box(now + dt) for dt in (
            0, 500_000_000, 1_000_000_000, 1_500_000_000, 2_000_000_000, 3_000_000_000,
        )]
        centers = [tuple((lo + hi) * .5) for lo, hi in boxes]
        # 槽内只有一组三轴半径，采用所有时刻的最大半径，并纳入定位不确定度。
        half_axes = np.maximum.reduce([(hi - lo) * .5 for lo, hi in boxes]) + prediction.pad
        tracks.append(dict(instance_id=track.instance_id, valid_until_ns=expiry,
                           pos_xyz=centers[0], vel_xyz=track.velocity_W,
                           half_axes=tuple(half_axes), forecast_xyz=centers[1:]))
    return tracks


def planner_layer_distances(inflated, step):
    """按高度独立计算有符号米制距离，未知格及窗口外均不给正净空。"""
    esdf = np.zeros_like(inflated, dtype=np.float32)
    for z in range(inflated.shape[2]):
        layer = inflated[:, :, z]
        for sign, mask in ((1, layer == 0), (-1, layer == 1)):
            if mask.any():
                # 四周补一圈边界，避免全空或全占层的距离由隐式单边虚拟原点决定。
                dist = distance_transform_edt(np.pad(mask, 1))[1:-1, 1:-1]
                esdf[:, :, z] += sign * dist * step
    return esdf


def live_planner_capacity(snapshot):
    """窗口跨过网格边界时每轴最多多占一格，同一分辨率始终复用映射。"""
    step = snapshot.voxels.voxel_m
    return max(600_000, math.prod(math.ceil(2 * extent / step) + 1 for extent in (5., 5., 2.5)))


def write_live_planner_shm(shm_path, snapshot, center_xyz, *, reproject_required: bool = False, writer=None,
                           voxel_arrays=None):
    """向双缓冲共享内存写入实时三态体素、逐层 2.5D ESDF 与动态轨迹，并返回可复用的写入器。"""
    from embodied_navigation.localization_mapping.verified_map.live_shm import LivePlannerShm

    raw, inflated, origin, low, step, _ = (voxel_arrays if voxel_arrays is not None
                                         else _compute_voxel_arrays(snapshot, center_xyz))
    tracks = _serialize_dynamic_tracks(snapshot)
    n_cells = int(raw.size)
    if (writer is None or writer.path != Path(shm_path) or writer.max_cells < n_cells
            or writer.max_tracks < len(tracks)):
        cells, capacity = max(600_000, n_cells + 65_536), max(64, len(tracks))
        if writer is not None:
            if writer.path == Path(shm_path):
                cells = max(cells, writer.max_cells)
                capacity = max(capacity, writer.max_tracks)
            writer.close()
        writer = LivePlannerShm(shm_path, max_cells=cells, max_tracks=capacity)
    try:
        writer.write_slot(
            pose_revision=snapshot.key.pose_revision,
            as_of_ns=snapshot.key.as_of_ns,
            map_token=map_token(asdict(snapshot.key)),
            origin_xyz=tuple(origin + low * step),
            voxel_m=step,
            raw=raw,
            inflated=inflated,
            esdf=planner_layer_distances(inflated, step),
            tracks=tracks,
            reproject_required=bool(reproject_required),
        )
    except Exception:
        writer.close()
        raise
    return writer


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
        braking_distance, pose_health_reason, relative_point_covariance,
    )

    if departure_ns < snapshot.key.as_of_ns:
        return "planner_map_pose_mismatch"
    if snapshot.valid_until_ns is not None and departure_ns > snapshot.valid_until_ns:
        return "stale_planner_slice"
    points = np.asarray(body_points, dtype=float) - (0., 0., body_offset)
    times = np.asarray(times_s, dtype=float)
    if (times.ndim != 1 or points.ndim != 2 or points.shape != (len(times), 3) or len(times) == 0
            or not np.isfinite(points).all() or not np.isfinite(times).all()
            or times[0] < 0 or (np.diff(times) < 0).any()
            or not math.isfinite(speed) or speed < 0):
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
        sparse_profile = profile
        if covariances:
            margin = 3. * math.sqrt(max(np.linalg.eigvalsh(c[:2, :2])[-1] for c in covariances))
            sparse_profile = replace(profile, radius_m=profile.radius_m + margin)
        return swept_volume_reason(snapshot.voxels, sparse_profile, p, q, sparse_treads=True)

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
