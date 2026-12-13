"""在固定地图前缀中读取几何，将扫描事实和已采纳锚位姿分别提交给地图所有者。"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from copy import copy
from dataclasses import dataclass
import hashlib
import inspect
import json
import math
from pathlib import Path
from typing import Any, Mapping, Optional, Protocol
from uuid import uuid4

import numpy as np

from ...common.geometry import transform_points
from ...common.runtime_io import atomic_write_json, atomic_write_text, load_json
from .map_store import _map_lock
from .surfaces import historical_plane_covariance, model_surfaces
from ..verified_map.track_geometry import live_tracks, track_box


def frontend_health_flags(health, key, frontend_epoch):
    """只允许同代、同一传感器时窗内有效的后端协方差激活静态先验。"""
    from ..verified_map.live_shm import HEALTH_COVARIANCE_VALID, HEALTH_DEGRADED_LIDAR, HEALTH_DEGRADED_VIO

    if health is None:
        return 0
    flags = 0
    # 关键帧 epoch 来自前端启动时间，独立于地图会话的 epoch。
    if (health.covariance_valid and health.epoch == frontend_epoch and health.pose_revision == key.pose_revision
            and health.available_ns <= key.as_of_ns
            and (health.valid_until_ns is None or key.as_of_ns <= health.valid_until_ns)):
        flags |= HEALTH_COVARIANCE_VALID
    if health.degradation_type == "degraded_lidar":
        flags |= HEALTH_DEGRADED_LIDAR
    if health.tracking_status_after_aid in ("degraded", "lost"):
        flags |= HEALTH_DEGRADED_VIO
    return flags


class SnapshotKey(Protocol):
    map_id: str
    session_id: str
    epoch: int
    end_offset: int
    as_of_ns: int
    pose_revision: int
    config_digest: str


class VerifiedSurfaceCluster(Protocol):
    surface_id: str
    physical_group_id: str
    anchor_id: str
    cell: tuple
    component_id: str
    center_W: tuple
    normal_W: tuple
    offset_W: float
    scatter_eigenvalues: tuple
    plane_cov: Optional[tuple]
    support_bounds_W: tuple
    local_polygon: tuple
    holes: tuple
    role: str
    map_role: str
    state: str
    semantic_p: tuple
    evidence_ids: tuple
    static_prior: float
    first_ns: int
    last_hit_ns: int
    contributions: tuple


class VerifiedMapSnapshot(Protocol):
    key: SnapshotKey
    frame_id: str
    clock_id: str
    grid_origin_W: tuple
    voxel_m: float
    objects: Any
    voxels: Any
    rays: Any
    dynamic_tracks: Any
    changed_bounds_W: tuple
    anchors: Mapping
    surfaces: Any
    coverage: Any


class UnifiedMapView(Protocol):
    def latest(self) -> VerifiedMapSnapshot: ...
    def slice(self, as_of_ns: int, pose_revision: int, *, end_offset: Optional[int] = None) -> VerifiedMapSnapshot: ...
    def changes(self, since: SnapshotKey, until: SnapshotKey): ...


@dataclass(frozen=True)
class FrameEvidenceBatch:
    map_id: str
    session_id: str
    batch_id: str
    capture_id: str
    observations: tuple
    local_support: tuple
    ray_blocks: tuple
    object_measurements: tuple = ()


@dataclass(frozen=True)
class PoseRevisionBatch:
    batch_id: str
    base_pose_revision: int
    pose_revision: int
    published_ns: int
    anchor_poses: Mapping
    source: str


class MapEvidenceSink(Protocol):
    def submit_frame(self, batch: FrameEvidenceBatch): ...
    def publish_poses(self, batch: PoseRevisionBatch): ...


def key_fields(key):
    return {name: getattr(key, name) for name in SnapshotKey.__annotations__}


def capture_anchor(key):
    return f"kf:{key[0]}:{key[1]}"


def as_matrix(matrix):
    return tuple(tuple(map(float, row)) for row in matrix)


@dataclass(frozen=True)
class BeamEvidence:
    """同一参考机体系下的完整有效命中，原始序号与各束可穿空的最远距离并列。"""

    points_B: np.ndarray
    origins_B: Optional[np.ndarray]
    time_offsets_ns: Optional[np.ndarray]
    clear_limits_m: np.ndarray
    sample_indices: np.ndarray
    range_sigma_m: float
    unobstructed: Optional[np.ndarray] = None


def _floor_local_polygon(xyz, center, normal):
    """在平面局部正交基上构造保守外接四边形边界（锚点局部坐标）。"""
    if len(xyz) < 3:
        return ()
    n = np.asarray(normal, dtype=float)
    n_norm = float(np.linalg.norm(n))
    if n_norm <= 1e-9:
        return ()
    n = n / n_norm
    ref = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    u = np.cross(n, ref)
    u = u / float(np.linalg.norm(u))
    v = np.cross(n, u)
    rel = xyz - center
    cu = rel @ u
    cv = rel @ v
    min_u, max_u = float(cu.min()), float(cu.max())
    min_v, max_v = float(cv.min()), float(cv.max())
    if (max_u - min_u) < 0.05 or (max_v - min_v) < 0.05:
        return ()
    corners = (
        center + min_u * u + min_v * v,
        center + max_u * u + min_v * v,
        center + max_u * u + max_v * v,
        center + min_u * u + max_v * v,
    )
    return tuple(tuple(float(val) for val in pt) for pt in corners)


def build_frame_batch(key, capture_id, anchor, stamp_ns, learned_ns, calib, beams,
                      T_world_anchor, surface_config, *, source_kind="lidar", T_anchor_capture=None, lifecycle=None,
                      max_ray_samples=None):
    prefix = f"{key.session_id}:{capture_id}"
    points = beams.points_B
    ids = tuple(f"{capture_id}:{int(i)}" for i in beams.sample_indices)
    def evidence(suffix):
        return dict(event_id=f"{prefix}:{suffix}", observation_id=capture_id, capture_id=capture_id,
                    anchor_id=anchor, observed_ns=stamp_ns, learned_ns=learned_ns,
                    source_kind=source_kind, calib_ref=calib, block_digest=None)

    # 老版去畸变关键帧只有端点，保持原点缺失。受邻束遮挡的长射线只贡献命中。
    origins = beams.origins_B
    ranges = np.zeros(len(points)) if origins is None else np.linalg.norm(points - origins, axis=1)
    if max_ray_samples is not None and max_ray_samples > 0 and len(points) > int(max_ray_samples):
        ray_indices = np.linspace(0, len(points) - 1, int(max_ray_samples), dtype=int)
    else:
        ray_indices = range(len(points))
    rays = []
    for index in ray_indices:
        idx_i = int(index)
        sample = ids[idx_i]
        endpoint = points[idx_i]
        limit = float(beams.clear_limits_m[idx_i])
        origin = None
        sigma = beams.range_sigma_m
        if (origins is not None and limit > 0. and beams.unobstructed is not None
                and beams.unobstructed[idx_i] and lifecycle is not None):
            # 核心以固定余量加倍数标准差限制穿空，单束不确定度包络也覆盖姿态与体素误差。
            margin = ranges[idx_i] - limit
            if lifecycle.range_guard_m >= margin:
                origin = tuple(origins[idx_i])
            elif lifecycle.range_sigma_factor > 0.:
                sigma = max(sigma, (margin - lifecycle.range_guard_m) / lifecycle.range_sigma_factor)
                origin = tuple(origins[idx_i])
        rays.append(dict(sample_id=sample, origin_K=origin, endpoint_K=tuple(endpoint), return_kind="hit",
                         time_offset_ns=0 if beams.time_offsets_ns is None else int(beams.time_offsets_ns[idx_i]),
                         range_sigma_m=sigma))
    capture_origins = origins
    if origins is not None and T_anchor_capture is not None:
        # 对外区分扫描参考机体系与持久关键帧局部系，原始覆盖保持可追溯。
        capture_origins = (origins - T_anchor_capture[:3, 3]) @ T_anchor_capture[:3, :3]
    idx_list = list(ray_indices) if not isinstance(ray_indices, range) else None
    media_unobstructed = (None if beams.unobstructed is None else
                          (beams.unobstructed[idx_list].tolist() if idx_list is not None else beams.unobstructed.tolist()))
    media_origins_B = (None if capture_origins is None else
                       (capture_origins[idx_list].tolist() if idx_list is not None else capture_origins.tolist()))
    media_origins_K = (None if origins is None else
                       (origins[idx_list].tolist() if idx_list is not None else origins.tolist()))
    media_limits = (beams.clear_limits_m[idx_list].tolist() if idx_list is not None else beams.clear_limits_m.tolist())
    media = dict(point_timing_known=beams.time_offsets_ns is not None,
                 sensor_range_sigma_m=beams.range_sigma_m,
                 unobstructed=media_unobstructed,
                 origins_B=media_origins_B,
                 origins_K=media_origins_K,
                 protected_clear_until_m=media_limits, source_kind=source_kind)
    observations = (dict(observation_id=capture_id, ts_ns=stamp_ns, submap_id=anchor,
                         T_submap_obs=as_matrix(np.eye(4) if T_anchor_capture is None else T_anchor_capture), calib_ref=calib,
                         media_refs=media, action_epoch=key.epoch),)
    supports = []
    model = model_surfaces(points, source_keys=range(len(points)), config=surface_config)
    for index, patch in enumerate(model.patches):
        # 法向朝向观测者；同平面跨格共享组，薄墙正反面沿不同朝向登记。
        normal = patch.normal.copy()
        if origins is not None:
            observer = np.mean(origins[list(patch.source_keys)], axis=0)
        else:
            observer = np.zeros(3) if T_anchor_capture is None else np.asarray(T_anchor_capture)[:3, 3]
        if normal @ (patch.centroid - observer) > 0:
            normal *= -1
        world_normal = T_world_anchor[:3, :3] @ normal
        world_center = transform_points(T_world_anchor, patch.centroid[None])[0]
        world_observer = transform_points(T_world_anchor, np.asarray(observer, dtype=float)[None])[0]
        if world_normal[2] >= 0.85 and (world_center[2] - world_observer[2]) <= -0.10:
            role = "floor"
        elif abs(world_normal[2]) <= 0.35:
            role = "wall"
        else:
            role = "other"
        xyz = patch.points
        local_polygon = _floor_local_polygon(xyz, patch.centroid, normal) if role == "floor" else ()
        components = np.rint(np.r_[world_normal / 0.1, world_normal @ world_center / 0.25]).astype(int)
        group = "plane:" + ",".join(map(str, components))
        ref = evidence(f"patch:{index}")
        second = xyz.T @ xyz
        moment = (*second[np.triu_indices(3)], *xyz.sum(axis=0), float(len(xyz)))
        members = tuple((ids[i], tuple(points[i]), 1.) for i in patch.source_keys)
        ctr = dict(contribution_id=ref["event_id"], anchor_id=anchor,
                   local_cell=tuple(map(int, np.floor(patch.centroid / surface_config.cell_m))),
                   component_id="lidar_plane", moment10=moment, point_count=len(xyz), normal_K=tuple(normal),
                   bounds_K=(tuple(xyz.min(axis=0)), tuple(xyz.max(axis=0))),
                   member_block=ref["event_id"] + ":members", evidence=ref)
        supports.append(dict(evidence=ref, contribution=ctr, members=members,
                             physical_group_id=group, role=role, local_polygon=local_polygon))
    return FrameEvidenceBatch(key.map_id, key.session_id, prefix, capture_id, observations, tuple(supports),
                              (dict(evidence=evidence("rays"), rays=tuple(rays)),))


class MapCoreBridge:
    """读者只持有整帧固定的切片，写者依赖核心收据完成跨版本交接。"""

    def __init__(self, view: UnifiedMapView, sink: MapEvidenceSink, *, layout_for_snapshot=None,
                 evidence_view=None, reference_snapshot=None):
        self.view = view
        self.evidence_view = view if evidence_view is None else evidence_view
        self.reference_snapshot = reference_snapshot
        self._trajectory_prefix = ""
        self.sink = sink
        self.layout_for_snapshot = layout_for_snapshot
        self.lifecycle = getattr(getattr(self.evidence_view, "settings", None), "lifecycle", None)
        self._plane_cache = OrderedDict()

    @classmethod
    def with_available_layout(cls, view, sink, **kwargs):
        """组装运行时可用的房间星座供给；独立部署仍可直接使用地图几何。"""
        try:
            from ..semantic_mapping.layout import layout
        except ModuleNotFoundError as error:
            if error.name != "embodied_navigation.localization_mapping.semantic_mapping.layout":
                raise
            layout = None
        return cls(view, sink, layout_for_snapshot=layout, **kwargs)

    def for_prior_session(self):
        """保留先验的完整只读前缀；共享写核时给新轨迹分配独立锚及采集身份。"""
        branch = copy(self)
        if branch.reference_snapshot is None:
            branch.reference_snapshot = self.view.latest()
        if self.evidence_view is self.view and not branch._trajectory_prefix:
            branch._trajectory_prefix = f"trajectory:{uuid4().hex}:"
        return branch

    def local_id(self, identity):
        return self._trajectory_prefix + identity

    def reference(self):
        return self.view.latest() if self.reference_snapshot is None else self.reference_snapshot

    def freeze(self, available_ns):
        if self.reference_snapshot is None:
            return self.freeze_evidence(available_ns)
        key = self.reference_snapshot.key
        if key.as_of_ns <= available_ns:
            return self.reference_snapshot
        return self.view.slice(available_ns, key.pose_revision, end_offset=key.end_offset)

    def freeze_evidence(self, available_ns):
        current = self.evidence_view.latest()
        if current.key.as_of_ns <= available_ns:
            return current
        return self.evidence_view.slice(available_ns, current.key.pose_revision, end_offset=current.key.end_offset)

    def submit(self, batch):
        return self.sink.submit_frame(batch)

    def flush(self):
        """等待下游地图核心完成异步落盘。"""
        flush_fn = getattr(self.sink, "flush", None)
        if callable(flush_fn):
            flush_fn()
        view_flush = getattr(self.view, "flush", None)
        if self.view is not self.sink and callable(view_flush):
            view_flush()

    def close(self):
        """刷盘并关闭下游地图核心。"""
        close_fn = getattr(self.sink, "close", None)
        try:
            if callable(close_fn):
                close_fn()
        finally:
            view_close = getattr(self.view, "close", None)
            if self.view is not self.sink and callable(view_close):
                view_close()

    def publish(self, poses, stamp_ns, stage, *, parent=None):
        """只修订发生变化的锚；核心负责过期父版本检查与持久化。"""
        current = self.evidence_view.latest() if parent is None else parent
        matrices = {key: as_matrix(pose) for key, pose in poses.items()
                    if key not in current.anchors or not np.array_equal(current.anchors[key], pose)}
        if not matrices:
            return None
        base = current.key.pose_revision
        digest = hashlib.sha256(json.dumps(matrices, sort_keys=True).encode()).hexdigest()
        batch = PoseRevisionBatch(f"{stage}:{base}:{digest}", base, base + 1, stamp_ns, matrices, stage)
        return self.sink.publish_poses(batch)

    def constellations(self, snapshot):
        if self.layout_for_snapshot is None:
            return ()
        layout = self.layout_for_snapshot(snapshot)
        if key_fields(layout.snapshot_key) != key_fields(snapshot.key):
            raise ValueError("constellation snapshot mismatch")
        return tuple(layout.anchor_constellation(room.room_id) for room in layout.rooms)

    def _plane_covariance(self, surface, snapshot, sigma):
        """磁盘和共享内存共用有界缓存，只有原面片及全部来源锚均未改变才可复用。"""
        sources = {part.anchor_id for part in surface.contributions}
        if len(sources) < 2:
            return None
        poses = {key: tuple(map(tuple, snapshot.anchors[key])) for key in sources}
        cached = self._plane_cache.get(surface.surface_id)
        if cached and cached[0] is surface and cached[1] == poses and cached[2] == sigma:
            self._plane_cache.move_to_end(surface.surface_id)
            return cached[3]
        cov = historical_plane_covariance(surface, snapshot, sigma)
        self._plane_cache[surface.surface_id] = (surface, poses, sigma, cov)
        self._plane_cache.move_to_end(surface.surface_id)
        if len(self._plane_cache) > 4096:
            self._plane_cache.popitem(last=False)
        return cov

    def export_frontend(self, directory, T_world_odom, *, source_epoch=None, range_sigma_m=0.03,
                        snapshot=None, located=True):
        """一次替换整份前端快照，包含空快照以立即撤回已失效支撑。"""
        snapshot = self.reference() if snapshot is None else snapshot
        surfaces = []
        for surface in (snapshot.surfaces if located else ()):
            if surface.state != "verified":
                continue
            row = {key: getattr(surface, key) for key in (
                "surface_id", "physical_group_id", "anchor_id", "center_W", "normal_W", "offset_W",
                "plane_cov", "support_bounds_W", "state", "map_role", "last_hit_ns", "local_polygon", "holes")}
            if row["plane_cov"] is None:
                cov = self._plane_covariance(surface, snapshot, range_sigma_m)
                if cov is not None:
                    row["plane_cov"] = cov.ravel().tolist()
                    row["plane_cov_source"] = "conditional_on_snapshot_anchors"
            row["static_prior"] = surface.static_prior
            row["capture_ids"] = sorted({part.evidence.capture_id for part in surface.contributions})
            row["T_world_anchor"] = snapshot.anchors[surface.anchor_id]
            surfaces.append(row)
        data = dict(key=key_fields(snapshot.key), T_world_odom=as_matrix(T_world_odom), surfaces=surfaces,
                    source_epoch=snapshot.key.epoch if source_epoch is None else source_epoch,
                    coverage_complete=located and sufficient_snapshot_coverage(snapshot))
        atomic_write_text(directory / "verified_surfaces.json", json.dumps(data, allow_nan=False))

    def export_frontend_shm(
        self,
        shm_path,
        T_world_odom,
        *,
        center_xyz=(0.0, 0.0, 0.0),
        radius_m=25.0,
        health_flags=0,
        range_sigma_m=0.03,
        writer=None,
        snapshot=None,
        as_of_ns_override=None,
        extra_dynamic_boxes=(),
    ):
        """按世界系窗口与物理组分配面片预算，动态剔除盒独立扩容。"""
        from ..verified_map.live_shm import HEALTH_TRANSFORM_INVALID, LiveFrontendFeaturesShm
        from ..verified_map.spatial_index import transform_bounds

        snapshot = self.reference() if snapshot is None else snapshot
        if writer is not None and Path(shm_path) != writer.path:
            raise ValueError("frontend writer path mismatch")
        if writer is None:
            writer = LiveFrontendFeaturesShm(shm_path)
        located = not health_flags & HEALTH_TRANSFORM_INVALID
        center = np.asarray(center_xyz, dtype=float)
        groups = defaultdict(list)
        for surface in (snapshot.surfaces if located else ()):
            if surface.state != "verified":
                continue
            distance = float(np.linalg.norm(center - surface.center_W))
            if distance <= radius_m:
                groups[surface.physical_group_id].append((distance, surface))
        # 同一物理大平面不得在有限容量下挤掉其他方向的全部约束，并优先保留高静态先验面片。
        ranked = [(surface.static_prior <= 0.5, rank, distance, surface)
                  for group in groups.values()
                  for rank, (distance, surface) in enumerate(sorted(group, key=lambda item: item[0]))]
        surfaces = []
        for _, _, _, surface in sorted(ranked, key=lambda item: item[:3]):
            if len(surfaces) >= writer.max_surfaces:
                break
            cov = surface.plane_cov
            if cov is None:
                cov = self._plane_covariance(surface, snapshot, range_sigma_m)
            # ABI 没有“协方差未知”标志，不能用全零矩阵伪造无限精度的面。
            if cov is None:
                continue
            surfaces.append({
                "physical_group_id": surface.physical_group_id,
                "anchor_id": surface.anchor_id,
                "center_W": surface.center_W,
                "normal_W": surface.normal_W,
                "support_bounds_W": surface.support_bounds_W,
                "offset_W": float(surface.offset_W),
                "static_prior": float(surface.static_prior),
                "plane_cov": cov,
                "capture_watermark": len({part.evidence.capture_id for part in surface.contributions}),
            })
        dynamic_boxes = []
        now = snapshot.key.as_of_ns if as_of_ns_override is None else int(as_of_ns_override)
        for track in (snapshot.dynamic_tracks if located else ()):
            until = track.valid_until_ns
            if (max(track.available_ns, track.measured_ns) > now or track.state == "evicted"
                    or (until is not None and 0 <= until < now)):
                continue
            anchor = snapshot.anchors.get(track.anchor_id) if snapshot.anchors else np.eye(4)
            if anchor is None:
                # 缺少宿主时保留原始槽作追溯，同时立即失效，禁止拿局部坐标参与配准。
                if not now:
                    continue
                lo, hi = track.local_box
                until = now - 1
            else:
                from ..verified_map.track_geometry import track_knots

                knots = track_knots(track, anchor)
                lo, hi = track_box(knots, track.velocity_W, now)
            dynamic_boxes.append(dict(bounds_min=lo, bounds_max=hi, vel_xyz=track.velocity_W,
                                      valid_until_ns=-1 if until is None else int(until)))
        if located and extra_dynamic_boxes:
            for item in extra_dynamic_boxes:
                lo = np.asarray(item["bounds_min"], dtype=np.float64)
                hi = np.asarray(item["bounds_max"], dtype=np.float64)
                if lo.shape != (3,) or hi.shape != (3,) or not (np.all(np.isfinite(lo)) and np.all(np.isfinite(hi))):
                    continue
                if np.any(lo > hi):
                    continue
                vel = np.asarray(item.get("vel_xyz", (0.0, 0.0, 0.0)), dtype=np.float64)
                until_val = int(item.get("valid_until_ns", -1))
                dynamic_boxes.append(dict(bounds_min=lo, bounds_max=hi, vel_xyz=vel, valid_until_ns=until_val))
        if len(dynamic_boxes) > writer.max_dynamic_boxes:
            writer.close()
            writer = LiveFrontendFeaturesShm(shm_path, max_surfaces=writer.max_surfaces,
                                             max_anchors=writer.max_anchors, max_dynamic_boxes=len(dynamic_boxes))
        try:
            writer.write_slot(
                pose_revision=snapshot.key.pose_revision, as_of_ns=now, T_world_odom=T_world_odom,
                center_xyz=center_xyz, radius_m=radius_m, health_flags=health_flags,
                surfaces=surfaces, dynamic_boxes=dynamic_boxes,
            )
        except Exception:
            writer.close()
            raise
        return writer


def sufficient_snapshot_coverage(snapshot):
    """覆盖不足或核心截断时，不把尚未搜索的结构计作物理退化。"""
    incomplete = {"unlocated_anchor", "missing_split_members", "truncated"}
    return not incomplete.intersection(snapshot.coverage.missing_reasons)

def open_runtime_map_bridge(args, core_type):
    """重定位在持久只读先验上查询；原始证据写进与当前采集目录绑定的独立地图会话。"""
    settings = dict(frame_id=args.world_frame, clock_id="sensor")
    extra = {}
    try:
        params = inspect.signature(core_type).parameters
    except (TypeError, ValueError):
        params = {}
    if "storage_mode" in params:
        extra["storage_mode"] = "async_pack"
    if "config" in params:
        from ..verified_map.lifecycle import LifecycleConfig

        # 运行期关键帧节拍约 0.75 Hz，放宽为 2 次几何一致命中即可晋升 verified 供规划切片消费。
        extra["config"] = LifecycleConfig(verify_hits=2, verify_span_ns=300_000_000, verify_odds=1.6)
        # 旧会话按原冻结阈值恢复，不以当前晋升配置重写历史证据。
        manifest = args.verified_map_dir / "manifest.json"
        if manifest.is_file():
            frozen = load_json(manifest)["identity"]["settings"]["lifecycle"]
            extra["config"] = LifecycleConfig(**frozen)
    source = core_type(args.map_id, args.session_id, storage_dir=args.verified_map_dir, **settings, **extra)
    if args.prior_map is None:
        return MapCoreBridge.with_available_layout(source, source)
    try:
        return _open_trajectory(args, core_type, source, settings, extra)
    except Exception:
        if hasattr(source, "close"):
            source.close()
        raise


def _open_trajectory(args, core_type, source, settings, extra):
    """先验和新轨迹使用各自的会话标识。"""
    directory = args.spool / "verified_trajectory"
    if directory.resolve() == args.verified_map_dir.resolve():
        raise ValueError("当前轨迹与先验地图的持久目录重合")
    directory.mkdir(parents=True, exist_ok=True)
    with _map_lock(directory, exclusive=True):
        binding = directory / "reference.json"
        reference = source.latest()
        if binding.is_file():
            record = load_json(binding)
            key = record["reference"]
            reference = source.slice(key["as_of_ns"], key["pose_revision"], end_offset=key["end_offset"])
            if key_fields(reference.key) != key:
                raise ValueError("已冻结的先验地图前缀无法恢复")
        else:
            record = dict(reference=key_fields(reference.key), session_id=f"trajectory:{uuid4().hex}")
            atomic_write_json(binding, record)
    current = core_type(args.map_id, record["session_id"], storage_dir=directory, **settings, **extra)
    return MapCoreBridge.with_available_layout(source, current, evidence_view=current, reference_snapshot=reference)
