"""中端局部时空地图存储、热/温/冷帧缓存与帧边界双缓冲通道。"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import replace
from pathlib import Path
import threading
import time

import numpy as np

from embodied_navigation.common.geometry.rigid import as_transform
from embodied_navigation.common.runtime_io import load_json

from ..backend.keyframes import read_ascii_pcd
from .optical_paths import optical_hits
from .types import (
    DegeneracyStatus,
    DynamicTrackSnapshot,
    FrontendHotPatch,
    RawRayFrame,
    ReanchorProposal,
    SubmapPose,
    SurfaceElement,
    VisualPatchRef,
)


_DESKEWED_RAY = np.dtype([
    ("point", "<f4", 3), ("origin", "<f4", 3), ("offset", "<i8"), ("index", "<u8"),
])


def _snapshot_records(path: Path, count: int, dtype: np.dtype) -> np.ndarray:
    """按声明的字节数接收完整记录，拒绝残缺文件和尾部多余字节。"""
    try:
        payload = path.read_bytes()
    except FileNotFoundError as error:
        raise ValueError(f"快照缺少声明的文件 {path}") from error
    if len(payload) != count * dtype.itemsize:
        raise ValueError(f"{path} 长度与声明的 {count} 条记录不符")
    return np.frombuffer(payload, dtype=dtype)


def _snapshot_geometry(path: Path, meta: dict) -> dict:
    """按采样来源选择一套完整几何，禁止混用质心位姿、束时或索引。"""
    count = meta.get("ray_count", 0)
    if type(count) is not int or count < 0:
        raise ValueError("ray_count 必须为非负整数")
    if not count:
        points = read_ascii_pcd(path / "points_lidar.pcd")
        if meta.get("point_count", len(points)) != len(points):
            raise ValueError("质心点数与快照声明不符")
        offsets = None
        if meta.get("has_time_offsets"):
            offsets = _snapshot_records(path / "point_time_offsets_ns.bin", len(points), np.dtype("<i4"))
        return dict(
            T_odom_body=as_transform(meta["T_odom_body"], "T_odom_body"),
            points_lidar=points, ray_origins_lidar=np.zeros(3, dtype=np.float32),
            point_time_offsets_ns=offsets, ray_source="snapshot_centroids",
        )

    source_count = meta.get("ray_source_count")
    if type(source_count) is not int:
        raise ValueError("ray_source_count 必须为整数")
    if "image_stamp_ns" not in meta or "exposure_stamp_ns" not in meta:
        raise ValueError("射线快照缺少图像与曝光时间字段")
    image, exposure = meta["image_stamp_ns"], meta["exposure_stamp_ns"]
    if not ((image is None and exposure is None) or (type(image) is int and type(exposure) is int)):
        raise ValueError("图像与曝光时间必须同为整数或同为空")
    rays = _snapshot_records(path / "deskewed_rays.bin", count, _DESKEWED_RAY)
    if not np.isfinite(rays["point"]).all() or not np.isfinite(rays["origin"]).all():
        raise ValueError("射线原点与回波坐标必须有限")
    if np.any(rays["offset"] > 0):
        raise ValueError("射线采样时间不能晚于快照参考时刻")
    return dict(
        T_odom_body=as_transform(meta.get("T_odom_body_lio"), "T_odom_body_lio"),
        points_lidar=rays["point"], ray_origins_lidar=rays["origin"],
        point_time_offsets_ns=rays["offset"], source_indices=rays["index"],
        source_count=source_count, ray_source="deskewed",
        image_stamp_ns=image, exposure_stamp_ns=exposure,
    )


class FrameCache:
    """受字节上限约束的温层 LRU 帧缓存，固定保存不可变局部坐标数组。"""

    def __init__(self, limit_bytes: int) -> None:
        if limit_bytes <= 0:
            raise ValueError("limit_bytes 必须为正整数")
        self.limit_bytes = int(limit_bytes)
        self._items: OrderedDict[int, np.ndarray] = OrderedDict()
        self._current_bytes = 0
        self._pinned: set[int] = set()
        self._ever_loaded: set[int] = set()
        self.loads = 0
        self.reloads = 0
        self.evictions = 0
        self.peak_bytes = 0

    @property
    def current_bytes(self) -> int:
        """返回帧缓存当前记账的总字节数。"""
        return self._current_bytes

    def set_pinned(self, frame_ids: Iterable[int]) -> None:
        """设置当前活跃滑窗内禁止逐出的关键帧集合。"""
        self._pinned = {int(fid) for fid in frame_ids}

    def put(self, frame_id: int, local_points: np.ndarray) -> np.ndarray:
        """写入只读局部点云数组，超预算时按 LRU 淘汰非固定帧。"""
        arr = np.array(local_points, dtype=np.float32, copy=True)
        arr.setflags(write=False)
        if arr.nbytes > self.limit_bytes:
            raise ValueError(f"单帧字节数 {arr.nbytes} 超过缓存上限 {self.limit_bytes}")
        return self._put_readonly(int(frame_id), arr)

    def put_frame(self, frame: RawRayFrame) -> None:
        """复用原始帧已冻结的点云。超大帧留在原始层，淘汰同编号的过时副本。"""
        if frame.points_lidar.nbytes <= self.limit_bytes:
            self._put_readonly(frame.frame_id, frame.points_lidar)
        elif frame.frame_id in self._items:
            self._current_bytes -= self._items.pop(frame.frame_id).nbytes
            self.evictions += 1

    def _put_readonly(self, fid: int, arr: np.ndarray) -> np.ndarray:
        old = self._items.get(fid)
        growth = arr.nbytes - (old.nbytes if old is not None else 0)
        excess = self._current_bytes + growth - self.limit_bytes
        if excess > 0:
            self._evict_for(excess, fid)
        self._items[fid] = arr
        self._current_bytes += growth
        if old is not None:
            self._items.move_to_end(fid)
        else:
            self.loads += 1
            if fid in self._ever_loaded:
                self.reloads += 1
            self._ever_loaded.add(fid)
        self.peak_bytes = max(self.peak_bytes, self._current_bytes)
        return arr

    def get(
        self,
        frame_id: int,
        cold_fetch: Callable[[int], np.ndarray] | None = None,
    ) -> np.ndarray | None:
        """命中温缓存直接返回，否则在提供 cold_fetch 时回源激活。"""
        fid = int(frame_id)
        if fid in self._items:
            self._items.move_to_end(fid)
            return self._items[fid]
        if cold_fetch is None:
            return None
        return self.put(fid, cold_fetch(fid))

    def _evict_for(self, excess: int, replacing: int) -> None:
        # 先确认滑窗以外确实能腾出空间，失败时保留原帧和完整的淘汰顺序。
        victims = []
        for fid, points in self._items.items():
            if fid == replacing or fid in self._pinned:
                continue
            victims.append(fid)
            excess -= points.nbytes
            if excess <= 0:
                break
        else:
            raise RuntimeError("固定帧占用过多，无法腾出空间")
        for fid in victims:
            self._current_bytes -= self._items.pop(fid).nbytes
        self.evictions += len(victims)


def _merge_hot_patches(old: FrontendHotPatch, new: FrontendHotPatch) -> FrontendHotPatch:
    """合并同一子图尚未消费的增量，位姿序号与瞬时重锚提议只取最新帧。"""
    if not (new.updated_surfaces or new.retired_surface_ids or new.invalidated_visual_ids):
        return replace(old, pose_seq=new.pose_seq, reanchor_proposal=new.reanchor_proposal)
    updated = {s.surface_id: s for s in old.updated_surfaces}
    retired = set(old.retired_surface_ids)
    invalidated = set(old.invalidated_visual_ids)
    for surface in new.updated_surfaces:
        updated[surface.surface_id] = surface
        retired.discard(surface.surface_id)
        invalidated.difference_update(surface.visual_point_ids)
    for sid in new.retired_surface_ids:
        updated.pop(sid, None)
        retired.add(sid)
    invalidated.update(new.invalidated_visual_ids)
    return replace(
        new,
        updated_surfaces=tuple(updated[sid] for sid in sorted(updated)),
        retired_surface_ids=tuple(sorted(retired)),
        invalidated_visual_ids=tuple(sorted(invalidated)),
    )


class HotMapDoubleBuffer:
    """按子图合并未消费的增量，前端在帧边界按首次发布顺序取走。"""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._pending: OrderedDict[str, FrontendHotPatch] = OrderedDict()
        self.published_count = 0
        self.consumed_count = 0
        self.last_swap_ns = 0

    def publish(self, patch: FrontendHotPatch) -> None:
        """锁外合并增量，期间若前端已取走旧包则仅发布本次变化。"""
        key = patch.target_submap_id
        while True:
            with self._lock:
                old = self._pending.get(key)
                if old is None:
                    self._pending[key] = patch
                    self.published_count += 1
                    return
            merged = _merge_hot_patches(old, patch)
            with self._lock:
                if self._pending.get(key) is old:
                    self._pending[key] = merged
                    self.published_count += 1
                    return

    def consume(self) -> FrontendHotPatch | None:
        """前端在帧边界以 O(1) 指针交换取走待应用补丁。"""
        with self._lock:
            if not self._pending:
                return None
            _, patch = self._pending.popitem(last=False)
            self.consumed_count += 1
            self.last_swap_ns = time.monotonic_ns()
            return patch

    def cancel_invalidation(self, submap_id: str, visual_id: int) -> None:
        """跨子图重新挂接时，撤回旧子图中前端尚未取走的失效通知。"""
        with self._lock:
            old = self._pending.get(submap_id)
            if old is not None and visual_id in old.invalidated_visual_ids:
                self._pending[submap_id] = replace(
                    old, invalidated_visual_ids=tuple(v for v in old.invalidated_visual_ids if v != visual_id),
                )


class MidtermSpatialMap:
    """中端局部时空地图存储底座：局部坐标 + 时间戳 + 子图 pose_seq + 双缓冲。

    空间哈希 `_cells` 仅作地址索引，不承担物理身份；
    底层实时环零 Agent/LLM 依赖，仅预留只读状态快照与可选语义先验字段。
    """

    def __init__(
        self,
        voxel_size: float = 0.5,
        cache_limit_bytes: int = 32 * 1024 * 1024,
    ) -> None:
        if voxel_size <= 0.0 or not np.isfinite(voxel_size):
            raise ValueError("voxel_size 必须为有限正数")
        self.voxel_size = float(voxel_size)
        self.frame_cache = FrameCache(cache_limit_bytes)
        self.hot_buffer = HotMapDoubleBuffer()

        self._submaps: dict[str, SubmapPose] = {}
        self._frames: dict[int, RawRayFrame] = {}
        self._surfaces: dict[int, SurfaceElement] = {}
        self._visuals: dict[int, VisualPatchRef] = {}
        self._cells: dict[tuple[int, int, int], set[int]] = defaultdict(set)
        self._surface_cells: dict[int, tuple[int, int, int]] = {}
        self._optical_ids: set[int] = set()

        # 待推送给前端热层的增量缓冲区。
        self._dirty_updated_surfaces: set[int] = set()
        self._dirty_retired_surfaces: set[int] = set()
        self._dirty_invalidated_visuals: set[int] = set()

        # 预留给 Wave 3B 规划/Agent 异步消费的只读快照槽位。
        self._obs_lock = threading.Lock()
        self._degeneracy_status: DegeneracyStatus | None = None
        self._dynamic_tracks: tuple[DynamicTrackSnapshot, ...] = ()

    def cell_key(self, xyz: np.ndarray) -> tuple[int, int, int]:
        """根据体素尺寸计算三维整数哈希寻址键。"""
        scaled = np.floor(np.asarray(xyz, dtype=np.float64) / self.voxel_size).astype(np.int64)
        return (int(scaled[0]), int(scaled[1]), int(scaled[2]))

    def cell_bounds(self, key: tuple[int, int, int]) -> tuple[np.ndarray, np.ndarray]:
        """返回指定体素单元的世界/子图局部包围盒 [lo, hi]。"""
        lo = np.asarray(key, dtype=np.float64) * self.voxel_size
        return lo, lo + self.voxel_size

    def register_submap(self, submap_id: str, T_world_submap: np.ndarray | None = None) -> SubmapPose:
        """注册子图并初始化其全局位姿与 pose_seq=0。"""
        if submap_id in self._submaps:
            return self._submaps[submap_id]
        pose = np.eye(4, dtype=np.float64) if T_world_submap is None else T_world_submap
        entry = SubmapPose(submap_id=submap_id, T_world_submap=pose, pose_seq=0)
        self._submaps[submap_id] = entry
        return entry

    def get_submap_pose(self, submap_id: str) -> SubmapPose:
        """查询子图位姿与当前 pose_seq。"""
        if submap_id not in self._submaps:
            raise KeyError(f"未注册的子图: {submap_id}")
        return self._submaps[submap_id]

    def update_submap_pose(self, submap_id: str, T_world_submap: np.ndarray) -> SubmapPose:
        """仅更新子图全局位姿并递增 pose_seq，不改写任何局部坐标点或面元。"""
        entry = self.get_submap_pose(submap_id)
        pose = np.array(T_world_submap, dtype=np.float64, copy=True)
        if pose.shape != (4, 4):
            raise ValueError(f"T_world_submap 形状必须为 (4, 4)，实际为 {pose.shape}")
        entry.T_world_submap = pose
        entry.pose_seq += 1
        return entry

    def ingest_raw_frame(self, frame: RawRayFrame) -> RawRayFrame:
        """接收不可变原始关键帧并写入温缓存。"""
        self.frame_cache.put_frame(frame)
        if frame.submap_id not in self._submaps:
            self.register_submap(frame.submap_id)
        self._frames[frame.frame_id] = frame
        return frame

    def ingest_snapshot_bridge_dir(self, kf_dir: Path, submap_id: str = "default") -> RawRayFrame:
        """优先读取激光首发射线，旧快照仅提供质心和当时记录的位姿。"""
        kf_path = Path(kf_dir)
        meta = load_json(kf_path / "metadata.json")
        inv_expo = meta.get("inv_expo_time") if meta.get("has_visual_exposure") is True else None
        exposure_a = 1.0
        if inv_expo is not None and np.isfinite(float(inv_expo)) and float(inv_expo) > 0.0:
            exposure_a = 1.0 / float(inv_expo)
        min_eig = meta.get("degeneracy_min_eigen")
        deg_min = float(min_eig) if (min_eig is not None and float(min_eig) >= 0.0) else None
        axis_raw = meta.get("degeneracy_axis_body")
        deg_axis = (
            (float(axis_raw[0]), float(axis_raw[1]), float(axis_raw[2]))
            if isinstance(axis_raw, list) and len(axis_raw) == 3
            else None
        )
        frame = RawRayFrame(
            frame_id=int(meta["sequence"]),
            stamp_ns=int(meta["stamp_ns"]),
            submap_id=submap_id,
            T_body_lidar=as_transform(meta["T_body_lidar"], "T_body_lidar"),
            exposure_a=exposure_a,
            degeneracy_min_eigen=deg_min,
            degeneracy_axis_body=deg_axis,
            **_snapshot_geometry(kf_path, meta),
        )
        return self.ingest_raw_frame(frame)

    def get_frame(self, frame_id: int) -> RawRayFrame | None:
        """按帧标识查找缓存记录，未命中时返回空值。"""
        return self._frames.get(int(frame_id))

    def get_surface(self, surface_id: int) -> SurfaceElement | None:
        """按面元标识查找空间记录，未命中时返回空值。"""
        return self._surfaces.get(int(surface_id))

    def surfaces_in_cell(self, key: tuple[int, int, int]) -> tuple[SurfaceElement, ...]:
        """返回指定体素单元内当前活跃的表面集合。"""
        ids = self._cells.get(key)
        if not ids:
            return ()
        return tuple(self._surfaces[sid] for sid in sorted(ids) if self._surfaces[sid].active)

    def optical_surfaces(self, submap_id: str | None) -> tuple[SurfaceElement, ...]:
        """按物理身份返回当前子图内的光学边界，面片半径可能跨过面心所在的体素。"""
        return tuple(self._surfaces[sid] for sid in sorted(self._optical_ids)
                     if submap_id is None or self._surfaces[sid].submap_id == submap_id)

    def visual_anchors(
        self, visual_point_ids: Iterable[int], *, submap_id: str, camera_origin: np.ndarray,
    ) -> tuple[VisualPatchRef, ...]:
        """可观性打分前检查同一子图的宿主和相机视线，不改动原始图块。"""
        anchors = []
        for vid in visual_point_ids:
            ref = self.get_visual_patch(vid)
            if ref is not None and ref.valid and ref.submap_id == submap_id:
                if self._surfaces[ref.surface_id].trust.can_anchor:
                    anchors.append(ref)
        barriers = self.optical_surfaces(submap_id)
        if not barriers or not anchors:
            return tuple(anchors)
        hits = optical_hits(barriers, camera_origin, np.stack([ref.local_pos for ref in anchors]))
        return tuple(ref for ref, state in zip(anchors, hits.trust) if not state.optical_barrier)

    def upsert_surface(self, surface: SurfaceElement) -> SurfaceElement:
        """新增或更新表面元素，并维护体素寻址索引。"""
        existing = self._surfaces.get(surface.surface_id)
        if existing is None:
            if surface.submap_id not in self._submaps:
                self.register_submap(surface.submap_id)
        elif existing.submap_id != surface.submap_id:
            raise ValueError("不同子图不能复用同一个表面标识")
        elif not surface.active:
            self.retire_surface(surface.surface_id)
            return self._surfaces[surface.surface_id]
        elif existing.frozen:
            # 冻结几何后不允许借普通写入覆盖几何参数，只保留原有几何并合并来源与证据。
            surface = replace(
                surface,
                center=existing.center,
                normal=existing.normal,
                radius=existing.radius,
                covariance=existing.covariance,
                point_count=existing.point_count,
                frozen=True,
                first_hit_ns=existing.first_hit_ns or surface.first_hit_ns,
                last_hit_ns=max(existing.last_hit_ns, surface.last_hit_ns),
                last_free_ns=max(existing.last_free_ns, surface.last_free_ns),
                hit_count=max(existing.hit_count, surface.hit_count),
                free_count=max(existing.free_count, surface.free_count),
                source_frames=existing.source_frames + surface.source_frames,
                visual_point_ids=existing.visual_point_ids,
                semantic_movability_prior=(
                    surface.semantic_movability_prior
                    if surface.semantic_movability_prior is not None
                    else existing.semantic_movability_prior
                ),
            )
        elif surface.visual_point_ids != existing.visual_point_ids:
            # 几何估计可能在重绑前已读出旧快照，视觉反向索引由绑定操作独占维护。
            surface = replace(surface, visual_point_ids=existing.visual_point_ids)
        return self._store_surface(surface)

    def replace_split_surface(self, kept: SurfaceElement) -> SurfaceElement:
        """显式分裂后以静态子面替换原几何，保留最新观测、语义先验和视觉绑定。"""
        current = self._surfaces[kept.surface_id]
        return self._store_surface(replace(
            current, center=kept.center, normal=kept.normal, radius=kept.radius,
            covariance=kept.covariance, point_count=kept.point_count, frozen=kept.frozen,
        ))

    def _store_surface(self, surface: SurfaceElement) -> SurfaceElement:
        self._surfaces[surface.surface_id] = surface
        self._reindex_surface(surface)
        if surface.active:
            self._dirty_updated_surfaces.add(surface.surface_id)
            self._dirty_retired_surfaces.discard(surface.surface_id)
        else:
            self._dirty_retired_surfaces.add(surface.surface_id)
            self._dirty_updated_surfaces.discard(surface.surface_id)
        return surface

    def _reindex_surface(self, surface: SurfaceElement) -> None:
        if surface.active and surface.trust.optical_barrier:
            self._optical_ids.add(surface.surface_id)
        else:
            self._optical_ids.discard(surface.surface_id)
        old_key = self._surface_cells.pop(surface.surface_id, None)
        if old_key is not None:
            bucket = self._cells.get(old_key)
            if bucket is not None:
                bucket.discard(surface.surface_id)
                if not bucket:
                    del self._cells[old_key]
        if surface.active:
            new_key = self.cell_key(surface.center)
            self._cells[new_key].add(surface.surface_id)
            self._surface_cells[surface.surface_id] = new_key

    def record_surface_evidence(self, surface_id: int, stamp_ns: int, is_hit: bool) -> SurfaceElement:
        """更新表面的命中/穿空时间戳与计数；几何冻结后仍持续刷新证据。"""
        sid = int(surface_id)
        surface = self._surfaces[sid]
        ts = int(stamp_ns)
        if is_hit:
            updated = replace(
                surface,
                first_hit_ns=surface.first_hit_ns if surface.first_hit_ns else ts,
                last_hit_ns=max(surface.last_hit_ns, ts),
                hit_count=surface.hit_count + 1,
            )
        else:
            updated = replace(
                surface,
                last_free_ns=max(surface.last_free_ns, ts),
                free_count=surface.free_count + 1,
            )
        self._surfaces[sid] = updated
        return updated

    def bind_visual_patch(self, ref: VisualPatchRef) -> VisualPatchRef:
        """将视觉 Patch 通过外键绑定至宿主物理表面，避免删除时遗留悬空 Patch。"""
        surface = self._surfaces[ref.surface_id]
        if not surface.active or surface.submap_id != ref.submap_id or not ref.valid:
            raise ValueError("视觉绑定必须指向同一子图中的活跃表面且引用有效")
        vid = ref.visual_point_id
        old = self._visuals.get(vid)
        if old is not None and old.valid and old.surface_id != ref.surface_id:
            previous = self._surfaces[old.surface_id]
            self._surfaces[old.surface_id] = replace(
                previous, visual_point_ids=tuple(v for v in previous.visual_point_ids if v != vid),
            )
            self._dirty_updated_surfaces.add(old.surface_id)
        elif old is not None and not old.valid and old.submap_id != ref.submap_id:
            self.hot_buffer.cancel_invalidation(old.submap_id, vid)
        if vid not in surface.visual_point_ids:
            self._surfaces[ref.surface_id] = replace(surface, visual_point_ids=surface.visual_point_ids + (vid,))
            self._dirty_updated_surfaces.add(ref.surface_id)
        self._visuals[vid] = ref
        self._dirty_invalidated_visuals.discard(vid)
        return ref

    def get_visual_patch(self, visual_point_id: int) -> VisualPatchRef | None:
        """按视觉点标识查找关联图块，未命中时返回空值。"""
        return self._visuals.get(int(visual_point_id))

    def retire_surface(self, surface_id: int) -> tuple[int, ...]:
        """清退表面：移出空间索引、同步失效绑定视觉 Patch 并排队通知前端热层。"""
        sid = int(surface_id)
        surface = self._surfaces[sid]
        invalidated: list[int] = []
        for vid in surface.visual_point_ids:
            ref = self._visuals.get(vid)
            if ref is not None and ref.valid and ref.surface_id == sid:
                self._visuals[vid] = replace(ref, valid=False)
                invalidated.append(vid)
                self._dirty_invalidated_visuals.add(vid)
        retired = replace(surface, active=False, visual_point_ids=())
        self._surfaces[sid] = retired
        self._reindex_surface(retired)
        self._dirty_retired_surfaces.add(sid)
        self._dirty_updated_surfaces.discard(sid)
        return tuple(invalidated)

    def publish_pending_hot_patch(
        self,
        submap_id: str,
        reanchor: ReanchorProposal | None = None,
    ) -> FrontendHotPatch:
        """打包当前子图的待推送热更新并写入双缓冲供前端帧边界交换。"""
        pose_seq = self.get_submap_pose(submap_id).pose_seq
        updated = tuple(
            self._surfaces[sid]
            for sid in sorted(self._dirty_updated_surfaces)
            if self._surfaces[sid].submap_id == submap_id and self._surfaces[sid].active
        )
        retired = tuple(
            sid for sid in sorted(self._dirty_retired_surfaces)
            if self._surfaces[sid].submap_id == submap_id
        )
        invalidated = tuple(
            vid for vid in sorted(self._dirty_invalidated_visuals)
            if self._visuals[vid].submap_id == submap_id
        )
        patch = FrontendHotPatch(
            target_submap_id=submap_id,
            pose_seq=pose_seq,
            updated_surfaces=updated,
            retired_surface_ids=retired,
            invalidated_visual_ids=invalidated,
            reanchor_proposal=reanchor,
        )
        self.hot_buffer.publish(patch)
        self._dirty_updated_surfaces -= {s.surface_id for s in updated}
        self._dirty_retired_surfaces -= set(retired)
        self._dirty_invalidated_visuals -= set(invalidated)
        return patch

    def set_semantic_movability_prior(self, surface_id: int, prior: str | None) -> SurfaceElement:
        """预留接口：写入异步语义可移动性弱先验（如 semi_static_movable）。"""
        sid = int(surface_id)
        updated = replace(self._surfaces[sid], semantic_movability_prior=prior)
        self._surfaces[sid] = updated
        return updated

    def update_degeneracy_status(self, status: DegeneracyStatus) -> None:
        """更新只读退化状态快照供上层规划/Agent 读取。"""
        with self._obs_lock:
            self._degeneracy_status = status

    def update_dynamic_tracks(self, tracks: Iterable[DynamicTrackSnapshot]) -> None:
        """更新只读动态 Track 快照供上层规划/Agent 读取。"""
        frozen = tuple(tracks)
        with self._obs_lock:
            self._dynamic_tracks = frozen

    def read_observability_snapshot(
        self,
    ) -> tuple[DegeneracyStatus | None, tuple[DynamicTrackSnapshot, ...]]:
        """线程安全地读取退化状态与动态 Track 只读快照。"""
        with self._obs_lock:
            return self._degeneracy_status, self._dynamic_tracks
