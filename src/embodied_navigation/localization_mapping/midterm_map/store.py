"""中端局部时空地图存储、热/温/冷帧缓存与帧边界双缓冲通道。"""

from __future__ import annotations

from collections import OrderedDict, defaultdict
from collections.abc import Callable, Iterable
from dataclasses import replace
import json
from pathlib import Path
import threading
import time

import numpy as np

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


def _load_ascii_pcd_xyz(pcd_path: Path) -> np.ndarray:
    """读取 SnapshotBridge 导出的 ASCII PCD 点云（x y z）。"""
    lines = pcd_path.read_text(encoding="utf-8").splitlines()
    data_idx = -1
    for i, line in enumerate(lines):
        stripped = line.strip()
        if stripped == "DATA ascii":
            data_idx = i + 1
            break
    if data_idx < 0:
        raise ValueError(f"不支持的 PCD 格式（仅支持 DATA ascii）: {pcd_path}")
    coords = []
    for line in lines[data_idx:]:
        stripped = line.strip()
        if not stripped:
            continue
        parts = stripped.split()
        if len(parts) < 3:
            raise ValueError(f"PCD 点行字段不足: {line}")
        coords.append((float(parts[0]), float(parts[1]), float(parts[2])))
    if not coords:
        return np.zeros((0, 3), dtype=np.float32)
    return np.asarray(coords, dtype=np.float32)


def _bridge_observability(meta: dict, frame: RawRayFrame) -> DegeneracyStatus | None:
    """解析同帧的可观测性扩展。旧格式仅有部分谱信息，不据此猜测滞回状态。"""
    fields = {"is_degenerate", "weak_direction_odom", "fine_voxel_keys", "fine_voxel_size_m"}
    if fields.isdisjoint(meta):
        return None
    if not fields.issubset(meta) or frame.degeneracy_min_eigen is None:
        raise ValueError("关键帧可观测性字段不完整")
    minimum = frame.degeneracy_min_eigen
    degenerate = meta["is_degenerate"]
    if type(degenerate) is not bool or not np.isfinite(minimum):
        raise ValueError("退化状态必须为布尔量，最小特征值必须有限")
    keys = meta["fine_voxel_keys"]
    size = meta["fine_voxel_size_m"]
    if type(size) not in (int, float) or not np.isfinite(size) or size <= 0:
        raise ValueError("细体素边长必须为有限正数")
    if not isinstance(keys, list) or any(
        not isinstance(k, list) or len(k) != 3 or any(type(x) is not int for x in k) for k in keys
    ):
        raise ValueError("细体素键必须为整数三元组列表")
    # 最终位姿可能经过视觉更新，激光时刻直接导出的里程计系方向不能再次旋转。
    axis = np.asarray(meta["weak_direction_odom"], dtype=np.float64)
    norm = np.linalg.norm(axis)
    unconstrained = degenerate and minimum == 0 and norm == 0 and not keys
    if axis.shape != (3,) or not (np.isclose(norm, 1) or unconstrained):
        raise ValueError("里程计系弱轴应为单位向量，仅无约束帧允许零向量")
    return DegeneracyStatus(frame.stamp_ns, minimum, tuple(axis.tolist()), degenerate, keys, float(size))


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
        """返回缓存中局部点云数组当前占用的总字节数。"""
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
        self._observability_order = (0, -1)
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
        """读取 SnapshotBridge 导出的关键帧目录（含可选束时与退化字段）。"""
        kf_path = Path(kf_dir)
        meta = json.loads((kf_path / "metadata.json").read_text(encoding="utf-8"))
        points = _load_ascii_pcd_xyz(kf_path / "points_lidar.pcd")
        offsets: np.ndarray | None = None
        offsets_file = kf_path / "point_time_offsets_ns.bin"
        if meta.get("has_time_offsets") and offsets_file.is_file():
            raw_offsets = np.fromfile(offsets_file, dtype="<i4")
            if raw_offsets.shape[0] != points.shape[0]:
                raise ValueError(
                    f"束时数量 {raw_offsets.shape[0]} 与点数 {points.shape[0]} 不一致: {kf_path}"
                )
            offsets = raw_offsets.astype(np.int64)
        inv_expo = meta.get("inv_expo_time")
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
            T_odom_body=np.asarray(meta["T_odom_body"], dtype=np.float64),
            T_body_lidar=np.asarray(meta["T_body_lidar"], dtype=np.float64),
            points_lidar=points,
            ray_origins_lidar=np.zeros(3, dtype=np.float32),
            point_time_offsets_ns=offsets,
            ray_source="snapshot_centroids",
            exposure_a=exposure_a,
            degeneracy_min_eigen=deg_min,
            degeneracy_axis_body=deg_axis,
        )
        status = _bridge_observability(meta, frame)
        epoch = int(meta.get("epoch", 0))
        self.ingest_raw_frame(frame)
        self._publish_observability(frame.stamp_ns, status, epoch)
        return frame

    def get_frame(self, frame_id: int) -> RawRayFrame | None:
        """按帧编号查找原始射线帧，未收录时返回 None。"""
        return self._frames.get(int(frame_id))

    def get_surface(self, surface_id: int) -> SurfaceElement | None:
        """按编号查找表面记录，已清退的表面仍可查询。"""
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
        """按视觉点编号查找图块引用，保留引用的失效标记。"""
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

    def _publish_observability(
        self, stamp_ns: int, status: DegeneracyStatus | None, epoch: int | None = None,
    ) -> None:
        """按原生运行代次和传感器时戳原子发布，迟到的旧目录不能覆盖当前快照。"""
        with self._obs_lock:
            order = (self._observability_order[0] if epoch is None else epoch, stamp_ns)
            if order > self._observability_order:
                self._observability_order = order
                self._degeneracy_status = status

    def update_degeneracy_status(self, status: DegeneracyStatus) -> None:
        """发布当前运行代次的退化状态，动态目标槽位保持独立。"""
        self._publish_observability(status.stamp_ns, status)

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


# 与原有空间地图共享同一存储和同一把快照锁。
MidtermMapStore = MidtermSpatialMap
