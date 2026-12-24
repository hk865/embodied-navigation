"""Versioned L0-L3 spatial memory and failure ledger store."""

from __future__ import annotations

import copy
import json
import math
from pathlib import Path
import threading
import time
from typing import Any, Iterable, Sequence

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.semantic_mapping.anchor_contracts import (
    DynamicTrackTagRecord,
    VALID_ANCHOR_KINDS,
)
from embodied_navigation.localization_mapping.semantic_mapping.scene_graph import (
    KeyframeSceneGraph,
    ObjectNode,
)

from .retrieval import _HierarchicalRetrievalMixin
from .types import (
    MEMORY_SCHEMA,
    AttemptRecord,
    KeyframeRichMeta,
    ObjectEvidenceMeta,
    ZoneCoverageMeta,
    _finite_xyz,
    _label_match_score,
    _label_strict_match,
    _normalize_embedding,
    _tokenize_list,
    _xy_dist,
    normalize_producer,
)


_NON_SENSOR_PRODUCERS = frozenset({
    "opencode_vlm",
    "opencode_vlm_unverified",
    "vlm_depth_grounded",
    "agent_relabeled",
    "unknown",
})


class HierarchicalMemoryStore(_HierarchicalRetrievalMixin):
    """Versioned L0-L3 spatial memory and failure ledger over KeyframeSceneGraph."""

    def __init__(
        self,
        graph: KeyframeSceneGraph,
        *,
        map_revision: int = 0,
        default_blacklist_radius_m: float = 0.65,
        default_stop_radius_m: float = 1.5,
        same_floor_dz_m: float = 1.0,
        map_id: str | None = None,
    ) -> None:
        if default_blacklist_radius_m <= 0.0:
            raise ValueError("default_blacklist_radius_m must be positive")
        if default_stop_radius_m <= 0.0:
            raise ValueError("default_stop_radius_m must be positive")
        if same_floor_dz_m <= 0.0:
            raise ValueError("same_floor_dz_m must be positive")

        self.graph = graph
        self.map_revision = int(map_revision)
        self.default_blacklist_radius_m = float(default_blacklist_radius_m)
        self.default_stop_radius_m = float(default_stop_radius_m)
        self.same_floor_dz_m = float(same_floor_dz_m)
        self.map_id = map_id
        # 生产原生可重入锁：保护序号分配、信念状态变更、对象元信息与 map_revision 推进，与快照读锁共用。
        self._lock = threading.RLock()

        self._attempts: list[AttemptRecord] = []
        self._object_meta: dict[str, ObjectEvidenceMeta] = {}
        self._keyframe_meta: dict[str, KeyframeRichMeta] = {}
        self._zone_meta: dict[str, ZoneCoverageMeta] = {}
        self._room_visits: dict[str, int] = {}
        self._repeat_failure_attempts = 0
        self._premature_stop_rejects = 0
        self._stale_belief_rejects = 0
        self._next_step_seq = 1
        self._next_object_seq = 1
        self._next_attempt_seq = 1
        self._next_zone_seq = 1
        # 在存储写锁临界区内原子定序的不可变信念转换日志，供因果账本确定性映射事件时点。
        self._belief_transitions: list[dict[str, Any]] = []
        # Wave 2A 动态轨迹隔离区登记表（键为 track_id，值为 (记录, 可选体素边长)）。
        self._dynamic_quarantines: dict[int, tuple[DynamicTrackTagRecord, float | None]] = {}

        for obj_id, obj in self.graph.objects.items():
            self._object_meta[obj_id] = ObjectEvidenceMeta(
                object_id=obj_id,
                map_revision=self.map_revision,
                producer=obj.producer,
                recorded_world_xyz=tuple(float(v) for v in obj.world_center_xyz),
                last_observed_keyframe_id=obj.anchor_keyframe_id,
            )

    def __deepcopy__(self, memo: dict[int, Any]) -> HierarchicalMemoryStore:
        """深拷贝记忆库时跳过不可序列化锁并为副本分配独立可重入锁。"""
        with self._lock:
            cls = self.__class__
            clone = cls.__new__(cls)
            memo[id(self)] = clone
            for k, v in self.__dict__.items():
                if k == "_lock":
                    setattr(clone, "_lock", threading.RLock())
                else:
                    setattr(clone, k, copy.deepcopy(v, memo))
            return clone

    def __getstate__(self) -> dict[str, Any]:
        """序列化状态时排除不可持久化的线程锁。"""
        with self._lock:
            state = dict(self.__dict__)
            state.pop("_lock", None)
            return state

    def __setstate__(self, state: dict[str, Any]) -> None:
        """反序列化恢复旧状态时补齐信念转换日志并重建独立可重入锁。"""
        self.__dict__.update(state)
        self._belief_transitions = state.get("_belief_transitions") or []
        self._dynamic_quarantines = state.get("_dynamic_quarantines") or {}
        self._lock = threading.RLock()

    def register_dynamic_quarantine(
        self,
        records: Sequence[DynamicTrackTagRecord],
        *,
        voxel_size_m: float | None = None,
    ) -> int:
        """登记 Wave 2A 动态轨迹隔离区，阻止动态对象融写入静态三维记忆。"""
        with self._lock:
            active_count = 0
            for rec in records:
                if rec.quarantine_from_static_memory:
                    self._dynamic_quarantines[int(rec.track_id)] = (rec, voxel_size_m)
                    active_count += 1
                else:
                    self._dynamic_quarantines.pop(int(rec.track_id), None)
            return active_count

    def clear_expired_quarantine(
        self,
        *,
        now_ns: int | None = None,
        max_age_ns: int = 2_000_000_000,
        track_ids: Sequence[int] | None = None,
    ) -> int:
        """清理过期、已退出或指定的动态隔离区记录。"""
        with self._lock:
            if track_ids is not None:
                removed = 0
                for tid in track_ids:
                    if self._dynamic_quarantines.pop(int(tid), None) is not None:
                        removed += 1
                return removed
            if not self._dynamic_quarantines:
                return 0
            ref_ns = (
                int(now_ns)
                if now_ns is not None
                else max(rec.stamp_ns for rec, _ in self._dynamic_quarantines.values())
            )
            expired_ids = [
                tid
                for tid, (rec, _) in self._dynamic_quarantines.items()
                if (ref_ns - int(rec.stamp_ns)) > int(max_age_ns)
                or rec.lifecycle.lower() in ("expired", "retired", "deleted", "removed")
            ]
            for tid in expired_ids:
                self._dynamic_quarantines.pop(tid, None)
            return len(expired_ids)

    def quarantine_check(
        self,
        world_xyz: Sequence[float],
        *,
        stamp_ns: int | None = None,
        max_age_ns: int | None = None,
        padding_m: float = 0.25,
        voxel_size_m: float | None = None,
    ) -> DynamicTrackTagRecord | None:
        """检查世界坐标是否落入任一活跃动态隔离区，命中时返回对应轨迹记录。"""
        with self._lock:
            if not self._dynamic_quarantines:
                return None
            px, py, pz = _finite_xyz(world_xyz, "world_xyz")
            pad = max(0.0, float(padding_m))
            for rec, rec_voxel_m in self._dynamic_quarantines.values():
                if not rec.quarantine_from_static_memory:
                    continue
                if (
                    stamp_ns is not None
                    and max_age_ns is not None
                    and (int(stamp_ns) - int(rec.stamp_ns)) > int(max_age_ns)
                ):
                    continue
                cx, cy, cz = rec.center_xyz
                ex, ey, ez = rec.extent_xyz
                if (
                    abs(px - cx) <= 0.5 * max(0.0, ex) + pad
                    and abs(py - cy) <= 0.5 * max(0.0, ey) + pad
                    and abs(pz - cz) <= 0.5 * max(0.0, ez) + pad
                ):
                    return rec
                eff_vox = voxel_size_m if voxel_size_m is not None else rec_voxel_m
                if eff_vox is not None and eff_vox > 0.0 and rec.occupied_voxel_keys:
                    key = (
                        int(math.floor(px / eff_vox)),
                        int(math.floor(py / eff_vox)),
                        int(math.floor(pz / eff_vox)),
                    )
                    if key in rec.occupied_voxel_keys:
                        return rec
            return None

    def is_point_in_dynamic_quarantine(
        self,
        world_xyz: Sequence[float],
        *,
        stamp_ns: int | None = None,
        max_age_ns: int | None = None,
        padding_m: float = 0.25,
        voxel_size_m: float | None = None,
    ) -> bool:
        """判定世界坐标是否处于活跃动态隔离区内。"""
        return (
            self.quarantine_check(
                world_xyz,
                stamp_ns=stamp_ns,
                max_age_ns=max_age_ns,
                padding_m=padding_m,
                voxel_size_m=voxel_size_m,
            )
            is not None
        )

    def transaction(self):
        """在同一锁内读取或修改一组对象的证据。"""
        return self._lock

    def object_metadata(self, object_id: str) -> ObjectEvidenceMeta | None:
        return self._object_meta.get(object_id)

    def object_metadata_items(self) -> tuple[tuple[str, ObjectEvidenceMeta], ...]:
        with self._lock:
            return tuple(self._object_meta.items())

    @property
    def next_step_seq(self) -> int:
        return self._next_step_seq

    def pose_preview(self, updated_poses: dict[str, np.ndarray]) -> HierarchicalMemoryStore:
        """只复制重投影可能改写的状态，隔离其余视图预演期间的原地图。"""
        staged = copy.copy(self)
        staged.graph = self.graph.pose_preview()
        staged._object_meta = copy.deepcopy(self._object_meta)
        staged._attempts = copy.deepcopy(self._attempts)
        staged.sync_poses(updated_poses)
        return staged

    def accept_pose_preview(self, staged: HierarchicalMemoryStore) -> None:
        """安装已验证的物体证据与场景几何，保留对外公开的图和对象引用。"""
        self.graph.accept_pose_preview(staged.graph)
        self._object_meta = staged._object_meta
        self._attempts = staged._attempts
        self.map_revision = staged.map_revision

    def allocate_step_seq(self) -> int:
        with self._lock:
            seq = self._next_step_seq
            self._next_step_seq += 1
            return seq

    def allocate_object_seq(self) -> int:
        with self._lock:
            seq = self._next_object_seq
            self._next_object_seq += 1
            return seq

    def clear_episode_attempts(self) -> None:
        """在跨题复用既有地图时重置本轮临时尝试记录（受生产可重入锁保护）。"""
        with self._lock:
            self._attempts.clear()
            self._room_visits.clear()
            self._repeat_failure_attempts = 0
            self._premature_stop_rejects = 0
            self._stale_belief_rejects = 0

    def annotate_keyframe(
        self,
        keyframe_id: str,
        *,
        room_type: str = "",
        scene_description: str = "",
        surfaces: Sequence[str] | None = None,
        embedding: Sequence[float] | None = None,
        wall_s: float | None = None,
    ) -> KeyframeRichMeta:
        """Attach or update rich scene/surface descriptions and visual embedding on a keyframe.

        Passing ``surfaces=None`` preserves existing surfaces; passing an explicit
        sequence replaces them so callers can correct stale surface lists.
        """
        kf_id = str(keyframe_id).strip()
        prev = self._keyframe_meta.get(kf_id)
        new_room = str(room_type or "").strip()[:80]
        new_desc = str(scene_description or "").strip()[:280]
        if surfaces is None:
            resolved_surfaces = prev.surfaces if prev else ()
        else:
            resolved_surfaces = tuple(
                dict.fromkeys(str(s).strip() for s in surfaces if str(s).strip())
            )[:10]
        new_emb = _normalize_embedding(embedding)
        meta = KeyframeRichMeta(
            keyframe_id=kf_id,
            room_type=(new_room or (prev.room_type if prev else "")),
            scene_description=(new_desc or (prev.scene_description if prev else "")),
            surfaces=resolved_surfaces,
            embedding=(new_emb if new_emb is not None else (prev.embedding if prev else None)),
            map_revision=self.map_revision,
            observed_wall_s=(time.time() if wall_s is None else float(wall_s)),
        )
        self._keyframe_meta[kf_id] = meta
        return meta

    def add_object(
        self,
        object_id: str,
        label: str,
        keyframe_id: str,
        local_xyz: Sequence[float],
        *,
        local_extent_xyz: Sequence[float] = (0.0, 0.0, 0.0),
        confidence: float = 1.0,
        producer: str = "hierarchical_memory",
        room_id: str | None = None,
        wall_s: float | None = None,
        range_source: str = "memory_anchor",
        evidence_frame: str | None = None,
        evidence_stamp_s: float | None = None,
        description: str = "",
        attributes: Sequence[str] = (),
        spatial_context: str = "",
        embedding: Sequence[float] | None = None,
        anchor_kind: str = "object",
        best_crop_box_xyxy: Sequence[int] | None = None,
        best_crop_path: str | None = None,
        best_crop_score: float = 0.0,
        ocr_text: str = "",
    ) -> ObjectNode:
        """在底层场景图中登记三维物体及其版本与元信息（受生产可重入锁保护）。"""
        with self._lock:
            norm_prod = normalize_producer(producer)
            norm_kind = str(anchor_kind or "object").strip() or "object"
            if norm_kind not in VALID_ANCHOR_KINDS:
                raise ValueError(
                    f"anchor_kind 必须属于 {VALID_ANCHOR_KINDS}，实际为 {anchor_kind!r}"
                )
            norm_box = (
                (
                    int(best_crop_box_xyxy[0]),
                    int(best_crop_box_xyxy[1]),
                    int(best_crop_box_xyxy[2]),
                    int(best_crop_box_xyxy[3]),
                )
                if best_crop_box_xyxy is not None
                else None
            )
            node = self.graph.add_object(
                label=label,
                anchor_keyframe_id=keyframe_id,
                local_center_xyz=local_xyz,
                local_extent_xyz=local_extent_xyz,
                object_id=object_id,
                confidence=confidence,
                producer=norm_prod,
                room_id=room_id,
            )
            clean_attrs = tuple(
                dict.fromkeys(str(a).strip() for a in attributes if str(a).strip())
            )
            local_t = _finite_xyz(local_xyz, "local_xyz")
            world_t = tuple(float(v) for v in node.world_center_xyz)
            self._object_meta[node.object_id] = ObjectEvidenceMeta(
                object_id=node.object_id,
                map_revision=self.map_revision,
                observed_wall_s=(time.time() if wall_s is None else float(wall_s)),
                confidence=float(confidence),
                stale=False,
                stale_reason="",
                producer=norm_prod,
                range_source=str(range_source),
                evidence_frame=evidence_frame,
                evidence_stamp_s=(None if evidence_stamp_s is None else float(evidence_stamp_s)),
                recorded_world_xyz=world_t,
                description=str(description or "").strip()[:220],
                attributes=clean_attrs[:8],
                spatial_context=str(spatial_context or "").strip()[:140],
                embedding=_normalize_embedding(embedding),
                observation_count=1,
                last_observed_keyframe_id=keyframe_id,
                last_verified_label=str(label).strip(),
                last_verified_world_xyz=world_t,
                keyframe_local_obs={keyframe_id: local_t},
                keyframe_verified_obs={keyframe_id: (str(label).strip(), world_t, norm_prod)},
                anchor_kind=norm_kind,
                best_crop_box_xyxy=norm_box,
                best_crop_path=(str(best_crop_path) if best_crop_path is not None else None),
                best_crop_score=float(best_crop_score),
                ocr_text=str(ocr_text or "").strip(),
            )
            return node

    def add_or_fuse_object(
        self,
        label: str,
        keyframe_id: str,
        local_xyz: Sequence[float],
        *,
        object_id: str | None = None,
        local_extent_xyz: Sequence[float] = (0.0, 0.0, 0.0),
        confidence: float = 1.0,
        producer: str = "hierarchical_memory",
        room_id: str | None = None,
        wall_s: float | None = None,
        range_source: str = "memory_anchor",
        evidence_frame: str | None = None,
        evidence_stamp_s: float | None = None,
        description: str = "",
        attributes: Sequence[str] = (),
        spatial_context: str = "",
        embedding: Sequence[float] | None = None,
        fusion_radius_m: float = 0.75,
        unverified_producers: Iterable[str] = ("opencode_vlm", "opencode_vlm_unverified"),
        anchor_kind: str = "object",
        best_crop_box_xyxy: Sequence[int] | None = None,
        best_crop_path: str | None = None,
        best_crop_score: float = 0.0,
        ocr_text: str = "",
        quarantine_check: bool = True,
    ) -> tuple[ObjectNode | None, bool]:
        """插入新三维物体或将其融合到邻近同类实例中。

        返回 ``(node, fused_into_existing)``；其中抑制重复创建已反驳标签或命中动态隔离区时亦返回 ``True``，
        需要显式区分 ``created / fused / suppressed / quarantined_dynamic`` 的调用方应改用 ``add_or_fuse_object_with_status``。
        """
        node, status = self.add_or_fuse_object_with_status(
            label,
            keyframe_id,
            local_xyz,
            object_id=object_id,
            local_extent_xyz=local_extent_xyz,
            confidence=confidence,
            producer=producer,
            room_id=room_id,
            wall_s=wall_s,
            range_source=range_source,
            evidence_frame=evidence_frame,
            evidence_stamp_s=evidence_stamp_s,
            description=description,
            attributes=attributes,
            spatial_context=spatial_context,
            embedding=embedding,
            fusion_radius_m=fusion_radius_m,
            unverified_producers=unverified_producers,
            anchor_kind=anchor_kind,
            best_crop_box_xyxy=best_crop_box_xyxy,
            best_crop_path=best_crop_path,
            best_crop_score=best_crop_score,
            ocr_text=ocr_text,
            quarantine_check=quarantine_check,
        )
        return node, status != "created"

    def add_or_fuse_object_with_status(
        self,
        label: str,
        keyframe_id: str,
        local_xyz: Sequence[float],
        *,
        object_id: str | None = None,
        local_extent_xyz: Sequence[float] = (0.0, 0.0, 0.0),
        confidence: float = 1.0,
        producer: str = "hierarchical_memory",
        room_id: str | None = None,
        wall_s: float | None = None,
        range_source: str = "memory_anchor",
        evidence_frame: str | None = None,
        evidence_stamp_s: float | None = None,
        description: str = "",
        attributes: Sequence[str] = (),
        spatial_context: str = "",
        embedding: Sequence[float] | None = None,
        fusion_radius_m: float = 0.75,
        unverified_producers: Iterable[str] = ("opencode_vlm", "opencode_vlm_unverified"),
        anchor_kind: str = "object",
        best_crop_box_xyxy: Sequence[int] | None = None,
        best_crop_path: str | None = None,
        best_crop_score: float = 0.0,
        ocr_text: str = "",
        quarantine_check: bool = True,
    ) -> tuple[ObjectNode | None, str]:
        """在生产可重入锁保护下插入或融合三维物体并显式返回状态（created、fused、suppressed 或 quarantined_dynamic）。"""
        with self._lock:
            return self._add_or_fuse_object_with_status_locked(
                label,
                keyframe_id,
                local_xyz,
                object_id=object_id,
                local_extent_xyz=local_extent_xyz,
                confidence=confidence,
                producer=producer,
                room_id=room_id,
                wall_s=wall_s,
                range_source=range_source,
                evidence_frame=evidence_frame,
                evidence_stamp_s=evidence_stamp_s,
                description=description,
                attributes=attributes,
                spatial_context=spatial_context,
                embedding=embedding,
                fusion_radius_m=fusion_radius_m,
                unverified_producers=unverified_producers,
                anchor_kind=anchor_kind,
                best_crop_box_xyxy=best_crop_box_xyxy,
                best_crop_path=best_crop_path,
                best_crop_score=best_crop_score,
                ocr_text=ocr_text,
                quarantine_check=quarantine_check,
            )

    def _add_or_fuse_object_with_status_locked(
        self,
        label: str,
        keyframe_id: str,
        local_xyz: Sequence[float],
        *,
        object_id: str | None = None,
        local_extent_xyz: Sequence[float] = (0.0, 0.0, 0.0),
        confidence: float = 1.0,
        producer: str = "hierarchical_memory",
        room_id: str | None = None,
        wall_s: float | None = None,
        range_source: str = "memory_anchor",
        evidence_frame: str | None = None,
        evidence_stamp_s: float | None = None,
        description: str = "",
        attributes: Sequence[str] = (),
        spatial_context: str = "",
        embedding: Sequence[float] | None = None,
        fusion_radius_m: float = 0.75,
        unverified_producers: Iterable[str] = ("opencode_vlm", "opencode_vlm_unverified"),
        anchor_kind: str = "object",
        best_crop_box_xyxy: Sequence[int] | None = None,
        best_crop_path: str | None = None,
        best_crop_score: float = 0.0,
        ocr_text: str = "",
        quarantine_check: bool = True,
    ) -> tuple[ObjectNode | None, str]:
        """持有 self._lock 后的物体插入与融合实现。"""
        kf_pose = self.graph.keyframe_poses.get(keyframe_id)
        if kf_pose is None:
            raise ValueError(f"unknown keyframe_id for fusion: {keyframe_id!r}")
        local_arr = np.asarray(_finite_xyz(local_xyz, "local_xyz"), dtype=np.float64)
        world_new = (kf_pose @ np.array([local_arr[0], local_arr[1], local_arr[2], 1.0]))[:3]
        # 命中活跃 Wave 2A 动态隔离区时严禁创建或融写静态记忆对象。
        if quarantine_check and self._dynamic_quarantines and self.is_point_in_dynamic_quarantine(world_new):
            return None, "quarantined_dynamic"
        new_prod = normalize_producer(producer)
        unverified_set = {normalize_producer(p) for p in unverified_producers if str(p or "").strip()}
        new_verified = new_prod not in unverified_set

        best_match: ObjectNode | None = None
        best_dist = float("inf")
        for existing in self.graph.objects.values():
            meta = self._object_meta.get(existing.object_id)
            if meta is not None and meta.stale:
                continue
            if self._is_object_refuted_for_query(existing, meta, label):
                continue
            if _label_match_score(label, existing.label) < 50.0:
                continue
            ex_xyz = np.asarray(existing.world_center_xyz, dtype=np.float64)
            is_h_unk = "height_unknown" in attributes or (
                meta is not None and "height_unknown" in meta.attributes
            )
            max_dz = max(self.same_floor_dz_m, 1.2) if is_h_unk else min(0.8, self.same_floor_dz_m)
            if abs(float(ex_xyz[2]) - float(world_new[2])) > max_dz:
                continue
            d_xy = math.hypot(float(ex_xyz[0] - world_new[0]), float(ex_xyz[1] - world_new[1]))
            if d_xy <= float(fusion_radius_m) and d_xy < best_dist:
                best_dist = d_xy
                best_match = existing

        if best_match is None:
            # 同一物理位置若存在已被显式反驳的同标签历史对象，直接抑制重新创建
            for existing in self.graph.objects.values():
                meta_ex = self._object_meta.get(existing.object_id)
                if meta_ex is None or not meta_ex.refuted_labels:
                    continue
                ex_xyz = np.asarray(existing.world_center_xyz, dtype=np.float64)
                is_h_unk_ex = "height_unknown" in attributes or "height_unknown" in meta_ex.attributes
                max_dz_ex = max(self.same_floor_dz_m, 1.2) if is_h_unk_ex else min(0.8, self.same_floor_dz_m)
                if abs(float(ex_xyz[2]) - float(world_new[2])) > max_dz_ex:
                    continue
                d_xy = math.hypot(float(ex_xyz[0] - world_new[0]), float(ex_xyz[1] - world_new[1]))
                if d_xy <= float(fusion_radius_m) and any(
                    _label_strict_match(label, rl) or _label_strict_match(rl, label)
                    for rl in meta_ex.refuted_labels
                ):
                    return existing, "suppressed"

            oid = object_id or f"obj_{self.allocate_object_seq():04d}"
            node = self.add_object(
                object_id=oid,
                label=label,
                keyframe_id=keyframe_id,
                local_xyz=local_xyz,
                local_extent_xyz=local_extent_xyz,
                confidence=confidence,
                producer=producer,
                room_id=room_id,
                wall_s=wall_s,
                range_source=range_source,
                evidence_frame=evidence_frame,
                evidence_stamp_s=evidence_stamp_s,
                description=description,
                attributes=attributes,
                spatial_context=spatial_context,
                embedding=embedding,
                anchor_kind=anchor_kind,
                best_crop_box_xyxy=best_crop_box_xyxy,
                best_crop_path=best_crop_path,
                best_crop_score=best_crop_score,
                ocr_text=ocr_text,
            )
            return node, "created"

        meta = self._object_meta.get(best_match.object_id)
        created_meta = meta is None
        if meta is None:
            meta = ObjectEvidenceMeta(
                object_id=best_match.object_id,
                map_revision=self.map_revision,
                producer=best_match.producer,
                recorded_world_xyz=tuple(float(v) for v in best_match.world_center_xyz),
            )

        n_prev = max(1, int(meta.observation_count))
        old_prod = normalize_producer(meta.producer)
        old_verified = old_prod not in unverified_set
        old_is_sensor = old_prod not in _NON_SENSOR_PRODUCERS
        new_is_non_sensor = new_prod in _NON_SENSOR_PRODUCERS
        # 已有高精度传感器确认的对象不被非传感器观测（如 VLM 深度锚定）覆盖身份、几何与关键帧三元组
        allow_evidence_write = (new_verified or not old_verified) and not (
            old_is_sensor and new_is_non_sensor
        )
        if not allow_evidence_write:
            # 低可信来源被拒绝时必须零副作用返回，不得污染 _object_meta 或原对象的 attributes/description/embedding
            return best_match, "blocked_low_trust"
        if created_meta:
            self._object_meta[best_match.object_id] = meta
        is_new_kf = keyframe_id not in meta.keyframe_local_obs
        local_t = (float(local_arr[0]), float(local_arr[1]), float(local_arr[2]))

        # Maintain per-keyframe local observations so non-rigid loop updates reproject fused means accurately
        if new_verified and not old_verified:
            meta.keyframe_local_obs = {keyframe_id: local_t}
            meta.keyframe_verified_obs = {
                keyframe_id: (
                    str(label).strip(),
                    (float(world_new[0]), float(world_new[1]), float(world_new[2])),
                    new_prod,
                )
            }
            meta.producer = new_prod
            meta.range_source = str(range_source)
            best_match.producer = new_prod
            fused_world = world_new
            meta.observation_count = 1
        elif new_verified == old_verified and allow_evidence_write:
            # 保留全量观测关键帧的局部坐标，避免超过 8 帧后回环重投影丢失坐标
            meta.keyframe_local_obs[keyframe_id] = local_t
            if new_verified:
                existing_ver = meta.keyframe_verified_obs.get(keyframe_id)
                existing_prod = (
                    normalize_producer(existing_ver[2])
                    if (existing_ver is not None and len(existing_ver) >= 3)
                    else ""
                )
                if not (
                    existing_ver is not None
                    and existing_prod not in _NON_SENSOR_PRODUCERS
                    and new_is_non_sensor
                ):
                    meta.keyframe_verified_obs[keyframe_id] = (
                        str(label).strip(),
                        (float(world_new[0]), float(world_new[1]), float(world_new[2])),
                        new_prod,
                    )
                if not old_is_sensor and not new_is_non_sensor:
                    # 传感器分割观测升级既有 VLM 深度锚定身份
                    meta.producer = new_prod
                    meta.range_source = str(range_source)
                    best_match.producer = new_prod
            # Recompute fused world center directly from stored per-KF observations
            reproj_pts: list[np.ndarray] = []
            for kid, lxyz in meta.keyframe_local_obs.items():
                kp = self.graph.keyframe_poses.get(kid)
                if kp is not None:
                    reproj_pts.append((kp @ np.array([lxyz[0], lxyz[1], lxyz[2], 1.0]))[:3])
            if reproj_pts:
                fused_world = np.mean(np.vstack(reproj_pts), axis=0)
            else:
                old_xyz = np.asarray(best_match.world_center_xyz, dtype=np.float64)
                fused_world = (old_xyz * n_prev + world_new) / float(n_prev + 1)
            if is_new_kf:
                meta.observation_count = max(n_prev + 1, len(meta.keyframe_local_obs))
        else:
            # 未校验猜测或低权限非传感器写融合进高精度传感器对象时：绝不篡改已确认几何与计数
            fused_world = np.asarray(best_match.world_center_xyz, dtype=np.float64)

        # Re-anchor fused world coordinate cleanly into latest keyframe if verified
        if allow_evidence_write:
            try:
                inv_kf = np.linalg.inv(kf_pose)
                fused_local = (inv_kf @ np.array([fused_world[0], fused_world[1], fused_world[2], 1.0]))[:3]
                if np.all(np.isfinite(fused_local)):
                    best_match.anchor_keyframe_id = keyframe_id
                    best_match.local_center_xyz = (
                        float(fused_local[0]),
                        float(fused_local[1]),
                        float(fused_local[2]),
                    )
            except np.linalg.LinAlgError:
                pass
        best_match.world_center_xyz = (
            float(fused_world[0]),
            float(fused_world[1]),
            float(fused_world[2]),
        )
        ext_arr = np.asarray(local_extent_xyz, dtype=np.float64).reshape(-1)
        if (
            allow_evidence_write
            and ext_arr.shape == (3,)
            and np.all(np.isfinite(ext_arr))
            and float(np.max(ext_arr)) > 0.0
        ):
            old_ext = np.asarray(best_match.local_extent_xyz, dtype=np.float64)
            if float(np.max(old_ext)) <= 0.0:
                best_match.local_extent_xyz = (float(ext_arr[0]), float(ext_arr[1]), float(ext_arr[2]))
            else:
                fused_ext = (old_ext * n_prev + ext_arr) / float(n_prev + 1)
                best_match.local_extent_xyz = (
                    float(fused_ext[0]),
                    float(fused_ext[1]),
                    float(fused_ext[2]),
                )

        # Keep more specific label if new label is a stricter phrase
        if (
            allow_evidence_write
            and len(_tokenize_list(label)) > len(_tokenize_list(best_match.label))
            and _label_match_score(best_match.label, label) >= 50.0
        ):
            best_match.label = str(label).strip()

        if allow_evidence_write:
            meta.confidence = max(float(meta.confidence), float(confidence))
            best_match.confidence = meta.confidence
        meta.observed_wall_s = time.time() if wall_s is None else float(wall_s)
        meta.map_revision = self.map_revision
        meta.recorded_world_xyz = best_match.world_center_xyz
        if allow_evidence_write:
            meta.last_observed_keyframe_id = keyframe_id
            meta.last_verified_label = str(label).strip()
            meta.last_verified_world_xyz = (
                float(world_new[0]),
                float(world_new[1]),
                float(world_new[2]),
            )
            if evidence_frame is not None:
                meta.evidence_frame = evidence_frame
            if evidence_stamp_s is not None:
                meta.evidence_stamp_s = float(evidence_stamp_s)
        new_desc = str(description or "").strip()[:220]
        if len(new_desc) > len(meta.description):
            meta.description = new_desc
        new_ctx = str(spatial_context or "").strip()[:140]
        if len(new_ctx) > len(meta.spatial_context):
            meta.spatial_context = new_ctx
        if attributes:
            merged_attrs = tuple(
                dict.fromkeys([*meta.attributes, *(str(a).strip() for a in attributes if str(a).strip())])
            )
            meta.attributes = merged_attrs[:8]
        new_emb = _normalize_embedding(embedding)
        norm_kind = str(anchor_kind or "object").strip() or "object"
        if norm_kind not in VALID_ANCHOR_KINDS:
            raise ValueError(
                f"anchor_kind 必须属于 {VALID_ANCHOR_KINDS}，实际为 {anchor_kind!r}"
            )
        if allow_evidence_write and norm_kind != "object":
            meta.anchor_kind = norm_kind
        clean_ocr = str(ocr_text or "").strip()
        crop_score_f = float(best_crop_score)
        new_crop_box = (
            (
                int(best_crop_box_xyxy[0]),
                int(best_crop_box_xyxy[1]),
                int(best_crop_box_xyxy[2]),
                int(best_crop_box_xyxy[3]),
            )
            if best_crop_box_xyxy is not None
            else None
        )
        if allow_evidence_write and clean_ocr and (
            not meta.ocr_text
            or crop_score_f >= float(meta.best_crop_score)
            or len(clean_ocr) > len(meta.ocr_text)
        ):
            meta.ocr_text = clean_ocr
        has_crop_signal = (
            crop_score_f > 0.0
            or new_crop_box is not None
            or best_crop_path is not None
        )
        if allow_evidence_write and (has_crop_signal or float(meta.best_crop_score) > 0.0):
            # 启用最佳视角裁剪得分时，仅在得分严格提升（或首次写入裁剪信息）时替换裁剪框与视觉向量，避免盲目平均模糊。
            no_existing_crop = (
                float(meta.best_crop_score) <= 0.0
                and meta.best_crop_path is None
                and meta.best_crop_box_xyxy is None
            )
            if crop_score_f > float(meta.best_crop_score) or no_existing_crop:
                meta.best_crop_score = crop_score_f
                if new_crop_box is not None:
                    meta.best_crop_box_xyxy = new_crop_box
                if best_crop_path is not None:
                    meta.best_crop_path = str(best_crop_path)
                if new_emb is not None:
                    meta.embedding = new_emb
            elif meta.embedding is None and new_emb is not None:
                meta.embedding = new_emb
        elif new_emb is not None:
            if meta.embedding is not None and len(meta.embedding) == len(new_emb):
                avg_emb = (
                    np.asarray(meta.embedding, dtype=np.float64) * n_prev
                    + np.asarray(new_emb, dtype=np.float64)
                ) / float(n_prev + 1)
                meta.embedding = _normalize_embedding(avg_emb)
            else:
                meta.embedding = new_emb
        return best_match, ("fused" if allow_evidence_write else "blocked_low_trust")

    @staticmethod
    def _is_object_refuted_for_query(
        obj: ObjectNode,
        meta: ObjectEvidenceMeta | None,
        query_label: str | None = None,
    ) -> bool:
        """True iff ``obj`` was refuted for ``query_label`` (or permanently stale)."""
        if meta is None:
            return False
        q = str(query_label or "").strip()
        if q and meta.refuted_labels:
            for rl in meta.refuted_labels:
                if _label_strict_match(q, rl) or _label_strict_match(rl, q):
                    return True
        if meta.epistemic_status != "refuted":
            return False
        if meta.stale:
            return True
        if not q:
            return True
        # Relabeled refuted object only matches queries specifically targeting its new label
        return not _label_strict_match(q, obj.label)

    is_object_refuted_for_query = _is_object_refuted_for_query

    def update_object_belief(
        self,
        object_id: str,
        *,
        status: str,
        new_label: str | None = None,
        label_scores: dict[str, float] | None = None,
        note: str = "",
        wall_s: float | None = None,
    ) -> dict[str, Any]:
        """更新对象的认知信念生命周期（tentative | confirmed | refuted），全程受生产可重入锁保护。"""
        with self._lock:
            norm_status = str(status or "").strip().lower()
            if norm_status not in ("tentative", "confirmed", "refuted"):
                raise ValueError(f"invalid epistemic status: {status!r}")
            oid = str(object_id or "").strip()
            obj = self.graph.objects.get(oid)
            if obj is None:
                raise ValueError(f"unknown object_id: {oid!r}")
            meta = self._object_meta.get(oid)
            if meta is None:
                meta = ObjectEvidenceMeta(
                    object_id=oid,
                    map_revision=self.map_revision,
                    producer=obj.producer,
                    recorded_world_xyz=tuple(float(v) for v in obj.world_center_xyz),
                    last_observed_keyframe_id=obj.anchor_keyframe_id,
                )
                self._object_meta[oid] = meta

            prev_label = obj.label
            clean_new = str(new_label or "").strip()
            if label_scores:
                meta.label_scores = {
                    str(k).strip().lower(): round(float(v), 3)
                    for k, v in label_scores.items()
                    if str(k).strip() and math.isfinite(float(v))
                }
            if note:
                meta.note = str(note).strip()[:200]

            if norm_status == "refuted":
                meta.epistemic_status = "refuted"
                meta.refuted_labels = tuple(
                    dict.fromkeys([*meta.refuted_labels, prev_label])
                )
                if clean_new:
                    obj.label = clean_new
                    meta.producer = "agent_relabeled"
                    obj.producer = "agent_relabeled"
                    meta.instance_version = max(1, int(meta.instance_version)) + 1
                else:
                    meta.stale = True
                    meta.stale_reason = "agent_refuted"
            elif norm_status == "confirmed":
                meta.epistemic_status = "confirmed"
                meta.stale = False
                meta.stale_reason = ""
                if clean_new:
                    obj.label = clean_new
                    meta.instance_version = max(1, int(meta.instance_version)) + 1
                    meta.refuted_labels = tuple(
                        rl
                        for rl in meta.refuted_labels
                        if not (_label_strict_match(clean_new, rl) or _label_strict_match(rl, clean_new))
                    )
                    if not _label_strict_match(clean_new, meta.last_verified_label or prev_label):
                        # 经认知信念改标后不得伪装为传感器已确认来源
                        meta.producer = "agent_relabeled"
                        obj.producer = "agent_relabeled"
                else:
                    # 无新标签直接恢复为 confirmed 时同步清除原标签的 refuted_labels，防止旧库抑制再观测
                    meta.refuted_labels = tuple(
                        rl
                        for rl in meta.refuted_labels
                        if not (_label_strict_match(obj.label, rl) or _label_strict_match(rl, obj.label))
                    )
            else:
                meta.epistemic_status = "tentative"
                if clean_new:
                    # 携带新标签切回 tentative 时同步解除旧库 stale 标记，避免与因果账本裂脑
                    meta.stale = False
                    meta.stale_reason = ""
                    obj.label = clean_new
                    meta.instance_version = max(1, int(meta.instance_version)) + 1
                    meta.refuted_labels = tuple(
                        rl
                        for rl in meta.refuted_labels
                        if not (_label_strict_match(clean_new, rl) or _label_strict_match(rl, clean_new))
                    )
                    if not _label_strict_match(clean_new, meta.last_verified_label or prev_label):
                        meta.producer = "agent_relabeled"
                        obj.producer = "agent_relabeled"

            meta.observed_wall_s = time.time() if wall_s is None else float(wall_s)
            source_revision = int(self.map_revision)
            self.map_revision += 1
            meta.map_revision = self.map_revision
            # 在与信念状态修改、map_revision 推进相同的原子临界区内分配单调序号并固定不可变转换记录。
            step_seq = self.allocate_step_seq()
            transition_rec: dict[str, Any] = {
                "object_id": oid,
                "status": meta.epistemic_status,
                "new_label": (clean_new or None),
                "step_seq": int(step_seq),
                "source_revision": source_revision,
                "map_revision": int(self.map_revision),
                "instance_version": int(meta.instance_version),
                "note": str(note or "").strip()[:200],
            }
            self._belief_transitions.append(transition_rec)
            return {
                "object_id": oid,
                "previous_label": prev_label,
                "label": obj.label,
                "epistemic_status": meta.epistemic_status,
                "refuted_labels": list(meta.refuted_labels),
                "stale": meta.stale,
                "instance_version": int(meta.instance_version),
                "step_seq": int(step_seq),
                "source_revision": source_revision,
                "map_revision": self.map_revision,
            }

    def latest_belief_transition(
        self,
        object_id: str,
        *,
        status: str | None = None,
        source_revision: int | None = None,
    ) -> dict[str, Any] | None:
        """持生产可重入锁只读查询指定对象最新匹配的不可变信念转换记录副本。"""
        oid = str(object_id or "").strip()
        if not oid:
            return None
        norm_status = str(status or "").strip().lower() if status is not None else None
        target_src_rev = (
            int(source_revision)
            if isinstance(source_revision, (int, np.integer)) and not isinstance(source_revision, bool)
            else None
        )
        with self._lock:
            for rec in reversed(self._belief_transitions):
                if rec.get("object_id") != oid:
                    continue
                if norm_status is not None and rec.get("status") != norm_status:
                    continue
                if target_src_rev is not None and rec.get("source_revision") != target_src_rev:
                    continue
                return dict(rec)
            return None

    def record_zone_observation(
        self,
        robot_xyz: Sequence[float],
        *,
        median_depth_m: float | None = None,
        zone_type: str = "",
        summary: str = "",
        step_seq: int = 0,
        zone_radius_m: float = 3.2,
    ) -> str:
        """Associate robot pose with a stable functional Zone and track close vs far coverage."""
        pos = _finite_xyz(robot_xyz, "robot_xyz")
        floor_id = self._floor_for_robot(pos)
        best_zone: ZoneCoverageMeta | None = None
        best_d = float("inf")
        for z in self._zone_meta.values():
            if abs(float(z.center_xyz[2]) - float(pos[2])) > self.same_floor_dz_m:
                continue
            d_xy = math.hypot(pos[0] - z.center_xyz[0], pos[1] - z.center_xyz[1])
            if d_xy <= float(zone_radius_m) and d_xy < best_d:
                best_d = d_xy
                best_zone = z

        clean_type = str(zone_type or "").strip()[:64]
        clean_sum = str(summary or "").strip()[:180]
        is_close = (
            median_depth_m is not None
            and math.isfinite(float(median_depth_m))
            and float(median_depth_m) <= 2.2
        )
        if best_zone is None:
            zid = f"Z{self._next_zone_seq}"
            self._next_zone_seq += 1
            best_zone = ZoneCoverageMeta(
                zone_id=zid,
                floor_id=floor_id,
                zone_type=(clean_type or "unknown"),
                summary=clean_sum,
                center_xyz=(round(pos[0], 3), round(pos[1], 3), round(pos[2], 3)),
                radius_m=float(zone_radius_m),
                close_views=(1 if is_close else 0),
                far_views=(0 if is_close else 1),
                last_visited_seq=max(0, int(step_seq)),
            )
            self._zone_meta[zid] = best_zone
            return zid

        n_tot = max(1, best_zone.close_views + best_zone.far_views)
        w = 1.0 / float(n_tot + 1)
        cx = best_zone.center_xyz[0] * (1.0 - w) + pos[0] * w
        cy = best_zone.center_xyz[1] * (1.0 - w) + pos[1] * w
        cz = best_zone.center_xyz[2] * (1.0 - w) + pos[2] * w
        best_zone.center_xyz = (round(cx, 3), round(cy, 3), round(cz, 3))
        if floor_id is not None and best_zone.floor_id is None:
            best_zone.floor_id = floor_id
        if clean_type and clean_type.lower() != "unknown":
            best_zone.zone_type = clean_type
        if clean_sum:
            best_zone.summary = clean_sum
        if is_close:
            best_zone.close_views += 1
        else:
            best_zone.far_views += 1
        best_zone.last_visited_seq = max(best_zone.last_visited_seq, int(step_seq))
        return best_zone.zone_id

    def zone_coverage_summary(
        self, robot_xyz: Sequence[float] | None = None
    ) -> list[dict[str, Any]]:
        """Summarize semantic functional zones and negative/close-up view coverage."""
        ref_xyz = None if robot_xyz is None else _finite_xyz(robot_xyz, "robot_xyz")
        rows: list[dict[str, Any]] = []
        for z in self._zone_meta.values():
            objs_here: list[str] = []
            for obj in self.graph.objects.values():
                meta = self._object_meta.get(obj.object_id)
                if meta is not None and meta.stale:
                    continue
                if abs(float(obj.world_center_xyz[2]) - float(z.center_xyz[2])) > self.same_floor_dz_m:
                    continue
                if math.hypot(
                    float(obj.world_center_xyz[0]) - z.center_xyz[0],
                    float(obj.world_center_xyz[1]) - z.center_xyz[1],
                ) <= float(z.radius_m) + 0.5:
                    objs_here.append(obj.label)
            cov_status = "inspected_closeup" if z.close_views >= 2 else "glimpsed"
            entry: dict[str, Any] = {
                "zone_id": z.zone_id,
                "floor_id": z.floor_id,
                "zone_type": z.zone_type,
                "status": cov_status,
                "close_views": z.close_views,
                "far_views": z.far_views,
                "center_xyz": [round(v, 2) for v in z.center_xyz],
                "objects": sorted(dict.fromkeys(objs_here))[:8],
            }
            if z.summary:
                entry["summary"] = z.summary
            if ref_xyz is not None:
                entry["distance_m"] = round(
                    float(np.linalg.norm(np.asarray(z.center_xyz) - np.asarray(ref_xyz))), 2
                )
            rows.append(entry)
        rows.sort(key=lambda r: float(r.get("distance_m", 0.0)))
        return rows

    def mark_object_stale(self, object_id: str, reason: str = "reobserved_absent") -> None:
        with self._lock:
            meta = self._object_meta.get(object_id)
            if meta is None:
                meta = ObjectEvidenceMeta(object_id=object_id, map_revision=self.map_revision)
                self._object_meta[object_id] = meta
            meta.stale = True
            meta.stale_reason = str(reason)

    def sync_poses(
        self,
        updated_poses: dict[str, np.ndarray],
        *,
        failure_invalidation_shift_m: float = 0.25,
        object_staleness_shift_m: float | None = None,
    ) -> dict[str, Any]:
        """在生产可重入锁保护下按后端回环位姿重投影场景图并推进 map_revision。"""
        with self._lock:
            return self._sync_poses_locked(
                updated_poses,
                failure_invalidation_shift_m=failure_invalidation_shift_m,
                object_staleness_shift_m=object_staleness_shift_m,
            )

    def _sync_poses_locked(
        self,
        updated_poses: dict[str, np.ndarray],
        *,
        failure_invalidation_shift_m: float = 0.25,
        object_staleness_shift_m: float | None = None,
    ) -> dict[str, Any]:
        """持有 self._lock 后的回环位姿重投影与失效清理实现。"""
        shifts_m: dict[str, float] = {}
        max_pose_delta = 0.0
        for kf_id, new_pose in updated_poses.items():
            old_pose = self.graph.keyframe_poses.get(kf_id)
            if old_pose is not None:
                arr_new = np.asarray(new_pose, dtype=np.float64)
                if arr_new.shape == (4, 4) and np.all(np.isfinite(arr_new)):
                    shifts_m[kf_id] = float(np.linalg.norm(arr_new[:3, 3] - old_pose[:3, 3]))
                    pose_delta = float(np.linalg.norm(arr_new - old_pose))
                    if pose_delta > max_pose_delta:
                        max_pose_delta = pose_delta

        if max_pose_delta <= 1e-9:
            return {
                "map_revision": self.map_revision,
                "changed": False,
                "max_shift_m": 0.0,
                "invalidated_failures": 0,
                "stale_objects": 0,
                "reproject_report": {"updated_keyframes": 0},
            }

        report = self.graph.reproject_from_poses(updated_poses)
        # Recompute multi-view fused object world centers from per-KF local observations
        for obj_id, obj in self.graph.objects.items():
            meta = self._object_meta.get(obj_id)
            if meta is not None and len(meta.keyframe_local_obs) >= 2:
                reproj_pts: list[np.ndarray] = []
                for kid, lxyz in meta.keyframe_local_obs.items():
                    kp = self.graph.keyframe_poses.get(kid)
                    if kp is not None:
                        reproj_pts.append((kp @ np.array([lxyz[0], lxyz[1], lxyz[2], 1.0]))[:3])
                if reproj_pts:
                    mean_w = np.mean(np.vstack(reproj_pts), axis=0)
                    obj.world_center_xyz = (float(mean_w[0]), float(mean_w[1]), float(mean_w[2]))
            if meta is not None and meta.keyframe_verified_obs:
                for kid, item in list(meta.keyframe_verified_obs.items()):
                    klbl = item[0]
                    kprod = (
                        normalize_producer(item[2])
                        if len(item) >= 3
                        else "unknown"
                    )
                    if kid in meta.keyframe_local_obs and kid in self.graph.keyframe_poses:
                        kp_k = self.graph.keyframe_poses[kid]
                        lk = meta.keyframe_local_obs[kid]
                        wk = (kp_k @ np.array([lk[0], lk[1], lk[2], 1.0]))[:3]
                        meta.keyframe_verified_obs[kid] = (
                            klbl,
                            (float(wk[0]), float(wk[1]), float(wk[2])),
                            kprod,
                        )
            if (
                meta is not None
                and meta.last_observed_keyframe_id
                and meta.last_observed_keyframe_id in meta.keyframe_local_obs
                and meta.last_observed_keyframe_id in self.graph.keyframe_poses
            ):
                kp_last = self.graph.keyframe_poses[meta.last_observed_keyframe_id]
                l_last = meta.keyframe_local_obs[meta.last_observed_keyframe_id]
                w_last = (kp_last @ np.array([l_last[0], l_last[1], l_last[2], 1.0]))[:3]
                meta.last_verified_world_xyz = (float(w_last[0]), float(w_last[1]), float(w_last[2]))
        self.map_revision += 1

        max_effective_shift = max(shifts_m.values(), default=0.0)
        invalidated_failures = 0
        for rec in self._attempts:
            if rec.stale or not rec.is_geographic_failure:
                continue
            eff_shift = 0.0
            if rec.keyframe_id and rec.keyframe_id in self.graph.keyframe_poses:
                if rec.anchor_local_xyz is not None:
                    kf_pose = self.graph.keyframe_poses[rec.keyframe_id]
                    local_h = np.array(
                        [rec.anchor_local_xyz[0], rec.anchor_local_xyz[1], rec.anchor_local_xyz[2], 1.0],
                        dtype=np.float64,
                    )
                    reproj = (kf_pose @ local_h)[:3]
                    orig = np.asarray(rec.recorded_goal_xyz or rec.goal_xyz, dtype=np.float64)
                    eff_shift = float(np.linalg.norm(reproj - orig))
                    rec.goal_xyz = (float(reproj[0]), float(reproj[1]), float(reproj[2]))
                else:
                    eff_shift = shifts_m.get(rec.keyframe_id, 0.0)
            if eff_shift > max_effective_shift:
                max_effective_shift = eff_shift
            if eff_shift >= failure_invalidation_shift_m:
                rec.stale = True
                invalidated_failures += 1

        stale_objects = 0
        if object_staleness_shift_m is not None:
            for obj_id, obj in self.graph.objects.items():
                meta = self._object_meta.get(obj_id)
                if meta is not None and meta.recorded_world_xyz is not None:
                    obj_shift = float(
                        np.linalg.norm(
                            np.asarray(obj.world_center_xyz, dtype=np.float64)
                            - np.asarray(meta.recorded_world_xyz, dtype=np.float64)
                        )
                    )
                else:
                    obj_shift = shifts_m.get(obj.anchor_keyframe_id, 0.0)
                if obj_shift >= object_staleness_shift_m:
                    self.mark_object_stale(obj_id, reason="loop_shift_exceeded")
                    stale_objects += 1

        return {
            "map_revision": self.map_revision,
            "changed": True,
            "max_shift_m": max_effective_shift,
            "invalidated_failures": invalidated_failures,
            "stale_objects": stale_objects,
            "reproject_report": report,
        }

    def record_room_visit(self, room_id: str) -> None:
        if room_id:
            self._room_visits[room_id] = self._room_visits.get(room_id, 0) + 1

    def record_attempt(
        self,
        action: str,
        goal_xyz: Sequence[float],
        outcome: str,
        *,
        reason: str = "",
        floor_id: str | None = None,
        room_id: str | None = None,
        keyframe_id: str | None = None,
        radius_m: float | None = None,
        wall_s: float | None = None,
        blocks_location: bool | None = None,
    ) -> AttemptRecord:
        """Append an attempt to the ledger and track repeat geographic failures."""
        xyz = _finite_xyz(goal_xyz, "goal_xyz")
        eff_radius = (
            self.default_blacklist_radius_m if radius_m is None else float(radius_m)
        )
        prior_matches = self.match_blacklist(xyz, floor_id=floor_id, radius_m=eff_radius)

        anchor_local_xyz: tuple[float, float, float] | None = None
        if keyframe_id and keyframe_id in self.graph.keyframe_poses:
            kf_pose = self.graph.keyframe_poses[keyframe_id]
            try:
                inv_pose = np.linalg.inv(kf_pose)
                local_pt = (inv_pose @ np.array([xyz[0], xyz[1], xyz[2], 1.0], dtype=np.float64))[:3]
                if np.all(np.isfinite(local_pt)):
                    anchor_local_xyz = (float(local_pt[0]), float(local_pt[1]), float(local_pt[2]))
            except np.linalg.LinAlgError:
                anchor_local_xyz = None

        att_seq = self._next_attempt_seq
        self._next_attempt_seq += 1
        rec = AttemptRecord(
            attempt_id=f"att_{att_seq:04d}",
            action=str(action),
            goal_xyz=xyz,
            outcome=str(outcome).lower(),
            reason=str(reason),
            floor_id=floor_id,
            room_id=room_id,
            keyframe_id=keyframe_id,
            map_revision=self.map_revision,
            wall_s=(time.time() if wall_s is None else float(wall_s)),
            radius_m=eff_radius,
            stale=False,
            anchor_local_xyz=anchor_local_xyz,
            recorded_goal_xyz=xyz,
            blocks_location=blocks_location,
        )
        if rec.is_geographic_failure and prior_matches:
            self._repeat_failure_attempts += 1
        self._attempts.append(rec)
        return rec

    def match_blacklist(
        self,
        goal_xyz: Sequence[float],
        *,
        floor_id: str | None = None,
        radius_m: float | None = None,
    ) -> list[AttemptRecord]:
        """Return active geographic failure records overlapping a proposed goal location."""
        xyz = _finite_xyz(goal_xyz, "goal_xyz")
        matches: list[AttemptRecord] = []
        for rec in self._attempts:
            if rec.stale or not rec.is_geographic_failure:
                continue
            if floor_id is not None and rec.floor_id is not None and rec.floor_id != floor_id:
                continue
            if abs(xyz[2] - rec.goal_xyz[2]) > self.same_floor_dz_m:
                continue
            limit = max(rec.radius_m, 0.0 if radius_m is None else float(radius_m))
            if _xy_dist(xyz, rec.goal_xyz) <= limit:
                matches.append(rec)
        return matches

    def filter_candidates(
        self,
        candidates: Iterable[dict[str, Any]],
        *,
        floor_id: str | None = None,
        radius_m: float | None = None,
        default_z: float = 0.0,
    ) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        """Split candidate goals into (allowed, blacklisted) using the failure ledger."""
        allowed: list[dict[str, Any]] = []
        blocked: list[dict[str, Any]] = []
        for cand in candidates:
            xyz = cand.get("xyz") or cand.get("goal_xyz_m") or cand.get("center_xyz")
            if xyz is None:
                xy = cand.get("xy")
                if isinstance(xy, (list, tuple)) and len(xy) >= 2:
                    xyz = [float(xy[0]), float(xy[1]), float(cand.get("z", default_z))]
            if xyz is None:
                allowed.append(dict(cand))
                continue
            hits = self.match_blacklist(xyz, floor_id=floor_id, radius_m=radius_m)
            item = dict(cand)
            if hits:
                item["blacklisted"] = True
                item["blacklist_hits"] = len(hits)
                item["last_failure_reason"] = hits[-1].reason or hits[-1].outcome
                blocked.append(item)
            else:
                item["blacklisted"] = False
                allowed.append(item)
        return allowed, blocked

    # ------------------------------------------------------------------
    # Diagnostics & Persistence
    # ------------------------------------------------------------------

    def diagnostic_metrics(self) -> dict[str, Any]:
        """Compute compact memory & failure-governance diagnostic counters."""
        l0_json = json.dumps(self.l0_global_topology(), ensure_ascii=False, separators=(",", ":"))
        total_attempts = len(self._attempts)
        total_failures = sum(1 for r in self._attempts if r.is_failure)
        geo_failures = sum(1 for r in self._attempts if r.is_geographic_failure)
        active_failures = sum(1 for r in self._attempts if r.is_geographic_failure and not r.stale)
        stale_failures = sum(1 for r in self._attempts if r.is_geographic_failure and r.stale)
        total_visits = sum(self._room_visits.values())
        extra_revisits = sum(max(0, c - 1) for c in self._room_visits.values())
        return {
            "map_revision": self.map_revision,
            "l0_bytes": len(l0_json.encode("utf-8")),
            "rooms": len(self.graph.rooms),
            "objects_total": len(self.graph.objects),
            "objects_stale": sum(1 for m in self._object_meta.values() if m.stale),
            "total_attempts": total_attempts,
            "total_failures": total_failures,
            "geographic_failures": geo_failures,
            "active_blacklist_count": active_failures,
            "stale_failures": stale_failures,
            "repeat_failure_attempts": self._repeat_failure_attempts,
            "repeat_failure_rate": (
                round(self._repeat_failure_attempts / geo_failures, 4)
                if geo_failures > 0
                else 0.0
            ),
            "revisit_waste_rate": (
                round(extra_revisits / total_visits, 4) if total_visits > 0 else 0.0
            ),
            "premature_stop_rejects": self._premature_stop_rejects,
            "stale_belief_rejects": self._stale_belief_rejects,
        }

    def to_dict(self) -> dict[str, Any]:
        out_dict = {
            "schema": MEMORY_SCHEMA,
            "map_id": self.map_id,
            "map_revision": self.map_revision,
            "default_blacklist_radius_m": self.default_blacklist_radius_m,
            "default_stop_radius_m": self.default_stop_radius_m,
            "same_floor_dz_m": self.same_floor_dz_m,
            "scene_graph": self.graph.to_dict(),
            "attempts": [rec.to_dict() for rec in self._attempts],
            "object_meta": {oid: meta.to_dict() for oid, meta in self._object_meta.items()},
            "keyframe_meta": {kid: kmeta.to_dict() for kid, kmeta in self._keyframe_meta.items()},
            "room_visits": dict(self._room_visits),
            "counters": {
                "repeat_failure_attempts": self._repeat_failure_attempts,
                "premature_stop_rejects": self._premature_stop_rejects,
                "stale_belief_rejects": self._stale_belief_rejects,
                "next_step_seq": self._next_step_seq,
                "next_object_seq": self._next_object_seq,
                "next_attempt_seq": self._next_attempt_seq,
                "next_zone_seq": self._next_zone_seq,
            },
        }
        if self._zone_meta:
            out_dict["zone_meta"] = {
                zid: zmeta.to_dict() for zid, zmeta in self._zone_meta.items()
            }
        if self._dynamic_quarantines:
            out_dict["dynamic_quarantines"] = [
                {
                    **rec.to_dict(),
                    "voxel_size_m": vox_m,
                }
                for rec, vox_m in self._dynamic_quarantines.values()
            ]
        return out_dict

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> HierarchicalMemoryStore:
        if data.get("schema") != MEMORY_SCHEMA:
            raise ValueError(f"unsupported memory schema: {data.get('schema')!r}")
        graph = KeyframeSceneGraph.from_dict(data["scene_graph"])
        store = cls(
            graph,
            map_revision=int(data.get("map_revision", 0)),
            default_blacklist_radius_m=float(data.get("default_blacklist_radius_m", 0.65)),
            default_stop_radius_m=float(data.get("default_stop_radius_m", 1.5)),
            same_floor_dz_m=float(data.get("same_floor_dz_m", 1.0)),
            map_id=data.get("map_id"),
        )
        store._attempts = [AttemptRecord.from_dict(r) for r in data.get("attempts", [])]
        store._object_meta = {
            str(k): ObjectEvidenceMeta.from_dict(v)
            for k, v in data.get("object_meta", {}).items()
        }
        store._keyframe_meta = {
            str(k): KeyframeRichMeta.from_dict(v)
            for k, v in data.get("keyframe_meta", {}).items()
        }
        store._zone_meta = {
            str(k): ZoneCoverageMeta.from_dict(v)
            for k, v in data.get("zone_meta", {}).items()
        }
        store._room_visits = {
            str(k): int(v) for k, v in data.get("room_visits", {}).items()
        }
        counters = data.get("counters", {})
        store._repeat_failure_attempts = int(counters.get("repeat_failure_attempts", 0))
        store._premature_stop_rejects = int(counters.get("premature_stop_rejects", 0))
        store._stale_belief_rejects = int(counters.get("stale_belief_rejects", 0))
        store._next_step_seq = int(counters.get("next_step_seq", len(graph.keyframe_poses) + 1))
        store._next_object_seq = int(counters.get("next_object_seq", len(graph.objects) + 1))
        store._next_attempt_seq = int(counters.get("next_attempt_seq", len(store._attempts) + 1))
        store._next_zone_seq = int(counters.get("next_zone_seq", len(store._zone_meta) + 1))
        for q_row in data.get("dynamic_quarantines", ()):
            rec = DynamicTrackTagRecord(
                track_id=int(q_row["track_id"]),
                stamp_ns=int(q_row["stamp_ns"]),
                lifecycle=str(q_row.get("lifecycle", "unknown")),
                center_xyz=q_row["center_xyz"],
                velocity_xyz=q_row.get("velocity_xyz", (0.0, 0.0, 0.0)),
                extent_xyz=q_row.get("extent_xyz", (0.5, 0.5, 1.0)),
                occupied_voxel_keys=q_row.get("occupied_voxel_keys", ()),
                semantic_label=str(q_row.get("semantic_label", "dynamic_unknown")),
                label_confidence=float(q_row.get("label_confidence", 0.0)),
                quarantine_from_static_memory=bool(q_row.get("quarantine_from_static_memory", True)),
            )
            vox_m = q_row.get("voxel_size_m")
            store.register_dynamic_quarantine(
                [rec],
                voxel_size_m=(float(vox_m) if vox_m is not None else None),
            )
        return store

    def save(self, path: str | Path) -> Path:
        out = Path(path)
        atomic_write_json(out, self.to_dict())
        return out

    @classmethod
    def load(cls, path: str | Path) -> HierarchicalMemoryStore:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
