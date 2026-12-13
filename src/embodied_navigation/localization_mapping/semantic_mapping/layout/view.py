"""在单次提交前缀上组合布局、关系与房门身份，并原子发布。"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
import math
from threading import RLock
from typing import Mapping, Optional

from . import fingerprint
from .digest import compact_digest
from .geometry import crosses_doorway, point_in_room, point_in_polygon
from .models import LayoutSnapshot, SnapshotKey, TargetResolution, UnifiedMapView, VerifiedMapSnapshotLike
from .partition import partition_layout
from .relations import RelationIndex
from .surfaces import derive_surfaces


@dataclass(frozen=True)
class Layout25DView(LayoutSnapshot):
    """几何、ID、关系与原始测量均固定在同一个切片。"""

    source_snapshot: Optional[VerifiedMapSnapshotLike] = field(default=None, repr=False, compare=False)
    layers: tuple = field(default=(), repr=False, compare=False)

    def relation_subject_ids(self, predicate, object_id=None):
        """返回同版已确认关系的主语键，供实例召回在截断前连接。"""
        return tuple(sorted({r.subject_id for r in self.relations if r.certainty == "confirmed"
                             and r.predicate == predicate and (not object_id or r.object_id == object_id)}))

    def room_at(self, xyz):
        heights = {f.floor_id: f.z_m for f in self.floors if f.z_m <= xyz[2] + 0.12}
        candidates = (r for r in self.rooms if r.floor_id in heights and point_in_room(xyz[:2], r))
        return max(candidates, key=lambda r: heights[r.floor_id], default=None)

    def resolve_target(self, ref, snapshot) -> TargetResolution:
        """依当前观察侧选取实测站位，将路径可达性留给同版规划器。"""
        key = getattr(snapshot, "key", getattr(snapshot, "snapshot_key", snapshot))
        args = ref if isinstance(ref, Mapping) else {"id": ref}
        selectors = [k for k in ("doorway_id", "room_id", "object_id", "id") if k in args]
        selector = selectors[0] if len(selectors) == 1 else None
        target = args[selector] if selector else ""

        def result(status, reason, **fields):
            return TargetResolution(target, status, reason, snapshot_key=self.snapshot_key, **fields)

        if SnapshotKey.from_key(key) != self.snapshot_key:
            return result("stale", "snapshot_key_changed")
        if selector is None or not isinstance(target, str):
            return result("unknown", "invalid_target_reference")
        aliases = {m.old_id: m.new_ids for m in self.id_migrations} if selector in ("id", "room_id") else {}
        if target in aliases:
            pending, resolved = [target], set()
            while pending:
                item = pending.pop()
                if item in aliases:
                    pending.extend(aliases[item])
                else:
                    resolved.add(item)
            if len(resolved) != 1:
                return result("stale", "target_split", aliases=tuple(sorted(resolved)))
            target = resolved.pop()
        for d in self.doors:
            if selector not in ("id", "doorway_id") or d.doorway_id != target:
                continue
            near, far, opposite = d.near_anchor, d.far_anchor, d.to_room
            start = args.get("start")
            if start is not None and d.to_room:
                room = self.room_at(start)
                side = sum((p - c) * n for p, c, n in zip(start[:2], d.center_xy, d.normal_xy))
                if (room is not None and room.room_id == d.to_room) or (room is None and side > 0):
                    near, far, opposite = far, near, d.from_room
            cross = args.get("intent", "approach") == "cross"
            far_known = opposite is not None and far is not None
            goal = far if cross and far_known else near
            fields = dict(near_anchor=near, far_anchor=far, evidence_refs=d.evidence_refs,
                          candidates_xyz=(goal,) if goal is not None else ())
            if goal is None or near is None:
                return result("unknown", "no_observed_stance", **fields)
            if cross and not far_known:
                return result("approach_only", "far_side_unknown", **fields)
            return result("resolved", "cross" if cross else "approach", **fields)
        for room in self.rooms:
            if selector in ("id", "room_id") and room.room_id == target:
                ok = bool(room.standing_xyz)
                return result("resolved" if ok else "unknown", "room" if ok else "no_observed_stance",
                              candidates_xyz=room.standing_xyz, evidence_refs=room.evidence_refs)
        for obj in self.objects:
            if selector in ("id", "object_id") and obj.entity_id == target:
                rooms = {r.object_id for r in self.relations if r.subject_id == target
                         and r.predicate == "inside_room" and r.certainty == "confirmed"}
                stances = (p for r in self.rooms if r.floor_id == obj.floor_id
                           and (not rooms or r.room_id in rooms) for p in r.standing_xyz
                           if not point_in_polygon(p[:2], obj.footprint_xy))
                candidates = tuple(sorted(stances, key=lambda p: math.dist(p[:2], obj.center_W[:2]))[:8])
                return result("resolved" if candidates else "unknown",
                              "object" if candidates else "no_observed_stance",
                              candidates_xyz=candidates, evidence_refs=obj.evidence_refs,
                              object_center_W=obj.center_W, footprint_xy=obj.footprint_xy)
        return result("unknown", "target_absent")

    def doorway_crossed(self, target, start, end):
        """用签发站位的原切片复核有向穿门，排除另层或门垛外的绕路。"""
        if (target.snapshot_key != self.snapshot_key or target.near_anchor is None
                or target.far_anchor is None or target.reason != "cross"):
            return False
        door = next((d for d in self.doors if d.doorway_id == target.target_id), None)
        if door is None:
            return False
        floor_z = target.near_anchor[2]
        lintel = min((w.z_max_m for w in self.walls if w.wall_id in door.jamb_ids), default=floor_z + 1.65)
        if any(len(p) != 3 or not floor_z - 0.12 <= p[2] <= lintel for p in (start, end)):
            return False
        tx, ty = -door.normal_xy[1] * door.width_m / 2, door.normal_xy[0] * door.width_m / 2
        x, y = door.center_xy
        return crosses_doorway(start, end, ((x-tx, y-ty), (x+tx, y+ty)), target.near_anchor, target.far_anchor)

    def anchor_constellation(self, room_id):
        return fingerprint.anchor_constellation(self, self._room(room_id))

    def room_fingerprint(self, room_id):
        return fingerprint.room_fingerprint(self, self._room(room_id))

    def _room(self, room_id):
        for room in self.rooms:
            if room.room_id == room_id:
                return room
        raise KeyError(room_id)

    def compact_digest(self, max_bytes=5600, **filters):
        return compact_digest(self, max_bytes, **filters)


def _build(snapshot, previous, index):
    key = SnapshotKey.from_key(snapshot.key)
    geometry = derive_surfaces(snapshot)
    partition = partition_layout(snapshot, geometry.floors, geometry.walls, geometry.objects, previous=previous)
    relations = index.update(geometry, partition.rooms, partition.doors, key)
    view = Layout25DView(key, snapshot.frame_id, geometry.floors, geometry.walls,
                         geometry.support_surfaces, geometry.stairs, geometry.objects, partition.doors,
                         partition.rooms, relations, partition.id_migrations, snapshot, partition.layers)
    return view, partition


def layout(snapshot: VerifiedMapSnapshotLike) -> Layout25DView:
    """从独立的已提交切片冷建一版布局。"""
    return _build(snapshot, None, RelationIndex())[0]


def _generation(key):
    return key.map_id, key.session_id, key.epoch, key.config_digest


def _same_layout_inputs(old, new):
    """相同时间和修订下，核心共享全部只读测量时，纯日志追加可复用几何。"""
    return (old.key.as_of_ns == new.key.as_of_ns and old.key.pose_revision == new.key.pose_revision
            and old.frame_id == new.frame_id and getattr(old, "clock_id", None) == getattr(new, "clock_id", None)
            and old.voxel_m == new.voxel_m
            and tuple(old.grid_origin_W) == tuple(new.grid_origin_W)
            and all(getattr(old, n, None) is getattr(new, n, None)
                    for n in ("anchors", "surfaces", "objects", "voxels", "rays", "dynamic_tracks", "coverage")))


class LayoutHistory:
    """以完整身份缓存不可变视图，历史物化不改动实时版本的 ID 与空间索引。"""

    def __init__(self, map_source: Optional[UnifiedMapView] = None):
        self._source = map_source
        self._published = {}
        self._historical = {}
        self._head = None
        self._index = RelationIndex()
        self._lock = RLock()

    def _materialize(self, snapshot, live):
        key = SnapshotKey.from_key(snapshot.key)
        if not live:
            if key in self._published:
                return self._published[key][0]
            if key not in self._historical:
                valid = (k for k in self._published if _generation(k) == _generation(key)
                         and k.end_offset <= key.end_offset and k.as_of_ns <= key.as_of_ns
                         and k.pose_revision <= key.pose_revision)
                prior = max(valid, key=lambda k: (k.end_offset, k.pose_revision, k.as_of_ns), default=None)
                previous = self._published[prior][1] if prior is not None else None
                self._historical[key] = _build(snapshot, previous, RelationIndex())[0]
            return self._historical[key]
        if key == self._head:
            return self._published[key][0]
        same = self._head is not None and _generation(key) == _generation(self._head)
        previous = self._published[self._head][1] if same else None
        if same and (key.end_offset < self._head.end_offset or key.as_of_ns < self._head.as_of_ns
                     or key.pose_revision < self._head.pose_revision):
            raise ValueError("out_of_order_layout_publication")
        if not same:
            self._index = RelationIndex()
        elif _same_layout_inputs(self._published[self._head][0].source_snapshot, snapshot):
            old = self._published[self._head][0]
            view = replace(old, snapshot_key=key, source_snapshot=snapshot)
            self._published[key] = view, previous
            self._head = key
            return view
        try:
            version = _build(snapshot, previous, self._index)
        except Exception:
            # 计算中断时丢弃可能已局部更新的索引，重试从同版实测对象重建。
            self._index = RelationIndex()
            raise
        self._published[key] = version
        self._head = key
        return version[0]

    def publish(self, snapshot: VerifiedMapSnapshotLike):
        """生产者按日志提交顺序发布，新代际启用独立的房门地址空间。"""
        with self._lock:
            return self._materialize(snapshot, True)

    def latest(self):
        with self._lock:
            if self._source is not None:
                return self._materialize(self._source.latest(), True)
            if self._head is None:
                raise LookupError("layout_unavailable")
            return self._published[self._head][0]

    def slice(self, as_of_ns: int, pose_revision: int, *, end_offset: Optional[int] = None):
        with self._lock:
            if self._source is not None:
                snapshot = self._source.slice(as_of_ns, pose_revision, end_offset=end_offset)
                return self._materialize(snapshot, False)
            keys = [k for k in self._published if self._head and _generation(k) == _generation(self._head)
                    and k.as_of_ns == as_of_ns and k.pose_revision == pose_revision
                    and (end_offset is None or k.end_offset == end_offset)]
            if not keys:
                raise LookupError("layout_slice_unavailable")
            return self._published[max(keys, key=lambda k: k.end_offset)][0]
