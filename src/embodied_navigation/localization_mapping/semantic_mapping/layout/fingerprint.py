"""从同版房间及永久几何生成供重定位粗搜的部分观测描述。"""

from __future__ import annotations

from itertools import combinations
import math

import numpy as np

from .geometry import ring_area
from .models import AnchorConstellation, AnchorLandmark, LayoutSnapshot, Room, RoomFingerprint


def _boundary_distance(point, ring):
    a = np.asarray(ring)
    edges = np.roll(a, -1, axis=0) - a
    length2 = np.sum(edges * edges, axis=1)
    t = np.divide(np.sum((point - a) * edges, axis=1), length2,
                  out=np.zeros_like(length2, dtype=float), where=length2 > 0)
    return np.min(np.linalg.norm(point - a - edges * np.clip(t, 0, 1)[:, None], axis=1))


def anchor_constellation(snapshot: LayoutSnapshot, room: Room) -> AnchorConstellation:
    """按房间的实测轮廓选择墙面，以及已证实位于室内的持久大件。"""
    anchors = []
    for wall in snapshot.walls:
        face = wall.face
        patches = wall.patches or ((face,) if face else ())
        if (wall.floor_id != room.floor_id or not patches or
                any(p.map_role != "permanent" or p.boundary_source == "bounds_only" for p in patches)):
            continue
        start, end = np.asarray(wall.start_xy), np.asarray(wall.end_xy)
        xy = (start + end) / 2
        if all(_boundary_distance(xy, ring) > 0.25 for ring in (room.outer_xy, *room.holes_xy)):
            continue
        length = float(np.linalg.norm(end - start))
        center = (*map(float, xy), (wall.z_min_m + wall.z_max_m) / 2)
        anchors.append(AnchorLandmark(
            wall.wall_id, center, (face.normal_W,), (length, 0., wall.z_max_m - wall.z_min_m),
            face.plane_cov if len(patches) == 1 else None, wall.evidence_refs,
            max(p.first_ns for p in patches), None, "wall",
        ))
    inside = {r.subject_id for r in snapshot.relations if r.predicate == "inside_room"
              and r.certainty == "confirmed" and r.object_id == room.room_id}
    for obj in snapshot.objects:
        if (obj.visible_extent_only or obj.entity_id not in inside or max(obj.half_axes_m) < 0.35
                or len(set(obj.capture_ids)) < 2 or obj.map_role not in ("permanent", "semi_static_aux")):
            continue
        axes = np.asarray(obj.T_W_object)[:3, :3].T
        anchors.append(AnchorLandmark(
            obj.entity_id, obj.center_W,
            tuple(tuple(map(float, axis)) for axis, observable in zip(axes, obj.orientation_observable) if observable),
            tuple(2 * v for v in obj.half_axes_m), None, obj.evidence_refs,
            obj.first_ns, obj.valid_until_ns, obj.map_role,
        ))
    return AnchorConstellation(room.room_id, snapshot.snapshot_key,
                               tuple(sorted(anchors, key=lambda a: a.anchor_id)))


def room_fingerprint(snapshot: LayoutSnapshot, room: Room) -> RoomFingerprint:
    """墙夹角、边长比及成对锚距均不受地图水平刚性重投影影响。"""
    anchors = anchor_constellation(snapshot, room).anchors
    normals = [np.asarray(a.axes_W[0]) for a in anchors if a.source_kind == "wall"]
    angles = sorted(math.acos(np.clip(abs(float(a @ b)), 0, 1)) for a, b in combinations(normals, 2))
    polygon = np.asarray(room.outer_xy)
    center = polygon.mean(axis=0)
    edges = np.roll(polygon, -1, axis=0) - polygon
    axis = edges[np.argmax(np.linalg.norm(edges, axis=1))]
    axis = axis / np.linalg.norm(axis)
    basis = np.column_stack((axis, (-axis[1], axis[0])))
    spans = np.ptp(polygon @ basis, axis=0)
    doors = tuple(tuple(map(float, (np.asarray(d.center_xy) - center) @ basis))
                  for d in snapshot.doors if d.doorway_id in room.doorway_ids)
    pairs = list(combinations((a.center_W for a in anchors), 2))
    area = ring_area(room.outer_xy) - sum(ring_area(h) for h in room.holes_xy)
    def local_ring(ring):
        return tuple(tuple(map(float, p)) for p in (np.asarray(ring) - center) @ basis)

    return RoomFingerprint(room.room_id, snapshot.snapshot_key, tuple(angles), doors,
                           float(max(spans) / min(spans)),
                           tuple(sorted(math.dist(a, b) for a, b in pairs)),
                           tuple(sorted(abs(a[2] - b[2]) for a, b in pairs)), area, local_ring(room.outer_xy),
                           tuple(local_ring(h) for h in room.holes_xy))
