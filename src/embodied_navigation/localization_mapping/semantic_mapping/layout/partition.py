"""联合切断同层门截面，以有限观测域的真实轮廓维持房门身份。"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, replace
from types import MappingProxyType

import numpy as np
from scipy import ndimage

from .doorways import find_openings
from .geometry import anchor_poses, ring_area
from .models import Doorway, IdMigration, Room
from .skeleton import build_layer, frozen_array, polygon_mask, polygon_window, segment_cells, world_rays


def _rings(mask, grid, cut):
    """沿格子的有向外缘追踪闭环，保留凹角、空洞和角接触。"""
    padded = np.pad(mask, 1)
    sides = ((padded[:-2, 1:-1], (0, 0), (1, 0)), (padded[1:-1, 2:], (1, 0), (1, 1)),
             (padded[2:, 1:-1], (1, 1), (0, 1)), (padded[1:-1, :-2], (0, 1), (0, 0)))
    edges = defaultdict(dict)
    unknown = defaultdict(list)
    blocked = np.pad(cut, 1)
    neighboring_cut = (blocked[:-2, 1:-1], blocked[1:-1, 2:], blocked[2:, 1:-1], blocked[1:-1, :-2])
    for direction, (neighbor, start, end) in enumerate(sides):
        for y, x in zip(*np.nonzero(mask & ~neighbor)):
            edges[x + start[0], y + start[1]][direction] = (x + end[0], y + end[1])
            if not neighboring_cut[direction][y, x]:
                coord, axis = ((y + start[1], x) if direction % 2 == 0 else (x + start[0], y))
                unknown[direction, coord].append(axis)
    rings = []
    while edges:
        start = next(iter(edges))
        path = [start]
        pos = start
        d = next(iter(edges[pos]))
        while True:
            following = edges[pos].pop(d)
            if not edges[pos]:
                del edges[pos]
            if following == start:
                break
            choices = edges[following]
            nxt = next((d + delta) % 4 for delta in (1, 0, -1, 2) if (d + delta) % 4 in choices)
            if nxt != d:
                path.append(following)
            pos, d = following, nxt
        # 起点也是边中点时剔除它，避免跨版本轮廓的伪拐角。
        if len(path) >= 3 and (path[-1][0] == path[0][0] == path[1][0] or
                               path[-1][1] == path[0][1] == path[1][1]):
            path.pop(0)
        points = np.asarray(path) * grid.step + grid.origin_xy
        rings.append(tuple(map(tuple, points)))
    rings.sort(key=ring_area, reverse=True)
    segments = []
    for (direction, key), positions in unknown.items():
        pos = np.sort(positions)
        for run in np.split(pos, np.flatnonzero(np.diff(pos) != 1) + 1):
            ends = [[run[0], key], [run[-1] + 1, key]]
            points = np.asarray(ends) if direction % 2 == 0 else np.asarray(ends)[:, ::-1]
            segments.append(tuple(map(tuple, points * grid.step + grid.origin_xy)))
    return rings[0], tuple(rings[1:]), tuple(segments)


def _stances(layer, mask):
    y, x = np.nonzero(mask & layer.walkable)
    if len(x) == 0:
        return ()
    points = layer.grid.centers(np.column_stack((x, y)))
    boundary_clearance = ndimage.distance_transform_edt(mask & ~layer.blocked)[y, x]
    order = np.argsort(-boundary_clearance, kind='stable')
    selected = []
    for i in order:
        point = points[i]
        if all(np.linalg.norm(point - prior) > 0.65 for prior in selected):
            selected.append(point)
            if len(selected) == 8:
                break
    return tuple((x, y, layer.z_m) for x, y in selected)


def _component_rooms(layer, floor, doors):
    cut = layer.wall.copy()
    for door in doors:
        cells = segment_cells(layer.grid, *door.endpoints)
        cut[cells[:, 1], cells[:, 0]] = True
    # 家具占据不从结构房间扣除；其足迹只从可站立域扣除。
    labels, count = ndimage.label(layer.structural_domain & ~cut)
    room_data = []
    sources = defaultdict(list)
    for face in floor.patches:
        window, area = polygon_window(layer.grid, face.outer_xyz, face.holes_xyz)
        for label in np.unique(labels[window][area]):
            if label:
                sources[label].append(face)
    for i in range(1, count + 1):
        mask = labels == i
        if mask.sum() * layer.grid.step ** 2 < 0.35:
            continue
        outer, holes, open_edges = _rings(mask, layer.grid, cut)
        inside = sources[i]
        anchors = tuple(sorted({f.anchor_id for f in inside}))
        refs = tuple(dict.fromkeys(ref for f in inside for ref in f.evidence_refs))
        spans = np.ptp(np.asarray(outer), axis=0)
        corridor = max(spans) / max(min(spans), layer.grid.step) >= 2.8
        room = Room('', floor.floor_id, outer, holes, 'corridor' if corridor else 'room',
                    anchor_ids=anchors, standing_xyz=_stances(layer, mask), evidence_refs=refs,
                    unknown_segments_xy=open_edges)
        room_data.append((room, i, mask))
    return labels, room_data


def _reprojection(room, old_poses, poses):
    shared = next((aid for aid in room.anchor_ids if aid in old_poses and aid in poses), None)
    return poses[shared] @ np.linalg.inv(old_poses[shared]) if shared else None


def _old_mask(room, old_z, grid, old_poses, poses):
    # 只使用房间确实观测到且新旧版均有位姿的共同锚，支持跨格重投影。
    delta = _reprojection(room, old_poses, poses)
    if delta is None:
        return polygon_mask(grid, room.outer_xy, room.holes_xy)
    def transform(ring):
        points = np.column_stack((ring, np.full(len(ring), old_z)))
        return (points @ delta[:3, :3].T + delta[:3, 3])[:, :2]
    return polygon_mask(grid, transform(room.outer_xy), tuple(map(transform, room.holes_xy)))


def _previous_floor(layer, previous, poses, used):
    """新低层出现或世界高度随修订改变时，依测量来源与锚局部高度找同层前驱。"""
    if previous is None:
        return None
    now = set(layer.floor_sources)
    choices = []
    for old in previous.layers:
        if old.floor_id in used:
            continue
        before = set(old.floor_sources)
        common = now & before
        anchors = {aid for aid, _ in now} & {aid for aid, _ in before}
        aid = next((a for a in sorted(anchors) if a in previous.poses and a in poses), None)
        z = old.z_m
        if aid is not None:
            transform = poses[aid] @ np.linalg.inv(previous.poses[aid])
            center = old.grid.centers(np.array(old.grid.shape[::-1]) / 2)
            z = (transform @ (*center, old.z_m, 1))[2]
        dz = abs(z - layer.z_m)
        if dz <= 0.20:
            choices.append((-len(common), dz, old.floor_id))
    return min(choices)[2] if choices else None


def _room_ids(previous, old_floor_id, layer, data, poses, next_id):
    parents = defaultdict(list)
    children = defaultdict(list)
    old = (r for r in previous.rooms if r.floor_id == old_floor_id) if previous else ()
    for prior in old:
        old_layer = next(l for l in previous.layers if l.floor_id == prior.floor_id)
        mask = _old_mask(prior, old_layer.z_m, layer.grid, previous.poses, poses)
        old_count = int(np.count_nonzero(mask))
        for _, n, new_mask in data:
            common = int(np.count_nonzero(mask & new_mask))
            smaller = min(old_count, int(np.count_nonzero(new_mask)))
            if smaller and common >= 0.55 * smaller and common * layer.grid.step ** 2 >= 0.30:
                children[prior.room_id].append(n)
                parents[n].append(prior.room_id)
    rooms, lookup, migrations = [], {}, []
    for room, n, _ in data:
        inherit = [rid for rid in parents[n] if len(children[rid]) == 1]
        if inherit:
            rid = min(inherit, key=lambda name: int(name[1:]))
        else:
            rid = f'R{next_id}'
            next_id += 1
        lookup[n] = rid
        rooms.append(replace(room, room_id=rid))
    for rid, ns in children.items():
        ids = tuple(lookup[n] for n in ns)
        if ids != (rid,):
            migrations.append(IdMigration(rid, ids, 'split' if len(ids) > 1 else 'merge'))
    return rooms, lookup, migrations, next_id


def _side(layer, labels, lookup, opening, sign):
    center, normal = opening.center, np.asarray(opening.normal) * sign
    tangent = np.array((-normal[1], normal[0]))
    offsets = np.arange(0.18, 1.05, layer.grid.step)
    shifts = (0, -0.20 * opening.width, 0.20 * opening.width)
    pts = np.array([center + d * normal + shift * tangent for d in offsets for shift in shifts])
    idx = layer.grid.indices(pts)
    idx = idx[layer.grid.in_bounds(idx)]
    if len(idx) == 0:
        return None, None
    local = labels[idx[:, 1], idx[:, 0]]
    label = next((n for n in local if n in lookup), None)
    if label is None:
        return None, None
    possible = idx[(local == label) & layer.walkable[idx[:, 1], idx[:, 0]]]
    if not len(possible):
        return lookup[label], None
    positions = layer.grid.centers(possible)
    choice = np.argmin(np.linalg.norm(positions - (center + 0.55 * normal), axis=1))
    return lookup[label], tuple(positions[choice]) + (layer.z_m,)


def _matching_door(opening, floor_id, previous, poses, assigned):
    """世界格变动会重编上游墙片标识，在同代前驱投影后匹配门垛中心与走向。"""
    if previous is None:
        return None
    old_rooms = {r.room_id: r for r in previous.rooms}
    matches = []
    for prior in previous.doors:
        if prior.floor_id != floor_id or prior.doorway_id in assigned or abs(prior.width_m - opening.width) > 0.20:
            continue
        center, normal = np.asarray(prior.center_xy), np.asarray(prior.normal_xy)
        room = old_rooms[prior.from_room]
        delta = _reprojection(room, previous.poses, poses)
        if delta is not None:
            z = next(l.z_m for l in previous.layers if l.floor_id == prior.floor_id)
            center = (delta @ (*center, z, 1.0))[:2]
            normal = delta[:2, :2] @ normal
        error = np.linalg.norm(center - opening.center)
        if error <= 0.30 and abs(normal @ opening.normal) > 0.94:
            matches.append((error, prior.doorway_id, prior))
    return min(matches)[2] if matches else None


def _crossed(segments, opening, z):
    n = np.asarray(opening.normal)
    t = np.array((-n[1], n[0]))
    c = opening.center
    for a, b in segments:
        if not all(z - 0.1 <= p[2] <= z + 1.65 for p in (a, b)):
            continue
        a, b = np.asarray(a)[:2], np.asarray(b)[:2]
        p, q = (a - c) @ n, (b - c) @ n
        if p * q < 0 and abs((a + p / (p - q) * (b - a) - c) @ t) < opening.width / 2:
            return True
    return False


@dataclass(frozen=True)
class PartitionResult:
    rooms: tuple
    doors: tuple
    id_migrations: tuple
    layers: tuple
    poses: MappingProxyType
    door_history: MappingProxyType
    next_room: int
    next_door: int
    floor_tokens: MappingProxyType
    next_floor: int


def partition_layout(snapshot, floors, walls, objects, *, previous=None):
    """就一个版本原子构建，编号水位随同代因果前驱传递。"""
    poses = {k: frozen_array(np.asarray(v, float)) for k, v in anchor_poses(snapshot).items()}
    rays = world_rays(snapshot, poses)
    coverage = getattr(snapshot, 'coverage', None)
    segments = getattr(coverage, 'trajectory_segments', None)
    if segments is None:
        trajectory = getattr(coverage, 'trajectory_xyz', ())
        segments = tuple(zip(trajectory, trajectory[1:]))
    next_room, next_door = (previous.next_room, previous.next_door) if previous else (1, 1)
    migrations = list(previous.id_migrations) if previous else []
    history = dict(previous.door_history) if previous else {}
    rooms, doors, layers = [], [], []
    floor_tokens, used_floors = {}, set()
    next_floor = previous.next_floor if previous else 1
    for floor in sorted(floors, key=lambda f: (f.z_m, f.floor_id)):
        local_walls = tuple(w for w in walls if w.floor_id == floor.floor_id)
        local_objects = tuple(o for o in objects if o.floor_id == floor.floor_id)
        layer = build_layer(snapshot, floor, local_walls, local_objects, rays, poses)
        if layer is None:
            continue
        layers.append(layer)
        old_floor_id = _previous_floor(layer, previous, poses, used_floors)
        if old_floor_id is None:
            token = next_floor
            next_floor += 1
        else:
            token = previous.floor_tokens[old_floor_id]
            used_floors.add(old_floor_id)
        floor_tokens[floor.floor_id] = token
        prior_doors = tuple(d for d in previous.doors if d.floor_id == old_floor_id) if previous else ()
        openings = find_openings(layer, local_walls, rays, snapshot, prior_doors)
        labels, data = _component_rooms(layer, floor, openings)
        local, lookup, changed, next_room = _room_ids(previous, old_floor_id, layer, data, poses, next_room)
        migrations.extend(changed)
        linked = defaultdict(list)
        assigned = set()
        for opening in openings:
            near, a = _side(layer, labels, lookup, opening, -1)
            far, b = _side(layer, labels, lookup, opening, 1)
            if near is None and far is None:
                continue
            normal = opening.normal
            if near is None:
                near, far, a, b = far, near, b, a
                normal = tuple(-v for v in normal)
            if near == far:
                # 同一开阔域中的家具间隙或墙的自由端不构成房间门。
                continue
            key = token, opening.jamb_ids
            old = history.get(key)
            if old is None:
                old = _matching_door(opening, old_floor_id, previous, poses, assigned)
            if old is None:
                did = f'D{next_door}'
                next_door += 1
            else:
                did = old.doorway_id
            explored = bool(old and old.explored) or _crossed(segments, opening, layer.z_m)
            door = Doorway(did, floor.floor_id, tuple(opening.center), tuple(normal), float(opening.width),
                           near, far, explored, a, b, opening.jamb_ids, opening.refs)
            assigned.add(did)
            history[key] = door
            doors.append(door)
            for rid in (near, far):
                if rid:
                    linked[rid].append(did)
        rooms.extend(replace(room, doorway_ids=tuple(linked[room.room_id])) for room in local)
    return PartitionResult(tuple(rooms), tuple(doors), tuple(migrations), tuple(layers),
                           MappingProxyType(poses), MappingProxyType(history), next_room, next_door,
                           MappingProxyType(floor_tokens), next_floor)
