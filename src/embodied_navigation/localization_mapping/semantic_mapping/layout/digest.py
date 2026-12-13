"""按完整门房引用和完整关系边生成有界的切片摘要。"""

from __future__ import annotations

from dataclasses import asdict
import json


def json_size(payload):
    """同时计量原始 UTF-8 与带空格的转义 JSON。"""
    return max(len(json.dumps(payload, ensure_ascii=False).encode("utf-8")),
               len(json.dumps(payload, ensure_ascii=True)))


def compact_digest(view, max_bytes=5600, *, mode="layout", room_id=None,
                   predicate=None, subject_id=None, object_id=None, query="", top_k=12,
                   robot_xyz=None):
    hard_limit = min(max_bytes, 5600)
    terms = str(query).casefold().split()
    labels = {o.entity_id: " ".join(label for label, _ in o.semantic_p) for o in view.objects}
    occupants = {r.subject_id for r in view.relations if room_id and r.predicate == "inside_room"
                 and r.object_id == room_id and r.certainty == "confirmed"}

    def relevant(edge):
        if room_id and edge.subject_id not in occupants:
            return False
        if (predicate and edge.predicate != predicate or subject_id and edge.subject_id != subject_id
                or object_id and edge.object_id != object_id):
            return False
        text = " ".join((edge.subject_id, labels.get(edge.subject_id, ""), edge.predicate,
                         edge.object_id, labels.get(edge.object_id, ""))).casefold()
        return all(term in text for term in terms)

    relations = [r for r in view.relations if relevant(r)]
    rooms = {r.room_id: r for r in view.rooms}
    current = view.room_at(robot_xyz) if robot_xyz is not None else None
    focus = room_id or (current.room_id if current else None)
    payload = dict(slice=asdict(view.snapshot_key), frame_id=view.frame_id, rooms=[], doors=[], relations=[],
                   total=dict(rooms=len(rooms), doors=len(view.doors), relations=len(relations)),
                   truncated=False)
    if current:
        payload["room_id"] = current.room_id
        payload["floor_id"] = current.floor_id
        payload["floor_z_m"] = next(f.z_m for f in view.floors if f.floor_id == current.floor_id)
    if robot_xyz is not None:
        payload["robot_z_m"] = float(robot_xyz[2])
    payload["total"].update(floors=len(view.floors), walls=len(view.walls),
                            stairs=len(view.stairs), supports=len(view.support_surfaces))
    base_size = json_size(payload)
    if base_size > hard_limit:
        raise ValueError("snapshot_identity_exceeds_budget")

    budget = min(hard_limit, max(1536, base_size))

    def bundle(new_rooms=(), door=None, relation=None):
        added = [(r, rooms[r]) for r in dict.fromkeys(new_rooms) if r in rooms
                 and all(item["id"] != r for item in payload["rooms"])]
        sizes = [len(payload[k]) for k in ("rooms", "doors", "relations")]
        for rid, room in added:
            payload["rooms"].append(dict(id=rid, kind=room.kind, floor_id=room.floor_id))
        if door is not None:
            payload["doors"].append(door)
        if relation is not None:
            payload["relations"].append(relation)
        if json_size(payload) <= budget:
            return True
        for name, size in zip(("rooms", "doors", "relations"), sizes):
            del payload[name][size:]
        return False

    if mode == "layout":
        bundle((focus,))
        for d in sorted(view.doors, key=lambda d: (focus not in (d.from_room, d.to_room), d.doorway_id)):
            if len(payload["doors"]) >= top_k:
                break
            bundle((d.from_room, d.to_room), door=dict(
                id=d.doorway_id, xy_world=[round(x, 3) for x in d.center_xy],
                width_m=round(d.width_m, 3), normal_xy=[round(x, 3) for x in d.normal_xy],
                from_room=d.from_room, to_room=d.to_room, explored=d.explored))
        for rid in rooms:
            if len(payload["rooms"]) >= top_k:
                break
            bundle((rid,))
    for r in relations:
        if len(payload["relations"]) >= top_k:
            break
        row = dict(s=r.subject_id, p=r.predicate, o=r.object_id, certainty=r.certainty)
        for key, value in (("gap_m", r.gap_m), ("overlap_ratio", r.overlap_ratio)):
            if value is not None:
                row[key] = round(value, 3)
        if mode == "relations":
            row.update(valid_from_ns=r.valid_from_ns, valid_until_ns=r.valid_until_ns)
            if r.evidence_refs:
                row["evidence_ref"] = r.evidence_refs[0]
        if r.subject_id in labels:
            row["subject_label"] = labels[r.subject_id]
        if r.object_id in labels:
            row["object_label"] = labels[r.object_id]
        bundle((r.object_id,), relation=row)
    categories = ("relations",) if mode == "relations" else ("rooms", "doors", "relations")
    payload["truncated"] = any(len(payload[name]) < payload["total"][name] for name in categories)
    return payload
