from __future__ import annotations

import json
import copy
import math
import os
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

import numpy as np

from .models import (
    SCHEMA,
    DoorwayEdge,
    FloorNode,
    ObjectNode,
    RoomNode,
    StairEdge,
    _bbox_2d_iou,
    _dist_to_aabb,
    _dist_to_polyline,
    _infer_epoch,
    _validate_clearance,
    _validate_pose,
    _validate_sector_clearances,
    _validate_vec3,
    normalize_producer,
)
from .topology import _SceneGraphTopologyMixin


class KeyframeSceneGraph(_SceneGraphTopologyMixin):
    """Hierarchical 3D scene graph anchored to SLAM keyframe poses."""

    def __init__(
        self,
        *,
        keyframe_poses: dict[str, np.ndarray] | None = None,
        keyframe_clearances: dict[str, float] | None = None,
        keyframe_rgb_paths: dict[str, str] | None = None,
        keyframe_stamps: dict[str, int] | None = None,
        keyframe_epochs: dict[str, int] | None = None,
        keyframe_sector_clearances: dict[str, Sequence[float]] | None = None,
        anchor_to_keyframe_map: dict[str, str] | None = None,
        anchor_extrinsics: dict[str, Any] | None = None,
    ) -> None:
        self.keyframe_poses: dict[str, np.ndarray] = {}
        if keyframe_poses:
            for kf_id, pose in keyframe_poses.items():
                self.keyframe_poses[str(kf_id)] = _validate_pose(pose)

        self.keyframe_clearances: dict[str, float] = {}
        if keyframe_clearances:
            for kf_id, clr in keyframe_clearances.items():
                if clr is not None:
                    self.keyframe_clearances[str(kf_id)] = _validate_clearance(clr)

        self.keyframe_rgb_paths: dict[str, str] = (
            {str(k): str(v) for k, v in keyframe_rgb_paths.items()}
            if keyframe_rgb_paths
            else {}
        )
        self.keyframe_stamps: dict[str, int] = {}
        if keyframe_stamps:
            for kf_id, stamp in keyframe_stamps.items():
                if stamp is not None:
                    self.keyframe_stamps[str(kf_id)] = int(stamp)

        self.keyframe_epochs: dict[str, int] = {}
        if keyframe_epochs:
            for kf_id, ep in keyframe_epochs.items():
                if ep is not None:
                    self.keyframe_epochs[str(kf_id)] = int(ep)

        self.keyframe_sector_clearances: dict[str, np.ndarray] = {}
        if keyframe_sector_clearances:
            for kf_id, sectors in keyframe_sector_clearances.items():
                if sectors is not None:
                    self.keyframe_sector_clearances[str(kf_id)] = _validate_sector_clearances(sectors)

        self.anchor_to_keyframe_map: dict[str, str] = (
            {str(k): str(v) for k, v in anchor_to_keyframe_map.items()}
            if anchor_to_keyframe_map
            else {}
        )
        self.anchor_extrinsics: dict[str, np.ndarray] = {}
        if anchor_extrinsics:
            for anchor_id, T in anchor_extrinsics.items():
                self.anchor_extrinsics[str(anchor_id)] = _validate_pose(T)

        self.floors: dict[str, FloorNode] = {}
        self.stairs: list[StairEdge] = []
        self.rooms: dict[str, RoomNode] = {}
        self.doorways: list[DoorwayEdge] = []
        self.objects: dict[str, ObjectNode] = {}
        self._next_object_seq: int = 1
        self._segmented_keyframe_ids: set[str] = set()
        self._floor_params: dict[str, Any] = {
            "z_bin_m": 0.25,
            "floor_sep_m": 1.8,
            "level_band_m": 0.65,
            "min_floor_keyframes": 3,
            "max_floor_slope": 0.03,
            "min_floor_support_ratio": 0.20,
            "max_trajectory_gap_s": 15.0,
        }
        self._room_params: dict[str, Any] = {
            "doorway_clearance_m": 0.85,
            "link_radius_m": 2.5,
            "min_room_keyframes": 2,
            "max_rep_images": 4,
        }

    def register_anchor_link(
        self,
        anchor_id: str,
        keyframe_id: str,
        T_keyframe_sensor: Any = None,
    ) -> None:
        if not isinstance(anchor_id, str) or not anchor_id:
            raise ValueError("anchor_id must be a non-empty string")
        if not isinstance(keyframe_id, str) or not keyframe_id:
            raise ValueError("keyframe_id must be a non-empty string")
        self.anchor_to_keyframe_map[anchor_id] = keyframe_id
        if T_keyframe_sensor is not None:
            self.anchor_extrinsics[anchor_id] = _validate_pose(T_keyframe_sensor)

    def add_keyframe(
        self,
        keyframe_id: str,
        T_world_body: np.ndarray,
        *,
        clearance_m: float | None = None,
        rgb_path: str | None = None,
        stamp_ns: int | None = None,
        epoch: int | None = None,
        sector_clearances: Sequence[float] | np.ndarray | None = None,
    ) -> None:
        if not isinstance(keyframe_id, str) or not keyframe_id:
            raise ValueError("keyframe_id must be a non-empty string")
        self.keyframe_poses[keyframe_id] = _validate_pose(T_world_body)
        if clearance_m is not None:
            self.keyframe_clearances[keyframe_id] = _validate_clearance(clearance_m)
        if rgb_path is not None:
            self.keyframe_rgb_paths[keyframe_id] = str(rgb_path)
        if stamp_ns is not None:
            if isinstance(stamp_ns, bool) or not isinstance(stamp_ns, int) or stamp_ns < 0:
                raise ValueError("stamp_ns must be a nonnegative integer")
            self.keyframe_stamps[keyframe_id] = stamp_ns
        inferred_epoch = _infer_epoch(keyframe_id, epoch)
        if inferred_epoch is not None:
            self.keyframe_epochs[keyframe_id] = inferred_epoch
        if sector_clearances is not None:
            self.keyframe_sector_clearances[keyframe_id] = _validate_sector_clearances(
                sector_clearances
            )

    def add_object(
        self,
        label: str,
        anchor_keyframe_id: str,
        local_center_xyz: Sequence[float],
        local_extent_xyz: Sequence[float] = (0.0, 0.0, 0.0),
        *,
        object_id: str | None = None,
        confidence: float = 1.0,
        producer: str = "unknown",
        room_id: str | None = None,
    ) -> ObjectNode:
        if anchor_keyframe_id not in self.keyframe_poses:
            raise ValueError(f"unknown anchor_keyframe_id: {anchor_keyframe_id}")
        if not isinstance(label, str) or not label:
            raise ValueError("label must be a non-empty string")
        if room_id is not None and room_id not in self.rooms:
            raise ValueError(f"unknown room_id: {room_id}")
        if object_id is not None and (not isinstance(object_id, str) or not object_id):
            raise ValueError("object_id must be a non-empty string")
        local_c = _validate_vec3(local_center_xyz, "local_center_xyz")
        local_e = _validate_vec3(local_extent_xyz, "local_extent_xyz")
        conf = float(confidence)
        if not math.isfinite(conf):
            raise ValueError("confidence must be finite")

        T_world_kf = self.keyframe_poses[anchor_keyframe_id]
        world_c = (T_world_kf[:3, :3] @ local_c + T_world_kf[:3, 3]).tolist()

        if object_id is None:
            while f"obj_{self._next_object_seq:04d}" in self.objects:
                self._next_object_seq += 1
            object_id = f"obj_{self._next_object_seq:04d}"
            self._next_object_seq += 1

        resolved_room = (
            room_id
            if room_id is not None
            else self._resolve_room_for_keyframe(anchor_keyframe_id, world_c)
        )
        node = ObjectNode(
            object_id=object_id,
            label=label,
            anchor_keyframe_id=anchor_keyframe_id,
            local_center_xyz=local_c.tolist(),
            local_extent_xyz=local_e.tolist(),
            world_center_xyz=world_c,
            confidence=conf,
            producer=str(producer),
            room_id=resolved_room,
        )
        self.objects[object_id] = node
        return node

    def rename_room(self, room_id: str, alias: str) -> RoomNode:
        if room_id not in self.rooms:
            raise KeyError(room_id)
        if not isinstance(alias, str) or not alias.strip():
            raise ValueError("alias must be a non-empty string")
        room = self.rooms[room_id]
        room.alias = alias
        return room

    def pose_preview(self) -> KeyframeSceneGraph:
        """复制重投影的写集，图像路径、标定与历史观测继续共享。"""
        staged = copy.copy(self)
        staged.keyframe_poses = self.keyframe_poses.copy()
        staged.keyframe_epochs = self.keyframe_epochs.copy()
        staged.objects = {oid: copy.copy(obj) for oid, obj in self.objects.items()}
        staged.rooms = copy.deepcopy(self.rooms)
        staged.floors = copy.deepcopy(self.floors)
        staged.stairs = copy.deepcopy(self.stairs)
        staged.doorways = copy.deepcopy(self.doorways)
        staged._segmented_keyframe_ids = self._segmented_keyframe_ids.copy()
        staged._floor_params = self._floor_params.copy()
        staged._room_params = self._room_params.copy()
        return staged

    def accept_pose_preview(self, staged: KeyframeSceneGraph) -> None:
        """发布图的已验证位姿投影并原位更新外部持有的物体节点。"""
        self.keyframe_poses = staged.keyframe_poses
        self.keyframe_epochs = staged.keyframe_epochs
        self.rooms, self.floors = staged.rooms, staged.floors
        self.stairs, self.doorways = staged.stairs, staged.doorways
        self._segmented_keyframe_ids = staged._segmented_keyframe_ids
        self._floor_params, self._room_params = staged._floor_params, staged._room_params
        for oid, updated in staged.objects.items():
            self.objects[oid].world_center_xyz = updated.world_center_xyz
            self.objects[oid].room_id = updated.room_id

    def reproject_from_poses(
        self,
        updated_poses: dict[str, np.ndarray],
        *,
        merge_iou_min: float = 0.25,
        merge_centroid_m: float = 2.0,
    ) -> dict[str, Any]:
        validated: dict[str, np.ndarray] = {
            str(kf_id): _validate_pose(pose) for kf_id, pose in updated_poses.items()
        }
        new_kfs = {k for k in validated if k not in self.keyframe_poses}
        unsegmented_kfs = (
            set(self.keyframe_poses.keys()) - self._segmented_keyframe_ids
            if self.floors
            else set()
        )
        changed_kfs = {
            k
            for k, pose in validated.items()
            if k in self.keyframe_poses
            and not np.allclose(self.keyframe_poses[k], pose, rtol=0.0, atol=1e-7)
        }
        updated_count = len(new_kfs) + len(changed_kfs)
        rooms_before = len(self.rooms)

        if not new_kfs and not changed_kfs and not unsegmented_kfs:
            return {
                "updated_keyframes": 0,
                "reprojected_objects": len(self.objects),
                "rooms_before": rooms_before,
                "rooms_after": rooms_before,
                "merged_rooms": [],
                "merged_count": 0,
            }

        prev_poses = {k: self.keyframe_poses[k].copy() for k in changed_kfs}
        prev_centroids = {rid: list(r.centroid_xyz[:2]) for rid, r in self.rooms.items()}

        for kf_id, pose in validated.items():
            self.keyframe_poses[kf_id] = pose
            inferred_epoch = _infer_epoch(kf_id, self.keyframe_epochs.get(kf_id))
            if inferred_epoch is not None:
                self.keyframe_epochs[kf_id] = inferred_epoch

        for obj in self.objects.values():
            T = self.keyframe_poses[obj.anchor_keyframe_id]
            local_c = np.asarray(obj.local_center_xyz, dtype=np.float64)
            obj.world_center_xyz = (T[:3, :3] @ local_c + T[:3, 3]).tolist()

        floors_need_recompute = self._floors_or_stairs_need_recompute(
            changed_kfs, prev_poses, new_kfs | unsegmented_kfs
        )
        rooms_disconnected = self._any_room_internally_disconnected()

        if floors_need_recompute or (rooms_disconnected and self.rooms):
            old_rooms = dict(self.rooms)
            self.segment_floors(**self._floor_params)
            if old_rooms or new_kfs or unsegmented_kfs:
                self.partition_rooms(**self._room_params)
                merged_pairs = self._migrate_rooms_by_anchor_overlap(old_rooms)
            else:
                merged_pairs = []
            return {
                "updated_keyframes": updated_count,
                "reprojected_objects": len(self.objects),
                "rooms_before": rooms_before,
                "rooms_after": len(self.rooms),
                "merged_rooms": merged_pairs,
                "merged_count": len(merged_pairs),
            }

        # Update floor/stair/room/doorway geometry in place when topology didn't split.
        for floor in self.floors.values():
            zs = [
                self.keyframe_poses[k][2, 3]
                for k in floor.keyframe_ids
                if k in self.keyframe_poses
            ]
            if zs:
                floor.z_mean_m = float(np.mean(zs))
                floor.z_min_m = float(np.min(zs))
                floor.z_max_m = float(np.max(zs))

        for stair in self.stairs:
            valid_kfs = [k for k in stair.keyframe_ids if k in self.keyframe_poses]
            if valid_kfs:
                stair.start_xyz = self.keyframe_poses[valid_kfs[0]][:3, 3].tolist()
                stair.end_xyz = self.keyframe_poses[valid_kfs[-1]][:3, 3].tolist()

        for room in self.rooms.values():
            centroid, bmin, bmax, mean_clr = self._compute_room_geometry(
                room.anchor_keyframe_ids
            )
            room.centroid_xyz = centroid
            room.bounds_min_xyz = bmin
            room.bounds_max_xyz = bmax
            room.clearance_m = mean_clr

        for edge in self.doorways:
            self._recompute_doorway_geometry(edge)

        # Merge only drift-split room pairs whose relative distance actually decreased
        # due to loop closure and that are not separated by a doorway.
        doorway_pairs = {
            (min(d.room_a, d.room_b), max(d.room_a, d.room_b)) for d in self.doorways
        }
        room_changed = {
            rid: any(k in changed_kfs for k in room.anchor_keyframe_ids)
            for rid, room in self.rooms.items()
        }
        merged_pairs = []
        changed = True
        while changed:
            changed = False
            room_ids = sorted(self.rooms)
            for i in range(len(room_ids)):
                id_a = room_ids[i]
                room_a = self.rooms.get(id_a)
                if room_a is None:
                    continue
                for j in range(i + 1, len(room_ids)):
                    id_b = room_ids[j]
                    room_b = self.rooms.get(id_b)
                    if room_b is None or room_a.floor_id != room_b.floor_id:
                        continue
                    if not (room_changed.get(id_a) or room_changed.get(id_b)):
                        continue
                    pair_key = (id_a, id_b) if id_a < id_b else (id_b, id_a)
                    if pair_key in doorway_pairs:
                        continue
                    new_dist = math.dist(room_a.centroid_xyz[:2], room_b.centroid_xyz[:2])
                    if id_a in prev_centroids and id_b in prev_centroids:
                        old_dist = math.dist(prev_centroids[id_a], prev_centroids[id_b])
                        if new_dist >= old_dist - 1e-3:
                            continue
                    iou = _bbox_2d_iou(
                        room_a.bounds_min_xyz,
                        room_a.bounds_max_xyz,
                        room_b.bounds_min_xyz,
                        room_b.bounds_max_xyz,
                    )
                    if iou >= merge_iou_min or new_dist <= merge_centroid_m:
                        self._merge_rooms(id_a, id_b)
                        room_changed[id_a] = True
                        merged_pairs.append({"kept": id_a, "merged": id_b})
                        doorway_pairs = {
                            (min(d.room_a, d.room_b), max(d.room_a, d.room_b))
                            for d in self.doorways
                        }
                        changed = True
                        break
                if changed:
                    break

        return {
            "updated_keyframes": updated_count,
            "reprojected_objects": len(self.objects),
            "rooms_before": rooms_before,
            "rooms_after": len(self.rooms),
            "merged_rooms": merged_pairs,
            "merged_count": len(merged_pairs),
        }

    def query(
        self,
        *,
        floor_id: str | None = None,
        room_id: str | None = None,
        label: str | None = None,
        near_xyz: Sequence[float] | None = None,
        radius_m: float | None = None,
        layout=None,
    ) -> dict[str, Any]:
        if (near_xyz is None) != (radius_m is None):
            raise ValueError("near_xyz and radius_m must be supplied together")
        near_vec: list[float] | None = None
        if near_xyz is not None:
            near_vec = _validate_vec3(near_xyz, "near_xyz").tolist()
            if not math.isfinite(float(radius_m)) or float(radius_m) < 0.0:
                raise ValueError("radius_m must be finite and nonnegative")

        floors = [
            asdict(f)
            for f in sorted(self.floors.values(), key=lambda x: x.level_index)
            if floor_id is None or f.floor_id == floor_id
        ]

        rooms = []
        for r in sorted(self.rooms.values(), key=lambda x: x.room_id):
            if floor_id is not None and r.floor_id != floor_id:
                continue
            if room_id is not None and r.room_id != room_id:
                continue
            if (
                near_vec is not None
                and _dist_to_aabb(near_vec, r.bounds_min_xyz, r.bounds_max_xyz) > radius_m
            ):
                continue
            rooms.append(asdict(r))

        matched_room_ids = {r["room_id"] for r in rooms}
        floor_kf_set = (
            set(self.floors[floor_id].keyframe_ids)
            if floor_id is not None and floor_id in self.floors
            else None
        )

        objects = []
        for o in sorted(self.objects.values(), key=lambda x: x.object_id):
            if floor_id is not None:
                in_floor_room = o.room_id in matched_room_ids
                in_floor_kf = floor_kf_set is not None and o.anchor_keyframe_id in floor_kf_set
                if not (in_floor_room or in_floor_kf):
                    continue
            if room_id is not None and o.room_id != room_id:
                continue
            if label is not None and o.label != label:
                continue
            if (
                near_vec is not None
                and math.dist(o.world_center_xyz, near_vec) > radius_m
            ):
                continue
            objects.append(asdict(o))

        stairs = []
        for s in sorted(self.stairs, key=lambda x: x.edge_id):
            if floor_id is not None and s.from_floor != floor_id and s.to_floor != floor_id:
                continue
            if near_vec is not None:
                vertices = [
                    self.keyframe_poses[k][:3, 3]
                    for k in s.keyframe_ids
                    if k in self.keyframe_poses
                ]
                if not vertices:
                    vertices = [s.start_xyz, s.end_xyz]
                if _dist_to_polyline(near_vec, vertices) > radius_m:
                    continue
            stairs.append(asdict(s))

        doorways = []
        for d in sorted(self.doorways, key=lambda x: (x.room_a, x.room_b)):
            if (
                (floor_id is not None or room_id is not None)
                and d.room_a not in matched_room_ids
                and d.room_b not in matched_room_ids
            ):
                continue
            if near_vec is not None and math.dist(d.gateway_xyz, near_vec) > radius_m:
                continue
            doorways.append(asdict(d))

        result = {
            "schema": "keyframe_scene_graph_query/v1",
            "filters": {
                "floor_id": floor_id,
                "room_id": room_id,
                "label": label,
                "near_xyz": near_vec,
                "radius_m": float(radius_m) if radius_m is not None else None,
            },
            "floors": floors,
            "stairs": stairs,
            "rooms": rooms,
            "doorways": doorways,
            "objects": objects,
        }

        if layout is not None:
            result["layout_slice"] = asdict(layout.snapshot_key)
            result["layout_doorways"] = [
                asdict(edge) for edge in self.layout_door_edges(layout, floor_id=floor_id, room_id=room_id)
                if near_vec is None or math.dist(edge.gateway_xyz, near_vec) <= radius_m
            ]
        return result

    def compact_agent_summary(self) -> dict[str, Any]:
        room_objects: dict[str, list[str]] = {}
        for obj in sorted(self.objects.values(), key=lambda x: x.object_id):
            if obj.room_id:
                room_objects.setdefault(obj.room_id, []).append(obj.label)

        return {
            "schema": "keyframe_scene_graph_summary/v1",
            "counts": {
                "keyframes": len(self.keyframe_poses),
                "floors": len(self.floors),
                "stairs": len(self.stairs),
                "rooms": len(self.rooms),
                "doorways": len(self.doorways),
                "objects": len(self.objects),
            },
            "floors": [
                {
                    "floor_id": f.floor_id,
                    "level_index": f.level_index,
                    "z_mean_m": round(f.z_mean_m, 2),
                    "keyframes": len(f.keyframe_ids),
                }
                for f in sorted(self.floors.values(), key=lambda x: x.level_index)
            ],
            "stairs": [
                {
                    "edge_id": s.edge_id,
                    "from_floor": s.from_floor,
                    "to_floor": s.to_floor,
                    "start_xyz": [round(v, 2) for v in s.start_xyz],
                    "end_xyz": [round(v, 2) for v in s.end_xyz],
                }
                for s in self.stairs
            ],
            "rooms": [
                {
                    "room_id": r.room_id,
                    "floor_id": r.floor_id,
                    "alias": r.alias,
                    "centroid_xyz": [round(v, 2) for v in r.centroid_xyz],
                    "clearance_m": round(r.clearance_m, 2),
                    "keyframes": len(r.anchor_keyframe_ids),
                    "rep_rgb": list(r.representative_rgb_paths),
                    "objects": room_objects.get(r.room_id, []),
                }
                for r in sorted(self.rooms.values(), key=lambda x: x.room_id)
            ],
            "doorways": [
                {
                    "room_a": d.room_a,
                    "room_b": d.room_b,
                    "gateway_xyz": [round(v, 2) for v in d.gateway_xyz],
                    "clearance_m": round(d.clearance_m, 2),
                }
                for d in sorted(self.doorways, key=lambda x: (x.room_a, x.room_b))
            ],
            "objects": [
                {
                    "object_id": o.object_id,
                    "label": o.label,
                    "room_id": o.room_id,
                    "xyz": [round(v, 2) for v in o.world_center_xyz],
                    "confidence": round(o.confidence, 2),
                }
                for o in sorted(self.objects.values(), key=lambda x: x.object_id)
            ],
        }

    def to_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {
            "schema": SCHEMA,
            "keyframe_poses": {
                kf_id: pose.tolist() for kf_id, pose in self.keyframe_poses.items()
            },
            "keyframe_clearances": dict(self.keyframe_clearances),
            "keyframe_rgb_paths": dict(self.keyframe_rgb_paths),
            "keyframe_stamps": dict(self.keyframe_stamps),
            "keyframe_epochs": dict(self.keyframe_epochs),
            "floor_params": dict(self._floor_params),
            "room_params": dict(self._room_params),
            "floors": [
                asdict(f)
                for f in sorted(self.floors.values(), key=lambda x: x.level_index)
            ],
            "stairs": [asdict(s) for s in self.stairs],
            "rooms": [
                asdict(r) for r in sorted(self.rooms.values(), key=lambda x: x.room_id)
            ],
            "doorways": [asdict(d) for d in self.doorways],
            "objects": [
                asdict(o)
                for o in sorted(self.objects.values(), key=lambda x: x.object_id)
            ],
        }
        if self.keyframe_sector_clearances:
            payload["keyframe_sector_clearances"] = {
                kf_id: [None if not math.isfinite(float(v)) else float(v) for v in vec]
                for kf_id, vec in self.keyframe_sector_clearances.items()
            }
        if self.anchor_to_keyframe_map:
            payload["anchor_to_keyframe_map"] = dict(self.anchor_to_keyframe_map)
        if self.anchor_extrinsics:
            payload["anchor_extrinsics"] = {
                aid: pose.tolist() for aid, pose in self.anchor_extrinsics.items()
            }
        return payload

    def _validate_integrity(self) -> None:
        for floor in self.floors.values():
            for kf_id in floor.keyframe_ids:
                if kf_id not in self.keyframe_poses:
                    raise ValueError(f"floor {floor.floor_id} references unknown keyframe {kf_id}")

        for stair in self.stairs:
            if stair.from_floor not in self.floors or stair.to_floor not in self.floors:
                raise ValueError(f"stair {stair.edge_id} references unknown floor")
            _validate_vec3(stair.start_xyz, "stair.start_xyz")
            _validate_vec3(stair.end_xyz, "stair.end_xyz")
            for kf_id in stair.keyframe_ids:
                if kf_id not in self.keyframe_poses:
                    raise ValueError(f"stair {stair.edge_id} references unknown keyframe {kf_id}")

        for room in self.rooms.values():
            if room.floor_id not in self.floors:
                raise ValueError(f"room {room.room_id} references unknown floor {room.floor_id}")
            _validate_vec3(room.centroid_xyz, "room.centroid_xyz")
            _validate_vec3(room.bounds_min_xyz, "room.bounds_min_xyz")
            _validate_vec3(room.bounds_max_xyz, "room.bounds_max_xyz")
            if not math.isfinite(float(room.clearance_m)):
                raise ValueError(f"room {room.room_id} clearance_m must be finite")
            for kf_id in room.anchor_keyframe_ids:
                if kf_id not in self.keyframe_poses:
                    raise ValueError(f"room {room.room_id} references unknown keyframe {kf_id}")

        for edge in self.doorways:
            if edge.room_a not in self.rooms or edge.room_b not in self.rooms:
                raise ValueError(f"doorway ({edge.room_a}, {edge.room_b}) references unknown room")
            _validate_vec3(edge.gateway_xyz, "doorway.gateway_xyz")
            if not math.isfinite(float(edge.clearance_m)):
                raise ValueError("doorway clearance_m must be finite")
            for kf_id in edge.bottleneck_anchor_ids:
                if kf_id not in self.keyframe_poses:
                    raise ValueError(
                        f"doorway ({edge.room_a}, {edge.room_b}) references unknown bottleneck {kf_id}"
                    )

        for obj in self.objects.values():
            if obj.anchor_keyframe_id not in self.keyframe_poses:
                raise ValueError(
                    f"object {obj.object_id} references unknown anchor {obj.anchor_keyframe_id}"
                )
            if obj.room_id is not None and obj.room_id not in self.rooms:
                raise ValueError(
                    f"object {obj.object_id} references unknown room {obj.room_id}"
                )
            _validate_vec3(obj.local_center_xyz, "object.local_center_xyz")
            _validate_vec3(obj.local_extent_xyz, "object.local_extent_xyz")
            _validate_vec3(obj.world_center_xyz, "object.world_center_xyz")
            if not math.isfinite(float(obj.confidence)):
                raise ValueError(f"object {obj.object_id} confidence must be finite")

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> KeyframeSceneGraph:
        if not isinstance(data, dict) or data.get("schema") != SCHEMA:
            raise ValueError(f"scene graph schema must be {SCHEMA}")
        raw_sectors = data.get("keyframe_sector_clearances")
        parsed_sectors = (
            {
                k: [np.inf if v is None else float(v) for v in vec]
                for k, vec in raw_sectors.items()
            }
            if raw_sectors
            else None
        )
        graph = cls(
            keyframe_poses=data.get("keyframe_poses"),
            keyframe_clearances=data.get("keyframe_clearances"),
            keyframe_rgb_paths=data.get("keyframe_rgb_paths"),
            keyframe_stamps=data.get("keyframe_stamps"),
            keyframe_epochs=data.get("keyframe_epochs"),
            keyframe_sector_clearances=parsed_sectors,
            anchor_to_keyframe_map=data.get("anchor_to_keyframe_map"),
            anchor_extrinsics=data.get("anchor_extrinsics"),
        )
        if isinstance(data.get("floor_params"), dict):
            graph._floor_params.update(data["floor_params"])
        if isinstance(data.get("room_params"), dict):
            graph._room_params.update(data["room_params"])
        for row in data.get("floors", []):
            node = FloorNode(**row)
            graph.floors[node.floor_id] = node
        for row in data.get("stairs", []):
            graph.stairs.append(StairEdge(**row))
        for row in data.get("rooms", []):
            node = RoomNode(**row)
            graph.rooms[node.room_id] = node
        for row in data.get("doorways", []):
            graph.doorways.append(DoorwayEdge(**row))
        for row in data.get("objects", []):
            # 在反序列化旧场景图边界即对 producer 执行归一化，避免 null/空串/"NoNe" 绕过信任策略
            row_norm = dict(row)
            row_norm["producer"] = normalize_producer(row_norm.get("producer"))
            node = ObjectNode(**row_norm)
            graph.objects[node.object_id] = node
            if node.object_id.startswith("obj_") and node.object_id[4:].isdigit():
                graph._next_object_seq = max(
                    graph._next_object_seq, int(node.object_id[4:]) + 1
                )
        graph._validate_integrity()
        if graph.floors:
            graph._segmented_keyframe_ids = set(graph.keyframe_poses.keys())
        return graph

    def save(self, path: str | Path) -> Path:
        target = Path(path)
        target.parent.mkdir(parents=True, exist_ok=True)
        payload = json.dumps(self.to_dict(), allow_nan=False).encode("utf-8")
        with tempfile.NamedTemporaryFile(
            dir=target.parent, prefix=".scene_graph_", delete=False
        ) as stream:
            temporary = Path(stream.name)
            stream.write(payload)
            stream.flush()
            os.fsync(stream.fileno())
        try:
            os.replace(temporary, target)
        finally:
            temporary.unlink(missing_ok=True)
        return target

    @classmethod
    def load(cls, path: str | Path) -> KeyframeSceneGraph:
        return cls.from_dict(json.loads(Path(path).read_text(encoding="utf-8")))
