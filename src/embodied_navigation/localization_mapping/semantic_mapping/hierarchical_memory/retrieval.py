"""L0-L3 retrieval, narrative summary, and pre-STOP verification mixin."""

from __future__ import annotations

import math
from typing import Any, Callable, Iterable, Sequence

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping.scene_graph import (
    ObjectNode,
    RoomNode,
)

from .types import (
    SUPPORT_SURFACE_KEYWORDS,
    StopVerificationResult,
    _cosine_similarity,
    _finite_xyz,
    _label_match_score,
    _label_strict_match,
    _normalize_embedding,
    _tokenize,
    _tokenize_list,
    _xy_dist,
    normalize_producer,
)


def viewpoint_standoff_m(profile: str | None, horizontal_dist_m: float) -> float | None:
    """精停 profile 的自动退让量：近距收至 0.15 m，远距按 profile 收敛；standard 返回 None。"""
    p = str(profile or "standard").strip().lower()
    if p == "stretch_viewpoint":
        return 0.15 if horizontal_dist_m <= 1.50 else 0.25
    if p == "strict_viewpoint":
        return 0.15 if horizontal_dist_m <= 1.25 else 0.40
    return None


def original_standoff_projection(center_xyz: Sequence[float], robot_xyz: Sequence[float],
                                 standoff_m: float) -> tuple[float, float]:
    """旧版解析退让：沿物体中心→机器人方向后退 standoff_m，过近时保持原地不动。"""
    dx = float(robot_xyz[0]) - float(center_xyz[0])
    dy = float(robot_xyz[1]) - float(center_xyz[1])
    xy_norm = math.hypot(dx, dy)
    if xy_norm <= max(0.25, float(standoff_m)):
        return float(robot_xyz[0]), float(robot_xyz[1])
    return (float(center_xyz[0]) + dx / xy_norm * float(standoff_m),
            float(center_xyz[1]) + dy / xy_norm * float(standoff_m))


def project_object_xy(
    center_xyz: Sequence[float],
    robot_xyz: Sequence[float],
    *,
    standoff_m: float,
    approach_xy: Callable[[Sequence[float], Sequence[float]], tuple[float, float] | None]
    | None = None,
) -> tuple[tuple[float, float], float] | None:
    """把物体中心投影为 M* 站位，返回 (goal_xy, 距机器人三维距离)。

    精停回调能在实测栅格上给出最近可通行足印时优先采用；跨楼层目标沿用解析退让，
    回调失败则返回 None 由调用方丢弃该候选。
    """
    pos = np.asarray(_finite_xyz(robot_xyz, "robot_xyz"), dtype=np.float64)
    center = np.asarray(center_xyz, dtype=np.float64).reshape(3)
    dist_m = float(np.linalg.norm(center - pos))
    if approach_xy is None or abs(float(center[2]) - float(pos[2])) > 1.0:
        return original_standoff_projection(center, pos, standoff_m), dist_m
    xy = approach_xy(center, pos)
    return None if xy is None else ((float(xy[0]), float(xy[1])), dist_m)


class _HierarchicalRetrievalMixin:
    """L0-L3 retrieval pyramid, goal candidates, narrative summary, and STOP gate."""

    # ------------------------------------------------------------------
    # L0 - L3 Four-Layer Submap Retrieval Pyramid
    # ------------------------------------------------------------------

    def _objects_in_room(self, room_id: str) -> list[ObjectNode]:
        return [obj for obj in self.graph.objects.values() if obj.room_id == room_id]

    def _floor_for_object(self, obj: ObjectNode) -> str | None:
        if obj.room_id and obj.room_id in self.graph.rooms:
            return self.graph.rooms[obj.room_id].floor_id
        for floor in self.graph.floors.values():
            if obj.anchor_keyframe_id in floor.keyframe_ids:
                return floor.floor_id
        return None

    def l0_global_topology(self, *, max_rooms: int = 24) -> dict[str, Any]:
        """L0 (<1 KB target): compact floor, room-id, stair, and doorway topology."""
        rooms_per_floor: dict[str, int] = {}
        for r in self.graph.rooms.values():
            rooms_per_floor[r.floor_id] = rooms_per_floor.get(r.floor_id, 0) + 1
        objs_per_room: dict[str, int] = {}
        for obj in self.graph.objects.values():
            if obj.room_id:
                objs_per_room[obj.room_id] = objs_per_room.get(obj.room_id, 0) + 1

        floors = [
            {
                "id": f.floor_id,
                "z": round(float(f.z_mean_m), 2),
                "rooms": rooms_per_floor.get(f.floor_id, 0),
            }
            for f in self.graph.floors.values()
        ]
        rooms = []
        for r in list(self.graph.rooms.values())[:max_rooms]:
            entry: dict[str, Any] = {
                "id": r.room_id,
                "f": r.floor_id,
                "c": [round(float(v), 1) for v in r.centroid_xyz[:2]],
                "o": objs_per_room.get(r.room_id, 0),
            }
            if r.alias and r.alias != r.room_id:
                entry["a"] = r.alias
            rooms.append(entry)
        doors = [[d.room_a, d.room_b] for d in self.graph.doorways]
        stairs = [[s.from_floor, s.to_floor] for s in self.graph.stairs]
        active_failures = sum(1 for r in self._attempts if r.is_geographic_failure and not r.stale)
        return {
            "rev": self.map_revision,
            "floors": floors,
            "rooms": rooms,
            "doors": doors,
            "stairs": stairs,
            "fail_cnt": active_failures,
        }

    def l1_submap_summaries(
        self,
        *,
        query: str | None = None,
        floor_id: str | None = None,
        near_xyz: Sequence[float] | None = None,
        top_k: int = 5,
    ) -> list[dict[str, Any]]:
        """L1: ranked compact room/submap summaries for coarse retrieval."""
        q_tokens = _tokenize(query)
        ref_xyz = None if near_xyz is None else _finite_xyz(near_xyz, "near_xyz")

        scored: list[tuple[float, dict[str, Any]]] = []
        for room in self.graph.rooms.values():
            if floor_id is not None and room.floor_id != floor_id:
                continue
            label_counts: dict[str, int] = {}
            room_tokens = _tokenize(room.alias) | _tokenize(room.room_id)
            for obj in self._objects_in_room(room.room_id):
                meta = self._object_meta.get(obj.object_id)
                if meta is not None and meta.stale:
                    continue
                label_counts[obj.label] = label_counts.get(obj.label, 0) + 1
                room_tokens |= _tokenize(obj.label)

            fail_cnt = sum(
                1
                for rec in self._attempts
                if rec.is_geographic_failure and not rec.stale and rec.room_id == room.room_id
            )
            score = 0.0
            if q_tokens:
                overlap = len(q_tokens & room_tokens)
                score += 10.0 * overlap
                joined = " ".join([room.alias or "", room.room_id, *label_counts.keys()]).lower()
                for tok in q_tokens:
                    if tok in joined:
                        score += 3.0
            dist_m = None
            if ref_xyz is not None:
                dist_m = float(np.linalg.norm(np.asarray(room.centroid_xyz) - np.asarray(ref_xyz)))
                score += 1.0 / (1.0 + dist_m)
            score += 0.1 * len(label_counts)

            summary = {
                "room_id": room.room_id,
                "floor_id": room.floor_id,
                "alias": room.alias,
                "center_xyz": [round(float(v), 2) for v in room.centroid_xyz],
                "objects": label_counts,
                "keyframes": len(room.anchor_keyframe_ids),
                "visits": self._room_visits.get(room.room_id, 0),
                "active_failures": fail_cnt,
                "map_revision": self.map_revision,
            }
            if dist_m is not None:
                summary["distance_m"] = round(dist_m, 2)
            scored.append((score, summary))

        scored.sort(key=lambda item: (-item[0], item[1]["room_id"]))
        return [item[1] for item in scored[: max(1, int(top_k))]]

    def l2_submap_entities(
        self,
        *,
        room_id: str | None = None,
        label: str | None = None,
        near_xyz: Sequence[float] | None = None,
        radius_m: float | None = None,
        include_stale: bool = False,
    ) -> dict[str, Any]:
        """L2: exact keyframe-anchored objects and failure-ledger entries."""
        q_tokens = _tokenize(label)
        ref_xyz = None if near_xyz is None else _finite_xyz(near_xyz, "near_xyz")
        objects_out: list[dict[str, Any]] = []

        for obj in self.graph.objects.values():
            if room_id is not None and obj.room_id != room_id:
                continue
            meta = self._object_meta.get(obj.object_id)
            is_stale = bool(meta.stale) if meta is not None else False
            if is_stale and not include_stale:
                continue
            if label is not None and not include_stale and self._is_object_refuted_for_query(obj, meta, label):
                continue
            match_score = 1.0
            if label is not None:
                desc_score = 0.0
                if meta is not None:
                    rich_text = " ".join(
                        p
                        for p in (meta.description, " ".join(meta.attributes), meta.spatial_context)
                        if p
                    )
                    if rich_text:
                        desc_score = 0.75 * _label_match_score(label, rich_text)
                match_score = max(
                    _label_match_score(label, obj.label),
                    desc_score,
                    100.0 if str(label).strip().lower() == obj.object_id.lower() else 0.0,
                )
                if match_score <= 0.0:
                    continue
            dist_m = None
            if ref_xyz is not None:
                dist_m = float(
                    np.linalg.norm(np.asarray(obj.world_center_xyz) - np.asarray(ref_xyz))
                )
                if radius_m is not None and dist_m > float(radius_m):
                    continue
            row = {
                "object_id": obj.object_id,
                "label": obj.label,
                "room_id": obj.room_id,
                "floor_id": self._floor_for_object(obj),
                "keyframe_id": obj.anchor_keyframe_id,
                "world_xyz": [round(float(v), 3) for v in obj.world_center_xyz],
                "extent_xyz_m": [round(float(v), 3) for v in obj.local_extent_xyz],
                "confidence": round(float(obj.confidence), 3),
                "observation_count": (meta.observation_count if meta is not None else 1),
                "match_score": round(match_score, 2),
                "map_revision": (meta.map_revision if meta is not None else self.map_revision),
                "stale": is_stale,
            }
            if meta is not None:
                if meta.description:
                    row["description"] = meta.description
                if meta.attributes:
                    row["attributes"] = list(meta.attributes)
                if meta.spatial_context:
                    row["spatial_context"] = meta.spatial_context
            if dist_m is not None:
                row["distance_m"] = round(dist_m, 3)
            objects_out.append(row)
        objects_out.sort(
            key=lambda r: (
                -float(r["match_score"]),
                -int(r.get("observation_count", 1)),
                float(r.get("distance_m", 0.0)),
            )
        )

        failures_out: list[dict[str, Any]] = []
        for rec in self._attempts:
            if not rec.is_geographic_failure:
                continue
            if rec.stale and not include_stale:
                continue
            if room_id is not None and rec.room_id != room_id:
                continue
            if ref_xyz is not None and radius_m is not None:
                if _xy_dist(rec.goal_xyz, ref_xyz) > float(radius_m):
                    continue
            failures_out.append(rec.to_dict())

        return {
            "map_revision": self.map_revision,
            "objects": objects_out,
            "failures": failures_out,
        }

    def l3_on_demand_keyframes(
        self,
        *,
        object_id: str | None = None,
        room_id: str | None = None,
        near_xyz: Sequence[float] | None = None,
        max_images: int = 3,
    ) -> list[dict[str, Any]]:
        """L3: return at most max_images relevant keyframe RGB paths on demand."""
        limit = max(1, int(max_images))
        candidate_kfs: list[str] = []

        if object_id is not None and object_id in self.graph.objects:
            obj = self.graph.objects[object_id]
            candidate_kfs.append(obj.anchor_keyframe_id)
            if obj.room_id and obj.room_id in self.graph.rooms:
                candidate_kfs.extend(self.graph.rooms[obj.room_id].anchor_keyframe_ids)
        elif room_id is not None and room_id in self.graph.rooms:
            room: RoomNode = self.graph.rooms[room_id]
            candidate_kfs.extend(room.anchor_keyframe_ids)
        else:
            candidate_kfs.extend(self.graph.keyframe_poses.keys())

        ref_xyz = None if near_xyz is None else _finite_xyz(near_xyz, "near_xyz")
        seen_paths: set[str] = set()
        rows: list[tuple[float, dict[str, Any]]] = []

        for kf_id in candidate_kfs:
            rgb_path = self.graph.keyframe_rgb_paths.get(kf_id)
            if not rgb_path or rgb_path in seen_paths:
                continue
            seen_paths.add(rgb_path)
            pose = self.graph.keyframe_poses.get(kf_id)
            pos = pose[:3, 3] if pose is not None else np.zeros(3, dtype=np.float64)
            dist = 0.0 if ref_xyz is None else float(np.linalg.norm(pos - np.asarray(ref_xyz)))
            rows.append(
                (
                    dist,
                    {
                        "keyframe_id": kf_id,
                        "rgb_path": rgb_path,
                        "pose_xyz": [round(float(v), 3) for v in pos],
                        "map_revision": self.map_revision,
                    },
                )
            )

        if ref_xyz is not None:
            rows.sort(key=lambda item: item[0])
        return [item[1] for item in rows[:limit]]

    def coarse_to_fine_search(
        self,
        query: str,
        *,
        robot_xyz: Sequence[float] | None = None,
        query_embedding: Sequence[float] | None = None,
        top_k_objects: int = 4,
        top_k_keyframes: int = 3,
        max_l3_images: int = 2,
        spatial_nms_m: float = 0.8,
        expected_max_extent_m: float | None = None,
        temperature: float = 15.0,
        confidence_margin_threshold: float = 0.22,
        confidence_min_score: float = 65.0,
        include_stale: bool = False,
    ) -> dict[str, Any]:
        """Scene-Q style confidence-aware coarse-to-fine retrieval across L1/L2/L3.

        Stage 1 (Coarse): Scores 3D objects using label + rich description/attributes/
        spatial context + multi-view consistency + optional continuous embedding + optional
        3D extent filter, with spatial NMS to preserve distinct 3D hypotheses. Also ranks
        keyframes using rich scene descriptions, visible supporting surfaces (for unsegmented
        small objects like phones/vases), and optional visual embeddings.

        Stage 2 (Confidence Gate): Computes temperature-scaled softmax margin over top
        object candidates. Sets ``needs_l3_verification=True`` when matches are absent,
        low-confidence, or ambiguous across multiple competing 3D instances, returning
        deduplicated ``l3_verify_rgb_paths`` for selective VLM/task-conditioned reranking.
        """
        q_str = str(query or "").strip()
        q_tokens = _tokenize(q_str)
        q_emb = _normalize_embedding(query_embedding)
        ref_xyz = None if robot_xyz is None else _finite_xyz(robot_xyz, "robot_xyz")
        k_obj = max(1, int(top_k_objects))
        k_kf = max(1, int(top_k_keyframes))
        temp = max(1e-3, float(temperature))

        # --- Stage 1A: Score 3D object instances ---
        raw_obj_hits: list[tuple[float, dict[str, Any]]] = []
        for obj in self.graph.objects.values():
            meta = self._object_meta.get(obj.object_id)
            is_stale = bool(meta.stale) if meta is not None else False
            if is_stale and not include_stale:
                continue
            if not include_stale and self._is_object_refuted_for_query(obj, meta, q_str):
                continue

            lbl_score = _label_match_score(q_str, obj.label) if q_str else 1.0
            if q_str and _label_strict_match(q_str, obj.label):
                # Avoid penalizing richer multi-word labels (e.g. 'glass vase' vs 'vase')
                # by a 45-point cliff that would mask competing 3D instances.
                q_n = max(1, len(q_tokens))
                c_n = max(q_n, len(_tokenize_list(obj.label)))
                lbl_score = max(lbl_score, 85.0 + 15.0 * (q_n / float(c_n)))
            desc_score = 0.0
            ctx_score = 0.0
            emb_bonus = 0.0
            obs_cnt = 1
            if meta is not None:
                obs_cnt = max(1, int(meta.observation_count))
                desc_text = " ".join(p for p in (meta.description, " ".join(meta.attributes)) if p)
                if q_str and desc_text:
                    desc_score = 0.85 * _label_match_score(q_str, desc_text)
                if q_str and meta.spatial_context:
                    ctx_score = 0.55 * _label_match_score(q_str, meta.spatial_context)
                cos = _cosine_similarity(q_emb, meta.embedding)
                if cos is not None and cos > 0.0:
                    emb_bonus = 60.0 * cos

            base_sem = max(lbl_score, desc_score, ctx_score) + 0.15 * min(lbl_score, desc_score) + emb_bonus
            if base_sem <= 0.0:
                continue

            # Multi-view fusion bonus (rewards instances confirmed across multiple frames)
            mv_bonus = 8.0 * min(1.0, math.log1p(obs_cnt - 1) / math.log1p(3))
            # Optional 3D extent filter (penalize oversized mismatches, e.g. 2m couch for 'vase')
            extent_penalty = 0.0
            max_ext = float(max(obj.local_extent_xyz)) if obj.local_extent_xyz else 0.0
            if expected_max_extent_m is not None and max_ext > float(expected_max_extent_m) * 1.5:
                extent_penalty = 25.0

            dist_m = None
            prox_bonus = 0.0
            if ref_xyz is not None:
                dist_m = float(
                    np.linalg.norm(np.asarray(obj.world_center_xyz) - np.asarray(ref_xyz))
                )
                prox_bonus = 2.0 / (1.0 + 0.25 * dist_m)

            total_score = max(0.0, base_sem + mv_bonus + prox_bonus - extent_penalty)
            kf_best = (
                meta.last_observed_keyframe_id
                if (meta is not None and meta.last_observed_keyframe_id)
                else obj.anchor_keyframe_id
            )
            rgb_path = self.graph.keyframe_rgb_paths.get(kf_best) or self.graph.keyframe_rgb_paths.get(
                obj.anchor_keyframe_id
            )
            row: dict[str, Any] = {
                "object_id": obj.object_id,
                "label": obj.label,
                "room_id": obj.room_id,
                "floor_id": self._floor_for_object(obj),
                "keyframe_id": kf_best,
                "rgb_path": rgb_path,
                "world_xyz": [round(float(v), 3) for v in obj.world_center_xyz],
                "extent_xyz_m": [round(float(v), 3) for v in obj.local_extent_xyz],
                "observation_count": obs_cnt,
                "confidence": round(float(obj.confidence), 3),
                "coarse_score": round(total_score, 2),
                "label_score": round(lbl_score, 2),
            }
            if meta is not None:
                if meta.description:
                    row["description"] = meta.description
                if meta.attributes:
                    row["attributes"] = list(meta.attributes)
                if meta.spatial_context:
                    row["spatial_context"] = meta.spatial_context
            if dist_m is not None:
                row["distance_m"] = round(dist_m, 2)
            raw_obj_hits.append((total_score, row))

        raw_obj_hits.sort(key=lambda item: (-item[0], float(item[1].get("distance_m", 0.0))))
        # Spatial NMS over all distinct 3D hypotheses BEFORE top-K display truncation
        nms_objects: list[dict[str, Any]] = []
        for _score, cand in raw_obj_hits:
            c_xyz = cand["world_xyz"]
            if any(
                abs(c_xyz[2] - prev["world_xyz"][2]) <= 0.8
                and _xy_dist(c_xyz, prev["world_xyz"]) < float(spatial_nms_m)
                for prev in nms_objects
            ):
                continue
            nms_objects.append(cand)
        top_objects = nms_objects[:k_obj]

        # --- Stage 1B: Score Keyframes (rich descriptions + surface/container priors) ---
        kf_scores: list[tuple[float, dict[str, Any]]] = []
        for kf_id, pose in self.graph.keyframe_poses.items():
            rgb_path = self.graph.keyframe_rgb_paths.get(kf_id)
            if not rgb_path:
                continue
            kmeta = self._keyframe_meta.get(kf_id)
            score = 0.0
            reasons: list[str] = []

            if kmeta is not None:
                if q_str and kmeta.scene_description:
                    s_desc = _label_match_score(q_str, kmeta.scene_description)
                    if s_desc > 0.0:
                        score += s_desc
                        reasons.append("scene_description")
                if q_str and kmeta.room_type:
                    s_room = 0.6 * _label_match_score(q_str, kmeta.room_type)
                    if s_room > 0.0:
                        score += s_room
                        reasons.append("room_type")
                if q_str and kmeta.surfaces:
                    surf_joined = " ".join(kmeta.surfaces)
                    s_surf = 0.8 * _label_match_score(q_str, surf_joined)
                    if s_surf > 0.0:
                        score += s_surf
                        reasons.append("surface_match")
                    else:
                        surf_toks = _tokenize(surf_joined)
                        if surf_toks & SUPPORT_SURFACE_KEYWORDS:
                            # Container/support surface prior for unsegmented small objects
                            score += 6.0 + min(4.0, 1.0 * len(kmeta.surfaces))
                            reasons.append("support_surface_prior")
                cos_kf = _cosine_similarity(q_emb, kmeta.embedding)
                if cos_kf is not None and cos_kf > 0.0:
                    score += 60.0 * cos_kf
                    reasons.append("visual_embedding")

            # Also reward keyframes hosting matched L2 objects or known supporting furniture
            kf_objs = [
                o
                for o in self.graph.objects.values()
                if o.anchor_keyframe_id == kf_id
                or (
                    self._object_meta.get(o.object_id) is not None
                    and self._object_meta[o.object_id].last_observed_keyframe_id == kf_id
                )
            ]
            for o in kf_objs:
                ometa = self._object_meta.get(o.object_id)
                if ometa is not None and ometa.stale and not include_stale:
                    continue
                if q_str and _label_match_score(q_str, o.label) > 0.0:
                    score += 25.0
                    if "linked_object" not in reasons:
                        reasons.append("linked_object")
                elif _tokenize(o.label) & SUPPORT_SURFACE_KEYWORDS:
                    score += 4.0
                    if "object_surface_prior" not in reasons:
                        reasons.append("object_surface_prior")

            if score <= 0.0:
                continue
            pos = pose[:3, 3]
            dist_kf = None
            if ref_xyz is not None:
                dist_kf = float(np.linalg.norm(pos - np.asarray(ref_xyz)))
                score += 1.5 / (1.0 + 0.25 * dist_kf)
            kf_entry: dict[str, Any] = {
                "keyframe_id": kf_id,
                "rgb_path": rgb_path,
                "pose_xyz": [round(float(v), 3) for v in pos],
                "coarse_score": round(score, 2),
                "match_reasons": reasons,
            }
            if kmeta is not None:
                if kmeta.room_type:
                    kf_entry["room_type"] = kmeta.room_type
                if kmeta.scene_description:
                    kf_entry["scene_description"] = kmeta.scene_description
                if kmeta.surfaces:
                    kf_entry["surfaces"] = list(kmeta.surfaces)
            if dist_kf is not None:
                kf_entry["distance_m"] = round(dist_kf, 2)
            kf_scores.append((score, kf_entry))

        kf_scores.sort(key=lambda item: (-item[0], float(item[1].get("distance_m", 0.0))))
        top_keyframes: list[dict[str, Any]] = []
        seen_kf_rgb: set[str] = set()
        for _sc, entry in kf_scores:
            if entry["rgb_path"] in seen_kf_rgb:
                continue
            seen_kf_rgb.add(entry["rgb_path"])
            top_keyframes.append(entry)
            if len(top_keyframes) >= k_kf:
                break

        # --- Stage 2: Scene-Q Temperature-Scaled Confidence Gate ---
        # Compute softmax & margin over ALL spatially-NMS'd competitors BEFORE top_k truncation.
        unverified_producers = {"opencode_vlm", "opencode_vlm_unverified"}
        if nms_objects:
            logits = np.array([float(o["coarse_score"]) / temp for o in nms_objects], dtype=np.float64)
            logits -= float(np.max(logits))
            probs = np.exp(logits)
            probs /= float(np.sum(probs))
            for obj_row, p in zip(top_objects, probs[: len(top_objects)]):
                obj_row["prob"] = round(float(p), 3)
            top1_prob = float(probs[0])
            margin = float(probs[0] - probs[1]) if len(nms_objects) >= 2 else top1_prob
            top1_obj = nms_objects[0]
            top1_score = float(top1_obj["coarse_score"])
            top1_obs = int(top1_obj.get("observation_count", 1))
            top1_conf = float(top1_obj.get("confidence", 0.0))
            top1_meta = self._object_meta.get(str(top1_obj["object_id"]))
            top1_prod = top1_meta.producer if top1_meta is not None else ""
            top1_unverified = top1_prod in unverified_producers
            needs_l3 = (
                top1_unverified
                or top1_conf < 0.65
                or top1_score < float(confidence_min_score)
                or (len(nms_objects) >= 2 and margin < float(confidence_margin_threshold))
                or (top1_obs <= 1 and float(top1_obj.get("label_score", 0.0)) < 100.0)
            )
        else:
            top1_prob = 0.0
            margin = 0.0
            needs_l3 = bool(top_keyframes)

        # Deduplicated Top-K L3 RGB paths for selective VLM / task-conditioned verification
        l3_paths: list[str] = []
        if needs_l3:
            for o in nms_objects:
                rp = o.get("rgb_path")
                if isinstance(rp, str) and rp and rp not in l3_paths:
                    l3_paths.append(rp)
                if len(l3_paths) >= max(1, int(max_l3_images)):
                    break
            if len(l3_paths) < max(1, int(max_l3_images)):
                for kf in top_keyframes:
                    rp = kf.get("rgb_path")
                    if isinstance(rp, str) and rp and rp not in l3_paths:
                        l3_paths.append(rp)
                    if len(l3_paths) >= max(1, int(max_l3_images)):
                        break

        return {
            "query": q_str,
            "map_revision": self.map_revision,
            "top_objects": top_objects,
            "top_keyframes": top_keyframes,
            "top1_prob": round(top1_prob, 3),
            "confidence_margin": round(margin, 3),
            "needs_l3_verification": bool(needs_l3),
            "l3_verify_rgb_paths": l3_paths,
            "zone_coverage": self.zone_coverage_summary(robot_xyz),
        }

    def _support_z_for_object(self, obj: ObjectNode) -> float:
        """Return navigable floor/support Z for an object (anchor KF or room centroid)."""
        kf_pose = self.graph.keyframe_poses.get(obj.anchor_keyframe_id)
        if kf_pose is not None and np.all(np.isfinite(kf_pose[:3, 3])):
            return float(kf_pose[2, 3])
        if obj.room_id and obj.room_id in self.graph.rooms:
            return float(self.graph.rooms[obj.room_id].centroid_xyz[2])
        return float(obj.world_center_xyz[2])

    def _floor_for_robot(self, robot_xyz: Sequence[float]) -> str | None:
        pos = np.asarray(_finite_xyz(robot_xyz, "robot_xyz"), dtype=np.float64)
        if self.graph.rooms:
            best_room = min(
                self.graph.rooms.values(),
                key=lambda r: (
                    abs(float(r.centroid_xyz[2]) - float(pos[2])) > self.same_floor_dz_m,
                    float(np.linalg.norm(np.asarray(r.centroid_xyz) - pos)),
                ),
            )
            if abs(float(best_room.centroid_xyz[2]) - float(pos[2])) <= self.same_floor_dz_m:
                return best_room.floor_id
        if self.graph.floors:
            best_floor = min(
                self.graph.floors.values(),
                key=lambda f: abs(float(f.z_mean_m) - float(pos[2])),
            )
            if abs(float(best_floor.z_mean_m) - float(pos[2])) <= self.same_floor_dz_m:
                return best_floor.floor_id
        return None

    def narrative_summary(
        self,
        *,
        robot_xyz: Sequence[float] | None = None,
        target_label: str | None = None,
        memory_candidates: Sequence[dict[str, Any]] | None = None,
    ) -> str:
        """Return ONE concise prose paragraph summarizing global spatial memory."""
        n_floors = len(self.graph.floors)
        n_rooms = len(self.graph.rooms)
        n_stairs = len(self.graph.stairs)
        n_doors = len(self.graph.doorways)
        active_objs = [
            obj
            for obj in self.graph.objects.values()
            if not (
                self._object_meta.get(obj.object_id) is not None
                and self._object_meta[obj.object_id].stale
            )
        ]
        active_fails = sum(1 for r in self._attempts if r.is_geographic_failure and not r.stale)

        parts: list[str] = [
            f"当前空间记忆版本 rev={self.map_revision}，已构建 {n_floors} 个楼层、"
            f"{n_rooms} 个房间/区域、{n_doors} 个门洞与 {n_stairs} 条楼梯连接，"
            f"共记录 {len(active_objs)} 个有效语义地标。"
        ]

        if robot_xyz is not None and self.graph.rooms:
            pos = np.asarray(_finite_xyz(robot_xyz, "robot_xyz"))
            nearest_room = min(
                self.graph.rooms.values(),
                key=lambda r: float(np.linalg.norm(np.asarray(r.centroid_xyz) - pos)),
            )
            r_dist = float(np.linalg.norm(np.asarray(nearest_room.centroid_xyz) - pos))
            alias_str = (
                f"（{nearest_room.alias}）"
                if nearest_room.alias and nearest_room.alias != nearest_room.room_id
                else ""
            )
            parts.append(
                f"机器人当前最接近 {nearest_room.floor_id}/{nearest_room.room_id}{alias_str}"
                f"（距中心约 {r_dist:.1f} m）。"
            )

        if target_label:
            if memory_candidates is not None:
                cands = list(memory_candidates)
            elif robot_xyz is not None:
                cands = self.memory_goal_candidates(robot_xyz, target_label=target_label)
            else:
                cands = []
            if cands:
                brief = "；".join(
                    f"{c.get('id', 'M?')}: {c['label']}({c['object_id']}@{c.get('room_id') or 'open'}, "
                    f"[{c['object_xyz'][0]:.1f},{c['object_xyz'][1]:.1f},{c['object_xyz'][2]:.1f}])"
                    for c in cands[:3]
                )
                parts.append(
                    f"全局记忆中已命中与目标“{target_label}”相关的地标：{brief}。"
                )
            else:
                matched = self.l2_submap_entities(label=target_label, include_stale=False)["objects"]
                if matched:
                    brief = "；".join(
                        f"{o['label']}({o['object_id']}@{o['room_id'] or 'open'}, "
                        f"[{o['world_xyz'][0]:.1f},{o['world_xyz'][1]:.1f},{o['world_xyz'][2]:.1f}])"
                        for o in matched[:3]
                    )
                    parts.append(
                        f"全局记忆中已命中与目标“{target_label}”相关的地标：{brief}。"
                    )
                else:
                    parts.append(f"全局记忆中暂未记录与目标“{target_label}”匹配的地标，需继续探索。")
        elif active_objs:
            top_labels = sorted({o.label for o in active_objs})[:5]
            parts.append(f"代表性已记住地标包括：{', '.join(top_labels)}。")

        if active_fails > 0:
            parts.append(f"当前存在 {active_fails} 处活跃失败黑名单区域（已自动过滤高危候选）。")
        parts.append("如需查询特定房间完整物体列表、精确坐标或历史关键帧原图，请调用 query_memory 工具回想。")
        return "".join(parts)

    def memory_goal_candidates(
        self,
        robot_xyz: Sequence[float],
        *,
        target_label: str | None = None,
        standoff_m: float = 1.0,
        max_candidates: int = 3,
        approach_xy: Callable[[Sequence[float], Sequence[float]], tuple[float, float] | None]
        | None = None,
    ) -> list[dict[str, Any]]:
        """Project globally remembered target objects into safe standoff M1..M* goto candidates.

        ``approach_xy`` 为精停 profile 的实测站位投影回调；缺省时完全沿用解析退让旧行为。
        """
        pos = np.asarray(_finite_xyz(robot_xyz, "robot_xyz"), dtype=np.float64)
        matches = self.l2_submap_entities(label=target_label, include_stale=False)["objects"]
        if not matches:
            return []

        ranked: list[tuple[float, float, float, dict[str, Any]]] = []
        for obj in matches:
            node = self.graph.objects.get(obj["object_id"])
            goal_z = (self._support_z_for_object(node) if node is not None
                      else float(obj["world_xyz"][2]))
            projection = project_object_xy(
                obj["world_xyz"], pos, standoff_m=standoff_m, approach_xy=approach_xy
            )
            if projection is None:
                continue
            (goal_x, goal_y), dist_to_obj = projection
            ranked.append(
                (
                    -float(obj.get("match_score", 1.0)),
                    -int(obj.get("observation_count", 1)),
                    dist_to_obj,
                    {
                        "kind": "memory_target",
                        "object_id": obj["object_id"],
                        "label": obj["label"],
                        "description": str(obj.get("description", ""))[:80],
                        "spatial_context": str(obj.get("spatial_context", ""))[:60],
                        "observation_count": int(obj.get("observation_count", 1)),
                        "room_id": obj["room_id"],
                        "keyframe_id": obj.get("keyframe_id"),
                        "xy": [round(goal_x, 2), round(goal_y, 2)],
                        "z": round(goal_z, 3),
                        "object_xyz": obj["world_xyz"],
                        "dist_m": round(dist_to_obj, 2),
                        "clearance_m": None,
                        "clearance_known": False,
                        "turn_safe": None,
                    },
                )
            )

        ranked.sort(key=lambda item: (item[0], item[1], item[2]))
        out: list[dict[str, Any]] = []
        for idx, (_, _, _, cand) in enumerate(ranked[: max(1, int(max_candidates))], start=1):
            cand["id"] = f"M{idx}"
            out.append(cand)
        return out

    # ------------------------------------------------------------------
    # Pre-STOP Geometric & Evidence Verification
    # ------------------------------------------------------------------

    def verify_stop_claim(
        self,
        robot_xyz: Sequence[float],
        *,
        target_label: str | None = None,
        target_object_id: str | None = None,
        target_room_id: str | None = None,
        stop_radius_m: float | None = None,
        require_fresh: bool = True,
        require_current_keyframe_id: str | None = None,
        allowed_aliases: Sequence[str] = (),
        excluded_producers: Iterable[str] = (),
    ) -> StopVerificationResult:
        """Verify whether an agent's STOP claim is geometrically & freshly supported."""
        pos = _finite_xyz(robot_xyz, "robot_xyz")
        max_dist = self.default_stop_radius_m if stop_radius_m is None else float(stop_radius_m)
        # 无论调用方是否传入 excluded_producers，默认强制拒绝未知来源 ("unknown") 的历史/缺失三元组
        excluded_set = {normalize_producer(p) for p in excluded_producers if p is not None and str(p).strip()} | {"unknown"}
        robot_floor = self._floor_for_robot(pos)

        object_requested = (target_object_id is not None) or (target_label is not None)
        if object_requested:
            raw_matches: list[ObjectNode] = []
            if target_object_id is not None:
                obj = self.graph.objects.get(target_object_id)
                if obj is not None:
                    meta = self._object_meta.get(obj.object_id)
                    if not self._is_object_refuted_for_query(obj, meta, target_label):
                        raw_matches.append(obj)
            elif target_label is not None:
                for obj in self.graph.objects.values():
                    if target_room_id is not None and obj.room_id != target_room_id:
                        continue
                    meta = self._object_meta.get(obj.object_id)
                    if self._is_object_refuted_for_query(obj, meta, target_label):
                        continue
                    if _label_strict_match(target_label, obj.label, allowed_aliases):
                        raw_matches.append(obj)

            if not raw_matches:
                self._premature_stop_rejects += 1
                return StopVerificationResult(
                    allowed=False,
                    reason="no_matching_target_in_memory",
                )

            verified_matches: list[ObjectNode] = []
            for obj in raw_matches:
                meta = self._object_meta.get(obj.object_id)
                if (
                    require_current_keyframe_id is not None
                    and meta is not None
                    and require_current_keyframe_id in meta.keyframe_verified_obs
                ):
                    kf_item = meta.keyframe_verified_obs[require_current_keyframe_id]
                    kf_prod = (
                        normalize_producer(kf_item[2])
                        if len(kf_item) >= 3
                        else "unknown"
                    )
                    if kf_prod in excluded_set:
                        continue
                else:
                    prod = normalize_producer(meta.producer if meta is not None else obj.producer)
                    obj_prod = normalize_producer(obj.producer)
                    if prod in excluded_set or obj_prod in excluded_set:
                        continue
                verified_matches.append(obj)

            if not verified_matches:
                self._premature_stop_rejects += 1
                return StopVerificationResult(
                    allowed=False,
                    reason="unverified_self_reported_evidence",
                )

            fresh_matches: list[ObjectNode] = []
            stale_matches: list[ObjectNode] = []
            for obj in verified_matches:
                meta = self._object_meta.get(obj.object_id)
                if meta is not None and meta.stale:
                    stale_matches.append(obj)
                else:
                    fresh_matches.append(obj)

            if require_fresh and not fresh_matches:
                nearest_stale = min(
                    stale_matches,
                    key=lambda o: float(np.linalg.norm(np.asarray(o.world_center_xyz) - np.asarray(pos))),
                )
                dist = float(np.linalg.norm(np.asarray(nearest_stale.world_center_xyz) - np.asarray(pos)))
                obj_floor = self._floor_for_object(nearest_stale)
                support_z = self._support_z_for_object(nearest_stale)
                same_floor = (
                    (robot_floor == obj_floor)
                    if (robot_floor is not None and obj_floor is not None)
                    else (abs(support_z - pos[2]) <= self.same_floor_dz_m)
                )
                meta = self._object_meta.get(nearest_stale.object_id)
                self._stale_belief_rejects += 1
                self._premature_stop_rejects += 1
                return StopVerificationResult(
                    allowed=False,
                    reason="target_evidence_stale",
                    matched_object_id=nearest_stale.object_id,
                    matched_room_id=nearest_stale.room_id,
                    distance_m=dist,
                    same_floor=same_floor,
                    evidence_stale=True,
                    range_source=(meta.range_source if meta is not None else "memory_anchor"),
                    evidence_frame=(meta.evidence_frame if meta is not None else None),
                    evidence_stamp_s=(meta.evidence_stamp_s if meta is not None else None),
                )

            pool = fresh_matches if require_fresh else verified_matches
            evaluated: list[tuple[bool, bool, float, ObjectNode, bool]] = []
            for obj in pool:
                meta = self._object_meta.get(obj.object_id)
                is_stale = bool(meta.stale) if meta is not None else False
                in_cur_kf = True
                eval_xyz = np.asarray(obj.world_center_xyz, dtype=np.float64)
                if require_current_keyframe_id is not None:
                    if meta is not None and require_current_keyframe_id in meta.keyframe_verified_obs:
                        kf_item = meta.keyframe_verified_obs[require_current_keyframe_id]
                        cur_label = kf_item[0]
                        cur_world_xyz = kf_item[1]
                        cur_producer = (
                            normalize_producer(kf_item[2])
                            if len(kf_item) >= 3
                            else "unknown"
                        )
                        lbl_ok = True if target_label is None else _label_strict_match(
                            target_label, cur_label, allowed_aliases
                        )
                        in_cur_kf = bool(lbl_ok and (cur_producer not in excluded_set))
                        if in_cur_kf:
                            eval_xyz = np.asarray(cur_world_xyz, dtype=np.float64)
                    else:
                        # 严格当前帧验证只认 keyframe_verified_obs 中的本帧三元组实测记录；
                        # 不再回退信任缺少逐帧记录的对象级 last_verified_label / anchor_keyframe_id。
                        in_cur_kf = False
                dist = float(np.linalg.norm(eval_xyz - np.asarray(pos)))
                obj_floor = self._floor_for_object(obj)
                support_z = self._support_z_for_object(obj)
                same_floor = (
                    (robot_floor == obj_floor)
                    if (robot_floor is not None and obj_floor is not None)
                    else (abs(support_z - pos[2]) <= self.same_floor_dz_m)
                )
                evaluated.append((same_floor, in_cur_kf, dist, obj, is_stale))

            # Prefer same-floor + current-frame-confirmed candidates first, then shortest distance
            evaluated.sort(key=lambda item: (not item[0], not item[1], item[2]))
            same_floor, in_cur_kf, best_dist, best_obj, is_stale = evaluated[0]
            meta = self._object_meta.get(best_obj.object_id)
            r_src = meta.range_source if meta is not None else "memory_anchor"
            ev_frame = meta.evidence_frame if meta is not None else None
            ev_stamp = meta.evidence_stamp_s if meta is not None else None

            if not same_floor:
                self._premature_stop_rejects += 1
                return StopVerificationResult(
                    allowed=False,
                    reason="different_floor_z_mismatch",
                    matched_object_id=best_obj.object_id,
                    matched_room_id=best_obj.room_id,
                    distance_m=best_dist,
                    same_floor=False,
                    evidence_stale=is_stale,
                    range_source=r_src,
                    evidence_frame=ev_frame,
                    evidence_stamp_s=ev_stamp,
                )
            if require_current_keyframe_id is not None and not in_cur_kf:
                self._premature_stop_rejects += 1
                return StopVerificationResult(
                    allowed=False,
                    reason="requires_current_frame_visual_confirmation",
                    matched_object_id=best_obj.object_id,
                    matched_room_id=best_obj.room_id,
                    distance_m=best_dist,
                    same_floor=True,
                    evidence_stale=is_stale,
                    range_source=r_src,
                    evidence_frame=ev_frame,
                    evidence_stamp_s=ev_stamp,
                )
            if best_dist > max_dist:
                self._premature_stop_rejects += 1
                return StopVerificationResult(
                    allowed=False,
                    reason="target_beyond_stop_radius",
                    matched_object_id=best_obj.object_id,
                    matched_room_id=best_obj.room_id,
                    distance_m=best_dist,
                    same_floor=True,
                    evidence_stale=is_stale,
                    range_source=r_src,
                    evidence_frame=ev_frame,
                    evidence_stamp_s=ev_stamp,
                )
            return StopVerificationResult(
                allowed=True,
                reason="verified_object_proximity",
                matched_object_id=best_obj.object_id,
                matched_room_id=best_obj.room_id,
                distance_m=best_dist,
                same_floor=True,
                evidence_stale=is_stale,
                range_source=r_src,
                evidence_frame=ev_frame,
                evidence_stamp_s=ev_stamp,
            )

        if target_room_id is not None and target_room_id in self.graph.rooms:
            room = self.graph.rooms[target_room_id]
            dist = float(np.linalg.norm(np.asarray(room.centroid_xyz) - np.asarray(pos)))
            same_floor = abs(float(room.centroid_xyz[2]) - pos[2]) <= self.same_floor_dz_m
            room_half_diag = 0.5 * float(
                np.linalg.norm(
                    np.asarray(room.bounds_max_xyz[:2]) - np.asarray(room.bounds_min_xyz[:2])
                )
            )
            if same_floor and dist <= max(max_dist, room_half_diag):
                return StopVerificationResult(
                    allowed=True,
                    reason="verified_room_occupancy",
                    matched_room_id=room.room_id,
                    distance_m=dist,
                    same_floor=True,
                    evidence_stale=False,
                    range_source="room_occupancy",
                )
            self._premature_stop_rejects += 1
            return StopVerificationResult(
                allowed=False,
                reason=("different_floor_z_mismatch" if not same_floor else "outside_target_room"),
                matched_room_id=room.room_id,
                distance_m=dist,
                same_floor=same_floor,
                evidence_stale=False,
                range_source="room_occupancy",
            )

        self._premature_stop_rejects += 1
        return StopVerificationResult(
            allowed=False,
            reason="no_matching_target_in_memory",
        )
