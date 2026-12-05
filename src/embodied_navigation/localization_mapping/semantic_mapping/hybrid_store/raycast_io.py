"""``HybridSceneStore`` 的三角形集合 Moller-Trumbore 光线投射与磁盘持久化混入类。"""

from __future__ import annotations

from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Mapping, Sequence
import uuid

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json

from .types import (
    HYBRID_STORE_SCHEMA,
    DetailPointResidual,
    HybridObjectRecord,
    PlanarMeshPatch,
    SkeletonEdge,
    SupportSurfaceMeta,
)


class _AnchorBVH:
    """基于中位数划分的局部 AABB 层次包围盒（叶节点预计算三角形边向量）。"""

    def __init__(self, triangles, owners, order):
        self.owners = owners
        self.order = np.asarray(order)
        self.a = triangles[:, 0].copy()
        self.e1 = triangles[:, 1] - self.a
        self.e2 = triangles[:, 2] - self.a
        self.scale = np.linalg.norm(self.e1, axis=1) * np.linalg.norm(self.e2, axis=1)
        lo, hi = triangles.min(axis=1), triangles.max(axis=1)
        centers = (lo + hi) * 0.5
        self.nodes = [None]
        pending = [(0, np.arange(len(triangles)))]
        while pending:
            node, ids = pending.pop()
            lower, upper = lo[ids].min(axis=0), hi[ids].max(axis=0)
            children = ()
            if len(ids) > 16:
                axis = np.argmax(np.ptp(centers[ids], axis=0))
                mid = len(ids) // 2
                split = ids[np.argpartition(centers[ids, axis], mid)]
                children = (len(self.nodes), len(self.nodes) + 1)
                self.nodes.extend([None, None])
                pending.extend(zip(children, (split[:mid], split[mid:])))
                ids = None
            self.nodes[node] = (lower.tolist(), upper.tolist(), children, ids)

    def first_hit(self, origin, direction, lower_t, upper_t):
        eps = 32 * np.finfo(float).eps
        inv_dir = [1.0 / x if x else None for x in direction.tolist()]
        o = origin.tolist()
        pending = [0]
        best = None
        while pending:
            lower, upper, children, ids = self.nodes[pending.pop()]
            near, far = lower_t, upper_t
            for i, inv in enumerate(inv_dir):
                if inv is None:
                    if o[i] < lower[i] or o[i] > upper[i]:
                        break
                else:
                    t0, t1 = (lower[i] - o[i]) * inv, (upper[i] - o[i]) * inv
                    near, far = max(near, min(t0, t1)), min(far, max(t0, t1))
                    if near > far:
                        break
            else:
                if children:
                    pending.extend(children)
                    continue
                h = np.cross(direction, self.e2[ids])
                det = np.einsum("ij,ij->i", self.e1[ids], h)
                ok = np.abs(det) > eps * self.scale[ids]
                divisor = np.where(ok, det, 1.0)
                s = origin - self.a[ids]
                q = np.cross(s, self.e1[ids])
                u = np.einsum("ij,ij->i", s, h) / divisor
                v = (q @ direction) / divisor
                t = np.einsum("ij,ij->i", self.e2[ids], q) / divisor
                hits = np.flatnonzero(ok & (u >= -eps) & (v >= -eps) & (u + v <= 1 + eps)
                                      & (t >= lower_t) & (t <= upper_t))
                if len(hits):
                    i = min(hits, key=lambda j: (t[j], self.order[ids[j]]))
                    candidate = (float(t[i]), self.order[ids[i]], self.owners[ids[i]])
                    if best is None or candidate < best:
                        best = candidate
                        upper_t = best[0]
        return best


class _HybridStoreRaycastIOMixin:
    """查询刚性局部几何并序列化其锚点绑定关系。"""

    def _build_anchor_indices(self):
        groups = {}
        sequence = 0
        def add(anchor, vertices, faces, owner):
            nonlocal sequence
            if len(faces):
                triangles, owners, order = groups.setdefault(anchor, ([], [], []))
                triangles.append(vertices[faces])
                owners.extend([owner] * len(faces))
                order.extend(range(sequence, sequence + len(faces)))
                sequence += len(faces)
        for patch in self.planar_patches:
            add(patch.anchor_observation_id, patch.vertices_anchor, patch.faces,
                (patch.plane_id, f"plane_{patch.plane_kind}"))
        for obj in self.objects:
            add(obj.anchor_observation_id, obj.mesh_vertices_anchor, obj.mesh_faces,
                (obj.object_id, "object_mesh"))
        return {key: _AnchorBVH(np.concatenate(triangles), owners, order)
                for key, (triangles, owners, order) in groups.items()}

    def raycast_first_hit(
        self, origin_world: Sequence[float], direction_world: Sequence[float], *,
        max_range_m: float = 12.0, min_range_m: float = 0.05,
    ) -> dict[str, Any] | None:
        """在米制射程范围内查找最近的双面三角形交点。"""
        origin = np.asarray(origin_world, dtype=float).reshape(3)
        direction = np.asarray(direction_world, dtype=float).reshape(3)
        if not (np.isfinite(origin).all() and np.isfinite(direction).all()):
            raise ValueError("ray origin and direction must be finite")
        if not (0 <= min_range_m <= max_range_m and math.isfinite(min_range_m)):
            raise ValueError("invalid ray range")
        scale = np.max(np.abs(direction))
        if not scale:
            raise ValueError("direction_world must be non-zero")
        direction = direction / scale
        direction /= np.linalg.norm(direction)
        with self._lock:
            if self._anchor_indices is None:
                self._anchor_indices = self._build_anchor_indices()
            poses = self.anchor_poses_world
        best = None
        for anchor, tree in self._anchor_indices.items():
            pose = poses[anchor]
            rotation = pose[:3, :3]
            hit = tree.first_hit((origin - pose[:3, 3]) @ rotation, direction @ rotation,
                                 min_range_m, best[0] if best else max_range_m)
            if hit is not None and (best is None or hit < best):
                best = hit
        if best is None:
            return None
        distance, _, (entity, kind) = best
        return {"distance_m": distance, "entity_id": entity, "entity_kind": kind,
                "hit_world_xyz": (origin + distance * direction).tolist()}

    def save(self, directory: str | Path) -> Path:
        with self._lock:
            return self._save_snapshot(directory)

    def _save_snapshot(self, directory: str | Path) -> Path:
        out_dir = Path(directory)
        out_dir.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}

        planes_meta: list[dict[str, Any]] = []
        for p in self.planar_patches:
            v_key = f"{p.plane_id}__v"
            f_key = f"{p.plane_id}__f"
            arrays[v_key] = np.asarray(p.vertices_anchor, dtype=np.float64)
            arrays[f_key] = np.asarray(p.faces, dtype=np.int32)
            planes_meta.append(
                {
                    "plane_id": p.plane_id,
                    "plane_kind": p.plane_kind,
                    "submap_id": p.submap_id,
                    "anchor_observation_id": p.anchor_observation_id,
                    "normal_anchor": list(p.normal_anchor),
                    "center_anchor_xyz": list(p.center_anchor_xyz),
                    "center_world_xyz": list(p.center_world_xyz),
                    "area_m2": p.area_m2,
                    "source_point_count": p.source_point_count,
                    "source_observation_ids": list(p.source_observation_ids),
                    "residual_rms_m": p.residual_rms_m,
                    "pose_revision": p.pose_revision,
                    "v_key": v_key,
                    "f_key": f_key,
                }
            )

        objects_meta: list[dict[str, Any]] = []
        for o in self.objects:
            v_key = f"{o.object_id}__v"
            f_key = f"{o.object_id}__f"
            c_key = f"{o.object_id}__c"
            arrays[v_key] = np.asarray(o.mesh_vertices_anchor, dtype=np.float64)
            arrays[f_key] = np.asarray(o.mesh_faces, dtype=np.int32)
            arrays[c_key] = np.asarray(o.mesh_colors_rgb, dtype=np.uint8)
            objects_meta.append(
                {
                    "object_id": o.object_id,
                    "geometric_category": o.geometric_category,
                    "submap_id": o.submap_id,
                    "anchor_observation_id": o.anchor_observation_id,
                    "center_anchor_xyz": list(o.center_anchor_xyz),
                    "center_world_xyz": list(o.center_world_xyz),
                    "obb_extent_lwh_m": list(o.obb_extent_lwh_m),
                    "obb_yaw_anchor_rad": o.obb_yaw_anchor_rad,
                    "obb_dir_anchor": list(o.obb_dir_anchor),
                    "height_above_floor_m": o.height_above_floor_m,
                    "point_count": o.point_count,
                    "residual_id": o.residual_id,
                    "pose_revision": o.pose_revision,
                    "semantic_label": o.semantic_label,
                    "observation_ids": list(o.observation_ids),
                    "bottom_polygon_anchor": o.bottom_polygon_anchor,
                    "v_key": v_key,
                    "f_key": f_key,
                    "c_key": c_key,
                }
            )

        residuals_meta: list[dict[str, Any]] = []
        for r in self.detail_residuals.values():
            p_key = f"{r.residual_id}__pts"
            arrays[p_key] = np.asarray(r.points_anchor, dtype=np.float64)
            residuals_meta.append(
                {
                    "residual_id": r.residual_id,
                    "parent_entity_id": r.parent_entity_id,
                    "submap_id": r.submap_id,
                    "anchor_observation_id": r.anchor_observation_id,
                    "mean_residual_m": r.mean_residual_m,
                    "source_observation_ids": list(r.source_observation_ids),
                    "pose_revision": r.pose_revision,
                    "p_key": p_key,
                }
            )

        geom_filename = f"hybrid_geometry_rev{self.pose_revision}_{uuid.uuid4().hex[:8]}.npz"
        geom_path = out_dir / geom_filename
        fd, tmp_npz_name = tempfile.mkstemp(
            dir=out_dir, prefix=".hybrid_geometry.", suffix=".tmp.npz"
        )
        os.close(fd)
        tmp_npz = Path(tmp_npz_name)
        try:
            np.savez_compressed(tmp_npz, **arrays)
            os.replace(tmp_npz, geom_path)
        except BaseException:
            tmp_npz.unlink(missing_ok=True)
            raise

        manifest = {
            "schema": HYBRID_STORE_SCHEMA,
            "geometry_file": geom_filename,
            "pose_revision": self.pose_revision,
            "published_ns": self.published_ns,
            "raw_points_count": self.raw_points_count,
            "geometry_file_bytes": geom_path.stat().st_size,
            "resolved_revisions": self.resolved_revisions,
            **(
                {
                    "legacy_missing_revisions": True,
                    "legacy_revision_floor": int(
                        self.legacy_revision_floor
                        if self.legacy_revision_floor is not None
                        else self.pose_revision
                    ),
                }
                if self.legacy_missing_revisions
                else {}
            ),
            "anchor_submaps": self.anchor_submaps,
            "anchor_poses_world": {k: v.tolist() for k, v in self.anchor_poses_world.items()},
            "planar_patches": planes_meta,
            "objects": objects_meta,
            "detail_residuals": residuals_meta,
            "support_surfaces": [asdict(s) for s in self.support_surfaces],
            "skeleton_edges": [asdict(e) for e in self.skeleton_edges],
            "stats": self.compression_stats(),
        }
        atomic_write_json(out_dir / "hybrid_store.json", manifest)
        return out_dir / "hybrid_store.json"

    @classmethod
    def load(cls, directory: str | Path) -> "HybridSceneStore":
        root = Path(directory).resolve()
        manifest = json.loads((root / "hybrid_store.json").read_text(encoding="utf-8"))
        if manifest.get("schema") != HYBRID_STORE_SCHEMA:
            raise ValueError(f"unsupported hybrid store schema: {manifest.get('schema')!r}")
        geom_rel = str(manifest.get("geometry_file") or "hybrid_geometry.npz")
        geom_path = (root / geom_rel).resolve()
        if geom_path == root or not geom_path.is_relative_to(root):
            raise ValueError(f"geometry_file escapes store directory: {geom_rel!r}")
        with np.load(geom_path, allow_pickle=False) as arrays:
            planes = [
                PlanarMeshPatch(
                    plane_id=m["plane_id"],
                    plane_kind=m["plane_kind"],
                    submap_id=m["submap_id"],
                    anchor_observation_id=m["anchor_observation_id"],
                    vertices_anchor=np.asarray(arrays[m["v_key"]], dtype=np.float64),
                    faces=np.asarray(arrays[m["f_key"]], dtype=np.int32),
                    normal_anchor=tuple(m["normal_anchor"]),
                    center_anchor_xyz=tuple(m["center_anchor_xyz"]),
                    center_world_xyz=tuple(m["center_world_xyz"]),
                    area_m2=float(m["area_m2"]),
                    source_point_count=int(m["source_point_count"]),
                    source_observation_ids=tuple(m.get("source_observation_ids", (m["anchor_observation_id"],))),
                    residual_rms_m=float(m["residual_rms_m"]),
                    pose_revision=int(m["pose_revision"]),
                )
                for m in manifest.get("planar_patches", [])
            ]
            objs = [
                HybridObjectRecord(
                    object_id=m["object_id"],
                    geometric_category=m["geometric_category"],
                    submap_id=m["submap_id"],
                    anchor_observation_id=m["anchor_observation_id"],
                    mesh_vertices_anchor=np.asarray(arrays[m["v_key"]], dtype=np.float64),
                    mesh_faces=np.asarray(arrays[m["f_key"]], dtype=np.int32),
                    mesh_colors_rgb=np.asarray(arrays[m["c_key"]], dtype=np.uint8),
                    center_anchor_xyz=tuple(m["center_anchor_xyz"]),
                    center_world_xyz=tuple(m["center_world_xyz"]),
                    obb_extent_lwh_m=tuple(m["obb_extent_lwh_m"]),
                    obb_yaw_anchor_rad=float(m["obb_yaw_anchor_rad"]),
                    height_above_floor_m=float(m["height_above_floor_m"]),
                    point_count=int(m["point_count"]),
                    obb_dir_anchor=tuple(
                        m.get(
                            "obb_dir_anchor",
                            (
                                math.cos(float(m["obb_yaw_anchor_rad"])),
                                math.sin(float(m["obb_yaw_anchor_rad"])),
                                0.0,
                            ),
                        )
                    ),
                    residual_id=m.get("residual_id"),
                    pose_revision=int(m["pose_revision"]),
                    semantic_label=m.get("semantic_label"),
                    observation_ids=tuple(m.get("observation_ids", ())),
                    bottom_polygon_anchor=tuple(map(tuple, m.get("bottom_polygon_anchor", ()))),
                )
                for m in manifest.get("objects", [])
            ]
            residuals = [
                DetailPointResidual(
                    residual_id=m["residual_id"],
                    parent_entity_id=m["parent_entity_id"],
                    submap_id=m["submap_id"],
                    anchor_observation_id=m["anchor_observation_id"],
                    points_anchor=np.asarray(arrays[m["p_key"]], dtype=np.float64),
                    mean_residual_m=float(m["mean_residual_m"]),
                    source_observation_ids=tuple(m.get("source_observation_ids", ())),
                    pose_revision=int(m["pose_revision"]),
                )
                for m in manifest.get("detail_residuals", [])
            ]
        surfaces = [
            SupportSurfaceMeta(
                surface_id=s["surface_id"],
                parent_entity_id=s["parent_entity_id"],
                surface_kind=s["surface_kind"],
                submap_id=s["submap_id"],
                anchor_observation_id=s["anchor_observation_id"],
                center_anchor_xyz=tuple(s["center_anchor_xyz"]),
                normal_anchor=tuple(s["normal_anchor"]),
                extent_xy_m=tuple(s["extent_xy_m"]),
                center_world_xyz=tuple(s["center_world_xyz"]),
                obb_yaw_anchor_rad=float(s.get("obb_yaw_anchor_rad", 0.0)),
                obb_yaw_world_rad=float(s.get("obb_yaw_world_rad", 0.0)),
                obb_dir_anchor=tuple(
                    s.get(
                        "obb_dir_anchor",
                        (
                            math.cos(float(s.get("obb_yaw_anchor_rad", 0.0))),
                            math.sin(float(s.get("obb_yaw_anchor_rad", 0.0))),
                            0.0,
                        ),
                    )
                ),
                obb_dir_world=tuple(
                    s.get(
                        "obb_dir_world",
                        (
                            math.cos(float(s.get("obb_yaw_world_rad", 0.0))),
                            math.sin(float(s.get("obb_yaw_world_rad", 0.0))),
                            0.0,
                        ),
                    )
                ),
                contact_polygon_anchor=tuple(map(tuple, s.get("contact_polygon_anchor", ()))),
                traversable=bool(s.get("traversable", False)),
                supported_object_ids=tuple(s.get("supported_object_ids", ())),
                pose_revision=int(s.get("pose_revision", 0)),
            )
            for s in manifest.get("support_surfaces", [])
        ]
        resolved_rev_map = {
            str(k): int(v) for k, v in (manifest.get("resolved_revisions") or {}).items()
        }

        def _load_anchor_revisions(edge_dict: Mapping[str, Any]) -> tuple[tuple[str, int], ...]:
            if "anchor_revisions" in edge_dict and edge_dict.get("anchor_revisions") is not None:
                return tuple((str(pair[0]), int(pair[1])) for pair in edge_dict["anchor_revisions"])
            # 旧档缺 anchor_revisions 字段时，仅在存档 resolved_revisions 完整覆盖全部锚点时恢复绑定，否则置空拒绝历史回放
            req_oids = tuple(
                dict.fromkeys(
                    [
                        *(str(x) for x in (edge_dict.get("source_observation_ids") or ())),
                        str(edge_dict["anchor_observation_id"]),
                        *(
                            [str(edge_dict["end_anchor_observation_id"])]
                            if edge_dict.get("end_anchor_observation_id")
                            else []
                        ),
                    ]
                )
            )
            if req_oids and all(oid in resolved_rev_map for oid in req_oids):
                return tuple((oid, resolved_rev_map[oid]) for oid in req_oids)
            return ()

        edges = [
            SkeletonEdge(
                edge_id=e["edge_id"],
                parent_id=e["parent_id"],
                child_id=e["child_id"],
                relation=e["relation"],
                submap_id=e["submap_id"],
                anchor_observation_id=e["anchor_observation_id"],
                dof_kind=e.get("dof_kind", "static"),
                joint_origin_anchor=tuple(e.get("joint_origin_anchor", (0.0, 0.0, 0.0))),
                joint_axis_anchor=tuple(e.get("joint_axis_anchor", (0.0, 0.0, 1.0))),
                joint_limits=tuple(e.get("joint_limits", (0.0, 0.0))),
                clearance_m=e.get("clearance_m"),
                end_anchor_xyz=tuple(e["end_anchor_xyz"]) if e.get("end_anchor_xyz") is not None else None,
                end_anchor_observation_id=e.get("end_anchor_observation_id"),
                source_observation_ids=tuple(e.get("source_observation_ids", ())),
                anchor_revisions=_load_anchor_revisions(e),
            )
            for e in manifest.get("skeleton_edges", [])
        ]
        poses = {
            k: np.asarray(v, dtype=np.float64)
            for k, v in (manifest.get("anchor_poses_world") or {}).items()
        }
        has_resolved_revs = manifest.get("resolved_revisions") is not None
        legacy_missing = (not has_resolved_revs) or bool(
            manifest.get("legacy_missing_revisions", False)
        )
        raw_legacy_floor = manifest.get("legacy_revision_floor")
        legacy_floor = (
            int(manifest.get("pose_revision", 0))
            if raw_legacy_floor is None
            else int(raw_legacy_floor)
        ) if legacy_missing else None
        return cls(
            planar_patches=planes,
            objects=objs,
            detail_residuals=residuals,
            support_surfaces=surfaces,
            skeleton_edges=edges,
            anchor_poses_world=poses,
            resolved_revisions=resolved_rev_map,
            legacy_missing_revisions=legacy_missing,
            legacy_revision_floor=legacy_floor,
            anchor_submaps=manifest.get("anchor_submaps", {
                e.anchor_observation_id: e.submap_id for e in [*planes, *objs, *residuals]}),
            pose_revision=int(manifest.get("pose_revision", 0)),
            published_ns=manifest.get("published_ns"),
            raw_points_count=int(manifest.get("raw_points_count", 0)),
        )
