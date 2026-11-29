"""Triangle-soup Moller-Trumbore raycasting and disk persistence mixin for ``HybridSceneStore``."""

from __future__ import annotations

from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import tempfile
from typing import Any, Sequence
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
    _to_world,
)


class _HybridStoreRaycastIOMixin:
    """Mixin providing cached world triangle-soup raycasting and save/load serialization."""

    def _build_world_triangle_soup(
        self,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[tuple[str, str]]]:
        if self._tri_cache is not None and self._tri_cache_rev == self.pose_revision:
            return self._tri_cache

        v0_list: list[np.ndarray] = []
        v1_list: list[np.ndarray] = []
        v2_list: list[np.ndarray] = []
        owners: list[tuple[str, str]] = []

        for patch in self.planar_patches:
            T_wa = self.anchor_poses_world.get(patch.anchor_observation_id)
            if T_wa is None or len(patch.faces) == 0:
                continue
            vw = _to_world(patch.vertices_anchor, T_wa)
            f = patch.faces
            v0_list.append(vw[f[:, 0]])
            v1_list.append(vw[f[:, 1]])
            v2_list.append(vw[f[:, 2]])
            owners.extend([(patch.plane_id, f"plane_{patch.plane_kind}")] * len(f))

        for obj in self.objects:
            T_wa = self.anchor_poses_world.get(obj.anchor_observation_id)
            if T_wa is None or len(obj.mesh_faces) == 0:
                continue
            vw = _to_world(obj.mesh_vertices_anchor, T_wa)
            f = obj.mesh_faces
            v0_list.append(vw[f[:, 0]])
            v1_list.append(vw[f[:, 1]])
            v2_list.append(vw[f[:, 2]])
            owners.extend([(obj.object_id, "object_mesh")] * len(f))

        if not v0_list:
            empty = np.empty((0, 3), dtype=np.float64)
            self._tri_cache = (empty, empty, empty, [])
        else:
            self._tri_cache = (
                np.vstack(v0_list),
                np.vstack(v1_list),
                np.vstack(v2_list),
                owners,
            )
        self._tri_cache_rev = self.pose_revision
        return self._tri_cache

    def raycast_first_hit(
        self,
        origin_world: Sequence[float],
        direction_world: Sequence[float],
        *,
        max_range_m: float = 12.0,
        min_range_m: float = 0.05,
    ) -> dict[str, Any] | None:
        """Vectorized Moller-Trumbore ray-triangle first-hit query over hybrid meshes."""
        orig = np.asarray(origin_world, dtype=np.float64).reshape(3)
        d = np.asarray(direction_world, dtype=np.float64).reshape(3)
        d_norm = float(np.linalg.norm(d))
        if d_norm <= 1e-12:
            raise ValueError("direction_world must be non-zero")
        d = d / d_norm

        v0, v1, v2, owners = self._build_world_triangle_soup()
        if len(v0) == 0:
            return None

        e1 = v1 - v0
        e2 = v2 - v0
        h = np.cross(d[None, :], e2)
        a = np.einsum("ij,ij->i", e1, h)
        valid = np.abs(a) > 1e-8
        if not np.any(valid):
            return None

        idx = np.where(valid)[0]
        f = 1.0 / a[idx]
        s = orig[None, :] - v0[idx]
        u = f * np.einsum("ij,ij->i", s, h[idx])
        keep_u = (u >= 0.0) & (u <= 1.0)
        if not np.any(keep_u):
            return None

        idx = idx[keep_u]
        f = f[keep_u]
        s = s[keep_u]
        u = u[keep_u]
        q = np.cross(s, e1[idx])
        v = f * (q @ d)
        keep_v = (v >= 0.0) & ((u + v) <= 1.0)
        if not np.any(keep_v):
            return None

        idx = idx[keep_v]
        f = f[keep_v]
        q = q[keep_v]
        t = f * np.einsum("ij,ij->i", e2[idx], q)
        keep_t = (t >= float(min_range_m)) & (t <= float(max_range_m))
        if not np.any(keep_t):
            return None

        idx = idx[keep_t]
        t = t[keep_t]
        best_pos = int(np.argmin(t))
        hit_t = float(t[best_pos])
        ent_id, ent_kind = owners[int(idx[best_pos])]
        hit_xyz = orig + hit_t * d
        return {
            "distance_m": hit_t,
            "entity_id": ent_id,
            "entity_kind": ent_kind,
            "hit_world_xyz": [float(hit_xyz[0]), float(hit_xyz[1]), float(hit_xyz[2])],
        }


    def save(self, directory: str | Path) -> Path:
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
            "raw_points_count": self.raw_points_count,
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
                traversable=bool(s.get("traversable", False)),
                supported_object_ids=tuple(s.get("supported_object_ids", ())),
                pose_revision=int(s.get("pose_revision", 0)),
            )
            for s in manifest.get("support_surfaces", [])
        ]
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
            )
            for e in manifest.get("skeleton_edges", [])
        ]
        poses = {
            k: np.asarray(v, dtype=np.float64)
            for k, v in (manifest.get("anchor_poses_world") or {}).items()
        }
        return cls(
            planar_patches=planes,
            objects=objs,
            detail_residuals=residuals,
            support_surfaces=surfaces,
            skeleton_edges=edges,
            anchor_poses_world=poses,
            pose_revision=int(manifest.get("pose_revision", 0)),
            raw_points_count=int(manifest.get("raw_points_count", 0)),
        )
