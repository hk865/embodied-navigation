"""Object prototype library, Hunyuan3D completion backend, and gravity-locked alignment."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
from pathlib import Path
import subprocess
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
from scipy.optimize import minimize
from scipy.spatial import cKDTree

from embodied_navigation.common.geometry import wrap_angle
from embodied_navigation.common.runtime_io import atomic_write_json

from ..object_mesh_memory import (
    TriangleMesh,
    compute_obb_xy,
    mesh_object_surface_nets,
)

_compute_obb_xy = compute_obb_xy
from ..offline_recon_eval import (
    FreeSpaceRay,
    raycast_triangles_moller_trumbore,
)
from ._common import (
    HUNYUAN3D_VRAM_BUDGET_LIMIT_GB,
    PROTOTYPE_LIBRARY_SCHEMA,
    _GPU_SERIAL_LOCK,
    _assert_relative_path_text,
    _rot_z,
)
from .mesh_derivation import clean_and_orient_mesh

def _normalize_feature(vector: Sequence[float]) -> tuple[float, ...]:
    arr = np.asarray(vector, dtype=np.float64).reshape(-1)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("feature_vector must be non-empty and finite")
    norm = float(np.linalg.norm(arr))
    if norm <= 1e-12:
        raise ValueError("feature_vector must have positive norm")
    return tuple(float(v) for v in (arr / norm))


def _canonical_extent_and_ratios(extent_lwh_m: Sequence[float]) -> tuple[tuple[float, float, float], tuple[float, float]]:
    ext = np.asarray(extent_lwh_m, dtype=np.float64).reshape(3)
    if np.any(~np.isfinite(ext)) or np.any(ext <= 0.0):
        raise ValueError("extent_lwh_m must contain 3 finite positive values")
    horiz_major = max(float(ext[0]), float(ext[1]))
    horiz_minor = min(float(ext[0]), float(ext[1]))
    h = float(ext[2])
    return (horiz_major, horiz_minor, h), (horiz_minor / horiz_major, h / horiz_major)


@dataclass
class ObjectPrototype:
    prototype_id: str
    label: str
    feature_vector: tuple[float, ...]
    extent_lwh_m: tuple[float, float, float]
    aspect_ratios: tuple[float, float]
    mesh: TriangleMesh
    completion_backend: str
    source_observation_id: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PrototypeMatch:
    prototype: ObjectPrototype
    visual_cosine_sim: float
    aspect_ratio_diff: float
    score: float


class ObjectPrototypeLibrary:
    """Deduplicating object prototype library keyed by visual embedding + aspect ratios."""

    def __init__(
        self,
        *,
        visual_sim_threshold: float = 0.88,
        max_aspect_ratio_diff: float = 0.30,
        require_same_label: bool = True,
    ) -> None:
        self.visual_sim_threshold = float(visual_sim_threshold)
        self.max_aspect_ratio_diff = float(max_aspect_ratio_diff)
        self.require_same_label = bool(require_same_label)
        self._prototypes: dict[str, ObjectPrototype] = {}

    def __len__(self) -> int:
        return len(self._prototypes)

    def register_prototype(
        self,
        *,
        prototype_id: str,
        label: str,
        feature_vector: Sequence[float],
        extent_lwh_m: Sequence[float],
        mesh: TriangleMesh,
        completion_backend: str = "cpu_fallback",
        source_observation_id: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> ObjectPrototype:
        norm_feat = _normalize_feature(feature_vector)
        canon_ext, ratios = _canonical_extent_and_ratios(extent_lwh_m)
        # Store canonical mesh centered at (0,0,0)
        verts = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
        if len(verts) > 0:
            center = 0.5 * (verts.min(axis=0) + verts.max(axis=0))
            verts = verts - center
        centered_mesh = TriangleMesh(
            vertices=verts,
            faces=np.asarray(mesh.faces, dtype=np.int32).reshape(-1, 3).copy(),
            colors_rgb=np.asarray(mesh.colors_rgb, dtype=np.uint8).reshape(-1, 3).copy(),
        )
        proto = ObjectPrototype(
            prototype_id=str(prototype_id),
            label=str(label).strip() or "object",
            feature_vector=norm_feat,
            extent_lwh_m=canon_ext,
            aspect_ratios=ratios,
            mesh=centered_mesh,
            completion_backend=str(completion_backend),
            source_observation_id=str(source_observation_id),
            metadata=dict(metadata or {}),
        )
        self._prototypes[proto.prototype_id] = proto
        return proto

    def match_prototype(
        self,
        *,
        feature_vector: Sequence[float] | None,
        extent_lwh_m: Sequence[float],
        label: str | None = None,
    ) -> PrototypeMatch | None:
        if feature_vector is None or not self._prototypes:
            return None
        q_feat = np.asarray(_normalize_feature(feature_vector), dtype=np.float64)
        _, q_ratios = _canonical_extent_and_ratios(extent_lwh_m)
        q_label = str(label).strip().lower() if label else ""

        best: PrototypeMatch | None = None
        for proto in self._prototypes.values():
            if len(proto.feature_vector) != len(q_feat):
                continue
            if self.require_same_label and q_label and proto.label.lower() != q_label:
                continue
            p_feat = np.asarray(proto.feature_vector, dtype=np.float64)
            cos_sim = float(np.dot(q_feat, p_feat))
            if cos_sim < self.visual_sim_threshold:
                continue
            dw = abs(q_ratios[0] - proto.aspect_ratios[0]) / max(q_ratios[0], proto.aspect_ratios[0], 1e-4)
            dh = abs(q_ratios[1] - proto.aspect_ratios[1]) / max(q_ratios[1], proto.aspect_ratios[1], 1e-4)
            aspect_diff = max(dw, dh)
            if aspect_diff > self.max_aspect_ratio_diff:
                continue
            score = cos_sim - 0.35 * aspect_diff
            if best is None or score > best.score:
                best = PrototypeMatch(
                    prototype=proto,
                    visual_cosine_sim=round(cos_sim, 6),
                    aspect_ratio_diff=round(aspect_diff, 6),
                    score=round(score, 6),
                )
        return best

    def instantiate_prototype(
        self,
        prototype_id: str,
        *,
        target_extent_lwh_m: Sequence[float] | None = None,
    ) -> TriangleMesh:
        proto = self._prototypes.get(prototype_id)
        if proto is None:
            raise KeyError(f"unknown prototype_id: {prototype_id!r}")
        verts = proto.mesh.vertices.copy()
        if target_extent_lwh_m is not None and len(verts) > 0:
            tgt = np.asarray(target_extent_lwh_m, dtype=np.float64).reshape(3)
            span = np.maximum(verts.max(axis=0) - verts.min(axis=0), 1e-4)
            # Match sorted horizontal axes proportionally before yaw optimization
            sx = max(0.1, float(tgt[0]) / float(span[0]))
            sy = max(0.1, float(tgt[1]) / float(span[1]))
            sz = max(0.1, float(tgt[2]) / float(span[2]))
            verts = verts * np.array([sx, sy, sz], dtype=np.float64)[None, :]
        return TriangleMesh(
            vertices=verts,
            faces=proto.mesh.faces.copy(),
            colors_rgb=proto.mesh.colors_rgb.copy(),
        )

    def save(self, directory: str | Path) -> Path:
        root = Path(directory)
        root.mkdir(parents=True, exist_ok=True)
        arrays: dict[str, np.ndarray] = {}
        entries: list[dict[str, Any]] = []
        for pid, proto in sorted(self._prototypes.items()):
            vk, fk, ck = f"{pid}__v", f"{pid}__f", f"{pid}__c"
            arrays[vk] = proto.mesh.vertices
            arrays[fk] = proto.mesh.faces
            arrays[ck] = proto.mesh.colors_rgb
            entries.append(
                {
                    "prototype_id": proto.prototype_id,
                    "label": proto.label,
                    "feature_vector": list(proto.feature_vector),
                    "extent_lwh_m": list(proto.extent_lwh_m),
                    "aspect_ratios": list(proto.aspect_ratios),
                    "completion_backend": proto.completion_backend,
                    "source_observation_id": proto.source_observation_id,
                    "metadata": proto.metadata,
                    "v_key": vk,
                    "f_key": fk,
                    "c_key": ck,
                }
            )
        npz_name = "prototypes_geom.npz"
        np.savez_compressed(root / npz_name, **arrays)
        manifest_path = root / "prototype_library.json"
        atomic_write_json(
            manifest_path,
            {
                "schema": PROTOTYPE_LIBRARY_SCHEMA,
                "visual_sim_threshold": self.visual_sim_threshold,
                "max_aspect_ratio_diff": self.max_aspect_ratio_diff,
                "require_same_label": self.require_same_label,
                "geometry_file": npz_name,
                "prototypes": entries,
            },
        )
        return manifest_path

    @classmethod
    def load(cls, directory: str | Path) -> "ObjectPrototypeLibrary":
        root = Path(directory).resolve()
        manifest = json.loads((root / "prototype_library.json").read_text(encoding="utf-8"))
        if manifest.get("schema") != PROTOTYPE_LIBRARY_SCHEMA:
            raise ValueError(f"unsupported prototype library schema: {manifest.get('schema')!r}")
        lib = cls(
            visual_sim_threshold=float(manifest.get("visual_sim_threshold", 0.88)),
            max_aspect_ratio_diff=float(manifest.get("max_aspect_ratio_diff", 0.30)),
            require_same_label=bool(manifest.get("require_same_label", True)),
        )
        geom_path = (root / _assert_relative_path_text(manifest["geometry_file"], "geometry_file")).resolve()
        if not geom_path.is_relative_to(root):
            raise ValueError("geometry_file escapes prototype library directory")
        with np.load(geom_path, allow_pickle=False) as arrays:
            for item in manifest.get("prototypes", []):
                mesh = TriangleMesh(
                    vertices=np.asarray(arrays[item["v_key"]], dtype=np.float64),
                    faces=np.asarray(arrays[item["f_key"]], dtype=np.int32),
                    colors_rgb=np.asarray(arrays[item["c_key"]], dtype=np.uint8),
                )
                lib.register_prototype(
                    prototype_id=str(item["prototype_id"]),
                    label=str(item["label"]),
                    feature_vector=item["feature_vector"],
                    extent_lwh_m=item["extent_lwh_m"],
                    mesh=mesh,
                    completion_backend=str(item.get("completion_backend", "cpu_fallback")),
                    source_observation_id=str(item.get("source_observation_id", "")),
                    metadata=dict(item.get("metadata") or {}),
                )
        return lib


@dataclass(frozen=True)
class CompletionResult:
    canonical_mesh: TriangleMesh
    init_center_world: tuple[float, float, float]
    init_yaw_rad: float
    estimated_extent_lwh_m: tuple[float, float, float]
    backend_name: str
    protocol: dict[str, Any]
    elapsed_s: float


def _parse_obj_mesh_simple(obj_path: Path) -> TriangleMesh:
    verts: list[list[float]] = []
    colors: list[list[int]] = []
    faces: list[list[int]] = []
    for raw in obj_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        if parts[0] == "v" and len(parts) >= 4:
            verts.append([float(parts[1]), float(parts[2]), float(parts[3])])
            if len(parts) >= 7:
                colors.append(
                    [
                        int(round(max(0.0, min(1.0, float(parts[4]))) * 255.0)),
                        int(round(max(0.0, min(1.0, float(parts[5]))) * 255.0)),
                        int(round(max(0.0, min(1.0, float(parts[6]))) * 255.0)),
                    ]
                )
            else:
                colors.append([165, 165, 165])
        elif parts[0] == "f" and len(parts) >= 4:
            idx = [int(tok.split("/")[0]) - 1 for tok in parts[1:]]
            for k in range(1, len(idx) - 1):
                faces.append([idx[0], idx[k], idx[k + 1]])
    return TriangleMesh(
        vertices=np.asarray(verts, dtype=np.float64).reshape(-1, 3),
        faces=np.asarray(faces, dtype=np.int32).reshape(-1, 3),
        colors_rgb=np.asarray(colors, dtype=np.uint8).reshape(-1, 3),
    )


class Hunyuan3DCompletionBackend:
    """Offline single-GPU serial Hunyuan3D completion adapter with pure-CPU symmetry fallback."""

    def __init__(
        self,
        *,
        mode: str = "cpu_fallback",
        vram_budget_gb: float = 12.0,
        serial_only: bool = True,
        cli_template: Sequence[str] | None = None,
        timeout_s: float = 120.0,
        subprocess_runner: Callable[..., Any] | None = None,
    ) -> None:
        if mode not in ("cpu_fallback", "external_cli"):
            raise ValueError(f"unsupported completion mode: {mode!r}")
        budget = float(vram_budget_gb)
        if not math.isfinite(budget) or budget <= 0.0 or budget > HUNYUAN3D_VRAM_BUDGET_LIMIT_GB:
            raise ValueError(
                f"vram_budget_gb must be in (0, {HUNYUAN3D_VRAM_BUDGET_LIMIT_GB}], got {vram_budget_gb}"
            )
        if not serial_only:
            raise ValueError("Hunyuan3D completion requires serial_only=True to avoid GPU contention")
        if mode == "external_cli" and not cli_template:
            raise ValueError("cli_template is required when mode='external_cli'")
        self.mode = mode
        self.vram_budget_gb = budget
        self.serial_only = True
        self.cli_template = tuple(str(t) for t in (cli_template or ()))
        self.timeout_s = float(timeout_s)
        self._subprocess_runner = subprocess_runner or subprocess.run
        self.call_count = 0

    def execution_protocol(self) -> dict[str, Any]:
        return {
            "backend": "hunyuan3d" if self.mode == "external_cli" else "cpu_symmetry_fallback",
            "mode": self.mode,
            "vram_budget_gb": self.vram_budget_gb,
            "vram_limit_gb": HUNYUAN3D_VRAM_BUDGET_LIMIT_GB,
            "serial_only": self.serial_only,
            "forbid_concurrent_gpu_jobs": ["online_sim", "2dgs", "pgsr"],
        }

    def _cpu_complete(
        self,
        observed_points_world: np.ndarray,
        observed_colors_rgb: np.ndarray | None,
        *,
        expected_extent_lwh_m: Sequence[float] | None = None,
        camera_origin_world: Sequence[float] | None = None,
    ) -> CompletionResult:
        t0 = time.perf_counter()
        pts = np.asarray(observed_points_world, dtype=np.float64).reshape(-1, 3)
        if len(pts) < 4:
            raise ValueError("observed_points_world requires at least 4 points for completion")
        cols = (
            np.asarray(observed_colors_rgb, dtype=np.uint8).reshape(-1, 3)
            if observed_colors_rgb is not None and len(observed_colors_rgb) == len(pts)
            else np.full((len(pts), 3), 165, dtype=np.uint8)
        )

        span_raw, yaw_init = _compute_obb_xy(pts)
        R_z_inv = _rot_z(-yaw_init)
        pts_mean = pts.mean(axis=0)
        pts_rot = (pts - pts_mean) @ R_z_inv.T

        pmin = pts_rot.min(axis=0)
        pmax = pts_rot.max(axis=0)
        obs_span = pmax - pmin

        if expected_extent_lwh_m is not None:
            exp = np.asarray(expected_extent_lwh_m, dtype=np.float64).reshape(3)
            target_span = np.maximum(obs_span, np.maximum(exp, 0.25))
        else:
            # Infer missing depth on thin partial scans while keeping vertical Z
            min_horiz = max(0.35, 0.55 * float(max(obs_span[0], obs_span[1])))
            target_span = np.array(
                [
                    max(float(obs_span[0]), min_horiz),
                    max(float(obs_span[1]), min_horiz),
                    max(float(obs_span[2]), 0.25),
                ],
                dtype=np.float64,
            )

        # Shift center away from observed camera when front-only scan is thinner than target_span
        box_center_rot = 0.5 * (pmin + pmax)
        if camera_origin_world is not None:
            cam_rot = (np.asarray(camera_origin_world, dtype=np.float64).reshape(3) - pts_mean) @ R_z_inv.T
            for ax in (0, 1):
                deficit = max(0.0, float(target_span[ax] - obs_span[ax]))
                if deficit > 1e-4:
                    away_dir = 1.0 if box_center_rot[ax] >= cam_rot[ax] else -1.0
                    box_center_rot[ax] += 0.5 * away_dir * deficit

        local_pts = pts_rot - box_center_rot[None, :]
        # Mirror across X and Y symmetry planes around completed center to synthesize occluded back
        pts_mx = local_pts.copy()
        pts_mx[:, 0] *= -1.0
        pts_my = local_pts.copy()
        pts_my[:, 1] *= -1.0
        pts_mxy = local_pts.copy()
        pts_mxy[:, 0] *= -1.0
        pts_mxy[:, 1] *= -1.0
        completed_pts = np.vstack([local_pts, pts_mx, pts_my, pts_mxy])
        completed_cols = np.vstack([cols, cols, cols, cols])

        # Outward normals from local origin (object center)
        norms = np.linalg.norm(completed_pts, axis=1, keepdims=True)
        outward_nrm = np.divide(completed_pts, np.maximum(norms, 1e-6))

        voxel_m = max(0.04, float(target_span.max()) / 12.0)
        raw_mesh = mesh_object_surface_nets(
            completed_pts,
            outward_nrm,
            completed_cols,
            voxel_m=voxel_m,
            max_grid_dim=18,
            trunc_voxels=2.4,
            smooth_iters=2,
        )
        if raw_mesh.num_faces == 0:
            # Deterministic watertight cuboid envelope fallback for extremely sparse inputs
            hx, hy, hz = 0.5 * target_span
            box_v = np.array(
                [
                    [-hx, -hy, -hz], [hx, -hy, -hz], [hx, hy, -hz], [-hx, hy, -hz],
                    [-hx, -hy, hz], [hx, -hy, hz], [hx, hy, hz], [-hx, hy, hz],
                ],
                dtype=np.float64,
            )
            box_f = np.array(
                [
                    [0, 2, 1], [0, 3, 2], [4, 5, 6], [4, 6, 7],
                    [0, 1, 5], [0, 5, 4], [2, 3, 7], [2, 7, 6],
                    [1, 2, 6], [1, 6, 5], [3, 0, 4], [3, 4, 7],
                ],
                dtype=np.int32,
            )
            mean_rgb = np.median(cols, axis=0).astype(np.uint8)
            box_c = np.tile(mean_rgb, (8, 1))
            raw_mesh = TriangleMesh(vertices=box_v, faces=box_f, colors_rgb=box_c)

        cleaned_mesh, _, _ = clean_and_orient_mesh(
            raw_mesh.vertices,
            raw_mesh.faces,
            raw_mesh.colors_rgb,
            weld_tol_m=1e-4,
            min_component_triangles=4,
        )
        # Re-center canonical mesh cleanly around its bounding center
        if cleaned_mesh.num_vertices > 0:
            c_mid = 0.5 * (cleaned_mesh.vertices.min(axis=0) + cleaned_mesh.vertices.max(axis=0))
            cleaned_mesh = TriangleMesh(
                vertices=cleaned_mesh.vertices - c_mid[None, :],
                faces=cleaned_mesh.faces,
                colors_rgb=cleaned_mesh.colors_rgb,
            )
            box_center_rot = box_center_rot + c_mid

        center_world = pts_mean + (_rot_z(yaw_init) @ box_center_rot)
        final_span = (
            cleaned_mesh.vertices.max(axis=0) - cleaned_mesh.vertices.min(axis=0)
            if cleaned_mesh.num_vertices > 0
            else target_span
        )
        return CompletionResult(
            canonical_mesh=cleaned_mesh,
            init_center_world=(float(center_world[0]), float(center_world[1]), float(center_world[2])),
            init_yaw_rad=float(wrap_angle(yaw_init)),
            estimated_extent_lwh_m=(float(final_span[0]), float(final_span[1]), float(final_span[2])),
            backend_name="cpu_symmetry_fallback",
            protocol=self.execution_protocol(),
            elapsed_s=round(time.perf_counter() - t0, 6),
        )

    def complete(
        self,
        *,
        observed_points_world: np.ndarray,
        observed_colors_rgb: np.ndarray | None = None,
        expected_extent_lwh_m: Sequence[float] | None = None,
        camera_origin_world: Sequence[float] | None = None,
        image_path: str | Path | None = None,
        work_dir: str | Path | None = None,
    ) -> CompletionResult:
        """Run serialized offline completion (external CLI or CPU symmetry fallback)."""
        with _GPU_SERIAL_LOCK:
            self.call_count += 1
            if self.mode == "cpu_fallback":
                return self._cpu_complete(
                    observed_points_world,
                    observed_colors_rgb,
                    expected_extent_lwh_m=expected_extent_lwh_m,
                    camera_origin_world=camera_origin_world,
                )

            t0 = time.perf_counter()
            if work_dir is None:
                raise ValueError("work_dir is required for mode='external_cli'")
            wdir = Path(work_dir)
            wdir.mkdir(parents=True, exist_ok=True)
            out_obj = wdir / "hunyuan3d_output.obj"
            cmd = [
                tok.format(
                    image=str(image_path or ""),
                    output_obj=str(out_obj),
                    vram_budget_gb=str(self.vram_budget_gb),
                )
                for tok in self.cli_template
            ]
            res = self._subprocess_runner(cmd, check=True, timeout=self.timeout_s, capture_output=True, text=True)
            _ = res
            mesh = _parse_obj_mesh_simple(out_obj)
            cleaned, _, _ = clean_and_orient_mesh(mesh.vertices, mesh.faces, mesh.colors_rgb)
            pts = np.asarray(observed_points_world, dtype=np.float64).reshape(-1, 3)
            _, yaw_init = _compute_obb_xy(pts) if len(pts) >= 3 else (np.ones(3), 0.0)
            cw = pts.mean(axis=0) if len(pts) > 0 else np.zeros(3)
            span = (
                cleaned.vertices.max(axis=0) - cleaned.vertices.min(axis=0)
                if cleaned.num_vertices > 0
                else np.ones(3)
            )
            return CompletionResult(
                canonical_mesh=cleaned,
                init_center_world=(float(cw[0]), float(cw[1]), float(cw[2])),
                init_yaw_rad=float(wrap_angle(yaw_init)),
                estimated_extent_lwh_m=(float(span[0]), float(span[1]), float(span[2])),
                backend_name="hunyuan3d_cli",
                protocol={**self.execution_protocol(), "command": cmd},
                elapsed_s=round(time.perf_counter() - t0, 6),
            )


@dataclass(frozen=True)
class GravityLockedAlignmentResult:
    aligned_mesh: TriangleMesh
    translation_xyz: tuple[float, float, float]
    yaw_rad: float
    scale_xyz: tuple[float, float, float]
    T_world_canonical: np.ndarray  # rigid SE(3) with roll=0, pitch=0
    initial_loss: float
    final_loss: float
    initial_surface_rmse_m: float
    final_surface_rmse_m: float
    initial_intrusion_rate: float
    final_intrusion_rate: float
    iterations: int


class GravityLockedSurfaceAligner:
    """Gravity-Z-locked 4-DoF (tx, ty, tz, yaw) + 3-scale (sx, sy, sz) surface & free-space aligner."""

    def __init__(
        self,
        *,
        surface_weight: float = 1.0,
        visible_reverse_weight: float = 0.8,
        free_space_weight: float = 2.5,
        free_space_depth_weight: float = 4.0,
        scale_reg_weight: float = 0.05,
        surface_sample_count: int = 320,
        scale_bounds: tuple[float, float] = (0.25, 3.0),
        max_iter: int = 200,
    ) -> None:
        self.surface_weight = float(surface_weight)
        self.visible_reverse_weight = float(visible_reverse_weight)
        self.free_space_weight = float(free_space_weight)
        self.free_space_depth_weight = float(free_space_depth_weight)
        self.scale_reg_weight = float(scale_reg_weight)
        self.surface_sample_count = int(surface_sample_count)
        self.scale_bounds = (float(scale_bounds[0]), float(scale_bounds[1]))
        self.max_iter = int(max_iter)

    def _transform_points(
        self,
        pts_local: np.ndarray,
        tx: float,
        ty: float,
        tz: float,
        yaw: float,
        sx: float,
        sy: float,
        sz: float,
    ) -> np.ndarray:
        scaled = pts_local * np.array([sx, sy, sz], dtype=np.float64)[None, :]
        Rz = _rot_z(yaw)
        return scaled @ Rz.T + np.array([tx, ty, tz], dtype=np.float64)[None, :]

    @staticmethod
    def _sample_surface_with_normals(
        vertices: np.ndarray,
        faces: np.ndarray,
        num_samples: int,
        seed: int = 42,
    ) -> tuple[np.ndarray, np.ndarray]:
        v0 = vertices[faces[:, 0]]
        v1 = vertices[faces[:, 1]]
        v2 = vertices[faces[:, 2]]
        cross = np.cross(v1 - v0, v2 - v0)
        area2 = np.linalg.norm(cross, axis=1)
        valid = area2 > 1e-12
        if not np.any(valid):
            return np.empty((0, 3), dtype=np.float64), np.empty((0, 3), dtype=np.float64)
        v0, v1, v2 = v0[valid], v1[valid], v2[valid]
        fn = cross[valid] / area2[valid][:, None]
        probs = area2[valid] / float(area2[valid].sum())
        rng = np.random.default_rng(int(seed))
        tri_idx = rng.choice(len(v0), size=int(num_samples), replace=True, p=probs)
        r1 = rng.random(int(num_samples))
        r2 = rng.random(int(num_samples))
        sr1 = np.sqrt(r1)
        pts = (
            (1.0 - sr1)[:, None] * v0[tri_idx]
            + (sr1 * (1.0 - r2))[:, None] * v1[tri_idx]
            + (sr1 * r2)[:, None] * v2[tri_idx]
        )
        return pts, fn[tri_idx]

    def align(
        self,
        *,
        canonical_mesh: TriangleMesh,
        measured_points_world: np.ndarray,
        free_space_rays: Sequence[FreeSpaceRay] = (),
        init_center_world: Sequence[float] | None = None,
        init_yaw_rad: float | None = None,
        init_scale_xyz: Sequence[float] | None = None,
    ) -> GravityLockedAlignmentResult:
        q_pts = np.asarray(measured_points_world, dtype=np.float64).reshape(-1, 3)
        if len(q_pts) == 0 or canonical_mesh.num_vertices == 0 or canonical_mesh.num_faces == 0:
            raise ValueError("canonical_mesh and measured_points_world must be non-empty")

        c_verts = np.asarray(canonical_mesh.vertices, dtype=np.float64).reshape(-1, 3)
        c_faces = np.asarray(canonical_mesh.faces, dtype=np.int32).reshape(-1, 3)
        surf_samples, surf_normals = self._sample_surface_with_normals(
            c_verts, c_faces, self.surface_sample_count, seed=42
        )
        q_tree = cKDTree(q_pts)

        # Precompute free-space ray tensors once for fast objective evaluation
        ray_origins: list[np.ndarray] = []
        ray_dirs: list[np.ndarray] = []
        ray_min_t: list[float] = []
        ray_max_t: list[float] = []
        for r in free_space_rays:
            d_vec, dist = r.direction_and_range
            t_free = dist - float(r.surface_margin_m)
            t_start = float(r.start_skip_m)
            if t_free > t_start + 1e-6:
                ray_origins.append(np.asarray(r.origin_world, dtype=np.float64).reshape(3))
                ray_dirs.append(d_vec)
                ray_min_t.append(t_start)
                ray_max_t.append(t_free)
        has_rays = len(ray_origins) > 0
        if has_rays:
            ro_arr = np.vstack(ray_origins)
            rd_arr = np.vstack(ray_dirs)
            rmin_arr = np.asarray(ray_min_t, dtype=np.float64)
            rmax_arr = np.asarray(ray_max_t, dtype=np.float64)
            mean_cam_origin = ro_arr.mean(axis=0)
        else:
            ro_arr = rd_arr = np.empty((0, 3), dtype=np.float64)
            rmin_arr = rmax_arr = np.empty(0, dtype=np.float64)
            mean_cam_origin = None

        if init_center_world is None:
            c0 = q_pts.mean(axis=0)
        else:
            c0 = np.asarray(init_center_world, dtype=np.float64).reshape(3)
        if init_yaw_rad is None:
            _, yaw0 = _compute_obb_xy(q_pts) if len(q_pts) >= 3 else (np.ones(3), 0.0)
        else:
            yaw0 = float(init_yaw_rad)
        if init_scale_xyz is None:
            c_span = np.maximum(c_verts.max(axis=0) - c_verts.min(axis=0), 1e-3)
            q_span = np.maximum(q_pts.max(axis=0) - q_pts.min(axis=0), 1e-3)
            s_guess = np.clip(q_span / c_span, self.scale_bounds[0], self.scale_bounds[1])
            s0 = np.array([s_guess[0], s_guess[1], s_guess[2]], dtype=np.float64)
        else:
            s0 = np.clip(
                np.asarray(init_scale_xyz, dtype=np.float64).reshape(3),
                self.scale_bounds[0],
                self.scale_bounds[1],
            )
        # Regularize toward canonical unit scale (or slight prior) rather than a perturbed initial scale
        s_reg_ref = np.ones(3, dtype=np.float64)
        log_s_ref = np.log(s_reg_ref)
        log_s0 = np.log(s0)
        log_lo, log_hi = math.log(self.scale_bounds[0]), math.log(self.scale_bounds[1])

        def _eval_terms(params: np.ndarray) -> tuple[float, float, float]:
            tx, ty, tz, yaw, lsx, lsy, lsz = [float(x) for x in params]
            sx = math.exp(max(log_lo, min(log_hi, lsx)))
            sy = math.exp(max(log_lo, min(log_hi, lsy)))
            sz = math.exp(max(log_lo, min(log_hi, lsz)))

            # 1. Surface point-to-mesh distance (measured points -> transformed surface)
            p_world = self._transform_points(surf_samples, tx, ty, tz, yaw, sx, sy, sz)
            tree = cKDTree(p_world)
            dists, _ = tree.query(q_pts, k=1)
            surf_mse = float(np.mean(dists * dists))
            surf_rmse = math.sqrt(surf_mse)

            # 2. Visible-side reverse Chamfer: penalize front-facing mesh samples protruding beyond Q
            rev_mse = 0.0
            if mean_cam_origin is not None and len(surf_normals) > 0:
                Rz = _rot_z(yaw)
                inv_s = np.array([1.0 / sx, 1.0 / sy, 1.0 / sz], dtype=np.float64)
                n_world = (surf_normals * inv_s[None, :]) @ Rz.T
                nn = np.linalg.norm(n_world, axis=1, keepdims=True)
                n_world = np.divide(n_world, np.maximum(nn, 1e-9))
                vis_mask = np.einsum("ij,ij->i", n_world, mean_cam_origin[None, :] - p_world) > 0.15
                if np.any(vis_mask):
                    rev_d, _ = q_tree.query(p_world[vis_mask], k=1)
                    rev_mse = float(np.mean(rev_d * rev_d))

            # 3. Free-space ray intrusion via exact Moller-Trumbore intersection
            intrusion_rate = 0.0
            intrusion_penalty = 0.0
            if has_rays:
                v_world = self._transform_points(c_verts, tx, ty, tz, yaw, sx, sy, sz)
                hit_mask, first_t = raycast_triangles_moller_trumbore(
                    ro_arr, rd_arr, v_world, c_faces, min_t=rmin_arr, max_t=rmax_arr
                )
                n_hit = int(np.count_nonzero(hit_mask))
                if n_hit > 0:
                    intrusion_rate = float(n_hit) / float(len(ro_arr))
                    depths = np.maximum(0.0, rmax_arr[hit_mask] - first_t[hit_mask])
                    intrusion_penalty = (
                        intrusion_rate
                        + self.free_space_depth_weight * float(np.mean(depths * depths))
                    )

            reg = (
                (lsx - log_s_ref[0]) ** 2
                + (lsy - log_s_ref[1]) ** 2
                + (lsz - log_s_ref[2]) ** 2
            )
            loss = (
                self.surface_weight * surf_mse
                + self.visible_reverse_weight * rev_mse
                + self.free_space_weight * intrusion_penalty
                + self.scale_reg_weight * reg
            )
            return loss, surf_rmse, intrusion_rate

        x0 = np.array(
            [c0[0], c0[1], c0[2], yaw0, log_s0[0], log_s0[1], log_s0[2]], dtype=np.float64
        )
        init_loss, init_rmse, init_intr = _eval_terms(x0)

        # Coarse multi-yaw screening (0, +90, -90, 180 deg) to avoid local symmetry traps
        candidates: list[tuple[float, np.ndarray]] = [(init_loss, x0)]
        for delta_yaw in (0.5 * math.pi, -0.5 * math.pi, math.pi):
            xc = x0.copy()
            xc[3] = wrap_angle(yaw0 + delta_yaw)
            lc, _, _ = _eval_terms(xc)
            candidates.append((lc, xc))
        candidates.sort(key=lambda item: item[0])

        best_x = candidates[0][1]
        best_loss = candidates[0][0]
        total_iters = 0
        for _, seed_x in candidates[:2]:
            res = minimize(
                lambda p: _eval_terms(p)[0],
                seed_x,
                method="Powell",
                options={"maxiter": self.max_iter, "ftol": 1e-5, "xtol": 1e-4},
            )
            total_iters += int(getattr(res, "nit", 0))
            if float(res.fun) < best_loss:
                best_loss = float(res.fun)
                best_x = np.asarray(res.x, dtype=np.float64)

        tx, ty, tz, yaw, lsx, lsy, lsz = [float(v) for v in best_x]
        yaw = float(wrap_angle(yaw))
        sx = math.exp(max(log_lo, min(log_hi, lsx)))
        sy = math.exp(max(log_lo, min(log_hi, lsy)))
        sz = math.exp(max(log_lo, min(log_hi, lsz)))

        final_loss, final_rmse, final_intr = _eval_terms(
            np.array([tx, ty, tz, yaw, math.log(sx), math.log(sy), math.log(sz)], dtype=np.float64)
        )
        aligned_v = self._transform_points(c_verts, tx, ty, tz, yaw, sx, sy, sz)
        aligned_mesh = TriangleMesh(
            vertices=aligned_v,
            faces=c_faces.copy(),
            colors_rgb=canonical_mesh.colors_rgb.copy(),
        )
        T_wc = np.eye(4, dtype=np.float64)
        T_wc[:3, :3] = _rot_z(yaw)
        T_wc[:3, 3] = np.array([tx, ty, tz], dtype=np.float64)

        return GravityLockedAlignmentResult(
            aligned_mesh=aligned_mesh,
            translation_xyz=(round(tx, 6), round(ty, 6), round(tz, 6)),
            yaw_rad=round(yaw, 6),
            scale_xyz=(round(sx, 6), round(sy, 6), round(sz, 6)),
            T_world_canonical=T_wc,
            initial_loss=round(init_loss, 6),
            final_loss=round(final_loss, 6),
            initial_surface_rmse_m=round(init_rmse, 6),
            final_surface_rmse_m=round(final_rmse, 6),
            initial_intrusion_rate=round(init_intr, 6),
            final_intrusion_rate=round(final_intr, 6),
            iterations=total_iters,
        )
