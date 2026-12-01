"""Object prototype library, Hunyuan3D completion backend, and gravity-locked alignment."""

from __future__ import annotations

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import subprocess
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np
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
    TriangleQuery,
)
from ._common import (
    HUNYUAN3D_VRAM_BUDGET_LIMIT_GB,
    PROTOTYPE_LIBRARY_SCHEMA,
    gpu_serial_lock,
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
        line = raw.partition("#")[0].strip()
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
            indices = [int(tok.split("/")[0]) for tok in parts[1:]]
            idx = [i - 1 if i > 0 else len(verts) + i for i in indices]
            if any(i < 0 or i >= len(verts) for i in idx):
                raise ValueError(f"OBJ face references missing vertex: {line}")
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
        gpu_uuid: str | None = None,
        obj_up_axis: str = "Z",
        obj_handedness: str = "right",
        obj_unit_m: float = 1.0,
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
        if obj_up_axis not in ("X", "Y", "Z") or obj_handedness not in ("right", "left"):
            raise ValueError("OBJ requires an X/Y/Z up axis and right/left handedness")
        if not np.isfinite(obj_unit_m) or obj_unit_m <= 0:
            raise ValueError("obj_unit_m must be finite and positive")
        self.gpu_uuid = gpu_uuid
        self.obj_up_axis = obj_up_axis
        self.obj_handedness = obj_handedness
        self.obj_unit_m = float(obj_unit_m)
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
            "gpu_uuid": self.gpu_uuid,
            "enforced_vram_limit_gb": None,
            "measured_peak_vram_gb": None,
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
        self.call_count += 1
        if self.mode == "cpu_fallback":
            return self._cpu_complete(
                observed_points_world,
                observed_colors_rgb,
                expected_extent_lwh_m=expected_extent_lwh_m,
                camera_origin_world=camera_origin_world,
            )

        with gpu_serial_lock(self.gpu_uuid) as env:
            t0 = time.perf_counter()
            if work_dir is None:
                raise ValueError("work_dir is required for mode='external_cli'")
            wdir = Path(work_dir).resolve()
            wdir.mkdir(parents=True, exist_ok=True)
            run_dir = Path(tempfile.mkdtemp(prefix="completion-", dir=wdir))
            out_obj = run_dir / "hunyuan3d_output.obj"
            cmd = [
                tok.format(
                    image=str(Path(image_path).resolve()) if image_path else "",
                    output_obj=str(out_obj),
                    vram_budget_gb=str(self.vram_budget_gb),
                )
                for tok in self.cli_template
            ]
            cmd = [str(Path(arg).resolve()) if os.path.isfile(arg) else arg for arg in cmd]
            self._subprocess_runner(cmd, check=True, timeout=self.timeout_s, capture_output=True,
                                    text=True, env=env, cwd=run_dir)
            mesh = _parse_obj_mesh_simple(out_obj)
            vertices = mesh.vertices * self.obj_unit_m
            faces = mesh.faces
            if self.obj_handedness == "left":
                vertices[:, 1 if self.obj_up_axis == "X" else 0] *= -1
                faces = faces[:, [0, 2, 1]]
            if self.obj_up_axis == "Y":
                vertices = vertices[:, [0, 2, 1]].copy()
                vertices[:, 1] *= -1
            elif self.obj_up_axis == "X":
                vertices = vertices[:, [1, 2, 0]]
            if not np.isfinite(vertices).all():
                raise ValueError("external OBJ contains non-finite vertices")
            cleaned, _, _ = clean_and_orient_mesh(vertices, faces, mesh.colors_rgb, min_component_triangles=1)
            if cleaned.num_faces == 0:
                raise ValueError("external OBJ has no usable triangles")
            cleaned.vertices[:] -= (cleaned.vertices.min(axis=0) + cleaned.vertices.max(axis=0)) / 2
            pts = np.asarray(observed_points_world, dtype=np.float64).reshape(-1, 3)
            _, yaw_init = _compute_obb_xy(pts) if len(pts) >= 3 else (np.ones(3), 0.0)
            cw = pts.mean(axis=0) if len(pts) > 0 else np.zeros(3)
            span = np.ptp(cleaned.vertices, axis=0)
            return CompletionResult(
                canonical_mesh=cleaned,
                init_center_world=(float(cw[0]), float(cw[1]), float(cw[2])),
                init_yaw_rad=float(wrap_angle(yaw_init)),
                estimated_extent_lwh_m=(float(span[0]), float(span[1]), float(span[2])),
                backend_name="hunyuan3d_cli",
                protocol={**self.execution_protocol(), "command": cmd,
                          "obj_up_axis": self.obj_up_axis, "obj_handedness": self.obj_handedness,
                          "obj_unit_m": self.obj_unit_m, "canonical_origin": "bbox_center"},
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
    nfev: int
    weak_directions: tuple[tuple[float, ...], ...]
    scale_at_bounds: tuple[bool, bool, bool]
    raycast_s: float


@dataclass(frozen=True)
class AlignmentCameraView:
    """Registered optical-axis depth in metres, pinhole intrinsics and camera-to-world pose."""

    depth_m: np.ndarray
    intrinsics: tuple[float, float, float, float]
    T_world_camera: np.ndarray

    def visible(self, world, normals, margin_m):
        pose = np.asarray(self.T_world_camera)
        points = (world - pose[:3, 3]) @ pose[:3, :3]
        z = points[:, 2]
        fx, fy, cx, cy = self.intrinsics
        in_front = z > 0
        u = np.rint(fx * points[:, 0] / np.where(in_front, z, 1.) + cx).astype(int)
        v = np.rint(fy * points[:, 1] / np.where(in_front, z, 1.) + cy).astype(int)
        h, w = self.depth_m.shape
        valid = in_front & (u >= 0) & (u < w) & (v >= 0) & (v < h)
        valid &= np.einsum("ij,ij->i", normals, pose[:3, 3] - world) > 0
        ids = np.flatnonzero(valid)
        depth = self.depth_m[v[ids], u[ids]]
        valid[ids] &= np.isfinite(depth) & (depth > 0) & (z[ids] <= depth + margin_m)
        return valid


def _projected_jacobian(local, normals, rotation, scale):
    """World-normal projection of d(t + Rz diag(scale) x)/d(t, yaw, log(scale))."""
    scaled = local * scale
    rotated = scaled @ rotation.T
    yaw = -normals[:, 0] * rotated[:, 1] + normals[:, 1] * rotated[:, 0]
    return np.column_stack((normals, yaw, (normals @ rotation) * scaled))


def _nearest_scaled_samples(tree, canonical, queries, scale):
    """Use canonical k-NN lower bounds to certify the world-metric nearest sample."""
    count = len(canonical)
    ids = np.arange(len(queries))
    nearest = np.empty(len(queries), dtype=int)
    distances = np.empty(len(queries))
    k = min(4, count)
    while len(ids):
        pending = []
        batch = max(1, 65536 // k)
        for start in range(0, len(ids), batch):
            chunk = ids[start:start + batch]
            radii, candidates = tree.query(queries[chunk], k=list(range(1, k + 1)))
            offsets = (canonical[candidates] - queries[chunk, None]) * scale
            squared = np.einsum("nki,nki->nk", offsets, offsets)
            best = np.argmin(squared, axis=1)
            rows = np.arange(len(chunk))
            nearest[chunk] = candidates[rows, best]
            distances[chunk] = np.sqrt(squared[rows, best])
            # Every unvisited sample is at least this far away after scaling.
            if k < count:
                pending.append(chunk[distances[chunk] > np.min(scale) * radii[:, -1]])
        if not pending:
            break
        ids = np.concatenate(pending)
        k = min(count, k * 2)
    return distances, nearest


class _AlignmentRays:
    def __init__(self, rays):
        origins, directions, lower, upper, ranges = [], [], [], [], []
        for ray in rays:
            direction, distance = ray.direction_and_range
            end = distance - ray.surface_margin_m
            if np.isfinite(end) and end > ray.start_skip_m >= 0:
                origins.append(ray.origin_world)
                directions.append(direction)
                lower.append(ray.start_skip_m)
                upper.append(end)
                ranges.append(distance)
        self.origins = np.asarray(origins).reshape(-1, 3)
        self.directions = np.asarray(directions).reshape(-1, 3)
        self.lower, self.upper = np.array(lower), np.array(upper)
        self.views = []
        for origin in np.unique(self.origins, axis=0):
            ids = np.flatnonzero(np.all(self.origins == origin, axis=1))
            tree = cKDTree(self.directions[ids])
            # A sparse scan observes only the angular support of its actual beams.
            widths = np.full(len(ids), 1e-6)
            if len(ids) > 1:
                widths = np.maximum(widths, tree.query(self.directions[ids], k=2)[0][:, 1] * .75)
            self.views.append((origin, tree, widths, np.asarray(ranges)[ids]))

    def visible(self, world, normals, margin_m):
        visible = np.zeros(len(world), dtype=bool)
        for origin, tree, widths, ranges in self.views:
            vec = world - origin
            dist = np.linalg.norm(vec, axis=1)
            direction = vec / np.maximum(dist[:, None], 1e-12)
            angular_distance, nearest = tree.query(direction)
            facing = np.einsum("ij,ij->i", normals, direction) < 0
            visible |= facing & (angular_distance <= widths[nearest]) & (dist <= ranges[nearest] + margin_m)
        return visible

    def intrusions(self, query, translation, rotation, scale):
        origins = ((self.origins - translation) @ rotation) / scale
        directions = (self.directions @ rotation) / scale
        depths = np.zeros(len(origins))
        if not len(origins):
            return depths, np.empty((0, 3)), np.empty(0, dtype=int), np.empty(0, dtype=int)
        # The inverse-transformed ray retains the original world-distance parameter.
        hit, first_t, faces = query.first_hit_faces(origins, directions, self.lower, self.upper)
        inside = query.contains(origins + self.lower[:, None] * directions)
        depths[inside] = self.upper[inside] - self.lower[inside]
        ids = np.flatnonzero(hit & ~inside & (first_t < self.upper))
        depths[ids] = self.upper[ids] - first_t[ids]
        local_hits = origins[ids] + first_t[ids, None] * directions[ids]
        return depths, local_hits, ids, faces[ids]


@dataclass
class _AlignmentEvaluation:
    loss: float
    rmse: float
    intrusion_rate: float
    hessian: np.ndarray
    gradient: np.ndarray
    strong: np.ndarray
    weak: np.ndarray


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
        surface_sigma_m: float = 0.05,
        depth_sigma_m: float = 0.05,
    ) -> None:
        self.surface_weight = float(surface_weight)
        self.visible_reverse_weight = float(visible_reverse_weight)
        self.free_space_weight = float(free_space_weight)
        self.free_space_depth_weight = float(free_space_depth_weight)
        self.scale_reg_weight = float(scale_reg_weight)
        self.surface_sample_count = int(surface_sample_count)
        self.scale_bounds = (float(scale_bounds[0]), float(scale_bounds[1]))
        self.max_iter = int(max_iter)
        self.surface_sigma_m = float(surface_sigma_m)
        self.depth_sigma_m = float(depth_sigma_m)
        if not 0 < self.scale_bounds[0] <= self.scale_bounds[1]:
            raise ValueError("scale_bounds requires positive ordered limits")
        if min(self.surface_sigma_m, self.depth_sigma_m) <= 0 or self.surface_sample_count <= 0:
            raise ValueError("noise scales and surface_sample_count must be positive")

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
        camera_views: Sequence[AlignmentCameraView] = (),
        init_center_world: Sequence[float] | None = None,
        init_yaw_rad: float | None = None,
        init_scale_xyz: Sequence[float] | None = None,
    ) -> GravityLockedAlignmentResult:
        measured = np.asarray(measured_points_world, dtype=float).reshape(-1, 3)
        vertices, faces = canonical_mesh.vertices, canonical_mesh.faces
        if len(measured) == 0 or len(faces) == 0 or not np.isfinite(measured).all():
            raise ValueError("alignment needs a triangle mesh and finite measured points")
        samples, normals = self._sample_surface_with_normals(vertices, faces, self.surface_sample_count)
        if not len(samples):
            raise ValueError("canonical mesh has zero surface area")
        query = TriangleQuery(vertices, faces)
        measured_tree = cKDTree(measured)
        sample_tree = cKDTree(samples)
        rays = _AlignmentRays(free_space_rays)
        triangles = vertices[faces]
        face_normals = np.cross(triangles[:, 1] - triangles[:, 0], triangles[:, 2] - triangles[:, 0])
        calls = 0
        ray_seconds = 0.0

        def evaluate(x, coarse=False):
            nonlocal calls, ray_seconds
            calls += 1
            rotation = _rot_z(x[3])
            scale = np.exp(x[4:])
            world = (samples * scale) @ rotation.T + x[:3]
            transformed_normals = (normals / scale) @ rotation.T
            area_scale = np.linalg.norm(transformed_normals, axis=1)
            transformed_normals /= area_scale[:, None]
            local_measurements = ((measured - x[:3]) @ rotation) / scale
            distances, forward = _nearest_scaled_samples(sample_tree, samples, local_measurements, scale)
            residuals, jacobians, weights = [], [], []
            geometric_rows = []

            def add(residual, jacobian, weight):
                residuals.append(residual)
                jacobians.append(jacobian)
                weights.append(np.broadcast_to(weight, residual.shape))

            def add_surface(ids, targets, weight):
                delta = world[ids] - targets
                normal = transformed_normals[ids]
                sigma = self.surface_sigma_m
                plane_j = _projected_jacobian(samples[ids], normal, rotation, scale) / sigma
                geometric_rows.append(len(residuals))
                add(np.einsum("ij,ij->i", delta, normal) / sigma, plane_j, weight)
                # Coarse ICP keeps tangential capture. The fine solve uses the plane metric.
                if coarse:
                    for axis in np.eye(3):
                        ji = _projected_jacobian(samples[ids], np.broadcast_to(axis, delta.shape), rotation, scale)
                        add(delta @ axis / sigma, ji / sigma, weight)

            add_surface(forward, measured, self.surface_weight / len(measured))
            if camera_views:
                visible = np.zeros(len(samples), dtype=bool)
                for view in camera_views:
                    visible |= view.visible(world, transformed_normals, self.depth_sigma_m)
            else:
                visible = rays.visible(world, transformed_normals, self.depth_sigma_m)
            if visible.any():
                ids = np.flatnonzero(visible)
                _, matched = measured_tree.query(world[ids])
                area = area_scale[ids]
                add_surface(ids, measured[matched], self.visible_reverse_weight * area / area.sum())

            started = time.perf_counter()
            depths, local_hits, ray_ids, face_ids = rays.intrusions(query, x[:3], rotation, scale)
            ray_seconds += time.perf_counter() - started
            if len(depths):
                ray_j = np.zeros((len(depths), 7))
                if len(ray_ids):
                    n = (face_normals[face_ids] / scale) @ rotation.T
                    denom = np.einsum("ij,ij->i", n, rays.directions[ray_ids])
                    # Implicit ray/plane intersection: dt/dx = n.J / (n.d).
                    ray_j[ray_ids] = -_projected_jacobian(local_hits, n, rotation, scale) / denom[:, None]
                geometric_rows.append(len(residuals))
                add(depths / self.depth_sigma_m, ray_j / self.depth_sigma_m,
                    self.free_space_weight * self.free_space_depth_weight / len(depths))
            prior = np.eye(7)[4:]
            add(x[4:], prior, self.scale_reg_weight)
            r, j, w = np.concatenate(residuals), np.vstack(jacobians), np.concatenate(weights)
            magnitude = np.abs(r)
            irls = w / np.maximum(1., magnitude)
            loss = float(w @ np.where(magnitude <= 1., .5 * r**2, magnitude - .5))
            h = j.T @ (irls[:, None] * j)
            g = j.T @ (irls * r)
            # Determine observability from measurement geometry, before adding the scale prior.
            observed_h = np.zeros((7, 7))
            for index in geometric_rows:
                row_weights = weights[index] / np.maximum(1., np.abs(residuals[index]))
                observed_h += jacobians[index].T @ (row_weights[:, None] * jacobians[index])
            eigenvalues, basis = np.linalg.eigh(observed_h)
            strong = eigenvalues > max(eigenvalues[-1] * 1e-6, 1e-12)
            return _AlignmentEvaluation(loss, float(np.sqrt(np.mean(distances**2))),
                    float(np.mean(depths > 0)) if len(depths) else 0., h, g, basis[:, strong], basis[:, ~strong])

        lo, hi = np.log(self.scale_bounds)
        yaw = init_yaw_rad
        if yaw is None:
            yaw = _compute_obb_xy(measured)[1] if len(measured) >= 3 else 0.
        canonical_center = .5 * (vertices.min(axis=0) + vertices.max(axis=0))
        canonical_span = np.ptp(vertices, axis=0)
        iterations = 0

        def refine(x, state, steps, coarse):
            nonlocal iterations
            damping = 1e-3
            for _ in range(steps):
                iterations += 1
                h, g = state.hessian, state.gradient
                basis = np.eye(7) if coarse else state.strong
                if not basis.shape[1]:
                    break
                system = h + damping * np.diag(np.maximum(np.diag(h), 1.))
                step = -basis @ np.linalg.solve(basis.T @ system @ basis, basis.T @ g)
                step /= max(1., np.linalg.norm(step[:3]) / .3, np.max(np.abs(step[3:])) / .25)
                trial = x + step
                trial[4:] = np.clip(trial[4:], lo, hi)
                if np.linalg.norm(trial - x) < 1e-5:
                    break
                updated = evaluate(trial, coarse)
                if updated.loss < state.loss:
                    x, state = trial, updated
                    damping = max(1e-5, damping * .35)
                else:
                    damping *= 8.
                    if damping > 1000.:
                        break
            return x, state

        candidates = []

        def screen(angle, scale, local_q):
            rotation = _rot_z(angle)
            scale = np.clip(scale, *self.scale_bounds)
            center = init_center_world
            if center is None:
                center = (.5 * (local_q.max(axis=0) + local_q.min(axis=0)) - canonical_center * scale) @ rotation.T
            x = np.r_[center, angle, np.log(scale)]
            seed = evaluate(x)
            candidates.append((x, seed))
            if self.max_iter > 0:
                x, _ = refine(x, evaluate(x, True), min(4, self.max_iter), True)
                candidates.append((x, evaluate(x)))
            return seed

        initial = None
        if init_scale_xyz is not None:
            initial = screen(yaw, np.asarray(init_scale_xyz).reshape(3), measured @ _rot_z(yaw))
        for offset in (0., np.pi / 2, -np.pi / 2, np.pi):
            angle = wrap_angle(yaw + offset)
            local_q = measured @ _rot_z(angle)
            span = np.ptp(local_q, axis=0)
            # A single face supplies no thickness measurement on its normal axis.
            scale = np.divide(span, canonical_span, out=np.ones(3),
                              where=(canonical_span > 1e-9) & (span > self.surface_sigma_m))
            seed = screen(angle, scale, local_q)
            if initial is None:
                initial = seed
        best_x, best = min(candidates, key=lambda item: item[1].loss)
        best_x, best = refine(best_x, best, self.max_iter, False)
        scale = np.exp(best_x[4:])
        transform = np.eye(4)
        transform[:3, :3] = _rot_z(best_x[3])
        transform[:3, 3] = best_x[:3]
        mesh = TriangleMesh((vertices * scale) @ transform[:3, :3].T + best_x[:3], faces.copy(),
                            canonical_mesh.colors_rgb.copy())
        bound_mask = np.isclose(best_x[4:], lo) | np.isclose(best_x[4:], hi)
        return GravityLockedAlignmentResult(
            aligned_mesh=mesh,
            translation_xyz=tuple(best_x[:3]),
            yaw_rad=float(wrap_angle(best_x[3])),
            scale_xyz=tuple(scale),
            T_world_canonical=transform,
            initial_loss=initial.loss,
            final_loss=best.loss,
            initial_surface_rmse_m=initial.rmse,
            final_surface_rmse_m=best.rmse,
            initial_intrusion_rate=initial.intrusion_rate,
            final_intrusion_rate=best.intrusion_rate,
            iterations=iterations,
            nfev=calls,
            weak_directions=tuple(tuple(direction) for direction in best.weak.T),
            scale_at_bounds=tuple(bool(value) for value in bound_mask),
            raycast_s=ray_seconds,
        )
