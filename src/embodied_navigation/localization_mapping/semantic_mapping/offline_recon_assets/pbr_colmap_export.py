"""PBR asset bundle export (OBJ/MTL/textures/USDA), COLMAP export, and 2DGS/PGSR runner."""

from __future__ import annotations

from functools import wraps
from inspect import signature
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.backend.pose_graph import invert

from ..camera_calibration import resolve_camera_calibration
from ..causal_memory import (
    CausalMemoryLedger,
    backproject_depth_16bit_to_points,
    load_depth_16bit_png,
)
from ..object_mesh_memory import TriangleMesh
from ..offline_recon_eval import (
    FreeSpaceRay,
    OfflineReconEvalReport,
    OfflineReconEvaluator,
    TriangleQuery,
)
from ._common import (
    COLMAP_MANIFEST_SCHEMA,
    PBR_BUNDLE_SCHEMA,
    TWODGS_VRAM_BUDGET_LIMIT_GB,
    atomic_bundle,
    gpu_serial_lock,
    safe_entity_name,
    _assert_relative_path_text,
    _matrix_to_colmap_qvec_wxyz,
)
from .mesh_derivation import (
    DerivedMeshScene,
    write_obj_and_mtl,
)

def _publish_bundle(manifest_name):
    def decorate(export):
        @wraps(export)
        def publish(*args, **kwargs):
            call = signature(export).bind(*args, **kwargs)
            output_dir = call.arguments["output_dir"]
            with atomic_bundle(output_dir, manifest_name) as stage:
                call.arguments["output_dir"] = stage
                result = export(*call.args, **call.kwargs)
            return Path(output_dir) / manifest_name if isinstance(result, Path) else result
        return publish
    return decorate


def _unwrap_face_corners(mesh, normals):
    """Give each triangle a separate padded chart, preserving each original corner normal."""
    corners = mesh.faces.reshape(-1)
    count = mesh.num_faces
    grid = math.ceil(math.sqrt(count))
    ix = np.arange(count)
    origin = np.column_stack((ix % grid, ix // grid))
    chart = np.array([[0.12, 0.12], [0.88, 0.12], [0.12, 0.88]])
    uv = ((origin[:, None, :] + chart) / grid).reshape(-1, 2)
    expanded = TriangleMesh(
        vertices=mesh.vertices[corners], faces=np.arange(len(corners)).reshape(-1, 3),
        colors_rgb=mesh.colors_rgb[corners],
    )
    return expanded, normals[corners], uv, grid


def _rasterize_albedo_texture(
    uvs: np.ndarray,
    faces: np.ndarray,
    colors_rgb: np.ndarray,
    *,
    size: int = 64,
) -> np.ndarray:
    """Bake vertex colors onto a UV albedo image using barycentric triangle rasterization."""
    c = np.asarray(colors_rgb, dtype=np.uint8).reshape(-1, 3)
    fill = np.median(c, axis=0).astype(np.uint8) if len(c) > 0 else np.array([165, 165, 165], dtype=np.uint8)
    img = np.tile(fill, (size, size, 1))
    if len(uvs) == 0 or len(faces) == 0:
        return img
    px_coords = np.column_stack([uvs[:, 0] * (size - 1), (1.0 - uvs[:, 1]) * (size - 1)])
    for tri in faces:
        p0, p1, p2 = px_coords[tri[0]], px_coords[tri[1]], px_coords[tri[2]]
        c0, c1, c2 = c[tri[0]].astype(np.float64), c[tri[1]].astype(np.float64), c[tri[2]].astype(np.float64)
        xmin = max(0, int(math.floor(min(p0[0], p1[0], p2[0]))))
        xmax = min(size - 1, int(math.ceil(max(p0[0], p1[0], p2[0]))))
        ymin = max(0, int(math.floor(min(p0[1], p1[1], p2[1]))))
        ymax = min(size - 1, int(math.ceil(max(p0[1], p1[1], p2[1]))))
        denom = (p1[1] - p2[1]) * (p0[0] - p2[0]) + (p2[0] - p1[0]) * (p0[1] - p2[1])
        if abs(denom) < 1e-6:
            continue
        for py in range(ymin, ymax + 1):
            for px in range(xmin, xmax + 1):
                w0 = ((p1[1] - p2[1]) * (px - p2[0]) + (p2[0] - p1[0]) * (py - p2[1])) / denom
                w1 = ((p2[1] - p0[1]) * (px - p2[0]) + (p0[0] - p2[0]) * (py - p2[1])) / denom
                w2 = 1.0 - w0 - w1
                if w0 >= -0.05 and w1 >= -0.05 and w2 >= -0.05:
                    rgb = np.clip(w0 * c0 + w1 * c1 + w2 * c2, 0.0, 255.0).astype(np.uint8)
                    img[py, px] = rgb
    return img


def _write_entity_usda(
    usda_path: Path,
    *,
    prim_name: str,
    mesh: TriangleMesh,
    normals: np.ndarray,
    uvs: np.ndarray,
    roughness_scalar: float,
    metallic_scalar: float,
) -> None:
    """Emit a lightweight, valid Z-up `.usda` mesh + UsdPreviewSurface with relative texture paths."""
    v = np.asarray(mesh.vertices, dtype=np.float64).reshape(-1, 3)
    f = np.asarray(mesh.faces, dtype=np.int32).reshape(-1, 3)
    pts_str = ", ".join(f"({p[0]:.5f}, {p[1]:.5f}, {p[2]:.5f})" for p in v)
    nrm_str = ", ".join(f"({n[0]:.5f}, {n[1]:.5f}, {n[2]:.5f})" for n in normals)
    uv_str = ", ".join(f"({uv[0]:.5f}, {uv[1]:.5f})" for uv in uvs)
    counts_str = ", ".join(["3"] * len(f))
    idx_str = ", ".join(f"{int(t[0])}, {int(t[1])}, {int(t[2])}" for t in f)

    safe_name = "".join(ch if (ch.isalnum() or ch == "_") else "_" for ch in prim_name)
    if not safe_name or safe_name[0].isdigit():
        safe_name = f"asset_{safe_name}"

    content = f"""#usda 1.0
(
    defaultPrim = "{safe_name}"
    metersPerUnit = 1.0
    upAxis = "Z"
)

def Xform "{safe_name}"
{{
    def Mesh "mesh" (
        prepend apiSchemas = ["MaterialBindingAPI"]
    )
    {{
        rel material:binding = </{safe_name}/Looks/PBRMaterial>
        int[] faceVertexCounts = [{counts_str}]
        int[] faceVertexIndices = [{idx_str}]
        point3f[] points = [{pts_str}]
        normal3f[] normals = [{nrm_str}] (
            interpolation = "vertex"
        )
        texCoord2f[] primvars:st = [{uv_str}] (
            interpolation = "vertex"
        )
        uniform token subdivisionScheme = "none"
    }}

    def Scope "Looks"
    {{
        def Material "PBRMaterial"
        {{
            token outputs:surface.connect = </{safe_name}/Looks/PBRMaterial/PreviewSurface.outputs:surface>

            def Shader "PreviewSurface"
            {{
                uniform token info:id = "UsdPreviewSurface"
                color3f inputs:diffuseColor.connect = </{safe_name}/Looks/PBRMaterial/AlbedoTex.outputs:rgb>
                float inputs:roughness = {float(roughness_scalar):.4f}
                float inputs:roughness.connect = </{safe_name}/Looks/PBRMaterial/RoughnessTex.outputs:r>
                float inputs:metallic = {float(metallic_scalar):.4f}
                float inputs:metallic.connect = </{safe_name}/Looks/PBRMaterial/MetallicTex.outputs:r>
                normal3f inputs:normal.connect = </{safe_name}/Looks/PBRMaterial/NormalTex.outputs:rgb>
                token outputs:surface
            }}

            def Shader "STReader"
            {{
                uniform token info:id = "UsdPrimvarReader_float2"
                token inputs:varname = "st"
                float2 outputs:result
            }}

            def Shader "AlbedoTex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @./textures/albedo.png@
                float2 inputs:st.connect = </{safe_name}/Looks/PBRMaterial/STReader.outputs:result>
                color3f outputs:rgb
            }}

            def Shader "RoughnessTex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @./textures/roughness.png@
                float2 inputs:st.connect = </{safe_name}/Looks/PBRMaterial/STReader.outputs:result>
                float outputs:r
            }}

            def Shader "MetallicTex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @./textures/metallic.png@
                float2 inputs:st.connect = </{safe_name}/Looks/PBRMaterial/STReader.outputs:result>
                float outputs:r
            }}

            def Shader "NormalTex"
            {{
                uniform token info:id = "UsdUVTexture"
                asset inputs:file = @./textures/normal.png@
                token inputs:sourceColorSpace = "raw"
                float4 inputs:scale = (2, 2, 2, 1)
                float4 inputs:bias = (-1, -1, -1, 0)
                float2 inputs:st.connect = </{safe_name}/Looks/PBRMaterial/STReader.outputs:result>
                float3 outputs:rgb
            }}
        }}
    }}
}}
"""
    usda_path.write_text(content, encoding="utf-8")


@_publish_bundle("asset_manifest.json")
def export_pbr_asset_bundle(
    scene: DerivedMeshScene,
    output_dir: str | Path,
    *,
    texture_size: int = 64,
    default_roughness: float = 0.78,
    default_metallic: float = 0.0,
) -> Path:
    """Export relative-path PBR asset bundle (OBJ+MTL+textures+USDA) for Blender/UE5/Isaac Sim."""
    from PIL import Image

    root = Path(output_dir)
    root.mkdir(parents=True, exist_ok=True)
    asset_entries: list[dict[str, Any]] = []
    scene_refs: list[str] = []

    for ent in scene.entities:
        if ent.mesh_anchor.num_faces == 0 or ent.mesh_anchor.num_vertices == 0:
            continue
        w_mesh = ent.world_mesh()
        w_nrm = ent.world_normals()
        w_mesh, w_nrm, uvs, grid = _unwrap_face_corners(w_mesh, w_nrm)
        safe_prim = safe_entity_name(ent.entity_id)

        ent_rel_dir = _assert_relative_path_text(f"assets/{safe_prim}", "entity_dir")
        ent_dir = root / ent_rel_dir
        tex_dir = ent_dir / "textures"
        tex_dir.mkdir(parents=True, exist_ok=True)

        rough_val = 0.86 if ent.entity_kind.startswith("plane_") else float(default_roughness)
        metal_val = float(default_metallic)

        albedo_img = _rasterize_albedo_texture(uvs, w_mesh.faces, w_mesh.colors_rgb, size=max(int(texture_size), grid * 6))
        rough_img = np.full((int(texture_size), int(texture_size)), int(round(rough_val * 255.0)), dtype=np.uint8)
        metal_img = np.full((int(texture_size), int(texture_size)), int(round(metal_val * 255.0)), dtype=np.uint8)
        normal_img = np.tile(np.array([128, 128, 255], dtype=np.uint8), (int(texture_size), int(texture_size), 1))

        Image.fromarray(albedo_img, mode="RGB").save(tex_dir / "albedo.png")
        Image.fromarray(rough_img, mode="L").save(tex_dir / "roughness.png")
        Image.fromarray(metal_img, mode="L").save(tex_dir / "metallic.png")
        Image.fromarray(normal_img, mode="RGB").save(tex_dir / "normal.png")

        write_obj_and_mtl(
            ent_dir / "mesh.obj",
            w_mesh,
            normals=w_nrm,
            uvs=uvs,
            material_name=f"{safe_prim}_mat",
            mtl_filename="material.mtl",
            albedo_texture_rel="textures/albedo.png",
            roughness_texture_rel="textures/roughness.png",
            metallic_texture_rel="textures/metallic.png",
            normal_texture_rel="textures/normal.png",
            roughness_scalar=rough_val,
            metallic_scalar=metal_val,
        )
        _write_entity_usda(
            ent_dir / "asset.usda",
            prim_name=safe_prim,
            mesh=w_mesh,
            normals=w_nrm,
            uvs=uvs,
            roughness_scalar=rough_val,
            metallic_scalar=metal_val,
        )

        scene_refs.append(
            f'    def Xform "{safe_prim}" (\n'
            f'        prepend references = @./{ent_rel_dir}/asset.usda@\n'
            f"    )\n    {{\n    }}"
        )

        asset_entries.append(
            {
                "entity_id": ent.entity_id,
                "entity_kind": ent.entity_kind,
                "geometric_category": ent.geometric_category,
                "semantic_label": ent.semantic_label,
                "submap_id": ent.submap_id,
                "anchor_observation_id": ent.anchor_observation_id,
                "pose_revision": ent.pose_revision,
                "resolved_revision": ent.resolved_revision,
                "source_observation_ids": ent.source_observation_ids,
                "source_revisions": ent.source_revisions,
                "source_submaps": ent.source_submaps,
                "geometry_provenance": "observations" if ent.has_geometry_evidence else "unproven",
                "reused_prototype_id": ent.reused_prototype_id,
                "completion_mode": ent.completion_mode,
                "obj_rel": f"{ent_rel_dir}/mesh.obj",
                "mtl_rel": f"{ent_rel_dir}/material.mtl",
                "usda_rel": f"{ent_rel_dir}/asset.usda",
                "pbr_slots": {
                    "albedo": f"{ent_rel_dir}/textures/albedo.png",
                    "roughness": f"{ent_rel_dir}/textures/roughness.png",
                    "metallic": f"{ent_rel_dir}/textures/metallic.png",
                    "normal": f"{ent_rel_dir}/textures/normal.png",
                },
            }
        )

    for entry in asset_entries:
        referenced = [entry["obj_rel"], entry["mtl_rel"], entry["usda_rel"], *entry["pbr_slots"].values()]
        if not all((root / rel).is_file() for rel in referenced):
            raise ValueError(f"incomplete PBR files for entity {entry['entity_id']!r}")
    scene_usda_path = root / "scene.usda"
    scene_usda_content = (
        '#usda 1.0\n(\n    defaultPrim = "World"\n    metersPerUnit = 1.0\n    upAxis = "Z"\n)\n\n'
        'def Xform "World"\n{\n' + "\n".join(scene_refs) + "\n}\n"
    )
    scene_usda_path.write_text(scene_usda_content, encoding="utf-8")

    manifest_path = root / "asset_manifest.json"
    atomic_write_json(
        manifest_path,
        {
            "schema": PBR_BUNDLE_SCHEMA,
            "as_of_ns": scene.as_of_ns,
            "pose_revision_cap": scene.pose_revision_cap,
            "scene_usda_rel": "scene.usda",
            "assets": asset_entries,
        },
    )
    return manifest_path


@_publish_bundle("colmap_manifest.json")
def export_colmap_dataset(
    ledger: CausalMemoryLedger,
    output_dir: str | Path,
    *,
    as_of_ns: int | None = None,
    pose_revision: int | None = None,
    K: np.ndarray | Mapping[str, np.ndarray] | None = None,
    T_body_cam_optical: np.ndarray | Mapping[str, np.ndarray] | None = None,
    convention: str = "robotics_zup",
    width: int = 512,
    height: int = 512,
    hfov_deg: float = 90.0,
    camera_height_m: float = 0.88,
    base_dir: str | Path | None = None,
    copy_images: bool = True,
    depth_stride: int = 8,
    max_points3d: int = 4000,
    points_world: np.ndarray | None = None,
    point_observation_ids: Sequence[str] | None = None,
    point_pose_revisions: Sequence[int] | None = None,
    occlusion_mesh: TriangleMesh | DerivedMeshScene | None = None,
    require_causal_occluder: bool = False,
    depth_occlusion_tol_m: float = 0.15,
) -> dict[str, Any]:
    """Export strictly causal-prefix camera poses, intrinsics & 3D points to COLMAP text format.

    COLMAP convention strictly enforced:
    - ``T_world_cam = T_world_obs @ T_body_cam_optical``
    - ``T_cam_world = inv(T_world_cam)`` (``p_cam = R_cw @ p_world + t_cw``)
    - ``qvec = [qw, qx, qy, qz]`` representing ``R_cw`` such that
      ``quaternion_matrix(*qvec) == R_cw`` and camera world origin is ``-R_cw.T @ t_cw``.
    """
    from PIL import Image

    if max_points3d < 0:
        raise ValueError("max_points3d must be nonnegative")
    prefix = ledger.query_prefix(as_of_ns=as_of_ns, pose_revision=pose_revision)
    obs_rows = prefix["observations"]
    if points_world is not None and point_observation_ids is None:
        raise ValueError(
            "point_observation_ids is required when points_world is provided to enforce causal prefix filtering"
        )

    out_root = Path(output_dir)
    sparse_dir = out_root / "sparse" / "0"
    images_dir = out_root / "images"
    sparse_dir.mkdir(parents=True, exist_ok=True)
    images_dir.mkdir(parents=True, exist_ok=True)

    root_base = Path(base_dir) if base_dir is not None else None
    camera_table: dict[tuple[int, int, float, float, float, float], int] = {}
    cameras_lines = [
        "# Camera list with one line of data per camera:",
        "#   CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]",
    ]
    image_records: list[dict[str, Any]] = []
    obs_revs: dict[str, int] = {}
    obs_depth_maps: dict[int, np.ndarray] = {}
    pts3d_xyz: list[np.ndarray] = []
    used_img_names: set[str] = set()
    copied_images_count = 0
    missing_images: list[str] = []
    unverified_image_sizes = []
    skipped_no_rgb: list[str] = []
    skipped_no_pose: list[str] = []

    for row in obs_rows:
        oid = str(row["observation_id"])
        meta = row.get("metadata") or {}
        revision = prefix["submap_poses"].get(row["submap_id"])
        if revision is None:
            skipped_no_pose.append(oid)
            continue
        T_wo = np.asarray(revision["T_world_submap"]) @ row["T_submap_obs"]
        used_rev = revision["pose_revision"]
        obs_revs[oid] = int(used_rev)

        # Require usable RGB image (and flat collision-free filename without '/')
        rgb_ref = row.get("rgb_ref")
        if not rgb_ref or not str(rgb_ref).strip():
            skipped_no_rgb.append(oid)
            continue

        safe_oid = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in oid).strip("._") or "obs"
        raw_src_name = Path(str(rgb_ref)).name
        safe_src_name = "".join(ch if (ch.isalnum() or ch in ("-", "_", ".")) else "_" for ch in raw_src_name).strip(".") or "img.png"
        suffix = Path(safe_src_name).suffix or ".png"
        if safe_src_name == f"{safe_oid}{suffix}" and safe_src_name not in used_img_names:
            cand_name = safe_src_name
        else:
            cand_name = f"{safe_oid}__{safe_src_name}"
        while cand_name in used_img_names:
            cand_name = f"{len(image_records) + 1}_{cand_name}"

        src_img = (root_base or Path()) / str(rgb_ref)
        if src_img.is_file():
            with Image.open(src_img) as image:
                w_px, h_px = image.size
            if copy_images:
                shutil.copy2(src_img, images_dir / cand_name)
                copied_images_count += 1
        elif copy_images:
            missing_images.append(oid)
            continue
        else:
            # Reference-only exports also support ledgers whose RGB is on another host.
            unverified_image_sizes.append(oid)
            w_px, h_px = int(meta.get("width", width)), int(meta.get("height", height))
        Km, T_bc = resolve_camera_calibration(
            row, width=w_px, height=h_px, hfov_deg=hfov_deg, K=K,
            T_body_cam_optical=T_body_cam_optical, convention=convention, camera_height_m=camera_height_m,
        )
        fx, fy, cx, cy = Km[0, 0], Km[1, 1], Km[0, 2], Km[1, 2]
        T_wc = T_wo @ T_bc
        T_cw = invert(T_wc)
        R_cw, t_cw = T_cw[:3, :3], T_cw[:3, 3]
        qw, qx, qy, qz = _matrix_to_colmap_qvec_wxyz(R_cw)

        used_img_names.add(cand_name)
        img_id = len(image_records) + 1

        cam_key = (w_px, h_px, round(fx, 6), round(fy, 6), round(cx, 6), round(cy, 6))
        cam_id = camera_table.get(cam_key)
        if cam_id is None:
            cam_id = len(camera_table) + 1
            camera_table[cam_key] = cam_id
            cameras_lines.append(
                f"{cam_id} PINHOLE {w_px} {h_px} {fx:.6f} {fy:.6f} {cx:.6f} {cy:.6f}"
            )

        image_records.append(
            {
                "image_id": img_id,
                "observation_id": oid,
                "pose_revision": int(used_rev),
                "camera_id": cam_id,
                "qvec_wxyz": (qw, qx, qy, qz),
                "tvec": (float(t_cw[0]), float(t_cw[1]), float(t_cw[2])),
                "R_cw": R_cw,
                "t_cw": t_cw,
                "cam_origin_world": T_wc[:3, 3].copy(),
                "fx": fx,
                "fy": fy,
                "cx": cx,
                "cy": cy,
                "width": w_px,
                "height": h_px,
                "name": cand_name,
            }
        )

        # Optional 3D points backprojected from causal depth PNG
        dref = row.get("depth_16bit_png_ref")
        if dref:
            dpath = Path(str(dref))
            if not dpath.is_absolute() and root_base is not None:
                dpath = root_base / dpath
            if dpath.is_file():
                depth_m = load_depth_16bit_png(
                    dpath, scale_m_per_unit=float(row.get("depth_scale_m_per_unit", 0.001))
                )
                if depth_m.shape != (h_px, w_px):
                    raise ValueError("registered RGB and depth dimensions must match")
                obs_depth_maps[img_id] = depth_m
                pts_w = backproject_depth_16bit_to_points(
                    depth_m,
                    T_wo,
                    K=Km,
                    T_body_cam_optical=T_bc,
                    convention="pinhole_optical",
                    stride=depth_stride,
                )
                if len(pts_w) > 0:
                    pts3d_xyz.append(pts_w)

    if points_world is not None:
        ext_pts = np.asarray(points_world, dtype=np.float64).reshape(-1, 3)
        assert point_observation_ids is not None
        if len(point_observation_ids) != len(ext_pts):
            raise ValueError("point_observation_ids must match points_world length")
        if (as_of_ns is not None or pose_revision is not None) and point_pose_revisions is None:
            raise ValueError(
                "point_pose_revisions is required when points_world is exported under as_of_ns or pose_revision constraints"
            )
        keep = np.array([str(oid) in obs_revs for oid in point_observation_ids], dtype=bool)
        if point_pose_revisions is not None:
            if len(point_pose_revisions) != len(ext_pts):
                raise ValueError("point_pose_revisions must match points_world length")
            keep &= np.array(
                [
                    (str(oid) in obs_revs) and (int(pr) == obs_revs[str(oid)])
                    for oid, pr in zip(point_observation_ids, point_pose_revisions)
                ],
                dtype=bool,
            )
        ext_pts = ext_pts[keep]
        if len(ext_pts) > 0:
            pts3d_xyz.append(ext_pts)

    # Deduplicate / cap sparse 3D points and synthesize visibility-checked 2D-3D tracks
    if pts3d_xyz and max_points3d:
        all_pts = np.vstack(pts3d_xyz)
        if len(all_pts) > max_points3d:
            # One midpoint per equal-population stratum across the full observation stream.
            indices = ((np.arange(max_points3d) * 2 + 1) * len(all_pts)) // (2 * max_points3d)
            all_pts = all_pts[indices]
    else:
        all_pts = np.empty((0, 3), dtype=np.float64)

    occ_mesh_obj: TriangleMesh | None = None
    occluder_causality = "none"
    if isinstance(occlusion_mesh, DerivedMeshScene):
        occluder_causality = "causal_scene"
        if as_of_ns is not None and (
            occlusion_mesh.as_of_ns is None or int(occlusion_mesh.as_of_ns) > int(as_of_ns)
        ):
            raise ValueError(
                f"occlusion_mesh as_of_ns={occlusion_mesh.as_of_ns} exceeds export cutoff as_of_ns={as_of_ns}"
            )
        if pose_revision is not None and (
            occlusion_mesh.pose_revision_cap is None
            or int(occlusion_mesh.pose_revision_cap) > int(pose_revision)
        ):
            raise ValueError(
                f"occlusion_mesh pose_revision_cap={occlusion_mesh.pose_revision_cap} exceeds export cap {pose_revision}"
            )
        for ent in occlusion_mesh.entities:
            if ent.anchor_observation_id not in obs_revs:
                raise ValueError(
                    f"occlusion_mesh entity {ent.entity_id!r} references future anchor {ent.anchor_observation_id!r}"
                )
            if ent.pose_revision != obs_revs[ent.anchor_observation_id]:
                raise ValueError(f"occlusion_mesh anchor {ent.anchor_observation_id!r} has a stale revision")
            for oid in set(ent.source_observation_ids) | set(ent.source_revisions):
                if oid not in obs_revs or (oid in ent.source_revisions and ent.source_revisions[oid] != obs_revs[oid]):
                    raise ValueError(f"occlusion_mesh source {oid!r} has future or stale pose evidence")
            if not ent.has_geometry_evidence:
                occluder_causality = "unproven"
        occ_mesh_obj = occlusion_mesh.to_combined_world_mesh()
    elif isinstance(occlusion_mesh, TriangleMesh):
        occluder_causality = "unproven"
        occ_mesh_obj = occlusion_mesh
    if require_causal_occluder and occluder_causality == "unproven":
        raise ValueError("occlusion mesh has no verified causal provenance")

    occluder = None if occ_mesh_obj is None else TriangleQuery(occ_mesh_obj.vertices, occ_mesh_obj.faces)
    img_points2d: dict[int, list[tuple[float, float, int]]] = {r["image_id"]: [] for r in image_records}
    point_tracks: list[list[tuple[int, int]]] = [[] for _ in range(len(all_pts))]
    occ_tol = float(depth_occlusion_tol_m)

    if len(all_pts) > 0:
        for rec in image_records:
            iid = rec["image_id"]
            p_cam = all_pts @ rec["R_cw"].T + rec["t_cw"][None, :]
            zc = p_cam[:, 2]
            u = rec["fx"] * (p_cam[:, 0] / np.maximum(zc, 1e-9)) + rec["cx"]
            v = rec["fy"] * (p_cam[:, 1] / np.maximum(zc, 1e-9)) + rec["cy"]
            vis = (
                (zc > 0.15)
                & (u >= 0.0)
                & (u < float(rec["width"]))
                & (v >= 0.0)
                & (v < float(rec["height"]))
            )
            cand_indices = np.where(vis)[0]
            if len(cand_indices) == 0:
                continue

            # 1. Depth-map occlusion check when causal depth frame is available
            dmap = obs_depth_maps.get(iid)
            if dmap is not None:
                dh, dw = dmap.shape[:2]
                iu = np.rint(u[cand_indices]).astype(np.int64)
                iv = np.rint(v[cand_indices]).astype(np.int64)
                valid = (iu < dw) & (iv < dh)
                cand_indices = cand_indices[valid]
                d_meas = dmap[iv[valid], iu[valid]]
                unoccluded_d = (~np.isfinite(d_meas)) | (d_meas <= 0.05) | (zc[cand_indices] <= d_meas + occ_tol)
                cand_indices = cand_indices[unoccluded_d]
                if len(cand_indices) == 0:
                    continue

            # 2. Geometric mesh raycast occlusion check when occlusion_mesh is provided
            if occluder is not None:
                cam_o = rec["cam_origin_world"]
                deltas = all_pts[cand_indices] - cam_o[None, :]
                dists = np.linalg.norm(deltas, axis=1)
                valid_ray = dists > occ_tol + 0.10
                if np.any(valid_ray):
                    r_idx = cand_indices[valid_ray]
                    r_dirs = deltas[valid_ray] / dists[valid_ray][:, None]
                    r_orig = np.tile(cam_o, (len(r_idx), 1))
                    hit_occ, _ = occluder.first_hit(
                        r_orig, r_dirs, 0.05, np.maximum(0.06, dists[valid_ray] - occ_tol)
                    )
                    keep_occ = np.ones(len(cand_indices), dtype=bool)
                    keep_occ[valid_ray] = ~hit_occ
                    cand_indices = cand_indices[keep_occ]
                    if len(cand_indices) == 0:
                        continue

            # 3. Per-pixel Z-buffer deduplication to prevent background bleed-through
            pixel_min_z: dict[tuple[int, int], float] = {}
            pix_keys: list[tuple[int, int]] = []
            for pt_idx in cand_indices.tolist():
                pk = (int(round(float(u[pt_idx]))), int(round(float(v[pt_idx]))))
                pix_keys.append(pk)
                zv = float(zc[pt_idx])
                prev_z = pixel_min_z.get(pk)
                if prev_z is None or zv < prev_z:
                    pixel_min_z[pk] = zv

            for pt_idx, pk in zip(cand_indices.tolist(), pix_keys):
                if float(zc[pt_idx]) > pixel_min_z[pk] + occ_tol:
                    continue
                p2d_idx = len(img_points2d[iid])
                p3d_id = pt_idx + 1
                img_points2d[iid].append((float(u[pt_idx]), float(v[pt_idx]), p3d_id))
                point_tracks[pt_idx].append((iid, p2d_idx))

    images_lines = [
        "# Image list with two lines of data per image:",
        "#   IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME",
        "#   POINTS2D[] as (X, Y, POINT3D_ID)",
    ]
    for rec in image_records:
        qw, qx, qy, qz = rec["qvec_wxyz"]
        tx, ty, tz = rec["tvec"]
        images_lines.append(
            f"{rec['image_id']} {qw:.8f} {qx:.8f} {qy:.8f} {qz:.8f} "
            f"{tx:.8f} {ty:.8f} {tz:.8f} {rec['camera_id']} {rec['name']}"
        )
        p2d_tokens = [f"{x:.3f} {y:.3f} {pid}" for x, y, pid in img_points2d[rec["image_id"]]]
        images_lines.append(" ".join(p2d_tokens))

    points3d_lines = [
        "# 3D point list with one line of data per point:",
        "#   POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)",
    ]
    for pt_idx in range(len(all_pts)):
        x, y, z = all_pts[pt_idx]
        trk = " ".join(f"{iid} {pidx}" for iid, pidx in point_tracks[pt_idx])
        line = f"{pt_idx + 1} {x:.6f} {y:.6f} {z:.6f} 165 165 165 0.0"
        if trk:
            line = f"{line} {trk}"
        points3d_lines.append(line)

    (sparse_dir / "cameras.txt").write_text("\n".join(cameras_lines) + "\n", encoding="utf-8")
    (sparse_dir / "images.txt").write_text("\n".join(images_lines) + "\n", encoding="utf-8")
    (sparse_dir / "points3D.txt").write_text("\n".join(points3d_lines) + "\n", encoding="utf-8")

    manifest = {
        "schema": COLMAP_MANIFEST_SCHEMA,
        "as_of_ns": as_of_ns,
        "pose_revision_cap": pose_revision,
        "camera_pose_convention": "T_cw_qvec_wxyz",
        "num_cameras": len(camera_table),
        "num_images": len(image_records),
        "num_points3d": int(len(all_pts)),
        "copied_images_count": copied_images_count,
        "missing_images": missing_images,
        "unverified_image_sizes": unverified_image_sizes,
        "occluder_causality": occluder_causality,
        "skipped_no_rgb": skipped_no_rgb,
        "skipped_no_pose": skipped_no_pose,
        "sparse_dir_rel": "sparse/0",
        "images_dir_rel": "images",
    }
    atomic_write_json(out_root / "colmap_manifest.json", manifest)
    return manifest


class TwoDGSComparisonRunner:
    """Offline serial 2DGS / PGSR runner & mesh-vs-GS comparison wrapper."""

    def __init__(
        self,
        *,
        backend: str = "2dgs",
        vram_budget_gb: float = 16.0,
        serial_only: bool = True,
        repo_dir: str | Path | None = None,
        python_executable: str = "python3",
        iterations: int = 7000,
        gpu_uuid: str | None = None,
        subprocess_runner: Callable[..., Any] | None = None,
    ) -> None:
        if backend not in ("2dgs", "pgsr"):
            raise ValueError(f"unsupported backend {backend!r}; expected '2dgs' or 'pgsr'")
        budget = float(vram_budget_gb)
        if not math.isfinite(budget) or budget <= 0.0 or budget > TWODGS_VRAM_BUDGET_LIMIT_GB:
            raise ValueError(
                f"vram_budget_gb must be in (0, {TWODGS_VRAM_BUDGET_LIMIT_GB}], got {vram_budget_gb}"
            )
        if not serial_only:
            raise ValueError("TwoDGSComparisonRunner requires serial_only=True")
        self.backend = backend
        self.vram_budget_gb = budget
        self.serial_only = True
        self.repo_dir = Path(repo_dir) if repo_dir is not None else None
        self.python_executable = str(python_executable)
        self.gpu_uuid = gpu_uuid
        self.iterations = int(iterations)
        self._subprocess_runner = subprocess_runner or subprocess.run

    def execution_protocol(self) -> dict[str, Any]:
        return {
            "backend": self.backend,
            "vram_budget_gb": self.vram_budget_gb,
            "gpu_uuid": self.gpu_uuid,
            "enforced_vram_limit_gb": None,
            "measured_peak_vram_gb": None,
            "vram_limit_gb": TWODGS_VRAM_BUDGET_LIMIT_GB,
            "serial_only": self.serial_only,
            "forbid_concurrent_gpu_jobs": ["online_sim", "hunyuan3d"],
        }

    def build_command(
        self,
        *,
        colmap_dir: str | Path,
        output_dir: str | Path,
    ) -> list[str]:
        train_script = "train.py"
        if self.repo_dir is not None:
            train_script = str(self.repo_dir / "train.py")
        cmd = [
            self.python_executable,
            train_script,
            "-s",
            str(colmap_dir),
            "-m",
            str(output_dir),
            "--iterations",
            str(self.iterations),
        ]
        if self.backend == "2dgs":
            cmd.append("--depth_ratio")
            cmd.append("0")
        elif self.backend == "pgsr":
            cmd.extend(["--max_abs_split_points", "0"])
        return cmd

    def run(
        self,
        *,
        colmap_dir: str | Path,
        output_dir: str | Path,
        dry_run: bool = True,
        timeout_s: float = 1800.0,
    ) -> dict[str, Any]:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        cmd = self.build_command(colmap_dir=colmap_dir, output_dir=out_path)
        if dry_run:
            return {
                "status": "planned_dry_run",
                "command": cmd,
                "protocol": self.execution_protocol(),
                "colmap_dir": str(colmap_dir),
                "output_dir": str(out_path),
            }
        run_dir = Path(tempfile.mkdtemp(prefix="run-", dir=out_path)).resolve()
        cmd = self.build_command(colmap_dir=Path(colmap_dir).resolve(), output_dir=run_dir)
        cmd[1] = str(Path(cmd[1]).resolve())
        if Path(cmd[0]).is_file():
            cmd[0] = str(Path(cmd[0]).resolve())
        with gpu_serial_lock(self.gpu_uuid) as env:
            t0 = time.perf_counter()
            proc = self._subprocess_runner(
                cmd, check=True, timeout=float(timeout_s), capture_output=True, text=True, env=env, cwd=run_dir
            )
            elapsed_s = round(time.perf_counter() - t0, 4)
            metrics = self._read_metrics(run_dir)
            atomic_write_json(out_path / "latest_run.json", {"run_dir": run_dir.name})
        return {
            "status": "completed",
            "command": cmd,
            "protocol": self.execution_protocol(),
            "output_dir": str(run_dir),
            "elapsed_s": elapsed_s,
            "returncode": int(getattr(proc, "returncode", 0)),
            "metrics": metrics,
        }

    def load_metrics(self, output_dir: str | Path) -> dict[str, Any]:
        with gpu_serial_lock(self.gpu_uuid):
            out_path = Path(output_dir)
            latest = out_path / "latest_run.json"
            if latest.is_file():
                run_name = json.loads(latest.read_text(encoding="utf-8"))["run_dir"]
                out_path /= _assert_relative_path_text(run_name, "run_dir")
            return self._read_metrics(out_path)

    @staticmethod
    def _read_metrics(out_path: Path) -> dict[str, Any]:
        for fname in ("results.json", "metrics.json"):
            cand = out_path / fname
            if cand.is_file():
                data = json.loads(cand.read_text(encoding="utf-8"))
                return dict(data)
        return {}

    def compare_with_mesh_reconstruction(
        self,
        *,
        mesh_eval: OfflineReconEvalReport,
        gs_output_dir: str | Path,
        gs_mesh: TriangleMesh | None = None,
        gt_mesh: TriangleMesh | None = None,
        free_space_rays: Sequence[FreeSpaceRay] = (),
        evaluator: OfflineReconEvaluator | None = None,
    ) -> dict[str, Any]:
        gs_metrics = self.load_metrics(gs_output_dir)
        gs_geom_report: dict[str, Any] | None = None
        if gs_mesh is not None and gt_mesh is not None:
            ev = evaluator or OfflineReconEvaluator()
            gs_geom_report = ev.evaluate(
                pred_mesh=gs_mesh,
                gt_mesh=gt_mesh,
                free_space_rays=free_space_rays,
            ).to_dict()
        return {
            "protocol": self.execution_protocol(),
            "connected_mesh_eval": mesh_eval.to_dict(),
            "gs_appearance_metrics": gs_metrics,
            "gs_geometry_eval": gs_geom_report,
        }
