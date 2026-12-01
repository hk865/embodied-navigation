"""360-degree surround view rendering, compact map feeds, and PixelGoal 3D depth backprojection.

Pure-CPU module consuming ONLY robot poses and RGB-D sensor observations (never
ground-truth semantic sensors or future simulator state).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from embodied_navigation.agent.runtime import ImageAttachment
from embodied_navigation.agent.tools.observation_frames import ObservationFrameStore
from embodied_navigation.common.geometry import quaternion_matrix, wrap_angle

SURROUND_MODES: tuple[str, ...] = ("none", "separate4", "mosaic2x2")
MAP_FEED_MODES: tuple[str, ...] = ("global_only", "local_and_global", "compact_panel")
APPROACH_PROFILES: tuple[str, ...] = ("standard", "strict_viewpoint")


@dataclass(frozen=True)
class SurroundViewSpec:
    """Calibration metadata for one horizontal camera slot on the robot body."""

    name: str
    color_uuid: str
    depth_uuid: str
    yaw_offset_deg: float
    badge: str


SURROUND_VIEW_SPECS: tuple[SurroundViewSpec, ...] = (
    SurroundViewSpec("front", "color_sensor", "depth_sensor", 0.0, "FRONT 0deg"),
    SurroundViewSpec("right", "color_right", "depth_right", -90.0, "RIGHT -90deg"),
    SurroundViewSpec("back", "color_back", "depth_back", 180.0, "BACK 180deg"),
    SurroundViewSpec("left", "color_left", "depth_left", 90.0, "LEFT +90deg"),
)
VIEW_BY_NAME: dict[str, SurroundViewSpec] = {sp.name: sp for sp in SURROUND_VIEW_SPECS}


def normalize_surround_mode(mode: str | None) -> str:
    """Validate and normalize surround observation mode."""
    norm = str(mode or "none").strip().lower()
    if norm not in SURROUND_MODES:
        raise ValueError(f"Unsupported surround_mode {mode!r}; expected one of {SURROUND_MODES}")
    return norm


def normalize_map_feed_mode(mode: str | None) -> str:
    """Validate and normalize global/local map image feeding mode."""
    norm = str(mode or "global_only").strip().lower()
    if norm not in MAP_FEED_MODES:
        raise ValueError(f"Unsupported map_feed_mode {mode!r}; expected one of {MAP_FEED_MODES}")
    return norm


def normalize_approach_profile(profile: str | None) -> str:
    """Validate and normalize terminal approach & stop-gate profile."""
    norm = str(profile or "standard").strip().lower()
    if norm not in APPROACH_PROFILES:
        raise ValueError(
            f"Unsupported approach_profile {profile!r}; expected one of {APPROACH_PROFILES}"
        )
    return norm


def update_surround_occupancy(daemon: Any, obs: Mapping[str, Any] | None) -> int:
    """Fuse side/back sensor depth views into ``daemon.occ_grid`` without modifying daemon."""
    if not isinstance(obs, Mapping) or not hasattr(daemon, "occ_grid"):
        return 0
    robot_mem, yaw_rad, _ = daemon.agent_pose()
    fused_views = 0
    for sp in SURROUND_VIEW_SPECS[1:]:
        depth_arr = obs.get(sp.depth_uuid)
        if isinstance(depth_arr, np.ndarray) and depth_arr.ndim >= 2 and depth_arr.size > 0:
            view_yaw = float(wrap_angle(float(yaw_rad) + math.radians(sp.yaw_offset_deg)))
            daemon.occ_grid.update(depth_arr, robot_mem, view_yaw)
            fused_views += 1
    return fused_views


def _extract_rgb_uint8(obs: Mapping[str, Any] | None, uuid_name: str) -> np.ndarray | None:
    if not isinstance(obs, Mapping):
        return None
    raw = obs.get(uuid_name)
    if not isinstance(raw, np.ndarray) or raw.ndim != 3 or raw.shape[2] < 3:
        return None
    arr = raw[:, :, :3]
    if arr.dtype != np.uint8:
        arr = np.clip(arr, 0, 255).astype(np.uint8)
    return arr


def _load_rgb_file(path: Path | None) -> np.ndarray | None:
    if path is None or not path.is_file():
        return None
    from PIL import Image

    with Image.open(path) as im:
        return np.asarray(im.convert("RGB"), dtype=np.uint8)


def render_surround_images(
    *,
    obs: Mapping[str, Any] | None,
    frames_dir: Path,
    seq: int,
    surround_mode: str = "none",
    front_vis_path: Path | None = None,
    front_raw_path: Path | None = None,
    prefix: str = "",
    frame_store: ObservationFrameStore | None = None,
    robot_pose: tuple | None = None,
    keyframe_id: str | None = None,
    sensor_poses: Mapping[str, tuple] | None = None,
) -> list[ImageAttachment]:
    """Render clickable RGB content, preserving each source camera's calibration."""
    from PIL import Image

    captured_at = time.monotonic_ns()
    mode = normalize_surround_mode(surround_mode)
    batch = frame_store.next_batch() if frame_store is not None else seq
    file_prefix = f"{prefix.strip('_')}_" if prefix else ""
    views = {}
    depths = {}
    poses = {}
    for sp in SURROUND_VIEW_SPECS:
        if mode == "none" and sp.name != "front":
            continue
        arr = _extract_rgb_uint8(obs, sp.color_uuid)
        # Only same-capture raw RGB is eligible for registered pixel queries.
        if sp.name == "front" and frame_store is None:
            for source in (front_vis_path, front_raw_path):
                saved = _load_rgb_file(source)
                if saved is not None:
                    arr = saved
                    break
        if arr is not None:
            views[sp.name] = Image.fromarray(arr)
            depths[sp.name] = obs.get(sp.depth_uuid) if obs is not None else None
            poses[sp.name] = (sensor_poses or {}).get(sp.depth_uuid)
    if not views:
        return []
    frames_dir.mkdir(parents=True, exist_ok=True)

    def attach(im, name, label, layout):
        path = frames_dir / f"{file_prefix}{name}_{batch:05d}.png"
        im.save(path)
        att = ImageAttachment(path, label)
        if frame_store is None:
            return att
        if robot_pose is None:
            raise ValueError("registered attachments require source robot pose")
        return frame_store.bind(att, batch=batch, source_size=im.size, layout=layout,
                                depths=depths, poses=poses, robot_pose=robot_pose,
                                keyframe_id=keyframe_id, frames_dir=frames_dir,
                                capture_monotonic_ns=captured_at)

    extra = []
    if (frame_store is not None and front_vis_path is not None and front_vis_path.is_file()
            and front_vis_path != front_raw_path):
        extra.append(ImageAttachment(front_vis_path, "front vision overlay (annotation only)"))

    if mode != "mosaic2x2" or len(views) == 1:
        return [attach(im, f"surround_{name}", f"{name} RGB camera",
                       {name: (0, 0, *im.size)}) for name, im in views.items()] + extra
    w, h = next(iter(views.values())).size
    canvas = Image.new("RGB", (2 * w, 2 * h), (30, 41, 59))
    layout = {}
    for name, left, top in (("front", 0, 0), ("right", w, 0), ("left", 0, h), ("back", w, h)):
        if name in views:
            canvas.paste(views[name].resize((w, h), Image.BILINEAR), (left, top))
            layout[name] = (left, top, left + w, top + h)
    return [attach(canvas, "mosaic2x2", "360 surround mosaic2x2 (TL=front, TR=right, BL=left, BR=back)", layout)] + extra


def compute_body_4dir_clearance(
    occ_grid: Any,
    robot_xyz_mem: Sequence[float],
    yaw_rad: float,
    *,
    max_range_m: float = 4.5,
) -> dict[str, float]:
    """Legacy range-censored distance to an obstacle ray hit (unknown is transparent)."""
    _, sectors = occ_grid.estimate_clearance_profile(
        robot_xyz_mem, num_sectors=16, max_range_m=max_range_m
    )
    n_sec = len(sectors)
    if n_sec == 0:
        return {"front": 0.0, "left": 0.0, "back": 0.0, "right": 0.0}
    out: dict[str, float] = {}
    for dir_name, offset_rad in (
        ("front", 0.0),
        ("left", math.pi * 0.5),
        ("back", math.pi),
        ("right", -math.pi * 0.5),
    ):
        world_ang = (float(yaw_rad) + offset_rad) % (2.0 * math.pi)
        idx = int(round((world_ang / (2.0 * math.pi)) * n_sec)) % n_sec
        out[dir_name] = round(float(sectors[idx]), 2)
    return out


def compute_bearing_clearance_m(
    occ_grid: Any,
    robot_xyz_mem: Sequence[float],
    yaw_rad: float,
    *,
    bearing_deg: float = 0.0,
    max_range_m: float = 4.5,
) -> float | None:
    """Sample walkable occupancy clearance along a robot-relative horizontal bearing."""
    if hasattr(occ_grid, "swept_clearance"):
        sweep = occ_grid.swept_clearance(robot_xyz_mem, yaw_rad + math.radians(bearing_deg),
                                         max_range_m=max_range_m)
        if sweep["state"] == "unknown" and sweep["verified_free_m"] == 0:
            return None
        return sweep["verified_free_m"]
    if occ_grid is None or not hasattr(occ_grid, "estimate_clearance_profile"):
        return None
    _, sectors = occ_grid.estimate_clearance_profile(
        robot_xyz_mem, num_sectors=16, max_range_m=max_range_m
    )
    n_sec = len(sectors)
    if n_sec == 0:
        return None
    world_ang = (float(yaw_rad) + math.radians(float(bearing_deg))) % (2.0 * math.pi)
    idx = int(round((world_ang / (2.0 * math.pi)) * n_sec)) % n_sec
    return round(float(sectors[idx]), 3)


def build_compact_map_digest(daemon: Any, target_label: str) -> dict[str, Any]:
    """Build a compact, token-efficient global+local spatial digest for the Agent."""
    robot_mem, yaw_rad, _ = daemon.agent_pose()
    cands = daemon.current_candidates(target_label)
    f_cnt = sum(1 for c in cands if str(c.get("id", "")).startswith("F"))
    m_cnt = sum(1 for c in cands if str(c.get("id", "")).startswith("M"))
    s_cnt = sum(1 for c in cands if str(c.get("id", "")).startswith("S"))

    rid = str(getattr(daemon.region_memory, "current_region_id", None) or daemon.current_zone_id or "R?")
    regions = getattr(daemon.region_memory, "regions", {}) or {}
    cur_reg = regions.get(rid)
    inspected_cnt = sum(
        1 for reg in regions.values() if getattr(reg, "status", "") == "inspected_closeup"
    )
    unexplored_exits = [
        f"{r_id}({getattr(reg, 'primary_label', 'open')}):exits={int(getattr(reg, 'unexplored_exits_count', 0))}"
        for r_id, reg in list(regions.items())[:8]
        if int(getattr(reg, "unexplored_exits_count", 0)) > 0
    ][:4]

    sweeps = {name: daemon.occ_grid.swept_clearance(robot_mem, yaw_rad + math.radians(angle))
              for name, angle in (("front", 0), ("right", -90), ("back", 180), ("left", 90))}
    clearance_4dir = {name: sweep["verified_free_m"] for name, sweep in sweeps.items()}
    return {
        "map_rev": int(daemon.memory.map_revision),
        "floor_z_m": round(float(robot_mem[2]), 2),
        "region": {
            "id": rid,
            "label": (getattr(cur_reg, "primary_label", "open_area") if cur_reg is not None else "open_area"),
            "status": (getattr(cur_reg, "status", "glimpsed") if cur_reg is not None else "glimpsed"),
        },
        "regions_inspected": f"{inspected_cnt}/{len(regions)}",
        "unexplored_region_exits": unexplored_exits,
        "clearance_4dir_m": clearance_4dir,
        "clearance_4dir_evidence": sweeps,
        "candidates_count": {"F": f_cnt, "M": m_cnt, "S": s_cnt},
    }


def render_map_attachments(
    daemon: Any,
    target_label: str,
    *,
    frames_dir: Path,
    seq: int,
    map_feed_mode: str = "global_only",
    include_floorplan: bool = False,
    include_local_map: bool = False,
    force_floorplan: bool = False,
    prefix: str = "",
) -> list[ImageAttachment]:
    """Render global 2.5D floorplan and/or ego-centric 2D local depth map attachments."""
    from PIL import Image

    mode = normalize_map_feed_mode(map_feed_mode)
    file_prefix = f"{prefix.strip('_')}_" if str(prefix or "").strip("_") else ""
    want_global = bool(include_floorplan or force_floorplan or mode in ("local_and_global", "compact_panel"))
    want_local = bool(include_local_map or (include_floorplan and mode in ("local_and_global", "compact_panel")))

    fp_path: Path | None = None
    if want_global and (include_floorplan or force_floorplan):
        fp_path = daemon.render_floorplan_if_needed(target_label, force=force_floorplan)

    local_path: Path | None = None
    if want_local:
        robot_mem, yaw_rad, _ = daemon.agent_pose()
        cands = daemon.current_candidates(target_label)
        frames_dir.mkdir(parents=True, exist_ok=True)
        local_path = daemon.occ_grid.render_local_map(
            frames_dir / f"{file_prefix}local_map_{seq:05d}.png",
            robot_mem,
            yaw_rad,
            cands,
        )

    if mode == "compact_panel" and local_path is not None and fp_path is not None:
        with Image.open(local_path) as im_l, Image.open(fp_path) as im_g:
            il = im_l.convert("RGB")
            ig = im_g.convert("RGB")
            th = max(il.height, ig.height)
            if il.height != th:
                il = il.resize((max(1, int(round(il.width * th / il.height))), th), Image.BILINEAR)
            if ig.height != th:
                ig = ig.resize((max(1, int(round(ig.width * th / ig.height))), th), Image.BILINEAR)
            panel = Image.new("RGB", (il.width + ig.width + 6, th), (21, 24, 30))
            panel.paste(il, (0, 0))
            panel.paste(ig, (il.width + 6, 0))
            panel_path = frames_dir / f"{file_prefix}map_panel_{seq:05d}.png"
            panel.save(panel_path)
            return [ImageAttachment(panel_path, "local 2D map (left) + global 2.5D floorplan (right)")]

    atts: list[ImageAttachment] = []
    if local_path is not None and local_path.is_file():
        atts.append(ImageAttachment(local_path, "local 2D ego depth map"))
    if fp_path is not None and fp_path.is_file():
        atts.append(ImageAttachment(fp_path, "global 2.5D floorplan"))
    return atts


def resolve_pixel_in_view(
    pixel_xy: Sequence[float],
    *,
    view: str = "front",
    img_width: int = 512,
    img_height: int = 512,
    normalized: bool = False,
    surround_mode: str = "none",
) -> tuple[str, float, float]:
    """Resolve user/VLM pixel coordinates (including ``mosaic2x2`` tiles) to ``(view, u, v)``."""
    if not isinstance(pixel_xy, (list, tuple)) or len(pixel_xy) != 2:
        raise ValueError("pixel_xy must be a 2-element [x, y] coordinate")
    px, py = float(pixel_xy[0]), float(pixel_xy[1])
    if not (math.isfinite(px) and math.isfinite(py)):
        raise ValueError("pixel_xy coordinates must be finite")

    w = max(1, int(img_width))
    h = max(1, int(img_height))
    v_norm = str(view or "front").strip().lower()
    is_mosaic_coord = v_norm in ("mosaic", "mosaic2x2") or (
        v_norm == "auto" and normalize_surround_mode(surround_mode) == "mosaic2x2"
    )
    if v_norm == "auto" and not is_mosaic_coord:
        v_norm = "front"

    if normalized:
        if not (0.0 <= px <= 1.0 and 0.0 <= py <= 1.0):
            raise ValueError(f"normalized pixel_xy out of [0, 1]: {[px, py]}")
        if is_mosaic_coord:
            px = px * float(2 * w - 1)
            py = py * float(2 * h - 1)
        else:
            px = px * float(w - 1)
            py = py * float(h - 1)

    if is_mosaic_coord:
        if not (0.0 <= px < float(2 * w) and 0.0 <= py < float(2 * h)):
            raise ValueError(f"mosaic pixel_xy out of bounds [0,{2*w})x[0,{2*h}): {[px, py]}")
        if px < float(w) and py < float(h):
            return ("front", px, py)
        if px >= float(w) and py < float(h):
            return ("right", px - float(w), py)
        if px < float(w) and py >= float(h):
            return ("left", px, py - float(h))
        return ("back", px - float(w), py - float(h))

    if v_norm not in VIEW_BY_NAME:
        raise ValueError(f"Unsupported view {view!r}; expected one of {(*VIEW_BY_NAME.keys(), 'mosaic')}")
    if not (0.0 <= px < float(w) and 0.0 <= py < float(h)):
        raise ValueError(f"pixel_xy out of bounds [0,{w})x[0,{h}): {[px, py]}")
    return (v_norm, px, py)


def _weighted_median(values: np.ndarray, weights: np.ndarray) -> float:
    order = np.argsort(values)
    cumulative = np.cumsum(weights[order])
    return float(values[order[np.searchsorted(cumulative, cumulative[-1] * 0.5)]])


def _depth_component(patch, center, min_range, max_range):
    """Select a depth-contiguous component with bilateral support at a missing center."""
    valid = np.isfinite(patch) & (patch >= min_range) & (patch <= max_range)
    cy, cx = center
    ys, xs = np.nonzero(valid)
    if ys.size == 0:
        return None
    center_valid = valid[cy, cx]
    nearest = np.argmin((ys-cy)**2 + (xs-cx)**2)
    seed = (cy, cx) if center_valid else (ys[nearest], xs[nearest])
    # Local adjacency lets a continuous sloped surface span more than the
    # per-edge depth tolerance without absorbing an occlusion boundary.
    component = np.zeros_like(valid)
    component[seed] = True
    pending = [seed]
    rows, cols = patch.shape
    while pending:
        row, col = pending.pop()
        d = float(patch[row, col])
        for y, x in ((row-1, col), (row+1, col), (row, col-1), (row, col+1)):
            if not (0 <= y < rows and 0 <= x < cols) or component[y, x] or not valid[y, x]:
                continue
            neighbor = float(patch[y, x])
            if abs(neighbor-d) <= 0.04 + 0.04 * min(d, neighbor):
                component[y, x] = True
                pending.append((y, x))
    ys, xs = np.nonzero(component)
    if not center_valid:
        # Interpolate an interior hole only, with nearby support on both axes.
        near = (np.abs(ys-cy) <= 2) & (np.abs(xs-cx) <= 2)
        if (np.sum(near) < 5 or len(ys) < 0.5 * patch.size
                or not (xs[near].min() < cx < xs[near].max()
                        and ys[near].min() < cy < ys[near].max())
                or np.any(valid & ~component)):
            return None
    weights = 1.0 / (1 + (ys-cy)**2 + (xs-cx)**2)
    values = patch[ys, xs].astype(float)
    median = _weighted_median(values, weights)
    mad = 1.4826 * _weighted_median(np.abs(values - median), weights)
    inliers = np.abs(values - median) <= max(0.025, 3.0 * mad)
    return float(patch[center]) if center_valid else median, mad, ys[inliers], xs[inliers], bool(center_valid)


def backproject_pixel_3d(
    depth_m: np.ndarray,
    pixel_uv: Sequence[float],
    *,
    robot_xyz_mem: Sequence[float],
    robot_yaw_rad: float,
    view: str = "front",
    hfov_deg: float = 90.0,
    camera_height_m: float = 0.88,
    sensor_pose: tuple | None = None,
    patch_radius_px: int = 4,
    min_range_m: float = 0.25,
    max_range_m: float = 10.0,
) -> dict[str, Any] | None:
    """Backproject one pixel ``(u, v)`` from a calibrated RGB-D view into Z-up world coordinates."""
    if depth_m is None or not isinstance(depth_m, np.ndarray) or depth_m.ndim < 2 or depth_m.size == 0:
        return None
    sp = VIEW_BY_NAME.get(str(view).strip().lower())
    if sp is None:
        return None

    arr = depth_m[:, :, 0] if depth_m.ndim == 3 else depth_m
    h, w = int(arr.shape[0]), int(arr.shape[1])
    u = float(pixel_uv[0])
    v = float(pixel_uv[1])
    if not (0.0 <= u < float(w) and 0.0 <= v < float(h)):
        return None

    r = max(0, int(patch_radius_px))
    uc = int(round(min(w - 1, max(0.0, u))))
    vc = int(round(min(h - 1, max(0.0, v))))
    r0, r1 = max(0, vc - r), min(h, vc + r + 1)
    c0, c1 = max(0, uc - r), min(w, uc + r + 1)
    patch = arr[r0:r1, c0:c1]
    component = _depth_component(patch, (vc-r0, uc-c0), min_range_m, max_range_m)
    if component is None:
        return None
    d, mad, ys, xs, center_valid = component
    if not (0.0 < hfov_deg < 180.0):
        raise ValueError("hfov_deg must lie between 0 and 180 degrees")
    fx = (0.5 * w) / math.tan(math.radians(hfov_deg) * 0.5)
    # Legacy yaw-only callers use their historical calibration. Habitat camera
    # samples at pixel centers, with the principal point between center pixels.
    cx, cy = ((w-1)/2, (h-1)/2) if sensor_pose is not None else (0.5*w, 0.5*h)
    rx, ry, rz = map(float, robot_xyz_mem)
    if sensor_pose is not None:
        pos, quat = sensor_pose
        hab_to_mem = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]])
        origin = hab_to_mem @ pos
        rotation = hab_to_mem @ quaternion_matrix(*quat)
    else:
        yaw = robot_yaw_rad + math.radians(sp.yaw_offset_deg)
        c, s = math.cos(yaw), math.sin(yaw)
        # Habitat optics are right/up/back.
        rotation = np.array([[s, 0, -c], [-c, 0, -s], [0, 1, 0]])
        origin = np.array([rx, ry, rz + camera_height_m])

    optical_ray = np.array([(u-cx)/fx, -(v-cy)/fx, -1.0])
    ray = rotation @ optical_ray
    world = origin + d * ray
    dx, dy = world[0] - rx, world[1] - ry
    normal = None
    upward_facing = False
    if ys.size >= 6:
        depths = patch[ys, xs]
        points = np.column_stack(((xs+c0-cx)*depths/fx, -(ys+r0-cy)*depths/fx, -depths))
        weights = 1.0 / (1.0 + (ys + r0 - vc)**2 + (xs + c0 - uc)**2)
        eig, vectors = np.linalg.eigh(np.cov(points.T, aweights=weights))
        # Reject rank-one structures (railings, silhouettes) and rough surfaces.
        if eig[1] > max(1e-10, 0.01*eig[2]) and eig[0] / eig[1] < 0.05:
            n = rotation @ vectors[:, 0]
            ray_unit = ray / np.linalg.norm(ray)
            if n @ ray_unit > 0:
                n = -n
            upward_facing = bool(n[2] > math.cos(math.pi/4))
            if -n @ ray_unit > math.cos(math.pi/4) and np.linalg.norm(n[:2]) > 1e-6:
                normal = n.tolist()
    return {
        "view": sp.name,
        "pixel_xy": [round(u, 2), round(v, 2)],
        "world_xyz": world.tolist(),
        "source_camera_xyz": origin.tolist(),
        "height_above_floor_m": float(world[2] - rz),
        "height_valid": True,
        "planar_depth_m": d,
        "horizontal_dist_m": math.hypot(dx, dy),
        "bearing_deg": math.degrees(wrap_angle(math.atan2(dy, dx) - robot_yaw_rad)),
        "valid_pixels": int(ys.size),
        "support_coverage": float(ys.size / patch.size),
        "depth_source": "center_measured" if center_valid else "supported_hole",
        "depth_mad_m": mad,
        "surface_normal_world": normal,
        "upward_facing_surface": upward_facing,
        "pose_source": "depth_sensor_state" if sensor_pose else "body_yaw_camera_offset",
    }


def measure_detection_foreground_depth_m(
    depth_m: np.ndarray | None,
    det: Any,
    *,
    hfov_deg: float = 90.0,
    min_range_m: float = 0.20,
    max_range_m: float = 10.0,
    percentile: float = 20.0,
) -> float | None:
    """Measure horizontal foreground surface distance (m) from live depth inside mask or eroded box."""
    if depth_m is not None and isinstance(depth_m, np.ndarray) and depth_m.ndim >= 2 and depth_m.size > 0:
        arr = depth_m[:, :, 0] if depth_m.ndim == 3 else depth_m
        h, w = int(arr.shape[0]), int(arr.shape[1])
        mask = getattr(det, "mask", None)
        roi_mask: np.ndarray | None = None
        if isinstance(mask, np.ndarray):
            mask_2d = mask[:, :, 0] if (mask.ndim == 3 and mask.shape[2] == 1) else mask
            if mask_2d.ndim == 2 and mask_2d.shape == (h, w):
                roi_mask = mask_2d.astype(bool)
        if roi_mask is None:
            box = getattr(det, "box_xyxy", None)
            if isinstance(box, (list, tuple, np.ndarray)) and len(box) >= 4:
                x0, y0, x1, y1 = [float(v) for v in box[:4]]
                bw = max(0.0, x1 - x0)
                bh = max(0.0, y1 - y0)
                ex0 = max(0, int(math.floor(x0 + 0.2 * bw)))
                ex1 = min(w, int(math.ceil(x1 - 0.2 * bw)))
                ey0 = max(0, int(math.floor(y0 + 0.2 * bh)))
                ey1 = min(h, int(math.ceil(y1 - 0.2 * bh)))
                if ex1 <= ex0:
                    ex0 = max(0, int(math.floor(x0)))
                    ex1 = min(w, int(math.ceil(x1)))
                if ey1 <= ey0:
                    ey0 = max(0, int(math.floor(y0)))
                    ey1 = min(h, int(math.ceil(y1)))
                if ex1 > ex0 and ey1 > ey0:
                    roi_mask = np.zeros((h, w), dtype=bool)
                    roi_mask[ey0:ey1, ex0:ex1] = True

        if roi_mask is not None and bool(np.any(roi_mask)):
            ys, xs = np.nonzero(roi_mask)
            d_vals = arr[ys, xs].astype(np.float64, copy=False)
            keep = np.isfinite(d_vals) & (d_vals >= float(min_range_m)) & (d_vals <= float(max_range_m))
            if bool(np.any(keep)):
                d_kept = d_vals[keep]
                xs_kept = xs[keep].astype(np.float64, copy=False)
                fx = (0.5 * w) / math.tan(math.radians(float(hfov_deg)) * 0.5)
                cx = 0.5 * w
                horiz = np.hypot(d_kept, (xs_kept - cx) * d_kept / fx)
                return round(float(np.percentile(horiz, float(percentile))), 3)

    for attr in ("surface_distance_m", "planar_depth_m"):
        val = getattr(det, attr, None)
        if val is not None:
            try:
                fval = float(val)
                if math.isfinite(fval) and float(min_range_m) <= fval <= float(max_range_m):
                    if attr == "planar_depth_m":
                        bearing = getattr(det, "bearing_deg", None)
                        if bearing is None or not abs(float(bearing)) < 90.0:
                            continue
                        fval /= math.cos(math.radians(float(bearing)))
                    return round(fval, 3)
            except (TypeError, ValueError):
                pass
    return None


__all__ = [
    "APPROACH_PROFILES",
    "MAP_FEED_MODES",
    "SURROUND_MODES",
    "SURROUND_VIEW_SPECS",
    "SurroundViewSpec",
    "VIEW_BY_NAME",
    "backproject_pixel_3d",
    "build_compact_map_digest",
    "compute_bearing_clearance_m",
    "compute_body_4dir_clearance",
    "measure_detection_foreground_depth_m",
    "normalize_approach_profile",
    "normalize_map_feed_mode",
    "normalize_surround_mode",
    "render_map_attachments",
    "render_surround_images",
    "resolve_pixel_in_view",
    "update_surround_occupancy",
]
