"""360-degree surround view rendering, compact map feeds, and PixelGoal 3D depth backprojection.

Pure-CPU module consuming ONLY robot poses and RGB-D sensor observations (never
ground-truth semantic sensors or future simulator state).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from embodied_navigation.agent.runtime import ImageAttachment
from embodied_navigation.common.geometry import wrap_angle

SURROUND_MODES: tuple[str, ...] = ("none", "separate4", "mosaic2x2")
INGEST_VIEW_MODES: tuple[str, ...] = ("front", "surround4")
MAP_FEED_MODES: tuple[str, ...] = ("global_only", "local_and_global", "compact_panel")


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


def normalize_ingest_views(mode: str | None) -> str:
    """校验并归一化感知入库视角模式（``front`` 或 ``surround4``）。"""
    norm = str(mode or "front").strip().lower()
    if norm not in INGEST_VIEW_MODES:
        raise ValueError(f"Unsupported ingest_views {mode!r}; expected one of {INGEST_VIEW_MODES}")
    return norm


def normalize_map_feed_mode(mode: str | None) -> str:
    """Validate and normalize global/local map image feeding mode."""
    norm = str(mode or "global_only").strip().lower()
    if norm not in MAP_FEED_MODES:
        raise ValueError(f"Unsupported map_feed_mode {mode!r}; expected one of {MAP_FEED_MODES}")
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


def _draw_corner_badge(pil_img: Any, text: str) -> None:
    from PIL import ImageDraw

    draw = ImageDraw.Draw(pil_img)
    pad_w = max(86, len(text) * 7 + 12)
    draw.rectangle([4, 4, 4 + pad_w, 22], fill=(15, 23, 42))
    draw.text((9, 7), text, fill=(241, 245, 249))


def render_surround_images(
    *,
    obs: Mapping[str, Any] | None,
    frames_dir: Path,
    seq: int,
    surround_mode: str = "none",
    front_vis_path: Path | None = None,
    front_raw_path: Path | None = None,
    prefix: str = "",
) -> list[ImageAttachment]:
    """Build monocular, ``separate4``, or ``mosaic2x2`` RGB attachments inside ``frames_dir``."""
    from PIL import Image, ImageDraw

    mode = normalize_surround_mode(surround_mode)
    file_prefix = f"{prefix.strip('_')}_" if str(prefix or "").strip("_") else ""
    best_front_path = (
        front_vis_path
        if (front_vis_path is not None and front_vis_path.is_file())
        else (front_raw_path if (front_raw_path is not None and front_raw_path.is_file()) else None)
    )

    if mode == "none":
        if best_front_path is not None:
            return [ImageAttachment(best_front_path, "front RGB camera")]
        arr0 = _extract_rgb_uint8(obs, "color_sensor")
        if arr0 is None:
            return []
        frames_dir.mkdir(parents=True, exist_ok=True)
        out0 = frames_dir / f"{file_prefix}surround_front_{seq:05d}.png"
        Image.fromarray(arr0).save(out0)
        return [ImageAttachment(out0, "front RGB camera")]

    view_arrays: dict[str, np.ndarray] = {}
    front_arr = _load_rgb_file(best_front_path)
    if front_arr is None:
        front_arr = _extract_rgb_uint8(obs, "color_sensor")
    if front_arr is not None:
        view_arrays["front"] = front_arr

    for sp in SURROUND_VIEW_SPECS[1:]:
        arr = _extract_rgb_uint8(obs, sp.color_uuid)
        if arr is not None:
            view_arrays[sp.name] = arr

    if not view_arrays:
        return []
    if len(view_arrays) == 1 and "front" in view_arrays:
        if best_front_path is not None:
            return [ImageAttachment(best_front_path, "front RGB camera")]
        frames_dir.mkdir(parents=True, exist_ok=True)
        out0 = frames_dir / f"{file_prefix}surround_front_{seq:05d}.png"
        Image.fromarray(view_arrays["front"]).save(out0)
        return [ImageAttachment(out0, "front RGB camera")]

    frames_dir.mkdir(parents=True, exist_ok=True)
    if mode == "separate4":
        atts: list[ImageAttachment] = []
        for sp in SURROUND_VIEW_SPECS:
            arr = view_arrays.get(sp.name)
            if arr is None:
                continue
            if sp.name == "front" and best_front_path is not None:
                atts.append(ImageAttachment(best_front_path, f"front RGB camera ({sp.badge})"))
                continue
            out_p = frames_dir / f"{file_prefix}surround_{sp.name}_{seq:05d}.png"
            Image.fromarray(arr).save(out_p)
            atts.append(ImageAttachment(out_p, f"{sp.name} RGB camera ({sp.badge})"))
        return atts

    # mosaic2x2: exact 2W x 2H tiling preserving each quadrant's pixel coordinates:
    # TL=front(0 deg), TR=right(-90 deg), BL=left(+90 deg), BR=back(180 deg)
    ref_arr = (
        view_arrays["front"]
        if "front" in view_arrays
        else next(iter(view_arrays.values()))
    )
    h, w = int(ref_arr.shape[0]), int(ref_arr.shape[1])
    canvas = Image.new("RGB", (w * 2, h * 2), (17, 24, 39))
    quad_layout = (
        ("front", 0, 0),
        ("right", w, 0),
        ("left", 0, h),
        ("back", w, h),
    )
    for vname, ox, oy in quad_layout:
        arr = view_arrays.get(vname)
        sp = VIEW_BY_NAME[vname]
        if arr is None:
            tile = Image.new("RGB", (w, h), (30, 41, 59))
        else:
            tile = Image.fromarray(arr)
            if tile.size != (w, h):
                tile = tile.resize((w, h), Image.BILINEAR)
        _draw_corner_badge(tile, sp.badge)
        canvas.paste(tile, (ox, oy))
    draw = ImageDraw.Draw(canvas)
    draw.line([(w, 0), (w, 2 * h)], fill=(148, 163, 184), width=2)
    draw.line([(0, h), (2 * w, h)], fill=(148, 163, 184), width=2)

    mosaic_path = frames_dir / f"{file_prefix}mosaic2x2_{seq:05d}.png"
    canvas.save(mosaic_path)
    return [
        ImageAttachment(
            mosaic_path,
            "360 surround mosaic2x2 (TL=front 0deg, TR=right -90deg, BL=left +90deg, BR=back 180deg)",
        )
    ]


def compute_body_4dir_clearance(
    occ_grid: Any,
    robot_xyz_mem: Sequence[float],
    yaw_rad: float,
    *,
    max_range_m: float = 4.5,
) -> dict[str, float]:
    """Sample robot-relative ``front/left/back/right`` obstacle clearances from ``occ_grid``."""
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

    clearance_4dir = compute_body_4dir_clearance(daemon.occ_grid, robot_mem, yaw_rad)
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


def backproject_pixel_3d(
    depth_m: np.ndarray,
    pixel_uv: Sequence[float],
    *,
    robot_xyz_mem: Sequence[float],
    robot_yaw_rad: float,
    view: str = "front",
    hfov_deg: float = 90.0,
    camera_height_m: float = 0.88,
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
    valid = patch[np.isfinite(patch) & (patch >= float(min_range_m)) & (patch <= float(max_range_m))]

    d_center = float(arr[vc, uc])
    if math.isfinite(d_center) and float(min_range_m) <= d_center <= float(max_range_m):
        d = d_center
    elif valid.size > 0:
        d = float(np.percentile(valid, 35))
    else:
        return None

    fx = (0.5 * w) / math.tan(math.radians(float(hfov_deg)) * 0.5)
    fy = fx
    cx = 0.5 * w
    cy = 0.5 * h

    # Camera frame (Z-up robotics): +x_cam forward, +y_cam left, +z_cam height above floor
    x_cam = d
    y_cam = -(u - cx) * d / fx
    z_cam = -(v - cy) * d / fy + float(camera_height_m)

    cam_yaw = float(wrap_angle(float(robot_yaw_rad) + math.radians(sp.yaw_offset_deg)))
    c_y, s_y = math.cos(cam_yaw), math.sin(cam_yaw)
    rx, ry, rz = float(robot_xyz_mem[0]), float(robot_xyz_mem[1]), float(robot_xyz_mem[2])
    wx = rx + c_y * x_cam - s_y * y_cam
    wy = ry + s_y * x_cam + c_y * y_cam
    wz = rz + z_cam

    local_bearing_rad = math.atan2(y_cam, x_cam)
    body_bearing_deg = math.degrees(
        float(wrap_angle(math.radians(sp.yaw_offset_deg) + local_bearing_rad))
    )
    horiz_dist = math.hypot(x_cam, y_cam)
    return {
        "view": sp.name,
        "pixel_xy": [round(u, 1), round(v, 1)],
        "world_xyz": [round(wx, 3), round(wy, 3), round(wz, 3)],
        "height_above_floor_m": round(z_cam, 3),
        "planar_depth_m": round(d, 3),
        "horizontal_dist_m": round(horiz_dist, 3),
        "bearing_deg": round(body_bearing_deg, 1),
        "valid_pixels": int(valid.size),
    }


def validate_ingest_parity_record(
    record: Mapping[str, Any],
    *,
    ingest_views: str,
) -> tuple[bool, str]:
    """统一校验单集落盘/内存记录的四向或前视入库视角完整性与计数器一致性。"""
    norm_views = normalize_ingest_views(ingest_views)
    expected = {"front"} if norm_views == "front" else {"front", "right", "back", "left"}
    obs_raw = record.get("observed_ingest_view_names")
    miss_raw = record.get("missing_ingest_view_names")
    inc_raw = record.get("incomplete_surround_frames")
    if not isinstance(obs_raw, (list, tuple)) or not isinstance(miss_raw, (list, tuple)):
        return False, "missing_ingest_view_lists"
    if isinstance(inc_raw, bool) or not isinstance(inc_raw, int):
        return False, "invalid_incomplete_surround_frames"
    if int(inc_raw) != 0:
        return False, f"incomplete_surround_frames:{int(inc_raw)}"
    if len(miss_raw) > 0:
        return False, f"missing_ingest_view_names:{[str(v) for v in miss_raw]}"
    observed = {str(v).strip() for v in obs_raw if str(v).strip()}
    if observed != expected:
        return False, f"observed_views_mismatch:{sorted(observed)}!={sorted(expected)}"
    return True, "ok"


def record_requires_strict_ingest_parity(
    record: Mapping[str, Any],
    *,
    run_config: Mapping[str, Any] | None = None,
    arm_signature: Mapping[str, Any] | None = None,
) -> tuple[bool, str]:
    """统一判断落盘或在线 episode 记录是否必须执行严格视角入库一致性门控。"""
    exp_ingest = "front"
    if isinstance(run_config, Mapping) and run_config.get("ingest_views"):
        exp_ingest = normalize_ingest_views(str(run_config["ingest_views"]))
    elif isinstance(arm_signature, Mapping) and arm_signature.get("ingest_views"):
        exp_ingest = normalize_ingest_views(str(arm_signature["ingest_views"]))
    has_obs_keys = any(
        k in record
        for k in ("observed_ingest_view_names", "missing_ingest_view_names", "incomplete_surround_frames")
    )
    explicit_tel_off = isinstance(run_config, Mapping) and (run_config.get("strict_ablation_telemetry") is False)
    has_nondefault_obs = (
        record.get("observed_ingest_view_names") != []
        or record.get("missing_ingest_view_names") != []
        or record.get("incomplete_surround_frames") != 0
        or isinstance(record.get("incomplete_surround_frames"), bool)
    )
    strict_tel = bool(
        (isinstance(run_config, Mapping) and (run_config.get("strict_ablation_telemetry") is True))
        or exp_ingest == "surround4"
        or (has_obs_keys and (not explicit_tel_off or has_nondefault_obs))
    )
    return strict_tel, exp_ingest


def detect_ingest_parity_violation(
    record: Mapping[str, Any],
    *,
    run_config: Mapping[str, Any] | None = None,
    arm_signature: Mapping[str, Any] | None = None,
) -> str | None:
    """统一检测单集记录的整集视角一致性违规。"""
    top_err = str(record.get("error") or "")
    if top_err.startswith("ingest_parity_violation:"):
        return top_err
    for sub in record.get("subtasks") or ():
        if isinstance(sub, Mapping):
            sub_term = str(sub.get("termination_reason") or "")
            if sub_term.startswith("ingest_parity_violation:"):
                return sub_term
    strict_tel, exp_ingest = record_requires_strict_ingest_parity(
        record,
        run_config=run_config,
        arm_signature=arm_signature,
    )
    if strict_tel:
        ok_p, p_reason = validate_ingest_parity_record(record, ingest_views=exp_ingest)
        if not ok_p:
            return f"ingest_parity_violation:{p_reason}"
    return None


__all__ = [
    "INGEST_VIEW_MODES",
    "MAP_FEED_MODES",
    "SURROUND_MODES",
    "SURROUND_VIEW_SPECS",
    "SurroundViewSpec",
    "VIEW_BY_NAME",
    "backproject_pixel_3d",
    "build_compact_map_digest",
    "compute_body_4dir_clearance",
    "detect_ingest_parity_violation",
    "normalize_ingest_views",
    "normalize_map_feed_mode",
    "record_requires_strict_ingest_parity",
    "normalize_surround_mode",
    "render_map_attachments",
    "render_surround_images",
    "resolve_pixel_in_view",
    "update_surround_occupancy",
    "validate_ingest_parity_record",
]
