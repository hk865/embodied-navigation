"""360 度环视视图渲染、紧凑地图摘要馈送以及 PixelGoal 3D 深度反投影模块。

纯 CPU 模块，仅消费机器人位姿与 RGB-D 传感器观测（绝不读取真值语义传感器或未来仿真状态）。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import time
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np

from embodied_navigation.agent.runtime import ImageAttachment, StrictIngestParityError
from embodied_navigation.agent.tools.observation_frames import ObservationFrameStore
from embodied_navigation.common.geometry import quaternion_matrix, wrap_angle
from embodied_navigation.localization_mapping.semantic_mapping.core import validate_rigid_pose

SURROUND_MODES: tuple[str, ...] = ("none", "separate4", "mosaic2x2")
INGEST_VIEW_MODES: tuple[str, ...] = ("front", "surround4")
MEMORY_BACKENDS: tuple[str, ...] = ("legacy", "tree_graph")
MAP_FEED_MODES: tuple[str, ...] = ("global_only", "local_and_global", "compact_panel")
APPROACH_PROFILES: tuple[str, ...] = ("standard", "strict_viewpoint", "stretch_viewpoint")


@dataclass(frozen=True)
class SurroundViewSpec:
    """机器人机身上单个水平相机槽位的标定元数据。"""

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
    """校验并归一化环视观测模式。"""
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


def normalize_memory_backend(backend: str | None) -> str:
    """校验并归一化记忆检索后端模式（``legacy`` 或 ``tree_graph``）。"""
    norm = str(backend or "legacy").strip().lower()
    if norm not in MEMORY_BACKENDS:
        raise ValueError(f"Unsupported memory_backend {backend!r}; expected one of {MEMORY_BACKENDS}")
    return norm


def resolve_ingest_and_surround_modes(
    ingest_views: str | None = "front",
    surround_mode: str | None = None,
    *,
    strict_match: bool = False,
) -> tuple[str, str]:
    """统一解析入库视角与主观测环视模式，确保代理主观测与特征入库同口径一致。"""
    ing = normalize_ingest_views(ingest_views)
    if surround_mode is None or not str(surround_mode).strip():
        return ing, ("separate4" if ing == "surround4" else "none")
    sur = normalize_surround_mode(surround_mode)
    if ing == "surround4" and sur == "none":
        raise ValueError(
            "ingest_views='surround4' requires surround RGB-D sensors (surround_mode != 'none')"
        )
    if strict_match and ing == "front" and sur != "none":
        raise ValueError(
            "strict_match requires surround_mode='none' when ingest_views='front' "
            "so agent observation matches feature ingestion"
        )
    return ing, sur


def normalize_map_feed_mode(mode: str | None) -> str:
    """校验并归一化全局/局部地图图像馈送模式。"""
    norm = str(mode or "global_only").strip().lower()
    if norm not in MAP_FEED_MODES:
        raise ValueError(f"Unsupported map_feed_mode {mode!r}; expected one of {MAP_FEED_MODES}")
    return norm


def normalize_approach_profile(profile: str | None) -> str:
    """校验并归一化末端逼近与停止门控配置文件。"""
    norm = str(profile or "standard").strip().lower()
    if norm not in APPROACH_PROFILES:
        raise ValueError(
            f"Unsupported approach_profile {profile!r}; expected one of {APPROACH_PROFILES}"
        )
    return norm


def update_surround_occupancy(daemon: Any, obs: Mapping[str, Any] | None) -> int:
    """在不修改 daemon 状态的前提下，将侧视/后视深度帧融合进 ``daemon.occ_grid``。"""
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
    """渲染可供点击查询的 RGB 视图内容，并完整保留各源相机的标定参数。"""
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
        # 仅同一采集批次的原始 RGB 图像才具备已注册像素查询资格。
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
    """旧版基于量程截断的射线障碍物命中距离（未知区域视为透明）。"""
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
    """沿机器人相对水平方位角采样可通行占据栅格净空距离。"""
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
    """为 Agent 构建紧凑、省 token 的全局+局部空间摘要。"""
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
    """渲染全局 2.5D 平面图和/或以机器人为中心的 2D 局部深度图附件。"""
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
    """将用户/VLM 给出的像素坐标（含 ``mosaic2x2`` 拼图）解析为 ``(view, u, v)``。"""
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
    """选择深度连续的连通分量，并在中心像素缺失时利用双侧邻域支撑插值。"""
    valid = np.isfinite(patch) & (patch >= min_range) & (patch <= max_range)
    cy, cx = center
    ys, xs = np.nonzero(valid)
    if ys.size == 0:
        return None
    center_valid = valid[cy, cx]
    nearest = np.argmin((ys-cy)**2 + (xs-cx)**2)
    seed = (cy, cx) if center_valid else (ys[nearest], xs[nearest])
    # 局部邻接判定允许连续斜坡表面跨越超过单边深度容差的范围，
    # 同时避免把遮挡边界误吸纳进来。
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
        # 仅当中心点两侧轴向均有近邻有效支撑时，才对内部空洞进行插值。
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
    """将已标定 RGB-D 视图中的单个像素 ``(u, v)`` 反投影至 Z-up 世界坐标系。"""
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
    # 旧版仅含偏航角的调用方沿用历史标定；Habitat 相机在像素中心采样，
    # 其主点位于中心像素交界处。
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
        # Habitat 光学坐标系为右/上/后（right/up/back）。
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
        # 剔除一维秩退化结构（如栏杆、轮廓边缘）以及粗糙表面。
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


def _is_pre_ingest_all_skipped_episode(
    record: Mapping[str, Any],
    *,
    record_format: str = "auto",
) -> bool:
    """判定单集是否所有子任务均在首次传感器摄入前因无真值或起点不可达合法跳过，并严校真零步、零行驶与合法终态。"""
    if record_format not in ("auto", "runner_summary", "persisted_receipt"):
        raise ValueError(f"Unsupported record_format {record_format!r}")
    if str(record.get("error") or "").strip():
        return False
    eff_format = (
        ("persisted_receipt" if ("run_config" in record or "executor_mode" in record) else "runner_summary")
        if record_format == "auto"
        else record_format
    )
    raw_rec_st = record.get("status")
    norm_rec_st = raw_rec_st.strip().lower() if isinstance(raw_rec_st, str) else None
    if eff_format == "persisted_receipt":
        # 落盘官方回执必须显式具备规范化小写 status=="ok" 及全套顶层零计数/零行驶字段，禁止借删字段伪装成原始 runner 摘要
        if norm_rec_st != "ok":
            return False
    else:
        if "status" in record:
            if norm_rec_st != "ok":
                return False
        elif not any(k in record for k in ("runtime", "session_id", "dual_radius_summary")):
            return False
    if "termination_reason" in record and record["termination_reason"] is not None:
        top_term = record["termination_reason"]
        if not isinstance(top_term, str) or top_term.strip() not in ("", "unreachable_from_start", "missing_gt"):
            return False
    subtasks = record.get("subtasks")
    if not isinstance(subtasks, (list, tuple)) or len(subtasks) == 0:
        return False
    if eff_format == "persisted_receipt" or "subtasks_count" in record:
        if "subtasks_count" not in record:
            return False
        sc_top = record["subtasks_count"]
        if isinstance(sc_top, bool) or not isinstance(sc_top, int) or int(sc_top) != len(subtasks):
            return False
    for int_top in ("total_steps", "total_primitives", "false_stops"):
        req_int = eff_format == "persisted_receipt" and int_top in ("total_primitives", "false_stops")
        if req_int or int_top in record:
            if int_top not in record:
                return False
            tv = record[int_top]
            if isinstance(tv, bool) or not isinstance(tv, int) or int(tv) != 0:
                return False
    for num_top in ("total_traveled_m", "sr", "first_stop_sr", "osr", "spl"):
        req_num = eff_format == "persisted_receipt"
        if req_num or num_top in record:
            if num_top not in record:
                return False
            nv = record[num_top]
            try:
                if isinstance(nv, bool) or not isinstance(nv, (int, float)) or float(nv) != 0.0:
                    return False
            except OverflowError:
                return False
    for sub in subtasks:
        if not isinstance(sub, Mapping):
            return False
        reason = sub.get("skipped_reason")
        if not isinstance(reason, str) or reason.strip() not in ("unreachable_from_start", "missing_gt"):
            return False
        reason_norm = reason.strip()
        if "valid_gt" not in sub or not isinstance(sub["valid_gt"], bool):
            return False
        if reason_norm == "missing_gt" and sub["valid_gt"] is not False:
            return False
        if reason_norm == "unreachable_from_start" and sub["valid_gt"] is not True:
            return False
        if "stop_called" not in sub or sub["stop_called"] is not False:
            return False
        if "first_stop_attempted" not in sub or sub["first_stop_attempted"] is not False:
            return False
        if "first_stop_status" not in sub or sub["first_stop_status"] != "not_attempted":
            return False
        if "termination_reason" in sub and sub["termination_reason"] is not None:
            term = sub["termination_reason"]
            if not isinstance(term, str) or term.strip() not in ("", reason_norm):
                return False
        if "steps_used" not in sub:
            return False
        steps = sub["steps_used"]
        if isinstance(steps, bool) or not isinstance(steps, int) or steps != 0:
            return False
        if "traveled_m" not in sub:
            return False
        trav = sub["traveled_m"]
        try:
            if isinstance(trav, bool) or not isinstance(trav, (int, float)) or float(trav) != 0.0:
                return False
        except OverflowError:
            return False
        for metric_k in ("sr", "first_stop_sr", "osr", "spl"):
            if metric_k in sub:
                mv = sub[metric_k]
                try:
                    if isinstance(mv, bool) or not isinstance(mv, (int, float)) or float(mv) != 0.0:
                        return False
                except OverflowError:
                    return False
    return True


def validate_ingest_parity_record(
    record: Mapping[str, Any],
    *,
    ingest_views: str,
    record_format: str = "auto",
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
    if not observed and _is_pre_ingest_all_skipped_episode(record, record_format=record_format):
        return True, "ok_pre_ingest_all_skipped"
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
    elif isinstance(record.get("ingest_views"), str) and str(record["ingest_views"]).strip():
        exp_ingest = normalize_ingest_views(str(record["ingest_views"]))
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
    record_format: str = "auto",
) -> str | None:
    """统一检测单集记录的整集视角一致性违规（覆盖顶层 error、任一子任务终止原因与严格遥测）。"""
    top_err = str(record.get("error") or "")
    if top_err.startswith("ingest_parity_violation:"):
        return top_err
    parity_err_field = str(record.get("ingest_parity_error") or "")
    if parity_err_field.startswith("ingest_parity_violation:"):
        return parity_err_field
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
        ok_p, p_reason = validate_ingest_parity_record(
            record,
            ingest_views=exp_ingest,
            record_format=record_format,
        )
        if not ok_p:
            return f"ingest_parity_violation:{p_reason}"
    return None


def validate_camera_intrinsics_matrix(K: Any) -> np.ndarray:
    """校验 3×3 针孔相机内参矩阵 ``K``（有限数值、正焦距且归一化末行 ``[0, 0, 1]``）。"""
    k_arr = np.asarray(K, dtype=np.float64)
    if (
        k_arr.shape != (3, 3)
        or not np.all(np.isfinite(k_arr))
        or float(k_arr[0, 0]) <= 0.0
        or float(k_arr[1, 1]) <= 0.0
        or abs(float(k_arr[2, 2]) - 1.0) > 1e-6
        or abs(float(k_arr[1, 0])) > 1e-6
        or abs(float(k_arr[2, 0])) > 1e-6
        or abs(float(k_arr[2, 1])) > 1e-6
    ):
        raise ValueError("invalid camera intrinsics K")
    return k_arr


def is_valid_real_depth_array(raw_depth: Any) -> bool:
    """校验深度数组为受支持的实数数值数组（仅允许 int/uint/float，拒绝 bool/timedelta64/datetime64/字符串/复数/对象）且为 2D 或单通道 3D。"""
    if not isinstance(raw_depth, np.ndarray):
        return False
    if raw_depth.dtype.kind not in ("i", "u", "f"):
        return False
    if raw_depth.ndim == 2:
        return raw_depth.shape[0] > 0 and raw_depth.shape[1] > 0
    return (
        raw_depth.ndim == 3
        and raw_depth.shape[0] > 0
        and raw_depth.shape[1] > 0
        and raw_depth.shape[2] == 1
    )


def measure_detection_foreground_surface(
    depth_m: np.ndarray | None,
    det: Any,
    *,
    hfov_deg: float = 90.0,
    min_range_m: float = 0.20,
    max_range_m: float = 10.0,
    percentile: float = 20.0,
    K: np.ndarray | Sequence[Sequence[float]] | None = None,
    T_body_cam_optical: np.ndarray | Sequence[Sequence[float]] | None = None,
    T_world_body: np.ndarray | Sequence[Sequence[float]] | None = None,
    origin_world_xy: Sequence[float] | None = None,
    origin_yaw_rad: float | None = None,
) -> tuple[float | None, float | None]:
    """测量检测前景相对当前机器人基座的水平距离（米）与当前实时方位角（度）。"""
    if depth_m is not None and not is_valid_real_depth_array(depth_m):
        return None, None
    if depth_m is not None and isinstance(depth_m, np.ndarray) and depth_m.ndim >= 2 and depth_m.size > 0:
        arr = depth_m[:, :, 0] if depth_m.ndim == 3 else depth_m
        h, w = int(arr.shape[0]), int(arr.shape[1])
        mask = getattr(det, "mask", None)
        roi_mask: np.ndarray | None = None
        if isinstance(mask, np.ndarray):
            mask_2d = mask[:, :, 0] if (mask.ndim == 3 and mask.shape[2] == 1) else mask
            if mask_2d.ndim == 2 and mask_2d.shape == (h, w):
                roi_mask = mask_2d.astype(bool)
            else:
                # 若分割掩码已存在但与当前深度图尺寸不一致，直接拒绝测量，禁止回退旧检测框
                return None, None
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
                ys_kept = ys[keep].astype(np.float64, copy=False)
                if K is not None:
                    K_arr = validate_camera_intrinsics_matrix(K)
                    fx = float(K_arr[0, 0])
                    fy = float(K_arr[1, 1])
                    cx = float(K_arr[0, 2])
                    cy = float(K_arr[1, 2])
                else:
                    fx = (0.5 * w) / math.tan(math.radians(float(hfov_deg)) * 0.5)
                    fy = fx
                    cx = 0.5 * w
                    cy = 0.5 * h
                pts_opt = np.column_stack((
                    (xs_kept - cx) * d_kept / fx,
                    (ys_kept - cy) * d_kept / fy,
                    d_kept,
                ))
                if T_body_cam_optical is not None:
                    T_bc = validate_rigid_pose(T_body_cam_optical)
                    pts_body = pts_opt @ T_bc[:3, :3].T + T_bc[:3, 3]
                else:
                    pts_body = np.column_stack((pts_opt[:, 2], -pts_opt[:, 0], -pts_opt[:, 1]))
                if T_world_body is not None and origin_world_xy is not None:
                    T_wb = validate_rigid_pose(T_world_body)
                    pts_world = pts_body @ T_wb[:3, :3].T + T_wb[:3, 3]
                    dx_w = pts_world[:, 0] - float(origin_world_xy[0])
                    dy_w = pts_world[:, 1] - float(origin_world_xy[1])
                    horiz = np.hypot(dx_w, dy_w)
                    bearing_out: float | None = None
                    if origin_yaw_rad is not None:
                        med_dx = float(np.median(dx_w))
                        med_dy = float(np.median(dy_w))
                        if math.hypot(med_dx, med_dy) > 1e-6:
                            bearing_out = round(
                                math.degrees(wrap_angle(math.atan2(med_dy, med_dx) - float(origin_yaw_rad))),
                                2,
                            )
                else:
                    horiz = np.hypot(pts_body[:, 0], pts_body[:, 1])
                    med_bx = float(np.median(pts_body[:, 0]))
                    med_by = float(np.median(pts_body[:, 1]))
                    bearing_out = (
                        round(math.degrees(math.atan2(med_by, med_bx)), 2)
                        if math.hypot(med_bx, med_by) > 1e-6
                        else None
                    )
                dist_out = round(float(np.percentile(horiz, float(percentile))), 3)
                if not math.isfinite(dist_out):
                    return None, None
                return dist_out, bearing_out

    if T_world_body is not None and origin_world_xy is not None:
        return None, None
    if depth_m is not None and isinstance(depth_m, np.ndarray) and depth_m.ndim >= 2 and depth_m.size > 0:
        return None, None

    for attr in ("surface_distance_m", "planar_depth_m"):
        val = getattr(det, attr, None)
        if val is not None:
            try:
                fval = float(val)
                if math.isfinite(fval) and float(min_range_m) <= fval <= float(max_range_m):
                    bearing = getattr(det, "bearing_deg", None)
                    if attr == "planar_depth_m":
                        if bearing is None or not abs(float(bearing)) < 90.0:
                            continue
                        fval /= math.cos(math.radians(float(bearing)))
                    b_val = float(bearing) if bearing is not None and math.isfinite(float(bearing)) else None
                    return round(fval, 3), b_val
            except (TypeError, ValueError):
                pass
    return None, None


def measure_detection_foreground_depth_m(
    depth_m: np.ndarray | None,
    det: Any,
    *,
    hfov_deg: float = 90.0,
    min_range_m: float = 0.20,
    max_range_m: float = 10.0,
    percentile: float = 20.0,
    K: np.ndarray | Sequence[Sequence[float]] | None = None,
    T_body_cam_optical: np.ndarray | Sequence[Sequence[float]] | None = None,
    T_world_body: np.ndarray | Sequence[Sequence[float]] | None = None,
    origin_world_xy: Sequence[float] | None = None,
) -> float | None:
    """从掩码或内缩边框内的深度图中测量相对当前机器人基座的水平前景表面距离（米）。"""
    dist_m, _ = measure_detection_foreground_surface(
        depth_m,
        det,
        hfov_deg=hfov_deg,
        min_range_m=min_range_m,
        max_range_m=max_range_m,
        percentile=percentile,
        K=K,
        T_body_cam_optical=T_body_cam_optical,
        T_world_body=T_world_body,
        origin_world_xy=origin_world_xy,
    )
    return dist_m


def measure_box_foreground_body_xyz(
    depth_m: np.ndarray | None,
    box_xyxy: Sequence[float],
    *,
    K: np.ndarray | Sequence[Sequence[float]],
    T_body_cam_optical: np.ndarray | Sequence[Sequence[float]],
    min_range_m: float = 0.20,
    max_range_m: float = 10.0,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float] | None:
    """在冻结深度图与标定外参下反投影二维检测框内的前景点云，返回机体系 ``(center, extent, horiz_dist)``。"""
    if not is_valid_real_depth_array(depth_m):
        return None
    if len(box_xyxy) < 4:
        return None
    arr = depth_m[:, :, 0] if depth_m.ndim == 3 else depth_m
    h, w = int(arr.shape[0]), int(arr.shape[1])
    x0, y0, x1, y1 = [float(v) for v in box_xyxy[:4]]
    bw, bh = max(0.0, x1 - x0), max(0.0, y1 - y0)
    ex0 = max(0, int(math.floor(x0 + 0.2 * bw)))
    ex1 = min(w, int(math.ceil(x1 - 0.2 * bw)))
    ey0 = max(0, int(math.floor(y0 + 0.2 * bh)))
    ey1 = min(h, int(math.ceil(y1 - 0.2 * bh)))
    if ex1 <= ex0:
        ex0, ex1 = max(0, int(math.floor(x0))), min(w, int(math.ceil(x1)))
    if ey1 <= ey0:
        ey0, ey1 = max(0, int(math.floor(y0))), min(h, int(math.ceil(y1)))
    if ex1 <= ex0 or ey1 <= ey0:
        return None
    patch = arr[ey0:ey1, ex0:ex1].astype(np.float64, copy=False)
    valid = np.isfinite(patch) & (patch >= float(min_range_m)) & (patch <= float(max_range_m))
    vals = patch[valid]
    if vals.size < 4:
        return None
    d_med = float(np.percentile(vals, 25))
    inliers = valid & (np.abs(patch - d_med) <= max(0.35, 0.2 * d_med))
    ys, xs = np.nonzero(inliers)
    if ys.size < 4:
        return None
    K_arr = np.asarray(K, dtype=np.float64)
    fx, fy, cx, cy = float(K_arr[0, 0]), float(K_arr[1, 1]), float(K_arr[0, 2]), float(K_arr[1, 2])
    T_bc = np.asarray(T_body_cam_optical, dtype=np.float64)
    d_in = patch[ys, xs]
    pts_opt = np.column_stack((
        (xs.astype(np.float64) + ex0 - cx) * d_in / fx,
        (ys.astype(np.float64) + ey0 - cy) * d_in / fy,
        d_in,
    ))
    pts_body = pts_opt @ T_bc[:3, :3].T + T_bc[:3, 3]
    ctr = np.median(pts_body, axis=0)
    dx = max(0.1, min(3.0, float(np.percentile(pts_body[:, 0], 90) - np.percentile(pts_body[:, 0], 10))))
    dy = max(0.1, min(3.0, float(np.percentile(pts_body[:, 1], 90) - np.percentile(pts_body[:, 1], 10))))
    dz = max(0.1, min(2.5, float(np.percentile(pts_body[:, 2], 90) - np.percentile(pts_body[:, 2], 10))))
    horiz = float(np.percentile(np.hypot(pts_body[:, 0], pts_body[:, 1]), 20))
    return (
        (float(ctr[0]), float(ctr[1]), float(ctr[2])),
        (round(dx, 2), round(dy, 2), round(dz, 2)),
        round(horiz, 3),
    )


def backproject_bearing_depth_to_body_xyz(
    depth_m: np.ndarray | None,
    bearing_deg: float,
    *,
    hfov_deg: float = 90.0,
    min_range_m: float = 0.25,
    max_range_m: float = 10.0,
    band_half_deg: float = 6.0,
    K: np.ndarray | Sequence[Sequence[float]] | None = None,
    T_body_cam_optical: np.ndarray | Sequence[Sequence[float]] | None = None,
    T_anchor_body: np.ndarray | Sequence[Sequence[float]] | None = None,
) -> tuple[tuple[float, float, float], tuple[float, float, float], float, tuple[float, float, float]] | None:
    """按完整相机内参 ``K`` 与光学外参 ``T_body_cam_optical`` 反投影方位角采样条带。

    若提供 ``T_anchor_body``（当前机体相对锚定关键帧的位姿），则将中心与内点云统一旋转平移到锚点坐标系计算
    ``local_extent_xyz``，并返回 ``(anchor_xyz, anchor_extent_xyz, depth, live_body_xyz)``。
    """
    if depth_m is None or not isinstance(depth_m, np.ndarray) or depth_m.ndim < 2 or depth_m.size == 0:
        return None
    arr = depth_m[:, :, 0] if depth_m.ndim == 3 else depth_m
    h, w = int(arr.shape[0]), int(arr.shape[1])
    if K is not None:
        K_arr = np.asarray(K, dtype=np.float64)
        fx = float(K_arr[0, 0])
        fy = float(K_arr[1, 1])
        cx = float(K_arr[0, 2])
        cy = float(K_arr[1, 2])
        half_fov = math.degrees(math.atan2(0.5 * w, max(1e-6, fx)))
    else:
        half_fov = 0.5 * float(hfov_deg)
        fx = (0.5 * w) / math.tan(math.radians(half_fov))
        fy = fx
        cx = 0.5 * w
        cy = 0.5 * h

    b_deg = float(bearing_deg)
    if abs(b_deg) > half_fov + 1e-6:
        return None
    b_lo = math.radians(max(-half_fov + 0.5, b_deg - band_half_deg))
    b_hi = math.radians(min(half_fov - 0.5, b_deg + band_half_deg))
    col_a = int(round(cx - fx * math.tan(b_hi)))
    col_b = int(round(cx - fx * math.tan(b_lo)))
    c0 = max(0, min(w - 1, min(col_a, col_b)))
    c1 = max(c0 + 1, min(w, max(col_a, col_b) + 1))
    r0 = int(0.25 * h)
    r1 = max(r0 + 1, int(0.75 * h))
    patch = arr[r0:r1, c0:c1].astype(np.float64, copy=False)
    valid_mask = np.isfinite(patch) & (patch >= float(min_range_m)) & (patch <= float(max_range_m))
    valid_vals = patch[valid_mask]
    if valid_vals.size == 0:
        return None
    d_med = float(np.percentile(valid_vals, 25))
    near_mask = valid_mask & (np.abs(patch - d_med) <= max(0.35, 0.2 * d_med))
    ys, xs = np.nonzero(near_mask)

    u_target = float(cx - fx * math.tan(math.radians(b_deg)))
    v_target = float(np.median(ys) + r0) if ys.size > 0 else float(cy)
    p_opt = np.array([(u_target - cx) * d_med / fx, (v_target - cy) * d_med / fy, d_med], dtype=np.float64)
    if T_body_cam_optical is not None:
        T_bc = np.asarray(T_body_cam_optical, dtype=np.float64)
        R_bc = T_bc[:3, :3]
        t_bc = T_bc[:3, 3]
        p_body = R_bc @ p_opt + t_bc
    else:
        R_bc = np.array([[0.0, 0.0, 1.0], [-1.0, 0.0, 0.0], [0.0, -1.0, 0.0]], dtype=np.float64)
        t_bc = np.zeros(3, dtype=np.float64)
        p_body = R_bc @ p_opt

    if T_anchor_body is not None:
        T_ab = np.asarray(T_anchor_body, dtype=np.float64)
        p_anchor = T_ab[:3, :3] @ p_body + T_ab[:3, 3]
    else:
        T_ab = None
        p_anchor = p_body

    if ys.size < 4:
        ext_xyz = (0.2, 0.2, 0.2)
    else:
        d_in = patch[ys, xs]
        pts_opt = np.column_stack((
            (xs.astype(np.float64) + c0 - cx) * d_in / fx,
            (ys.astype(np.float64) + r0 - cy) * d_in / fy,
            d_in,
        ))
        pts_frame = pts_opt @ R_bc.T + t_bc
        if T_ab is not None:
            pts_frame = pts_frame @ T_ab[:3, :3].T + T_ab[:3, 3]
        dx = max(0.1, min(3.0, float(np.percentile(pts_frame[:, 0], 90) - np.percentile(pts_frame[:, 0], 10))))
        dy = max(0.1, min(3.0, float(np.percentile(pts_frame[:, 1], 90) - np.percentile(pts_frame[:, 1], 10))))
        dz = max(0.1, min(2.5, float(np.percentile(pts_frame[:, 2], 90) - np.percentile(pts_frame[:, 2], 10))))
        ext_xyz = (round(dx, 2), round(dy, 2), round(dz, 2))
    return (
        (float(p_anchor[0]), float(p_anchor[1]), float(p_anchor[2])),
        ext_xyz,
        round(d_med, 3),
        (float(p_body[0]), float(p_body[1]), float(p_body[2])),
    )


__all__ = [
    "APPROACH_PROFILES",
    "INGEST_VIEW_MODES",
    "MAP_FEED_MODES",
    "MEMORY_BACKENDS",
    "SURROUND_MODES",
    "SURROUND_VIEW_SPECS",
    "StrictIngestParityError",
    "SurroundViewSpec",
    "VIEW_BY_NAME",
    "backproject_bearing_depth_to_body_xyz",
    "backproject_pixel_3d",
    "build_compact_map_digest",
    "compute_bearing_clearance_m",
    "compute_body_4dir_clearance",
    "detect_ingest_parity_violation",
    "measure_box_foreground_body_xyz",
    "measure_detection_foreground_depth_m",
    "measure_detection_foreground_surface",
    "normalize_approach_profile",
    "normalize_ingest_views",
    "normalize_map_feed_mode",
    "normalize_memory_backend",
    "normalize_surround_mode",
    "record_requires_strict_ingest_parity",
    "render_map_attachments",
    "render_surround_images",
    "resolve_ingest_and_surround_modes",
    "resolve_pixel_in_view",
    "update_surround_occupancy",
    "validate_ingest_parity_record",
]
