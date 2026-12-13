"""基于统一稀疏体素地图切片的 DynaNav 实时 DeepSeek 具身导航闭环。"""

from __future__ import annotations

from collections import deque
import json
import math
from pathlib import Path
import time
from typing import Any, Callable, Sequence

import numpy as np

from embodied_navigation.agent.adapters.dynanav_adapter import (
    DYNANAV_AGENT_SYSTEM_PROMPT,
    DynaNavAdapter,
    PublishedRunMap,
)
from embodied_navigation.agent.runtime import (
    DynamicOccupancy,
    ImageAttachment,
    OpenCodeToolChatClient,
    resolve_agent_thinking,
)
from embodied_navigation.common.geometry import wrap_angle
from embodied_navigation.common.llm_config import LlmClientConfig
from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.planning.exploration.long_range_navigator import (
    connected_clear_floor_candidates,
)
from embodied_navigation.planning.exploration import waypoint_mailbox
from embodied_navigation.planning.map_view import PlannerMapView, snapshot_from_dict
from embodied_navigation.planning.pct.measured_tomogram import MeasuredPctPlanner
from embodied_navigation.planning.scan_handoff import MapSliceCursor

_DIR_NAMES = (
    "back",
    "back_right",
    "right",
    "front_right",
    "ahead",
    "front_left",
    "left",
    "back_left",
)

DYNANAV_DEEPSEEK_SYSTEM_PROMPT = (
    DYNANAV_AGENT_SYSTEM_PROMPT
    + "\n"
    "5. Candidate list (`candidates`: `F1..F*`) is already pre-verified against the unified 3D "
    "VerifiedMapCore occupancy map (`terrain` is `flat`, `stairs_up`, or `stairs_down`; `dz_m` "
    "shows elevation delta; `novelty_m` shows 3D distance from visited trajectory).\n"
    "6. Maintain continuous, low-pause rolling navigation: ALWAYS pass `preempt: true` in "
    "`navigate_to(target_id=\"F...\", preempt=true)` when `status == \"approaching_goal_preempt_ready\"` "
    "or when chaining legs so the quadruped never stops needlessly between corridor/stair segments.\n"
    "7. Only pause for obstacle/pedestrian avoidance or active localization calibration. Do NOT waste "
    "turns calling `query_world` when `candidates` is already provided; keep `scan_surroundings` to "
    "small turns (<= 45 deg) only if candidates are empty or you need junction inspection.\n"
    "8. For multi-floor tasks, prioritize `terrain=\"stairs_up\"` or `stairs_down` candidates when "
    "climbing/descending, then cruise long-step high-`novelty_m` corridor candidates. Call `finish_task` "
    "only after visually confirming both the requested height transition and exploration objective."
)


def _extract_pose_xy_yaw(obs: dict[str, Any] | None) -> tuple[list[float] | None, float]:
    """从邮箱观测字典提取估计系位姿坐标与航向角。"""
    if not isinstance(obs, dict):
        return None, 0.0
    pos = obs.get("aligned_position_xyz_m")
    if pos is None and isinstance(obs.get("pose"), dict):
        pos = obs["pose"].get("position_xyz_m")
    yaw = obs.get("aligned_yaw_rad")
    if yaw is None and isinstance(obs.get("pose"), dict):
        yaw = obs["pose"].get("yaw_rad")
    if not isinstance(pos, (list, tuple)) or len(pos) < 3:
        return None, 0.0
    xyz = [float(pos[0]), float(pos[1]), float(pos[2])]
    if not all(math.isfinite(v) for v in xyz):
        return None, 0.0
    yv = float(yaw) if yaw is not None and math.isfinite(float(yaw)) else 0.0
    return xyz, yv


def _connected_3d_walkable_cells(
    planner: MeasuredPctPlanner,
    pos: Sequence[float],
    body_support_offset_m: float,
    *,
    seed_radius_m: float = 1.6,
    max_step_dz_m: float = 0.25,
) -> np.ndarray:
    """从 MeasuredPctPlanner 三维多层代价格网按邻格高差连续性提取真实连通可达三维支撑点。"""
    if planner.cost is None or planner.height is None:
        return np.empty((0, 3), dtype=np.float64)
    walk = planner.cost == 0.0
    layers, height, width = walk.shape
    res = float(planner.resolution)
    ox, oy = float(planner.origin[0]), float(planner.origin[1])
    z0 = float(planner.z_origin)
    floor_z = float(pos[2]) - float(body_support_offset_m)
    rc_col = int(math.floor((float(pos[0]) - ox) / res))
    rc_row = int(math.floor((float(pos[1]) - oy) / res))

    visited: set[tuple[int, int, int]] = set()
    queue: deque[tuple[int, int, int]] = deque()
    for rad_m, tol_z in ((seed_radius_m, 0.45), (max(seed_radius_m, 2.2), 0.75)):
        r_rad = int(math.ceil(rad_m / res))
        for dr in range(-r_rad, r_rad + 1):
            rr = rc_row + dr
            if not (0 <= rr < height):
                continue
            for dc in range(-r_rad, r_rad + 1):
                cc = rc_col + dc
                if not (0 <= cc < width):
                    continue
                for ll in range(layers):
                    if walk[ll, rr, cc] and abs((z0 + float(planner.height[ll, rr, cc])) - floor_z) <= tol_z:
                        state = (ll, rr, cc)
                        if state not in visited:
                            visited.add(state)
                            queue.append(state)
        if visited:
            break
    if not visited:
        return np.empty((0, 3), dtype=np.float64)

    while queue:
        ll, rr, cc = queue.popleft()
        zc = z0 + float(planner.height[ll, rr, cc])
        for dr in (-1, 0, 1):
            nr = rr + dr
            if not (0 <= nr < height):
                continue
            for dc in (-1, 0, 1):
                if dr == 0 and dc == 0:
                    continue
                nc = cc + dc
                if not (0 <= nc < width):
                    continue
                for nl in range(layers):
                    if not walk[nl, nr, nc]:
                        continue
                    nxt = (nl, nr, nc)
                    if nxt in visited:
                        continue
                    if abs((z0 + float(planner.height[nl, nr, nc])) - zc) <= max_step_dz_m:
                        visited.add(nxt)
                        queue.append(nxt)

    pts = [
        (
            ox + (c + 0.5) * res,
            oy + (r + 0.5) * res,
            z0 + float(planner.height[l, r, c]) + float(body_support_offset_m),
        )
        for l, r, c in visited
    ]
    return np.asarray(pts, dtype=np.float64)


class UnifiedMapCandidateProvider:
    """从统一三维 VerifiedMapCore 切片为 DeepSeek 实时提炼含楼梯高度切换与新颖度评分的可达候选点。"""

    def __init__(
        self,
        mailbox: str | Path,
        *,
        body_support_offset_m: float = 0.3148910446837544,
        start_blind_radius_m: float = 1.5,
        min_step_m: float = 2.2,
        max_step_m: float = 10.0,
        clearance_m: float = 0.45,
        max_candidates: int = 8,
    ) -> None:
        self.mailbox = Path(mailbox)
        self.body_support_offset_m = float(body_support_offset_m)
        self.start_blind_radius_m = float(start_blind_radius_m)
        self.min_step_m = float(min_step_m)
        self.max_step_m = float(max_step_m)
        self.clearance_m = float(clearance_m)
        self.max_candidates = max(1, int(max_candidates))
        self._slice_cursor = MapSliceCursor(self.mailbox)
        self._slice_view = PlannerMapView()
        self._slice_key = None
        self._slice_payload = None
        self._slice_current = None
        self._visited_xyz: list[tuple[float, float, float]] = []
        self._blacklist_xyz: list[tuple[float, float, float]] = []
        self._last_pose_xyz: tuple[float, float, float] | None = None
        self.est_travel_m: float = 0.0
        self.min_z_seen: float | None = None
        self.max_z_seen: float | None = None
        self.last_map_source: str = "uninitialized"

    def record_failure(self, goal_xyz: Sequence[float]) -> None:
        """将底层规划失败的目标纳入短期三维黑名单，避免重复派发无效点。"""
        if len(goal_xyz) < 3:
            return
        pt = (float(goal_xyz[0]), float(goal_xyz[1]), float(goal_xyz[2]))
        if not self._blacklist_xyz or all(
            math.hypot(pt[0] - bx, pt[1] - by) > 0.6 or abs(pt[2] - bz) > 0.4
            for bx, by, bz in self._blacklist_xyz
        ):
            self._blacklist_xyz.append(pt)

    def _is_blacklisted(self, cx: float, cy: float, cz: float) -> bool:
        return any(
            math.hypot(cx - bx, cy - by) < 1.6 and abs(cz - bz) < 0.8
            for bx, by, bz in self._blacklist_xyz
        )

    def update_pose(self, robot_xyz: Sequence[float]) -> None:
        """累计三维/平面行程与高度跨度，并记录已访问三维轨迹点以计算探索新颖度。"""
        rx, ry, rz = float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])
        self.min_z_seen = rz if self.min_z_seen is None else min(self.min_z_seen, rz)
        self.max_z_seen = rz if self.max_z_seen is None else max(self.max_z_seen, rz)
        if self._last_pose_xyz is not None:
            step = math.dist((rx, ry, rz), self._last_pose_xyz)
            if 0.0 < step < 25.0:
                self.est_travel_m += step
        self._last_pose_xyz = (rx, ry, rz)
        if not self._visited_xyz or math.dist((rx, ry, rz), self._visited_xyz[-1]) >= 0.5:
            self._visited_xyz.append((rx, ry, rz))

    def latest_slice(self):
        """安全读取最新统一地图切片视图。"""
        try:
            key, payload = self._slice_cursor.read()
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            return None
        if not key or not payload:
            return None
        if self._slice_current is None or key != self._slice_key or payload is not self._slice_payload:
            try:
                self._slice_current = self._slice_view.update(snapshot_from_dict(payload))
                self._slice_key = key
                self._slice_payload = payload
            except (OSError, ValueError, TypeError, KeyError, AttributeError):
                return None
        return self._slice_current

    def _slice_points(self, planner_slice, robot_xyz: Sequence[float]) -> np.ndarray:
        pts = planner_slice.voxels.occupied_points(robot_xyz, radius_m=18.0)
        if len(pts) > 0:
            return pts
        col_pts = [
            (float(node.xyz[0]), float(node.xyz[1]), float(node.xyz[2]))
            for col in getattr(planner_slice, "columns", {}).values()
            for node in col
            if getattr(node, "traversable", False)
        ]
        if not col_pts:
            return np.empty((0, 3), dtype=np.float64)
        return np.asarray(col_pts, dtype=np.float64)

    def _local_clear(
        self, local_pts: np.ndarray, cx: float, cy: float, z_support: float, terrain: str
    ) -> bool:
        r_clear = 0.24 if terrain != "flat" else 0.32
        body = local_pts[
            (np.abs(local_pts[:, 0] - cx) <= r_clear)
            & (np.abs(local_pts[:, 1] - cy) <= r_clear)
            & (local_pts[:, 2] >= z_support + 0.18)
            & (local_pts[:, 2] <= z_support + 0.85)
        ]
        if len(body) == 0:
            return True
        return bool(np.min((body[:, 0] - cx) ** 2 + (body[:, 1] - cy) ** 2) > (r_clear * r_clear))

    def __call__(self, obs: dict[str, Any] | None) -> list[dict[str, Any]]:
        pos, yaw_rad = _extract_pose_xy_yaw(obs)
        if pos is None:
            return []
        self.update_pose(pos)
        if isinstance(obs, dict):
            last_fail = (obs.get("waypoints") or {}).get("last_failure")
            if isinstance(last_fail, dict) and isinstance(last_fail.get("goal_xyz_m"), (list, tuple)):
                self.record_failure(last_fail["goal_xyz_m"])

        planner_slice = self.latest_slice()
        if planner_slice is None:
            return []

        local_pts = self._slice_points(planner_slice, pos)
        if len(local_pts) == 0:
            return []
        self.last_map_source = "verified_map_core"

        rx, ry, rz = pos
        planner = MeasuredPctPlanner(
            local_pts,
            body_support_offset_m=self.body_support_offset_m,
            start_blind_radius_m=self.start_blind_radius_m,
        )
        arr = _connected_3d_walkable_cells(planner, pos, self.body_support_offset_m)
        if len(arr) == 0:
            roi_r = max(self.max_step_m + 4.0, 18.0)
            flat_cands, _ = connected_clear_floor_candidates(
                local_pts,
                pos,
                self.body_support_offset_m,
                self.start_blind_radius_m,
                self.clearance_m,
                roi_r,
                cell_m=0.22,
            )
            if len(flat_cands) > 0:
                arr = np.column_stack(
                    [flat_cands[:, 0], flat_cands[:, 1], flat_cands[:, 2] + self.body_support_offset_m]
                )
        if len(arr) == 0:
            return []

        dists = np.hypot(arr[:, 0] - rx, arr[:, 1] - ry)
        slope_ok = np.abs(arr[:, 2] - rz) <= np.minimum(2.4, 0.75 * dists + 0.35)
        dz_raw = arr[:, 2] - rz
        is_stair_raw = np.abs(dz_raw) >= 0.30
        min_dist_arr = np.where(is_stair_raw, min(self.min_step_m, 1.0), self.min_step_m)
        band = arr[(dists >= min_dist_arr) & (dists <= self.max_step_m) & slope_ok]
        if len(band) == 0:
            band = arr[(dists >= 1.0) & (dists <= self.max_step_m) & slope_ok]
        if len(band) == 0:
            return []

        # 保留全部楼梯上下候选，并对过大平面网格做等距降采样后再按 8 扇区与三维新颖度排序。
        dz_all = band[:, 2] - rz
        stair_mask = np.abs(dz_all) >= 0.30
        stair_rows = band[stair_mask]
        flat_rows = band[~stair_mask]
        if len(flat_rows) > 450:
            flat_rows = flat_rows[:: max(1, len(flat_rows) // 450)]
        sampled = np.vstack([stair_rows, flat_rows]) if len(stair_rows) else flat_rows

        visited = (
            np.asarray(self._visited_xyz, dtype=np.float64)
            if self._visited_xyz
            else np.empty((0, 3))
        )
        bins: dict[int, list[tuple[Any, ...]]] = {}
        stair_entries: list[tuple[Any, ...]] = []
        for pt in sampled:
            cx, cy, cand_z = float(pt[0]), float(pt[1]), float(pt[2])
            if self._is_blacklisted(cx, cy, cand_z):
                continue
            dx, dy, dz_m = cx - rx, cy - ry, cand_z - rz
            dist_m = math.hypot(dx, dy)
            terrain = "stairs_up" if dz_m >= 0.30 else ("stairs_down" if dz_m <= -0.30 else "flat")
            rel_rad = wrap_angle(math.atan2(dy, dx) - yaw_rad)
            bearing_deg = math.degrees(rel_rad)
            bin_idx = int(((bearing_deg + 180.0 + 22.5) % 360.0) // 45.0) % 8
            if len(visited) > 0:
                d_vis = np.sqrt(
                    (visited[:, 0] - cx) ** 2
                    + (visited[:, 1] - cy) ** 2
                    + (2.0 * (visited[:, 2] - cand_z)) ** 2
                )
                nov = float(d_vis.min())
            else:
                nov = math.hypot(dist_m, 2.0 * dz_m)
            stair_bonus = 1.6 if terrain != "flat" else 0.0
            forward_weight = 1.20 if terrain != "flat" else 0.40
            score = nov + 0.25 * min(dist_m, 8.0) + forward_weight * max(0.0, math.cos(rel_rad)) + stair_bonus
            entry = (score, cx, cy, cand_z, dz_m, terrain, dist_m, bearing_deg, nov, bin_idx)
            if terrain != "flat":
                stair_entries.append(entry)
            bins.setdefault(bin_idx, []).append(entry)

        shortlist: list[tuple[Any, ...]] = []
        stair_entries.sort(key=lambda item: -item[0])
        for entry in stair_entries:
            _, cx, cy, cand_z, *_ = entry
            if any(math.hypot(cx - s[1], cy - s[2]) < 1.0 and abs(cand_z - s[3]) < 0.35 for s in shortlist):
                continue
            shortlist.append(entry)
            if len(shortlist) >= 4:
                break
        for _, entries in bins.items():
            entries.sort(key=lambda item: -item[0])
            added = 0
            for entry in entries:
                _, cx, cy, cand_z, *_ = entry
                if any(math.hypot(cx - s[1], cy - s[2]) < 1.4 and abs(cand_z - s[3]) < 0.4 for s in shortlist):
                    continue
                shortlist.append(entry)
                added += 1
                if added >= 2:
                    break
        shortlist.sort(key=lambda item: (0 if item[5] != "flat" else 1, -item[0]))

        out: list[dict[str, Any]] = []
        for _, cx, cy, cand_z, dz_m, terrain, dist_m, bearing_deg, nov, bin_idx in shortlist[:36]:
            if any(
                math.hypot(cx - r["goal_xyz_m"][0], cy - r["goal_xyz_m"][1]) < 1.2
                and abs(cand_z - r["goal_xyz_m"][2]) < 0.4
                for r in out
            ):
                continue
            z_support = cand_z - self.body_support_offset_m
            if not self._local_clear(local_pts, cx, cy, z_support, terrain):
                continue
            res = planner.plan(pos, [cx, cy, cand_z])
            if not res.get("found"):
                continue
            out.append(
                {
                    "id": f"F{len(out) + 1}",
                    "goal_xyz_m": [round(cx, 3), round(cy, 3), round(cand_z, 3)],
                    "dist_m": round(dist_m, 2),
                    "dz_m": round(dz_m, 2),
                    "terrain": terrain,
                    "rel_bearing_deg": round(bearing_deg, 1),
                    "direction": _DIR_NAMES[bin_idx],
                    "novelty_m": round(nov, 2),
                    "map_source": "verified_map_core",
                }
            )
            if len(out) >= self.max_candidates:
                break
        return out


def dynamic_occupancies_from_slice(
    planner_slice,
    obs: dict[str, Any] | None = None,
) -> list[DynamicOccupancy]:
    """将统一地图切片中的动态轨迹转换为仲裁器可消费的 ``DynamicOccupancy`` 列表。"""
    if planner_slice is None:
        return []
    tracks = getattr(planner_slice, "dynamic_tracks", ()) or ()
    if not tracks:
        return []
    anchors = getattr(planner_slice, "anchors", {}) or {}
    robot_pos, _ = _extract_pose_xy_yaw(obs)
    frame_id = str(getattr(planner_slice, "frame_id", None) or "map")
    items: list[DynamicOccupancy] = []
    for track in tracks:
        state = getattr(track, "state", "")
        if state == "evicted":
            continue
        track_id = str(getattr(track, "instance_id", "") or getattr(track, "track_id", "")).strip()
        if not track_id:
            continue
        box = getattr(track, "local_box", None)
        if not box or len(box) != 2:
            continue
        mid_local = np.array(
            [(float(box[0][d]) + float(box[1][d])) * 0.5 for d in range(3)],
            dtype=np.float64,
        )
        anchor = anchors.get(getattr(track, "anchor_id", ""))
        if anchor is not None:
            mat = np.asarray(anchor, dtype=np.float64).reshape(4, 4)
            pos_w = mat[:3, :3] @ mid_local + mat[:3, 3]
        else:
            pos_w = mid_local
        vel_raw = getattr(track, "velocity_W", (0.0, 0.0, 0.0)) or (0.0, 0.0, 0.0)
        measured_ns = int(getattr(track, "measured_ns", 0) or 0)
        valid_until_ns = getattr(track, "valid_until_ns", None)
        min_d = (
            math.hypot(float(pos_w[0]) - robot_pos[0], float(pos_w[1]) - robot_pos[1])
            if robot_pos is not None
            else None
        )
        items.append(
            DynamicOccupancy(
                track_id=track_id,
                frame_id=frame_id,
                state_time_s=measured_ns / 1e9,
                last_measured_time_s=measured_ns / 1e9,
                position_xyz_m=(float(pos_w[0]), float(pos_w[1]), float(pos_w[2])),
                velocity_xyz_mps=(float(vel_raw[0]), float(vel_raw[1]), float(vel_raw[2])),
                valid_until_s=(None if valid_until_ns is None else int(valid_until_ns) / 1e9),
                source="lidar_measured",
                occupancy="occupied",
                min_distance_m=min_d,
                blocking_corridor=bool(min_d is not None and min_d <= 3.0),
            )
        )
    return items


def _resolve_capture_and_root(run_dir: str | Path) -> tuple[Path, Path]:
    raw = Path(run_dir).resolve()
    if (raw / "interactive").is_dir() or raw.name == "capture":
        return raw, raw.parent
    return raw / "capture", raw


def _session_id_for_run(run_root: Path, default: str = "session_0") -> str:
    manifest = run_root / "verified_map" / "manifest.json"
    if not manifest.is_file():
        return default
    try:
        data = json.loads(manifest.read_text(encoding="utf-8"))
        return str(data["identity"]["session_id"])
    except (OSError, ValueError, KeyError, TypeError):
        return default


def _wait_for_ready(
    mailbox: Path,
    *,
    require_unified_map: bool,
    timeout_s: float,
    poll_fn: Callable[[float], None] = time.sleep,
) -> dict[str, Any]:
    deadline = time.monotonic() + max(0.5, float(timeout_s))
    obs_path = mailbox / "observation.json"
    slice_path = mailbox / "planner_map_slice.json"
    while time.monotonic() <= deadline:
        obs = waypoint_mailbox.read_json(obs_path)
        if isinstance(obs, dict) and _extract_pose_xy_yaw(obs)[0] is not None:
            if not require_unified_map or slice_path.is_file():
                return obs
        poll_fn(0.25)
    raise TimeoutError(f"timed out waiting for DynaNav mailbox readiness in {mailbox}")


def run_dynanav_deepseek_navigation(
    *,
    run_dir: str | Path,
    task: str,
    provider: str = "deepseek_official",
    model: str = "deepseek-flash",
    thinking_mode: str = "disabled",
    max_turns: int = 24,
    preempt_lead_m: float = 2.0,
    pose_source: str = "backend_corrected",
    body_support_offset_m: float = 0.3148910446837544,
    ready_timeout_s: float = 90.0,
    require_unified_map: bool = True,
    chat_client: Any = None,
) -> dict[str, Any]:
    """在运行中的 DynaNav/Isaac 场景上执行 DeepSeek 多轮视觉与连续不停顿三维统一地图闭环导航。"""
    t0 = time.monotonic()
    capture_dir, run_root = _resolve_capture_and_root(run_dir)
    mailbox = capture_dir / "interactive"
    initial_obs = _wait_for_ready(
        mailbox,
        require_unified_map=require_unified_map,
        timeout_s=ready_timeout_s,
    )

    extra_body, timeout_s, max_tokens = resolve_agent_thinking(
        model, thinking_mode, base_timeout_s=45.0, base_max_tokens=2048
    )
    if chat_client is None:
        primary_cfg = LlmClientConfig(
            provider=provider,
            model=model,
            timeout_s=timeout_s,
            max_tokens=max_tokens,
            temperature=0.1,
            supports_vision=True,
            extra_body=extra_body,
        )
        fallbacks: list[LlmClientConfig] = []
        if provider == "deepseek_official":
            try:
                op_cfg = LlmClientConfig(
                    provider="opencode",
                    model="deepseek-v4.1-flash",
                    timeout_s=timeout_s,
                    max_tokens=max_tokens,
                    temperature=0.1,
                    supports_vision=True,
                    extra_body=extra_body,
                )
                if op_cfg.api_key:
                    fallbacks.append(op_cfg)
            except ValueError:
                pass
        chat_client = OpenCodeToolChatClient(primary_cfg, fallback_configs=tuple(fallbacks))

    candidate_provider = UnifiedMapCandidateProvider(
        mailbox, body_support_offset_m=body_support_offset_m
    )
    map_source = (
        PublishedRunMap(run_root, _session_id_for_run(run_root))
        if (run_root / "verified_map").is_dir()
        else None
    )
    backend_status = run_root / "backend_status.json"
    adapter = DynaNavAdapter(
        run_dir=capture_dir,
        pose_source=pose_source,
        body_support_offset_m=body_support_offset_m,
        preempt_lead_m=preempt_lead_m,
        backend_status_path=(backend_status if backend_status.is_file() else None),
        map_source=map_source,
        candidates_provider=candidate_provider,
        dynamic_occupancy_provider=lambda obs: dynamic_occupancies_from_slice(
            candidate_provider.latest_slice(), obs
        ),
        step_timeout_s=75.0,
        ttl_s=75.0,
        stall_timeout_s=25.0,
    )

    try:
        init_pos, init_yaw = _extract_pose_xy_yaw(initial_obs)
        init_cands = candidate_provider(initial_obs)
        sim_frame = waypoint_mailbox.latest_sim_frame(capture_dir)
        init_images: tuple[ImageAttachment, ...] = ()
        if isinstance(sim_frame, dict) and isinstance(sim_frame.get("latest"), str):
            img_path = Path(sim_frame["latest"]).resolve()
            if img_path.is_file() and img_path.is_relative_to(capture_dir.resolve()):
                init_images = (ImageAttachment(img_path, "front RGB"),)
        init_obs_text = (
            f"Navigation started at pose={init_pos}, yaw_rad={init_yaw:.3f}. "
            f"Unified map source={candidate_provider.last_map_source}. "
            f"Initial 3D candidates={json.dumps(init_cands, ensure_ascii=False)}. "
            "Inspect the attached front RGB image and issue `navigate_to` immediately."
        )
        runtime, _ = adapter.build_runtime(
            chat_client=chat_client,
            initial_task_prompt=f"Embodied 3D exploration task: {task}",
            system_prompt=DYNANAV_DEEPSEEK_SYSTEM_PROMPT,
            active_target_getter=lambda: str(task),
            allowed_image_roots=[capture_dir],
            max_consecutive_zero_motion_turns=24,
        )
        res = runtime.run_task(
            task_label=str(task),
            initial_observation_text=init_obs_text,
            initial_images=init_images,
            max_turns=max_turns,
        )
    finally:
        adapter.close()

    trace_path = run_root / "deepseek_agent_trace.jsonl"
    with trace_path.open("w", encoding="utf-8") as fh:
        for row in res.traces:
            fh.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    final_obs = adapter.read_observation()
    final_pos, final_yaw = _extract_pose_xy_yaw(final_obs)
    if final_pos is not None:
        candidate_provider.update_pose(final_pos)
    z_span = (
        round(float(candidate_provider.max_z_seen - candidate_provider.min_z_seen), 3)
        if candidate_provider.min_z_seen is not None and candidate_provider.max_z_seen is not None
        else 0.0
    )
    summary = {
        "ok": bool(res.completed or candidate_provider.est_travel_m > 1.0),
        "completed": bool(res.completed),
        "termination_reason": res.termination_reason,
        "finish_metadata": res.finish_metadata,
        "turns_used": int(res.turns_used),
        "tool_calls_count": int(res.tool_calls_count),
        "est_travel_m": round(float(candidate_provider.est_travel_m), 3),
        "z_span_m": z_span,
        "preempt_lead_m": float(preempt_lead_m),
        "map_source": candidate_provider.last_map_source,
        "final_pose_xyz_m": final_pos,
        "final_yaw_rad": final_yaw,
        "elapsed_s": round(time.monotonic() - t0, 2),
        "provider": provider,
        "model": model,
        "thinking_mode": thinking_mode,
        "context_metrics": res.context_metrics,
        "runtime_metrics": res.runtime_metrics,
        "trace_file": str(trace_path),
    }
    atomic_write_json(run_root / "deepseek_agent_summary.json", summary)
    return summary
