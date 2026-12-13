"""基于统一稀疏体素地图切片的 DynaNav 实时 DeepSeek 具身导航闭环。"""

from __future__ import annotations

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
    "5. Candidate list (`candidates`: `F1..F*`) is already pre-verified against the unified "
    "VerifiedMapCore occupancy map for 8-connected clear floor and PCT reachability.\n"
    "6. Prefer `navigate_to(target_id=\"F...\")` toward high `novelty_m` (unexplored corridor) "
    "candidates roughly 3.5-9.0 m ahead or along open passages rather than revisiting explored spots.\n"
    "7. Always inspect attached `front RGB` images together with `candidates` to judge hallways, "
    "junctions, furniture, and goal targets; use `scan_surroundings` if candidates are empty or you "
    "need a wider view. Call `finish_task` only after accomplishing the user goal."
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


class UnifiedMapCandidateProvider:
    """从统一 VerifiedMapCore 切片为 DeepSeek 实时提炼带方向与新颖度评分的可达前沿候选点。"""

    def __init__(
        self,
        mailbox: str | Path,
        *,
        body_support_offset_m: float = 0.3148910446837544,
        start_blind_radius_m: float = 1.5,
        min_step_m: float = 2.5,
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
        self._visited_xy: list[tuple[float, float]] = []
        self._last_pose_xy: tuple[float, float] | None = None
        self.est_travel_m: float = 0.0
        self.last_map_source: str = "uninitialized"

    def update_pose(self, robot_xyz: Sequence[float]) -> None:
        """累计估计行程并在位移超过 0.5 m 时记录已访问轨迹点以计算探索新颖度。"""
        rx, ry = float(robot_xyz[0]), float(robot_xyz[1])
        if self._last_pose_xy is not None:
            step = math.hypot(rx - self._last_pose_xy[0], ry - self._last_pose_xy[1])
            if 0.0 < step < 25.0:
                self.est_travel_m += step
        self._last_pose_xy = (rx, ry)
        if not self._visited_xy or math.hypot(rx - self._visited_xy[-1][0], ry - self._visited_xy[-1][1]) >= 0.5:
            self._visited_xy.append((rx, ry))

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

    def __call__(self, obs: dict[str, Any] | None) -> list[dict[str, Any]]:
        pos, yaw_rad = _extract_pose_xy_yaw(obs)
        if pos is None:
            return []
        self.update_pose(pos)
        planner_slice = self.latest_slice()
        if planner_slice is None:
            return []

        local_pts = self._slice_points(planner_slice, pos)
        if len(local_pts) == 0:
            return []
        self.last_map_source = "verified_map_core"

        rx, ry, rz = pos
        roi_r = max(self.max_step_m + 4.0, 18.0)
        cands, _ = connected_clear_floor_candidates(
            local_pts,
            pos,
            self.body_support_offset_m,
            self.start_blind_radius_m,
            self.clearance_m,
            roi_r,
            cell_m=0.22,
        )
        if len(cands) == 0 and self.clearance_m > 0.25:
            cands, _ = connected_clear_floor_candidates(
                local_pts,
                pos,
                self.body_support_offset_m,
                self.start_blind_radius_m,
                0.25,
                roi_r,
                cell_m=0.22,
            )
        if len(cands) == 0:
            return []

        dists = np.hypot(cands[:, 0] - rx, cands[:, 1] - ry)
        band = cands[(dists >= self.min_step_m) & (dists <= self.max_step_m)]
        if len(band) == 0:
            band = cands[(dists >= 1.2) & (dists <= self.max_step_m)]
        if len(band) == 0:
            return []

        # 按每 45 度扇区挑选高新颖度且步距合理的代表点，再经实测 PCT 复验可达性。
        visited = np.asarray(self._visited_xy, dtype=np.float64) if self._visited_xy else np.empty((0, 2))
        bins: dict[int, list[tuple[float, float, float, float, float]]] = {}
        for pt in band:
            cx, cy = float(pt[0]), float(pt[1])
            dx, dy = cx - rx, cy - ry
            dist_m = math.hypot(dx, dy)
            rel_rad = wrap_angle(math.atan2(dy, dx) - yaw_rad)
            bearing_deg = math.degrees(rel_rad)
            bin_idx = int(((bearing_deg + 180.0 + 22.5) % 360.0) // 45.0) % 8
            if len(visited) > 0:
                nov = float(np.hypot(visited[:, 0] - cx, visited[:, 1] - cy).min())
            else:
                nov = dist_m
            score = nov + 0.25 * min(dist_m, 8.0) + 0.40 * max(0.0, math.cos(rel_rad))
            bins.setdefault(bin_idx, []).append((score, cx, cy, dist_m, bearing_deg, nov))

        shortlist: list[tuple[float, float, float, float, float, int]] = []
        for bin_idx, entries in bins.items():
            entries.sort(key=lambda item: -item[0])
            chosen_in_bin: list[tuple[float, float]] = []
            for score, cx, cy, dist_m, bearing_deg, nov in entries:
                if any(math.hypot(cx - sx, cy - sy) < 1.5 for sx, sy in chosen_in_bin):
                    continue
                chosen_in_bin.append((cx, cy))
                shortlist.append((score, cx, cy, dist_m, bearing_deg, nov, bin_idx))
                if len(chosen_in_bin) >= 2:
                    break
        shortlist.sort(key=lambda item: -item[0])

        planner = MeasuredPctPlanner(
            local_pts,
            body_support_offset_m=self.body_support_offset_m,
            start_blind_radius_m=self.start_blind_radius_m,
        )
        out: list[dict[str, Any]] = []
        for _, cx, cy, dist_m, bearing_deg, nov, bin_idx in shortlist[:16]:
            if any(math.hypot(cx - r["goal_xyz_m"][0], cy - r["goal_xyz_m"][1]) < 1.5 for r in out):
                continue
            res = planner.plan(pos, [cx, cy, rz])
            if not res.get("found"):
                continue
            out.append(
                {
                    "id": f"F{len(out) + 1}",
                    "goal_xyz_m": [round(cx, 3), round(cy, 3), round(rz, 3)],
                    "dist_m": round(dist_m, 2),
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
    pose_source: str = "backend_corrected",
    body_support_offset_m: float = 0.3148910446837544,
    ready_timeout_s: float = 90.0,
    require_unified_map: bool = True,
    chat_client: Any = None,
) -> dict[str, Any]:
    """在运行中的 DynaNav/Isaac 场景上执行 DeepSeek 多轮视觉与统一地图闭环导航。"""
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
        backend_status_path=(backend_status if backend_status.is_file() else None),
        map_source=map_source,
        candidates_provider=candidate_provider,
        dynamic_occupancy_provider=lambda obs: dynamic_occupancies_from_slice(
            candidate_provider.latest_slice(), obs
        ),
        step_timeout_s=45.0,
        ttl_s=45.0,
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
            f"Initial frontier candidates={json.dumps(init_cands, ensure_ascii=False)}. "
            "Inspect the attached front RGB image (if present) and select your first action."
        )
        runtime, _ = adapter.build_runtime(
            chat_client=chat_client,
            initial_task_prompt=f"Embodied exploration task: {task}",
            system_prompt=DYNANAV_DEEPSEEK_SYSTEM_PROMPT,
            active_target_getter=lambda: str(task),
            allowed_image_roots=[capture_dir],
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
    summary = {
        "ok": bool(res.completed or candidate_provider.est_travel_m > 1.0),
        "completed": bool(res.completed),
        "termination_reason": res.termination_reason,
        "finish_metadata": res.finish_metadata,
        "turns_used": int(res.turns_used),
        "tool_calls_count": int(res.tool_calls_count),
        "est_travel_m": round(float(candidate_provider.est_travel_m), 3),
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
