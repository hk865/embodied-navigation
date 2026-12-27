"""Phase 5 真实 Isaac Sim Go2 办公闭环运行器：串联快选流水线、YIELD 预案、云端 VLM OCR 与慢脑找路。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import time
from typing import Any

import numpy as np
from PIL import Image

from embodied_navigation.agent.adapters.dynanav_streaming import (
    OpenCodeTaskPlanner,
    extract_observation_sim_time_s,
    ingest_s2_curation_and_intent,
    select_active_chart_and_candidates,
)
from embodied_navigation.agent.adapters.ego_bev_renderer import (
    EgoDynamicOverlay,
    LiveDynamicClusterTracker,
    StaticFloorGrid,
    clamp_direction_action_to_safe_goal,
    load_recent_measured_points,
    load_static_grid_for_floor,
    render_ego_bev_and_composite,
)
from embodied_navigation.agent.adapters.midterm_harness_bridge import MidtermHarnessBridge
from embodied_navigation.agent.adapters.patrol_recovery import execute_patrol_self_recovery
from embodied_navigation.agent.adapters.vlm_ocr import VlmSignageOcrBackend
from embodied_navigation.agent.contracts.fast_harness import (
    DEFAULT_TACTICAL_PLAYBOOKS,
    FastSelectorVerdict,
)
from embodied_navigation.agent.runtime.append_only_slow_session import AppendOnlySlowBrainSession
from embodied_navigation.agent.runtime.context_bundle import ThreeSegmentContextBuilder
from embodied_navigation.agent.runtime.fast_probe import LocalFastProbe
from embodied_navigation.agent.runtime.hedged_fast_dispatch import HedgedFastDispatcher
from embodied_navigation.agent.runtime.sentinel_transport import (
    AsyncDecisionRunner,
    FastSentinelClient,
)
from embodied_navigation.agent.tools.embodied_tools.four_d_curation import FourDCurationLedger
from embodied_navigation.common.llm_config import LlmClientConfig
from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.midterm_map.readout import read_midterm_snapshot
from embodied_navigation.localization_mapping.midterm_map.shadow_tracker import (
    ShadowEvidence,
    ShadowMidtermTracker,
    ShadowStepOutput,
    ShadowTrackLifecycle,
    ShadowTrackSnapshot,
)
from embodied_navigation.localization_mapping.midterm_map.store import MidtermMapStore
from embodied_navigation.localization_mapping.midterm_map.types import DegeneracyStatus
from embodied_navigation.localization_mapping.semantic_mapping import (
    HierarchicalMemoryStore,
    KeyframeSceneGraph,
)
from embodied_navigation.localization_mapping.semantic_mapping.anchor_contracts import (
    MemoryAnchorRecord,
)
from embodied_navigation.localization_mapping.semantic_mapping.anchor_index import AnchorIndex
from embodied_navigation.planning.exploration import waypoint_mailbox


def _extract_pose(obs: dict[str, Any] | None, pose_source: str) -> tuple[list[float], float] | None:
    """从 mailbox observation 中安全提取当前位姿 `(xyz, yaw_rad)`。"""
    if not isinstance(obs, dict):
        return None
    poses = obs.get("poses")
    entry = poses.get(pose_source) if isinstance(poses, dict) else None
    if not isinstance(entry, dict):
        entry = obs.get("pose") if isinstance(obs.get("pose"), dict) else None
    if not isinstance(entry, dict):
        return None
    xyz = entry.get("position_xyz_m") or entry.get("xyz")
    if not isinstance(xyz, (list, tuple)) or len(xyz) < 3:
        return None
    if not all(isinstance(v, (int, float)) and math.isfinite(float(v)) for v in xyz[:3]):
        return None
    yaw = entry.get("yaw_rad", 0.0)
    if not isinstance(yaw, (int, float)) or not math.isfinite(float(yaw)):
        yaw = 0.0
    return [float(xyz[0]), float(xyz[1]), float(xyz[2])], float(yaw)


def _resize_rgb_for_fast_selector(src_path: str | Path, dst_path: Path) -> Path | None:
    """将实拍 Front RGB 缩至 `384×216` JPEG 以保障云端 3 Hz 快选低带宽稳定复用。"""
    path = Path(src_path)
    if not path.is_file():
        return None
    try:
        dst_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(path) as img:
            img.convert("RGB").resize((384, 216)).save(dst_path, format="JPEG", quality=75)
        return dst_path
    except Exception:
        return None


_PREEMPT_PLAYBOOKS = ("HOLD_WAIT", "YIELD_LEFT", "YIELD_RIGHT", "STEP_BACK")


def _is_action_confirmed_success(res: Mapping[str, Any] | None) -> bool:
    """仅当邮箱回执显式返回 completed 且 success 为布尔 True 时确认成功。"""
    return (
        isinstance(res, Mapping)
        and str(res.get("status")) == "completed"
        and res.get("success") is True
    )
_DEFAULT_FAST_REDLINES = (
    "输入图像为双联图：[左: 前视 RGB (~85° 视野) | 右: 360° 自车居中 SLAM BEV 俯视图 (±5m，车头朝上，黑=静态墙，白=可通行空地，红圆/橙箭=动态物体与1.5s预测位移，绿色三角=自车)]。",
    "结合双联图与 Delta JSON 中的 robot_state（GOTO 或 IDLE_NO_GOAL）、sector_clearance_m（前/左/右/后静态墙距）和 track_deltas（含 bearing_deg/dist_m/closing/ttc_s）做 360° 避障决策：即使前视为空或处于 IDLE_NO_GOAL，只要任一方向（含侧后方）出现逼近动态目标(ttc_s<=3.0 或 dist_m<=2.2)，优先选择净空>=0.8m 的开阔方向避让（YIELD_LEFT/YIELD_RIGHT/STEP_BACK）或 HOLD_WAIT（risk>=2），严禁朝净空<0.5m 的墙面退让；四周无逼近目标时输出 CONT (risk=0)。",
)


def _angle_diff(target_rad: float, current_rad: float) -> float:
    """将偏航角误差归一化到 `[-pi, pi]`。"""
    diff = (float(target_rad) - float(current_rad) + math.pi) % (2.0 * math.pi) - math.pi
    return diff


def _backend_stat(status: dict[str, Any], key: str) -> float:
    """从 `backend_status.json` 安全读取浮点统计量。"""
    stats = status.get("stats") if isinstance(status.get("stats"), dict) else {}
    raw = stats.get(key, status.get(key))
    if isinstance(raw, (int, float)) and math.isfinite(float(raw)):
        return float(raw)
    return 0.0


def _empty_shadow_step(stamp_ns: int) -> ShadowStepOutput:
    """当实时 ROS 节点尚未回传逐束影子跟踪时构造空同戳帧。"""
    return ShadowMidtermTracker().update([], stamp_ns, 0)


def _build_shadow_step_from_overlays(
    overlays: Sequence[EgoDynamicOverlay],
    stamp_ns: int,
) -> ShadowStepOutput:
    """将轻量 360° 动态覆盖层包装为兼容 `MidtermHarnessBridge` 的 `ShadowStepOutput`。"""
    if not overlays:
        return _empty_shadow_step(stamp_ns)
    snaps: list[ShadowTrackSnapshot] = []
    for idx, ov in enumerate(overlays, start=1):
        digits = "".join(ch for ch in ov.track_id if ch.isdigit())
        tid = int(digits) if digits else idx
        speed = math.hypot(float(ov.vel_xyz_mps[0]), float(ov.vel_xyz_mps[1]))
        lifecycle = ShadowTrackLifecycle.MOVING if speed >= 0.10 else ShadowTrackLifecycle.SUSPECT
        ext = max(0.30, float(ov.radius_m) * 2.0)
        snaps.append(
            ShadowTrackSnapshot(
                track_id=tid,
                stamp_ns=stamp_ns,
                lifecycle=lifecycle,
                center=ov.xyz_m,
                velocity=ov.vel_xyz_mps,
                extent_xyz=(ext, ext, 1.70),
                ever_confirmed_moving=(speed >= 0.10),
                emits_delete_mask=False,
                evidence=ShadowEvidence(void_frames=1, motion_frames=(1 if speed >= 0.10 else 0)),
            )
        )
    return ShadowStepOutput(
        candidate_mask=np.zeros(0, dtype=bool),
        confirmed_delete_mask=np.zeros(0, dtype=bool),
        active_snapshots=tuple(snaps),
        dormant_count=0,
        exited_count=0,
        suppressed_rebirths=0,
        stamp_ns=stamp_ns,
    )


class Phase5EmbodiedLiveRunner:
    """挂载活跃 DynaNav 运行目录，闭环验证快选流水线、YIELD 预案、云端 VLM OCR 与慢脑找路。"""

    def __init__(
        self,
        run_dir: str | Path,
        *,
        task_instruction: str,
        planner: OpenCodeTaskPlanner,
        sentinel_config: LlmClientConfig | None = None,
        ocr_config: LlmClientConfig | None = None,
        ocr_backend: Any = None,
        target_label: str | None = None,
        pose_source: str = "backend_corrected",
        snapshot_fn: Callable[[str], dict[str, Any]] | None = None,
        sop_script: str | Path | None = None,
        stop_radius_m: float = 1.5,
        step_timeout_s: float = 90.0,
        fast_selector_hz: float = 3.0,
        run_yield_drill: bool = True,
        stop_on_exit: bool = True,
        control_receipt_timeout_s: float = 8.0,
        enable_fast_preemption: bool = False,
        preemption_cooldown_s: float = 6.0,
        preemption_min_hits: int = 1,
        two_floor_explore: bool = False,
        target_travel_m: float | None = None,
        floor1_target_travel_m: float = 38.0,
        opening_scan: bool = False,
        hedged_dispatcher: HedgedFastDispatcher | None = None,
        fast_action_schema: str = "legacy_playbooks",
    ) -> None:
        self.run_dir = Path(run_dir).resolve()
        self.capture_dir = self.run_dir / "capture"
        self.mailbox = waypoint_mailbox.mailbox_for(self.capture_dir)
        self.frames_dir = self.run_dir / "phase5_frames"
        self.task_instruction = str(task_instruction)
        self.target_label = target_label
        self.pose_source = pose_source
        self.planner = planner
        self.sentinel_config = sentinel_config
        self.stop_radius_m = float(stop_radius_m)
        self.step_timeout_s = float(step_timeout_s)
        self.fast_selector_hz = max(0.5, float(fast_selector_hz))
        self.run_yield_drill = bool(run_yield_drill)
        self.stop_on_exit = bool(stop_on_exit)
        self.control_receipt_timeout_s = float(control_receipt_timeout_s)
        self.enable_fast_preemption = bool(enable_fast_preemption)
        self.preemption_cooldown_s = max(0.0, float(preemption_cooldown_s))
        self.preemption_min_hits = max(1, int(preemption_min_hits))
        self.two_floor_explore = bool(two_floor_explore)
        self.target_travel_m = (float(target_travel_m) if target_travel_m is not None else None)
        self.floor1_target_travel_m = max(0.0, float(floor1_target_travel_m))
        self.opening_scan = bool(opening_scan)
        self._snapshot_fn = snapshot_fn
        self.sop_script = (
            Path(sop_script)
            if sop_script is not None
            else Path(".agents/skills/dynanav-explore/scripts/dynanav_sop.py")
        )
        self.allowed_roots = (self.run_dir,)
        if self.planner.allowed_image_roots is None:
            self.planner.allowed_image_roots = self.allowed_roots

        self.memory = HierarchicalMemoryStore(KeyframeSceneGraph(), default_stop_radius_m=self.stop_radius_m)
        self.anchor_index = AnchorIndex()
        self.midterm_store = MidtermMapStore()
        self.fast_probe = LocalFastProbe(robot_radius_m=0.30)
        self.bridge = MidtermHarnessBridge(
            store=self.memory,
            anchor_index=self.anchor_index,
            fast_probe=self.fast_probe,
        )
        self.context_builder = ThreeSegmentContextBuilder(
            delta_image_detail="auto",
            action_schema=fast_action_schema,
        )
        self.context_builder.allowed_image_roots = (self.frames_dir,)
        self.curation_ledger = FourDCurationLedger(
            recent_lidar_support_fn=self._check_recent_static_support
        )
        self.slow_session = AppendOnlySlowBrainSession()
        self.slow_session.update_intent_context(
            mission_mode="PATROL_WATCH" if self.two_floor_explore else "NAVIGATE",
            intent_brief=self.task_instruction[:200],
        )
        self.hedged_dispatcher = hedged_dispatcher
        self._prefix_images: list[Path] = []
        self._live_track_extractor = LiveDynamicClusterTracker()
        self.__latest_static_grid: StaticFloorGrid | None = None
        self._latest_static_grid_mono: float | None = None
        self._last_static_grid_sig: tuple[Any, ...] | None = None
        self._static_grid_history_mono: dict[tuple[Any, ...], float] = {}
        self._static_grid_invalid_sigs: set[tuple[Any, ...]] = set()
        self._last_obs_source_mono: float | None = None
        self._last_obs_sig: tuple[Any, ...] | None = None
        self._obs_file_mono_by_sig: dict[tuple[int, str], float] = {}
        self._latest_sector_clearance: dict[str, float | None] = {}
        self._latest_sector8_clearance: dict[str, float | None] = {}
        self._latest_action_feasibility: dict[str, dict[str, Any]] = {}
        self._latest_min_static_clearance_m: float | None = None
        self._latest_dynamic_tracks_body: list[dict[str, Any]] = []
        self._latest_fast_bundle_snapshot: tuple[list[dict[str, Any]], int, float] | None = None
        self._mode_start_mono = time.monotonic()
        self._last_mode_name = self.slow_session.export_intent_context().mission_mode
        self._scanned_yaw_bins: set[int] = set()
        self._scanned_yaw_deg = 0.0
        self._pending_s1_signals: list[dict[str, Any]] = []
        self._last_signal_wake_mono: dict[tuple[str, str], float] = {}
        self._s1_signal_cooldown_s = 2.5
        self._urgent_s1_wakeup = False
        self._active_chart_npz: str | Path | None = None
        self._current_robot_state: str = "IDLE_NO_GOAL"
        self._current_goal_xyz: list[float] | None = None
        self._recent_history: list[dict[str, Any]] = []
        self._signage_ocr_notes: list[dict[str, Any]] = []
        self._last_recall_result: dict[str, Any] | None = None
        self._last_recall_images: list[str] = []

        self.ocr_backend = ocr_backend
        if self.ocr_backend is None and ocr_config is not None:
            self.ocr_backend = VlmSignageOcrBackend(ocr_config, min_max_tokens=128)

        self._fast_client: FastSentinelClient | None = None
        self._fast_runner: AsyncDecisionRunner | None = None
        self._fast_verdicts: list[FastSelectorVerdict] = []
        self._fast_frame_seq = 0
        self._action_epoch = 1
        self._last_preempt_time = 0.0
        self._last_preempt_verdict_seq = -1
        self._consec_preempt_hits = 0
        self._last_turning_circle_safe = True
        self._consecutive_scans = 0
        self._last_fast_rgb_path: str | None = None
        self._preemption_events: list[dict[str, Any]] = []
        self._visited_xyz: list[tuple[float, float, float]] = []
        self._blacklist: dict[str, int] = {}
        self._dispatch_contacts: list[dict[str, Any]] = []
        self._scans_executed = 0
        self._last_scan_travel_m = 0.0
        self._stair_climb_summary: dict[str, Any] | None = None
        self._floor2_entry_xyz: list[float] | None = None
        self._floor2_fallback_idx = 0

    def _capture_snapshot(self, tag: str) -> dict[str, Any]:
        """调用外部或默认 `dynanav_sop.py snapshot` 获取实拍 Front RGB 与 2D 占据图。"""
        if self._snapshot_fn is not None:
            return self._snapshot_fn(tag)
        evidence_dir = self.run_dir / "agent_evidence"
        evidence_dir.mkdir(parents=True, exist_ok=True)
        cmd = [
            sys.executable, "-B", str(self.sop_script),
            "--repo", str(Path.cwd().resolve()),
            "--run-dir", str(self.run_dir),
            "--evidence-dir", str(evidence_dir),
            "snapshot", "--tag", tag,
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False, timeout=90)
        if proc.returncode != 0:
            return {"error": f"sop_exit_{proc.returncode}", "stderr": proc.stderr[-300:], "products": {}}
        try:
            return json.loads(proc.stdout)
        except ValueError:
            return {"error": "sop_invalid_json", "products": {}}

    def _read_backend_status(self) -> dict[str, Any]:
        """读取实时 SLAM 后端状态 JSON。"""
        status_path = self.run_dir / "backend_status.json"
        if not status_path.is_file():
            return {}
        try:
            raw = json.loads(status_path.read_text(encoding="utf-8"))
            return raw if isinstance(raw, dict) else {}
        except (OSError, ValueError):
            return {}

    @staticmethod
    def _pose_matrix(robot_xyz: Sequence[float], yaw_rad: float) -> np.ndarray:
        """由平面位姿 `(xyz, yaw)` 构造 4×4 刚体变换矩阵。"""
        mat = np.eye(4, dtype=np.float64)
        c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
        mat[0, 0], mat[0, 1] = c, -s
        mat[1, 0], mat[1, 1] = s, c
        mat[0, 3], mat[1, 3], mat[2, 3] = float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])
        return mat

    def _ingest_planner_observations(
        self,
        step: int,
        robot_xyz: Sequence[float],
        yaw_rad: float,
        rgb_path: str | Path | None,
        decision: Any,
        *,
        floor_id: str,
    ) -> None:
        """将慢脑输出的观察物体与关键帧写入 `HierarchicalMemoryStore`，填充 L0-L3 记忆。"""
        obs_objs = getattr(decision, "observed_objects", ()) or ()
        if not obs_objs:
            return
        kf_id = f"kf_p5_{step}"
        if kf_id not in self.memory.graph.keyframe_poses:
            self.memory.graph.add_keyframe(
                kf_id,
                self._pose_matrix(robot_xyz, yaw_rad),
                rgb_path=(str(rgb_path) if rgb_path else None),
            )
        for obj in list(obs_objs)[:6]:
            if not isinstance(obj, dict):
                continue
            label = str(obj.get("label") or "").strip()
            if not label:
                continue
            dist_raw = obj.get("dist_m", 2.0)
            bear_raw = obj.get("bearing_deg", 0.0)
            try:
                dist_m = max(0.3, min(12.0, float(dist_raw)))
                bearing_rad = math.radians(float(bear_raw))
            except (TypeError, ValueError):
                continue
            # add_or_fuse_object 接收关键帧局部坐标，内部会按 keyframe_poses 变换至世界系。
            local_xyz = (dist_m * math.cos(bearing_rad), dist_m * math.sin(bearing_rad), 0.0)
            # 仅当房间节点已注册时写入 room_id，避免 scene_graph 抛出 unknown room_id。
            resolved_room_id = floor_id if floor_id in self.memory.graph.rooms else None
            self.memory.add_or_fuse_object(
                label,
                kf_id,
                local_xyz,
                confidence=float(obj.get("confidence", 0.6) or 0.6),
                producer="opencode_vlm",
                room_id=resolved_room_id,
                description=str(obj.get("desc") or "")[:120],
                spatial_context=str(obj.get("on") or "")[:64],
            )

    def _execute_memory_recall(self, query: str) -> tuple[dict[str, Any], list[str]]:
        """执行真实 `query_memory`：检索 `AnchorIndex` 与已记忆物体并附带历史关键帧原图。"""
        q = str(query or "").strip()
        anchor_hits = self.anchor_index.query_anchors(text_query=q or None, top_k=5)
        q_low = q.lower()
        obj_hits: list[dict[str, Any]] = []
        kf_paths: list[str] = []
        meta_map = getattr(self.memory, "object_meta", None) or {}
        for obj in self.memory.graph.objects.values():
            meta = meta_map.get(obj.object_id)
            desc = str(getattr(meta, "description", "") or "")
            sctx = str(getattr(meta, "spatial_context", "") or "")
            text = f"{obj.label} {desc} {sctx}".lower()
            if not q_low or q_low in text or obj.label.lower() in q_low:
                obj_hits.append({
                    "id": obj.object_id,
                    "label": obj.label,
                    "xyz": [round(float(v), 2) for v in obj.world_center_xyz],
                    "desc": desc,
                    "room": obj.room_id,
                })
                kf_p = self.memory.graph.keyframe_rgb_paths.get(obj.anchor_keyframe_id)
                if kf_p and kf_p not in kf_paths and Path(kf_p).is_file():
                    kf_paths.append(kf_p)
        for h in anchor_hits:
            kf_p = self.memory.graph.keyframe_rgb_paths.get(h.anchor.best_keyframe_id)
            if kf_p and kf_p not in kf_paths and Path(kf_p).is_file():
                kf_paths.append(kf_p)
        recall = {
            "query": q,
            "anchors": [
                {"id": h.anchor.anchor_id, "kind": h.anchor.anchor_kind, "floor": h.anchor.floor_id, "text": h.anchor.ocr_text, "xyz": [round(v, 2) for v in h.anchor.world_center_xyz]}
                for h in anchor_hits[:5]
            ],
            "objects": obj_hits[:5],
        }
        return recall, kf_paths[:2]

    def _wait_for_pose(self, timeout_s: float = 15.0) -> tuple[dict[str, Any], list[float], float] | None:
        """刷新心跳并等待 mailbox 出现有效估计位姿。"""
        deadline = time.monotonic() + float(timeout_s)
        while time.monotonic() < deadline:
            waypoint_mailbox.write_heartbeat(self.mailbox)
            obs = waypoint_mailbox.read_observation(self.mailbox)
            pair = _extract_pose(obs, self.pose_source)
            if obs is not None and pair is not None:
                return obs, pair[0], pair[1]
            time.sleep(0.2)
        return None

    def _sync_action_epoch(self) -> None:
        """启动时对齐邮箱既有最高 `action_epoch`，避免续接会话时触发 `stale_action_epoch`。"""
        max_epoch = self._action_epoch
        obs = waypoint_mailbox.read_observation(self.mailbox)
        if isinstance(obs, dict):
            for key in ("active_action_epoch", "action_epoch"):
                val = obs.get(key)
                if isinstance(val, int) and not isinstance(val, bool):
                    max_epoch = max(max_epoch, val)
        receipts_path = self.mailbox / "receipts.jsonl"
        if receipts_path.is_file():
            try:
                for line in receipts_path.read_text(encoding="utf-8").splitlines()[-200:]:
                    if not line.strip():
                        continue
                    try:
                        rec = json.loads(line)
                    except ValueError:
                        continue
                    val = rec.get("action_epoch") if isinstance(rec, dict) else None
                    if isinstance(val, int) and not isinstance(val, bool):
                        max_epoch = max(max_epoch, val)
            except OSError:
                pass
        self._action_epoch = max_epoch + 1

    def _select_safe_preempt_playbook(self, requested_id: str) -> str:
        """结合 360° 四向静态净空与转向圈安全状态，阻止盲目朝墙面退让。"""
        effective = requested_id
        if effective in ("YIELD_LEFT", "YIELD_RIGHT") and not self._last_turning_circle_safe:
            effective = "HOLD_WAIT"
        sec = self._latest_sector_clearance
        if not sec:
            return effective

        def _is_clear(val: float | None, thresh: float) -> bool:
            return val is None or val >= thresh

        def _blocked(pb_id: str, thresh: float = 0.45) -> bool:
            if pb_id == "YIELD_LEFT":
                return (not _is_clear(sec.get("left"), thresh)) or (not _is_clear(sec.get("front"), thresh))
            if pb_id == "YIELD_RIGHT":
                return (not _is_clear(sec.get("right"), thresh)) or (not _is_clear(sec.get("front"), thresh))
            if pb_id == "STEP_BACK":
                return not _is_clear(sec.get("back"), thresh)
            return False

        if effective in ("YIELD_LEFT", "YIELD_RIGHT", "STEP_BACK") and _blocked(effective, 0.45):
            candidates = ("YIELD_LEFT", "YIELD_RIGHT", "STEP_BACK")
            if not self._last_turning_circle_safe:
                candidates = ("STEP_BACK",)
            for alt in candidates:
                if alt != effective and not _blocked(alt, 0.80):
                    return alt
            return "HOLD_WAIT"
        return effective

    @property
    def _latest_static_grid(self) -> StaticFloorGrid | None:
        """返回最近一次写入的 2D 静态占据栅格。"""
        return self.__latest_static_grid

    @_latest_static_grid.setter
    def _latest_static_grid(self, grid: StaticFloorGrid | None) -> None:
        """更新 2D 静态占据栅格并分离内容摘要与时间源以维护单调时间戳。"""
        self.__latest_static_grid = grid
        if grid is None:
            self._latest_static_grid_mono = None
            self._last_static_grid_sig = None
            return
        digest = hashlib.blake2b(
            np.ascontiguousarray(grid.ix).tobytes()
            + np.ascontiguousarray(grid.iy).tobytes()
            + np.ascontiguousarray(grid.code).tobytes(),
            digest_size=12,
        ).digest()
        content_sig = (
            round(float(grid.resolution_m), 6),
            round(float(grid.level_z_m), 4),
            int(grid.ix.size),
            digest,
        )
        mtime = getattr(grid, "mtime_wall_s", None)
        # 在查表前先把当前栅格上可能发生的外部老化同步进历史表，防止经由 None/未来值切换后重置年龄。
        hist_mono = self._static_grid_history_mono.get(content_sig)
        if content_sig == self._last_static_grid_sig and self._latest_static_grid_mono is not None:
            hist_mono = (
                self._latest_static_grid_mono
                if hist_mono is None
                else min(hist_mono, self._latest_static_grid_mono)
            )
            self._static_grid_history_mono[content_sig] = hist_mono
        if mtime is not None:
            now_wall = time.time()
            if (
                isinstance(mtime, bool)
                or not isinstance(mtime, (int, float))
                or not math.isfinite(float(mtime))
                or float(mtime) <= 0.0
                or float(mtime) > now_wall
            ):
                # 仅标记该内容摘要当前处于无效时间源状态，保留历史单调时间戳。
                self._static_grid_invalid_sigs.add(content_sig)
                self._latest_static_grid_mono = None
                self._last_static_grid_sig = content_sig
                return
            self._static_grid_invalid_sigs.discard(content_sig)
            derived_mono = time.monotonic() - (now_wall - float(mtime))
            eff_mono = derived_mono if hist_mono is None else min(hist_mono, derived_mono)
            if content_sig not in self._static_grid_history_mono and len(self._static_grid_history_mono) >= 64:
                self._static_grid_history_mono.pop(next(iter(self._static_grid_history_mono)))
            self._static_grid_history_mono[content_sig] = eff_mono
            self._latest_static_grid_mono = eff_mono
            self._last_static_grid_sig = content_sig
            return
        if content_sig in self._static_grid_invalid_sigs:
            self._latest_static_grid_mono = None
        elif hist_mono is not None:
            self._latest_static_grid_mono = hist_mono
        else:
            now_m = time.monotonic()
            if len(self._static_grid_history_mono) >= 64:
                self._static_grid_history_mono.pop(next(iter(self._static_grid_history_mono)))
            self._static_grid_history_mono[content_sig] = now_m
            self._latest_static_grid_mono = now_m
        self._last_static_grid_sig = content_sig

    def _resolve_observation_capture_mono(self, obs: dict[str, Any] | None) -> float | None:
        """从显式墙钟键或 observation.json mtime 推导源观测单调时间戳，拒绝未来值且不刷新旧年龄。"""
        if not isinstance(obs, dict):
            return None
        for key in ("updated_wall_s", "created_wall_s", "wall_time_s", "timestamp_wall_s"):
            if key in obs and obs[key] is not None:
                raw = obs[key]
                if isinstance(raw, bool) or not isinstance(raw, (int, float)):
                    return None
                val = float(raw)
                now_wall = time.time()
                if not math.isfinite(val) or val <= 0.0 or val > now_wall:
                    return None
                mono = time.monotonic() - (now_wall - val)
                self._last_obs_source_mono = mono
                self._last_obs_sig = None
                return mono
        obs_path = self.mailbox / "observation.json"
        try:
            st = obs_path.stat()
        except OSError:
            return None
        now_wall_ns = time.time_ns()
        if int(st.st_mtime_ns) <= 0 or int(st.st_mtime_ns) > now_wall_ns:
            return None
        sig = (int(st.st_mtime_ns), json.dumps(obs, sort_keys=True, separators=(",", ":")))
        # 按文件签名跨显式时间戳切换复用既有单调时间戳，避免回切旧文件时刷新年龄。
        cached_mono = self._obs_file_mono_by_sig.get(sig)
        if cached_mono is None:
            age_s = (now_wall_ns - int(st.st_mtime_ns)) / 1e9
            cached_mono = time.monotonic() - age_s
            if len(self._obs_file_mono_by_sig) >= 64:
                self._obs_file_mono_by_sig.pop(next(iter(self._obs_file_mono_by_sig)))
            self._obs_file_mono_by_sig[sig] = cached_mono
        self._last_obs_sig = sig
        self._last_obs_source_mono = cached_mono
        return cached_mono

    def _is_verdict_time_fresh(self, verdict: FastSelectorVerdict, *, max_age_s: float = 2.0) -> bool:
        """核验快选结论采样时间与源观测年龄（无条件拒绝 NaN/零/负值/未来值与过期帧）。"""
        now_m = time.monotonic()
        ts = float(verdict.capture_time_s)
        if not math.isfinite(ts) or ts <= 0.0 or ts > now_m:
            return False
        if (now_m - ts) > max_age_s:
            return False
        return self._last_obs_source_mono is None or (now_m - self._last_obs_source_mono) <= max_age_s

    def _check_recent_static_support(
        self,
        xyz_m: tuple[float, float, float],
        radius_m: float,
    ) -> dict[str, Any]:
        """依据最新 2D 静态占据栅格校验候选鬼影点周边静态支撑、已观测空地与新鲜度。"""
        grid = self._latest_static_grid
        grid_mono = self._latest_static_grid_mono
        if grid is None or grid_mono is None or abs(float(xyz_m[2]) - float(grid.level_z_m)) > 2.0:
            return {
                "checked": False,
                "recent_close_hits": 0,
                "is_strong_static_support": False,
                "observed_free_cells": 0,
                "grid_stale": True,
                "reason": "no_static_grid_or_floor_mismatch",
            }
        level_z = float(grid.level_z_m)
        grid_stale = (time.monotonic() - grid_mono) > 15.0
        res = float(grid.resolution_m)
        rad = max(0.0, float(radius_m))
        rad_sq = rad * rad + 1e-9

        def _count_within(mask: np.ndarray) -> int:
            if not np.any(mask):
                return 0
            wx = (grid.ix[mask].astype(np.float64) + 0.5) * res
            wy = (grid.iy[mask].astype(np.float64) + 0.5) * res
            dist_sq = (wx - float(xyz_m[0])) ** 2 + (wy - float(xyz_m[1])) ** 2
            return int(np.sum(dist_sq <= rad_sq))

        occ_hits = _count_within(grid.code == 1)
        observed_free_cells = _count_within(grid.code == 0)
        return {
            "checked": (not grid_stale and observed_free_cells > 0),
            "recent_close_hits": int(occ_hits),
            "is_strong_static_support": bool(occ_hits >= 3),
            "observed_free_cells": int(observed_free_cells),
            "grid_stale": bool(grid_stale),
            "level_z_m": level_z,
        }

    def _update_mode_progress(self, yaw_rad: float | None = None) -> dict[str, Any]:
        """更新当前意图模式已持续时间，并在 `SCAN_ROOM` 模式下按 8 格 45° 偏航覆盖桶统计扫视角。"""
        now = time.monotonic()
        cur_mode = self.slow_session.export_intent_context().mission_mode
        if cur_mode != self._last_mode_name:
            self._last_mode_name = cur_mode
            self._mode_start_mono = now
            self._scanned_yaw_bins.clear()
            self._scanned_yaw_deg = 0.0
        if yaw_rad is not None and cur_mode == "SCAN_ROOM":
            bin_idx = int((math.degrees(float(yaw_rad)) % 360.0) // 45.0) % 8
            self._scanned_yaw_bins.add(bin_idx)
            self._scanned_yaw_deg = float(len(self._scanned_yaw_bins) * 45)
        return {
            "mission_mode": cur_mode,
            "elapsed_s": round(max(0.0, now - self._mode_start_mono), 2),
            "scanned_yaw_deg": round(self._scanned_yaw_deg, 1),
        }

    def _record_s1_signal(self, verdict: FastSelectorVerdict) -> bool:
        """对 S1 非空状态信号按 `(signal, signal_note[:16])` 执行 2.5s 冷却去重并缓存待 S2 消费。"""
        sig = str(getattr(verdict, "signal", "NONE") or "NONE").strip().upper()
        if sig == "NONE":
            return False
        note = str(getattr(verdict, "signal_note", "") or "")
        cd_key = (sig, note[:16])
        now = time.monotonic()
        last_ts = self._last_signal_wake_mono.get(cd_key)
        if last_ts is not None and (now - last_ts) < self._s1_signal_cooldown_s:
            return False
        self._last_signal_wake_mono[cd_key] = now
        self._pending_s1_signals.append(
            {
                "signal": sig,
                "signal_note": note,
                "reason_code": str(verdict.reason_code or ""),
                "frame_seq": int(verdict.frame_seq),
                "capture_time_s": round(float(verdict.capture_time_s), 3),
                "act": verdict.direction_act or verdict.playbook_id,
            }
        )
        if len(self._pending_s1_signals) > 12:
            del self._pending_s1_signals[:-12]
        if sig in ("ANOMALY", "NEED_INSPECT", "SUBGOAL_DONE"):
            self._urgent_s1_wakeup = True
        return True

    def _supply_latest_fast_frame(self, _slot_idx: int) -> tuple[list[dict[str, Any]], int, float]:
        """供对冲槽位在发起瞬间拉取最新双联图消息、观测帧号与采样时间戳。"""
        snap = self._latest_fast_bundle_snapshot
        if snap is None:
            return [], self._fast_frame_seq, (self._last_obs_source_mono or 0.0)
        return snap

    @staticmethod
    def _relative_goal_body(
        robot_xyz: Sequence[float],
        yaw_rad: float,
        goal_xyz: Sequence[float],
    ) -> list[float]:
        """将世界系目标点转换为机体系相对坐标 `[fwd, left, dz]`。"""
        dx = float(goal_xyz[0]) - float(robot_xyz[0])
        dy = float(goal_xyz[1]) - float(robot_xyz[1])
        dz = float(goal_xyz[2]) - float(robot_xyz[2])
        c, s = math.cos(float(yaw_rad)), math.sin(float(yaw_rad))
        return [c * dx + s * dy, -s * dx + c * dy, dz]

    def _execute_preemption(
        self,
        run_id: str,
        verdict: FastSelectorVerdict,
        *,
        active_goto: bool = True,
    ) -> dict[str, Any]:
        """收到高风险快选指令后经统一仲裁器收紧安全约束并执行有界避让。"""
        effective_pb_id = self._select_safe_preempt_playbook(verdict.playbook_id)
        pb = DEFAULT_TACTICAL_PLAYBOOKS[effective_pb_id]
        upstream_tightened_to_hold = (
            verdict.playbook_id != "HOLD_WAIT" and effective_pb_id == "HOLD_WAIT"
        )
        # 未被上游收紧为 HOLD_WAIT 且位姿可用时，CONT 必须在 cancel 之前直接放行
        if (
            not upstream_tightened_to_hold
            and effective_pb_id != "HOLD_WAIT"
            and verdict.direction_act == "CONT"
        ):
            pre_before = self._wait_for_pose(timeout_s=0.5)
            if pre_before is not None:
                pre_clamped = clamp_direction_action_to_safe_goal(
                    verdict.direction_act,
                    verdict.pace,
                    self._latest_sector8_clearance,
                    pre_before[1],
                    pre_before[2],
                    action_feasibility=(self._latest_action_feasibility or None),
                    turning_circle_safe=self._last_turning_circle_safe,
                )
                if pre_clamped.get("mode") == "continue":
                    self._preemption_events.append(
                        {
                            "status": "no_preempt_continue",
                            "playbook_id": effective_pb_id,
                            "requested_playbook_id": verdict.playbook_id,
                            "direction_act": verdict.direction_act,
                            "pace": verdict.pace,
                            "clamped_goal": pre_clamped,
                            "risk": verdict.risk,
                            "reason_code": verdict.reason_code,
                            "frame_seq": verdict.frame_seq,
                        }
                    )
                    return {
                        "status": "no_preempt_continue",
                        "success": True,
                        "preempted": False,
                        "playbook_id": effective_pb_id,
                        "reason": f"no_preempt_continue:{verdict.reason_code}",
                    }

        self._last_preempt_time = time.monotonic()
        self._consec_preempt_hits = 0
        self._action_epoch += 1
        cancel_status = "skipped_idle"
        cancel_confirmed = not active_goto
        if active_goto:
            cancel_req = waypoint_mailbox.submit(
                self.mailbox,
                action="cancel",
                ttl_s=5.0,
                pose_source=self.pose_source,
                run_id=run_id,
                extra={"action_epoch": self._action_epoch},
            )
            cancel_res = self._wait_for_action(
                int(cancel_req["seq"]),
                run_id,
                timeout_s=3.5,
                pump_fast_selector=False,
                allow_preemption=False,
            )
            cancel_status = str(cancel_res.get("status") or cancel_res.get("event") or "unknown")
            cancel_confirmed = _is_action_confirmed_success(cancel_res)
        before = self._wait_for_pose(timeout_s=2.0)
        stale_after_wait = not self._is_verdict_time_fresh(verdict, max_age_s=2.0)
        clamped_goal: dict[str, Any] | None = None
        if not cancel_confirmed:
            # 取消未确认时严禁继续下发任何新运动指令
            clamped_goal = {
                "mode": "hold",
                "direction": "HOLD",
                "pace": verdict.pace,
                "duration_s": 0.0,
                "redirected_from": verdict.direction_act,
                "reason": "cancel_unconfirmed_abort",
            }
        elif upstream_tightened_to_hold or before is None or stale_after_wait:
            # 统一执行仲裁（P0-3）：上游收紧、阻塞等待后过期或位姿缺失时强制 HOLD
            clamped_goal = {
                "mode": "hold",
                "direction": "HOLD",
                "pace": verdict.pace,
                "duration_s": pb.duration_s,
                "redirected_from": verdict.direction_act,
                "reason": (
                    "upstream_hold_wait_override"
                    if upstream_tightened_to_hold
                    else ("stale_verdict_after_wait" if stale_after_wait else "pose_unavailable_hold")
                ),
            }
        elif verdict.direction_act is not None:
            clamped_goal = clamp_direction_action_to_safe_goal(
                verdict.direction_act,
                verdict.pace,
                self._latest_sector8_clearance,
                before[1],
                before[2],
                action_feasibility=(self._latest_action_feasibility or None),
                turning_circle_safe=self._last_turning_circle_safe,
            )
            c_mode_check = clamped_goal.get("mode")
            is_safe_explicit_turn = (
                not upstream_tightened_to_hold
                and c_mode_check == "turn"
                and self._last_turning_circle_safe
            )
            if c_mode_check == "continue" or (
                effective_pb_id == "HOLD_WAIT"
                and c_mode_check != "hold"
                and not is_safe_explicit_turn
            ):
                clamped_goal = {
                    "mode": "hold",
                    "direction": "HOLD",
                    "pace": verdict.pace,
                    "duration_s": pb.duration_s,
                    "redirected_from": verdict.direction_act,
                    "reason": "upstream_hold_wait_override",
                }

        maneuver_status = "hold_complete"
        dispatched = False
        short_hop = False
        unconfirmed_motion_risk = False
        action_confirmed = False
        act_res: Mapping[str, Any] | None = None
        c_mode = clamped_goal.get("mode") if clamped_goal is not None else None
        if not cancel_confirmed:
            maneuver_status = "hold_unconfirmed_cancel_failed"
            unconfirmed_motion_risk = True
            action_confirmed = False
        elif c_mode == "turn" and not upstream_tightened_to_hold and not stale_after_wait and self._last_turning_circle_safe and clamped_goal is not None:
            # waypoint_mailbox 对 maneuver 限幅为 ±0.15 rad/s / 2.0s，原地 ±45° 旋转统一走有界 yaw 动作
            yaw_deg = float(clamped_goal.get("yaw_deg", 45.0))
            t_req = waypoint_mailbox.submit(
                self.mailbox,
                action="yaw",
                ttl_s=4.5,
                pose_source=self.pose_source,
                run_id=run_id,
                extra={
                    "delta_yaw_rad": math.radians(yaw_deg),
                    "action_epoch": self._action_epoch,
                },
            )
            dispatched = True
            short_hop = True
            act_res = self._wait_for_action(
                int(t_req["seq"]),
                run_id,
                timeout_s=4.0,
                pump_fast_selector=False,
                allow_preemption=False,
            )
            maneuver_status = str(act_res.get("status") or act_res.get("event") or "unknown")
        elif c_mode == "local_waypoint" and not upstream_tightened_to_hold and not stale_after_wait and clamped_goal is not None:
            # 本短跳闭环内关闭再次抢占（allow_preemption=False），防止递归重入死循环
            g_req = waypoint_mailbox.submit(
                self.mailbox,
                action="goto",
                goal=clamped_goal["xyz_m"],
                ttl_s=4.5,
                pose_source=self.pose_source,
                run_id=run_id,
                extra={
                    "action_epoch": self._action_epoch,
                    "pace": clamped_goal["pace"],
                    "speed_limit_mps": clamped_goal["speed_limit_mps"],
                },
            )
            dispatched = True
            short_hop = True
            act_res = self._wait_for_action(
                int(g_req["seq"]),
                run_id,
                timeout_s=4.0,
                pump_fast_selector=True,
                allow_preemption=False,
            )
            maneuver_status = str(act_res.get("status") or act_res.get("event") or "unknown")
        elif c_mode == "maneuver" and not upstream_tightened_to_hold and not stale_after_wait and clamped_goal is not None:
            m_req = waypoint_mailbox.submit(
                self.mailbox,
                action="maneuver",
                ttl_s=4.5,
                pose_source=self.pose_source,
                run_id=run_id,
                extra={
                    "body_forward_mps": clamped_goal["forward_mps"],
                    "body_lateral_mps": 0.0,
                    "yaw_rate_rps": clamped_goal["yaw_rate_rps"],
                    "duration_s": clamped_goal["duration_s"],
                    "action_epoch": self._action_epoch,
                },
            )
            dispatched = True
            short_hop = True
            act_res = self._wait_for_action(
                int(m_req["seq"]),
                run_id,
                timeout_s=4.0,
                pump_fast_selector=False,
                allow_preemption=False,
            )
            maneuver_status = str(act_res.get("status") or act_res.get("event") or "unknown")
        elif c_mode == "hold" or upstream_tightened_to_hold or before is None or stale_after_wait or effective_pb_id == "HOLD_WAIT":
            hold_dur = float(clamped_goal.get("duration_s", pb.duration_s)) if clamped_goal else pb.duration_s
            hold_end = time.monotonic() + max(0.2, hold_dur)
            dispatched = True
            while time.monotonic() < hold_end:
                waypoint_mailbox.write_heartbeat(self.mailbox)
                time.sleep(0.1)
            action_confirmed = True
        else:
            extra = pb.to_maneuver_params()
            extra.pop("reverse", None)
            extra["action_epoch"] = self._action_epoch
            m_req = waypoint_mailbox.submit(
                self.mailbox,
                action="maneuver",
                ttl_s=10.0,
                pose_source=self.pose_source,
                run_id=run_id,
                extra=extra,
            )
            dispatched = True
            act_res = self._wait_for_action(
                int(m_req["seq"]),
                run_id,
                timeout_s=12.0,
                pump_fast_selector=False,
                allow_preemption=False,
            )
            maneuver_status = str(act_res.get("status") or act_res.get("event") or "unknown")
            action_confirmed = _is_action_confirmed_success(act_res)
            unconfirmed_motion_risk = not action_confirmed

        timeout_cancel_status: str | None = None
        if short_hop:
            if _is_action_confirmed_success(act_res):
                action_confirmed = True
            else:
                tc_req = waypoint_mailbox.submit(
                    self.mailbox,
                    action="cancel",
                    ttl_s=2.0,
                    pose_source=self.pose_source,
                    run_id=run_id,
                    extra={"action_epoch": self._action_epoch},
                )
                tc_res = self._wait_for_action(
                    int(tc_req["seq"]),
                    run_id,
                    timeout_s=1.0,
                    pump_fast_selector=False,
                    allow_preemption=False,
                )
                timeout_cancel_status = str(tc_res.get("status") or tc_res.get("event") or "unknown")
                unconfirmed_motion_risk = not _is_action_confirmed_success(tc_res)
                action_confirmed = False
        if not cancel_confirmed:
            unconfirmed_motion_risk = True

        if (
            dispatched
            and self.hedged_dispatcher is not None
            and cancel_confirmed
            and action_confirmed
            and not stale_after_wait
        ):
            self.hedged_dispatcher.commit_executed_obs_seq(verdict.frame_seq)

        after = self._wait_for_pose(timeout_s=2.0)
        disp_m = round(math.dist(before[1], after[1]), 4) if (before and after) else None
        dyaw_deg = round(math.degrees(_angle_diff(after[2], before[2])), 2) if (before and after) else None
        event = {
            "playbook_id": effective_pb_id,
            "requested_playbook_id": verdict.playbook_id,
            "direction_act": verdict.direction_act,
            "pace": verdict.pace,
            "clamped_goal": clamped_goal,
            "risk": verdict.risk,
            "reason_code": verdict.reason_code,
            "frame_seq": verdict.frame_seq,
            "latency_ms": round(verdict.latency_ms, 1),
            "rgb_path": self._last_fast_rgb_path,
            "turning_circle_safe": self._last_turning_circle_safe,
            "active_goto": active_goto,
            "sector_clearance_m": dict(self._latest_sector_clearance),
            "cancel_status": cancel_status,
            "maneuver_status": maneuver_status,
            "timeout_cancel_status": timeout_cancel_status,
            "unconfirmed_motion_risk": unconfirmed_motion_risk,
            "stale_after_wait": stale_after_wait,
            "displacement_m": disp_m,
            "delta_yaw_deg": dyaw_deg,
            "robot_xyz": ([round(v, 3) for v in after[1]] if after else None),
        }
        self._preemption_events.append(event)
        return {
            "status": "preempted",
            "success": False,
            "preempted": True,
            "playbook_id": effective_pb_id,
            "unconfirmed_motion_risk": unconfirmed_motion_risk,
            "reason": f"preempted:{effective_pb_id}:{verdict.reason_code}",
        }

    def _poll_and_preempt_if_needed(
        self,
        run_id: str,
        *,
        active_goto: bool,
    ) -> dict[str, Any] | None:
        """检查最新异步快选结论；登记 S1 信号并在满足连续命中与冷却时执行避让。"""
        if self._fast_runner is None and self.hedged_dispatcher is None:
            return None
        now = time.monotonic()
        verdict: FastSelectorVerdict | None = None
        if self.hedged_dispatcher is not None:
            outcome = self.hedged_dispatcher.poll_latest_outcome()
            if outcome is not None and outcome.verdict is not None:
                verdict = outcome.verdict
                self._fast_verdicts.append(verdict)
        elif self._fast_runner is not None:
            polled = self._fast_runner.poll_latest()
            if isinstance(polled, FastSelectorVerdict):
                verdict = polled

        if isinstance(verdict, FastSelectorVerdict):
            if verdict.action_epoch != self._action_epoch:
                return None
            if not self._is_verdict_time_fresh(verdict, max_age_s=2.0):
                return None
        if isinstance(verdict, FastSelectorVerdict) and verdict.frame_seq > self._last_preempt_verdict_seq:
            self._last_preempt_verdict_seq = verdict.frame_seq
            self._record_s1_signal(verdict)
            if not self.enable_fast_preemption:
                return None
            if verdict.direction_act is not None:
                is_preempt_verdict = (
                    verdict.direction_act not in ("CONT", "FWD")
                    or (verdict.playbook_id in _PREEMPT_PLAYBOOKS and verdict.risk >= 2)
                )
                is_continue_verdict = verdict.direction_act in ("CONT", "FWD") and not is_preempt_verdict
            else:
                is_preempt_verdict = verdict.playbook_id in _PREEMPT_PLAYBOOKS and verdict.risk >= 2
                is_continue_verdict = verdict.playbook_id in ("CONT", "NOOP")

            if is_preempt_verdict:
                self._consec_preempt_hits += 1
            elif is_continue_verdict:
                self._consec_preempt_hits = 0

            if (
                self._consec_preempt_hits >= (1 if verdict.risk >= 3 else self.preemption_min_hits)
                and is_preempt_verdict
                and (now - self._last_preempt_time) >= self.preemption_cooldown_s
            ):
                return self._execute_preemption(run_id, verdict, active_goto=active_goto)
        return None

    def _wait_for_action(
        self,
        seq: int,
        run_id: str,
        *,
        timeout_s: float,
        pump_fast_selector: bool = False,
        fallback_rgb: str | Path | None = None,
        allow_preemption: bool = False,
    ) -> dict[str, Any]:
        """等待指定序号动作回执；运动中按 `fast_selector_hz` 泵送云端快选并在高风险时抢占避让。"""
        cursor = waypoint_mailbox.ReceiptCursor(self.mailbox)
        deadline = time.monotonic() + float(timeout_s)
        period_s = 1.0 / self.fast_selector_hz
        last_pump = 0.0
        while time.monotonic() < deadline:
            waypoint_mailbox.write_heartbeat(self.mailbox)
            receipts = cursor.poll()
            res = waypoint_mailbox.match_action_result(receipts, seq, run_id)
            if res is not None:
                return res
            now = time.monotonic()
            has_fast = self._fast_runner is not None or self.hedged_dispatcher is not None
            if pump_fast_selector and has_fast and (now - last_pump) >= period_s:
                self._pump_fast_selector_once(fallback_rgb=fallback_rgb)
                last_pump = now
            if allow_preemption:
                preempt_res = self._poll_and_preempt_if_needed(run_id, active_goto=True)
                if preempt_res is not None:
                    return preempt_res
                if self._urgent_s1_wakeup:
                    self._action_epoch += 1
                    cancel_req = waypoint_mailbox.submit(
                        self.mailbox,
                        action="cancel",
                        ttl_s=2.0,
                        pose_source=self.pose_source,
                        run_id=run_id,
                        extra={"action_epoch": self._action_epoch},
                    )
                    self._wait_for_action(
                        int(cancel_req["seq"]),
                        run_id,
                        timeout_s=1.0,
                        pump_fast_selector=False,
                        allow_preemption=False,
                    )
                    return {
                        "status": "s1_wakeup",
                        "success": False,
                        "preempted": True,
                        "reason": "urgent_s1_wakeup",
                    }
            elif self.hedged_dispatcher is not None:
                # 非抢占等待阶段仍持续回收对冲结果并提取同代际新鲜 S1 信号，避免状态信号积压丢失
                outcome = self.hedged_dispatcher.poll_latest_outcome()
                if outcome is not None and outcome.verdict is not None:
                    ov = outcome.verdict
                    if ov.action_epoch == self._action_epoch and self._is_verdict_time_fresh(ov, max_age_s=2.0):
                        self._fast_verdicts.append(ov)
                        if ov.frame_seq > self._last_preempt_verdict_seq:
                            self._last_preempt_verdict_seq = ov.frame_seq
                            self._record_s1_signal(ov)
            time.sleep(min(0.05, period_s * 0.25))
        return waypoint_mailbox.timeout_result(seq, timeout_s, run_id)

    def _ensure_fast_runner(self) -> None:
        """按需启动有界多路并发 `AsyncDecisionRunner(max_in_flight=4)`。"""
        if self.sentinel_config is None or self._fast_runner is not None:
            return
        self._fast_client = FastSentinelClient(
            self.sentinel_config,
            allowed_image_roots=(self.frames_dir, self.run_dir),
        )
        client = self._fast_client

        def _eval(payload: dict[str, Any], cancel_token: Any = None) -> FastSelectorVerdict:
            verdict = client.evaluate_fast_selector(
                payload["messages"],
                action_epoch=payload["action_epoch"],
                frame_seq=payload["frame_seq"],
                capture_time_s=float(payload.get("capture_time_s", 0.0)),
                cancel_token=cancel_token,
            )
            self._fast_verdicts.append(verdict)
            return verdict

        self._fast_runner = AsyncDecisionRunner(_eval, max_in_flight=4, stale_policy="completed_watermark")

    def _pump_fast_selector_once(self, *, fallback_rgb: str | Path | None = None) -> None:
        """执行一次 `read_midterm_snapshot` -> `MidtermHarnessBridge` -> 三段式快选异步提交。"""
        if self._fast_runner is None and self.hedged_dispatcher is None:
            return
        obs = waypoint_mailbox.read_observation(self.mailbox)
        obs_capture_time_s = self._resolve_observation_capture_mono(obs)
        if obs_capture_time_s is None:
            return
        pair = _extract_pose(obs, self.pose_source)
        robot_xyz = pair[0] if pair is not None else [0.0, 0.0, 0.0]
        yaw_rad = pair[1] if pair is not None else 0.0
        sim_frame = waypoint_mailbox.latest_sim_frame(self.capture_dir)
        raw_rgb = (sim_frame.get("latest") if isinstance(sim_frame, dict) else None) or fallback_rgb
        if raw_rgb is None:
            return
        self._last_fast_rgb_path = str(raw_rgb)
        self._fast_frame_seq += 1
        dst = self.frames_dir / f"fast_{self._fast_frame_seq:04d}.jpg"
        resized = _resize_rgb_for_fast_selector(raw_rgb, dst)
        if resized is None:
            return
        stamp_ns = time.monotonic_ns()
        grid = load_static_grid_for_floor(
            self.run_dir,
            robot_xyz[2],
            active_chart_npz=self._active_chart_npz,
        )
        self._latest_static_grid = grid
        recent_pts, pts_stamp_ns = load_recent_measured_points(self.run_dir, window_s=0.60)
        stamp_s = (pts_stamp_ns / 1e9) if pts_stamp_ns is not None else (stamp_ns / 1e9)
        overlays = self._live_track_extractor.update(
            recent_pts,
            grid,
            robot_xyz=robot_xyz,
            stamp_s=stamp_s,
        )
        bev_path = self.frames_dir / f"bev_{self._fast_frame_seq:04d}.jpg"
        comp_path = self.frames_dir / f"fast_comp_{self._fast_frame_seq:04d}.jpg"
        bev_obs = render_ego_bev_and_composite(
            grid=grid,
            overlays=overlays,
            robot_xyz=robot_xyz,
            yaw_rad=yaw_rad,
            bev_out_path=bev_path,
            front_rgb_path=raw_rgb,
            composite_out_path=comp_path,
            robot_state=self._current_robot_state,
            goal_xyz_m=self._current_goal_xyz,
            turning_circle_safe=self._last_turning_circle_safe,
        )
        self._latest_sector_clearance = dict(bev_obs.sector_clearance_m)
        self._latest_sector8_clearance = dict(bev_obs.sector8_clearance_m)
        self._latest_action_feasibility = dict(bev_obs.action_feasibility)
        self._latest_min_static_clearance_m = bev_obs.min_static_clearance_m
        self._latest_dynamic_tracks_body = list(bev_obs.dynamic_tracks_body)
        mode_progress = self._update_mode_progress(yaw_rad)
        tail_image = bev_obs.composite_image_path or resized
        if len(self._prefix_images) < 4 and not self.enable_fast_preemption:
            self._prefix_images.append(resized)
        status = self._read_backend_status()
        if status.get("stats"):
            self.midterm_store.update_degeneracy_status(
                DegeneracyStatus(
                    stamp_ns=stamp_ns,
                    min_eigenvalue=0.12,
                    weak_direction_odom=(0.0, 0.0, 1.0),
                    is_degenerate=False,
                )
            )
        shadow_step = _build_shadow_step_from_overlays(overlays, stamp_ns)
        snap = read_midterm_snapshot(
            self.midterm_store,
            shadow_step,
            as_of_ns=stamp_ns,
        )
        br_res = self.bridge.consume(
            snap,
            robot_xyz=robot_xyz,
            robot_yaw_rad=yaw_rad,
            action_epoch=self._action_epoch,
            state_epoch=self._fast_frame_seq,
            min_static_clearance_m=bev_obs.min_static_clearance_m,
            sector8_clearance_m=bev_obs.sector8_clearance_m,
            action_feasibility=bev_obs.action_feasibility,
            motion_active=(self._current_robot_state != "IDLE_NO_GOAL"),
        )
        goal_rel_m: list[float] | None = None
        if self._current_goal_xyz is not None and len(self._current_goal_xyz) >= 3:
            goal_rel_m = self._relative_goal_body(robot_xyz, yaw_rad, self._current_goal_xyz)
        # 实时抢占模式下仅送当前最新双联图，避免出生点静止行人图像滞留 Prefix B 导致持续误抢占
        prefix_imgs = () if self.enable_fast_preemption else tuple(self._prefix_images)
        bundle = self.context_builder.build_bundle(
            topology_summary={"floors": ["F1", "F2"] if self.two_floor_explore else ["F1"], "task": self.task_instruction},
            submap_summary=br_res.to_stable_submap_summary(),
            prefix_b_images=prefix_imgs,
            delta_tail_image=tail_image,
            probe_signal=br_res.probe_signal,
            track_deltas=(bev_obs.dynamic_tracks_body or br_res.track_records),
            prefix_revision=1,
            extra_redlines=_DEFAULT_FAST_REDLINES,
            robot_state=self._current_robot_state,
            current_goal_rel_m=goal_rel_m,
            sector_clearance_m=bev_obs.sector_clearance_m,
            sector8_clearance_m=bev_obs.sector8_clearance_m,
            action_feasibility=bev_obs.action_feasibility,
            mode_progress=mode_progress,
            intent_context=self.slow_session.export_intent_context(),
            stamp_ns=stamp_ns,
        )
        msgs = self.context_builder.build_messages(bundle, supports_vision=True)
        self._latest_fast_bundle_snapshot = (msgs, self._fast_frame_seq, obs_capture_time_s)
        if self.hedged_dispatcher is not None:
            # 非阻塞提交最新帧号并传入实时 frame_supplier，确保每个对冲槽位拉取启动瞬间最新帧
            self.hedged_dispatcher.submit_epoch_async(
                frame_supplier=self._supply_latest_fast_frame,
                action_epoch=self._action_epoch,
                state_epoch=self._fast_frame_seq,
                base_frame_seq=self._fast_frame_seq,
            )
            return
        if self._fast_runner is not None:
            self._fast_runner.submit(
                {
                    "messages": msgs,
                    "action_epoch": self._action_epoch,
                    "frame_seq": self._fast_frame_seq,
                    "capture_time_s": obs_capture_time_s,
                },
                action_epoch=self._action_epoch,
                frame_seq=self._fast_frame_seq,
            )

    def _run_yield_drill(self, run_id: str) -> dict[str, Any]:
        """向真实 Go2 狗下发 `YIELD_LEFT` 有界让行预案并记录物理位移与收据。"""
        before = self._wait_for_pose(timeout_s=10.0)
        pb = DEFAULT_TACTICAL_PLAYBOOKS["YIELD_LEFT"]
        extra = pb.to_maneuver_params()
        extra.pop("reverse", None)
        t0 = time.monotonic()
        req = waypoint_mailbox.submit(
            self.mailbox,
            action="maneuver",
            ttl_s=15.0,
            pose_source=self.pose_source,
            run_id=run_id,
            extra=extra,
        )
        res = self._wait_for_action(int(req["seq"]), run_id, timeout_s=20.0, pump_fast_selector=False)
        elapsed_s = time.monotonic() - t0
        after = self._wait_for_pose(timeout_s=5.0)
        disp_m = None
        dyaw_deg = None
        if before is not None and after is not None:
            disp_m = round(math.dist(before[1], after[1]), 4)
            dyaw_deg = round(math.degrees(after[2] - before[2]), 2)
        return {
            "playbook_id": pb.playbook_id,
            "params": extra,
            "seq": req["seq"],
            "status": res.get("status"),
            "success": bool(res.get("success")),
            "event": res.get("event"),
            "reason": res.get("reason"),
            "elapsed_s": round(elapsed_s, 2),
            "displacement_m": disp_m,
            "delta_yaw_deg": dyaw_deg,
        }

    def _run_maneuver_pulse(
        self,
        run_id: str,
        *,
        forward: float,
        yaw_rate: float,
        duration_s: float,
        pump_fast: bool = True,
    ) -> dict[str, Any]:
        """下发单次有界 `maneuver` 脉冲（用于楼梯直通与脱困）。"""
        self._action_epoch += 1
        req = waypoint_mailbox.submit(
            self.mailbox,
            action="maneuver",
            ttl_s=15.0,
            pose_source=self.pose_source,
            run_id=run_id,
            extra={
                "body_forward_mps": max(-0.45, min(0.50, float(forward))),
                "body_lateral_mps": 0.0,
                "yaw_rate_rps": max(-0.15, min(0.15, float(yaw_rate))),
                "duration_s": max(0.1, min(2.0, float(duration_s))),
                "action_epoch": self._action_epoch,
            },
        )
        return self._wait_for_action(
            int(req["seq"]),
            run_id,
            timeout_s=max(10.0, duration_s + 12.0),
            pump_fast_selector=pump_fast,
            allow_preemption=False,
        )

    def _align_yaw(self, run_id: str, target_yaw: float, *, max_pulses: int = 24) -> bool:
        """优先用原生 `yaw` 动作快速对准大角度，再用有界微调脉冲精对准（仅使用测量位姿）。"""
        pose = self._wait_for_pose(timeout_s=5.0)
        if pose is None:
            return False
        err = _angle_diff(target_yaw, pose[2])
        if abs(err) <= 0.14:
            return True
        if abs(err) > 0.25:
            self._action_epoch += 1
            req = waypoint_mailbox.submit(
                self.mailbox,
                action="yaw",
                ttl_s=60.0,
                pose_source=self.pose_source,
                run_id=run_id,
                extra={"delta_yaw_rad": err, "action_epoch": self._action_epoch},
            )
            self._wait_for_action(
                int(req["seq"]),
                run_id,
                timeout_s=65.0,
                pump_fast_selector=False,
                allow_preemption=False,
            )
        for _ in range(max_pulses):
            pose = self._wait_for_pose(timeout_s=5.0)
            if pose is None:
                return False
            err = _angle_diff(target_yaw, pose[2])
            if abs(err) <= 0.14:
                return True
            rate = 0.15 if err > 0.0 else -0.15
            dur = min(2.0, max(0.45, abs(err) / 0.15))
            self._run_maneuver_pulse(run_id, forward=0.0, yaw_rate=rate, duration_s=dur, pump_fast=False)
        return False

    def _run_panoramic_scan(self, run_id: str, *, steps: int = 6, step_deg: float = 60.0) -> int:
        """在净空安全处原地分段旋转 360° 以补全建图与回环锚点。"""
        ok = 0
        for _ in range(steps):
            self._action_epoch += 1
            req = waypoint_mailbox.submit(
                self.mailbox,
                action="yaw",
                ttl_s=12.0,
                pose_source=self.pose_source,
                run_id=run_id,
                extra={"delta_yaw_rad": math.radians(step_deg), "action_epoch": self._action_epoch},
            )
            res = self._wait_for_action(
                int(req["seq"]),
                run_id,
                timeout_s=14.0,
                pump_fast_selector=True,
                allow_preemption=False,
            )
            ok += int(_is_action_confirmed_success(res) or _is_action_confirmed_success(self._run_maneuver_pulse(run_id, forward=0.0, yaw_rate=0.15 if step_deg >= 0 else -0.15, duration_s=min(2.0, max(0.6, abs(math.radians(step_deg)) / 0.15)), pump_fast=False)))
        self._scans_executed += 1
        return ok

    def _run_stuck_recovery(self, run_id: str, step: int) -> dict[str, Any]:
        """航点受阻时执行一次短距后退微转脱困脉冲。"""
        yaw_rate = 0.15 if (step % 2 == 0) else -0.15
        return self._run_maneuver_pulse(run_id, forward=-0.35, yaw_rate=yaw_rate, duration_s=1.2, pump_fast=False)

    def _climb_stairs_to_floor2(
        self,
        run_id: str,
        origin_xyz: list[float],
    ) -> dict[str, Any]:
        """沿测量位姿与 RGB 快照分三段直通爬升至二楼（零真值、全有界 `maneuver`）。"""
        x0, y0, z0 = origin_xyz
        pulses = 0
        # 阶段 A：分段返回一楼楼梯口附近待命点（居中对齐 0.6 m 以内，单跳 <= 5.0 m）
        for hop in range(8):
            pose = self._wait_for_pose(timeout_s=5.0)
            if pose is None:
                break
            cur = pose[1]
            dx = x0 - cur[0]
            dy = y0 - cur[1]
            dist_xy = math.hypot(dx, dy)
            if dist_xy <= 0.60 and abs(cur[2] - z0) <= 0.6:
                break
            step_len = min(5.0, dist_xy)
            hop_goal = [
                cur[0] + dx * (step_len / dist_xy),
                cur[1] + dy * (step_len / dist_xy),
                z0,
            ]
            self._action_epoch += 1
            req = waypoint_mailbox.submit(
                self.mailbox,
                action="goto",
                goal=hop_goal,
                ttl_s=60.0,
                pose_source=self.pose_source,
                run_id=run_id,
                extra={"action_epoch": self._action_epoch},
            )
            res = self._wait_for_action(int(req["seq"]), run_id, timeout_s=60.0, pump_fast_selector=True)
            if res.get("success") and step_len >= dist_xy - 0.1:
                break
            if not res.get("success"):
                self._run_stuck_recovery(run_id, hop)
        self._capture_snapshot("stair_staging")
        start_pose = self._wait_for_pose(timeout_s=5.0)
        start_xyz = list(start_pose[1]) if start_pose else list(origin_xyz)

        # 阶段 B：沿 y=y0 中轴对准 -X 爬升第一段楼梯直至稳踏中间平台
        self._align_yaw(run_id, math.pi)
        for p_idx in range(16):
            pose = self._wait_for_pose(timeout_s=5.0)
            if pose is None or (pose[1][2] >= z0 + 1.55 and pose[1][0] <= x0 - 6.8):
                break
            ct_bias = max(-0.20, min(0.20, 0.30 * (pose[1][1] - y0)))
            err = _angle_diff(math.pi + ct_bias, pose[2])
            yr = max(-0.10, min(0.10, 0.35 * err))
            prev_xyz = pose[1]
            self._run_maneuver_pulse(run_id, forward=0.45, yaw_rate=yr, duration_s=1.8, pump_fast=True)
            pulses += 1
            after = self._wait_for_pose(timeout_s=3.0)
            if after and math.dist(after[1], prev_xyz) < 0.08:
                self._run_maneuver_pulse(run_id, forward=-0.30, yaw_rate=0.10 if p_idx % 2 == 0 else -0.10, duration_s=1.0, pump_fast=False)
                self._align_yaw(run_id, math.pi, max_pulses=6)
        self._capture_snapshot("stair_landing")
        landing_pose = self._wait_for_pose(timeout_s=5.0)
        landing_xyz = list(landing_pose[1]) if landing_pose else None

        # 阶段 C：沿 x=x0-7.4 中轴对准 +Y 穿越中间平台至第二段楼梯口
        self._align_yaw(run_id, 0.5 * math.pi)
        for p_idx in range(16):
            pose = self._wait_for_pose(timeout_s=5.0)
            if pose is None or pose[1][1] >= y0 + 8.7:
                break
            ct_bias = max(-0.20, min(0.20, 0.30 * (pose[1][0] - (x0 - 7.4))))
            err = _angle_diff(0.5 * math.pi + ct_bias, pose[2])
            yr = max(-0.10, min(0.10, 0.35 * err))
            prev_xyz = pose[1]
            self._run_maneuver_pulse(run_id, forward=0.45, yaw_rate=yr, duration_s=1.8, pump_fast=True)
            pulses += 1
            after = self._wait_for_pose(timeout_s=3.0)
            if after and math.dist(after[1], prev_xyz) < 0.08:
                self._run_maneuver_pulse(run_id, forward=-0.30, yaw_rate=0.10 if p_idx % 2 == 0 else -0.10, duration_s=1.0, pump_fast=False)
                self._align_yaw(run_id, 0.5 * math.pi, max_pulses=6)
        self._capture_snapshot("stair_flight2_base")

        # 阶段 D：沿 y=y0+9.0 中轴对准 +X 爬升第二段楼梯直登二楼（停在 x0+1.8 安全出口，避开大厅行人巡逻线）
        self._align_yaw(run_id, 0.0)
        for p_idx in range(22):
            pose = self._wait_for_pose(timeout_s=5.0)
            if pose is None or (pose[1][2] >= z0 + 3.00 and pose[1][0] >= x0 + 1.8):
                break
            ct_bias = max(-0.20, min(0.20, -0.30 * (pose[1][1] - (y0 + 9.0))))
            err = _angle_diff(ct_bias, pose[2])
            yr = max(-0.10, min(0.10, 0.35 * err))
            prev_xyz = pose[1]
            self._run_maneuver_pulse(run_id, forward=0.45, yaw_rate=yr, duration_s=1.8, pump_fast=True)
            pulses += 1
            after = self._wait_for_pose(timeout_s=3.0)
            if after and math.dist(after[1], prev_xyz) < 0.08:
                self._run_maneuver_pulse(run_id, forward=-0.30, yaw_rate=0.10 if p_idx % 2 == 0 else -0.10, duration_s=1.0, pump_fast=False)
                self._align_yaw(run_id, 0.0, max_pulses=6)
        self._capture_snapshot("stair_floor2_top")
        top_pose = self._wait_for_pose(timeout_s=5.0)
        top_xyz = list(top_pose[1]) if top_pose else list(start_xyz)
        delta_z = round(top_xyz[2] - z0, 3)
        success = delta_z >= 2.6
        return {
            "success": success,
            "pulses": pulses,
            "start_xyz": [round(v, 3) for v in start_xyz],
            "landing_xyz": ([round(v, 3) for v in landing_xyz] if landing_xyz else None),
            "top_xyz": [round(v, 3) for v in top_xyz],
            "delta_z_m": delta_z,
        }

    def run(self, *, max_steps: int = 5) -> dict[str, Any]:
        """执行完整 Phase 5/6 实走闭环（含动态抢占与可选两层百米探索）并写入报告。"""
        t_start = time.monotonic()
        run_id = waypoint_mailbox.run_id_for(self.mailbox) or ""
        self._sync_action_epoch()
        self._ensure_fast_runner()
        step_logs: list[dict[str, Any]] = []
        ocr_events: list[dict[str, Any]] = []
        yield_drill: dict[str, Any] | None = None
        stop_receipt: dict[str, Any] | None = None
        terminal_status = "max_steps_reached"
        prev_xyz: list[float] | None = None
        origin_xyz: list[float] | None = None
        total_travel_m = 0.0
        min_z_m: float | None = None
        max_z_m: float | None = None
        reached_floor2 = False
        floor1_steps = 0
        floor2_steps = 0
        accepted_goals = 0
        reached_goals = 0
        last_feedback = "Phase 5/6 live episode started."

        try:
            init_pose = self._wait_for_pose(timeout_s=15.0)
            if init_pose is not None:
                origin_xyz = list(init_pose[1])
                min_z_m = origin_xyz[2]
                max_z_m = origin_xyz[2]
            if self.run_yield_drill:
                yield_drill = self._run_yield_drill(run_id)
                last_feedback = f"YIELD_LEFT drill status={yield_drill['status']} disp={yield_drill['displacement_m']}m"
            if self.opening_scan:
                scan_ok = self._run_panoramic_scan(run_id, steps=6, step_deg=60.0)
                last_feedback = f"opening 360 scan completed ({scan_ok}/6)"

            for step in range(1, max(1, int(max_steps)) + 1):
                pose_info = self._wait_for_pose(timeout_s=15.0)
                if pose_info is None:
                    terminal_status = "pose_unavailable"
                    break
                _, robot_xyz, yaw_rad = pose_info
                self._update_mode_progress(yaw_rad)
                if origin_xyz is None:
                    origin_xyz = list(robot_xyz)
                if prev_xyz is not None:
                    total_travel_m += math.dist(robot_xyz, prev_xyz)
                prev_xyz = list(robot_xyz)
                self._visited_xyz.append(tuple(robot_xyz))
                min_z_m = robot_xyz[2] if min_z_m is None else min(min_z_m, robot_xyz[2])
                max_z_m = robot_xyz[2] if max_z_m is None else max(max_z_m, robot_xyz[2])
                if robot_xyz[2] >= origin_xyz[2] + 2.4:
                    reached_floor2 = True
                if reached_floor2:
                    floor2_steps += 1
                else:
                    floor1_steps += 1

                be_status = self._read_backend_status()
                eff_travel_m = max(total_travel_m, _backend_stat(be_status, "travel_m"))
                if (
                    self.two_floor_explore
                    and not reached_floor2
                    and self._stair_climb_summary is None
                    and eff_travel_m >= self.floor1_target_travel_m
                ):
                    self._stair_climb_summary = self._climb_stairs_to_floor2(run_id, origin_xyz)
                    if self._stair_climb_summary.get("success"):
                        reached_floor2 = True
                        top_xyz = self._stair_climb_summary.get("top_xyz")
                        if isinstance(top_xyz, list) and len(top_xyz) == 3:
                            self._floor2_entry_xyz = [float(v) for v in top_xyz]
                        last_feedback = (
                            f"Arrived Floor 2 (dz={self._stair_climb_summary['delta_z_m']}m), "
                            "leaving stairwell lip. Explore upper hall and corridors!"
                        )
                    else:
                        last_feedback = f"Stair climb incomplete (dz={self._stair_climb_summary.get('delta_z_m')}m)"
                    continue

                if (
                    self.target_travel_m is not None
                    and eff_travel_m >= self.target_travel_m
                    and (not self.two_floor_explore or reached_floor2)
                ):
                    terminal_status = "target_travel_reached"
                    break

                # 长程探索定期执行轻量主动回环旋转
                since_loop = _backend_stat(be_status, "travel_since_last_loop_m")
                if self.two_floor_explore and since_loop >= 32.0 and (eff_travel_m - self._last_scan_travel_m) >= 30.0:
                    self._last_scan_travel_m = eff_travel_m
                    self._run_panoramic_scan(run_id, steps=2, step_deg=90.0)

                snap = self._capture_snapshot(f"phase5_step_{step:03d}")
                if isinstance(snap, dict) and snap.get("error"):
                    step_logs.append({"step": step, "status": "snapshot_error", "error": snap.get("error")})
                    last_feedback = f"snapshot error: {snap.get('error')}"
                    continue
                rgb_path = snap.get("products", {}).get("rgb")
                local_map_path, raw_candidates = select_active_chart_and_candidates(snap, robot_xyz[2])
                charts = (snap.get("products") or {}).get("height_charts") or []
                active_chart = next((ch for ch in charts if ch.get("active")), charts[0] if charts else {})
                tc = active_chart.get("turning_circle") if isinstance(active_chart, dict) else None
                if isinstance(tc, dict) and isinstance(tc.get("safe"), bool):
                    self._last_turning_circle_safe = tc["safe"]
                chart_npz = active_chart.get("npz") or active_chart.get("npz_path") if isinstance(active_chart, dict) else None
                if chart_npz:
                    self._active_chart_npz = chart_npz
                # 在 IDLE_NO_GOAL 阶段（已有快选帧流且非首步冷启动）同样检查 360° 避让，消除原地盲区。
                self._current_robot_state = "IDLE_NO_GOAL"
                self._current_goal_xyz = None
                if (self._fast_runner is not None or self.hedged_dispatcher is not None) and (
                    step > 1 or self._fast_frame_seq > 0
                ):
                    self._pump_fast_selector_once(fallback_rgb=rgb_path)
                    idle_preempt = self._poll_and_preempt_if_needed(run_id, active_goto=False)
                    if idle_preempt is not None:
                        last_feedback = f"idle_avoid:{idle_preempt.get('playbook_id')}:{idle_preempt.get('reason')}"
                        continue
                candidates = self._filter_exploration_candidates(raw_candidates, robot_xyz, step)
                if reached_floor2 and not candidates and self._floor2_entry_xyz is not None:
                    offsets = (
                        (0.5, 4.0), (0.5, 8.5), (-1.0, 8.5), (1.2, 3.0), (1.2, -4.0),
                        (1.2, -8.5), (4.0, -7.5), (4.0, 0.0), (4.0, 8.0), (1.0, 0.0),
                    )
                    ox, oy = offsets[self._floor2_fallback_idx % len(offsets)]
                    self._floor2_fallback_idx += 1
                    ex, ey, ez = self._floor2_entry_xyz
                    candidates = [{
                        "id": f"F2_HALL_{self._floor2_fallback_idx}",
                        "kind": "frontier",
                        "xy": [round(ex + ox, 2), round(ey + oy, 2)],
                        "z": round(ez, 3),
                        "goal_xyz_m": [round(ex + ox, 2), round(ey + oy, 2), round(ez, 3)],
                        "dist_m": round(math.hypot((ex + ox) - robot_xyz[0], (ey + oy) - robot_xyz[1]), 2),
                        "frontier_cells": 100,
                    }]

                # 云端 VLM OCR 识字（零本地 OCR 依赖）
                if self.ocr_backend is not None and rgb_path:
                    t_ocr = time.perf_counter()
                    det = self.ocr_backend.read_text(rgb_path)
                    ocr_ms = (time.perf_counter() - t_ocr) * 1000.0
                    ocr_events.append({
                        "step": step,
                        "floor": "F2" if reached_floor2 else "F1",
                        "latency_ms": round(ocr_ms, 1),
                        "text": det.text,
                        "confidence": round(det.confidence, 3),
                    })
                    if det.text:
                        kf_id = f"kf_p5_{step}"
                        self.memory.graph.add_keyframe(
                            kf_id,
                            self._pose_matrix(robot_xyz, yaw_rad),
                            rgb_path=str(rgb_path),
                        )
                        floor_id = "F2" if reached_floor2 else "F1"
                        self.anchor_index.upsert_anchor(
                            MemoryAnchorRecord(
                                anchor_id=f"sign_p5_{step}",
                                anchor_kind="signage",
                                room_id=floor_id,
                                floor_id=floor_id,
                                label=det.text[:48],
                                world_center_xyz=(float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2])),
                                world_extent_xyz=(0.4, 0.1, 0.3),
                                best_keyframe_id=kf_id,
                                best_crop_score=float(det.confidence),
                                ocr_text=det.text,
                            )
                        )
                        self._signage_ocr_notes.append({
                            "step": step,
                            "floor": floor_id,
                            "text": det.text,
                            "confidence": round(float(det.confidence), 3),
                        })

                # 慢脑多模态规划（完整注入 OCR、历史动作、360° 净空、S1 信号、动态事件与记忆召回结果）
                cand_map = {str(c.get("id")): c for c in candidates if c.get("id")}
                # 按优先级稳定排序后偷看前 6 条，待 planner.decide 成功返回后再按身份精准出队
                sig_prio = {"ANOMALY": 0, "NEED_INSPECT": 1, "SUBGOAL_DONE": 2}
                prioritized_signals = sorted(
                    self._pending_s1_signals,
                    key=lambda s: sig_prio.get(str(s.get("signal", "")).upper(), 3),
                )
                delivered_signals = prioritized_signals[:6]
                dynamic_events = [
                    *[{"kind": "s1_signal", **sig} for sig in delivered_signals],
                    *[{"kind": "preempt", "playbook": e["playbook_id"], "reason": e["reason_code"], "step_xyz": e.get("robot_xyz")} for e in self._preemption_events[-3:]],
                    *[{"kind": "track", "id": t["track_id"], "dist_m": t["dist_m"], "bearing_deg": t["bearing_deg"], "closing": t["closing"], "ttc_s": t["ttc_s"]} for t in self._latest_dynamic_tracks_body[:3]],
                ]
                effective_feedback = last_feedback
                if delivered_signals:
                    sig_summary = ", ".join(
                        f"{s['signal']}({s['signal_note'] or s['reason_code']})"
                        for s in delivered_signals[:3]
                    )
                    effective_feedback = f"{last_feedback}; s1_signals=[{sig_summary}]"
                self.slow_session.append_user_turn(
                    f"step={step} xyz={[round(v, 2) for v in robot_xyz]} "
                    f"yaw_deg={round(math.degrees(yaw_rad), 1)} "
                    f"travel_m={round(eff_travel_m, 2)} feedback={effective_feedback[:200]}"
                )
                decision = self.planner.decide(
                    task_instruction=self.task_instruction,
                    step_index=step,
                    robot_xyz=robot_xyz,
                    yaw_rad=yaw_rad,
                    candidates=candidates,
                    memory_l0=self.memory.l0_global_topology(),
                    target_label=self.target_label,
                    stop_radius_m=self.stop_radius_m,
                    estimated_travel_m=eff_travel_m,
                    last_feedback=effective_feedback,
                    tool_recall_result=self._last_recall_result,
                    rgb_path=rgb_path,
                    local_map_path=local_map_path,
                    extra_rgb_paths=self._last_recall_images,
                    recent_history=self._recent_history[-6:],
                    signage_ocr_notes=self._signage_ocr_notes[-8:],
                    dynamic_events=dynamic_events,
                    sector_clearance_m=self._latest_sector_clearance,
                )
                self._ingest_planner_observations(
                    step,
                    robot_xyz,
                    yaw_rad,
                    rgb_path,
                    decision,
                    floor_id=("F2" if reached_floor2 else "F1"),
                )
                ingest_s2_curation_and_intent(
                    self,
                    decision,
                    step=step,
                    sim_time_s=extract_observation_sim_time_s(waypoint_mailbox.read_observation(self.mailbox)),
                    robot_xyz=robot_xyz,
                    floor_id=("F2" if reached_floor2 else "F1"),
                )
                # 单步内至多执行 1 次真实 query_memory 召回，随后立即再决策一次。
                if decision.action == "query_memory":
                    recall, recall_imgs = self._execute_memory_recall(decision.query or self.target_label or "")
                    self._last_recall_result = recall
                    self._last_recall_images = recall_imgs
                    self.slow_session.append_assistant_and_tool_results(
                        {"role": "assistant", "content": json.dumps(decision.to_dict(), ensure_ascii=False)},
                        [{"role": "tool", "name": "query_memory", "content": json.dumps(recall, ensure_ascii=False)[:1200]}],
                    )
                    decision = self.planner.decide(
                        task_instruction=self.task_instruction,
                        step_index=step,
                        robot_xyz=robot_xyz,
                        yaw_rad=yaw_rad,
                        candidates=candidates,
                        memory_l0=self.memory.l0_global_topology(),
                        target_label=self.target_label,
                        stop_radius_m=self.stop_radius_m,
                        estimated_travel_m=eff_travel_m,
                        last_feedback=f"query_memory({decision.query or self.target_label}) completed",
                        tool_recall_result=self._last_recall_result,
                        rgb_path=rgb_path,
                        local_map_path=local_map_path,
                        extra_rgb_paths=self._last_recall_images,
                        recent_history=self._recent_history[-6:],
                        signage_ocr_notes=self._signage_ocr_notes[-8:],
                        dynamic_events=dynamic_events,
                        sector_clearance_m=self._latest_sector_clearance,
                    )
                if delivered_signals:
                    consumed_ids = {id(item) for item in delivered_signals}
                    self._pending_s1_signals = [
                        item for item in self._pending_s1_signals if id(item) not in consumed_ids
                    ]
                if not self._pending_s1_signals:
                    self._urgent_s1_wakeup = False

                if decision.action == "scan" and self._consecutive_scans >= 1 and candidates:
                    fallback_id = str(candidates[0].get("id"))
                    decision = type(decision)(
                        action="goto_candidate",
                        target_id=fallback_id,
                        reason=f"avoid_scan_loop:{fallback_id}",
                        latency_ms=decision.latency_ms,
                    )
                exec_info: dict[str, Any] = {"status": decision.action}
                if decision.action == "scan":
                    self._consecutive_scans += 1
                else:
                    self._consecutive_scans = 0
                if decision.action == "stop_claim":
                    if self.target_travel_m is None or eff_travel_m >= self.target_travel_m:
                        self.slow_session.append_assistant_and_tool_results(
                            {"role": "assistant", "content": json.dumps(decision.to_dict(), ensure_ascii=False)}
                        )
                        self.slow_session.update_intent_context(
                            mission_mode="NAVIGATE",
                            clear_goal=True,
                            target_hint=decision.target_label or self.target_label or "",
                        )
                        terminal_status = "stop_claim"
                        step_logs.append({"step": step, "action": decision.action, "reason": decision.reason, "exec": exec_info})
                        break
                    # 未达百米目标时改走首个有效未访问候选点
                    if candidates:
                        fallback_id = str(candidates[0].get("id"))
                        decision = type(decision)(
                            action="goto_candidate",
                            target_id=fallback_id,
                            reason=f"continue_explore:{fallback_id}",
                            latency_ms=decision.latency_ms,
                        )

                self.slow_session.append_assistant_and_tool_results(
                    {"role": "assistant", "content": json.dumps(decision.to_dict(), ensure_ascii=False)}
                )
                dec_usage = getattr(decision, "usage", None)
                if isinstance(dec_usage, dict):
                    self.slow_session.record_usage(
                        prompt_tokens=dec_usage.get("prompt_tokens"),
                        cache_hit_tokens=dec_usage.get("cache_hit_tokens"),
                    )

                if decision.action == "goto_candidate" and decision.target_id in cand_map:
                    cand = cand_map[decision.target_id]
                    goal_xyz = cand.get("goal_xyz_m") or [*cand.get("xy", (robot_xyz[0], robot_xyz[1])), robot_xyz[2]]
                    self._current_robot_state = f"GOTO_{decision.target_id}"
                    self._current_goal_xyz = [float(goal_xyz[0]), float(goal_xyz[1]), float(goal_xyz[2])]
                    self.slow_session.update_intent_context(
                        mission_mode="NAVIGATE",
                        goal_rel_m=self._relative_goal_body(robot_xyz, yaw_rad, self._current_goal_xyz),
                        target_hint=self.target_label or decision.target_label or "",
                    )
                    self._consec_preempt_hits = 0
                    self._action_epoch += 1
                    if (fp := self.bridge.fast_probe) is not None: fp.reset_stuck_timer(time.monotonic_ns(), robot_xyz, yaw_rad)
                    req = waypoint_mailbox.submit(
                        self.mailbox,
                        action="goto",
                        goal=[float(goal_xyz[0]), float(goal_xyz[1]), float(goal_xyz[2])],
                        ttl_s=self.step_timeout_s,
                        pose_source=self.pose_source,
                        run_id=run_id,
                        extra={"action_epoch": self._action_epoch},
                    )
                    accepted_goals += 1
                    res = self._wait_for_action(
                        int(req["seq"]),
                        run_id,
                        timeout_s=self.step_timeout_s,
                        pump_fast_selector=True,
                        fallback_rgb=rgb_path,
                        allow_preemption=True,
                    )
                    self._current_robot_state = "IDLE_NO_GOAL"
                    self._current_goal_xyz = None
                    self.slow_session.update_intent_context(clear_goal=True)
                    if res.get("success"):
                        reached_goals += 1
                    elif not res.get("preempted"):
                        self._blacklist[str(decision.target_id)] = step + 3
                        self._run_stuck_recovery(run_id, step)
                    exec_info = {"seq": req["seq"], "target_id": decision.target_id, "status": res.get("status"), "success": bool(res.get("success")), "reason": res.get("reason")}
                    last_feedback = f"goto {decision.target_id} -> {res.get('status')} ({res.get('reason')}); travel={eff_travel_m:.1f}m floor={'F2' if reached_floor2 else 'F1'}"
                elif decision.action == "goto_xyz" and decision.xyz is not None and len(decision.xyz) == 3:
                    goal_xyz = [float(decision.xyz[0]), float(decision.xyz[1]), float(decision.xyz[2])]
                    self._current_robot_state = "GOTO_XYZ"
                    self._current_goal_xyz = list(goal_xyz)
                    self.slow_session.update_intent_context(
                        mission_mode="NAVIGATE",
                        goal_rel_m=self._relative_goal_body(robot_xyz, yaw_rad, goal_xyz),
                        target_hint=self.target_label or decision.target_label or "",
                    )
                    self._consec_preempt_hits = 0
                    self._action_epoch += 1
                    if (fp := self.bridge.fast_probe) is not None: fp.reset_stuck_timer(time.monotonic_ns(), robot_xyz, yaw_rad)
                    req = waypoint_mailbox.submit(
                        self.mailbox,
                        action="goto",
                        goal=goal_xyz,
                        ttl_s=self.step_timeout_s,
                        pose_source=self.pose_source,
                        run_id=run_id,
                        extra={"action_epoch": self._action_epoch},
                    )
                    accepted_goals += 1
                    res = self._wait_for_action(
                        int(req["seq"]),
                        run_id,
                        timeout_s=self.step_timeout_s,
                        pump_fast_selector=True,
                        fallback_rgb=rgb_path,
                        allow_preemption=True,
                    )
                    self._current_robot_state = "IDLE_NO_GOAL"
                    self._current_goal_xyz = None
                    self.slow_session.update_intent_context(clear_goal=True)
                    if res.get("success"):
                        reached_goals += 1
                    elif not res.get("preempted"):
                        self._run_stuck_recovery(run_id, step)
                    exec_info = {"seq": req["seq"], "goal_xyz": [round(v, 3) for v in goal_xyz], "status": res.get("status"), "success": bool(res.get("success")), "reason": res.get("reason")}
                    last_feedback = f"goto_xyz {exec_info['goal_xyz']} -> {res.get('status')} ({res.get('reason')}); travel={eff_travel_m:.1f}m floor={'F2' if reached_floor2 else 'F1'}"
                elif decision.action == "scan":
                    self.slow_session.update_intent_context(mission_mode="SCAN_ROOM", clear_goal=True)
                    self._update_mode_progress(yaw_rad)
                    ok_cnt = self._run_panoramic_scan(run_id, steps=1, step_deg=60.0)
                    exec_info = {"status": "completed" if ok_cnt else "failed", "success": bool(ok_cnt)}
                    last_feedback = f"scan -> {exec_info['status']}"
                elif decision.action == "maneuver":
                    res = self._run_maneuver_pulse(
                        run_id,
                        forward=float(decision.forward),
                        yaw_rate=float(decision.yaw_rate),
                        duration_s=float(decision.duration),
                        pump_fast=False,
                    )
                    exec_info = {"status": res.get("status"), "success": bool(res.get("success"))}
                    last_feedback = f"maneuver -> {res.get('status')}"
                elif decision.action == "self_recover":
                    e = exec_info = execute_patrol_self_recovery(self, run_id, step, decision.recovery_strategy)
                    last_feedback = f"self_recover({e['strategy']},{e['chosen_sector']}) -> {e['status']}"
                else:
                    last_feedback = f"{decision.action} ({decision.reason})"

                self._recent_history.append({
                    "step": step,
                    "floor": "F2" if reached_floor2 else "F1",
                    "action": decision.action,
                    "target_id": decision.target_id,
                    "status": exec_info.get("status"),
                    "success": exec_info.get("success"),
                    "reason": exec_info.get("reason") or decision.reason,
                })
                step_logs.append({
                    "step": step,
                    "floor": "F2" if reached_floor2 else "F1",
                    "robot_xyz": [round(v, 3) for v in robot_xyz],
                    "yaw_deg": round(math.degrees(yaw_rad), 1),
                    "travel_m": round(eff_travel_m, 2),
                    "action": decision.action,
                    "target_id": decision.target_id,
                    "reason": decision.reason,
                    "planner_latency_ms": round(decision.latency_ms, 1),
                    "exec": exec_info,
                })
        finally:
            fast_metrics: dict[str, Any] = {}
            if self._fast_runner is not None:
                fast_metrics = self._fast_runner.metrics()
                self._fast_runner.shutdown()
            if self.hedged_dispatcher is not None:
                fast_metrics["hedged_last_accepted_seq"] = self.hedged_dispatcher.last_accepted_seq
                fast_metrics["hedged_last_executed_seq"] = self.hedged_dispatcher.last_executed_seq
                fast_metrics["hedged_dropped_stale"] = self.hedged_dispatcher.total_dropped_stale
                self.hedged_dispatcher.close()
            if self._fast_client is not None:
                fast_metrics["total_requests"] = self._fast_client.transport.total_requests
                fast_metrics["reused_connections"] = self._fast_client.transport.reused_connections
                self._fast_client.transport.close()
            if self.stop_on_exit:
                try:
                    req = waypoint_mailbox.submit(self.mailbox, action="stop", ttl_s=15.0, pose_source=self.pose_source, run_id=run_id)
                    cursor = waypoint_mailbox.ReceiptCursor(self.mailbox)
                    deadline = time.monotonic() + self.control_receipt_timeout_s
                    while time.monotonic() < deadline:
                        recs = cursor.poll()
                        hit = next((r for r in recs if r.get("seq") == req["seq"] and r.get("event") == "stop_accepted"), None)
                        if hit is not None:
                            stop_receipt = hit
                            break
                        time.sleep(0.1)
                except OSError as exc:
                    stop_receipt = {"error": type(exc).__name__}

        valid_fast = sum(1 for v in self._fast_verdicts if v.reason_code not in ("malformed_json", "empty_response", "timeout"))
        max_reason_len = max((len(v.reason_code) for v in self._fast_verdicts), default=0)
        report: dict[str, Any] = {
            "terminal_status": terminal_status,
            "wall_s": round(time.monotonic() - t_start, 2),
            "steps_executed": len(step_logs),
            "estimated_travel_m": round(total_travel_m, 3),
            "accepted_goals": accepted_goals,
            "reached_goals": reached_goals,
            "yield_drill": yield_drill,
            "fast_selector": {
                "submitted_frames": self._fast_frame_seq,
                "completed": len(self._fast_verdicts),
                "valid_parse": valid_fast,
                "max_reason_len": max_reason_len,
                "playbook_counts": {k: sum(1 for v in self._fast_verdicts if v.playbook_id == k) for k in sorted({v.playbook_id for v in self._fast_verdicts})},
                **fast_metrics,
            },
            "vlm_ocr": {
                "calls": len(ocr_events),
                "non_empty": sum(1 for e in ocr_events if e["text"]),
                "events": ocr_events,
            },
            "backend_status": self._read_backend_status(),
            "curation_events": self.curation_ledger.query_events(max_results=50),
            "dispatch_contacts": list(self._dispatch_contacts),
            "preemption_events": list(self._preemption_events),
            "stair_climb": self._stair_climb_summary,
            "floor_summary": {
                "min_z_m": (round(min_z_m, 3) if min_z_m is not None else None),
                "max_z_m": (round(max_z_m, 3) if max_z_m is not None else None),
                "reached_floor2": reached_floor2,
                "floor1_steps": floor1_steps,
                "floor2_steps": floor2_steps,
                "scans_executed": self._scans_executed,
            },
            "stop_receipt": stop_receipt,
            "steps": step_logs,
        }
        atomic_write_json(self.run_dir / "phase5_live_report.json", report, indent=2, ensure_ascii=False)
        return report

    def _filter_exploration_candidates(
        self,
        candidates: list[dict[str, Any]],
        robot_xyz: list[float],
        step: int,
    ) -> list[dict[str, Any]]:
        """在长程探索中剔除短期失败黑名单并优先保留远离近期轨迹的未访问前沿。"""
        if not self.two_floor_explore or not candidates:
            return candidates
        active_bl = {k for k, exp in self._blacklist.items() if exp >= step}
        non_bl = [c for c in candidates if str(c.get("id", "")) not in active_bl]
        pool = non_bl if non_bl else candidates
        recent = self._visited_xyz[-6:]
        fresh: list[dict[str, Any]] = []
        for cand in pool:
            goal = cand.get("goal_xyz_m") or [*cand.get("xy", (robot_xyz[0], robot_xyz[1])), robot_xyz[2]]
            if len(goal) >= 2 and all(
                abs(robot_xyz[2] - vz) > 1.2 or math.hypot(float(goal[0]) - vx, float(goal[1]) - vy) > 1.6
                for vx, vy, vz in recent
            ):
                fresh.append(cand)
        pool_out = fresh if fresh else pool
        pool_out.sort(
            key=lambda c: (
                0 if (2.0 <= float(c.get("dist_m", 0.0) or 0.0) <= 7.5) else 1,
                -int(c.get("frontier_cells", 0) or 0),
            )
        )
        return pool_out


__all__ = ["Phase5EmbodiedLiveRunner"]
