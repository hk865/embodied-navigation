"""Phase 5 真实 Isaac Sim Go2 办公闭环运行器：串联快选流水线、YIELD 预案、云端 VLM OCR 与慢脑找路。"""

from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
import hashlib
import json
import math
from pathlib import Path
import subprocess
import sys
import threading
import time
from typing import Any

import numpy as np
from PIL import Image

from embodied_navigation.agent.adapters.backend_change_curator import (
    drain_backend_memory_notes_helper,
    execute_memory_recall_helper,
    freeze_subgoal_anchor_helper,
    ingest_planner_observations_helper,
    reset_subgoal_anchor_helper,
    resolve_latest_live_rgb,
)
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
    load_measured_map_points_and_stamps,
    load_static_grid_for_floor,
    render_ego_bev_and_composite,
    sanitize_static_grid_with_live_points,
)
from embodied_navigation.agent.adapters.midterm_harness_bridge import MidtermHarnessBridge
from embodied_navigation.agent.adapters.patrol_recovery import (
    align_yaw_helper,
    climb_stairs_to_floor2_helper,
    execute_patrol_self_recovery,
    filter_exploration_candidates_helper,
    run_maneuver_pulse_helper,
    run_panoramic_scan_helper,
    run_stuck_recovery_helper,
    run_yield_drill_helper,
)
from embodied_navigation.agent.adapters.s1_patrol_handoff import (
    S1SubgoalKeyframeBuffer,
    build_sandtable_and_revisit_cards,
    handle_s1_verdict_side_effects,
    handle_urgent_wakeup_helper,
    ingest_s2_signage_observations,
    maybe_resume_goto_after_preempt,
    record_s1_signal_helper,
)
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
    "输入为双联图：[左:前视RGB | 右:360°自车居中Ego-BEV(±5m，红圆/橙箭=动态目标与预测位移)]。Prefix B含子目标起点t_0双联图，对比t_0与t_now仅在人员跌倒/受伤/打斗/盗窃/烟火泄漏/物品倾倒等真实险情时设signal=\"ANOMALY\"或\"NEED_INSPECT\"；静态墙/车辆/低净空/常规让行/卡滞一律保持signal=\"NONE\"。",
    "S0/SCAN在GOTO中自动绕行静态墙、停放车辆与路牌（即使GOAL在身后或侧方也会自行掉头）：无动态目标逼近(closing=true且ttc_s<=3.0)且无人员挡路时必须输出CONT，严禁因FWD静态墙/车/牌擅自输出DIAG_LEFT/BACK_LEFT/HOLD打断主路径。",
    "区分逼近冲突与静止阻挡：closing=true且ttc_s<=3.0才短暂HOLD或向safe_m>=0.6扇区让行；静止行人/车辆(v≈0)堵住FWD时优先选observed_free且safe_m>=0.5的DIAG_LEFT/DIAG_RIGHT绕行，避免死锁HOLD。",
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
        backend_curator: Any = None,
        resume_subgoal_on_preempt: bool | None = None,
        max_subgoal_preempt_resumes: int = 4,
        inline_step_ocr: bool = True,
        short_hop_ttl_s: float = 4.5,
        patrol_config: Any = None,
        patrol_deadline_sim_s: float | None = None,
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
        self.short_hop_ttl_s = max(2.0, float(short_hop_ttl_s))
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
        self.patrol_config = patrol_config
        self.patrol_deadline_sim_s = (
            float(patrol_deadline_sim_s) if patrol_deadline_sim_s is not None else None
        )
        self._latest_yaw_rad: float | None = None
        pc = patrol_config
        self.slow_session = AppendOnlySlowBrainSession(
            system_prompt=str(getattr(planner, "system_prompt", "") or ""),
            compaction_threshold_tokens=(pc.slow_brain.compaction_threshold_tokens if pc else 96000),
        )
        self.resume_subgoal_on_preempt = (
            bool(resume_subgoal_on_preempt)
            if resume_subgoal_on_preempt is not None
            else (fast_action_schema in ("direction8", "direction12"))
        )
        self.max_subgoal_preempt_resumes = max(0, int(max_subgoal_preempt_resumes))
        self.inline_step_ocr = bool(inline_step_ocr)
        self._s1_keyframe_buf = S1SubgoalKeyframeBuffer(
            self.frames_dir,
            max_keyframes=(pc.fast_brain.max_keyframes if pc else 4),
            baseline_dist_m=(pc.fast_brain.keyframe_baseline_dist_m if pc else 3.2),
            baseline_yaw_deg=(pc.fast_brain.keyframe_baseline_yaw_deg if pc else 60.0),
        )
        self._inner_loop_resumes = 0
        self._consecutive_boxed_holds = 0
        self._last_measured_pts: np.ndarray | None = None
        self._current_step_index = 0
        self._current_floor_id = "F1"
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
        self._s1_subgoal_done_wakeup = False
        self._last_s1_wakeup_mono = 0.0
        self._last_anomaly_wakeup_xyz: list[float] | None = None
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
        self._curation_lock = threading.Lock()
        self._shared_dispatch_dedup: dict[tuple[str, str], float] = {}
        self._urgent_backend_wakeup = False
        self._last_backend_wakeup_mono = 0.0
        self._backend_memory_notes: list[dict[str, Any]] = []
        self._ingested_backend_note_count = 0
        self.backend_curator = backend_curator
        if self.backend_curator is not None:
            attach_fn = getattr(self.backend_curator, "attach_runner_sinks", None)
            if callable(attach_fn):
                attach_fn(
                    lock=self._curation_lock,
                    ledger=self.curation_ledger,
                    on_finding=self._on_backend_curator_finding,
                    run_dir=self.run_dir,
                    pose_source=self.pose_source,
                    dispatch_dedup_map=self._shared_dispatch_dedup,
                )
        self._subgoal_anchor_image: Path | None = None
        self._subgoal_anchor_epoch: int = 0
        self._s2_subgoal_epoch: int | None = None
        self._subgoal_dispatch_snapshot: dict[str, Any] | None = None
        self._subgoal_start_meta: dict[str, Any] = {}
        self._subgoal_start_mono: float | None = None
        self._subgoal_start_xyz: list[float] | None = None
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
        """委托 `backend_change_curator` 写入慢脑观察物体与关键帧。"""
        ingest_planner_observations_helper(
            self, step, list(robot_xyz), yaw_rad, rgb_path, decision, floor_id=floor_id
        )

    def _execute_memory_recall(self, query: str) -> tuple[dict[str, Any], list[str]]:
        """委托 `backend_change_curator` 执行 `query_memory` 检索。"""
        return execute_memory_recall_helper(self, query)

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

    def request_backend_s2_wakeup(self) -> bool:
        """按 15 s 冷却置位后台策展 S2 紧急唤醒标志。"""
        now = time.monotonic()
        if (now - self._last_backend_wakeup_mono) < 15.0:
            return False
        self._last_backend_wakeup_mono = now
        self._urgent_backend_wakeup = True
        return True

    def _on_backend_curator_finding(self, payload: dict[str, Any]) -> None:
        """接收后台策展器可行动发现并写入记忆队列与派单列表（已持有 `_curation_lock`）。"""
        note = payload.get("memory_note")
        if isinstance(note, dict):
            self._backend_memory_notes.append(note)
            self.request_backend_s2_wakeup()
        disp = payload.get("dispatch_record")
        if isinstance(disp, dict):
            self._dispatch_contacts.append(disp)

    def _drain_backend_memory_notes(self, *, floor_id: str) -> list[dict[str, Any]]:
        """委托 `backend_change_curator` 同步后台发现到记忆并返回近期笔记。"""
        return drain_backend_memory_notes_helper(self, floor_id=floor_id)

    def _reset_subgoal_anchor(self, **kwargs: Any) -> None:
        """委托 `backend_change_curator` 清空并记录 S2 子目标起点快照。"""
        reset_subgoal_anchor_helper(self, **kwargs)

    def _freeze_subgoal_anchor(
        self,
        tail_image: Path,
        obs: dict[str, Any] | None,
        robot_xyz: Sequence[float],
        yaw_rad: float,
        *,
        render_anchor_fn: Callable[[Path, Sequence[float] | None, float, Path], bool] | None = None,
    ) -> None:
        """委托 `backend_change_curator` 冻结当前 S2 子目标锚点双联图。"""
        freeze_subgoal_anchor_helper(
            self,
            tail_image,
            sim_s=extract_observation_sim_time_s(obs),
            robot_xyz=list(robot_xyz),
            yaw_rad=yaw_rad,
            render_anchor_fn=render_anchor_fn,
        )

    def _past_patrol_deadline(self) -> bool:
        """判断是否已达到主动收尾的仿真时间上限（预留 `stop_margin_s` 安全停车）。"""
        if self.patrol_deadline_sim_s is None:
            return False
        obs = waypoint_mailbox.read_observation(self.mailbox)
        return extract_observation_sim_time_s(obs) >= self.patrol_deadline_sim_s

    def _record_s1_signal(self, verdict: FastSelectorVerdict) -> bool:
        """委托 `s1_patrol_handoff.record_s1_signal_helper` 分流记录 S1 信号。"""
        return record_s1_signal_helper(
            self,
            verdict,
            extract_pose_fn=_extract_pose,
            extract_sim_time_fn=extract_observation_sim_time_s,
            mailbox_mod=waypoint_mailbox,
        )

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
        hop_ttl = self.short_hop_ttl_s
        hop_wait = max(1.5, hop_ttl - 0.5)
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
                ttl_s=hop_ttl,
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
                timeout_s=hop_wait,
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
                ttl_s=hop_ttl,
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
                timeout_s=hop_wait,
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
            obs_now = waypoint_mailbox.read_observation(self.mailbox)
            arb_verdict, arb_tag = handle_s1_verdict_side_effects(
                verdict=verdict,
                active_goto=active_goto,
                resume_subgoal_on_preempt=self.resume_subgoal_on_preempt,
                pose_now=_extract_pose(obs_now, self.pose_source),
                sim_time_s=extract_observation_sim_time_s(obs_now),
                floor_id=self._current_floor_id,
                rgb_path=self._last_fast_rgb_path,
                keyframe_buf=self._s1_keyframe_buf,
                ledger=self.curation_ledger,
                curation_lock=self._curation_lock,
                curator=self.backend_curator,
                dynamic_tracks_body=self._latest_dynamic_tracks_body,
                action_feasibility=self._latest_action_feasibility,
                measured_points_xyz=self._last_measured_pts,
                static_grid=self._latest_static_grid,
                nearby_track_dist_m=(self.patrol_config.fast_brain.nearby_track_dist_m if self.patrol_config else 2.4),
                nearby_track_max_bearing_deg=(self.patrol_config.fast_brain.nearby_track_max_bearing_deg if self.patrol_config else 100.0),
            )
            if arb_tag == "suppressed_false_static_hold":
                self._consec_preempt_hits = 0
                self._consecutive_boxed_holds = 0
                return None
            if not self.enable_fast_preemption:
                return None
            if arb_verdict.direction_act is not None:
                is_preempt_verdict = (
                    arb_verdict.direction_act not in ("CONT", "FWD")
                    or (arb_verdict.playbook_id in _PREEMPT_PLAYBOOKS and arb_verdict.risk >= 2)
                )
                is_continue_verdict = arb_verdict.direction_act in ("CONT", "FWD") and not is_preempt_verdict
            else:
                is_preempt_verdict = arb_verdict.playbook_id in _PREEMPT_PLAYBOOKS and arb_verdict.risk >= 2
                is_continue_verdict = arb_verdict.playbook_id in ("CONT", "NOOP")

            if is_preempt_verdict:
                self._consec_preempt_hits += 1
            elif is_continue_verdict:
                self._consec_preempt_hits = 0
                self._consecutive_boxed_holds = 0

            if (
                self._consec_preempt_hits >= (1 if arb_verdict.risk >= 3 else self.preemption_min_hits)
                and is_preempt_verdict
                and (now - self._last_preempt_time) >= self.preemption_cooldown_s
            ):
                res = self._execute_preemption(run_id, arb_verdict, active_goto=active_goto)
                res["verdict"] = arb_verdict
                res["arb_tag"] = arb_tag
                return res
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
        resume_goal_xyz: Sequence[float] | None = None,
        abort_on_deadline: bool = True,
    ) -> dict[str, Any]:
        """等待指定序号动作回执；运动中按 `fast_selector_hz` 泵送快选，非唤醒避让后留在内环续走原目标。"""
        cursor = waypoint_mailbox.ReceiptCursor(self.mailbox)
        deadline = time.monotonic() + float(timeout_s)
        period_s = 1.0 / self.fast_selector_hz
        last_pump = 0.0
        resume_count = 0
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
                    if self.resume_subgoal_on_preempt and resume_goal_xyz is not None:
                        resumed, seq, resume_count, done_res = maybe_resume_goto_after_preempt(
                            runner=self, preempt_res=preempt_res, seq=seq, run_id=run_id,
                            deadline=deadline, resume_count=resume_count, resume_goal_xyz=resume_goal_xyz,
                            extract_pose_fn=_extract_pose, mailbox_mod=waypoint_mailbox,
                        )
                        if done_res is not None:
                            return done_res
                        if resumed:
                            continue
                    return preempt_res
                wake_res = handle_urgent_wakeup_helper(
                    self, run_id, mailbox_mod=waypoint_mailbox, abort_on_deadline=abort_on_deadline
                )
                if wake_res is not None:
                    return wake_res
            elif abort_on_deadline and self._past_patrol_deadline():
                wake_res = handle_urgent_wakeup_helper(
                    self, run_id, mailbox_mod=waypoint_mailbox, abort_on_deadline=True, only_deadline=True
                )
                if wake_res is not None:
                    return wake_res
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
        raw_rgb = resolve_latest_live_rgb(self.capture_dir, fallback_rgb)
        if raw_rgb is None:
            return
        self._last_fast_rgb_path = str(raw_rgb)
        self._fast_frame_seq += 1
        dst = self.frames_dir / f"fast_{self._fast_frame_seq:04d}.jpg"
        resized = _resize_rgb_for_fast_selector(raw_rgb, dst)
        if resized is None:
            return
        stamp_ns = time.monotonic_ns()
        raw_grid = load_static_grid_for_floor(
            self.run_dir,
            robot_xyz[2],
            active_chart_npz=self._active_chart_npz,
        )
        all_pts, all_stamps = load_measured_map_points_and_stamps(self.run_dir)
        pts_stamp_ns: int | None = None
        if all_pts.shape[0] > 0 and all_stamps.shape[0] == all_pts.shape[0]:
            pts_stamp_ns = int(np.max(all_stamps))
            recent_pts = all_pts[all_stamps >= (pts_stamp_ns - 600_000_000)]
        else:
            recent_pts = np.zeros((0, 3), dtype=np.float64)
        pc = self.patrol_config
        grid = sanitize_static_grid_with_live_points(
            raw_grid,
            all_pts,
            all_stamps,
            robot_xyz=robot_xyz,
            recent_window_s=(pc.perception_and_curator.scrub_recent_window_s if pc else 1.8),
            max_scrub_radius_m=(pc.perception_and_curator.scrub_max_radius_m if pc else 6.0),
            near_blind_radius_m=(pc.perception_and_curator.near_blind_radius_m if pc else 1.65),
        )
        self._latest_static_grid = grid
        self._last_measured_pts = recent_pts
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
        def _render_dispatch_anchor(sr: Path, sx: Sequence[float] | None, sy: float, out_tmp: Path) -> bool:
            res = render_ego_bev_and_composite(
                grid=grid, overlays=overlays, robot_xyz=list(sx) if sx is not None else robot_xyz, yaw_rad=sy,
                bev_out_path=self.frames_dir / ".anchor_bev.tmp.jpg", front_rgb_path=sr, composite_out_path=out_tmp,
                robot_state=self._current_robot_state, goal_xyz_m=self._current_goal_xyz,
                turning_circle_safe=self._last_turning_circle_safe,
            )
            return res.composite_image_path is not None and Path(res.composite_image_path).is_file()

        self._freeze_subgoal_anchor(tail_image, obs, robot_xyz, yaw_rad, render_anchor_fn=_render_dispatch_anchor)
        has_anchor = (
            self._subgoal_anchor_image is not None and self._subgoal_anchor_image.is_file()
        )
        prefix_imgs: tuple[Path, ...] = (
            (self._subgoal_anchor_image,)
            if has_anchor and self._subgoal_anchor_image is not None
            else (() if self.enable_fast_preemption else tuple(self._prefix_images))
        )
        prefix_rev = self._subgoal_anchor_epoch if has_anchor else 1
        submap_summary = dict(br_res.to_stable_submap_summary())
        if self._subgoal_start_meta:
            submap_summary["subgoal_start"] = dict(self._subgoal_start_meta)
        elapsed_s = (
            max(0.0, time.monotonic() - self._subgoal_start_mono)
            if self._subgoal_start_mono is not None
            else 0.0
        )
        disp_m = (
            math.dist(robot_xyz, self._subgoal_start_xyz)
            if self._subgoal_start_xyz is not None
            else 0.0
        )
        action_progress = {
            "elapsed_s": round(elapsed_s, 2),
            "disp_from_start_m": round(disp_m, 3),
        }
        bundle = self.context_builder.build_bundle(
            topology_summary={"floors": ["F1", "F2"] if self.two_floor_explore else ["F1"], "task": self.task_instruction},
            submap_summary=submap_summary,
            prefix_b_images=prefix_imgs,
            delta_tail_image=tail_image,
            probe_signal=br_res.probe_signal,
            track_deltas=(bev_obs.dynamic_tracks_body or br_res.track_records),
            action_progress=action_progress,
            prefix_revision=prefix_rev,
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
        """委托 `patrol_recovery.run_yield_drill_helper` 执行有界让行演练。"""
        return run_yield_drill_helper(self, run_id)

    def _run_maneuver_pulse(
        self,
        run_id: str,
        *,
        forward: float,
        yaw_rate: float,
        duration_s: float,
        pump_fast: bool = True,
    ) -> dict[str, Any]:
        """委托 `patrol_recovery.run_maneuver_pulse_helper` 下发有界机动脉冲。"""
        return run_maneuver_pulse_helper(
            self, run_id, forward=forward, yaw_rate=yaw_rate, duration_s=duration_s, pump_fast=pump_fast
        )

    def _align_yaw(self, run_id: str, target_yaw: float, *, max_pulses: int = 24) -> bool:
        """委托 `patrol_recovery.align_yaw_helper` 对准目标偏航角。"""
        return align_yaw_helper(self, run_id, target_yaw, max_pulses=max_pulses)

    def _run_panoramic_scan(self, run_id: str, *, steps: int = 6, step_deg: float = 60.0) -> int:
        """委托 `patrol_recovery.run_panoramic_scan_helper` 执行原地分段旋转。"""
        return run_panoramic_scan_helper(self, run_id, steps=steps, step_deg=step_deg)

    def _run_stuck_recovery(self, run_id: str, step: int) -> dict[str, Any]:
        """委托 `patrol_recovery.run_stuck_recovery_helper` 执行脱困脉冲。"""
        return run_stuck_recovery_helper(self, run_id, step)

    def _climb_stairs_to_floor2(
        self,
        run_id: str,
        origin_xyz: list[float],
    ) -> dict[str, Any]:
        """委托 `patrol_recovery.climb_stairs_to_floor2_helper` 爬升至二楼。"""
        return climb_stairs_to_floor2_helper(self, run_id, origin_xyz)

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
        backend_curator_stats: dict[str, Any] | None = None

        try:
            if self.backend_curator is not None:
                self.backend_curator.start()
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
                if self._past_patrol_deadline():
                    terminal_status = "patrol_time_budget"
                    break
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
                self._latest_yaw_rad = yaw_rad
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

                self._current_step_index = step
                self._current_floor_id = "F2" if reached_floor2 else "F1"
                # 云端 VLM OCR 识字（inline_step_ocr=False 时改由 S2 signage_texts + 后台策展读取）
                if self.inline_step_ocr and self.ocr_backend is not None and rgb_path:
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
                backend_notes = self._drain_backend_memory_notes(
                    floor_id=("F2" if reached_floor2 else "F1")
                )
                self._urgent_backend_wakeup = False
                dynamic_events = [
                    *[{"kind": "s1_signal", **sig} for sig in delivered_signals],
                    *backend_notes,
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
                if any(n.get("request_safety_hold") for n in backend_notes):
                    effective_feedback = f"{effective_feedback}; backend_safety_hold_requested=true"
                s1_captions, s1_kf_paths = self._s1_keyframe_buf.drain_handoff()
                s2_sim_now = extract_observation_sim_time_s(waypoint_mailbox.read_observation(self.mailbox))
                sandtable_map_path, revisit_cards, revisit_imgs = build_sandtable_and_revisit_cards(
                    run_dir=self.run_dir,
                    frames_dir=self.frames_dir,
                    step=step,
                    robot_xyz=robot_xyz,
                    yaw_rad=yaw_rad,
                    sim_time_s=s2_sim_now,
                    floor_id=self._current_floor_id,
                    visited_xyz=self._visited_xyz,
                    ledger=self.curation_ledger,
                    anchor_index=self.anchor_index,
                    active_chart_npz=self._active_chart_npz,
                    fallback_local_map_path=local_map_path,
                    static_grid=self._latest_static_grid,
                )
                extra_s2_imgs = [*revisit_imgs, *self._last_recall_images]
                is_opencode_planner = isinstance(self.planner, OpenCodeTaskPlanner)
                if not is_opencode_planner:
                    self.slow_session.append_user_turn(
                        f"step={step} xyz={[round(v, 2) for v in robot_xyz]} "
                        f"yaw_deg={round(math.degrees(yaw_rad), 1)} "
                        f"travel_m={round(eff_travel_m, 2)} feedback={effective_feedback[:200]}"
                    )
                decide_kw: dict[str, Any] = {
                    "task_instruction": self.task_instruction,
                    "step_index": step,
                    "robot_xyz": robot_xyz,
                    "yaw_rad": yaw_rad,
                    "candidates": candidates,
                    "memory_l0": self.memory.l0_global_topology(),
                    "target_label": self.target_label,
                    "stop_radius_m": self.stop_radius_m,
                    "estimated_travel_m": eff_travel_m,
                    "last_feedback": effective_feedback,
                    "tool_recall_result": self._last_recall_result,
                    "rgb_path": rgb_path,
                    "local_map_path": sandtable_map_path,
                    "extra_rgb_paths": extra_s2_imgs,
                    "recent_history": self._recent_history[-6:],
                    "signage_ocr_notes": self._signage_ocr_notes[-8:],
                    "dynamic_events": dynamic_events,
                    "sector_clearance_m": self._latest_sector_clearance,
                }
                if is_opencode_planner:
                    decide_kw.update(
                        {
                            "s1_enroute_keyframes": s1_captions,
                            "s1_keyframe_paths": s1_kf_paths,
                            "revisit_state_cards": revisit_cards,
                            "slow_session": self.slow_session,
                            "compaction_summary": f"step={step} floor={self._current_floor_id} travel={eff_travel_m:.1f}m signs={len(self._signage_ocr_notes)}",
                        }
                    )
                decision = self.planner.decide(**decide_kw)
                self._ingest_planner_observations(
                    step,
                    robot_xyz,
                    yaw_rad,
                    rgb_path,
                    decision,
                    floor_id=self._current_floor_id,
                )
                ingest_s2_signage_observations(
                    self,
                    decision,
                    step=step,
                    robot_xyz=robot_xyz,
                    yaw_rad=yaw_rad,
                    rgb_path=rgb_path,
                    floor_id=self._current_floor_id,
                    ocr_events=ocr_events,
                )
                with self._curation_lock:
                    ingest_s2_curation_and_intent(
                        self,
                        decision,
                        step=step,
                        sim_time_s=extract_observation_sim_time_s(waypoint_mailbox.read_observation(self.mailbox)),
                        robot_xyz=robot_xyz,
                        floor_id=self._current_floor_id,
                    )
                # 单步内至多执行 1 次真实 query_memory 召回，随后立即再决策一次。
                if decision.action == "query_memory":
                    recall, recall_imgs = self._execute_memory_recall(decision.query or self.target_label or "")
                    self._last_recall_result = recall
                    self._last_recall_images = recall_imgs
                    if not is_opencode_planner:
                        self.slow_session.append_assistant_and_tool_results(
                            {"role": "assistant", "content": json.dumps(decision.to_dict(), ensure_ascii=False)},
                            [{"role": "tool", "name": "query_memory", "content": json.dumps(recall, ensure_ascii=False)[:1200]}],
                        )
                    decide_kw["last_feedback"] = f"query_memory({decision.query or self.target_label}) completed"
                    decide_kw["tool_recall_result"] = self._last_recall_result
                    decide_kw["extra_rgb_paths"] = [*revisit_imgs, *self._last_recall_images]
                    decision = self.planner.decide(**decide_kw)
                if delivered_signals:
                    consumed_ids = {id(item) for item in delivered_signals}
                    self._pending_s1_signals = [
                        item for item in self._pending_s1_signals if id(item) not in consumed_ids
                    ]
                if not self._pending_s1_signals:
                    self._urgent_s1_wakeup = False
                    self._s1_subgoal_done_wakeup = False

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
                        if not is_opencode_planner:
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

                if not is_opencode_planner:
                    self.slow_session.append_assistant_and_tool_results(
                        {"role": "assistant", "content": json.dumps(decision.to_dict(), ensure_ascii=False)}
                    )
                    dec_usage = getattr(decision, "usage", None)
                    if isinstance(dec_usage, dict):
                        self.slow_session.record_usage(
                            prompt_tokens=dec_usage.get("prompt_tokens"),
                            cache_hit_tokens=dec_usage.get("cache_hit_tokens"),
                        )

                s2_sim = extract_observation_sim_time_s(waypoint_mailbox.read_observation(self.mailbox))
                goto_goal_xyz: list[float] | None = None
                goto_label = ""
                if decision.action == "goto_candidate" and decision.target_id in cand_map:
                    cand = cand_map[decision.target_id]
                    raw_g = cand.get("goal_xyz_m") or [*cand.get("xy", (robot_xyz[0], robot_xyz[1])), robot_xyz[2]]
                    goto_goal_xyz = [float(raw_g[0]), float(raw_g[1]), float(raw_g[2])]
                    goto_label = str(decision.target_id)
                elif decision.action == "goto_xyz" and decision.xyz is not None and len(decision.xyz) == 3:
                    goto_goal_xyz = [float(decision.xyz[0]), float(decision.xyz[1]), float(decision.xyz[2])]
                    goto_label = "XYZ"
                if goto_goal_xyz is not None:
                    self._current_robot_state = f"GOTO_{goto_label}"
                    self._current_goal_xyz = list(goto_goal_xyz)
                    self.slow_session.update_intent_context(
                        mission_mode="NAVIGATE",
                        goal_rel_m=self._relative_goal_body(robot_xyz, yaw_rad, goto_goal_xyz),
                        target_hint=self.target_label or decision.target_label or "",
                    )
                    self._consec_preempt_hits = 0
                    self._consecutive_boxed_holds = 0
                    self._s1_subgoal_done_wakeup = False
                    self._action_epoch += 1
                    self._s1_keyframe_buf.reset(step_index=step, start_xyz=robot_xyz, start_yaw_rad=yaw_rad, start_sim_s=s2_sim)
                    self._reset_subgoal_anchor(s2_epoch=self._action_epoch, dispatch_rgb=rgb_path, robot_xyz=robot_xyz, yaw_rad=yaw_rad, sim_s=s2_sim)
                    if (fp := self.bridge.fast_probe) is not None: fp.reset_stuck_timer(time.monotonic_ns(), robot_xyz, yaw_rad)
                    req = waypoint_mailbox.submit(self.mailbox, action="goto", goal=goto_goal_xyz, ttl_s=min(120.0, self.step_timeout_s), pose_source=self.pose_source, run_id=run_id, extra={"action_epoch": self._action_epoch})
                    accepted_goals += 1
                    res = self._wait_for_action(int(req["seq"]), run_id, timeout_s=self.step_timeout_s, pump_fast_selector=True, fallback_rgb=rgb_path, allow_preemption=True, resume_goal_xyz=goto_goal_xyz)
                    self._current_robot_state = "IDLE_NO_GOAL"
                    self._current_goal_xyz = None
                    self.slow_session.update_intent_context(clear_goal=True)
                    if res.get("status") == "patrol_time_budget":
                        terminal_status = "patrol_time_budget"
                        step_logs.append({"step": step, "floor": "F2" if reached_floor2 else "F1", "robot_xyz": [round(v, 3) for v in robot_xyz], "yaw_deg": round(math.degrees(yaw_rad), 1), "travel_m": round(eff_travel_m, 2), "action": decision.action, "target_id": decision.target_id, "reason": decision.reason, "planner_latency_ms": round(decision.latency_ms, 1), "exec": {"seq": req["seq"], "status": "patrol_time_budget", "success": False, "reason": res.get("reason")}})
                        break
                    end_pair = _extract_pose(waypoint_mailbox.read_observation(self.mailbox), self.pose_source)
                    leg_disp = math.dist(robot_xyz[:2], end_pair[0][:2]) if end_pair else 0.0
                    min_prog = self.patrol_config.motion.progress_min_disp_m if self.patrol_config else 0.60
                    if res.get("success"):
                        reached_goals += 1
                    elif res.get("status") == "timeout" and leg_disp >= min_prog:
                        res = dict(res, status="progressed", reason=f"progressed_{leg_disp:.2f}m")
                    elif not res.get("preempted"):
                        if goto_label != "XYZ":
                            self._blacklist[goto_label] = step + 3
                        self._run_stuck_recovery(run_id, step)
                    g_round = [round(v, 3) for v in goto_goal_xyz]
                    exec_info = {"seq": req["seq"], ("target_id" if goto_label != "XYZ" else "goal_xyz"): (goto_label if goto_label != "XYZ" else g_round), "status": res.get("status"), "success": bool(res.get("success")), "reason": res.get("reason")}
                    last_feedback = f"goto {goto_label if goto_label != 'XYZ' else g_round} -> {res.get('status')} ({res.get('reason')}); travel={eff_travel_m:.1f}m floor={'F2' if reached_floor2 else 'F1'}"
                elif decision.action == "scan":
                    if self.patrol_deadline_sim_s is not None and s2_sim >= self.patrol_deadline_sim_s - 5.0:
                        terminal_status = "patrol_time_budget"
                        break
                    self._action_epoch += 1
                    self._reset_subgoal_anchor(s2_epoch=self._action_epoch, dispatch_rgb=rgb_path, robot_xyz=robot_xyz, yaw_rad=yaw_rad, sim_s=s2_sim)
                    self.slow_session.update_intent_context(mission_mode="SCAN_ROOM", clear_goal=True)
                    self._update_mode_progress(yaw_rad)
                    ok_cnt = self._run_panoramic_scan(run_id, steps=1, step_deg=45.0)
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
                    self._action_epoch += 1
                    self._reset_subgoal_anchor(s2_epoch=self._action_epoch, dispatch_rgb=rgb_path, robot_xyz=robot_xyz, yaw_rad=yaw_rad, sim_s=s2_sim)
                    e = exec_info = execute_patrol_self_recovery(self, run_id, step, decision.recovery_strategy)
                    last_feedback = f"self_recover({e['strategy']},{e['chosen_sector']}) -> {e['status']}"
                else:
                    last_feedback = f"{decision.action} ({decision.reason})"
                if decision.action in ("scan", "maneuver", "self_recover") and self._past_patrol_deadline():
                    terminal_status = "patrol_time_budget"
                    step_logs.append({"step": step, "floor": "F2" if reached_floor2 else "F1", "robot_xyz": [round(v, 3) for v in robot_xyz], "yaw_deg": round(math.degrees(yaw_rad), 1), "travel_m": round(eff_travel_m, 2), "action": decision.action, "target_id": decision.target_id, "reason": decision.reason, "planner_latency_ms": round(decision.latency_ms, 1), "exec": exec_info})
                    break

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
            if self.backend_curator is not None:
                backend_curator_stats = self.backend_curator.flush_and_close(timeout_s=15.0)

        with self._curation_lock:
            curation_snapshot = self.curation_ledger.query_events(max_results=50)
            dispatch_snapshot = list(self._dispatch_contacts)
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
            "backend_curator_stats": backend_curator_stats,
            "curation_events": curation_snapshot,
            "dispatch_contacts": dispatch_snapshot,
            "preemption_events": list(self._preemption_events),
            "s1_inner_loop_resumes": self._inner_loop_resumes,
            "s1_keyframe_digests": self._s1_keyframe_buf.export_episode_digests(),
            "slow_session": self.slow_session.stats(),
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
        """委托 `patrol_recovery.filter_exploration_candidates_helper` 过滤候选。"""
        return filter_exploration_candidates_helper(self, candidates, robot_xyz, step)


__all__ = ["Phase5EmbodiedLiveRunner"]
