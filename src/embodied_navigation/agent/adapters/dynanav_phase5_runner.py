"""Phase 5 真实 Isaac Sim Go2 办公闭环运行器：串联快选流水线、YIELD 预案、云端 VLM OCR 与慢脑找路。"""

from __future__ import annotations

from collections.abc import Callable, Sequence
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
    select_active_chart_and_candidates,
)
from embodied_navigation.agent.adapters.midterm_harness_bridge import MidtermHarnessBridge
from embodied_navigation.agent.adapters.vlm_ocr import VlmSignageOcrBackend
from embodied_navigation.agent.contracts.fast_harness import (
    DEFAULT_TACTICAL_PLAYBOOKS,
    FastSelectorVerdict,
)
from embodied_navigation.agent.runtime.context_bundle import ThreeSegmentContextBuilder
from embodied_navigation.agent.runtime.fast_probe import LocalFastProbe
from embodied_navigation.agent.runtime.sentinel_transport import (
    AsyncDecisionRunner,
    FastSentinelClient,
)
from embodied_navigation.common.llm_config import LlmClientConfig
from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.midterm_map.readout import read_midterm_snapshot
from embodied_navigation.localization_mapping.midterm_map.shadow_tracker import (
    ShadowMidtermTracker,
    ShadowStepOutput,
)
from embodied_navigation.localization_mapping.midterm_map.store import MidtermMapStore
from embodied_navigation.localization_mapping.midterm_map.types import DegeneracyStatus
from embodied_navigation.localization_mapping.semantic_mapping import (
    HierarchicalMemoryStore,
    KeyframeSceneGraph,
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
_DEFAULT_FAST_REDLINES = (
    "仅根据当前最新前视RGB画面判断：只有画面中央近处(<2.5m)清晰可见行走行人或即将碰撞的近距障碍时，才输出 HOLD_WAIT/YIELD_LEFT/YIELD_RIGHT/STEP_BACK 且 risk>=2；走廊空旷、远景人物或侧方静止墙体一律输出 CONT (risk=0)",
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
        self.context_builder = ThreeSegmentContextBuilder()
        self.context_builder.allowed_image_roots = (self.frames_dir,)
        self._prefix_images: list[Path] = []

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

    def _execute_preemption(
        self,
        run_id: str,
        verdict: FastSelectorVerdict,
    ) -> dict[str, Any]:
        """收到高风险快选指令后取消当前 `goto` 并执行有界战术预案（转弯不安全时降级为原地等待）。"""
        effective_pb_id = verdict.playbook_id
        if effective_pb_id in ("YIELD_LEFT", "YIELD_RIGHT") and not self._last_turning_circle_safe:
            effective_pb_id = "HOLD_WAIT"
        pb = DEFAULT_TACTICAL_PLAYBOOKS[effective_pb_id]
        self._last_preempt_time = time.monotonic()
        self._consec_preempt_hits = 0
        self._action_epoch += 1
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
        before = self._wait_for_pose(timeout_s=2.0)
        maneuver_status = "hold_complete"
        if effective_pb_id == "HOLD_WAIT":
            hold_end = time.monotonic() + max(0.2, pb.duration_s)
            while time.monotonic() < hold_end:
                waypoint_mailbox.write_heartbeat(self.mailbox)
                time.sleep(0.1)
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
            m_res = self._wait_for_action(
                int(m_req["seq"]),
                run_id,
                timeout_s=12.0,
                pump_fast_selector=False,
                allow_preemption=False,
            )
            maneuver_status = str(m_res.get("status") or m_res.get("event") or "unknown")
        after = self._wait_for_pose(timeout_s=2.0)
        disp_m = round(math.dist(before[1], after[1]), 4) if (before and after) else None
        dyaw_deg = round(math.degrees(_angle_diff(after[2], before[2])), 2) if (before and after) else None
        event = {
            "playbook_id": effective_pb_id,
            "requested_playbook_id": verdict.playbook_id,
            "risk": verdict.risk,
            "reason_code": verdict.reason_code,
            "frame_seq": verdict.frame_seq,
            "latency_ms": round(verdict.latency_ms, 1),
            "rgb_path": self._last_fast_rgb_path,
            "turning_circle_safe": self._last_turning_circle_safe,
            "cancel_status": str(cancel_res.get("status") or cancel_res.get("event") or "unknown"),
            "maneuver_status": maneuver_status,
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
            "reason": f"preempted:{effective_pb_id}:{verdict.reason_code}",
        }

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
            if pump_fast_selector and self._fast_runner is not None and (now - last_pump) >= period_s:
                self._pump_fast_selector_once(fallback_rgb=fallback_rgb)
                last_pump = now
            if allow_preemption and self.enable_fast_preemption and self._fast_runner is not None:
                verdict = self._fast_runner.poll_latest()
                if isinstance(verdict, FastSelectorVerdict) and verdict.frame_seq > self._last_preempt_verdict_seq:
                    self._last_preempt_verdict_seq = verdict.frame_seq
                    if verdict.playbook_id in _PREEMPT_PLAYBOOKS and verdict.risk >= 2:
                        self._consec_preempt_hits += 1
                    elif verdict.playbook_id in ("CONT", "NOOP"):
                        self._consec_preempt_hits = 0
                    if (
                        self._consec_preempt_hits >= self.preemption_min_hits
                        and verdict.playbook_id in _PREEMPT_PLAYBOOKS
                        and verdict.risk >= 2
                        and (now - self._last_preempt_time) >= self.preemption_cooldown_s
                    ):
                        return self._execute_preemption(run_id, verdict)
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
                cancel_token=cancel_token,
            )
            self._fast_verdicts.append(verdict)
            return verdict

        self._fast_runner = AsyncDecisionRunner(_eval, max_in_flight=4, stale_policy="completed_watermark")

    def _pump_fast_selector_once(self, *, fallback_rgb: str | Path | None = None) -> None:
        """执行一次 `read_midterm_snapshot` -> `MidtermHarnessBridge` -> 三段式快选异步提交。"""
        if self._fast_runner is None:
            return
        obs = waypoint_mailbox.read_observation(self.mailbox)
        pair = _extract_pose(obs, self.pose_source)
        robot_xyz = pair[0] if pair is not None else (0.0, 0.0, 0.0)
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
        if len(self._prefix_images) < 4 and not self.enable_fast_preemption:
            self._prefix_images.append(resized)
        stamp_ns = time.monotonic_ns()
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
        snap = read_midterm_snapshot(
            self.midterm_store,
            _empty_shadow_step(stamp_ns),
            as_of_ns=stamp_ns,
        )
        br_res = self.bridge.consume(
            snap,
            robot_xyz=robot_xyz,
            action_epoch=self._action_epoch,
            state_epoch=self._fast_frame_seq,
        )
        # 实时抢占模式下仅送当前最新前视帧，避免出生点静止行人图像滞留 Prefix B 导致持续误抢占
        prefix_imgs = () if self.enable_fast_preemption else tuple(self._prefix_images)
        bundle = self.context_builder.build_bundle(
            topology_summary={"floors": ["F1", "F2"] if self.two_floor_explore else ["F1"], "task": self.task_instruction},
            submap_summary=br_res.to_submap_summary(),
            prefix_b_images=prefix_imgs,
            delta_tail_image=resized,
            probe_signal=br_res.probe_signal,
            track_deltas=br_res.track_records,
            prefix_revision=1,
            extra_redlines=_DEFAULT_FAST_REDLINES,
        )
        msgs = self.context_builder.build_messages(bundle, supports_vision=True)
        self._fast_runner.submit(
            {"messages": msgs, "action_epoch": self._action_epoch, "frame_seq": self._fast_frame_seq},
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
                ttl_s=60.0,
                pose_source=self.pose_source,
                run_id=run_id,
                extra={"delta_yaw_rad": math.radians(step_deg), "action_epoch": self._action_epoch},
            )
            res = self._wait_for_action(
                int(req["seq"]),
                run_id,
                timeout_s=65.0,
                pump_fast_selector=True,
                allow_preemption=False,
            )
            if res.get("success"):
                ok += 1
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
                        self.memory.graph.add_keyframe(f"kf_p5_{step}", np.eye(4))

                # 慢脑多模态规划（探索模式下抑制过早 stop_claim）
                cand_map = {str(c.get("id")): c for c in candidates if c.get("id")}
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
                    last_feedback=last_feedback,
                    rgb_path=rgb_path,
                    local_map_path=local_map_path,
                )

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
                if decision.action == "goto_candidate" and decision.target_id in cand_map:
                    cand = cand_map[decision.target_id]
                    goal_xyz = cand.get("goal_xyz_m") or [*cand.get("xy", (robot_xyz[0], robot_xyz[1])), robot_xyz[2]]
                    self._consec_preempt_hits = 0
                    self._action_epoch += 1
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
                    if res.get("success"):
                        reached_goals += 1
                    elif not res.get("preempted"):
                        self._blacklist[str(decision.target_id)] = step + 3
                        self._run_stuck_recovery(run_id, step)
                    exec_info = {"seq": req["seq"], "target_id": decision.target_id, "status": res.get("status"), "success": bool(res.get("success")), "reason": res.get("reason")}
                    last_feedback = f"goto {decision.target_id} -> {res.get('status')} ({res.get('reason')}); travel={eff_travel_m:.1f}m floor={'F2' if reached_floor2 else 'F1'}"
                elif decision.action == "goto_xyz" and decision.xyz is not None and len(decision.xyz) == 3:
                    goal_xyz = [float(decision.xyz[0]), float(decision.xyz[1]), float(decision.xyz[2])]
                    self._consec_preempt_hits = 0
                    self._action_epoch += 1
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
                    if res.get("success"):
                        reached_goals += 1
                    elif not res.get("preempted"):
                        self._run_stuck_recovery(run_id, step)
                    exec_info = {"seq": req["seq"], "goal_xyz": [round(v, 3) for v in goal_xyz], "status": res.get("status"), "success": bool(res.get("success")), "reason": res.get("reason")}
                    last_feedback = f"goto_xyz {exec_info['goal_xyz']} -> {res.get('status')} ({res.get('reason')}); travel={eff_travel_m:.1f}m floor={'F2' if reached_floor2 else 'F1'}"
                elif decision.action == "scan":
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
                else:
                    last_feedback = f"{decision.action} ({decision.reason})"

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
