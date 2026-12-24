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

    def _wait_for_action(
        self,
        seq: int,
        run_id: str,
        *,
        timeout_s: float,
        pump_fast_selector: bool = False,
        fallback_rgb: str | Path | None = None,
    ) -> dict[str, Any]:
        """等待指定序号动作回执；运动中按 `fast_selector_hz` 泵送云端快选流水线。"""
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
        self._fast_frame_seq += 1
        dst = self.frames_dir / f"fast_{self._fast_frame_seq:04d}.jpg"
        resized = _resize_rgb_for_fast_selector(raw_rgb, dst)
        if resized is None:
            return
        if len(self._prefix_images) < 4:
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
        bundle = self.context_builder.build_bundle(
            topology_summary={"floors": ["F1"], "task": self.task_instruction},
            submap_summary=br_res.to_submap_summary(),
            prefix_b_images=tuple(self._prefix_images),
            delta_tail_image=resized,
            probe_signal=br_res.probe_signal,
            track_deltas=br_res.track_records,
            prefix_revision=1,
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

    def run(self, *, max_steps: int = 5) -> dict[str, Any]:
        """执行完整 Phase 5 实走闭环并原子写入 `phase5_live_report.json`。"""
        t_start = time.monotonic()
        run_id = waypoint_mailbox.run_id_for(self.mailbox) or ""
        self._ensure_fast_runner()
        step_logs: list[dict[str, Any]] = []
        ocr_events: list[dict[str, Any]] = []
        yield_drill: dict[str, Any] | None = None
        stop_receipt: dict[str, Any] | None = None
        terminal_status = "max_steps_reached"
        prev_xyz: list[float] | None = None
        total_travel_m = 0.0
        accepted_goals = 0
        reached_goals = 0
        last_feedback = "Phase 5 live episode started."

        try:
            if self.run_yield_drill:
                yield_drill = self._run_yield_drill(run_id)
                last_feedback = f"YIELD_LEFT drill status={yield_drill['status']} disp={yield_drill['displacement_m']}m"

            for step in range(1, max(1, int(max_steps)) + 1):
                pose_info = self._wait_for_pose(timeout_s=15.0)
                if pose_info is None:
                    terminal_status = "pose_unavailable"
                    break
                _, robot_xyz, yaw_rad = pose_info
                if prev_xyz is not None:
                    total_travel_m += math.dist(robot_xyz, prev_xyz)
                prev_xyz = list(robot_xyz)

                snap = self._capture_snapshot(f"phase5_step_{step:03d}")
                if isinstance(snap, dict) and snap.get("error"):
                    step_logs.append({"step": step, "status": "snapshot_error", "error": snap.get("error")})
                    last_feedback = f"snapshot error: {snap.get('error')}"
                    continue
                rgb_path = snap.get("products", {}).get("rgb")
                local_map_path, candidates = select_active_chart_and_candidates(snap, robot_xyz[2])

                # 云端 VLM OCR 识字（零本地 OCR 依赖）
                if self.ocr_backend is not None and rgb_path:
                    t_ocr = time.perf_counter()
                    det = self.ocr_backend.read_text(rgb_path)
                    ocr_ms = (time.perf_counter() - t_ocr) * 1000.0
                    ocr_events.append({
                        "step": step,
                        "latency_ms": round(ocr_ms, 1),
                        "text": det.text,
                        "confidence": round(det.confidence, 3),
                    })
                    if det.text:
                        self.memory.graph.add_keyframe(f"kf_p5_{step}", np.eye(4))

                # 慢脑多模态规划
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
                    estimated_travel_m=total_travel_m,
                    last_feedback=last_feedback,
                    rgb_path=rgb_path,
                    local_map_path=local_map_path,
                )

                exec_info: dict[str, Any] = {"status": decision.action}
                if decision.action == "stop_claim":
                    terminal_status = "stop_claim"
                    step_logs.append({"step": step, "action": decision.action, "reason": decision.reason, "exec": exec_info})
                    break
                if decision.action == "goto_candidate" and decision.target_id in cand_map:
                    cand = cand_map[decision.target_id]
                    goal_xyz = cand.get("goal_xyz_m") or [*cand.get("xy", (robot_xyz[0], robot_xyz[1])), robot_xyz[2]]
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
                    )
                    if res.get("success"):
                        reached_goals += 1
                    exec_info = {"seq": req["seq"], "target_id": decision.target_id, "status": res.get("status"), "success": bool(res.get("success")), "reason": res.get("reason")}
                    last_feedback = f"goto {decision.target_id} -> {res.get('status')} ({res.get('reason')})"
                elif decision.action == "goto_xyz" and decision.xyz is not None and len(decision.xyz) == 3:
                    goal_xyz = [float(decision.xyz[0]), float(decision.xyz[1]), float(decision.xyz[2])]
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
                    )
                    if res.get("success"):
                        reached_goals += 1
                    exec_info = {"seq": req["seq"], "goal_xyz": [round(v, 3) for v in goal_xyz], "status": res.get("status"), "success": bool(res.get("success")), "reason": res.get("reason")}
                    last_feedback = f"goto_xyz {exec_info['goal_xyz']} -> {res.get('status')} ({res.get('reason')})"
                elif decision.action == "scan":
                    self._action_epoch += 1
                    req = waypoint_mailbox.submit(
                        self.mailbox, action="yaw", ttl_s=30.0, pose_source=self.pose_source,
                        run_id=run_id, extra={"yaw_delta_rad": math.radians(60.0), "action_epoch": self._action_epoch},
                    )
                    res = self._wait_for_action(int(req["seq"]), run_id, timeout_s=30.0, pump_fast_selector=True, fallback_rgb=rgb_path)
                    exec_info = {"seq": req["seq"], "status": res.get("status"), "success": bool(res.get("success"))}
                    last_feedback = f"scan -> {res.get('status')}"
                elif decision.action == "maneuver":
                    self._action_epoch += 1
                    req = waypoint_mailbox.submit(
                        self.mailbox, action="maneuver", ttl_s=15.0, pose_source=self.pose_source, run_id=run_id,
                        extra={
                            "body_forward_mps": max(-0.45, min(0.50, float(decision.forward))),
                            "body_lateral_mps": 0.0,
                            "yaw_rate_rps": max(-0.15, min(0.15, float(decision.yaw_rate))),
                            "duration_s": max(0.1, min(2.0, float(decision.duration))),
                            "action_epoch": self._action_epoch,
                        },
                    )
                    res = self._wait_for_action(int(req["seq"]), run_id, timeout_s=20.0, pump_fast_selector=False)
                    exec_info = {"seq": req["seq"], "status": res.get("status"), "success": bool(res.get("success"))}
                    last_feedback = f"maneuver -> {res.get('status')}"
                else:
                    last_feedback = f"{decision.action} ({decision.reason})"

                step_logs.append({
                    "step": step,
                    "robot_xyz": [round(v, 3) for v in robot_xyz],
                    "yaw_deg": round(math.degrees(yaw_rad), 1),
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
            "stop_receipt": stop_receipt,
            "steps": step_logs,
        }
        atomic_write_json(self.run_dir / "phase5_live_report.json", report, indent=2, ensure_ascii=False)
        return report


__all__ = ["Phase5EmbodiedLiveRunner"]
