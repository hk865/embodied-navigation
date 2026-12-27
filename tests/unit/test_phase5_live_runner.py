"""Phase 5 闭环运行器确定性单元测试（纯 CPU 桩邮箱、桩图像与桩传输）。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

from PIL import Image

from embodied_navigation.agent.adapters.dynanav_phase5_runner import Phase5EmbodiedLiveRunner
from embodied_navigation.agent.adapters.dynanav_streaming import TaskDecision
from embodied_navigation.agent.contracts.fast_harness import FastSelectorVerdict
from embodied_navigation.localization_mapping.semantic_mapping.anchor_contracts import OcrDetection
from embodied_navigation.planning.exploration import waypoint_mailbox


class _StubPlanner:
    """确定性慢脑规划桩：首步前往 F1，次步停止。"""

    def __init__(self) -> None:
        self.allowed_image_roots = None
        self.step = 0

    def build_messages(self, **_kw):
        return [{"role": "user", "content": "stub"}]

    def decide(self, *, candidates=(), **_kw):
        self.step += 1
        valid_ids = [str(c.get("id")) for c in candidates if isinstance(c, dict) and c.get("id")]
        if self.step == 1 and "F1" in valid_ids:
            return TaskDecision(action="goto_candidate", target_id="F1", reason="go_f1", latency_ms=1.0)
        return TaskDecision(action="stop_claim", target_label="desk", reason="arrived", latency_ms=1.0)


class _StubOcr:
    """确定性云端 VLM OCR 桩。"""

    def read_text(self, _image, *, box_xyxy=None) -> OcrDetection:
        return OcrDetection(text="ROOM 101", confidence=0.95, box_xyxy=box_xyxy)


class Phase5LiveRunnerTests(unittest.TestCase):
    """验证 YIELD_LEFT 预案下发、运动中收据追踪、OCR 记账与清洁 stop 收尾。"""

    def test_yield_drill_goto_ocr_and_stop(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox = waypoint_mailbox.mailbox_for(run_dir / "capture")
            mailbox.mkdir(parents=True, exist_ok=True)
            expected_run_id = waypoint_mailbox.run_id_for(mailbox)
            rgb_path = run_dir / "rgb.jpg"
            Image.new("RGB", (64, 48), (120, 140, 160)).save(rgb_path)
            obs_path = mailbox / "observation.json"
            receipts_path = mailbox / "receipts.jsonl"
            obs_path.write_text(
                json.dumps({
                    "run_id": expected_run_id,
                    "poses": {"backend_corrected": {"position_xyz_m": [0.0, 0.0, 0.3], "yaw_rad": 0.0}},
                }),
                encoding="utf-8",
            )

            stop_evt = threading.Event()
            seen_actions: list[str] = []

            def _responder() -> None:
                handled: set[int] = set()
                while not stop_evt.is_set():
                    req_file = mailbox / "request.json"
                    if req_file.is_file():
                        try:
                            req = json.loads(req_file.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            time.sleep(0.02)
                            continue
                        seq = int(req.get("seq", -1))
                        if seq not in handled:
                            handled.add(seq)
                            act = req.get("action")
                            seen_actions.append(str(act))
                            ev = {
                                "maneuver": "maneuver_complete",
                                "goto": "waypoint_reached",
                                "stop": "stop_accepted",
                            }.get(act, "cancel_accepted")
                            with receipts_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps({"run_id": expected_run_id, "seq": seq, "event": ev}) + "\n")
                    time.sleep(0.02)

            th = threading.Thread(target=_responder, daemon=True)
            th.start()
            try:
                runner = Phase5EmbodiedLiveRunner(
                    run_dir,
                    task_instruction="Find desk",
                    planner=_StubPlanner(),  # type: ignore[arg-type]
                    ocr_backend=_StubOcr(),
                    target_label="desk",
                    snapshot_fn=lambda _tag: {
                        "products": {
                            "rgb": str(rgb_path),
                            "height_charts": [{"z_center_m": 0.3, "candidates": [{"id": "F1", "xy": [1.5, 0.0], "z": 0.3}]}],
                        }
                    },
                    run_yield_drill=True,
                    stop_on_exit=True,
                )
                report = runner.run(max_steps=3)
            finally:
                stop_evt.set()
                th.join(timeout=2.0)

            self.assertEqual(report["terminal_status"], "stop_claim")
            self.assertTrue(report["yield_drill"]["success"])
            self.assertEqual(report["yield_drill"]["playbook_id"], "YIELD_LEFT")
            self.assertEqual(report["accepted_goals"], 1)
            self.assertEqual(report["reached_goals"], 1)
            self.assertGreaterEqual(report["vlm_ocr"]["non_empty"], 1)
            self.assertEqual(report["stop_receipt"]["event"], "stop_accepted")
            self.assertEqual(seen_actions, ["maneuver", "goto", "stop"])

    def test_live_fast_selector_preemption_cancels_goto_and_executes_playbook(self) -> None:
        class _PreemptStubRunner:
            def __init__(self) -> None:
                self._fired = False
                self._polls = 0
                self._captured_epoch = 0
                self._captured_time_s = 0.0

            def submit(self, _payload, *, action_epoch=0, frame_seq=0) -> bool:
                self._captured_epoch = int(action_epoch)
                self._captured_time_s = float(_payload.get("capture_time_s", 0.0))
                return True

            def poll_latest(self) -> FastSelectorVerdict | None:
                self._polls += 1
                if not self._fired and self._polls >= 2:
                    self._fired = True
                    return FastSelectorVerdict(
                        playbook_id="YIELD_LEFT",
                        risk=2,
                        reason_code="ped_ahead",
                        action_epoch=self._captured_epoch,
                        frame_seq=3,
                        capture_time_s=self._captured_time_s,
                        latency_ms=42.0,
                    )
                return None

            def metrics(self) -> dict:
                return {}

            def shutdown(self) -> None:
                return None

        with tempfile.TemporaryDirectory() as tmp:
            run_dir = Path(tmp)
            mailbox = waypoint_mailbox.mailbox_for(run_dir / "capture")
            mailbox.mkdir(parents=True, exist_ok=True)
            expected_run_id = waypoint_mailbox.run_id_for(mailbox)
            rgb_path = run_dir / "rgb.jpg"
            Image.new("RGB", (64, 48), (120, 140, 160)).save(rgb_path)
            (mailbox / "observation.json").write_text(
                json.dumps({
                    "run_id": expected_run_id,
                    "poses": {"backend_corrected": {"position_xyz_m": [0.0, 0.0, 0.3], "yaw_rad": 0.0}},
                }),
                encoding="utf-8",
            )
            receipts_path = mailbox / "receipts.jsonl"
            stop_evt = threading.Event()
            seen_actions: list[str] = []

            def _responder() -> None:
                handled: set[int] = set()
                while not stop_evt.is_set():
                    req_file = mailbox / "request.json"
                    if req_file.is_file():
                        try:
                            req = json.loads(req_file.read_text(encoding="utf-8"))
                        except (OSError, ValueError):
                            time.sleep(0.02)
                            continue
                        seq = int(req.get("seq", -1))
                        if seq not in handled:
                            handled.add(seq)
                            act = str(req.get("action"))
                            seen_actions.append(act)
                            # 故意不完成 goto，以验证快选抢占发送 cancel 并执行 YIELD_LEFT maneuver
                            if act == "goto":
                                continue
                            ev = {
                                "cancel": "cancel_accepted",
                                "maneuver": "maneuver_complete",
                                "stop": "stop_accepted",
                            }.get(act, "cancel_accepted")
                            with receipts_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps({"run_id": expected_run_id, "seq": seq, "event": ev}) + "\n")
                    time.sleep(0.02)

            th = threading.Thread(target=_responder, daemon=True)
            th.start()
            try:
                runner = Phase5EmbodiedLiveRunner(
                    run_dir,
                    task_instruction="Explore with pedestrian",
                    planner=_StubPlanner(),  # type: ignore[arg-type]
                    ocr_backend=None,
                    snapshot_fn=lambda _tag: {
                        "products": {
                            "rgb": str(rgb_path),
                            "height_charts": [{"z_center_m": 0.3, "candidates": [{"id": "F1", "xy": [3.0, 0.0], "z": 0.3}]}],
                        }
                    },
                    run_yield_drill=False,
                    stop_on_exit=True,
                    enable_fast_preemption=True,
                    preemption_cooldown_s=0.0,
                )
                stub = _PreemptStubRunner()
                runner._fast_runner = stub  # type: ignore[assignment]
                report = runner.run(max_steps=2)
            finally:
                stop_evt.set()
                th.join(timeout=2.0)

            self.assertEqual(seen_actions, ["goto", "cancel", "maneuver", "stop"])
            self.assertEqual(len(report["preemption_events"]), 1)
            self.assertEqual(report["preemption_events"][0]["playbook_id"], "YIELD_LEFT")
            self.assertEqual(report["preemption_events"][0]["risk"], 2)


if __name__ == "__main__":
    unittest.main()
