"""双脑上下文升级单元测试：360° Ego-BEV、Prefix B KV-Cache 稳定、IDLE 避让与 System 2 接线。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
import threading
import time
import unittest

import numpy as np
from PIL import Image

from embodied_navigation.agent.adapters.dynanav_phase5_runner import Phase5EmbodiedLiveRunner
from embodied_navigation.agent.adapters.dynanav_streaming import OpenCodeTaskPlanner, TaskDecision
from embodied_navigation.agent.adapters.ego_bev_renderer import (
    EgoDynamicOverlay,
    LiveDynamicClusterTracker,
    StaticFloorGrid,
    compute_sector_clearances,
    render_ego_bev_and_composite,
)
from embodied_navigation.agent.adapters.midterm_harness_bridge import MidtermHarnessBridge
from embodied_navigation.agent.contracts.fast_harness import FastSelectorVerdict
from embodied_navigation.agent.runtime.context_bundle import ThreeSegmentContextBuilder
from embodied_navigation.agent.runtime.fast_probe import LocalFastProbe
from embodied_navigation.common.llm_config import LlmClientConfig
from embodied_navigation.localization_mapping.midterm_map.readout import read_midterm_snapshot
from embodied_navigation.localization_mapping.midterm_map.shadow_tracker import ShadowMidtermTracker
from embodied_navigation.localization_mapping.midterm_map.store import MidtermMapStore
from embodied_navigation.localization_mapping.midterm_map.types import DegeneracyStatus
from embodied_navigation.localization_mapping.semantic_mapping import (
    HierarchicalMemoryStore,
    KeyframeSceneGraph,
)
from embodied_navigation.localization_mapping.semantic_mapping.anchor_contracts import OcrDetection
from embodied_navigation.localization_mapping.semantic_mapping.anchor_index import AnchorIndex
from embodied_navigation.planning.exploration import waypoint_mailbox


class _MemoryRecallStubPlanner:
    """确定性慢脑桩：验证 OCR/历史/净空注入、observed_objects 入图与 query_memory 闭环。"""

    def __init__(self) -> None:
        self.allowed_image_roots = None
        self.calls: list[dict] = []

    def build_messages(self, **_kw):
        return [{"role": "user", "content": "stub"}]

    def decide(self, **kwargs):
        self.calls.append(kwargs)
        n = len(self.calls)
        if n == 1:
            return TaskDecision(
                action="scan",
                reason="inspect",
                observed_objects=[
                    {"label": "reception desk", "desc": "white counter", "on": "floor", "dist_m": 2.0, "bearing_deg": 0.0, "confidence": 0.9}
                ],
                latency_ms=1.0,
            )
        if n == 2:
            return TaskDecision(action="query_memory", query="EXIT", reason="check_sign", latency_ms=1.0)
        if n == 3:
            return TaskDecision(action="stop_claim", target_label="reception desk", reason="done", latency_ms=1.0)
        return TaskDecision(action="stop_claim", reason="done", latency_ms=1.0)


class _StubOcrExit:
    """固定返回 EXIT 路牌识别结果的 OCR 桩。"""

    def read_text(self, _image, *, box_xyxy=None) -> OcrDetection:
        return OcrDetection(text="EXIT", confidence=0.88, box_xyxy=box_xyxy)


class DualBrainContextUpgradeTests(unittest.TestCase):
    """覆盖 System 1 360° 视野/净空/KV 缓存与 System 2 记忆/OCR/历史接线。"""

    def test_ego_bev_renderer_sectors_tracks_and_composite(self) -> None:
        """左侧 0.45m 死墙 + 右后方逼近行人必须产出精确扇区净空、TTC 与 768×384 双联图。"""
        # 构造网格：x=-0.5..0.5, y=0.45 处为墙（机体系 left）；分辨率 0.1m
        ix = np.array([0, 1, 2, -1, 0, 1, 20, -20], dtype=np.int32)
        iy = np.array([4, 4, 4, 4, 0, 0, 0, 0], dtype=np.int32)
        code = np.array([1, 1, 1, 1, 0, 0, 1, 1], dtype=np.int32)
        grid = StaticFloorGrid(ix=ix, iy=iy, code=code, resolution_m=0.10, level_z_m=0.0)
        sectors, min_c = compute_sector_clearances(grid, (0.0, 0.0, 0.0), 0.0)
        self.assertIsNotNone(sectors["left"])
        self.assertLess(sectors["left"], 0.60)  # type: ignore[operator]
        self.assertIsNotNone(sectors["front"])
        self.assertGreater(sectors["front"], 1.5)  # type: ignore[operator]
        self.assertEqual(min_c, sectors["left"])

        overlay = EgoDynamicOverlay(
            track_id="T1",
            xyz_m=(-1.4, -1.0, 0.0),
            vel_xyz_mps=(0.56, 0.40, 0.0),
            radius_m=0.30,
            label="person",
            history_xyz=((-1.9, -1.4, 0.0), (-1.4, -1.0, 0.0)),
        )
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            rgb = root / "front.jpg"
            Image.new("RGB", (320, 180), (90, 110, 130)).save(rgb)
            obs = render_ego_bev_and_composite(
                grid=grid,
                overlays=[overlay],
                robot_xyz=(0.0, 0.0, 0.0),
                yaw_rad=0.0,
                bev_out_path=root / "bev.jpg",
                front_rgb_path=rgb,
                composite_out_path=root / "comp.jpg",
                robot_state="IDLE_NO_GOAL",
            )
            self.assertIsNotNone(obs.composite_image_path)
            with Image.open(obs.composite_image_path) as im:  # type: ignore[arg-type]
                self.assertEqual(im.size, (768, 384))
            self.assertEqual(len(obs.dynamic_tracks_body), 1)
            tr = obs.dynamic_tracks_body[0]
            self.assertTrue(tr["closing"])
            self.assertIsNotNone(tr["ttc_s"])
            self.assertLess(tr["bearing_deg"], -100.0)

    def test_live_dynamic_cluster_tracker_estimates_velocity(self) -> None:
        """已知空地栅格上出现连续移动点簇时，跟踪器必须输出带速度的动态覆盖层。"""
        ix, iy = np.meshgrid(np.arange(-30, 31, dtype=np.int32), np.arange(-30, 31, dtype=np.int32))
        grid = StaticFloorGrid(
            ix=ix.ravel(),
            iy=iy.ravel(),
            code=np.zeros(ix.size, dtype=np.int32),
            resolution_m=0.10,
            level_z_m=0.0,
        )
        tracker = LiveDynamicClusterTracker(min_points=4)
        base = np.array([[1.5, 0.0, 0.8], [1.55, 0.05, 0.9], [1.45, -0.05, 1.0], [1.52, 0.02, 1.1]])
        ov1 = tracker.update(base, grid, robot_xyz=(0.0, 0.0, 0.0), stamp_s=1.0)
        self.assertEqual(len(ov1), 1)
        ov2 = tracker.update(base + np.array([0.25, 0.0, 0.0]), grid, robot_xyz=(0.0, 0.0, 0.0), stamp_s=1.5)
        self.assertEqual(len(ov2), 1)
        self.assertEqual(ov2[0].track_id, ov1[0].track_id)
        self.assertGreater(ov2[0].vel_xyz_mps[0], 0.15)

    def test_prefix_b_is_byte_identical_across_timestamps_and_detail_configurable(self) -> None:
        """使用 to_stable_submap_summary 后跨帧 Prefix B 字节完全一致，且 delta 图支持 detail=auto。"""
        store = MidtermMapStore()
        bridge = MidtermHarnessBridge(
            store=HierarchicalMemoryStore(KeyframeSceneGraph()),
            anchor_index=AnchorIndex(),
            fast_probe=LocalFastProbe(),
        )
        with tempfile.TemporaryDirectory() as td:
            img = Path(td) / "comp.jpg"
            Image.new("RGB", (64, 32), (10, 20, 30)).save(img)
            builder = ThreeSegmentContextBuilder(allowed_image_roots=(Path(td),), delta_image_detail="auto")
            rendered = []
            for seq, stamp_ns in enumerate((1_000_000_000, 1_333_000_000), start=1):
                store.update_degeneracy_status(
                    DegeneracyStatus(
                        stamp_ns=stamp_ns,
                        min_eigenvalue=0.12,
                        weak_direction_odom=(0.0, 0.0, 1.0),
                        is_degenerate=False,
                    )
                )
                snap = read_midterm_snapshot(store, ShadowMidtermTracker().update([], stamp_ns, 0), as_of_ns=stamp_ns)
                res = bridge.consume(snap, robot_xyz=(0.0, 0.0, 0.0), action_epoch=1, state_epoch=seq)
                bundle = builder.build_bundle(
                    topology_summary={"floors": ["F1"]},
                    submap_summary=res.to_stable_submap_summary(),
                    delta_tail_image=img,
                    probe_signal=res.probe_signal,
                    robot_state="IDLE_NO_GOAL",
                    sector_clearance_m={"front": 2.4, "left": 0.45, "right": 2.8, "back": 1.9},
                    stamp_ns=stamp_ns,
                )
                rendered.append(builder.build_messages(bundle, supports_vision=True))
            self.assertEqual(rendered[0][1]["content"], rendered[1][1]["content"])
            tail_parts = rendered[0][2]["content"]
            self.assertEqual(tail_parts[1]["image_url"]["detail"], "auto")
            self.assertIn("IDLE_NO_GOAL", tail_parts[0]["text"])
            self.assertIn("sector_clearance_m", tail_parts[0]["text"])

    def test_wall_push_guard_redirects_blocked_yield_and_downgrades(self) -> None:
        """左侧墙距 <0.45m 时，YIELD_LEFT 必须改道至开阔右侧；全封死时降级为 HOLD_WAIT。"""
        with tempfile.TemporaryDirectory() as td:
            runner = Phase5EmbodiedLiveRunner(
                td,
                task_instruction="Explore",
                planner=_MemoryRecallStubPlanner(),  # type: ignore[arg-type]
                run_yield_drill=False,
                stop_on_exit=False,
            )
            runner._last_turning_circle_safe = True
            runner._latest_sector_clearance = {"front": 2.0, "left": 0.35, "right": 2.5, "back": 1.8}
            self.assertEqual(runner._select_safe_preempt_playbook("YIELD_LEFT"), "YIELD_RIGHT")
            runner._latest_sector_clearance = {"front": 0.30, "left": 0.30, "right": 0.30, "back": 0.30}
            self.assertEqual(runner._select_safe_preempt_playbook("YIELD_LEFT"), "HOLD_WAIT")

    def test_system2_receives_ocr_history_and_executes_query_memory(self) -> None:
        """Phase 5 运行器必须将 OCR 写入 AnchorIndex、将观察写入记忆，并真实执行 query_memory。"""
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
                            ev = "yaw_complete" if req.get("action") == "yaw" else "stop_accepted"
                            with receipts_path.open("a", encoding="utf-8") as fh:
                                fh.write(json.dumps({"run_id": expected_run_id, "seq": seq, "event": ev}) + "\n")
                    time.sleep(0.02)

            th = threading.Thread(target=_responder, daemon=True)
            th.start()
            planner = _MemoryRecallStubPlanner()
            try:
                runner = Phase5EmbodiedLiveRunner(
                    run_dir,
                    task_instruction="Find reception",
                    planner=planner,  # type: ignore[arg-type]
                    ocr_backend=_StubOcrExit(),
                    target_label="reception desk",
                    snapshot_fn=lambda _tag: {"products": {"rgb": str(rgb_path), "height_charts": []}},
                    run_yield_drill=False,
                    stop_on_exit=True,
                )
                report = runner.run(max_steps=4)
            finally:
                stop_evt.set()
                th.join(timeout=2.0)

            self.assertEqual(report["terminal_status"], "stop_claim")
            # 第 2 步发起 query_memory 后同一步立即重调第 3 次，且带着 OCR 锚点结果
            self.assertGreaterEqual(len(planner.calls), 3)
            self.assertTrue(planner.calls[1]["signage_ocr_notes"])
            self.assertEqual(planner.calls[1]["signage_ocr_notes"][0]["text"], "EXIT")
            self.assertTrue(planner.calls[1]["recent_history"])
            recall = planner.calls[2]["tool_recall_result"]
            self.assertIsNotNone(recall)
            self.assertEqual(recall["anchors"][0]["text"], "EXIT")
            self.assertGreaterEqual(len(runner.memory.graph.objects), 1)
            self.assertGreaterEqual(runner.anchor_index.size, 1)

    def test_system2_prompt_builder_includes_new_fields_and_auto_detail(self) -> None:
        """OpenCodeTaskPlanner 消息必须输出动态/OCR/历史/净空字段并尊重 image_detail 配置。"""
        with tempfile.TemporaryDirectory() as td:
            rgb = Path(td) / "rgb.jpg"
            Image.new("RGB", (64, 48), (50, 60, 70)).save(rgb)
            cfg = LlmClientConfig(
                provider="deepseek", model="deepseek-chat", base_url="http://127.0.0.1:9/v1",
                api_key="k", supports_vision=True,
            )
            planner = OpenCodeTaskPlanner(cfg, allowed_image_roots=(Path(td),), image_detail="auto")
            msgs = planner.build_messages(
                task_instruction="Explore",
                step_index=2,
                robot_xyz=(0.0, 0.0, 0.0),
                yaw_rad=0.0,
                candidates=[],
                rgb_path=rgb,
                recent_history=[{"step": 1, "action": "goto_candidate", "status": "preempted"}],
                signage_ocr_notes=[{"step": 1, "text": "EXIT"}],
                dynamic_events=[{"kind": "track", "id": "T1", "dist_m": 1.6}],
                sector_clearance_m={"front": 2.4, "left": 0.45},
            )
            self.assertNotIn("static indoor multi-floor building", msgs[0]["content"])
            text = msgs[1]["content"][0]["text"]
            self.assertIn("signage_ocr", text)
            self.assertIn("recent_history", text)
            self.assertIn("dynamic_and_fast_events", text)
            self.assertIn("sector_clearance_m", text)
            self.assertEqual(msgs[1]["content"][1]["image_url"]["detail"], "auto")


if __name__ == "__main__":
    unittest.main()
