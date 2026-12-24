"""Phase 4 联合集成单元测试：Wave 3 只读快照桥接、云端 VLM OCR 与单向依赖守护。"""

from __future__ import annotations

import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.agent.adapters.midterm_harness_bridge import (
    MidtermBridgeStepResult,
    MidtermHarnessBridge,
)
from embodied_navigation.agent.adapters.vlm_ocr import VlmSignageOcrBackend
from embodied_navigation.agent.contracts.fast_harness import (
    FastSelectorVerdict,
    OcrBackend,
)
from embodied_navigation.agent.runtime import (
    ActiveTaskSegment,
    EventDrivenTaskArbiter,
    ToolCall,
)
from embodied_navigation.agent.runtime.context_bundle import ThreeSegmentContextBuilder
from embodied_navigation.agent.runtime.fast_probe import LocalFastProbe
from embodied_navigation.agent.tools.embodied_tools.commonsense import (
    build_commonsense_tools,
)
from embodied_navigation.agent.tools.embodied_tools.context import MemoryToolContext
from embodied_navigation.common.llm_config import LlmClientConfig
from embodied_navigation.localization_mapping.midterm_map.readout import (
    read_midterm_snapshot,
)
from embodied_navigation.localization_mapping.midterm_map.revision_bridge import (
    PoseRevision,
)
from embodied_navigation.localization_mapping.midterm_map.shadow_tracker import (
    ShadowClusterCandidate,
    ShadowMidtermTracker,
)
from embodied_navigation.localization_mapping.midterm_map.store import MidtermMapStore
from embodied_navigation.localization_mapping.midterm_map.types import (
    DegeneracyStatus,
    SurfaceElement,
)
from embodied_navigation.localization_mapping.semantic_mapping.anchor_index import (
    AnchorIndex,
)
from embodied_navigation.localization_mapping.semantic_mapping.dynamic_tag_bridge import (
    DynamicTrackTagger,
)
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory import (
    HierarchicalMemoryStore,
)
from embodied_navigation.localization_mapping.semantic_mapping import (
    KeyframeSceneGraph,
)
from embodied_navigation.localization_mapping.surface_trust import SurfaceTrust


class _StubTransport:
    """用于云端 VLM OCR 适配器的离线确定性传输桩。"""

    def __init__(self, reply: str | Exception) -> None:
        self.reply = reply
        self.last_payload: dict | None = None

    def complete(self, payload, *, is_complete=None, deadline=None, cancel_token=None):
        self.last_payload = dict(payload)
        if isinstance(self.reply, Exception):
            raise self.reply
        return self.reply


class Phase4EmbodiedIntegrationTests(unittest.TestCase):
    """验证 Wave 3 ``read_midterm_snapshot`` 到 Harness 快慢脑与云端 VLM OCR 全链路。"""

    def test_wave3_snapshot_bridge_quarantine_probe_context_and_arbiter(self) -> None:
        stamp_ns = 1_000_000_000
        map_store = MidtermMapStore()
        for sid, trust in (
            (1, SurfaceTrust.SOLID),
            (2, SurfaceTrust.TRANSMISSIVE_GLASS),
            (3, SurfaceTrust.SPECULAR_MIRROR),
        ):
            surf = SurfaceElement(
                surface_id=sid,
                submap_id="odom",
                center=np.array([2.0, 0.0, 0.5], dtype=np.float64),
                normal=np.array([1.0, 0.0, 0.0], dtype=np.float64),
                radius=0.5,
                covariance=np.eye(3, dtype=np.float64) * 0.01,
                point_count=20,
                first_hit_ns=stamp_ns,
                last_hit_ns=stamp_ns,
                trust=trust,
            )
            map_store.upsert_surface(surf)
        map_store.update_degeneracy_status(
            DegeneracyStatus(
                stamp_ns=stamp_ns,
                min_eigenvalue=0.004,
                weak_direction_odom=(1.0, 0.0, 0.0),
                is_degenerate=True,
                fine_voxel_keys=((1, 2, 3),),
                fine_voxel_size_m=0.1,
            )
        )

        # 用真实 ShadowMidtermTracker 连续两帧生成迎面靠近的行人影子轨迹
        tracker = ShadowMidtermTracker()
        rng = np.random.default_rng(7)
        pts0 = rng.normal(0.0, 0.12, (24, 3)) + np.array([1.5, 0.0, 0.0])
        pts1 = rng.normal(0.0, 0.12, (24, 3)) + np.array([1.2, 0.0, 0.0])
        tracker.update(
            [
                ShadowClusterCandidate(
                    pts0,
                    np.array([1.5, 0.0, 0.0]),
                    np.array([0.5, 0.5, 1.7]),
                    np.arange(24),
                    np.ones(24, dtype=bool),
                    6,
                    8,
                    24,
                    0.25,
                    surface_refs=((1, stamp_ns - 500_000_000),),
                )
            ],
            stamp_ns - 500_000_000,
            25,
        )
        tracking = tracker.update(
            [
                ShadowClusterCandidate(
                    pts1,
                    np.array([1.2, 0.0, 0.0]),
                    np.array([0.5, 0.5, 1.7]),
                    np.arange(24),
                    np.ones(24, dtype=bool),
                    6,
                    8,
                    24,
                    0.25,
                    surface_refs=((1, stamp_ns),),
                )
            ],
            stamp_ns,
            25,
        )
        rev = PoseRevision(
            pose_revision=7,
            stamp_ns=stamp_ns,
            world_odom=np.eye(4, dtype=np.float64),
            world_body=np.eye(4, dtype=np.float64),
        )
        snapshot = read_midterm_snapshot(
            map_store,
            tracking,
            as_of_ns=stamp_ns,
            surface_ids=(1, 2, 3),
            revision=rev,
        )

        graph = KeyframeSceneGraph()
        graph.add_keyframe("kf_1", np.eye(4))
        mem_store = HierarchicalMemoryStore(graph)
        anchor_index = AnchorIndex()
        probe = LocalFastProbe(robot_radius_m=0.30)
        tagger = DynamicTrackTagger(
            embed_image=lambda _crop: [1.0, 0.0],
            embed_text=lambda txt: [1.0, 0.0] if txt == "person" else [0.0, 1.0],
            min_confidence=0.5,
        )
        bridge = MidtermHarnessBridge(
            tagger=tagger,
            store=mem_store,
            anchor_index=anchor_index,
            fast_probe=probe,
            quarantine_voxel_size_m=0.2,
        )
        res = bridge.consume(
            snapshot,
            robot_xyz=(0.0, 0.0, 0.0),
            robot_velocity_xyz=(0.3, 0.0, 0.0),
            action_epoch=1,
            state_epoch=2,
        )
        self.assertIsInstance(res, MidtermBridgeStepResult)
        self.assertEqual(res.pose_revision, 7)
        self.assertEqual(res.surface_trust_counts["solid"], 1)
        self.assertEqual(res.surface_trust_counts["transmissive_glass"], 1)
        self.assertEqual(res.surface_trust_counts["specular_mirror"], 1)
        self.assertIn("OPTICAL_GLASS_PRESENT", res.optical_flags)
        self.assertIn("OPTICAL_MIRROR_PRESENT", res.optical_flags)
        self.assertIn("DEGENERACY_ACTIVE", res.degeneracy_flags)
        self.assertGreaterEqual(res.quarantine_sync["registered"], 1)

        # 动态隔离区必须阻止静态记忆写入污染
        blocked_node, blocked_status = mem_store.add_or_fuse_object_with_status(
            "person",
            "kf_1",
            (1.2, 0.0, 0.0),
            producer="sam3_depth_grounded",
        )
        self.assertIsNone(blocked_node)
        self.assertEqual(blocked_status, "quarantined_dynamic")

        # 摘要与轨迹增量可直接进入三段式上下文；快探针驱动仲裁器优先让行/制动
        builder = ThreeSegmentContextBuilder()
        bundle = builder.build_bundle(
            topology_summary={"floors": ["F1"]},
            submap_summary=res.to_submap_summary(),
            track_deltas=res.track_records,
            probe_signal=res.probe_signal,
        )
        self.assertIn("OPTICAL_GLASS_PRESENT", bundle.prefix_b_warm)
        self.assertIn("DEGENERACY_ACTIVE", bundle.prefix_b_warm)
        self.assertIsNotNone(res.probe_signal)
        self.assertEqual(res.probe_signal.level, "preempt")  # type: ignore[union-attr]

        arbiter = EventDrivenTaskArbiter()
        seg = ActiveTaskSegment(
            run_id="phase4",
            action_epoch=1,
            active_seq=1,
            target_label="chair",
            goal_xyz_m=(4.0, 0.0, 0.0),
            robot_xyz_m=(0.0, 0.0, 0.0),
            distance_to_goal_m=4.0,
            phase="cruise",
        )
        dec = arbiter.evaluate(
            seg,
            probe_signal=res.probe_signal,
            fast_verdict=FastSelectorVerdict(playbook_id="CONT", risk=0, action_epoch=1, frame_seq=1),
        )
        self.assertIn(dec.task_event.action, ("playbook", "cancel"))

    def test_vlm_signage_ocr_backend_and_commonsense_recall(self) -> None:
        cfg = LlmClientConfig(
            provider="openai_compatible",
            base_url="http://127.0.0.1:9999/v1",
            api_key="dummy-key",
            max_tokens=32,
            supports_vision=True,
        )
        # 1) Markdown 代码块 JSON 解析 + ndarray 裁剪 + 协议兼容
        stub_ok = _StubTransport('```json\n{"text":"2F 会议室B\\n电梯右转","confidence":0.93}\n```')
        ocr = VlmSignageOcrBackend(cfg, transport=stub_ok)  # type: ignore[arg-type]
        self.assertIsInstance(ocr, OcrBackend)
        arr = np.full((120, 160, 3), 200, dtype=np.uint8)
        det = ocr.read_text(arr, box_xyxy=(20, 20, 100, 80))
        self.assertIn("会议室B", det.text)
        self.assertAlmostEqual(det.confidence, 0.93, places=2)
        self.assertEqual(det.box_xyxy, (20, 20, 100, 80))
        self.assertGreaterEqual(stub_ok.last_payload["max_tokens"], 128)  # type: ignore[index]

        # 2) 畸形输出与超时异常必须安全降级为空检测
        bad_ocr = VlmSignageOcrBackend(cfg, transport=_StubTransport("{broken"))  # type: ignore[arg-type]
        self.assertEqual(bad_ocr.read_text(arr).text, "")
        err_ocr = VlmSignageOcrBackend(cfg, transport=_StubTransport(TimeoutError("timeout")))  # type: ignore[arg-type]
        self.assertEqual(err_ocr.read_text(arr).confidence, 0.0)

        # 3) 端到端接入 inspect_signage -> AnchorIndex -> query_memory_schema（<=5600B）
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "dir.png"
            from PIL import Image

            Image.fromarray(arr).save(img_path)
            store = HierarchicalMemoryStore(KeyframeSceneGraph())
            store.graph.add_keyframe("kf_dir", np.eye(4), stamp_ns=1_000_000_000)
            anchor_index = AnchorIndex()
            world_stub = SimpleNamespace(
                memory=store,
                current_raw_rgb_path=img_path,
                current_vis_rgb_path=None,
                current_kf_id="kf_dir",
                current_zone_id="lobby",
                agent_pose=lambda: ((0.0, 0.0, 0.0), 0.0, None),
            )
            ctx = MemoryToolContext(
                daemon=world_stub,
                active_target_getter=lambda: "meeting room B",
                out_root=Path(tmp),
                frames_dir=Path(tmp),
                ocr_backend=ocr,
                anchor_query_fn=lambda **kw: [h.to_dict() for h in anchor_index.query_anchors(**kw)],
                record_anchor_fn=anchor_index.upsert_anchor,
            )
            tools = {spec.name: handler for spec, handler in build_commonsense_tools(ctx)}
            ins = tools["inspect_signage"](
                ToolCall(
                    call_id="i1",
                    name="inspect_signage",
                    arguments={"anchor_kind": "directory", "label": "lobby dir"},
                    raw_arguments="{}",
                )
            )
            self.assertTrue(ins.payload["ok"])
            self.assertIn("会议室B", ins.payload["ocr_text"])

            qry = tools["query_memory_schema"](
                ToolCall(
                    call_id="q1",
                    name="query_memory_schema",
                    arguments={"anchor_kind": "directory", "text_query": "会议室B", "top_k": 5},
                    raw_arguments="{}",
                )
            )
            self.assertTrue(qry.payload["ok"])
            self.assertLessEqual(
                len(json.dumps(qry.payload, ensure_ascii=False).encode("utf-8")),
                5600,
            )
            self.assertEqual(qry.payload["matches"][0]["anchor_kind"], "directory")

    def test_localization_mapping_has_no_agent_reverse_import(self) -> None:
        loc_root = Path(__file__).resolve().parents[2] / "src" / "embodied_navigation" / "localization_mapping"
        offenders: list[str] = []
        for py in loc_root.rglob("*.py"):
            text = py.read_text(encoding="utf-8")
            for line in text.splitlines():
                stripped = line.strip()
                if stripped.startswith(("import ", "from ")) and "embodied_navigation.agent" in stripped:
                    offenders.append(f"{py.name}: {stripped}")
        self.assertEqual(offenders, [])


if __name__ == "__main__":
    unittest.main()
