"""快速响应 Harness 三路跨流集成测试（Stream 1 + Stream 2 + Stream 3）。"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from types import SimpleNamespace
import tempfile
import threading
import time
import unittest

import numpy as np

from embodied_navigation.agent.adapters.dynamic_vln_eval import run_dynamic_vln_eval_suite
from embodied_navigation.agent.contracts import (
    DEFAULT_TACTICAL_PLAYBOOKS,
    DynamicVlnEvalMetrics,
    FastSelectorVerdict,
    MemoryAnchorRecord,
)
from embodied_navigation.agent.runtime.arbiter import ActiveTaskSegment, EventDrivenTaskArbiter
from embodied_navigation.agent.runtime.context_bundle import (
    ThreeSegmentContextBuilder,
    parse_fast_selector_verdict,
)
from embodied_navigation.agent.runtime.fast_probe import LocalFastProbe
from embodied_navigation.agent.runtime.sentinel_transport import AsyncDecisionRunner
from embodied_navigation.agent.runtime.types import ToolCall
from embodied_navigation.agent.tools.embodied_tools.commonsense import (
    build_commonsense_tools,
    format_playbook_catalog_prompt,
)
from embodied_navigation.agent.tools.embodied_tools.context import MemoryToolContext
from embodied_navigation.agent.tools.embodied_tools.memory_vision import handle_observe_landmark
from embodied_navigation.localization_mapping.semantic_mapping.anchor_index import (
    AnchorIndex,
    MockOcrBackend,
)
from embodied_navigation.localization_mapping.semantic_mapping.dynamic_tag_bridge import (
    DynamicTrackTagger,
    sync_quarantine_to_memory,
)
from embodied_navigation.localization_mapping.semantic_mapping.four_d_memory_bridge import (
    FourDMemoryBridge,
)
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.store import (
    HierarchicalMemoryStore,
)
from embodied_navigation.localization_mapping.semantic_mapping.scene_graph import (
    KeyframeSceneGraph,
)


@dataclass
class _FakeShadowTrackSnapshot:
    """模拟 Wave 2A 旁路 Track 快照（包含 numpy point_indices 验证兼容性）。"""

    track_id: int
    stamp_ns: int
    lifecycle: str
    center: tuple[float, float, float]
    velocity: tuple[float, float, float]
    extent_xyz: tuple[float, float, float]
    point_indices: np.ndarray
    occupied_voxel_keys: tuple[tuple[int, int, int], ...]


class FastHarnessIntegrationTest(unittest.TestCase):
    """核验三路独立交付合龙后的真实跨流协作与安全不变量。"""

    def test_wave2a_numpy_snapshot_quarantine_and_agent_guards(self) -> None:
        # 1) 模拟带 numpy point_indices 的 Wave 2A 快照经 DynamicTrackTagger 标注
        snap = _FakeShadowTrackSnapshot(
            track_id=12,
            stamp_ns=5_000_000_000,
            lifecycle="moving",
            center=(2.0, 1.0, 0.8),
            velocity=(0.5, 0.0, 0.0),
            extent_xyz=(0.6, 0.6, 1.7),
            point_indices=np.array([10, 11, 12, 13], dtype=np.int64),
            occupied_voxel_keys=((10, 5, 4), (10, 5, 5)),
        )
        tagger = DynamicTrackTagger(
            embed_image=lambda _crop: (1.0, 0.0, 0.0),
            embed_text=lambda txt: (1.0, 0.0, 0.0) if txt == "person" else (0.0, 1.0, 0.0),
            min_confidence=0.5,
        )
        tags = tagger.tag_step_output(
            SimpleNamespace(stamp_ns=5_000_000_000, active_tracks=(snap,)),
            crops_by_track_id={12: "dummy_crop"},
        )
        self.assertEqual(len(tags), 1)
        self.assertEqual(tags[0].semantic_label, "person")
        self.assertTrue(tags[0].quarantine_from_static_memory)

        # 2) 同步隔离区至 HierarchicalMemoryStore、FourDMemoryBridge、AnchorIndex
        store = HierarchicalMemoryStore(KeyframeSceneGraph())
        store.graph.add_keyframe("kf_0", np.eye(4), stamp_ns=5_000_000_000)
        bridge = FourDMemoryBridge()
        anchor_index = AnchorIndex()
        sync_stats = sync_quarantine_to_memory(
            tags,
            store=store,
            bridge=bridge,
            anchor_index=anchor_index,
        )
        self.assertEqual(sync_stats["targets_updated"], 3)
        self.assertGreaterEqual(sync_stats["registered"], 3)

        # 3) 静态记忆与轻量锚点索引均拦截落入隔离区的新增目标
        node, status = store.add_or_fuse_object_with_status(
            label="person",
            keyframe_id="kf_0",
            local_xyz=[2.0, 1.0, 0.8],
            local_extent_xyz=(0.5, 0.5, 1.6),
            confidence=0.9,
            producer="test",
            range_source="depth",
            evidence_frame="world",
            evidence_stamp_s=5.0,
        )
        self.assertIsNone(node)
        self.assertEqual(status, "quarantined_dynamic")
        self.assertEqual(len(store.graph.objects), 0)

        # 4) 验证 observe_landmark 安全处理 quarantined_dynamic（不解引用 None）
        depth = np.full((64, 64), 0.5, dtype=np.float32)
        t_anchor_body = np.eye(4)
        t_anchor_body[:3, 3] = (1.5, 1.0, 0.8)
        world_stub = SimpleNamespace(
            memory=store,
            current_kf_id="kf_0",
            capture_landmark_frame=lambda: SimpleNamespace(
                keyframe_id="kf_0",
                depth_m=depth,
                range_source="depth",
                evidence_frame="habitat_world",
                intrinsics=None,
                body_from_camera=None,
                anchor_from_body=t_anchor_body,
            ),
        )
        with tempfile.TemporaryDirectory() as tmp:
            ctx = MemoryToolContext(
                daemon=world_stub,
                active_target_getter=lambda: "chair",
                out_root=Path(tmp),
                frames_dir=Path(tmp),
            )
            call = ToolCall(call_id="c1", name="observe_landmark", arguments={"label": "person", "bearing_deg": 0.0}, raw_arguments="{}")
            res = handle_observe_landmark(ctx, call)
        self.assertFalse(res.payload["grounded"])
        self.assertEqual(res.payload["reason"], "quarantined_dynamic")

        # 5) AnchorIndex 中既有锚点落入隔离区后不再出现在静态检索中
        anchor_index.upsert_anchor(
            MemoryAnchorRecord(
                anchor_id="dyn_a1",
                anchor_kind="object",
                room_id="lobby",
                floor_id="1F",
                label="person",
                world_center_xyz=(2.0, 1.0, 0.8),
                world_extent_xyz=(0.5, 0.5, 1.6),
                best_keyframe_id="kf_0",
            )
        )
        hits = anchor_index.query_anchors(text_query="person", top_k=5)
        self.assertEqual(hits, [])

    def test_layer0_probe_context_bundle_pipeline_and_arbiter_priority(self) -> None:
        # 1) Layer 0 快探针 -> 三段式上下文组装 -> 预案解析
        probe = LocalFastProbe(preempt_clearance_m=0.60, preempt_ttc_s=1.50)
        sig_clear = probe.probe(
            stamp_ns=1_000_000_000,
            action_epoch=1,
            state_epoch=1,
            robot_xyz=(0.0, 0.0, 0.0),
            robot_velocity_xyz=(0.5, 0.0, 0.0),
            tracks=(),
            min_clearance_m=2.0,
        )
        self.assertEqual(sig_clear.level, "clear")

        builder = ThreeSegmentContextBuilder(playbooks=DEFAULT_TACTICAL_PLAYBOOKS)
        catalog = format_playbook_catalog_prompt(DEFAULT_TACTICAL_PLAYBOOKS)
        self.assertIn("YIELD_LEFT", catalog)
        bundle = builder.build_bundle(
            topology_summary={"rooms": ["lobby", "corridor"]},
            submap_summary={"front": "corridor", "catalog_hint": "preset"},
            probe_signal=sig_clear,
            prefix_revision=1,
        )
        msgs = builder.build_messages(bundle, supports_vision=False)
        self.assertEqual(len(msgs), 3)
        self.assertEqual(msgs[0]["role"], "system")

        verdict = parse_fast_selector_verdict(
            '{"playbook_id":"YIELD_LEFT","risk":1,"reason_code":"ped_ahead"}',
            action_epoch=1,
            state_epoch=1,
            frame_seq=2,
            capture_time_s=1.0,
            latency_ms=120.0,
        )
        self.assertEqual(verdict.playbook_id, "YIELD_LEFT")
        self.assertFalse(verdict.escalate)

        # 2) AsyncDecisionRunner 多路流水线：乱序旧帧丢弃 + 新帧采纳
        gate = threading.Event()

        def _fake_eval(payload, **_kwargs):
            seq = int(payload["seq"])
            if seq == 1:
                gate.wait(timeout=2.0)
                return FastSelectorVerdict(
                    playbook_id="HOLD_WAIT",
                    risk=2,
                    action_epoch=1,
                    frame_seq=1,
                    capture_time_s=time.monotonic(),
                )
            return FastSelectorVerdict(
                playbook_id="YIELD_LEFT",
                risk=1,
                action_epoch=1,
                frame_seq=seq,
                capture_time_s=time.monotonic(),
            )

        runner = AsyncDecisionRunner(
            _fake_eval,
            max_in_flight=2,
            max_verdict_age_s=5.0,
            stale_policy="completed_watermark",
        )
        try:
            runner.submit({"seq": 1}, candidate_ids=(), action_epoch=1, frame_seq=1)
            runner.submit({"seq": 2}, candidate_ids=(), action_epoch=1, frame_seq=2)
            time.sleep(0.08)
            latest = runner.poll_latest()
            self.assertIsNotNone(latest)
            self.assertEqual(latest.frame_seq, 2)
            gate.set()
            time.sleep(0.08)
            self.assertIsNone(runner.poll_latest())
            metrics = runner.metrics()
            self.assertGreaterEqual(metrics["stale_drop_rate"], 0.0)
        finally:
            gate.set()
            runner.shutdown()

        # 3) Arbiter 严格优先级：Layer 0 HOLD 压过 Layer 1 YIELD_LEFT，critical STOP 直接 cancel
        arbiter = EventDrivenTaskArbiter()
        seg = ActiveTaskSegment(
            run_id="r1",
            action_epoch=1,
            active_seq=1,
            target_label="chair",
            goal_xyz_m=(5.0, 0.0, 0.0),
            robot_xyz_m=(0.0, 0.0, 0.0),
            distance_to_goal_m=5.0,
            phase="cruise",
        )
        sig_hold = probe.probe(
            stamp_ns=1_100_000_000,
            action_epoch=1,
            state_epoch=2,
            robot_xyz=(0.05, 0.0, 0.0),
            robot_velocity_xyz=(0.3, 0.0, 0.0),
            tracks=(
                {
                    "track_id": 1,
                    "center_xyz": (1.2, 0.0, 0.0),
                    "velocity_xyz": (-0.2, 0.0, 0.0),
                    "extent_xyz": (0.4, 0.4, 1.7),
                },
            ),
        )
        self.assertEqual(sig_hold.level, "preempt")
        self.assertEqual(sig_hold.recommended_reflex, "HOLD")
        dec_hold = arbiter.evaluate(seg, probe_signal=sig_hold, fast_verdict=verdict)
        self.assertEqual(dec_hold.task_event.action, "playbook")
        self.assertEqual(dec_hold.task_event.playbook_id, "HOLD_WAIT")

        sig_stop = probe.probe(
            stamp_ns=1_200_000_000,
            action_epoch=1,
            state_epoch=3,
            robot_xyz=(0.10, 0.0, 0.0),
            robot_velocity_xyz=(0.8, 0.0, 0.0),
            tracks=(
                {
                    "track_id": 1,
                    "center_xyz": (0.7, 0.0, 0.0),
                    "velocity_xyz": (-0.6, 0.0, 0.0),
                    "extent_xyz": (0.4, 0.4, 1.7),
                },
            ),
        )
        self.assertEqual(sig_stop.recommended_reflex, "STOP")
        dec_stop = arbiter.evaluate(seg, probe_signal=sig_stop, fast_verdict=verdict)
        self.assertEqual(dec_stop.task_event.action, "cancel")

    def test_signage_ocr_anchor_write_and_structured_recall(self) -> None:
        anchor_index = AnchorIndex()
        ocr = MockOcrBackend(default_text="2F 东侧 会议室B\n1F 大厅 电梯右转", default_confidence=0.95)
        with tempfile.TemporaryDirectory() as tmp:
            img_path = Path(tmp) / "lobby_dir.jpg"
            img_path.write_bytes(b"fake_jpeg")
            store = HierarchicalMemoryStore(KeyframeSceneGraph())
            t_dir = np.eye(4)
            t_dir[:3, 3] = (1.0, 2.0, 0.0)
            store.graph.add_keyframe("kf_dir", t_dir, stamp_ns=1_000_000_000)
            world_stub = SimpleNamespace(
                memory=store,
                current_raw_rgb_path=img_path,
                current_vis_rgb_path=None,
                current_kf_id="kf_dir",
                current_zone_id="lobby",
                agent_pose=lambda: ((1.0, 2.0, 0.0), 0.0, None),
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
            ins_res = tools["inspect_signage"](
                ToolCall(
                    call_id="i1",
                    name="inspect_signage",
                    arguments={"anchor_kind": "directory", "label": "lobby directory"},
                    raw_arguments="{}",
                )
            )
            self.assertTrue(ins_res.payload["ok"])
            self.assertTrue(ins_res.payload["persisted"])
            self.assertIn("会议室B", ins_res.payload["ocr_text"])

            qry_res = tools["query_memory_schema"](
                ToolCall(
                    call_id="q1",
                    name="query_memory_schema",
                    arguments={"anchor_kind": "directory", "text_query": "会议室B", "top_k": 5},
                    raw_arguments="{}",
                )
            )
            self.assertTrue(qry_res.payload["ok"])
            self.assertGreaterEqual(len(qry_res.payload["matches"]), 1)
            self.assertEqual(qry_res.payload["matches"][0]["anchor_kind"], "directory")

    def test_dynamic_vln_eval_suite_contract(self) -> None:
        report = run_dynamic_vln_eval_suite()
        raw_metrics = report["metrics"]
        metrics = (
            raw_metrics
            if isinstance(raw_metrics, DynamicVlnEvalMetrics)
            else DynamicVlnEvalMetrics(**raw_metrics)
        )
        self.assertEqual(metrics.dynamic_quarantine_leak_count, 0)
        self.assertEqual(metrics.dynamic_collision_count, 0)
        self.assertGreater(metrics.layer0_probe_hz, 0.0)
        self.assertGreater(metrics.memory_recall_f1, 0.0)

    def test_siglip_embedder_fast_path_and_fallback_stubs(self) -> None:
        from types import SimpleNamespace as NS

        from embodied_navigation.perception.vision_tool_server import HfSiglipEmbedder

        embedder = HfSiglipEmbedder.__new__(HfSiglipEmbedder)
        embedder._device = "cpu"
        fallback_calls = []

        class _FakeProcessor:
            image_processor = NS(
                size={"height": 224, "width": 224},
                image_mean=[0.5, 0.5, 0.5],
                image_std=[0.5, 0.5, 0.5],
                rescale_factor=1.0 / 255.0,
            )

            def __call__(self, images=None, return_tensors=None):
                fallback_calls.append(len(images or []))
                return NS(to=lambda _dev: {"pixel_values": "fallback_tensor"})

        class _FakeTensor:
            def __init__(self, data):
                self.data = np.asarray(data, dtype=np.float32)

            @property
            def shape(self):
                return self.data.shape

            def to(self, device=None, non_blocking=False, dtype=None):
                return self

            def permute(self, *dims):
                return _FakeTensor(np.transpose(self.data, dims))

            def unsqueeze(self, dim):
                return _FakeTensor(np.expand_dims(self.data, axis=dim))

            def mul_(self, val):
                self.data *= float(val)
                return self

            def sub_(self, val):
                other = val.data if isinstance(val, _FakeTensor) else np.asarray(val, dtype=np.float32)
                self.data -= other
                return self

            def div_(self, val):
                other = val.data if isinstance(val, _FakeTensor) else np.asarray(val, dtype=np.float32)
                self.data /= other
                return self

            def view(self, *shape):
                return _FakeTensor(self.data.reshape(*shape))

            def norm(self, dim=-1, keepdim=True):
                return _FakeTensor(np.linalg.norm(self.data, axis=dim, keepdims=keepdim))

            def clamp_min(self, val):
                return _FakeTensor(np.maximum(self.data, val))

            def __truediv__(self, other):
                rhs = other.data if isinstance(other, _FakeTensor) else other
                return _FakeTensor(self.data / rhs)

            def float(self):
                return self

            def cpu(self):
                return self

            def numpy(self):
                return self.data

        class _NoOpCtx:
            def __enter__(self):
                return self

            def __exit__(self, *_args):
                return False

        embedder._torch = NS(
            float32="float32",
            tensor=lambda data, dtype=None, device=None: _FakeTensor(data),
            from_numpy=lambda arr: _FakeTensor(arr),
            cat=lambda items, dim=0: _FakeTensor(np.concatenate([i.data for i in items], axis=dim)),
            inference_mode=lambda: _NoOpCtx(),
            amp=NS(autocast=lambda *_a, **_kw: _NoOpCtx()),
            bfloat16="bfloat16",
            nn=NS(
                functional=NS(
                    interpolate=lambda t, size=None, mode=None, align_corners=None, antialias=None: _FakeTensor(
                        np.zeros((t.shape[0], t.shape[1], size[0], size[1]), dtype=np.float32)
                    )
                )
            ),
        )
        embedder._processor = _FakeProcessor()
        embedder._fast_cfg = embedder._init_fast_preprocess_cfg(embedder._torch, "cpu")
        self.assertIsNotNone(embedder._fast_cfg)

        class _FakeModel:
            def get_image_features(self, pixel_values=None):
                if pixel_values == "fallback_tensor":
                    return _FakeTensor([[0.0, 2.0]])
                return _FakeTensor([[3.0, 4.0]])

        embedder._model = _FakeModel()

        # 非 PIL 输入自动回退至 AutoProcessor
        fb = embedder.embed_images_array([np.zeros((16, 16, 3), dtype=np.uint8)])  # type: ignore[list-item]
        self.assertEqual(len(fallback_calls), 1)
        self.assertAlmostEqual(float(fb[0, 1]), 1.0, places=5)

        try:
            from PIL import Image
        except ImportError:
            Image = None  # type: ignore[assignment]
        if Image is not None:
            fast_list = embedder.embed_images([Image.new("RGB", (64, 64))])
            self.assertEqual(len(fallback_calls), 1)
            self.assertAlmostEqual(fast_list[0][0], 0.6, places=5)
            self.assertAlmostEqual(fast_list[0][1], 0.8, places=5)


if __name__ == "__main__":
    unittest.main()
