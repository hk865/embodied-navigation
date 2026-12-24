"""快速响应 Harness、战术预案与轻量语义锚点共享契约单元测试。"""

from __future__ import annotations

import unittest

from embodied_navigation.agent.contracts import (
    DEFAULT_TACTICAL_PLAYBOOKS,
    DynamicTrackTagRecord,
    DynamicVlnEvalMetrics,
    ExternalQueryPort,
    FastProbeSignal,
    FastSelectorVerdict,
    MemoryAnchorRecord,
    OcrBackend,
    OcrDetection,
    TacticalPlaybook,
    ThreeSegmentContextBundle,
    VALID_ANCHOR_KINDS,
    VALID_PROBE_LEVELS,
)
from embodied_navigation.localization_mapping.semantic_mapping.anchor_contracts import (
    MemoryAnchorRecord as SemanticMemoryAnchorRecord,
)
from embodied_navigation.navigation.yaw_action import LOCAL_ACTION_BOUNDS


class _DummyOcr:
    """用于协议兼容性校验的最小 OCR Stub。"""

    def read_text(self, image, *, box_xyxy=None) -> OcrDetection:
        return OcrDetection(text="B区 会议室\n电梯向右", confidence=0.92, box_xyxy=(1, 2, 30, 40))


class _DummyExternalQuery:
    """用于协议兼容性校验的最小外部询问 Stub。"""

    def query(self, question: str, *, context_hint: str = "", timeout_s: float = 5.0) -> dict:
        return {"ok": True, "answer": "在二楼东侧", "question": question}


class FastHarnessContractsTest(unittest.TestCase):
    """核验冻结契约的构造、边界检查、序列化与跨层协议一致性。"""

    def test_reexport_identity_and_enums(self) -> None:
        self.assertIs(MemoryAnchorRecord, SemanticMemoryAnchorRecord)
        self.assertEqual(VALID_ANCHOR_KINDS, ("object", "signage", "directory"))
        self.assertEqual(VALID_PROBE_LEVELS, ("clear", "watch", "preempt", "escalate"))

    def test_protocols_runtime_checkable(self) -> None:
        ocr = _DummyOcr()
        self.assertIsInstance(ocr, OcrBackend)
        det = ocr.read_text(None)
        self.assertEqual(det.lines, ("B区 会议室", "电梯向右"))
        self.assertEqual(det.to_dict()["box_xyxy"], [1, 2, 30, 40])

        ext = _DummyExternalQuery()
        self.assertIsInstance(ext, ExternalQueryPort)
        self.assertTrue(ext.query("会议室在哪")["ok"])

    def test_anchor_and_dynamic_track_roundtrip(self) -> None:
        anchor = MemoryAnchorRecord(
            anchor_id="a1",
            anchor_kind="directory",
            room_id="lobby",
            floor_id="1F",
            label="floor directory",
            world_center_xyz=(1.0, 2.0, 1.5),
            world_extent_xyz=(0.1, 1.2, 0.8),
            best_keyframe_id="kf_001",
            best_crop_box_xyxy=(10, 20, 100, 120),
            best_crop_path="crops/a1.jpg",
            best_crop_score=0.88,
            embedding=(0.5, 0.5),
            ocr_text="1F 大厅 / 2F 办公区",
            source_observation_id="obs_1",
        )
        restored = MemoryAnchorRecord.from_dict(anchor.to_dict())
        self.assertEqual(restored, anchor)

        with self.assertRaises(ValueError):
            MemoryAnchorRecord(
                anchor_id="bad",
                anchor_kind="invalid_kind",
                room_id="r",
                floor_id="1F",
                label="x",
                world_center_xyz=(0.0, 0.0, 0.0),
                world_extent_xyz=(1.0, 1.0, 1.0),
                best_keyframe_id="kf",
            )

        tag = DynamicTrackTagRecord(
            track_id=7,
            stamp_ns=123456,
            lifecycle="moving",
            center_xyz=(1.0, 2.0, 0.5),
            velocity_xyz=(0.4, 0.0, 0.0),
            extent_xyz=(0.5, 0.5, 1.7),
            occupied_voxel_keys=((1, 2, 3), (1, 2, 4)),
            semantic_label="person",
            label_confidence=0.91,
        )
        self.assertEqual(tag.to_dict()["occupied_voxel_keys"], [[1, 2, 3], [1, 2, 4]])
        self.assertTrue(tag.quarantine_from_static_memory)

    def test_probe_playbooks_verdict_bundle_and_metrics(self) -> None:
        sig = FastProbeSignal(
            stamp_ns=100,
            action_epoch=2,
            state_epoch=3,
            level="preempt",
            flags=("NEAR_DYN",),
            min_clearance_m=0.6,
            nearest_track_id=4,
            nearest_ttc_s=1.2,
            recommended_reflex="HOLD",
        )
        self.assertEqual(sig.to_dict()["flags"], ["NEAR_DYN"])

        with self.assertRaises(ValueError):
            FastProbeSignal(stamp_ns=1, action_epoch=0, state_epoch=0, level="bad")

        for pid in (
            "NOOP",
            "CONT",
            "YIELD_LEFT",
            "YIELD_RIGHT",
            "HOLD_WAIT",
            "STEP_BACK",
            "DETOUR",
            "MARK_HAZARD",
            "ESCALATE_SLOW",
        ):
            self.assertIn(pid, DEFAULT_TACTICAL_PLAYBOOKS)
            pb = DEFAULT_TACTICAL_PLAYBOOKS[pid]
            self.assertIsInstance(pb, TacticalPlaybook)
            self.assertGreaterEqual(pb.duration_s, 0.0)
            self.assertIn("body_forward_mps", pb.to_maneuver_params())

        # 全部默认预案的速度与时长必须严格落在底层 LOCAL_ACTION_BOUNDS 界限内
        for pid, pb in DEFAULT_TACTICAL_PLAYBOOKS.items():
            self.assertLessEqual(
                abs(pb.body_lateral_mps),
                LOCAL_ACTION_BOUNDS["lateral_mps"],
                msg=f"{pid}.body_lateral_mps 超出底层界限",
            )
            self.assertLessEqual(
                abs(pb.yaw_rate_rps),
                LOCAL_ACTION_BOUNDS["yaw_rate_rps"],
                msg=f"{pid}.yaw_rate_rps 超出底层界限",
            )
            self.assertLessEqual(
                pb.duration_s,
                LOCAL_ACTION_BOUNDS["maneuver_max_duration_s"],
                msg=f"{pid}.duration_s 超出底层界限",
            )

        verdict = FastSelectorVerdict(playbook_id="yield_left", risk=2, action_epoch=3, frame_seq=9)
        self.assertEqual(verdict.playbook_id, "YIELD_LEFT")
        self.assertEqual(verdict.to_dict()["risk"], 2)
        with self.assertRaises(ValueError):
            FastSelectorVerdict(playbook_id="CONT", risk=5)

        bundle = ThreeSegmentContextBundle(
            prefix_a_frozen="A",
            prefix_b_warm="B",
            prefix_b_images=("1.jpg", "2.jpg", "3.jpg", "4.jpg"),
            delta_tail_text="D",
            delta_tail_image="5.jpg",
            prefix_revision=2,
        )
        self.assertEqual(len(bundle.prefix_b_images), 4)
        with self.assertRaises(ValueError):
            ThreeSegmentContextBundle(
                prefix_a_frozen="A",
                prefix_b_warm="B",
                prefix_b_images=("1", "2", "3", "4", "5"),
                delta_tail_text="D",
            )

        metrics = DynamicVlnEvalMetrics(
            layer0_probe_hz=20.0,
            layer1_effective_hz=3.0,
            decision_age_p50_ms=700.0,
            decision_age_p95_ms=1050.0,
            max_output_gap_ms=890.0,
            stale_drop_rate=0.05,
            http_429_count=0,
            memory_recall_precision=0.9,
            memory_recall_recall=0.8,
            memory_recall_f1=0.847,
            dynamic_quarantine_leak_count=0,
            vln_sr=0.75,
            vln_spl=0.62,
            dynamic_collision_count=0,
            playbook_trigger_count=3,
        )
        self.assertEqual(metrics.to_dict()["dynamic_quarantine_leak_count"], 0)


if __name__ == "__main__":
    unittest.main()
