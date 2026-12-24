"""Stream 2 轻量语义锚点、OCR 索引、最佳视角保留与 Wave 2A 动态隔离单元测试。"""

from __future__ import annotations

from dataclasses import dataclass
import math
import unittest

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping import (
    CausalMemoryLedger,
    FourDMemoryBridge,
    FourDObjectTracker,
    FourDObservationInput,
    HierarchicalMemoryStore,
    KeyframeSceneGraph,
    SceneDeltaStream,
    TreeGraphRetriever,
    export_dynamic_occupancy_dicts,
)
from embodied_navigation.localization_mapping.semantic_mapping.anchor_contracts import (
    DynamicTrackTagRecord,
    MemoryAnchorRecord,
    OcrBackend,
    OcrDetection,
)
from embodied_navigation.localization_mapping.semantic_mapping.anchor_index import (
    AnchorIndex,
    CallableOcrBackend,
    MockOcrBackend,
)
from embodied_navigation.localization_mapping.semantic_mapping.dynamic_tag_bridge import (
    DynamicTrackTagger,
    sync_quarantine_to_memory,
)
from embodied_navigation.localization_mapping.semantic_mapping.hierarchical_memory.types import (
    ObjectEvidenceMeta,
)
from embodied_navigation.localization_mapping.semantic_mapping.memory_ir import (
    EntityObservationEvent,
    ObservationEvent,
    RetrievalIndexView,
    SpatioTemporalMemoryLog,
    StateTransitionEvent,
)


@dataclass
class _FakeShadowTrackSnapshot:
    """模拟 Wave 2A ``ShadowTrackSnapshot`` 的鸭子类型测试桩。"""

    track_id: int
    stamp_ns: int
    lifecycle: str
    center: tuple[float, float, float]
    velocity: tuple[float, float, float]
    extent_xyz: tuple[float, float, float]
    occupied_voxel_keys: tuple[tuple[int, int, int], ...]
    point_indices: tuple[int, ...]


@dataclass
class _FakeShadowStepOutput:
    """模拟 Wave 2A ``ShadowStepOutput`` 的鸭子类型测试桩。"""

    stamp_ns: int
    tracks: tuple[_FakeShadowTrackSnapshot, ...]


class TestDynamicQuarantineIsolation(unittest.TestCase):
    """验证动态代理与 Wave 2A 动态隔离区在全条静态记忆链路中的零泄漏隔离。"""

    def test_four_d_bridge_blocks_dynamic_agent_from_static_retriever_but_keeps_occ_export(
        self,
    ) -> None:
        tracker = FourDObjectTracker()
        stream = SceneDeltaStream()
        retriever = TreeGraphRetriever(delta_stream=stream)
        bridge = FourDMemoryBridge(delta_stream=stream)

        tracker.ledger.publish_submap_pose("sm0", 0, np.eye(4), published_ns=0)
        static_obs = FourDObservationInput(
            observation_id="obs_0",
            observation_time_ns=1_000_000_000,
            submap_id="sm0",
            label="chair",
            local_center_xyz=(3.0, 0.0, 0.0),
            extent_xyz=(0.6, 0.6, 0.8),
            movable_class="movable_furniture",
            appearance_vector=(1.0, 0.0, 0.0),
        )
        # 故意使用同类标签或相似外观测试：dynamic_agent 绝不能泄漏到静态检索。
        dynamic_obs = FourDObservationInput(
            observation_id="obs_0",
            observation_time_ns=1_000_000_000,
            submap_id="sm0",
            label="person",
            local_center_xyz=(2.0, 1.0, 0.85),
            extent_xyz=(0.5, 0.5, 1.7),
            movable_class="dynamic_agent",
            track_id="ped_1",
            appearance_vector=(0.0, 1.0, 0.0),
            velocity_xyz_mps=(0.8, 0.0, 0.0),
        )
        tracker.step_observations(
            [static_obs, dynamic_obs],
            pose_revision=0,
            step_time_ns=1_000_000_000,
        )
        bridge.sync_from_tracker(
            tracker,
            retriever=retriever,
            as_of_ns=1_000_000_000,
            pose_revision=0,
        )

        # 1) 静态检索中不应出现任何 dynamic_agent（dynamic_quarantine_leak_count == 0）。
        person_cands = bridge.retrieve_active_candidates(
            retriever,
            "person",
            as_of_ns=1_000_000_000,
            pose_revision=0,
        )
        self.assertEqual(person_cands, [])

        raw_res = retriever.retrieve(
            "person",
            as_of_ns=1_000_000_000,
            pose_revision=0,
            emit_deltas=False,
        )
        self.assertFalse(any(c.label == "person" for c in raw_res.candidates))

        # 2) 静态家具仍可正常召回。
        chair_cands = bridge.retrieve_active_candidates(
            retriever,
            "chair",
            as_of_ns=1_000_000_000,
            pose_revision=0,
        )
        self.assertEqual(len(chair_cands), 1)
        self.assertEqual(chair_cands[0].label, "chair")

        # 3) export_dynamic_occupancy_dicts 仍向仲裁器输出动态障碍物。
        occ = export_dynamic_occupancy_dicts(
            four_d_tracker=tracker,
            as_of_ns=1_000_000_000,
            pose_revision=0,
            robot_xyz_m=(0.0, 0.0, 0.0),
            goal_xyz_m=(4.0, 0.0, 0.0),
        )
        self.assertEqual(len(occ), 1)
        self.assertEqual(occ[0]["track_id"], "ped_1")
        self.assertEqual(occ[0]["occupancy"], "occupied")

    def test_hierarchical_memory_quarantine_blocks_fusion_and_filters_retrieval(
        self,
    ) -> None:
        graph = KeyframeSceneGraph()
        graph.add_keyframe("kf_1", np.eye(4))
        store = HierarchicalMemoryStore(graph)

        # 先在 (1.0, 0.0, 0.5) 写入一个静态物体，再对 (4.0, 0.0, 0.8) 区域施加动态隔离。
        static_node, st_static = store.add_or_fuse_object_with_status(
            "chair",
            "kf_1",
            (1.0, 0.0, 0.5),
            producer="sam3_depth_grounded",
        )
        self.assertIsNotNone(static_node)
        self.assertEqual(st_static, "created")

        # 先在 (4.0, 0.0, 0.8) 写入一个既有静态对象，随后该坐标被 2A 动态区覆盖。
        stale_victim, _ = store.add_or_fuse_object_with_status(
            "cart",
            "kf_1",
            (4.0, 0.0, 0.8),
            producer="sam3_depth_grounded",
        )
        self.assertIsNotNone(stale_victim)

        q_rec = DynamicTrackTagRecord(
            track_id=101,
            stamp_ns=1_000_000_000,
            lifecycle="moving",
            center_xyz=(4.0, 0.0, 0.8),
            velocity_xyz=(0.6, 0.0, 0.0),
            extent_xyz=(0.8, 0.8, 1.4),
            occupied_voxel_keys=((20, 0, 4),),
            semantic_label="cart",
            label_confidence=0.88,
            quarantine_from_static_memory=True,
        )
        self.assertEqual(store.register_dynamic_quarantine([q_rec], voxel_size_m=0.2), 1)
        self.assertTrue(store.is_point_in_dynamic_quarantine((4.1, 0.1, 0.8)))
        self.assertIsNotNone(store.quarantine_check((4.0, 0.0, 0.8)))
        self.assertFalse(store.is_point_in_dynamic_quarantine((1.0, 0.0, 0.5)))

        # 落入隔离区的新观测禁止写入静态 graph.objects。
        blocked_node, blocked_status = store.add_or_fuse_object_with_status(
            "person",
            "kf_1",
            (4.05, 0.05, 0.8),
            producer="sam3_depth_grounded",
        )
        self.assertIsNone(blocked_node)
        self.assertEqual(blocked_status, "quarantined_dynamic")
        self.assertEqual(len(store.graph.objects), 2)

        # l2_submap_entities 与 coarse_to_fine_search 必须屏蔽隔离区内的对象。
        l2_cart = store.l2_submap_entities(label="cart")
        self.assertEqual(l2_cart["objects"], [])
        c2f_cart = store.coarse_to_fine_search("cart")
        self.assertEqual(c2f_cart["top_objects"], [])

        # 非隔离静态对象仍正常可见。
        self.assertEqual(len(store.l2_submap_entities(label="chair")["objects"]), 1)

        # 序列化往返需保留动态隔离区。
        restored = HierarchicalMemoryStore.from_dict(store.to_dict())
        self.assertTrue(restored.is_point_in_dynamic_quarantine((4.0, 0.0, 0.8)))

        # 过期清理后，隔离解除，新静态对象可恢复登记与召回。
        removed = store.clear_expired_quarantine(
            now_ns=5_000_000_000,
            max_age_ns=2_000_000_000,
        )
        self.assertEqual(removed, 1)
        self.assertFalse(store.is_point_in_dynamic_quarantine((4.0, 0.0, 0.8)))
        self.assertEqual(len(store.l2_submap_entities(label="cart")["objects"]), 1)

    def test_memory_ir_retrieval_index_view_excludes_dynamic_and_quarantined_entities(
        self,
    ) -> None:
        obs = ObservationEvent("f1", 10, "room_a", np.eye(4), "cam", {"rgb": ["f1.png"]}, 0)
        static_chair = EntityObservationEvent(
            "ev_static",
            "chair_1",
            "f1",
            10,
            10,
            (1.0, 0.0, 0.0),
            (0.6, 0.6, 0.8),
            "chair",
            0.92,
            None,
            {"track": {"movable_class": "movable_furniture"}},
        )
        dyn_person = EntityObservationEvent(
            "ev_dyn",
            "ped_1",
            "f1",
            10,
            10,
            (2.0, 0.0, 0.0),
            (0.5, 0.5, 1.7),
            "person",
            0.95,
            None,
            {"track": {"movable_class": "dynamic_agent"}},
        )
        later_quarantined_box = EntityObservationEvent(
            "ev_box",
            "box_1",
            "f1",
            10,
            10,
            (3.0, 0.0, 0.0),
            (0.5, 0.5, 0.5),
            "cart",
            0.88,
            None,
            {"movable_class": "movable_furniture"},
        )
        q_transition = StateTransitionEvent(
            "tr_q",
            "box_1",
            20,
            "existence",
            "quarantined_dynamic",
            {"quarantined_dynamic": True},
            "2A track attached",
        )
        log = SpatioTemporalMemoryLog([obs, static_chair, dyn_person, later_quarantined_box, q_transition])

        # t=15 时 box_1 尚未被动态隔离，而 ped_1 一开始即为 dynamic_agent。
        view_15 = log.slice(15).materialize(RetrievalIndexView())
        self.assertEqual([e.entity_id for e in view_15.search("chair")], ["chair_1"])
        self.assertEqual(view_15.search("person"), ())
        self.assertEqual([e.entity_id for e in view_15.search("cart")], ["box_1"])

        # t=25 时 box_1 已被标记隔离，静态视图不可再召回。
        view_25 = log.slice(25).materialize(RetrievalIndexView())
        self.assertEqual(view_25.search("cart"), ())
        self.assertTrue(view_25.is_quarantined("ped_1"))
        self.assertTrue(view_25.is_quarantined("box_1"))


class TestDynamicTagBridgeAndSync(unittest.TestCase):
    """验证 Wave 2A 鸭子类型标签桥接与跨库动态隔离同步。"""

    def test_duck_typed_tagger_with_and_without_vision_and_sync(self) -> None:
        prompts = {
            "person": np.array([1.0, 0.0, 0.0, 0.0]),
            "cart": np.array([0.0, 1.0, 0.0, 0.0]),
            "vehicle": np.array([0.0, 0.0, 1.0, 0.0]),
            "moving door": np.array([0.0, 0.0, 0.0, 1.0]),
        }
        crops = {
            "crop_person": np.array([0.95, 0.05, 0.0, 0.0]),
            "crop_cart": np.array([0.0, 0.9, 0.1, 0.0]),
        }
        step_out = _FakeShadowStepOutput(
            stamp_ns=2_500_000_000,
            tracks=(
                _FakeShadowTrackSnapshot(
                    track_id=1,
                    stamp_ns=2_500_000_000,
                    lifecycle="moving",
                    center=(5.0, 1.0, 0.8),
                    velocity=(0.9, 0.0, 0.0),
                    extent_xyz=(0.6, 0.6, 1.7),
                    occupied_voxel_keys=((25, 5, 4),),
                    point_indices=(10, 11, 12),
                ),
                _FakeShadowTrackSnapshot(
                    track_id=2,
                    stamp_ns=2_500_000_000,
                    lifecycle="expired",
                    center=(8.0, 2.0, 0.4),
                    velocity=(0.0, 0.0, 0.0),
                    extent_xyz=(0.5, 0.5, 0.8),
                    occupied_voxel_keys=(),
                    point_indices=(),
                ),
            ),
        )

        # 1) 注入 SigLIP 风格视觉/文本编码器时能正确打上语义标签。
        tagger = DynamicTrackTagger(
            embed_image=lambda crop: crops.get(crop),
            embed_text=lambda text: prompts.get(text),
        )
        records = tagger.tag_step_output(step_out, crops_by_track_id={1: "crop_person"})
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].semantic_label, "person")
        self.assertGreater(records[0].label_confidence, 0.9)
        self.assertTrue(records[0].quarantine_from_static_memory)
        self.assertFalse(records[1].quarantine_from_static_memory)

        # 2) 无视觉编码器时安全退回 dynamic_unknown。
        no_vis_tagger = DynamicTrackTagger()
        no_vis_recs = no_vis_tagger.tag_step_output(step_out)
        self.assertEqual(no_vis_recs[0].semantic_label, "dynamic_unknown")
        self.assertEqual(no_vis_recs[0].label_confidence, 0.0)

        # 3) sync_quarantine_to_memory 联动更新 store / bridge / retriever / anchor_index。
        graph = KeyframeSceneGraph()
        graph.add_keyframe("kf_0", np.eye(4))
        store = HierarchicalMemoryStore(graph)
        bridge = FourDMemoryBridge()
        retriever = TreeGraphRetriever()
        anchor_idx = AnchorIndex()
        anchor_idx.upsert_anchor(
            MemoryAnchorRecord(
                anchor_id="a_overlap",
                anchor_kind="object",
                room_id="hall",
                floor_id="1F",
                label="backpack",
                world_center_xyz=(5.1, 1.0, 0.8),
                world_extent_xyz=(0.3, 0.3, 0.4),
                best_keyframe_id="kf_0",
            )
        )

        summary = sync_quarantine_to_memory(
            records,
            store=store,
            bridge=bridge,
            retriever=retriever,
            anchor_index=anchor_idx,
            voxel_size_m=0.2,
        )
        self.assertEqual(summary["targets_updated"], 4)
        self.assertTrue(store.is_point_in_dynamic_quarantine((5.0, 1.0, 0.8)))
        self.assertTrue(bridge.is_point_in_dynamic_quarantine((5.0, 1.0, 0.8)))
        self.assertTrue(retriever.is_point_in_dynamic_quarantine((5.0, 1.0, 0.8)))
        self.assertTrue(anchor_idx.get_anchor("a_overlap").quarantined_dynamic)
        self.assertEqual(anchor_idx.query_anchors(text_query="backpack"), [])


class TestAnchorIndexOcrAndBestCropRetention(unittest.TestCase):
    """验证轻量锚点最佳视角裁剪保留、OCR 后端与路标/导览图检索加权。"""

    def test_ocr_backends_protocol_and_anchor_index_best_crop_retention(self) -> None:
        mock_ocr = MockOcrBackend(
            responses={
                ("dir_img", (10, 20, 200, 180)): OcrDetection(
                    text="2F 会议室B ->\n电梯左转",
                    confidence=0.94,
                    box_xyxy=(10, 20, 200, 180),
                )
            }
        )
        call_ocr = CallableOcrBackend(lambda img, box_xyxy=None: f"{img}:Room 204")
        self.assertIsInstance(mock_ocr, OcrBackend)
        self.assertIsInstance(call_ocr, OcrBackend)
        self.assertEqual(call_ocr.read_text("sign").text, "sign:Room 204")

        idx = AnchorIndex()
        high_emb = (1.0, 0.0, 0.0)
        low_emb = (0.0, 1.0, 0.0)

        # 写入高分最佳视角裁剪。
        rec1, st1 = idx.upsert_anchor(
            MemoryAnchorRecord(
                anchor_id="dir_lobby",
                anchor_kind="directory",
                room_id="lobby",
                floor_id="1F",
                label="floor directory",
                world_center_xyz=(2.0, 0.0, 1.5),
                world_extent_xyz=(0.1, 1.2, 0.8),
                best_keyframe_id="kf_good",
                best_crop_box_xyxy=(10, 20, 200, 180),
                best_crop_path="crops/dir_good.jpg",
                best_crop_score=0.92,
                embedding=high_emb,
            )
        )
        self.assertEqual(st1, "created")
        self.assertEqual(rec1.best_crop_path, "crops/dir_good.jpg")

        # 随后到达低分视角裁剪，不得覆盖最佳裁剪框/路径，也不得平均模糊视觉向量。
        rec2, st2 = idx.upsert_anchor(
            MemoryAnchorRecord(
                anchor_id="dir_lobby",
                anchor_kind="directory",
                room_id="lobby",
                floor_id="1F",
                label="floor directory",
                world_center_xyz=(2.0, 0.0, 1.5),
                world_extent_xyz=(0.1, 1.2, 0.8),
                best_keyframe_id="kf_blur",
                best_crop_box_xyxy=(0, 0, 50, 50),
                best_crop_path="crops/dir_blur.jpg",
                best_crop_score=0.45,
                embedding=low_emb,
            )
        )
        self.assertEqual(st2, "merged_metadata")
        self.assertEqual(rec2.best_keyframe_id, "kf_good")
        self.assertEqual(rec2.best_crop_path, "crops/dir_good.jpg")
        self.assertEqual(rec2.best_crop_score, 0.92)
        self.assertEqual(rec2.embedding, high_emb)

        # 挂载 OCR 识别结果并检索。
        det = idx.attach_ocr("dir_lobby", mock_ocr, "dir_img")
        self.assertIsNotNone(det)
        self.assertIn("会议室B", idx.get_anchor("dir_lobby").ocr_text)

        # 添加一个普通物体与一个被隔离的路标，核验 OCR + 导览图加权与自动隔离排除。
        idx.upsert_anchor(
            MemoryAnchorRecord(
                anchor_id="obj_chair",
                anchor_kind="object",
                room_id="lobby",
                floor_id="1F",
                label="会议室B 椅子",
                world_center_xyz=(3.0, 0.0, 0.5),
                world_extent_xyz=(0.6, 0.6, 0.8),
                best_keyframe_id="kf_chair",
                best_crop_score=0.90,
                embedding=(0.5, 0.5, 0.0),
            )
        )
        idx.upsert_anchor(
            MemoryAnchorRecord(
                anchor_id="dyn_sign",
                anchor_kind="signage",
                room_id="lobby",
                floor_id="1F",
                label="会议室B 移动牌",
                world_center_xyz=(4.0, 0.0, 1.0),
                world_extent_xyz=(0.3, 0.5, 0.5),
                best_keyframe_id="kf_dyn",
                best_crop_score=0.99,
                ocr_text="会议室B",
                quarantined_dynamic=True,
            )
        )

        hits = idx.query_anchors(
            floor_id="1F",
            room_id="lobby",
            text_query="会议室B",
            query_embedding=(1.0, 0.0, 0.0),
        )
        self.assertEqual([h.anchor.anchor_id for h in hits], ["dir_lobby", "obj_chair"])
        self.assertIn("ocr_text", hits[0].match_reasons)
        self.assertIn("directory_boost", hits[0].match_reasons)
        self.assertEqual(
            [h.anchor.anchor_id for h in idx.query_anchors(anchor_kind="directory")],
            ["dir_lobby"],
        )

        # 序列化往返一致性检查。
        restored = AnchorIndex.from_dict(idx.to_dict())
        self.assertEqual(restored.get_anchor("dir_lobby"), idx.get_anchor("dir_lobby"))

    def test_hierarchical_memory_object_evidence_meta_best_crop_and_signage_search(
        self,
    ) -> None:
        meta = ObjectEvidenceMeta(
            object_id="obj_1",
            anchor_kind="signage",
            best_crop_box_xyxy=(5, 10, 80, 90),
            best_crop_path="crops/sign_1.png",
            best_crop_score=0.85,
            ocr_text="Exit Stairs ->",
        )
        meta_rt = ObjectEvidenceMeta.from_dict(meta.to_dict())
        self.assertEqual(meta_rt.anchor_kind, "signage")
        self.assertEqual(meta_rt.best_crop_box_xyxy, (5, 10, 80, 90))
        self.assertEqual(meta_rt.best_crop_path, "crops/sign_1.png")
        self.assertAlmostEqual(meta_rt.best_crop_score, 0.85, places=4)
        self.assertEqual(meta_rt.ocr_text, "Exit Stairs ->")

        graph = KeyframeSceneGraph()
        graph.add_keyframe("kf_1", np.eye(4))
        graph.add_keyframe("kf_2", np.eye(4))
        store = HierarchicalMemoryStore(graph)

        # 首次低分视角写入。
        n_sign, st1 = store.add_or_fuse_object_with_status(
            "wall sign",
            "kf_1",
            (2.0, 0.0, 1.5),
            producer="sam3_depth_grounded",
            embedding=(0.0, 1.0, 0.0),
            anchor_kind="signage",
            best_crop_box_xyxy=(0, 0, 20, 20),
            best_crop_path="crops/sign_low.jpg",
            best_crop_score=0.40,
            ocr_text="Exit",
        )
        self.assertEqual(st1, "created")

        # 更高分视角融合：应替换最佳裁剪图与向量（无盲目平均）。
        _, st2 = store.add_or_fuse_object_with_status(
            "wall sign",
            "kf_2",
            (2.05, 0.0, 1.5),
            producer="sam3_depth_grounded",
            embedding=(1.0, 0.0, 0.0),
            anchor_kind="signage",
            best_crop_box_xyxy=(10, 10, 100, 100),
            best_crop_path="crops/sign_best.jpg",
            best_crop_score=0.95,
            ocr_text="Exit Conference Room 204",
        )
        self.assertEqual(st2, "fused")
        s_meta = store.object_metadata(n_sign.object_id)
        self.assertEqual(s_meta.best_crop_path, "crops/sign_best.jpg")
        self.assertEqual(s_meta.best_crop_score, 0.95)
        self.assertEqual(s_meta.embedding, (1.0, 0.0, 0.0))

        # 第三次低分视角到达：不得覆盖或模糊最佳视角向量。
        store.add_or_fuse_object_with_status(
            "wall sign",
            "kf_2",
            (2.02, 0.0, 1.5),
            producer="sam3_depth_grounded",
            embedding=(0.0, 0.0, 1.0),
            anchor_kind="signage",
            best_crop_box_xyxy=(1, 1, 10, 10),
            best_crop_path="crops/sign_worst.jpg",
            best_crop_score=0.20,
        )
        self.assertEqual(s_meta.best_crop_path, "crops/sign_best.jpg")
        self.assertEqual(s_meta.embedding, (1.0, 0.0, 0.0))

        # 写入一个普通桌面物品（同含 Conference 关键词），测试 prioritize_signage=True 优先召回路标。
        store.add_or_fuse_object_with_status(
            "conference chair",
            "kf_1",
            (5.0, 0.0, 0.4),
            producer="sam3_depth_grounded",
        )
        res = store.coarse_to_fine_search(
            "Conference Room 204",
            prioritize_signage=True,
        )
        self.assertTrue(len(res["top_objects"]) >= 1)
        self.assertEqual(res["top_objects"][0]["object_id"], n_sign.object_id)
        self.assertEqual(res["top_objects"][0]["anchor_kind"], "signage")

        # 测试 anchor_kinds 过滤仅返回 signage/directory。
        res_only_sign = store.coarse_to_fine_search(
            "conference",
            anchor_kinds=("signage", "directory"),
        )
        self.assertEqual(
            [row["object_id"] for row in res_only_sign["top_objects"]],
            [n_sign.object_id],
        )

    def test_projected_track_bbox_and_roi_cropper(self) -> None:
        from embodied_navigation.localization_mapping.semantic_mapping.dynamic_tag_bridge import (
            DynamicTrackTagger,
            crop_track_roi,
            make_projected_crop_extractor,
            project_track_bbox_xyxy,
        )

        # 相机位于原点、沿 +Z 朝前看（单位矩阵 T_wc）
        t_wc = np.eye(4, dtype=np.float64)
        box = project_track_bbox_xyxy(
            (0.0, 0.0, 4.0),
            (0.8, 1.6, 0.6),
            t_wc,
            fx=500.0,
            fy=500.0,
            cx=320.0,
            cy=240.0,
            width=640,
            height=480,
        )
        self.assertIsNotNone(box)
        x1, y1, x2, y2 = box  # type: ignore[misc]
        self.assertTrue(0 <= x1 < x2 <= 640)
        self.assertTrue(0 <= y1 < y2 <= 480)
        # 位于相机后方的目标必须拒收
        self.assertIsNone(
            project_track_bbox_xyxy(
                (0.0, 0.0, -3.0),
                (0.8, 1.6, 0.6),
                t_wc,
                fx=500.0,
                fy=500.0,
                cx=320.0,
                cy=240.0,
                width=640,
                height=480,
            )
        )
        # 贴边越界目标应安全钳位至画面内（x=1.8±0.6, z=3.0±0.3 -> u≈520..760 钳位至 640）
        edge_box = project_track_bbox_xyxy(
            (1.8, 0.0, 3.0),
            (1.2, 1.6, 0.6),
            t_wc,
            fx=500.0,
            fy=500.0,
            cx=320.0,
            cy=240.0,
            width=640,
            height=480,
        )
        self.assertIsNotNone(edge_box)
        self.assertEqual(edge_box[2], 640)  # type: ignore[index]

        # numpy ndarray 与 PIL Image 裁剪兼容，小框过滤
        img_arr = np.zeros((480, 640, 3), dtype=np.uint8)
        roi_arr = crop_track_roi(img_arr, box, padding_ratio=0.1, min_size_px=16)
        self.assertIsNotNone(roi_arr)
        self.assertGreater(roi_arr.shape[0], y2 - y1)
        self.assertIsNone(crop_track_roi(img_arr, (10, 10, 14, 14), padding_ratio=0.0, min_size_px=16))

        try:
            from PIL import Image
        except ImportError:
            Image = None  # type: ignore[assignment]
        if Image is not None:
            pil_img = Image.fromarray(img_arr)
            roi_pil = crop_track_roi(pil_img, box, padding_ratio=0.1, min_size_px=16)
            self.assertIsNotNone(roi_pil)
            self.assertEqual(roi_pil.size, (roi_arr.shape[1], roi_arr.shape[0]))

        seen_crops: list[object] = []

        def _fake_embed_img(crop):
            seen_crops.append(crop)
            return [1.0, 0.0]

        tagger = DynamicTrackTagger(
            embed_image=_fake_embed_img,
            embed_text=lambda text: [1.0, 0.0] if text == "person" else [0.0, 1.0],
            min_confidence=0.5,
        )
        extractor = make_projected_crop_extractor(
            img_arr,
            t_wc,
            fx=500.0,
            fy=500.0,
            cx=320.0,
            cy=240.0,
        )
        records = tagger.tag_step_output(
            [
                {
                    "track_id": 7,
                    "stamp_ns": 1_000_000_000,
                    "lifecycle": "confirmed",
                    "center_xyz": (0.0, 0.0, 4.0),
                    "velocity_xyz": (0.4, 0.0, 0.0),
                    "extent_xyz": (0.8, 1.6, 0.6),
                }
            ],
            crop_extractor=extractor,
        )
        self.assertEqual(len(seen_crops), 1)
        self.assertEqual(records[0].semantic_label, "person")


if __name__ == "__main__":
    unittest.main()
