"""B1 + B3 + B4 因果前缀、回放与原子回滚一致性单元测试。"""

from __future__ import annotations

from contextlib import nullcontext
import fcntl
import gzip
import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.agent.adapters import habitat_official_episodes as official
from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon
from embodied_navigation.agent.runtime import (
    AssistantTurn,
    EmbodiedAgentRuntime,
    PrefixStableContextManager,
    StrictIngestParityError,
    ToolCall,
    ToolSpec,
    TurnUsage,
)
from embodied_navigation.agent.tools import (
    ObjectNavFinishVerifier,
    measure_detection_foreground_depth_m,
    replay_run_directory,
)
from embodied_navigation.agent.tools.embodied_tools.context import _ToolContext
from embodied_navigation.agent.tools.embodied_tools.memory_vision import (
    _VLM_KEYFRAME_WHITELIST,
    _VLM_OBJECT_WHITELIST,
    handle_observe_landmark,
    handle_query_world,
)
from embodied_navigation.agent.tools.observation_frames import ObservationFrameStore
from embodied_navigation.localization_mapping.semantic_mapping import (
    EDGE_APPEARANCE_CROSS_VIEW,
    CausalMemoryLedger,
    HierarchicalMemoryStore,
    HybridSceneStore,
    ImmutableObservation,
    InstanceObservationLink,
    TreeGraphRetriever,
)
from embodied_navigation.planning.exploration.habitat_memory_runner.occupancy_grid import (
    DepthOccupancyGrid,
)
from embodied_navigation.localization_mapping.semantic_mapping.scene_graph import (
    DoorwayEdge,
    StairEdge,
    KeyframeSceneGraph,
)
from embodied_navigation.perception.vision_tools import VisionDetection, ground_mask_with_depth

from b1_b3_b4_test_fixtures import (
    _AgentStateObj,
    _QuatObj,
    _SurroundDummySim,
    _TrackingVisionClient,
    _se3_zup,
)


class TestB1B3B4CausalParity(unittest.TestCase):
    """B1 + B3 + B4 因果前缀、回放与原子回滚一致性单元测试。"""

    def test_historical_replay_blocks_future_doorway_and_pose_revision_leak(self) -> None:
        """验证在 t1 后追加门洞拓扑边与 pose_revision=1，重查 as_of_ns=t1 时修订号与候选零泄漏。"""
        with tempfile.TemporaryDirectory() as td:
            sim = _SurroundDummySim(use_sensor_states=True)
            vis = _TrackingVisionClient()
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                vision_client=vis,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            t1 = daemon._last_ledger_ts_ns
            kf1 = daemon.current_kf_id
            assert kf1 is not None
            snap_before = daemon.query_world_memory("table", robot_xyz=(0.0, 0.0, 0.0), as_of_ns=t1)
            self.assertEqual(snap_before["pose_revision"], 0)

            # 未来才识别出绑定到早期锚帧 kf1 的门洞边，且随后升级子图位姿到 pose_revision=1
            daemon.memory.graph.doorways.append(
                DoorwayEdge(
                    room_a="kitchen",
                    room_b="hallway",
                    gateway_xyz=[1.0, 1.0, 0.0],
                    clearance_m=1.1,
                    bottleneck_anchor_ids=[kf1],
                )
            )
            sim.agents[0].pos_hab = (0.0, 0.0, -3.0)
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            sid = next(iter(daemon._submap_poses_world.keys()))
            daemon.reproject_pose_revision({sid: _se3_zup((3.0, 0.0, 0.0), 0.0)}, pose_revision=1)

            # 仅传 as_of_ns=t1 不传 pose_revision 时，必须按 t1 账本解析 pose_revision=0 且完整匹配 snap_before
            snap_after = daemon.query_world_memory("table", robot_xyz=(0.0, 0.0, 0.0), as_of_ns=t1)
            self.assertEqual(snap_after["pose_revision"], 0)
            self.assertEqual(snap_after, snap_before)

    def test_live_topology_queries_preserve_index_without_disk_rebuild(self) -> None:
        """逐帧查询同步新网关，几何重建仅在显式请求时发生。"""
        with tempfile.TemporaryDirectory() as td, patch.object(
            HybridSceneStore, "build_from_causal_ledger", wraps=HybridSceneStore.build_from_causal_ledger
        ) as rebuild:
            sim = _SurroundDummySim(use_sensor_states=True)
            sim.obs["color_sensor"] = np.full((256, 256, 3), 120, dtype=np.uint8)
            depth = np.full((256, 256), 2.5, dtype=np.float32)
            depth[96:176, 96:176] = 1.4
            sim.obs["depth_sensor"] = depth
            daemon = HabitatWorldDaemon(sim=sim, output_dir=Path(td), memory_backend="tree_graph", ingest_views="front")
            retriever = daemon.tree_retriever
            ids = []
            for step in range(6):
                sim.agents[0].pos_hab = (3.0 * step, 0.0, 0.0)
                daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
                ids.append(daemon.current_kf_id)
                if step >= 1:
                    daemon.memory.graph.doorways.append(
                        DoorwayEdge("kitchen", "hall", [1.5, 0.0, 0.0], 1.0, ids[:2])
                    )
                if step >= 3:
                    daemon.memory.graph.stairs.append(
                        StairEdge("flight", "floor_0", "floor_1", ids[2:4], [6., 0., 0.], [9., 0., 2.])
                    )
                daemon.query_world_memory("chair")
                self.assertIs(daemon.tree_retriever, retriever)
                self.assertEqual(rebuild.call_count, 0)
                self.assertFalse(any(nid.startswith("geom:") for nid in retriever.graph._nodes))
                if step >= 1:
                    self.assertTrue(any(e.metadata.get("relation") == "doorway_pass"
                                        for e in retriever.graph.outgoing_edges(f"obs:{ids[1]}")))
                if step >= 3:
                    self.assertTrue(any(e.dst_id == "floor:floor_1"
                                        for e in retriever.graph.outgoing_edges(f"obs:{ids[3]}")))
            daemon.sync_tree_graph_retriever(rebuild_hybrid=True)
            self.assertEqual(rebuild.call_count, 1)
            self.assertIsNot(daemon.tree_retriever, retriever)
            self.assertGreater(len(daemon.hybrid_store.anchor_poses_world), 0)
            indexed = daemon.tree_retriever
            geom = next(n for n in indexed.graph._nodes.values() if n.node_id.startswith("geom:"))
            as_of = daemon.query_world_memory("chair")["as_of_ns"]
            before = geom.resolve_snapshot(as_of_ns=as_of, pose_revision=0)
            self.assertIsNotNone(before)
            sim.agents[0].pos_hab = (18., 0., 0.)
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            daemon.query_world_memory("chair")
            self.assertEqual(rebuild.call_count, 1)
            self.assertIs(daemon.tree_retriever, indexed)
            after = indexed.graph._nodes[geom.node_id].resolve_snapshot(as_of_ns=as_of, pose_revision=0)
            self.assertIs(after, before)
            # 新修订重放几何后，同一历史截止点的独立检索仍能恢复原锚点。
            sid = next(iter(daemon._submap_poses_world))
            daemon.reproject_pose_revision({sid: _se3_zup((1., 0., 0.), 0.)}, pose_revision=1)
            historical, _ = daemon._build_isolated_prefix_retriever(as_of, 0)
            restored = historical.graph._nodes[geom.node_id].resolve_snapshot(as_of_ns=as_of, pose_revision=0)
            np.testing.assert_allclose(restored.p_submap, before.p_submap)

    def test_tree_rebuild_preserves_existing_appearance_edges_after_new_keyframe(self) -> None:
        """验证摄入 C 触发全前缀重建后，先前 A-B 跨视角外观边仍完整保留在图索引中。"""

        class _SeqEmbedVision(_TrackingVisionClient):
            def __init__(self) -> None:
                super().__init__()
                self._vecs = [
                    (1.0, 0.0, 0.0, 0.0),
                    (0.99, 0.14, 0.0, 0.0),
                    (0.0, 0.0, 1.0, 0.0),
                ]
                self._idx = 0

            def embed_image(self, image: object) -> tuple[float, ...]:
                self.embed_image_calls += 1
                v = self._vecs[min(self._idx, len(self._vecs) - 1)]
                self._idx += 1
                return v

        with tempfile.TemporaryDirectory() as td:
            sim = _SurroundDummySim(use_sensor_states=True)
            vis = _SeqEmbedVision()
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                vision_client=vis,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            # 摄入 A 与 B（外观相似），先同步一次并验证 A-B 外观边已建立
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            sim.agents[0].pos_hab = (0.0, 0.0, -3.0)
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            daemon.sync_tree_graph_retriever()
            assert daemon.tree_retriever is not None
            ab_edges_before = [
                e for e in daemon.tree_retriever.graph._edges.values()
                if e.edge_kind == EDGE_APPEARANCE_CROSS_VIEW and "kf_0001" in e.edge_id and "kf_0002" in e.edge_id
            ]
            self.assertGreaterEqual(len(ab_edges_before), 1)
            recompute_before = daemon.tree_retriever.appearance_index.recompute_count

            # 摄入正交外观 C 触发全前缀重建后，原 A-B 外观边必须依然存在且零特征重算
            sim.agents[0].pos_hab = (0.0, 0.0, -6.0)
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=False)
            daemon.sync_tree_graph_retriever()
            ab_edges_after = [
                e for e in daemon.tree_retriever.graph._edges.values()
                if e.edge_kind == EDGE_APPEARANCE_CROSS_VIEW and "kf_0001" in e.edge_id and "kf_0002" in e.edge_id
            ]
            self.assertGreaterEqual(len(ab_edges_after), 1)
            self.assertEqual(daemon.tree_retriever.appearance_index.recompute_count, recompute_before)

    def test_per_frame_producer_provenance_landmark_suppression_and_9plus_kf_sync(self) -> None:
        """验证逐帧 producer 防借用、否定地标抑制、以及第 9 帧以上融合仍随 sync_poses 同步重投影。"""
        with tempfile.TemporaryDirectory() as td:
            sim = _SurroundDummySim(use_sensor_states=True)
            vis = _TrackingVisionClient()
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                vision_client=vis,
                memory_backend="tree_graph",
                ingest_views="front",
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            table_node = next(o for o in daemon.memory.graph.objects.values() if o.label == "table")
            daemon.memory.update_object_belief(table_node.object_id, status="refuted", note="bad")
            daemon.sync_object_belief_to_causal_ledger(table_node.object_id, status="refuted")

            # 1. observe_landmark 对已被否定的标签必须被抑制，绝不能写入 causal_ledger
            lm_ctx = _ToolContext(
                daemon=daemon,
                active_target_getter=lambda: "table",
                step_goal_fn=lambda g: {"status": "completed"},
                step_primitives_fn=lambda a, c: {"status": "completed"},
                step_stairs_fn=None,
                record_zone_annotation_fn=None,
                out_root=Path(td),
                frames_dir=Path(td) / "frames",
                surround_norm="none",
                map_feed_norm="global_only",
                approach_norm="standard",
                cam_hfov_deg=90.0,
                turn_step_val=30.0,
                frame_store=ObservationFrameStore(),
            )
            links_before = len(daemon.causal_ledger._instance_links)
            sup_res = handle_observe_landmark(
                lm_ctx, ToolCall("lm_sup", "observe_landmark", {"label": "table", "bearing_deg": 0.0})
            )
            self.assertFalse(sup_res.payload["grounded"])
            self.assertEqual(sup_res.payload["reason"], "refuted_label_suppressed")
            self.assertEqual(len(daemon.causal_ledger._instance_links), links_before)

            # 2. 新物体先在前视由 vlm_depth_grounded 锚定，再在侧视同一物理世界坐标由 sam3_depth_grounded 融合；
            #    当前帧为前视时，STOP 门控不得借用侧视 SAM3 producer 放行前视未验证地标
            front_kf = daemon.current_kf_id
            assert front_kf is not None
            lm_chair = handle_observe_landmark(
                lm_ctx, ToolCall("lm_ch", "observe_landmark", {"label": "armchair", "bearing_deg": 0.0})
            )
            self.assertTrue(lm_chair.payload["grounded"])
            armchair_id = lm_chair.payload["object_id"]
            armchair_world = daemon.memory.graph.objects[armchair_id].world_center_xyz
            kf_side_pose = _se3_zup((0.0, 0.0, 0.88), -math.pi / 2.0)
            daemon.memory.graph.add_keyframe("kf_side", kf_side_pose)
            side_local = (
                np.linalg.inv(kf_side_pose)
                @ np.array([armchair_world[0], armchair_world[1], armchair_world[2], 1.0])
            )[:3]
            side_node, side_fused = daemon.memory.add_or_fuse_object(
                label="armchair",
                keyframe_id="kf_side",
                local_xyz=side_local.tolist(),
                confidence=0.9,
                producer="sam3_depth_grounded",
            )
            self.assertTrue(side_fused)
            self.assertEqual(side_node.object_id, armchair_id)
            verifier = ObjectNavFinishVerifier(
                daemon=daemon,
                target_category="armchair",
                stop_radius_m=4.0,
                pre_stop_sensor_gate=False,
            )
            ver_res = verifier(ToolCall("f_prov", "finish_task", {"target": "armchair"}))
            self.assertFalse(ver_res.allowed)

            # 同帧保护：在已有 sam3_depth_grounded 验证三元组的关键帧上再调 observe_landmark，不得覆盖传感器来源
            daemon.memory.graph.add_keyframe("kf_same_lock", _se3_zup((0.0, 0.0, 0.88), 0.0))
            daemon.current_kf_id = "kf_same_lock"
            sam_local = list(daemon.memory.graph.objects[armchair_id].local_center_xyz)
            sam_node, _ = daemon.memory.add_or_fuse_object_with_status(
                label="ottoman",
                keyframe_id="kf_same_lock",
                local_xyz=sam_local,
                confidence=0.95,
                producer="sam3_depth_grounded",
            )
            handle_observe_landmark(
                lm_ctx, ToolCall("lm_same_over", "observe_landmark", {"label": "ottoman", "bearing_deg": 0.0})
            )
            ottoman_meta = daemon.memory._object_meta[sam_node.object_id]
            self.assertEqual(ottoman_meta.producer, "sam3_depth_grounded")
            self.assertEqual(ottoman_meta.keyframe_verified_obs["kf_same_lock"][2], "sam3_depth_grounded")

            # 3. 连续 10 帧融合后，第 10 帧仍保留在 keyframe_local_obs 且 sync_poses 时必须重投影第 10 帧坐标
            for idx in range(1, 11):
                kid = f"kf_multi_{idx:02d}"
                daemon.memory.graph.add_keyframe(kid, _se3_zup((0.0, 0.0, 0.0), 0.0))
                daemon.memory.add_or_fuse_object(
                    label="sofa",
                    keyframe_id=kid,
                    local_xyz=[2.0, 0.0, 0.5],
                    confidence=0.9,
                    producer="sam3_depth_grounded",
                )
            sofa_node = next(o for o in daemon.memory.graph.objects.values() if o.label == "sofa")
            sofa_meta = daemon.memory._object_meta[sofa_node.object_id]
            self.assertIn("kf_multi_10", sofa_meta.keyframe_local_obs)
            daemon.memory.sync_poses(
                {f"kf_multi_{idx:02d}": _se3_zup((4.0, 0.0, 0.0), 0.0) for idx in range(1, 11)}
            )
            self.assertAlmostEqual(sofa_meta.keyframe_verified_obs["kf_multi_10"][1][0], 6.0, places=3)

    def test_causal_prefix_rejects_backdated_reproject_and_past_sync(self) -> None:
        """验证 reproject_pose_revision 倒流时间戳与 sync_tree_graph_retriever 过去前缀均会被严格拒绝。"""
        sim = _SurroundDummySim()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                memory_backend="tree_graph",
                ingest_views="front",
            )
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            t0 = int(daemon._last_ledger_ts_ns)
            sid = next(iter(daemon._submap_poses_world))

            with self.assertRaises(ValueError):
                daemon.reproject_pose_revision(
                    {sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                    pose_revision=1,
                    published_ns=t0,
                )
            with self.assertRaises(ValueError):
                daemon.reproject_pose_revision(
                    {sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                    pose_revision=1,
                    published_ns=max(0, t0 - 1),
                )
            self.assertEqual(daemon.pose_revision, 0)
            self.assertEqual(daemon._last_ledger_ts_ns, t0)

            with self.assertRaises(ValueError):
                daemon.sync_tree_graph_retriever(as_of_ns=max(0, t0 - 1))

            res_ok = daemon.reproject_pose_revision(
                {sid: _se3_zup((2.0, 0.0, 0.0), 0.0)},
                pose_revision=1,
                published_ns=t0 + 100,
            )
            self.assertEqual(res_ok["pose_revision"], 1)
            with self.assertRaises(ValueError):
                daemon.sync_tree_graph_retriever(as_of_ns=t0)
            with self.assertRaises(ValueError):
                daemon.sync_tree_graph_retriever(pose_revision=0)

    def test_incremental_partial_appearance_sync_A_then_B_then_C(self) -> None:
        """验证外观索引已见 A/B 但仅 A 在当前图中时，B 后续入图仍会补建 (A, B) 跨视角边并随 C 保留。"""
        with tempfile.TemporaryDirectory() as td:
            depth = np.full((32, 32), 2.0, dtype=np.float32)
            depth_path = Path(td) / "d.png"
            from embodied_navigation.localization_mapping.semantic_mapping import save_depth_16bit_png

            save_depth_16bit_png(depth_path, depth, scale_m_per_unit=0.001)
            ledger = CausalMemoryLedger()
            ledger.publish_submap_pose("sm_a", 0, _se3_zup((0.0, 0.0, 0.0), 0.0), published_ns=5)
            ledger.publish_submap_pose("sm_b", 0, _se3_zup((4.0, 0.0, 0.0), 0.0), published_ns=5)
            ledger.record_observation(
                ImmutableObservation(
                    observation_id="obs_a",
                    timestamp_ns=10,
                    frame_id="f_a",
                    submap_id="sm_a",
                    rgb_ref=str(Path(td) / "a.png"),
                    depth_16bit_png_ref=str(depth_path),
                    depth_scale_m_per_unit=0.001,
                    extrinsic_ver="v1",
                    T_submap_obs=np.eye(4, dtype=np.float64),
                )
            )
            ledger.record_observation(
                ImmutableObservation(
                    observation_id="obs_b",
                    timestamp_ns=20,
                    frame_id="f_b",
                    submap_id="sm_b",
                    rgb_ref=str(Path(td) / "b.png"),
                    depth_16bit_png_ref=str(depth_path),
                    depth_scale_m_per_unit=0.001,
                    extrinsic_ver="v1",
                    T_submap_obs=np.eye(4, dtype=np.float64),
                )
            )
            vec = [1.0, 0.0, 0.0, 0.0]
            ledger.attach_appearance_embedding("obs_a", "f_a", "siglip", vec, produced_ns=11)
            ledger.attach_appearance_embedding("obs_b", "f_b", "siglip", vec, produced_ns=21)

            ret = TreeGraphRetriever()
            # 模拟外部分步调用：appearance_index 先看见 t<=25 的 B，但 graph 只同步了 t<=15 的 A
            ret.appearance_index.sync_from_ledger(ledger, as_of_ns=25)
            ret.sync_from_sources(ledger, as_of_ns=15)
            self.assertIn(("obs_a", "obs_b"), ret._pending_appearance_pairs)

            # B 在 t=25 正式入图后必须补建 A<->B 边并清除待补建标记；随后引入 C 亦不得丢失 A<->B 边
            ret.sync_from_sources(ledger, as_of_ns=25)
            self.assertNotIn(("obs_a", "obs_b"), ret._pending_appearance_pairs)
            ab_edges = [
                e
                for e in ret.graph._edges.values()
                if e.edge_kind == EDGE_APPEARANCE_CROSS_VIEW and {e.src_id, e.dst_id} == {"obs:obs_a", "obs:obs_b"}
            ]
            self.assertGreaterEqual(len(ab_edges), 1)
            ledger.record_observation(
                ImmutableObservation(
                    observation_id="obs_c",
                    timestamp_ns=30,
                    frame_id="f_c",
                    submap_id="sm_a",
                    rgb_ref=str(Path(td) / "c.png"),
                    depth_16bit_png_ref=str(depth_path),
                    depth_scale_m_per_unit=0.001,
                    extrinsic_ver="v1",
                    T_submap_obs=_se3_zup((1.0, 0.0, 0.0), 0.0),
                )
            )
            ret.sync_from_sources(ledger, as_of_ns=35)
            ab_after_c = [
                e
                for e in ret.graph._edges.values()
                if e.edge_kind == EDGE_APPEARANCE_CROSS_VIEW and {e.src_id, e.dst_id} == {"obs:obs_a", "obs:obs_b"}
            ]
            self.assertGreaterEqual(len(ab_after_c), 1)

    def test_reproject_pose_revision_atomic_rollback_and_local_update_replay(self) -> None:
        """验证提交阶段局部更新失败时全状态零污染回滚，以及成功提交的非刚体更新在后续图重建时保留。"""
        sim = _SurroundDummySim()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                memory_backend="tree_graph",
                ingest_views="front",
                vision_client=_TrackingVisionClient(),
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            daemon.sync_tree_graph_retriever()
            sid = next(iter(daemon._submap_poses_world))
            kf_before = {k: v.copy() for k, v in daemon.memory.graph.keyframe_poses.items()}
            ts_before = int(daemon._last_ledger_ts_ns)
            inst_nids = sorted(n for n in daemon.tree_retriever.voxel_index._entities if n.startswith("inst:"))  # type: ignore[union-attr]
            target_nid = inst_nids[0]

            # 注入会在提交阶段 on_loop_closure 中抛出异常的非法局部更新，验证全状态零污染回滚
            with self.assertRaises((ValueError, TypeError)):
                daemon.reproject_pose_revision(
                    {sid: _se3_zup((2.5, 0.0, 0.0), 0.0)},
                    pose_revision=1,
                    non_rigid_local_updates={target_nid: (sid, [1.0, 2.0])},
                )
            self.assertEqual(daemon.pose_revision, 0)
            self.assertEqual(daemon._last_ledger_ts_ns, ts_before)
            self.assertEqual(daemon.causal_ledger.resolve_submap_pose(sid).pose_revision, 0)  # type: ignore[union-attr]
            for kid, pose_mat in kf_before.items():
                self.assertTrue(np.allclose(daemon.memory.graph.keyframe_poses[kid], pose_mat, atol=1e-9))

            # 合法非刚体局部更新提交后，即使后续摄入新帧触发全前缀重建，也必须完整重放并保持外观零重算
            daemon.reproject_pose_revision(
                {sid: _se3_zup((2.5, 0.0, 0.0), 0.0)},
                pose_revision=1,
                non_rigid_local_updates={target_nid: (sid, [0.5, 0.75, 0.0])},
            )
            sim.agents[0].pos_hab = (1.5, 0.0, 0.0)
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="table")
            daemon.sync_tree_graph_retriever()
            replayed_snap = daemon.tree_retriever.graph._nodes[target_nid].resolve_snapshot()  # type: ignore[union-attr]
            self.assertIsNotNone(replayed_snap)
            self.assertTrue(np.allclose(replayed_snap.world_xyz, (3.0, 0.75, 0.0), atol=1e-5))  # type: ignore[union-attr]
            self.assertEqual(daemon.tree_retriever.appearance_index.recompute_count, 0)  # type: ignore[union-attr]

    def test_belief_confirm_without_new_label_and_legacy_unknown_triple_rejected(self) -> None:
        """验证无新标签确认会清除 refuted_labels，且历史缺省 producer 三元组统一降为 unknown 并被拒绝。"""
        graph = KeyframeSceneGraph()
        graph.add_keyframe("kf1", _se3_zup((0.0, 0.0, 0.0), 0.0))
        mem = HierarchicalMemoryStore(graph)
        node, status = mem.add_or_fuse_object_with_status(
            label="chair", keyframe_id="kf1", local_xyz=[1.0, 0.0, 0.0], producer="sam3_depth_grounded"
        )
        self.assertEqual(status, "created")
        mem.update_object_belief(node.object_id, status="refuted", note="wrong_guess")
        mem.update_object_belief(node.object_id, status="confirmed", note="reverified")
        self.assertEqual(mem._object_meta[node.object_id].refuted_labels, ())
        node2, status2 = mem.add_or_fuse_object_with_status(
            label="chair", keyframe_id="kf1", local_xyz=[1.0, 0.0, 0.0], producer="sam3_depth_grounded"
        )
        self.assertEqual(status2, "fused")
        self.assertEqual(node2.object_id, node.object_id)

        # 构造缺省三元组 producer 的历史序列化 JSON，反序列化后不得继承对象级 sam3 身份
        serialized = mem.to_dict()
        raw_entry = serialized["object_meta"][node.object_id]["keyframe_verified_obs"]["kf1"]
        del raw_entry["producer"]
        restored = HierarchicalMemoryStore.from_dict(serialized)
        self.assertEqual(restored._object_meta[node.object_id].keyframe_verified_obs["kf1"][2], "unknown")
        ver = restored.verify_stop_claim(
            [0.0, 0.0, 0.0],
            target_label="chair",
            stop_radius_m=2.0,
            require_current_keyframe_id="kf1",
            excluded_producers=("opencode_vlm", "opencode_vlm_unverified", "agent_relabeled", "unknown"),
        )
        self.assertFalse(ver.allowed)

    def test_live_delta_emit_timestamp_and_6dof_stop_surface_consistency(self) -> None:
        """验证实时 delta emit_at_ns 严格领先已封存账本时刻，且 6-DoF 俯仰相机在缓存/栅格/掩码/STOP 门控上一致。"""
        sim = _SurroundDummySim()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                memory_backend="tree_graph",
                ingest_views="front",
                vision_client=_TrackingVisionClient(),
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            t0 = int(daemon._last_ledger_ts_ns)
            res_live = daemon.query_world_memory("table", robot_xyz=[0.0, 0.0, 0.0])
            self.assertGreater(res_live["emitted_deltas_count"], 0)
            last_delta = daemon.tree_retriever.delta_stream._events[-1]  # type: ignore[union-attr]
            self.assertGreater(last_delta.learned_ns, t0)
            self.assertEqual(daemon._last_delta_emit_ns, last_delta.learned_ns)

            # 即使刚触发增量事件，后续摄入新帧的时间戳仍必须严格高于 _last_delta_emit_ns
            sim.agents[0].pos_hab = (0.8, 0.0, 0.0)
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            self.assertGreater(daemon._last_ledger_ts_ns, daemon._last_delta_emit_ns)

            # 俯仰 20 度（绕 +Y 正向低头）相机：验证 run_contrastive_vision 在机体位姿不变但相机高度/外参变化时立即作废旧缓存，
            # 且 DepthOccupancyGrid / ground_mask_with_depth / measure_detection_foreground_depth_m 水平距离完全一致
            pitch_rad = math.radians(20.0)
            cp, sp = math.cos(pitch_rad), math.sin(pitch_rad)
            R_pitch = np.array([[cp, 0.0, sp], [0.0, 1.0, 0.0], [-sp, 0.0, cp]], dtype=np.float64)
            T_base_opt = np.array(
                [[0.0, 0.0, 1.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, -1.0, 0.0, 1.4], [0.0, 0.0, 0.0, 1.0]],
                dtype=np.float64,
            )
            T_bc_tilt = np.eye(4, dtype=np.float64)
            T_bc_tilt[:3, :3] = R_pitch @ T_base_opt[:3, :3]
            T_bc_tilt[:3, 3] = T_base_opt[:3, 3]
            h_img, w_img = 64, 64
            K_tilt = daemon._build_camera_K(np.empty((h_img, w_img), dtype=np.uint8), has_sensor_pose=True)
            depth_tilt = np.full((h_img, w_img), 8.0, dtype=np.float32)
            depth_tilt[26:38, 26:38] = 3.0
            mask = np.zeros((h_img, w_img), dtype=bool)
            mask[29:35, 29:35] = True
            det = VisionDetection(label="chair", score=0.9, box_xyxy=(29.0, 29.0, 35.0, 35.0), mask=mask)
            gm = ground_mask_with_depth(
                mask, depth_tilt, K=K_tilt, T_body_cam_optical=T_bc_tilt, camera_height_m=1.4
            )
            self.assertIsNotNone(gm)
            stop_horiz = measure_detection_foreground_depth_m(
                depth_tilt, det, K=K_tilt, T_body_cam_optical=T_bc_tilt, percentile=50.0
            )
            naive_horiz = measure_detection_foreground_depth_m(depth_tilt, det, percentile=50.0)
            self.assertIsNotNone(stop_horiz)
            self.assertIsNotNone(naive_horiz)
            expected_horiz = math.hypot(gm["local_xyz"][0], gm["local_xyz"][1])  # type: ignore[index]
            self.assertAlmostEqual(float(stop_horiz), expected_horiz, delta=0.02)  # type: ignore[arg-type]
            # 未传入 6-DoF 外参时水平模型误算为 ~3.0m（误差 > 0.15m），传入后与 3D 反投影精确一致
            self.assertGreater(abs(float(naive_horiz) - expected_horiz), 0.15)  # type: ignore[arg-type]

            # 占据栅格对同一俯仰深度图所投射线障碍距也应匹配同一 3D 水平投影距离
            grid = DepthOccupancyGrid(resolution_m=0.1, body_width_m=0.4, camera_height_m=1.4)
            grid.update(depth_tilt, (0.0, 0.0, 0.0), 0.0, camera_height_m=1.4, K=K_tilt, T_body_cam_optical=T_bc_tilt)
            sweep = grid.swept_clearance((0.0, 0.0, 0.0), 0.0, max_range_m=5.0)
            self.assertIsNotNone(sweep["obstacle_m"])
            self.assertAlmostEqual(float(sweep["obstacle_m"]), expected_horiz, delta=0.15)

            # 模拟 sensor_states 俯仰角改变而机体 pose 不变：run_contrastive_vision 不得复用旧缓存
            daemon.current_kf_id = daemon.current_kf_id
            daemon.run_contrastive_vision(["chair"], active_target="chair")
            # 将 sim 的 sensor_states 替换为一个带 0.999 m 新高度（body pose 不变）的 agent
            orig_get_state = sim.agents[0].get_state
            def _raised_cam_state() -> _AgentStateObj:
                st = orig_get_state()
                for v in st.sensor_states.values():  # type: ignore[attr-defined]
                    v.position = np.array([st.position[0], st.position[1] + 1.35, st.position[2]], dtype=np.float32)
                return st
            sim.agents[0].get_state = _raised_cam_state  # type: ignore[method-assign]
            old_kf = daemon.current_kf_id
            daemon.run_contrastive_vision(["chair"], active_target="chair")
            self.assertNotEqual(daemon.current_kf_id, old_kf)

    def test_vlm_strict_whitelist_observed_views_and_crashed_valid_gt_parity(self) -> None:
        """验证 VLM 严交集白名单、实测入库视角上报、以及混合无效真值与崩溃/413 桶的在线离线 1:1 对账。"""
        self.assertEqual(
            _VLM_OBJECT_WHITELIST,
            frozenset({"object_id", "label", "keyframe_id", "world_xyz", "coarse_score", "description", "distance_m", "prob"}),
        )
        self.assertEqual(
            _VLM_KEYFRAME_WHITELIST,
            frozenset({"keyframe_id", "pose_xyz", "coarse_score", "distance_m"}),
        )

        # 验证 tree_graph 与 legacy 在 handle_query_world 返回给 VLM 的对象/关键帧键集完全一致
        sim = _SurroundDummySim()
        with tempfile.TemporaryDirectory() as td:
            res_keys: dict[str, tuple[set[str], set[str]]] = {}
            for mb in ("legacy", "tree_graph"):
                sub_dir = Path(td) / mb
                daemon = HabitatWorldDaemon(
                    sim=sim,
                    output_dir=sub_dir,
                    memory_backend=mb,
                    ingest_views="surround4",
                    vision_client=_TrackingVisionClient(),
                )
                ret_ing = daemon.ingest_sensor_frame(
                    force_keyframe=True, run_baseline_vision=True, active_target="chair"
                )
                self.assertEqual(set(ret_ing["ingested_views"]), {"front", "right", "back", "left"})
                self.assertEqual(daemon.observed_ingest_view_names, {"front", "right", "back", "left"})
                ctx = _ToolContext(
                    daemon=daemon,
                    active_target_getter=lambda: "chair",
                    step_goal_fn=lambda g: {"status": "completed"},
                    step_primitives_fn=lambda a, c: {"status": "completed"},
                    step_stairs_fn=None,
                    record_zone_annotation_fn=None,
                    out_root=sub_dir,
                    frames_dir=sub_dir / "frames",
                    surround_norm="separate4",
                    map_feed_norm="global_only",
                    approach_norm="standard",
                    cam_hfov_deg=90.0,
                    turn_step_val=30.0,
                    frame_store=ObservationFrameStore(),
                )
                tr = handle_query_world(ctx, ToolCall("qw_eq", "query_world", {"query": "chair"}))
                obj_keys = set(tr.payload["top_objects"][0].keys())  # type: ignore[index]
                kf_keys = set(tr.payload["top_keyframes"][0].keys())  # type: ignore[index]
                self.assertTrue(obj_keys.issubset(_VLM_OBJECT_WHITELIST))
                self.assertTrue(kf_keys.issubset(_VLM_KEYFRAME_WHITELIST))
                res_keys[mb] = (obj_keys, kf_keys)
            self.assertEqual(res_keys["legacy"], res_keys["tree_graph"])

            # 在线汇总 vs 离线 replay_run_directory 混合 valid_gt=False 崩溃 episode 与 http_413 子任务分母对账
            run_dir = Path(td) / "parity_mix"
            (run_dir / "episodes" / "00801").mkdir(parents=True, exist_ok=True)
            ep_ok = {
                "status": "ok",
                "benchmark": "objectnav_v2",
                "episode_id": "ep_ok",
                "scene_id": "hm3d/val/00801-scene/scene.basis.glb",
                "scene_code": "00801",
                "subtasks_count": 2,
                "episode_all_subtasks_sr_1_0m": 0.0,
                "episode_all_subtasks_sr_0_25m": 0.0,
                "subtasks": [
                    {
                        "subtask_id": "sub_1",
                        "target_category": "chair",
                        "valid_gt": True,
                        "stop_called": True,
                        "termination_reason": "task_finished",
                        "optimal_geodesic_m": 2.0,
                        "traveled_m": 2.0,
                        "end_viewpoint_geodesic_m": 0.08,
                        "min_viewpoint_geodesic_m": 0.08,
                        "end_euclidean_m": 0.08,
                        "min_euclidean_m": 0.08,
                    },
                    {
                        "subtask_id": "sub_2",
                        "target_category": "table",
                        "valid_gt": True,
                        "stop_called": False,
                        "termination_reason": "http_413_payload_too_large",
                        "optimal_geodesic_m": 3.0,
                        "traveled_m": 1.0,
                        "end_viewpoint_geodesic_m": 2.5,
                        "min_viewpoint_geodesic_m": 2.5,
                        "end_euclidean_m": 2.5,
                        "min_euclidean_m": 2.5,
                    },
                ],
            }
            ep_crashed = {
                "status": "crashed",
                "benchmark": "objectnav_v2",
                "episode_id": "ep_crash",
                "scene_id": "hm3d/val/00801-scene/scene.basis.glb",
                "scene_code": "00801",
                "error": "worker_crash",
                "subtasks_count": 2,
                "subtasks": [
                    {"subtask_id": "sub_1", "valid_gt": False, "termination_reason": "worker_crash"},
                    {"subtask_id": "sub_2", "valid_gt": True, "termination_reason": "worker_crash"},
                ],
            }
            (run_dir / "episodes" / "00801" / "ep_ok.json").write_text(json.dumps(ep_ok), encoding="utf-8")
            (run_dir / "episodes" / "00801" / "ep_crash.json").write_text(json.dumps(ep_crashed), encoding="utf-8")
            (run_dir / "manifest.json").write_text(
                json.dumps({
                    "planned_subtasks": [
                        {"benchmark": "objectnav_v2", "scene_id": ep_ok["scene_id"], "episode_id": "ep_ok", "subtask_id": "sub_1", "report_path": "episodes/00801/ep_ok.json"},
                        {"benchmark": "objectnav_v2", "scene_id": ep_ok["scene_id"], "episode_id": "ep_ok", "subtask_id": "sub_2", "report_path": "episodes/00801/ep_ok.json"},
                        {"benchmark": "objectnav_v2", "scene_id": ep_crashed["scene_id"], "episode_id": "ep_crash", "subtask_id": "sub_1", "report_path": "episodes/00801/ep_crash.json"},
                        {"benchmark": "objectnav_v2", "scene_id": ep_crashed["scene_id"], "episode_id": "ep_crash", "subtask_id": "sub_2", "report_path": "episodes/00801/ep_crash.json"},
                    ]
                }),
                encoding="utf-8",
            )
            online_sum = official.summarize_official_benchmark_records(
                [ep_ok, ep_crashed], benchmark="objectnav_v2", total_target_episodes=2
            )
            offline_rep = replay_run_directory(run_dir)
            off_col = offline_rep["splits"]["all"]["overall"]["columns"]["vp_geo_0_1m"]
            on_col = online_sum["vp_geo_0_1m"]
            # 分母应为: ok_included(1) + http_413_crashed(1) + crashed_valid_gt(1) = 3；crashed episode 中 valid_gt=False 的不计入
            self.assertEqual(on_col["n_valid_gt_with_crashed"], 3)
            self.assertEqual(off_col["n_valid_gt_with_crashed"], 3)
            self.assertEqual(on_col["sr_completed_ok"], off_col["sr_completed_ok"])
            self.assertEqual(on_col["sr_including_crashed"], off_col["sr_including_crashed"])
            self.assertEqual(offline_rep["splits"]["all"]["overall"]["n_crashed"], 2)

    def test_delta_clock_local_override_and_historical_deferred_scan(self) -> None:
        """验证 delta 时钟回流拦截、局部修正时间戳旁路拒绝、以及历史 deferred_scan 不调实时分割器。"""
        sim = _SurroundDummySim()
        vis = _TrackingVisionClient()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                memory_backend="tree_graph",
                ingest_views="front",
                vision_client=vis,
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            t0 = int(daemon._last_ledger_ts_ns)
            res_live = daemon.query_world_memory("table", robot_xyz=[0.0, 0.0, 0.0])
            self.assertGreater(res_live["emitted_deltas_count"], 0)
            t_delta = int(daemon._last_delta_emit_ns)
            self.assertGreater(t_delta, t0)
            sid = next(iter(daemon._submap_poses_world))

            # P0-1: 即使 published_ns > t0，只要 <= _last_delta_emit_ns 也必须拒绝；且 3 元组不得覆盖批次时间
            with self.assertRaises(ValueError):
                daemon.reproject_pose_revision(
                    {sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                    pose_revision=1,
                    published_ns=t_delta,
                )
            inst_nids = sorted(n for n in daemon.tree_retriever.voxel_index._entities if n.startswith("inst:"))  # type: ignore[union-attr]
            with self.assertRaises(ValueError):
                daemon.reproject_pose_revision(
                    {sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                    pose_revision=1,
                    published_ns=t_delta + 100,
                    non_rigid_local_updates={inst_nids[0]: (sid, [0.1, 0.2, 0.0], t0)},
                )

            # 推进到 t1 后对历史 t0 调 deferred_scan_keyframes：segment_calls 不得增加且只返因果账本历史记录
            daemon.reproject_pose_revision(
                {sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                pose_revision=1,
                published_ns=t_delta + 100,
            )
            sim.agents[0].pos_hab = (2.0, 0.0, 0.0)
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="table")
            seg_before = vis.segment_calls
            hist_hits, _ = daemon.deferred_scan_keyframes(
                "table",
                [{"keyframe_id": "kf_0001"}],
                as_of_ns=t0,
                pose_revision=0,
            )
            self.assertEqual(vis.segment_calls, seg_before)
            self.assertEqual(len(hist_hits), 1)
            self.assertEqual(hist_hits[0]["backend"], "causal_ledger_prefix")
            self.assertLessEqual(int(hist_hits[0]["learned_ns"]), t0)

    def test_partial_pair_eviction_and_sandbox_identity_rollback(self) -> None:
        """验证部分可见跨视角分段边淘汰不留死边、原引用与只读属性保持、以及前缀孤立重放与失败重试。"""
        with tempfile.TemporaryDirectory() as td:
            depth = np.full((32, 32), 2.0, dtype=np.float32)
            depth_path = Path(td) / "d.png"
            from embodied_navigation.localization_mapping.semantic_mapping import (
                InstanceObservationLink,
                save_depth_16bit_png,
            )

            save_depth_16bit_png(depth_path, depth, scale_m_per_unit=0.001)
            ledger = CausalMemoryLedger()
            ledger.publish_submap_pose("sm_a", 0, _se3_zup((0.0, 0.0, 0.0), 0.0), published_ns=5)
            ledger.publish_submap_pose("sm_b", 0, _se3_zup((4.0, 0.0, 0.0), 0.0), published_ns=5)
            for oid, sid, ts in (("obs_a", "sm_a", 10), ("obs_b", "sm_b", 20), ("obs_c", "sm_b", 30)):
                ledger.record_observation(
                    ImmutableObservation(
                        observation_id=oid,
                        timestamp_ns=ts,
                        frame_id=f"f_{oid}",
                        submap_id=sid,
                        rgb_ref=str(Path(td) / f"{oid}.png"),
                        depth_16bit_png_ref=str(depth_path),
                        depth_scale_m_per_unit=0.001,
                        extrinsic_ver="v1",
                        T_submap_obs=np.eye(4, dtype=np.float64),
                    )
                )
            # obs_a ([0.9, 0.43589, 0, 0]) 与 obs_b ([1, 0, 0, 0]) 相似度 0.90 >= 0.82；
            # 先同步 t=22 使 obs:obs_a 与 obs:obs_b 入图并建立 t0=21 第一段边，再注入一个端点尚未入图的未来绑定，
            # 触发部分可见（_pair_edges 保留第 1 段边且 _pending_appearance_pairs 登记待补建）。
            ledger.attach_appearance_embedding("obs_a", "f_obs_a", "siglip", [0.9, math.sqrt(1.0 - 0.81), 0.0, 0.0], produced_ns=11)
            ledger.attach_appearance_embedding("obs_b", "f_obs_b", "siglip", [1.0, 0.0, 0.0, 0.0], produced_ns=21)
            ledger.attach_appearance_embedding("obs_c", "f_obs_c", "siglip", [0.99, math.sqrt(1.0 - 0.99**2), 0.0, 0.0], produced_ns=31)

            ret = TreeGraphRetriever()
            ret.sync_from_sources(ledger, as_of_ns=22, max_cross_view_neighbors=1)
            ret.appearance_index.sync_from_ledger(
                ledger,
                as_of_ns=25,
                entity_by_observation={"obs_b": (23, "inst:missing")},
            )
            ret._build_appearance_cross_view_edges(min_similarity=0.82, max_neighbors=1)
            self.assertIn(("obs_a", "obs_b"), ret._pending_appearance_pairs)
            self.assertTrue(len(ret._pair_edges.get(("obs_a", "obs_b"), set())) >= 1)

            # 提高相似度阈值触发 (obs_a, obs_b) 淘汰时，第 1 段边与待补建标记必须彻底清除，不留死边
            ret.sync_from_sources(
                ledger,
                as_of_ns=25,
                appearance_edge_threshold=0.95,
                max_cross_view_neighbors=1,
            )
            ab_leftover = [
                e for e in ret.graph._edges.values()
                if e.edge_kind == EDGE_APPEARANCE_CROSS_VIEW and "obs_a" in e.edge_id and "obs_b" in e.edge_id
            ]
            self.assertEqual(ab_leftover, [])
            self.assertNotIn(("obs_a", "obs_b"), ret._pending_appearance_pairs)

            # legacy 模式拒绝局部更新；tree_graph 保持原 memory/appearance_index 引用与只读标志并在提交期失败回滚
            sim = _SurroundDummySim()
            leg_d = HabitatWorldDaemon(sim=sim, output_dir=Path(td) / "leg", memory_backend="legacy")
            leg_d.ingest_sensor_frame(force_keyframe=True, active_target="table")
            leg_sid = next(iter(leg_d._submap_poses_world))
            with self.assertRaises(ValueError):
                leg_d.reproject_pose_revision(
                    {leg_sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                    pose_revision=1,
                    non_rigid_local_updates={"inst:x": (leg_sid, [1.0, 0.0, 0.0])},
                )

            tg_d = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td) / "tg",
                memory_backend="tree_graph",
                vision_client=_TrackingVisionClient(),
            )
            tg_d.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            tg_d.sync_tree_graph_retriever()
            mem_ref = tg_d.memory
            graph_ref = tg_d.memory.graph
            app_ref = tg_d.tree_retriever.appearance_index  # type: ignore[union-attr]
            sid = next(iter(tg_d._submap_poses_world))
            inst_nid = sorted(n for n in tg_d.tree_retriever.voxel_index._entities if n.startswith("inst:"))[0]  # type: ignore[union-attr]

            # 注入沙箱同步尾部崩溃：必须 0 污染回滚且允许同修订号重试
            with patch.object(TreeGraphRetriever, "on_loop_closure", side_effect=RuntimeError("boom")):
                with self.assertRaises(RuntimeError):
                    tg_d.reproject_pose_revision(
                        {sid: _se3_zup((2.0, 0.0, 0.0), 0.0)},
                        pose_revision=1,
                        non_rigid_local_updates={inst_nid: (sid, [0.4, 0.5, 0.0])},
                    )
            self.assertEqual(tg_d.pose_revision, 0)
            self.assertEqual(tg_d._applied_local_updates, [])

            res = tg_d.reproject_pose_revision(
                {sid: _se3_zup((2.0, 0.0, 0.0), 0.0)},
                pose_revision=1,
                non_rigid_local_updates={inst_nid: (sid, [0.4, 0.5, 0.0])},
            )
            t1 = int(res["as_of_ns"])
            self.assertIs(tg_d.memory, mem_ref)
            self.assertIs(tg_d.memory.graph, graph_ref)
            self.assertIs(tg_d.tree_retriever.appearance_index, app_ref)  # type: ignore[union-attr]
            for entry in app_ref._entries.values():
                self.assertFalse(entry.vector.flags.writeable)

            # 后续再升级到 rev=2 修改局部坐标，但孤立历史回放 (t1, rev=1) 仍只见 [2.4, 0.5, 0.0]
            tg_d.reproject_pose_revision(
                {sid: _se3_zup((3.0, 0.0, 0.0), 0.0)},
                pose_revision=2,
                non_rigid_local_updates={inst_nid: (sid, [9.0, 9.0, 0.0])},
            )
            iso_ret, _ = tg_d._build_isolated_prefix_retriever(t1, 1)
            snap_t1 = iso_ret.graph._nodes[inst_nid].resolve_snapshot(as_of_ns=t1, pose_revision=1)
            self.assertIsNotNone(snap_t1)
            self.assertTrue(np.allclose(snap_t1.world_xyz, (2.4, 0.5, 0.0), atol=1e-5))  # type: ignore[union-attr]

    def test_sensor_lock_resolution_invalidation_cam_offset_and_verifier_parity(self) -> None:
        """验证传感器锁阻断 VLM 写账本、unknown 默认拒绝、分辨率切换作废缓存及基座偏置/斜相机 STOP 门控。"""
        sim = _SurroundDummySim()
        vis = _TrackingVisionClient()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                memory_backend="tree_graph",
                ingest_views="front",
                vision_client=vis,
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            table_node = next(o for o in daemon.memory.graph.objects.values() if o.label == "table")
            links_before = len(daemon.causal_ledger._instance_links)
            lm_ctx = _ToolContext(
                daemon=daemon,
                active_target_getter=lambda: "table",
                step_goal_fn=lambda g: {"status": "completed"},
                step_primitives_fn=lambda a, c: {"status": "completed"},
                step_stairs_fn=None,
                record_zone_annotation_fn=None,
                out_root=Path(td),
                frames_dir=Path(td) / "frames",
                surround_norm="none",
                map_feed_norm="global_only",
                approach_norm="standard",
                cam_hfov_deg=90.0,
                turn_step_val=30.0,
                frame_store=ObservationFrameStore(),
            )
            lm_res = handle_observe_landmark(
                lm_ctx, ToolCall("lm_blk", "observe_landmark", {"label": "table", "bearing_deg": 0.0})
            )
            self.assertFalse(lm_res.payload["grounded"])
            self.assertEqual(lm_res.payload["reason"], "sensor_evidence_preserved")
            self.assertEqual(len(daemon.causal_ledger._instance_links), links_before)

            # 默认 verify_stop_claim（不显式传 excluded_producers）也必须拒绝 "unknown" 来源
            table_meta = daemon.memory._object_meta[table_node.object_id]
            table_meta.keyframe_verified_obs[daemon.current_kf_id] = (  # type: ignore[index]
                "table",
                table_node.world_center_xyz,
                "unknown",
            )
            ver_unk = daemon.memory.verify_stop_claim(
                [0.0, 0.0, 0.0],
                target_label="table",
                stop_radius_m=5.0,
                require_current_keyframe_id=daemon.current_kf_id,
            )
            self.assertFalse(ver_unk.allowed)

            # 机位不变但分辨率 (64x64 -> 96x96) 改变时，run_contrastive_vision 不得复用旧缓存
            old_kf = daemon.current_kf_id
            rgb_hi = np.zeros((96, 96, 3), dtype=np.uint8)
            rgb_hi[:, :] = (20, 40, 200)
            depth_hi = np.full((96, 96), 2.0, dtype=np.float32)
            sim.obs["color_sensor"] = rgb_hi
            sim.obs["depth_sensor"] = depth_hi
            daemon.run_contrastive_vision(["table"], active_target="table")
            self.assertNotEqual(daemon.current_kf_id, old_kf)

            # 相机前移 +0.25m 且低头 20 度时，_resolve_view_pose_mem 保留基座偏置，且 ObjectNavFinishVerifier 按基座距拒止过远 STOP
            pitch_rad = math.radians(20.0)
            q_pitch_hab = (
                math.cos(0.5 * (-pitch_rad)),
                math.sin(0.5 * (-pitch_rad)),
                0.0,
                0.0,
            )
            orig_get_state = sim.agents[0].get_state

            def _offset_tilted_state() -> _AgentStateObj:
                st = orig_get_state()
                for k, v in st.sensor_states.items():  # type: ignore[attr-defined]
                    # Habitat -Z 为前向，相机装在基座前 0.25 m（z_hab = -0.25, y_hab = +1.4）
                    v.position = np.array([st.position[0], st.position[1] + 1.4, st.position[2] - 0.25], dtype=np.float32)
                    if k == "depth_sensor":
                        v.rotation = _QuatObj(*q_pitch_hab)
                return st

            sim.agents[0].get_state = _offset_tilted_state  # type: ignore[method-assign]
            robot_mem, yaw_rad, _ = daemon.agent_pose()
            v_xyz, _, _, _, T_bc_off, has_sp = daemon._resolve_view_pose_mem(
                daemon._resolve_view_pose_mem.__globals__["SURROUND_VIEW_SPECS"][0],
                robot_mem,
                yaw_rad,
                {"depth_sensor": (_offset_tilted_state().sensor_states["depth_sensor"].position, q_pitch_hab)},  # type: ignore[attr-defined]
            )
            self.assertTrue(has_sp)
            self.assertEqual(tuple(v_xyz), tuple(robot_mem))
            self.assertAlmostEqual(float(T_bc_off[0, 3]), 0.25, places=3)

            sim.obs["depth_sensor"] = np.full((96, 96), 2.5, dtype=np.float32)
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="table")
            # 基座水平表面距 = 0.25 + 2.5 * cos(20deg) ≈ 2.60 m > max_surface_distance_m=2.0 m
            verifier = ObjectNavFinishVerifier(
                daemon=daemon,
                target_category="table",
                stop_radius_m=4.0,
                max_surface_distance_m=2.0,
                min_forward_clearance_m=0.0,
                pre_stop_sensor_gate=False,
            )
            ver_tilt = verifier(ToolCall("f_tilt", "finish_task", {"target": "table"}))
            self.assertFalse(ver_tilt.allowed)
            self.assertEqual(ver_tilt.reason, "target_surface_too_far")

    def test_flock_concurrency_strict_surround4_and_timeout_crash_parity(self) -> None:
        """验证同臂 fcntl.flock 互斥、surround4 严校验上报、以及 TimeoutError 整集崩溃在线离线 1:1 对账。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            ds_cfg = root / "scene_dataset.json"
            ds_cfg.write_text("{}", encoding="utf-8")
            scene_rel = "00801-s1/s1.basis.glb"
            (root / scene_rel).parent.mkdir(parents=True, exist_ok=True)
            (root / scene_rel).write_bytes(b"glb")
            ep_gz = root / "episodes.json.gz"
            ep_doc = {
                "episodes": [
                    {
                        "episode_id": "ep_1",
                        "scene_id": scene_rel,
                        "start_position": [0.0, 0.0, 0.0],
                        "start_rotation": [0.0, 0.0, 0.0, 1.0],
                        "object_category": "chair",
                        "info": {"geodesic_distance": 2.0},
                    }
                ],
                "goals_by_category": {
                    "s1.basis.glb_chair": [{"object_id": 0, "position": [2.0, 0.0, 0.0], "view_points": [{"agent_state": {"position": [1.5, 0.0, 0.0]}}]}]
                },
            }
            with gzip.open(ep_gz, "wt", encoding="utf-8") as fh:
                json.dump(ep_doc, fh)
            loaded = official.load_official_episodes(ep_gz, benchmark="objectnav_v2")
            arm_dir = root / "arm_lock"
            arm_dir.mkdir(parents=True, exist_ok=True)
            lock_fd = os.open(arm_dir / ".arm_run.lock", os.O_CREAT | os.O_RDWR, 0o644)
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                with self.assertRaises(ValueError):
                    official.run_official_benchmark(
                        loaded,
                        scene_dataset_config=ds_cfg,
                        scene_root=root,
                        output_dir=arm_dir,
                        chat_client=object(),
                        benchmark="objectnav_v2",
                        max_workers=1,
                        memory_backend="legacy",
                        ingest_views="front",
                    )
            finally:
                fcntl.flock(lock_fd, fcntl.LOCK_UN)
                os.close(lock_fd)

            # strict_ingest_parity=True 时缺侧视相机在 surround4 下立刻报错；非严格模式精确登记缺失视角
            sim_missing = _SurroundDummySim()
            del sim_missing.obs["color_left"]
            d_strict = HabitatWorldDaemon(
                sim=sim_missing,
                output_dir=root / "d_strict",
                memory_backend="tree_graph",
                ingest_views="surround4",
                strict_ingest_parity=True,
            )
            with self.assertRaises(RuntimeError):
                d_strict.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            d_non = HabitatWorldDaemon(
                sim=sim_missing,
                output_dir=root / "d_non",
                memory_backend="tree_graph",
                ingest_views="surround4",
                strict_ingest_parity=False,
            )
            ret_non = d_non.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            self.assertEqual(ret_non["missing_views"], ["left"])
            self.assertEqual(d_non.missing_ingest_view_names, {"left"})
            self.assertEqual(d_non.incomplete_surround_frames, 1)

            # TimeoutError 整集崩溃 + ok 命中 + invalid_gt 崩溃：在线与离线 sr_completed_ok (1/1) 与 sr_including_crashed (1/2) 1:1 一致
            mix_dir = root / "timeout_parity"
            (mix_dir / "episodes" / "00801").mkdir(parents=True, exist_ok=True)
            rec_ok = {
                "status": "ok",
                "benchmark": "objectnav_v2",
                "episode_id": "ep_1",
                "scene_id": "hm3d/val/00801-scene/scene.basis.glb",
                "scene_code": "00801",
                "subtasks_count": 1,
                "observed_ingest_view_names": ["front"],
                "missing_ingest_view_names": [],
                "incomplete_surround_frames": 0,
                "subtasks": [
                    {
                        "subtask_id": "sub_1",
                        "target_category": "chair",
                        "valid_gt": True,
                        "stop_called": True,
                        "termination_reason": "task_finished",
                        "optimal_geodesic_m": 2.0,
                        "traveled_m": 2.0,
                        "first_stop_gt_geo_m": 0.05,
                        "first_stop_traveled_m": 2.0,
                        "end_gt_geo_m": 0.05,
                        "min_gt_geo_m": 0.05,
                        "end_gt_euc_m": 0.05,
                        "min_gt_euc_m": 0.05,
                    }
                ],
            }
            rec_timeout_crash = {
                "status": "crashed",
                "benchmark": "objectnav_v2",
                "episode_id": "ep_to",
                "scene_id": "hm3d/val/00801-scene/scene.basis.glb",
                "scene_code": "00801",
                "error": "TimeoutError: gateway timed out",
                "subtasks_count": 2,
                "subtasks": [
                    {"subtask_id": "sub_1", "valid_gt": True, "termination_reason": "TimeoutError: gateway timed out"},
                    {"subtask_id": "sub_2", "valid_gt": False, "termination_reason": "no_valid_official_viewpoints"},
                ],
            }
            (mix_dir / "episodes" / "00801" / "ep_1.json").write_text(json.dumps(rec_ok), encoding="utf-8")
            (mix_dir / "episodes" / "00801" / "ep_to.json").write_text(json.dumps(rec_timeout_crash), encoding="utf-8")
            (mix_dir / "manifest.json").write_text(
                json.dumps({
                    "planned_subtasks": [
                        {"benchmark": "objectnav_v2", "scene_id": rec_ok["scene_id"], "episode_id": "ep_1", "subtask_id": "sub_1", "report_path": "episodes/00801/ep_1.json"},
                        {"benchmark": "objectnav_v2", "scene_id": rec_timeout_crash["scene_id"], "episode_id": "ep_to", "subtask_id": "sub_1", "report_path": "episodes/00801/ep_to.json"},
                        {"benchmark": "objectnav_v2", "scene_id": rec_timeout_crash["scene_id"], "episode_id": "ep_to", "subtask_id": "sub_2", "report_path": "episodes/00801/ep_to.json"},
                    ]
                }),
                encoding="utf-8",
            )
            on_sum = official.summarize_official_benchmark_records(
                [rec_ok, rec_timeout_crash], benchmark="objectnav_v2", total_target_episodes=2
            )
            off_rep = replay_run_directory(mix_dir)
            on_c = on_sum["vp_geo_0_1m"]
            off_c = off_rep["splits"]["all"]["overall"]["columns"]["vp_geo_0_1m"]
            self.assertEqual(on_c["n_included_ok"], 1)
            self.assertEqual(on_c["n_included_ok"], off_c["n_included_ok"])
            self.assertEqual(on_c["n_valid_gt_with_crashed"], 2)
            self.assertEqual(on_c["n_valid_gt_with_crashed"], off_c["n_valid_gt_with_crashed"])
            self.assertEqual(on_c["sr_completed_ok"], 1.0)
            self.assertEqual(on_c["sr_completed_ok"], off_c["sr_completed_ok"])
            self.assertEqual(on_c["sr_including_crashed"], 0.5)
            self.assertEqual(on_c["sr_including_crashed"], off_c["sr_including_crashed"])
            self.assertEqual(on_sum["observed_ingest_view_names"], ["front"])

    def test_explicit_prefix_deferred_scan_and_clean_cache_reprojection_parity(self) -> None:
        """验证显式前缀 deferred_scan 零副作用、低可信屏蔽、严格帧实测门及干净缓存重投影保持骨架与局部修正。"""
        sim = _SurroundDummySim()
        sim.obs["color_sensor"] = np.full((128, 128, 3), (20, 40, 200), dtype=np.uint8)
        sim.obs["depth_sensor"] = np.full((128, 128), 2.0, dtype=np.float32)
        vis = _TrackingVisionClient()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                memory_backend="tree_graph",
                ingest_views="front",
                vision_client=vis,
            )
            daemon.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="chair")
            kf1 = daemon.current_kf_id
            assert kf1 is not None
            sim.agents[0].pos_hab = (4.0, 0.0, 0.0)
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            kf2 = daemon.current_kf_id
            assert kf2 is not None
            sid = next(iter(daemon.causal_ledger._submap_revisions))

            # 插入一条仅属于 kf1->kf2 的门洞，先 sync 清空 _hybrid_dirty 使后续走干净缓存分支
            daemon.memory.graph.doorways.append(
                DoorwayEdge(
                    room_a="room_0",
                    room_b="room_1",
                    gateway_xyz=[2.0, 0.0, 0.0],
                    clearance_m=1.1,
                    bottleneck_anchor_ids=(kf1, kf2),
                )
            )
            daemon.sync_tree_graph_retriever()
            assert daemon.tree_retriever is not None
            assert daemon.hybrid_store is not None
            target_nid = next(
                nid
                for nid in sorted(daemon.tree_retriever.voxel_index._entities)
                if nid.startswith(("geom:", "inst:"))
            )
            door_eids_before = [
                eid for eid in daemon.tree_retriever.graph._edges if "door_" in eid and not eid.endswith("::rev")
            ]
            self.assertGreaterEqual(len(door_eids_before), 1)

            # 1) 在 rev=1 发出 delta 后（learned_ns > _last_ledger_ts_ns），以 t_last == _last_ledger_ts_ns
            # 调用 deferred_scan_keyframes 必须严格只读账本前缀且永不触发 segment_text
            vis.segment_calls = 0
            t_last = int(daemon._last_ledger_ts_ns)
            kfs_payload = [{"keyframe_id": kf1, "pose_xyz": [0.0, 0.0, 0.0]}]
            res_before = daemon.deferred_scan_keyframes("chair", kfs_payload, as_of_ns=t_last)
            self.assertEqual(vis.segment_calls, 0)
            self.assertEqual(daemon.total_deferred_hits, 0)

            # 2) rev=1 施加局部修正到 target_nid，随后写一帧新观测（t_last + ...），原 as_of_ns=t_last 回放结果必须完全不变
            daemon.reproject_pose_revision(
                {sid: _se3_zup((0.0, 0.0, 0.0), 0.0)},
                pose_revision=1,
                non_rigid_local_updates={target_nid: (sid, [5.5, 0.0, 0.0])},
            )
            res_same_after_rev1 = daemon.deferred_scan_keyframes("chair", kfs_payload, as_of_ns=t_last)
            self.assertEqual(res_before, res_same_after_rev1)
            self.assertEqual(vis.segment_calls, 0)

            # 3) 干净缓存分支（_hybrid_dirty == False）：移除门洞并升级 rev=2 后，
            # 旧门洞骨架边必须在 rev=2 撤销且 target_nid 非刚体局部修正 [5.5, 0, 0] 必须保留
            daemon.memory.graph.doorways.clear()
            daemon.reproject_pose_revision(
                {sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                pose_revision=2,
            )
            self.assertEqual(daemon.hybrid_store.skeleton_edges, [])
            door_eids_after = [
                eid for eid in daemon.tree_retriever.graph._edges if "door_" in eid and not eid.endswith("::rev")
            ]
            self.assertEqual(door_eids_after, [])
            # 历史前缀 (rev=1) 仍保留旧门洞边
            hist_door = daemon.tree_retriever.graph._edge_at(door_eids_before[0], None, 1)
            self.assertIsNotNone(hist_door)
            node_rev2 = daemon.tree_retriever.graph._nodes[target_nid].resolve_snapshot(
                as_of_ns=daemon._last_ledger_ts_ns, pose_revision=2
            )
            vox_rev2 = daemon.tree_retriever.voxel_index._resolve_entity_state(
                target_nid, as_of_ns=daemon._last_ledger_ts_ns, pose_revision=2
            )
            self.assertIsNotNone(node_rev2)
            self.assertIsNotNone(vox_rev2)
            np.testing.assert_allclose(node_rev2.p_submap, [5.5, 0.0, 0.0], atol=1e-4)  # type: ignore[union-attr]
            np.testing.assert_allclose(vox_rev2.p_submap, [5.5, 0.0, 0.0], atol=1e-4)  # type: ignore[union-attr]

            # 4) blocked_low_trust 绝不能向传感器对象泄露 height_unknown 属性，保证上下距 1.0 m 的新对象不被强行合并
            sensor_obj, _ = daemon.memory.add_or_fuse_object_with_status(
                label="chair",
                keyframe_id=kf2,
                local_xyz=[0.0, 0.0, 0.0],
                producer="sam3_depth_grounded",
                attributes=("floor_contact",),
            )
            _, st_blk = daemon.memory.add_or_fuse_object_with_status(
                label="chair",
                keyframe_id=kf2,
                local_xyz=[0.05, 0.0, 0.0],
                producer="vlm_depth_grounded",
                attributes=("height_unknown",),
            )
            self.assertEqual(st_blk, "blocked_low_trust")
            sensor_meta = daemon.memory._object_meta[sensor_obj.object_id]
            self.assertNotIn("height_unknown", sensor_meta.attributes)
            upper_obj, st_up = daemon.memory.add_or_fuse_object_with_status(
                label="chair",
                keyframe_id=kf2,
                local_xyz=[0.0, 0.0, 1.0],
                producer="sam3_depth_grounded",
            )
            self.assertEqual(st_up, "created")
            self.assertNotEqual(upper_obj.object_id, sensor_obj.object_id)

            # 5) 缺少当前帧 keyframe_verified_obs 三元组的旧格式对象不得凭 anchor_keyframe_id 放行 STOP
            desk_obj, _ = daemon.memory.add_or_fuse_object_with_status(
                label="desk",
                keyframe_id=kf2,
                local_xyz=[0.1, 0.0, 0.0],
                producer="sam3_depth_grounded",
            )
            daemon.memory._object_meta[desk_obj.object_id].keyframe_verified_obs.pop(kf2, None)
            ver_missing_obs = daemon.memory.verify_stop_claim(
                [4.0, 0.0, 0.0],
                target_label="desk",
                stop_radius_m=5.0,
                require_current_keyframe_id=kf2,
            )
            self.assertFalse(ver_missing_obs.allowed)
            self.assertEqual(ver_missing_obs.reason, "requires_current_frame_visual_confirmation")

    def test_strict_surround4_runtime_abort_resume_guard_and_verifier_world_base(self) -> None:
        """验证 StrictIngestParityError 不污染栅格且穿透运行时、resume 拦截缺视角回执、及错位表面距按当前基座重算。"""
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)

            # 1) 缺侧视相机在 strict_ingest_parity=True 时必须先报错而不污染 occ_grid，并穿透 EmbodiedAgentRuntime 工具循环
            sim_missing = _SurroundDummySim()
            del sim_missing.obs["color_left"]
            d_strict = HabitatWorldDaemon(
                sim=sim_missing,
                output_dir=root / "d_strict",
                memory_backend="tree_graph",
                ingest_views="surround4",
                strict_ingest_parity=True,
            )
            occ_before = sum(len(g) for g in d_strict.occ_grid._grids.values())
            with self.assertRaises(StrictIngestParityError) as ctx_err:
                d_strict.ingest_sensor_frame(force_keyframe=True, active_target="chair")
            self.assertEqual(ctx_err.exception.missing_views, ("left",))
            self.assertEqual(sum(len(g) for g in d_strict.occ_grid._grids.values()), occ_before)
            self.assertEqual(len(d_strict.occ_grid._visited_trail), 0)
            self.assertEqual(d_strict.incomplete_surround_frames, 1)

            class _OneShotMoveClient:
                def complete_turn(self, messages, tools):  # type: ignore[no-untyped-def]
                    return AssistantTurn(
                        tool_calls=(ToolCall("t1", "move_forward", {"steps": 1}),),
                        usage=TurnUsage(),
                    )

            runtime = EmbodiedAgentRuntime(
                chat_client=_OneShotMoveClient(),  # type: ignore[arg-type]
                context=PrefixStableContextManager(
                    system_prompt="test",
                    initial_task_prompt="find chair",
                ),
            )
            runtime.register_tool(
                ToolSpec("move_forward", "move forward", {"type": "object", "properties": {}}),
                lambda _c: d_strict.ingest_sensor_frame(active_target="chair"),  # type: ignore[arg-type, return-value]
            )
            with self.assertRaises(StrictIngestParityError):
                runtime.run_task(task_label="chair", max_turns=2)

            # 2) resume=True 严禁复用 incomplete_surround_frames > 0 或视角集合不完整的 surround4 历史回执
            bench_dir = root / "bench_resume"
            cfg_path = root / "hm3d_cfg.json"
            cfg_path.write_text("{}", encoding="utf-8")
            scene_glb = root / "scene.basis.glb"
            scene_glb.write_text("stub", encoding="utf-8")
            ep_spec = official.OfficialEpisodeSpec(
                benchmark="objectnav_v2",
                scene_id="hm3d/val/00801-scene/scene.basis.glb",
                scene_code="00801",
                scene_dataset_config=str(cfg_path),
                episode_id="ep_r",
                start_position_hab=(0.0, 0.0, 0.0),
                start_rotation_xyzw=(0.0, 0.0, 0.0, 1.0),
                subtasks=(
                    official.OfficialSubtaskGoal(
                        subtask_index=0,
                        subtask_id="sub_1",
                        target_category="chair",
                        goal_type="objectnav",
                        instruction="Find chair",
                        goals=(
                            official.OfficialGoalObject(
                                object_id="g1",
                                category="chair",
                                position_hab=(1.0, 0.0, 0.0),
                                view_points_hab=((1.0, 0.0, 0.0),),
                            ),
                        ),
                        stop_radius_m=1.2,
                    ),
                ),
            )

            class _ZeroChat:
                model = "mock"
                def clone_for_session(self): return self  # type: ignore[no-untyped-def]

            class _ReplayRunner:
                calls = 0
                def __init__(self, **_kw): pass  # type: ignore[no-untyped-def]
                def run_sequential_episode(self, subtasks, **_kw):  # type: ignore[no-untyped-def]
                    _ReplayRunner.calls += 1
                    return {
                        "status": "ok",
                        "observed_ingest_view_names": ["front", "right", "back", "left"],
                        "missing_ingest_view_names": [],
                        "incomplete_surround_frames": 0,
                        "subtasks": [{"subtask_id": st.subtask_id, "stop_called": False, "path_points_hab": [[0, 0, 0]]} for st in subtasks],
                    }

            with patch.object(official, "resolve_scene_path", return_value=str(scene_glb)), patch.object(
                official, "SharedHabitatSceneHost", lambda **_kw: nullcontext()
            ), patch.object(
                official, "official_subtask_to_private_gt", return_value={}
            ):
                # 先跑一次拿到含 ablation_protocol_version=3 的标准 run_config，然后篡改为残缺视角历史回执
                sum1 = official.run_official_benchmark(
                    [ep_spec],
                    benchmark="objectnav_v2",
                    scene_dataset_config=cfg_path,
                    output_dir=bench_dir,
                    chat_client=_ZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="surround4",
                    strict_ingest_parity=True,
                    runner_factory_override=_ReplayRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(sum1["episodes_completed_ok"], 1)
                self.assertEqual(_ReplayRunner.calls, 1)
                art_p = next((bench_dir / "episodes").rglob("*.json"))
                old_rec = json.loads(art_p.read_text(encoding="utf-8"))
                self.assertEqual(old_rec["run_config"].get("ablation_protocol_version"), 3)
                old_rec["incomplete_surround_frames"] = 1
                old_rec["observed_ingest_view_names"] = ["front", "right", "back"]
                art_p.write_text(json.dumps(old_rec), encoding="utf-8")

                # 第二次 resume=True 必须拒绝复用残缺回执并触发重跑
                sum2 = official.run_official_benchmark(
                    [ep_spec],
                    benchmark="objectnav_v2",
                    scene_dataset_config=cfg_path,
                    output_dir=bench_dir,
                    chat_client=_ZeroChat(),
                    memory_backend="tree_graph",
                    ingest_views="surround4",
                    strict_ingest_parity=True,
                    resume=True,
                    runner_factory_override=_ReplayRunner,
                    sim_factory_override=lambda _s: (lambda: None),
                )
                self.assertEqual(_ReplayRunner.calls, 2)
                self.assertEqual(sum2["incomplete_surround_frames"], 0)

            # 3) 机器人移走后 cur_obs 仍指向旧关键帧冻结深度时，Verifier 必须按当前机器人基座测量世界距离；
            #    若冻结深度文件丢失则必须拒停并报 stale_current_keyframe_for_surface_gate；
            #    且 handle_observe_landmark 必须遵循机位前偏置 + 俯仰外参
            sim_v = _SurroundDummySim()
            sim_v.obs["depth_sensor"] = np.full((64, 64), 1.0, dtype=np.float32)
            pitch_rad = math.radians(20.0)
            q_pitch_hab = (math.cos(0.5 * (-pitch_rad)), math.sin(0.5 * (-pitch_rad)), 0.0, 0.0)
            orig_state_v = sim_v.agents[0].get_state

            def _cam_offset_state():  # type: ignore[no-untyped-def]
                st = orig_state_v()
                for v in st.sensor_states.values():  # type: ignore[attr-defined]
                    v.position = np.array([st.position[0], st.position[1] + 0.88, st.position[2] - 0.25], dtype=np.float32)
                    v.rotation = _QuatObj(*q_pitch_hab)
                return st

            sim_v.agents[0].get_state = _cam_offset_state  # type: ignore[method-assign]

            class _ChairVis:
                def health(self):  # type: ignore[no-untyped-def]
                    return {"ok": True, "has_segmentation": True, "backend": "sam3"}

                def embed_image(self, _rgb):  # type: ignore[no-untyped-def]
                    return [1.0, 0.0, 0.0]

                def segment_text(self, *args, **kwargs):  # type: ignore[no-untyped-def]
                    from embodied_navigation.perception.vision_tools import GroundedDetection
                    m = np.zeros((64, 64), dtype=bool)
                    m[20:44, 20:44] = True
                    return [
                        GroundedDetection(
                            det_id="c1",
                            label="chair",
                            score=0.9,
                            box_xyxy=(20.0, 20.0, 44.0, 44.0),
                            local_xyz=(1.2, 0.0, 0.5),
                            extent_xyz_m=(0.5, 0.5, 0.5),
                            surface_distance_m=1.2,
                            planar_depth_m=1.0,
                            bearing_deg=0.0,
                            valid_pixels=int(m.sum()),
                            backend="sam3",
                            mask=m,
                        )
                    ]

            d_ver = HabitatWorldDaemon(
                sim=sim_v,
                output_dir=root / "d_ver",
                memory_backend="tree_graph",
                ingest_views="front",
                vision_client=_ChairVis(),
            )
            d_ver.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="chair")
            # 确认 observe_landmark 遵循 0.25 m 前移 + 20 deg 俯仰外参（0.25 + 1.0*cos(20) ≈ 1.19 m）
            lm_ctx = _ToolContext(
                daemon=d_ver,
                active_target_getter=lambda: "chair",
                step_goal_fn=lambda g: {"status": "completed"},
                step_primitives_fn=lambda a, c: {"status": "completed"},
                step_stairs_fn=None,
                record_zone_annotation_fn=None,
                out_root=root / "d_ver",
                frames_dir=root / "d_ver" / "frames",
                surround_norm="none",
                map_feed_norm="global_only",
                approach_norm="standard",
                cam_hfov_deg=90.0,
                turn_step_val=30.0,
                frame_store=ObservationFrameStore(),
            )
            d_ver.memory.add_or_fuse_object_with_status(
                label="armchair", keyframe_id=d_ver.current_kf_id or "", local_xyz=[5.0, 5.0, 0.0], producer="sam3"
            )
            lm_off = handle_observe_landmark(
                lm_ctx, ToolCall("lm_off", "observe_landmark", {"label": "stool", "bearing_deg": 0.0})
            )
            self.assertTrue(lm_off.payload["grounded"])
            self.assertGreater(lm_off.payload["surface_dist_m"], 1.15)

            # 机器人沿 Habitat +Z（Memory 后退 -Y）移动 3.0 m 但不刷新关键帧，cur_obs 冻结深度仍在 [0, +1.19, ...]
            sim_v.agents[0].pos_hab = (0.0, 0.0, 3.0)
            verifier = ObjectNavFinishVerifier(
                daemon=d_ver,
                target_category="chair",
                stop_radius_m=8.0,
                max_surface_distance_m=2.0,
                min_forward_clearance_m=0.0,
                pre_stop_sensor_gate=False,
            )
            v_moved = verifier(ToolCall("f_m", "finish_task", {"target": "chair"}))
            self.assertFalse(v_moved.allowed)
            self.assertEqual(v_moved.reason, "target_surface_too_far")
            self.assertGreater(v_moved.metadata["measured_surface_m"], 4.0)

            # 删除 cur_obs 冻结深度图后再次 STOP：错位状态下绝不把旧框套到当前深度图，直接拒绝
            cur_obs = d_ver.causal_ledger.get_observation(d_ver.current_kf_id or "")
            assert cur_obs is not None
            Path(cur_obs.depth_16bit_png_ref).unlink()
            v_stale = verifier(ToolCall("f_s", "finish_task", {"target": "chair"}))
            self.assertFalse(v_stale.allowed)
            self.assertEqual(v_stale.reason, "stale_current_keyframe_for_surface_gate")

    def test_deferred_scan_causal_replay_stair_swap_and_cross_submap_parity(self) -> None:
        """验证延迟扫描入账三组回放、断网/删图解耦、楼梯换端点图树撤销、同修订防漂移与跨子图局部修正对齐。"""
        from embodied_navigation.perception.vision_tools import GroundedDetection

        class _DeferredSpyVis:
            def __init__(self) -> None:
                self.segment_calls = 0
                self.deferred_hits_enabled = True

            def health(self):  # type: ignore[no-untyped-def]
                return {"ok": True, "has_segmentation": True, "has_embed": False, "backend": "sam3"}

            def segment_text(self, image_input, prompts, **kwargs):  # type: ignore[no-untyped-def]
                self.segment_calls += 1
                p_list = [str(p).lower() for p in prompts]
                if "microwave" in p_list and self.deferred_hits_enabled:
                    return [
                        GroundedDetection(
                            det_id="def1",
                            label="microwave",
                            score=0.88,
                            box_xyxy=(24.0, 24.0, 40.0, 40.0),
                            local_xyz=(2.0, 0.0, 0.0),
                            extent_xyz_m=(0.4, 0.4, 0.3),
                            surface_distance_m=2.0,
                            planar_depth_m=2.0,
                            bearing_deg=0.0,
                            valid_pixels=64,
                            backend="sam3",
                        )
                    ]
                return []

        sim = _SurroundDummySim()
        vis = _DeferredSpyVis()
        with tempfile.TemporaryDirectory() as td:
            daemon = HabitatWorldDaemon(
                sim=sim,
                output_dir=Path(td),
                memory_backend="tree_graph",
                ingest_views="front",
                vision_client=vis,
            )
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="microwave")
            kf1 = daemon.current_kf_id
            assert kf1 is not None
            t_before = int(daemon._last_ledger_ts_ns)

            # 1) 学习前：显式前缀查询 microwave 必须为空且零 segment_text 调用
            vis.segment_calls = 0
            pre_hits, _ = daemon.deferred_scan_keyframes(
                "microwave", [{"keyframe_id": kf1}], as_of_ns=t_before
            )
            self.assertEqual(pre_hits, [])
            self.assertEqual(vis.segment_calls, 0)

            # 2) 实时触发延迟扫描命中 microwave -> 写入因果账本（含 3D 实例验证）且实时返回口径与 legacy 一致
            live_hits, live_rgbs = daemon.deferred_scan_keyframes(
                "microwave", [{"keyframe_id": kf1}], max_kfs=1
            )
            self.assertEqual(len(live_hits), 1)
            self.assertEqual(len(live_rgbs), 1)
            self.assertNotIn("learned_ns", live_hits[0])
            self.assertEqual(len(daemon.causal_ledger._deferred_discoveries), 1)
            t_learned = int(next(iter(daemon.causal_ledger._deferred_discoveries.values())).learned_ns)
            self.assertGreater(t_learned, t_before)
            mw_links = [
                lk for lk in daemon.causal_ledger._instance_links.values() if lk.label == "microwave"
            ]
            self.assertEqual(len(mw_links), 1)

            # 3) handle_query_world 透传显式前缀 (as_of_ns=t_before vs as_of_ns=t_learned)
            ctx = _ToolContext(
                daemon=daemon,
                active_target_getter=lambda: "microwave",
                step_goal_fn=lambda g: {"status": "completed"},
                step_primitives_fn=lambda a, c: {"status": "completed"},
                step_stairs_fn=None,
                record_zone_annotation_fn=None,
                out_root=Path(td),
                frames_dir=Path(td) / "frames",
                surround_norm="none",
                map_feed_norm="global_only",
                approach_norm="standard",
                cam_hfov_deg=90.0,
                turn_step_val=30.0,
                frame_store=ObservationFrameStore(),
            )
            vis.segment_calls = 0
            q_before = handle_query_world(
                ctx, ToolCall("qw1", "query_world", {"query": "microwave", "as_of_ns": t_before})
            )
            self.assertEqual(q_before.payload["deferred_vision_hits"], [])
            self.assertEqual(vis.segment_calls, 0)
            q_after = handle_query_world(
                ctx, ToolCall("qw2", "query_world", {"query": "microwave", "as_of_ns": t_learned})
            )
            self.assertEqual(len(q_after.payload["deferred_vision_hits"]), 1)  # type: ignore[arg-type]
            self.assertEqual(vis.segment_calls, 0)

            # 4) 删除磁盘 RGB 后以 as_of_ns=t_learned 回放：账本命中不得被抹除，仅 hit_rgbs 为空
            obs_kf1 = daemon.causal_ledger.get_observation(kf1)
            assert obs_kf1 is not None
            Path(obs_kf1.rgb_ref).unlink()
            detached_hits, detached_rgbs = daemon.deferred_scan_keyframes(
                "microwave", [{"keyframe_id": kf1}], as_of_ns=t_learned
            )
            self.assertEqual(len(detached_hits), 1)
            self.assertEqual(detached_hits[0]["label"], "microwave")
            self.assertEqual(detached_rgbs, [])

            # 5) 仅传 pose_revision=1 查询在同修订下继续追加新观测/新发现后不得漂移
            sim.agents[0].pos_hab = (3.0, 0.0, 0.0)
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="microwave")
            kf2 = daemon.current_kf_id
            assert kf2 is not None
            sid = next(iter(daemon.causal_ledger._submap_revisions))
            daemon.reproject_pose_revision({sid: _se3_zup((0.0, 0.0, 0.0), 0.0)}, pose_revision=1)
            rev1_hits_before, _ = daemon.deferred_scan_keyframes(
                "microwave", [{"keyframe_id": kf1}, {"keyframe_id": kf2}], pose_revision=1
            )
            sim.agents[0].pos_hab = (6.0, 0.0, 0.0)
            daemon.ingest_sensor_frame(force_keyframe=True, active_target="microwave")
            kf3 = daemon.current_kf_id
            assert kf3 is not None
            daemon.deferred_scan_keyframes("microwave", [{"keyframe_id": kf3}], max_kfs=1)
            rev1_hits_after, _ = daemon.deferred_scan_keyframes(
                "microwave",
                [{"keyframe_id": kf1}, {"keyframe_id": kf2}, {"keyframe_id": kf3}],
                pose_revision=1,
            )
            self.assertEqual(rev1_hits_before, rev1_hits_after)

            # 6) 干净缓存分支（楼梯同 edge_id="stair_00" 换端点）+ 图/树撤销 + 公开 query_world_memory 零里程计重算
            daemon.memory.graph.stairs.append(
                StairEdge(
                    edge_id="stair_00",
                    from_floor="floor_0",
                    to_floor="floor_1",
                    keyframe_ids=[kf1, kf2],
                    start_xyz=[0.0, 0.0, 0.0],
                    end_xyz=[3.0, 0.0, 2.0],
                )
            )
            daemon.sync_tree_graph_retriever()
            assert daemon.tree_retriever is not None
            inst_nid = f"inst:{mw_links[0].instance_id}"
            prune_f1_before = daemon.tree_retriever.tree.prune_candidates(
                "microwave", floor_hints=["floor_1"]
            )
            self.assertIn(inst_nid, prune_f1_before.leaf_ids)
            self.assertFalse(prune_f1_before.fallback_triggered)

            # 楼梯 stair_00 换端点到 (floor_0 -> floor_2, [kf2, kf3]) 后升级 pose_revision=2
            daemon.memory.graph.stairs = [
                StairEdge(
                    edge_id="stair_00",
                    from_floor="floor_0",
                    to_floor="floor_2",
                    keyframe_ids=[kf2, kf3],
                    start_xyz=[3.0, 0.0, 0.0],
                    end_xyz=[6.0, 0.0, 3.0],
                )
            ]
            daemon.reproject_pose_revision({sid: _se3_zup((1.0, 0.0, 0.0), 0.0)}, pose_revision=2)
            pub_q = daemon.query_world_memory("microwave", robot_xyz=[0.0, 0.0, 0.0])
            self.assertEqual(pub_q["odometry_edge_recompute_count"], 0)
            # 旧 gateway:stair_stair_00:kf1 与树上次级父关系 floor:floor_1 必须均已撤销
            old_gw_key = f"gateway:stair_stair_00:{kf1}:floor:floor_1"
            self.assertNotIn(old_gw_key, daemon.tree_retriever.graph._edges)
            prune_f1_after = daemon.tree_retriever.tree.prune_candidates(
                "microwave", floor_hints=["floor_1"]
            )
            # floor_1 在 rev=2 已无任何可见叶子，触发全局回退（fallback_triggered=True）
            self.assertTrue(prune_f1_after.fallback_triggered)

            # 7) 局部修正之后若有更新的关键帧观测同一 inst，不得用旧局部修正覆写新观测；且跨子图局部修正修订号对齐
            t_local_upd = int(daemon._last_ledger_ts_ns) + 100
            daemon.reproject_pose_revision(
                {sid: _se3_zup((1.0, 0.0, 0.0), 0.0)},
                pose_revision=3,
                published_ns=t_local_upd,
                non_rigid_local_updates={inst_nid: (sid, [9.9, 0.0, 0.0])},
            )
            # 历史前缀 rev=2 不应泄漏 rev=3 的非刚体修正
            snap_rev2 = daemon.tree_retriever.graph._nodes[inst_nid].resolve_snapshot(
                as_of_ns=t_local_upd, pose_revision=2
            )
            self.assertIsNotNone(snap_rev2)
            self.assertFalse(np.allclose(snap_rev2.p_submap, [9.9, 0.0, 0.0], atol=1e-3))  # type: ignore[union-attr]
            # 对同实体 inst_nid 在更大 learned_ns 追加新实测 [2.2, 0.0, 0.0] 后再做 rev=4 刚体更新：必须保留 [2.2, 0.0, 0.0]
            self._append_verified_obs = daemon.causal_ledger.get_observation(kf3)
            assert self._append_verified_obs is not None
            daemon.causal_ledger.attach_instance_observation(
                InstanceObservationLink(
                    link_id="link_newer_mw",
                    instance_id=mw_links[0].instance_id,
                    observation_id=kf3,
                    frame_id=self._append_verified_obs.frame_id,
                    timestamp_ns=self._append_verified_obs.timestamp_ns,
                    learned_ns=t_local_upd + 50,
                    local_center_xyz=(2.2, 0.0, 0.0),
                    local_extent_xyz=(0.4, 0.4, 0.3),
                    label="microwave",
                    confidence=0.95,
                    feature_model_ver=daemon.feature_model_ver,
                    appearance_key=None,
                    action_epoch=daemon.action_epoch,
                    instance_version=1,
                )
            )
            daemon._last_ledger_ts_ns = max(daemon._last_ledger_ts_ns, t_local_upd + 50)
            daemon.reproject_pose_revision(
                {sid: _se3_zup((2.0, 0.0, 0.0), 0.0)},
                pose_revision=4,
                published_ns=t_local_upd + 100,
            )
            snap_rev4 = daemon.tree_retriever.graph._nodes[inst_nid].resolve_snapshot(
                as_of_ns=t_local_upd + 100, pose_revision=4
            )
            self.assertIsNotNone(snap_rev4)
            np.testing.assert_allclose(snap_rev4.p_submap, [6.0, 2.2, 0.0], atol=1e-4)  # type: ignore[union-attr]

if __name__ == "__main__":
    unittest.main()
