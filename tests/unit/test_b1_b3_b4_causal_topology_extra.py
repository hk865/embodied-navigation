"""B1 + B3 + B4 因果树图增量与边界回归单元测试（高修订撤销后恢复、同签名降修订与图邻接同键换端点清理）。"""

from __future__ import annotations

from typing import Any

from b1_b3_b4_test_fixtures import *  # noqa: F401,F403


class TestB1B3B4CausalTopologyExtra(unittest.TestCase):
    """补充验证跨修订撤销恢复树链接归属、同签名降修订快路径与同键换端点邻接清理。"""

    def test_reopen_after_higher_rev_closure_and_floor_switch_with_late_instance(self) -> None:
        """高修订撤销 []@(80,3) 后给同观测补录 learned_ns=90 实例，再恢复同楼层或保留共有楼层 @(100,3) 时，树/主边/网关必须精确分流。"""
        led = CausalMemoryLedger()
        led.publish_submap_pose("sm_r", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
        led.record_observation(
            ImmutableObservation(
                observation_id="obs_ab",
                frame_id="habitat_rgbd:front",
                submap_id="sm_r",
                timestamp_ns=20,
                T_submap_obs=np.eye(4, dtype=np.float64),
            )
        )
        led.publish_submap_pose("sm_r", 2, np.eye(4, dtype=np.float64), published_ns=40, source="r2")
        led.publish_submap_pose("sm_r", 3, np.eye(4, dtype=np.float64), published_ns=70, source="r3")

        sc_a = KeyframeSceneGraph(keyframe_poses={"obs_ab": np.eye(4, dtype=np.float64)})
        sc_a.stairs.append(
            StairEdge("ab", "floor_0", "floor_2", ("obs_ab",), (0.0, 0.0, 0.0), (1.0, 0.0, 1.0))
        )
        st_a = HybridSceneStore(
            anchor_poses_world={"obs_ab": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_ab": "sm_r"},
            resolved_revisions={"obs_ab": 2},
            pose_revision=2,
        )
        st_a.attach_scene_graph_skeleton(sc_a)

        st_empty_r3 = HybridSceneStore(
            anchor_poses_world={"obs_ab": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_ab": "sm_r"},
            resolved_revisions={"obs_ab": 3},
            pose_revision=3,
        )

        st_a_r3 = HybridSceneStore(
            anchor_poses_world={"obs_ab": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_ab": "sm_r"},
            resolved_revisions={"obs_ab": 3},
            pose_revision=3,
        )
        st_a_r3.attach_scene_graph_skeleton(sc_a)

        # (1) 恢复完全同楼层 A@(45,2) -> []@(80,3) -> A@(100,3)，补录 learned_ns=90 实例
        ret_same = TreeGraphRetriever()
        ret_same.sync_from_sources(led, hybrid_store=st_a, hybrid_published_ns=45, as_of_ns=45, pose_revision=2)
        ret_same.sync_from_sources(led, hybrid_store=st_empty_r3, hybrid_published_ns=80, as_of_ns=80, pose_revision=3)
        led.attach_instance_observation(
            InstanceObservationLink(
                link_id="lnk_90",
                instance_id="inst_90",
                observation_id="obs_ab",
                frame_id="habitat_rgbd:front",
                timestamp_ns=20,
                learned_ns=90,
                local_center_xyz=(1.0, 0.0, 0.0),
                local_extent_xyz=(0.4, 0.4, 0.8),
                label="sofa",
                confidence=0.95,
                feature_model_ver="v1",
                appearance_key=None,
                action_epoch=0,
                instance_version=1,
            )
        )
        ret_same.sync_from_sources(led, hybrid_store=st_a_r3, hybrid_published_ns=100, as_of_ns=100, pose_revision=3)

        # (90,2) 保留旧 floor_2，(90,3) 在撤销窗口内关闭，(100,3) 恢复 floor_2 + 主边 + 双向网关
        pr_90_r2 = ret_same.tree.prune_candidates("sofa", floor_hints=("floor_2",), as_of_ns=90, pose_revision=2)
        self.assertFalse(pr_90_r2.fallback_triggered)
        self.assertIn("inst:inst_90", pr_90_r2.leaf_ids)
        self.assertIsNotNone(ret_same.graph._edge_at("topo_skel:stair_ab", 90, 2))
        self.assertIsNotNone(ret_same.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2", 90, 2))
        self.assertIsNotNone(ret_same.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2::rev", 90, 2))

        pr_90_r3 = ret_same.tree.prune_candidates("sofa", floor_hints=("floor_2",), as_of_ns=90, pose_revision=3)
        self.assertTrue(pr_90_r3.fallback_triggered)
        self.assertIsNone(ret_same.graph._edge_at("topo_skel:stair_ab", 90, 3))
        self.assertIsNone(ret_same.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2", 90, 3))
        self.assertIsNone(ret_same.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2::rev", 90, 3))

        pr_100_r3 = ret_same.tree.prune_candidates("sofa", floor_hints=("floor_2",), as_of_ns=100, pose_revision=3)
        self.assertFalse(pr_100_r3.fallback_triggered)
        self.assertIn("inst:inst_90", pr_100_r3.leaf_ids)
        self.assertIsNotNone(ret_same.graph._edge_at("topo_skel:stair_ab", 100, 3))
        self.assertIsNotNone(ret_same.graph._edge_at("topo_skel:stair_ab::rev", 100, 3))
        self.assertIsNotNone(ret_same.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2", 100, 3))
        self.assertIsNotNone(ret_same.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2::rev", 100, 3))

        # (2) 换楼层保留共有端点：A(floor_1->floor_2)@(45,2) -> []@(80,3) -> B(floor_2->floor_5)@(100,3)
        sc_a_sw = KeyframeSceneGraph(keyframe_poses={"obs_ab": np.eye(4, dtype=np.float64)})
        sc_a_sw.stairs.append(
            StairEdge("ab", "floor_1", "floor_2", ("obs_ab",), (0.0, 0.0, 0.0), (1.0, 0.0, 1.0))
        )
        st_a_sw = HybridSceneStore(
            anchor_poses_world={"obs_ab": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_ab": "sm_r"},
            resolved_revisions={"obs_ab": 2},
            pose_revision=2,
        )
        st_a_sw.attach_scene_graph_skeleton(sc_a_sw)
        sc_b = KeyframeSceneGraph(keyframe_poses={"obs_ab": np.eye(4, dtype=np.float64)})
        sc_b.stairs.append(
            StairEdge("ab", "floor_2", "floor_5", ("obs_ab",), (1.0, 0.0, 1.0), (2.0, 0.0, 2.0))
        )
        st_b_r3 = HybridSceneStore(
            anchor_poses_world={"obs_ab": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_ab": "sm_r"},
            resolved_revisions={"obs_ab": 3},
            pose_revision=3,
        )
        st_b_r3.attach_scene_graph_skeleton(sc_b)
        ret_sw = TreeGraphRetriever()
        ret_sw.sync_from_sources(led, hybrid_store=st_a_sw, hybrid_published_ns=45, as_of_ns=45, pose_revision=2)
        ret_sw.sync_from_sources(led, hybrid_store=st_empty_r3, hybrid_published_ns=80, as_of_ns=80, pose_revision=3)
        ret_sw.sync_from_sources(led, hybrid_store=st_b_r3, hybrid_published_ns=100, as_of_ns=100, pose_revision=3)

        self.assertFalse(ret_sw.tree.prune_candidates("sofa", floor_hints=("floor_1",), as_of_ns=90, pose_revision=2).fallback_triggered)
        self.assertTrue(ret_sw.tree.prune_candidates("sofa", floor_hints=("floor_1",), as_of_ns=100, pose_revision=3).fallback_triggered)
        self.assertIsNone(ret_sw.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_1", 100, 3))
        pr_sw_f2 = ret_sw.tree.prune_candidates("sofa", floor_hints=("floor_2",), as_of_ns=100, pose_revision=3)
        pr_sw_f5 = ret_sw.tree.prune_candidates("sofa", floor_hints=("floor_5",), as_of_ns=100, pose_revision=3)
        self.assertFalse(pr_sw_f2.fallback_triggered)
        self.assertFalse(pr_sw_f5.fallback_triggered)
        self.assertIn("inst:inst_90", pr_sw_f2.leaf_ids)
        self.assertIn("inst:inst_90", pr_sw_f5.leaf_ids)
        self.assertIsNotNone(ret_sw.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_2", 100, 3))
        self.assertIsNotNone(ret_sw.graph._edge_at("gateway:stair_ab:obs_ab:floor:floor_5", 100, 3))

        # (3) 晚于恢复时刻的实例 learned_ns=110 (> reopen_ts=100)：(110,2) 与 (110,3) 均保持有效
        led.attach_instance_observation(
            InstanceObservationLink(
                link_id="lnk_110",
                instance_id="inst_110",
                observation_id="obs_ab",
                frame_id="habitat_rgbd:front",
                timestamp_ns=20,
                learned_ns=110,
                local_center_xyz=(1.5, 0.0, 0.0),
                local_extent_xyz=(0.4, 0.4, 0.8),
                label="bed",
                confidence=0.95,
                feature_model_ver="v1",
                appearance_key=None,
                action_epoch=0,
                instance_version=1,
            )
        )
        ret_same.sync_from_sources(led, hybrid_store=None, as_of_ns=110, pose_revision=3)
        for q_rev in (2, 3):
            pr_110 = ret_same.tree.prune_candidates("bed", floor_hints=("floor_2",), as_of_ns=110, pose_revision=q_rev)
            self.assertFalse(pr_110.fallback_triggered, msg=f"rev={q_rev}")
            self.assertIn("inst:inst_110", pr_110.leaf_ids, msg=f"rev={q_rev}")

    def test_same_sig_geometric_revision_downgrade_and_same_key_endpoint_swap_cleanup(self) -> None:
        """验证同签名几何边 3->2 降修订快路径写入与重编一致，以及同键换端点后清空旧端点邻接不触发 KeyError。"""
        from embodied_navigation.localization_mapping.semantic_mapping.hybrid_store.store import (
            HybridSceneStore,
        )
        from embodied_navigation.localization_mapping.semantic_mapping.hybrid_store.types import (
            HybridObjectRecord,
            SkeletonEdge,
            skeleton_edge_version_sig,
        )
        from embodied_navigation.localization_mapping.semantic_mapping.tree_graph_retrieval._common import (
            EDGE_TOPO_ADJACENCY,
        )
        from embodied_navigation.localization_mapping.semantic_mapping.tree_graph_retrieval.graph import (
            GraphEdge,
            GraphNode,
            SpatioTemporalMemoryGraph,
        )

        # (1) 同签名几何边降修订 3->2：A@(60,3) -> A@(80,2)，重编前与补 []@(30,2) 重编后完全一致
        led = CausalMemoryLedger()
        led.publish_submap_pose("sm_d", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
        led.publish_submap_pose("sm_d", 2, np.eye(4, dtype=np.float64), published_ns=40, source="r2")
        led.publish_submap_pose("sm_d", 3, np.eye(4, dtype=np.float64), published_ns=55, source="r3")
        led.record_observation(
            ImmutableObservation(
                observation_id="obs_x",
                frame_id="habitat_rgbd:front",
                submap_id="sm_d",
                timestamp_ns=20,
                T_submap_obs=np.eye(4, dtype=np.float64),
            )
        )
        led.record_observation(
            ImmutableObservation(
                observation_id="obs_sup_80",
                frame_id="habitat_rgbd:front",
                submap_id="sm_d",
                timestamp_ns=80,
                T_submap_obs=np.eye(4, dtype=np.float64),
            )
        )
        obj_60 = HybridObjectRecord(
            object_id="geom_g",
            geometric_category="table",
            submap_id="sm_d",
            anchor_observation_id="obs_x",
            mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
            mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
            mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
            center_anchor_xyz=(0.5, 0.0, 0.0),
            center_world_xyz=(0.5, 0.0, 0.0),
            obb_extent_lwh_m=(0.8, 0.8, 0.8),
            obb_yaw_anchor_rad=0.0,
            height_above_floor_m=0.8,
            point_count=12,
            semantic_label="table",
            observation_ids=("obs_x",),
        )
        obj_80 = HybridObjectRecord(
            object_id="geom_g",
            geometric_category="table",
            submap_id="sm_d",
            anchor_observation_id="obs_x",
            mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
            mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
            mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
            center_anchor_xyz=(0.5, 0.0, 0.0),
            center_world_xyz=(0.5, 0.0, 0.0),
            obb_extent_lwh_m=(0.8, 0.8, 0.8),
            obb_yaw_anchor_rad=0.0,
            height_above_floor_m=0.8,
            point_count=12,
            semantic_label="table",
            observation_ids=("obs_x", "obs_sup_80"),
        )
        e_a = SkeletonEdge("anch_xg", "obs_x", "geom_g", "anchored_to", "sm_d", "obs_x", source_observation_ids=("obs_x",))
        st_60_r3 = HybridSceneStore(
            objects=[obj_60],
            skeleton_edges=[e_a],
            anchor_poses_world={"obs_x": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_x": "sm_d"},
            resolved_revisions={"obs_x": 3},
            pose_revision=3,
            published_ns=60,
        )
        st_80_r2 = HybridSceneStore(
            objects=[obj_80],
            skeleton_edges=[e_a],
            anchor_poses_world={"obs_x": np.eye(4, dtype=np.float64), "obs_sup_80": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_x": "sm_d", "obs_sup_80": "sm_d"},
            resolved_revisions={"obs_x": 2, "obs_sup_80": 2},
            pose_revision=2,
            published_ns=80,
        )
        st_30_empty = HybridSceneStore(
            anchor_poses_world={"obs_x": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_x": "sm_d"},
            resolved_revisions={"obs_x": 2},
            pose_revision=2,
            published_ns=30,
        )

        # 同时覆盖 snap_in_prefix=True (pose_revision=3) 与 snap_in_prefix=False (st_80_r2_wide, store rev=3 窄查 rev=2)
        st_80_r2_wide = HybridSceneStore(
            objects=[obj_80],
            skeleton_edges=[e_a],
            anchor_poses_world={"obs_x": np.eye(4, dtype=np.float64), "obs_sup_80": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_x": "sm_d", "obs_sup_80": "sm_d"},
            resolved_revisions={"obs_x": 2, "obs_sup_80": 2},
            pose_revision=3,
            published_ns=80,
        )
        for use_narrow_second in (False, True):
            ret_dg = TreeGraphRetriever()
            ret_dg.sync_from_sources(led, hybrid_store=st_60_r3, as_of_ns=60, pose_revision=3)
            if use_narrow_second:
                ret_dg.sync_from_sources(led, hybrid_store=st_80_r2_wide, as_of_ns=80, pose_revision=2)
            else:
                ret_dg.sync_from_sources(led, hybrid_store=st_80_r2, as_of_ns=80, pose_revision=3)
            for phase in ("before_recomp", "after_recomp"):
                if phase == "after_recomp":
                    ret_dg.sync_from_sources(led, hybrid_store=st_30_empty, as_of_ns=80, pose_revision=3)
                e60 = ret_dg.graph._edge_at("topo_skel:anch_xg", 60, 3)
                assert e60 is not None
                self.assertEqual((e60.learned_ns, e60.pose_revision), (60, 3), msg=f"narrow={use_narrow_second} {phase}")
                ef_80_r2 = ret_dg.graph._edge_at("topo_skel:anch_xg", 80, 2)
                er_80_r2 = ret_dg.graph._edge_at("topo_skel:anch_xg::rev", 80, 2)
                ef_80_r3 = ret_dg.graph._edge_at("topo_skel:anch_xg", 80, 3)
                er_80_r3 = ret_dg.graph._edge_at("topo_skel:anch_xg::rev", 80, 3)
                assert ef_80_r2 is not None and er_80_r2 is not None and ef_80_r3 is not None and er_80_r3 is not None
                self.assertEqual((ef_80_r2.learned_ns, ef_80_r2.pose_revision), (80, 2), msg=f"narrow={use_narrow_second} {phase}")
                self.assertEqual((er_80_r2.learned_ns, er_80_r2.pose_revision), (80, 2), msg=f"narrow={use_narrow_second} {phase}")
                # rev=3 可同时见 (60,3) 与 (80,2) 同端点凭证，_edge_at 沿连续不变边沿用最早未中断来源 (60,3)，而正/反历史与最新缓存均含 (80,2)
                self.assertEqual((ef_80_r3.learned_ns, ef_80_r3.pose_revision), (60, 3), msg=f"narrow={use_narrow_second} {phase}")
                self.assertEqual((er_80_r3.learned_ns, er_80_r3.pose_revision), (60, 3), msg=f"narrow={use_narrow_second} {phase}")
                self.assertIn((80, 2), ret_dg.graph._edge_history["topo_skel:anch_xg"], msg=f"narrow={use_narrow_second} {phase}")
                self.assertIn((80, 2), ret_dg.graph._edge_history["topo_skel:anch_xg::rev"], msg=f"narrow={use_narrow_second} {phase}")
                latest_fg = ret_dg.graph._edges["topo_skel:anch_xg"]
                self.assertEqual((latest_fg.learned_ns, latest_fg.pose_revision), (80, 2), msg=f"narrow={use_narrow_second} {phase}")
                self.assertEqual(
                    ret_dg._active_geom_edges.get("anch_xg"),
                    (skeleton_edge_version_sig(e_a), "obs:obs_x", "geom:geom_g", 80, 2),
                    msg=f"narrow={use_narrow_second} {phase}",
                )

        # (2) 检索器 + SpatioTemporalMemoryGraph 同键 (80,2) 换端点 A(x->g) -> B(y->g) -> [] 清空：遍历 x/y/g 邻接绝不抛 KeyError
        led.record_observation(
            ImmutableObservation(
                observation_id="obs_y",
                frame_id="habitat_rgbd:front",
                submap_id="sm_d",
                timestamp_ns=80,
                T_submap_obs=np.eye(4, dtype=np.float64),
            )
        )
        obj_y = HybridObjectRecord(
            object_id="geom_g",
            geometric_category="table",
            submap_id="sm_d",
            anchor_observation_id="obs_y",
            mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
            mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
            mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
            center_anchor_xyz=(0.5, 0.0, 0.0),
            center_world_xyz=(0.5, 0.0, 0.0),
            obb_extent_lwh_m=(0.8, 0.8, 0.8),
            obb_yaw_anchor_rad=0.0,
            height_above_floor_m=0.8,
            point_count=12,
            semantic_label="table",
            observation_ids=("obs_y",),
        )
        e_b = SkeletonEdge("anch_xg", "obs_y", "geom_g", "anchored_to", "sm_d", "obs_y", source_observation_ids=("obs_y",))
        st_y_80 = HybridSceneStore(
            objects=[obj_y],
            skeleton_edges=[e_b],
            anchor_poses_world={"obs_y": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_y": "sm_d"},
            resolved_revisions={"obs_y": 2},
            pose_revision=2,
            published_ns=80,
        )
        st_80_empty = HybridSceneStore(
            anchor_poses_world={"obs_x": np.eye(4, dtype=np.float64), "obs_y": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_x": "sm_d", "obs_y": "sm_d"},
            resolved_revisions={"obs_x": 2, "obs_y": 2},
            pose_revision=2,
            published_ns=80,
        )
        ret_swap = TreeGraphRetriever()
        ret_swap.sync_from_sources(led, hybrid_store=st_80_r2, as_of_ns=80, pose_revision=2)
        self.assertEqual([e.src_id for e in ret_swap.graph.outgoing_edges("obs:obs_x", as_of_ns=80, pose_revision=2)], ["obs:obs_x"])
        ret_swap.sync_from_sources(led, hybrid_store=st_y_80, as_of_ns=80, pose_revision=2)
        self.assertEqual(list(ret_swap.graph.outgoing_edges("obs:obs_x", as_of_ns=80, pose_revision=2)), [])
        self.assertEqual([e.src_id for e in ret_swap.graph.outgoing_edges("obs:obs_y", as_of_ns=80, pose_revision=2)], ["obs:obs_y"])
        ret_swap.sync_from_sources(led, hybrid_store=st_80_empty, as_of_ns=80, pose_revision=2)
        for nid in ("obs:obs_x", "obs:obs_y", "geom:geom_g"):
            self.assertEqual(list(ret_swap.graph.outgoing_edges(nid, as_of_ns=80, pose_revision=2)), [], msg=nid)
        self.assertEqual(ret_swap.graph._edges, {})
        self.assertEqual(ret_swap._active_geom_edges, {})

        # 直接对 SpatioTemporalMemoryGraph 做同键覆盖 A(x->g) -> B(y->g) -> remove_edge 校验
        g_dir = SpatioTemporalMemoryGraph()
        for nid in ("x", "y", "g"):
            g_dir.upsert_node(GraphNode(nid, "object", nid, "sm_d", created_ns=10))
        g_dir.add_edge(GraphEdge("e1", "x", "g", EDGE_TOPO_ADJACENCY, 0.85, learned_ns=80, pose_revision=2))
        g_dir.add_edge(GraphEdge("e1", "y", "g", EDGE_TOPO_ADJACENCY, 0.85, learned_ns=80, pose_revision=2))
        self.assertEqual(list(g_dir.outgoing_edges("x", as_of_ns=80, pose_revision=2)), [])
        g_dir.remove_edge("e1")
        for nid in ("x", "y", "g"):
            self.assertEqual(list(g_dir.outgoing_edges(nid, as_of_ns=80, pose_revision=2)), [], msg=nid)

    def test_downgrade_reopen_shared_floor_fastpath_early_event_and_revoke_adj_cleanup(self) -> None:
        """验证三项边界：降修订重开共有楼层不写高修订关闭、快路径早键正事件不覆盖新事件、撤销边彻底清理图邻接。"""
        from embodied_navigation.localization_mapping.semantic_mapping.hybrid_store.store import (
            HybridSceneStore,
        )
        from embodied_navigation.localization_mapping.semantic_mapping.hybrid_store.types import (
            HybridObjectRecord,
            SkeletonEdge,
        )

        # 1) A(floor_1->floor_2)@(45,2) -> []@(80,3) -> B(floor_2->floor_5)@(100,1) + learned_ns=90 实例
        led = CausalMemoryLedger()
        led.publish_submap_pose("sm_d", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
        led.record_observation(
            ImmutableObservation(
                observation_id="obs_d",
                frame_id="habitat_rgbd:front",
                submap_id="sm_d",
                timestamp_ns=20,
                T_submap_obs=np.eye(4, dtype=np.float64),
            )
        )
        led.publish_submap_pose("sm_d", 1, np.eye(4, dtype=np.float64), published_ns=30, source="r1")
        led.publish_submap_pose("sm_d", 2, np.eye(4, dtype=np.float64), published_ns=40, source="r2")
        led.publish_submap_pose("sm_d", 3, np.eye(4, dtype=np.float64), published_ns=70, source="r3")
        led.attach_instance_observation(
            InstanceObservationLink(
                link_id="lnk_d90",
                instance_id="inst_d90",
                observation_id="obs_d",
                frame_id="habitat_rgbd:front",
                timestamp_ns=20,
                learned_ns=90,
                local_center_xyz=(1.0, 0.0, 0.0),
                local_extent_xyz=(0.4, 0.4, 0.8),
                label="sofa",
                confidence=0.95,
                feature_model_ver="v1",
                appearance_key=None,
                action_epoch=0,
                instance_version=1,
            )
        )

        sc_a = KeyframeSceneGraph(keyframe_poses={"obs_d": np.eye(4, dtype=np.float64)})
        sc_a.stairs.append(StairEdge("df", "floor_1", "floor_2", ("obs_d",), (0.0, 0.0, 0.0), (1.0, 0.0, 1.0)))
        st_a = HybridSceneStore(
            anchor_poses_world={"obs_d": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_d": "sm_d"},
            resolved_revisions={"obs_d": 2},
            pose_revision=2,
        )
        st_a.attach_scene_graph_skeleton(sc_a)

        st_empty_r3 = HybridSceneStore(
            anchor_poses_world={"obs_d": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_d": "sm_d"},
            resolved_revisions={"obs_d": 3},
            pose_revision=3,
        )

        sc_b = KeyframeSceneGraph(keyframe_poses={"obs_d": np.eye(4, dtype=np.float64)})
        sc_b.stairs.append(StairEdge("df", "floor_2", "floor_5", ("obs_d",), (0.0, 0.0, 1.0), (1.0, 0.0, 2.0)))
        st_b_r1 = HybridSceneStore(
            anchor_poses_world={"obs_d": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_d": "sm_d"},
            resolved_revisions={"obs_d": 1},
            pose_revision=1,
        )
        st_b_r1.attach_scene_graph_skeleton(sc_b)

        ret_dg = TreeGraphRetriever()
        ret_dg.sync_from_sources(led, hybrid_store=st_a, hybrid_published_ns=45, as_of_ns=45, pose_revision=2)
        ret_dg.sync_from_sources(led, hybrid_store=st_empty_r3, hybrid_published_ns=80, as_of_ns=80, pose_revision=3)
        ret_dg.sync_from_sources(led, hybrid_store=st_b_r1, hybrid_published_ns=100, as_of_ns=100, pose_revision=1)

        pr_90_r3 = ret_dg.tree.prune_candidates("sofa", floor_hints=("floor_2",), as_of_ns=90, pose_revision=3)
        self.assertTrue(pr_90_r3.fallback_triggered)

        pr_100_f1 = ret_dg.tree.prune_candidates("sofa", floor_hints=("floor_1",), as_of_ns=100, pose_revision=3)
        self.assertTrue(pr_100_f1.fallback_triggered)
        for fh in ("floor_2", "floor_5"):
            pr_100_keep = ret_dg.tree.prune_candidates("sofa", floor_hints=(fh,), as_of_ns=100, pose_revision=3)
            self.assertFalse(pr_100_keep.fallback_triggered, msg=fh)
            self.assertIn("inst:inst_d90", pr_100_keep.leaf_ids, msg=fh)

        # 2) 几何快路径：(60,3) 后到达 snap_key=(80,2) 但正事件键为 (40,2) 时，活动边与图边保持 (60,3)
        led_g = CausalMemoryLedger()
        led_g.publish_submap_pose("sm_g", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
        led_g.record_observation(
            ImmutableObservation(
                observation_id="obs_old",
                frame_id="habitat_rgbd:front",
                submap_id="sm_g",
                timestamp_ns=40,
                T_submap_obs=np.eye(4, dtype=np.float64),
            )
        )
        led_g.record_observation(
            ImmutableObservation(
                observation_id="obs_new",
                frame_id="habitat_rgbd:front",
                submap_id="sm_g",
                timestamp_ns=60,
                T_submap_obs=np.eye(4, dtype=np.float64),
            )
        )
        led_g.publish_submap_pose("sm_g", 2, np.eye(4, dtype=np.float64), published_ns=20, source="r2")
        led_g.publish_submap_pose("sm_g", 3, np.eye(4, dtype=np.float64), published_ns=20, source="r3")

        obj_g_new = HybridObjectRecord(
            object_id="tbl_g",
            geometric_category="table",
            submap_id="sm_g",
            anchor_observation_id="obs_new",
            mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
            mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
            mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
            center_anchor_xyz=(0.5, 0.0, 0.0),
            center_world_xyz=(0.5, 0.0, 0.0),
            obb_extent_lwh_m=(0.8, 0.8, 0.8),
            obb_yaw_anchor_rad=0.0,
            height_above_floor_m=0.8,
            point_count=12,
            semantic_label="table",
            observation_ids=("obs_new",),
        )
        e_g_new = SkeletonEdge("anch_tbl", "obs_new", "tbl_g", "anchored_to", "sm_g", "obs_new", source_observation_ids=("obs_new",))
        st_60_r3 = HybridSceneStore(
            objects=[obj_g_new],
            skeleton_edges=[e_g_new],
            anchor_poses_world={"obs_new": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_new": "sm_g"},
            resolved_revisions={"obs_new": 3},
            pose_revision=3,
            published_ns=60,
        )
        obj_g_old = HybridObjectRecord(
            object_id="tbl_g",
            geometric_category="table",
            submap_id="sm_g",
            anchor_observation_id="obs_old",
            mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
            mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
            mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
            center_anchor_xyz=(0.5, 0.0, 0.0),
            center_world_xyz=(0.5, 0.0, 0.0),
            obb_extent_lwh_m=(0.8, 0.8, 0.8),
            obb_yaw_anchor_rad=0.0,
            height_above_floor_m=0.8,
            point_count=12,
            semantic_label="table",
            observation_ids=("obs_old",),
        )
        e_g_old = SkeletonEdge("anch_tbl", "obs_old", "tbl_g", "anchored_to", "sm_g", "obs_old", source_observation_ids=("obs_old",))
        st_80_r2_early = HybridSceneStore(
            objects=[obj_g_old],
            skeleton_edges=[e_g_old],
            anchor_poses_world={"obs_old": np.eye(4, dtype=np.float64), "obs_new": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_old": "sm_g", "obs_new": "sm_g"},
            resolved_revisions={"obs_old": 2, "obs_new": 2},
            pose_revision=2,
        )
        ret_fp = TreeGraphRetriever()
        ret_fp.sync_from_sources(led_g, hybrid_store=st_60_r3, as_of_ns=80, pose_revision=3)
        ret_fp.sync_from_sources(led_g, hybrid_store=st_80_r2_early, as_of_ns=80, pose_revision=3)
        self.assertEqual(
            [(e.src_id, e.learned_ns, e.pose_revision) for e in ret_fp.graph.outgoing_edges("obs:obs_old", as_of_ns=40, pose_revision=2)],
            [("obs:obs_old", 40, 2)],
        )
        self.assertEqual(list(ret_fp.graph.outgoing_edges("obs:obs_old", as_of_ns=80, pose_revision=3)), [])
        self.assertEqual(
            [(e.src_id, e.learned_ns, e.pose_revision) for e in ret_fp.graph.outgoing_edges("obs:obs_new", as_of_ns=80, pose_revision=3)],
            [("obs:obs_new", 60, 3)],
        )
        act_tbl = ret_fp._active_geom_edges.get("anch_tbl")
        self.assertIsNotNone(act_tbl)
        self.assertEqual((act_tbl[1], act_tbl[3], act_tbl[4]), ("obs:obs_new", 60, 3))
        graph_tbl = ret_fp.graph._edges.get("topo_skel:anch_tbl")
        self.assertIsNotNone(graph_tbl)
        self.assertEqual((graph_tbl.src_id, graph_tbl.learned_ns, graph_tbl.pose_revision), ("obs:obs_new", 60, 3))

        # 3) 几何边撤销经 revoke_edge_at 同步清理 _adj：先校验真实端点 inst:tbl_g 两端有边，再直接 revoke_edge_at -> remove_edge -> 空快照
        st_80_r2_wide = HybridSceneStore(
            objects=[obj_g_new],
            skeleton_edges=[e_g_new],
            anchor_poses_world={"obs_new": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_new": "sm_g"},
            resolved_revisions={"obs_new": 2},
            pose_revision=2,
            published_ns=80,
        )
        st_80_r2_empty = HybridSceneStore(
            anchor_poses_world={"obs_new": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_new": "sm_g"},
            resolved_revisions={"obs_new": 2},
            pose_revision=2,
            published_ns=80,
        )
        st_80_r3_empty = HybridSceneStore(
            anchor_poses_world={"obs_new": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_new": "sm_g"},
            resolved_revisions={"obs_new": 3},
            pose_revision=3,
            published_ns=80,
        )
        ret_adj = TreeGraphRetriever()
        ret_adj.sync_from_sources(led_g, hybrid_store=st_80_r2_wide, as_of_ns=80, pose_revision=2)
        self.assertIn("anch_tbl", ret_adj._active_geom_edges)
        self.assertTrue(ret_adj.graph.outgoing_edges("obs:obs_new", as_of_ns=80, pose_revision=2))
        self.assertTrue(ret_adj.graph.outgoing_edges("inst:tbl_g", as_of_ns=80, pose_revision=2))
        ret_adj.graph.revoke_edge_at("topo_skel:anch_tbl", (80, 2))
        for nid in ("obs:obs_new", "inst:tbl_g"):
            self.assertEqual(list(ret_adj.graph.outgoing_edges(nid, as_of_ns=80, pose_revision=2)), [], msg=nid)
            self.assertEqual(list(ret_adj.graph.outgoing_edges(nid)), [], msg=nid)
        ret_adj.graph.remove_edge("topo_skel:anch_tbl")
        for nid in ("obs:obs_new", "inst:tbl_g"):
            self.assertEqual(list(ret_adj.graph.outgoing_edges(nid)), [], msg=nid)
        ret_adj.sync_from_sources(led_g, hybrid_store=st_80_r2_empty, as_of_ns=80, pose_revision=2)
        ret_adj.sync_from_sources(led_g, hybrid_store=st_80_r3_empty, as_of_ns=80, pose_revision=3)
        for nid in ("obs:obs_new", "inst:tbl_g"):
            self.assertEqual(list(ret_adj.graph.outgoing_edges(nid, as_of_ns=80, pose_revision=3)), [], msg=nid)
            self.assertEqual(list(ret_adj.graph.outgoing_edges(nid)), [], msg=nid)
        self.assertEqual(ret_adj.graph._edges, {})
        self.assertEqual(ret_adj._active_geom_edges, {})

    def test_ext_valid_until_not_closing_successor_and_ordinary_topo_downgrade(self) -> None:
        """验证旧版 skeleton_valid_until_ns 不抢关同/低修订接管版本共有楼层，且普通拓扑同签名降修订 2->1 增量/全量重编一致。"""
        # 1) A(floor_1->floor_2)@(45,2) 带 valid_until=120 -> B(floor_2->floor_5)@(100,2) 无到期 + learned_ns=90 实例
        led = CausalMemoryLedger()
        led.publish_submap_pose("sm_e", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
        led.record_observation(
            ImmutableObservation(
                observation_id="obs_e",
                frame_id="habitat_rgbd:front",
                submap_id="sm_e",
                timestamp_ns=20,
                T_submap_obs=np.eye(4, dtype=np.float64),
            )
        )
        led.publish_submap_pose("sm_e", 2, np.eye(4, dtype=np.float64), published_ns=40, source="r2")
        led.attach_instance_observation(
            InstanceObservationLink(
                link_id="lnk_e90",
                instance_id="inst_e90",
                observation_id="obs_e",
                frame_id="habitat_rgbd:front",
                timestamp_ns=20,
                learned_ns=90,
                local_center_xyz=(1.0, 0.0, 0.0),
                local_extent_xyz=(0.4, 0.4, 0.8),
                label="sofa",
                confidence=0.95,
                feature_model_ver="v1",
                appearance_key=None,
                action_epoch=0,
                instance_version=1,
            )
        )
        sc_a = KeyframeSceneGraph(keyframe_poses={"obs_e": np.eye(4, dtype=np.float64)})
        sc_a.stairs.append(StairEdge("ef", "floor_1", "floor_2", ("obs_e",), (0.0, 0.0, 0.0), (1.0, 0.0, 1.0)))
        st_a = HybridSceneStore(
            anchor_poses_world={"obs_e": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_e": "sm_e"},
            resolved_revisions={"obs_e": 2},
            pose_revision=2,
        )
        st_a.attach_scene_graph_skeleton(sc_a)

        sc_b = KeyframeSceneGraph(keyframe_poses={"obs_e": np.eye(4, dtype=np.float64)})
        sc_b.stairs.append(StairEdge("ef", "floor_2", "floor_5", ("obs_e",), (0.0, 0.0, 1.0), (1.0, 0.0, 2.0)))
        st_b = HybridSceneStore(
            anchor_poses_world={"obs_e": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_e": "sm_e"},
            resolved_revisions={"obs_e": 2},
            pose_revision=2,
        )
        st_b.attach_scene_graph_skeleton(sc_b)

        ret_vu = TreeGraphRetriever()
        ret_vu.sync_from_sources(
            led,
            hybrid_store=st_a,
            hybrid_published_ns=45,
            skeleton_valid_until_ns={"stair_ef": 120},
            as_of_ns=45,
            pose_revision=2,
        )
        ret_vu.sync_from_sources(
            led,
            hybrid_store=st_b,
            hybrid_published_ns=100,
            as_of_ns=120,
            pose_revision=2,
        )
        for q_ns in (119, 120):
            pr_f1 = ret_vu.tree.prune_candidates("sofa", floor_hints=("floor_1",), as_of_ns=q_ns, pose_revision=2)
            self.assertTrue(pr_f1.fallback_triggered, msg=q_ns)
            for fh in ("floor_2", "floor_5"):
                pr_keep = ret_vu.tree.prune_candidates("sofa", floor_hints=(fh,), as_of_ns=q_ns, pose_revision=2)
                self.assertFalse(pr_keep.fallback_triggered, msg=(q_ns, fh))
                self.assertIn("inst:inst_e90", pr_keep.leaf_ids, msg=(q_ns, fh))
            b_edge = ret_vu.graph._edge_at("topo_skel:stair_ef", q_ns, 2)
            self.assertIsNotNone(b_edge, msg=q_ns)
            self.assertEqual((b_edge.src_id, b_edge.dst_id), ("floor:floor_2", "floor:floor_5"), msg=q_ns)

        # 2) 普通拓扑同签名降修订 2->1（anchor_revisions=()，经 resolved_revisions 解析为 @(45,2) 与 @(100,1)）
        led_sd = CausalMemoryLedger()
        led_sd.publish_submap_pose("sm_sd", 0, np.eye(4, dtype=np.float64), published_ns=10, source="init")
        led_sd.record_observation(
            ImmutableObservation(
                observation_id="obs_sd",
                frame_id="habitat_rgbd:front",
                submap_id="sm_sd",
                timestamp_ns=20,
                T_submap_obs=np.eye(4, dtype=np.float64),
            )
        )
        led_sd.publish_submap_pose("sm_sd", 1, np.eye(4, dtype=np.float64), published_ns=30, source="r1")
        led_sd.publish_submap_pose("sm_sd", 2, np.eye(4, dtype=np.float64), published_ns=40, source="r2")
        led_sd.attach_instance_observation(
            InstanceObservationLink(
                link_id="lnk_sd25",
                instance_id="inst_sd25",
                observation_id="obs_sd",
                frame_id="habitat_rgbd:front",
                timestamp_ns=20,
                learned_ns=25,
                local_center_xyz=(1.0, 0.0, 0.0),
                local_extent_xyz=(0.4, 0.4, 0.8),
                label="sofa",
                confidence=0.95,
                feature_model_ver="v1",
                appearance_key=None,
                action_epoch=0,
                instance_version=1,
            )
        )
        sc_sd = KeyframeSceneGraph(keyframe_poses={"obs_sd": np.eye(4, dtype=np.float64)})
        sc_sd.stairs.append(StairEdge("sd", "floor_1", "floor_2", ("obs_sd",), (0.0, 0.0, 0.0), (1.0, 0.0, 1.0)))
        st_sd_r2 = HybridSceneStore(
            anchor_poses_world={"obs_sd": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_sd": "sm_sd"},
            resolved_revisions={"obs_sd": 2},
            pose_revision=2,
        )
        st_sd_r2.attach_scene_graph_skeleton(sc_sd)
        st_sd_r1 = HybridSceneStore(
            anchor_poses_world={"obs_sd": np.eye(4, dtype=np.float64)},
            anchor_submaps={"obs_sd": "sm_sd"},
            resolved_revisions={"obs_sd": 1},
            pose_revision=1,
        )
        st_sd_r1.attach_scene_graph_skeleton(sc_sd)

        ret_inc = TreeGraphRetriever()
        ret_inc.sync_from_sources(led_sd, hybrid_store=st_sd_r2, hybrid_published_ns=45, as_of_ns=45, pose_revision=2)
        ret_inc.sync_from_sources(led_sd, hybrid_store=st_sd_r1, hybrid_published_ns=100, as_of_ns=100, pose_revision=2)

        ret_full = TreeGraphRetriever()
        ret_full.sync_from_sources(led_sd, hybrid_store=st_sd_r2, hybrid_published_ns=45, as_of_ns=45, pose_revision=2)
        ret_full.sync_from_sources(led_sd, hybrid_store=st_sd_r1, hybrid_published_ns=100, as_of_ns=100, pose_revision=2)
        ret_full._recompile_skeleton_edge_from_snapshots(edge_key="stair_sd", obs_by_id=ret_full._obs_by_id)

        for tag, r_obj in (("incremental", ret_inc), ("full_recompile", ret_full)):
            self.assertIsNone(r_obj.graph._edge_at("topo_skel:stair_sd", 99, 1), msg=tag)
            e_100_1 = r_obj.graph._edge_at("topo_skel:stair_sd", 100, 1)
            e_100_2 = r_obj.graph._edge_at("topo_skel:stair_sd", 100, 2)
            self.assertIsNotNone(e_100_1, msg=tag)
            self.assertIsNotNone(e_100_2, msg=tag)
            self.assertEqual(e_100_1.pose_revision, 1, msg=tag)
            self.assertEqual(e_100_2.pose_revision, 1, msg=tag)
            pr_100_1 = r_obj.tree.prune_candidates("sofa", floor_hints=("floor_2",), as_of_ns=100, pose_revision=1)
            self.assertFalse(pr_100_1.fallback_triggered, msg=tag)
            self.assertIn("inst:inst_sd25", pr_100_1.leaf_ids, msg=tag)


if __name__ == "__main__":
    unittest.main()
