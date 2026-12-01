"""Pure-CPU unit tests for Tree + 4-Edge Graph Retrieval, Reranker, and SceneDelta."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import threading
import unittest

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping import (
    EDGE_APPEARANCE_CROSS_VIEW,
    EDGE_ODOMETRY_TEMPORAL,
    EDGE_REASONING_PRIOR,
    EDGE_TOPO_ADJACENCY,
    AppearanceMatrixIndex,
    CausalMemoryLedger,
    GraphEdge,
    GraphNode,
    HierarchicalMemoryTree,
    HybridObjectRecord,
    HybridSceneStore,
    ImmutableObservation,
    InstanceObservationLink,
    InstanceRerankerHead,
    PairedEpisodeOutcome,
    ReasoningPrior,
    RerankCandidateFeatures,
    SceneDeltaStream,
    SkeletonEdge,
    SpatioTemporalMemoryGraph,
    SubmapLocalVoxelIndex,
    TreeGraphRetriever,
    evaluate_persistent_vs_cleared_episodes,
    evaluate_same_room_instance_rerank,
    run_tree_graph_eval,
)


def _se3_translation(tx: float, ty: float, tz: float = 0.0) -> np.ndarray:
    T = np.eye(4, dtype=np.float64)
    T[:3, 3] = (tx, ty, tz)
    return T


class AppearanceAndVoxelIndexTests(unittest.TestCase):
    def test_appearance_rejects_world_coords_and_exact_cosine_search(self) -> None:
        idx = AppearanceMatrixIndex()
        with self.assertRaises(ValueError):
            idx.add_entry(
                appearance_key="bad",
                observation_id="obs_0",
                frame_id=0,
                feature_model_ver="siglip_v1",
                produced_ns=100,
                vector=(1.0, 0.0, 0.0),
                contains_world_coords=True,
            )

        self.assertTrue(
            idx.add_entry(
                appearance_key="k1",
                observation_id="obs_1",
                frame_id=1,
                feature_model_ver="siglip_v1",
                produced_ns=100,
                vector=(1.0, 0.0, 0.0),
            )
        )
        # Idempotent duplicate
        self.assertFalse(
            idx.add_entry(
                appearance_key="k1",
                observation_id="obs_1",
                frame_id=1,
                feature_model_ver="siglip_v1",
                produced_ns=100,
                vector=(1.0, 0.0, 0.0),
            )
        )
        idx.add_entry(
            appearance_key="k2",
            observation_id="obs_2",
            frame_id=2,
            feature_model_ver="siglip_v1",
            produced_ns=200,
            vector=(0.6, 0.8, 0.0),
        )
        # Future entry at t=500 must be filtered out when as_of_ns=250
        idx.add_entry(
            appearance_key="k3_future",
            observation_id="obs_3",
            frame_id=3,
            feature_model_ver="siglip_v1",
            produced_ns=500,
            vector=(0.99, 0.01, 0.0),
        )

        hits = idx.search((1.0, 0.0, 0.0), as_of_ns=250, top_k=5)
        self.assertEqual([h[0].appearance_key for h in hits], ["k1", "k2"])
        self.assertAlmostEqual(hits[0][1], 1.0, places=5)
        self.assertAlmostEqual(hits[1][1], 0.6, places=5)
        self.assertEqual(idx.recompute_count, 0)

    def test_submap_local_voxel_rigid_and_dirty_reprojection(self) -> None:
        voxels = SubmapLocalVoxelIndex(voxel_size_m=0.5)
        voxels.set_submap_pose("s0", _se3_translation(0.0, 0.0, 0.0), pose_revision=1)
        voxels.set_submap_pose("s1", _se3_translation(10.0, 0.0, 0.0), pose_revision=1)
        voxels.upsert_entity(
            entity_id="chair_s1",
            submap_id="s1",
            p_submap=(1.0, 0.5, 0.0),
            learned_ns=100,
            pose_revision=1,
        )
        # Before loop closure, chair is near (11.0, 0.5, 0.0)
        self.assertEqual(voxels.query_radius((4.0, 0.5, 0.0), radius_m=1.5), [])

        # Loop closure shifts s1 rigidly to x=3.0 -> chair now at (4.0, 0.5, 0.0)
        reproj = voxels.on_loop_closure({"s1": (2, _se3_translation(3.0, 0.0, 0.0))}, published_ns=200)
        self.assertEqual(reproj, 0)
        self.assertEqual(voxels.rigid_loop_update_count, 1)
        hits = voxels.query_radius((4.0, 0.5, 0.0), radius_m=1.0)
        self.assertEqual(len(hits), 1)
        self.assertEqual(hits[0][0], "chair_s1")

        # Targeted non-rigid dirty update moves only chair_s1 locally
        reproj2 = voxels.on_loop_closure(
            {"s1": (3, _se3_translation(3.0, 0.0, 0.0))},
            non_rigid_local_updates={"chair_s1": ("s1", (2.5, 0.5, 0.0))},
            published_ns=300,
        )
        self.assertEqual(reproj2, 1)
        self.assertEqual(voxels.dirty_reprojected_count, 1)
        world_p = voxels.resolve_world_xyz("chair_s1")
        np.testing.assert_allclose(world_p, (5.5, 0.5, 0.0), atol=1e-6)


class HierarchicalTreeAndFourEdgeGraphTests(unittest.TestCase):
    def test_multi_parent_tree_recall_and_permanent_global_fallback(self) -> None:
        tree = HierarchicalMemoryTree()
        tree.add_node(node_id="b0", level="building", label="house")
        tree.add_node(node_id="f1", level="floor", label="floor_1", parent_ids=("b0",))
        tree.add_node(node_id="r_kit", level="room", label="kitchen", parent_ids=("f1",))
        tree.add_node(node_id="r_hal", level="room", label="hallway", parent_ids=("f1",))
        tree.add_node(
            node_id="leaf_door",
            level="leaf",
            label="glass doorway",
            created_ns=100,
            parent_ids=("r_kit", "r_hal"),
        )
        tree.add_node(
            node_id="leaf_stove",
            level="leaf",
            label="stove",
            created_ns=120,
            parent_ids=("r_kit",),
        )
        tree.add_node(
            node_id="leaf_future",
            level="leaf",
            label="future sofa",
            created_ns=999,
            parent_ids=("r_hal",),
        )

        # Multi-parent doorway leaf is recalled from EITHER kitchen OR hallway branch.
        p_kit = tree.prune_candidates("doorway", region_hints=("kitchen",), as_of_ns=200)
        p_hal = tree.prune_candidates("doorway", region_hints=("hallway",), as_of_ns=200)
        self.assertFalse(p_kit.fallback_triggered)
        self.assertIn("leaf_door", p_kit.leaf_ids)
        self.assertIn("leaf_door", p_hal.leaf_ids)
        self.assertNotIn("leaf_future", p_hal.leaf_ids)

        # Unknown room hint triggers permanent global fallback, never empty!
        p_fb = tree.prune_candidates(
            "stove", region_hints=("nonexistent_basement",), as_of_ns=200
        )
        self.assertTrue(p_fb.fallback_triggered)
        self.assertEqual(p_fb.leaf_ids, ("leaf_door", "leaf_stove"))

    def test_four_edge_bounded_diffusion_and_causal_prefix(self) -> None:
        g = SpatioTemporalMemoryGraph()
        for idx, (nid, t_ns) in enumerate(
            [
                ("n0", 100),
                ("n1", 200),
                ("n2", 300),
                ("n3", 400),
                ("n_future", 900),
            ]
        ):
            g.upsert_node(
                GraphNode(
                    node_id=nid,
                    node_kind="observation",
                    label=nid,
                    submap_id="s0",
                    created_ns=t_ns,
                    p_submap=np.array([float(idx), 0.0, 0.0]),
                    world_xyz=np.array([float(idx), 0.0, 0.0]),
                )
            )
        g.add_edge(
            GraphEdge(
                edge_id="e01",
                src_id="n0",
                dst_id="n1",
                edge_kind=EDGE_ODOMETRY_TEMPORAL,
                weight=0.9,
                learned_ns=200,
            )
        )
        g.add_edge(
            GraphEdge(
                edge_id="e12",
                src_id="n1",
                dst_id="n2",
                edge_kind=EDGE_TOPO_ADJACENCY,
                weight=0.85,
                learned_ns=300,
            )
        )
        g.add_edge(
            GraphEdge(
                edge_id="e23",
                src_id="n2",
                dst_id="n3",
                edge_kind=EDGE_APPEARANCE_CROSS_VIEW,
                weight=0.9,
                learned_ns=400,
            )
        )
        g.add_edge(
            GraphEdge(
                edge_id="e2f",
                src_id="n2",
                dst_id="n_future",
                edge_kind=EDGE_REASONING_PRIOR,
                weight=0.95,
                learned_ns=900,
            )
        )

        # Bounded max_hops=2 stops at n2 and must NOT reach n3 (3 hops) or future n_future.
        hits_h2 = g.diffuse({"n0": 1.0}, max_hops=2, as_of_ns=500)
        self.assertEqual(set(hits_h2.keys()), {"n0", "n1", "n2"})
        self.assertEqual(
            hits_h2["n2"].via_edge_kinds,
            (EDGE_ODOMETRY_TEMPORAL, EDGE_TOPO_ADJACENCY),
        )

        # With max_hops=3 and as_of_ns=500, reaches n3 via appearance edge, still zero future leak.
        hits_h3 = g.diffuse({"n0": 1.0}, max_hops=3, as_of_ns=500)
        self.assertEqual(set(hits_h3.keys()), {"n0", "n1", "n2", "n3"})
        self.assertNotIn("n_future", hits_h3)


class EndToEndRetrieverAndSceneDeltaTests(unittest.TestCase):
    def test_loop_closure_zero_appearance_recompute_and_zero_future_leakage(self) -> None:
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("s0", 1, _se3_translation(0.0, 0.0, 0.0), published_ns=50)
        ledger.publish_submap_pose("s1", 1, _se3_translation(6.0, 0.0, 0.0), published_ns=60)

        ledger.record_observation(
            ImmutableObservation(
                observation_id="obs_0",
                timestamp_ns=100,
                frame_id="1",
                submap_id="s0",
                T_submap_obs=_se3_translation(1.0, 0.0, 0.0),
                rgb_ref="r0.png",
                depth_16bit_png_ref="d0.png",
                feature_model_ver="siglip_v1",
                lighting_anchor="daylight",
                metadata={"room_label": "living_room", "floor_label": "floor_1"},
            )
        )
        ledger.record_observation(
            ImmutableObservation(
                observation_id="obs_1",
                timestamp_ns=200,
                frame_id="2",
                submap_id="s1",
                T_submap_obs=_se3_translation(1.0, 1.0, 0.0),
                rgb_ref="r1.png",
                depth_16bit_png_ref="d1.png",
                feature_model_ver="siglip_v1",
                lighting_anchor="daylight",
                metadata={"room_label": "study", "floor_label": "floor_1"},
            )
        )
        ledger.record_observation(
            ImmutableObservation(
                observation_id="obs_future",
                timestamp_ns=1000,
                frame_id="3",
                submap_id="s1",
                T_submap_obs=_se3_translation(2.0, 0.0, 0.0),
                rgb_ref="r2.png",
                depth_16bit_png_ref="d2.png",
                feature_model_ver="siglip_v1",
                lighting_anchor="daylight",
                metadata={"room_label": "study", "floor_label": "floor_1"},
            )
        )
        ledger.record_trajectory_step_from_poses(
            from_observation_id="obs_0",
            to_observation_id="obs_1",
            T_world_from=_se3_translation(1.0, 0.0, 0.0),
            T_world_to=_se3_translation(7.0, 1.0, 0.0),
            submap_id="s1",
        )
        ledger.attach_instance_observation(
            InstanceObservationLink(
                link_id="lnk_lamp",
                instance_id="desk_lamp",
                observation_id="obs_1",
                frame_id="2",
                timestamp_ns=200,
                learned_ns=220,
                local_center_xyz=(0.0, 0.0, 0.5),
                local_extent_xyz=(0.25, 0.25, 0.45),
                label="desk lamp",
                confidence=0.9,
                feature_model_ver="siglip_v1",
            )
        )
        ledger.attach_instance_observation(
            InstanceObservationLink(
                link_id="lnk_future_lamp",
                instance_id="future_lamp",
                observation_id="obs_future",
                frame_id="3",
                timestamp_ns=1000,
                learned_ns=1050,
                local_center_xyz=(0.0, 0.0, 0.5),
                local_extent_xyz=(0.25, 0.25, 0.45),
                label="desk lamp",
                confidence=0.95,
                feature_model_ver="siglip_v1",
            )
        )
        ledger.attach_appearance_embedding(
            observation_id="obs_1",
            frame_id="2",
            feature_model_ver="siglip_v1",
            vector=(0.8, 0.6, 0.0, 0.0),
            produced_ns=230,
            source_label="desk lamp",
        )
        ledger.attach_appearance_embedding(
            observation_id="obs_future",
            frame_id="3",
            feature_model_ver="siglip_v1",
            vector=(0.99, 0.1, 0.0, 0.0),
            produced_ns=1060,
            source_label="desk lamp",
        )
        ledger.record_reasoning_prior(
            ReasoningPrior(
                prior_id="prior_study_lamp",
                timestamp_ns=240,
                learned_ns=240,
                observation_id="obs_1",
                submap_id="s1",
                prior_kind="semantic_intuition",
                label="study desk lamp",
                score=0.9,
                rationale="lamps sit on study desks",
                map_revision=1,
            )
        )

        retriever = TreeGraphRetriever()
        retriever.sync_from_sources(ledger, as_of_ns=300, pose_revision=1)

        res_pre = retriever.retrieve(
            "desk lamp",
            query_visual_vec=(0.8, 0.6, 0.0, 0.0),
            as_of_ns=300,
            pose_revision=1,
        )
        ids_pre = [c.entity_id for c in res_pre.candidates]
        self.assertIn("inst:desk_lamp", ids_pre)
        self.assertNotIn("inst:future_lamp", ids_pre)
        lamp_pre = next(c for c in res_pre.candidates if c.entity_id == "inst:desk_lamp")
        np.testing.assert_allclose(lamp_pre.world_xyz, (7.0, 1.0, 0.5), atol=1e-6)

        # Loop closure shifts submap s1 by (-2.0, +0.5, 0.0) at revision 2.
        ledger.publish_submap_pose("s1", 2, _se3_translation(4.0, 0.5, 0.0), published_ns=400)
        retriever.sync_from_sources(ledger, as_of_ns=450, pose_revision=2)

        res_post = retriever.retrieve(
            "desk lamp",
            query_visual_vec=(0.8, 0.6, 0.0, 0.0),
            as_of_ns=450,
            pose_revision=2,
            emit_deltas=True,
        )
        self.assertEqual(res_post.appearance_recompute_count, 0)
        self.assertEqual(res_post.odometry_edge_recompute_count, 0)
        lamp_post = next(c for c in res_post.candidates if c.entity_id == "inst:desk_lamp")
        np.testing.assert_allclose(lamp_post.world_xyz, (5.0, 1.5, 0.5), atol=1e-6)
        self.assertGreater(len(res_post.emitted_deltas), 0)
        self.assertEqual(res_post.emitted_deltas[0].pose_revision, 2)

    def test_scene_delta_three_condition_absence_and_reranker_hard_negatives(self) -> None:
        stream = SceneDeltaStream()
        # Missing any of the 3 conditions must NOT emit target_stale!
        self.assertIsNone(
            stream.emit_absence_check(
                entity_id="inst:mug",
                label="mug",
                observation_id="obs_1",
                pose_revision=2,
                timestamp_ns=500,
                learned_ns=500,
                in_fov=True,
                occluded=True,
                within_range=True,
            )
        )
        self.assertIsNone(
            stream.emit_absence_check(
                entity_id="inst:mug",
                label="mug",
                observation_id="obs_1",
                pose_revision=2,
                timestamp_ns=510,
                learned_ns=510,
                in_fov=False,
                occluded=False,
                within_range=True,
            )
        )
        stale_ev = stream.emit_absence_check(
            entity_id="inst:mug",
            label="mug",
            observation_id="obs_1",
            pose_revision=2,
            timestamp_ns=520,
            learned_ns=520,
            in_fov=True,
            occluded=False,
            within_range=True,
        )
        self.assertIsNotNone(stale_ev)
        assert stale_ev is not None
        self.assertEqual(stale_ev.delta_kind, "target_stale")
        self.assertEqual(stale_ev.reason, "observed_empty_at_old_pose")

        # Reranker training, persistence, and unseen hard-negative gain >= +5 pp
        train_cases = [
            (
                [
                    RerankCandidateFeatures(
                        candidate_id="pos_1",
                        appearance_cosine=0.72,
                        label_match=0.80,
                        description_match=0.90,
                        process_proximity=0.85,
                        topo_relation_score=0.90,
                        extent_prior_match=0.85,
                        view_quality_score=0.85,
                    ),
                    RerankCandidateFeatures(
                        candidate_id="neg_1",
                        appearance_cosine=0.78,
                        label_match=0.80,
                        description_match=0.10,
                        process_proximity=0.20,
                        topo_relation_score=0.10,
                        extent_prior_match=0.20,
                        view_quality_score=0.35,
                    ),
                ],
                0,
            ),
            (
                [
                    RerankCandidateFeatures(
                        candidate_id="pos_2",
                        appearance_cosine=0.70,
                        label_match=0.85,
                        description_match=0.88,
                        process_proximity=0.78,
                        topo_relation_score=0.88,
                        extent_prior_match=0.82,
                        view_quality_score=0.90,
                    ),
                    RerankCandidateFeatures(
                        candidate_id="neg_2",
                        appearance_cosine=0.75,
                        label_match=0.85,
                        description_match=0.15,
                        process_proximity=0.25,
                        topo_relation_score=0.15,
                        extent_prior_match=0.25,
                        view_quality_score=0.40,
                    ),
                ],
                0,
            ),
        ]
        head = InstanceRerankerHead()
        fit_stats = head.fit_pairwise_logistic(train_cases, epochs=150)
        self.assertGreater(fit_stats["pairs"], 0)

        unseen_cases = [
            (
                [
                    RerankCandidateFeatures(
                        candidate_id="unseen_pos",
                        appearance_cosine=0.69,
                        label_match=0.82,
                        description_match=0.92,
                        process_proximity=0.80,
                        topo_relation_score=0.86,
                        extent_prior_match=0.84,
                        view_quality_score=0.88,
                    ),
                    RerankCandidateFeatures(
                        candidate_id="unseen_hard_neg",
                        appearance_cosine=0.74,
                        label_match=0.82,
                        description_match=0.12,
                        process_proximity=0.18,
                        topo_relation_score=0.12,
                        extent_prior_match=0.22,
                        view_quality_score=0.30,
                    ),
                ],
                0,
            )
        ]

        with tempfile.TemporaryDirectory() as tmpdir:
            w_path = Path(tmpdir) / "reranker.json"
            head.save_weights(w_path)
            loaded = InstanceRerankerHead.load_weights(w_path)

        metrics = evaluate_same_room_instance_rerank(unseen_cases, loaded)
        self.assertEqual(metrics["baseline_top1"], 0.0)
        self.assertEqual(metrics["rerank_top1"], 1.0)
        self.assertGreaterEqual(metrics["gain_pp"], 5.0)

        paired = evaluate_persistent_vs_cleared_episodes(
            [
                PairedEpisodeOutcome("e1", True, 0.80, False, 0.0),
                PairedEpisodeOutcome("e2", True, 0.72, True, 0.50),
            ]
        )
        self.assertGreater(paired["delta_sr"], 0.0)
        self.assertGreater(paired["delta_spl"], 0.0)

    def test_smoke_eval_runner_and_json_report(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            out_path = Path(tmpdir) / "report.json"
            report = run_tree_graph_eval(smoke=True, output_path=out_path)
            self.assertTrue(out_path.exists())
            parsed = json.loads(out_path.read_text(encoding="utf-8"))
            self.assertEqual(parsed["appearance_recompute_count"], 0)
            self.assertEqual(parsed["odometry_edge_recompute_count"], 0)
            self.assertTrue(parsed["fallback_triggered"])
            self.assertGreaterEqual(parsed["rerank_metrics"]["gain_pp"], 5.0)
            self.assertGreater(report["emitted_delta_count"], 0)

    def test_hybrid_store_sync_cross_submap_revalidation_and_delta_causal_poll(self) -> None:
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("s0", 1, _se3_translation(0.0, 0.0, 0.0), published_ns=10)
        ledger.publish_submap_pose("s1", 1, _se3_translation(20.0, 0.0, 0.0), published_ns=20)
        ledger.record_observation(
            ImmutableObservation("obs_a", 100, "1", "s0", T_submap_obs=_se3_translation(0.0, 0.0, 0.0))
        )
        ledger.record_observation(
            ImmutableObservation("obs_b", 200, "2", "s1", T_submap_obs=_se3_translation(0.0, 0.0, 0.0))
        )

        store = HybridSceneStore(
            objects=[
                HybridObjectRecord(
                    object_id="table_a",
                    geometric_category="table",
                    submap_id="s0",
                    anchor_observation_id="obs_a",
                    mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
                    mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
                    mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
                    center_anchor_xyz=(1.0, 0.0, 0.0),
                    center_world_xyz=(1.0, 0.0, 0.0),
                    obb_extent_lwh_m=(1.5, 1.0, 0.75),
                    obb_yaw_anchor_rad=0.0,
                    height_above_floor_m=0.75,
                    point_count=32,
                    semantic_label="dining table",
                ),
                HybridObjectRecord(
                    object_id="chair_b",
                    geometric_category="chair",
                    submap_id="s1",
                    anchor_observation_id="obs_b",
                    mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
                    mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
                    mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
                    center_anchor_xyz=(0.0, 0.0, 0.0),
                    center_world_xyz=(20.0, 0.0, 0.0),
                    obb_extent_lwh_m=(0.6, 0.6, 0.8),
                    obb_yaw_anchor_rad=0.0,
                    height_above_floor_m=0.8,
                    point_count=20,
                    semantic_label="chair",
                ),
            ],
            skeleton_edges=[
                SkeletonEdge(
                    edge_id="skel_ab",
                    parent_id="table_a",
                    child_id="chair_b",
                    relation="supports_near",
                    submap_id="s0",
                    anchor_observation_id="obs_a",
                    clearance_m=1.2,
                )
            ],
        )

        retriever = TreeGraphRetriever()
        retriever.sync_from_sources(ledger, hybrid_store=store, as_of_ns=250, pose_revision=1)
        # Before loop closure, cross-submap distance is ~19m > default 15m; after loop s1 -> x=2.0 -> 1m!
        ledger.publish_submap_pose("s1", 2, _se3_translation(2.0, 0.0, 0.0), published_ns=300)
        retriever.sync_from_sources(ledger, hybrid_store=store, as_of_ns=350, pose_revision=2)

        topo_edges = [
            e for e in retriever.graph.get_edges(EDGE_TOPO_ADJACENCY) if "skel" in e.edge_id
        ]
        self.assertEqual(len(topo_edges), 1)
        self.assertTrue(topo_edges[0].valid)
        self.assertAlmostEqual(float(topo_edges[0].distance_m or 0.0), 1.0, places=5)
        self.assertGreater(retriever.graph.topo_revalidated_count, 0)

        # SceneDelta causal poll_since isolates as_of_ns & pose_revision
        stream = retriever.delta_stream
        stream.emit(
            delta_kind="place_discovered",
            entity_id="room:dining",
            label="dining",
            observation_id="obs_a",
            pose_revision=1,
            timestamp_ns=150,
            learned_ns=150,
            confidence=0.9,
            reason="new_region",
        )
        stream.emit(
            delta_kind="target_candidate",
            entity_id="inst:chair_b",
            label="chair",
            observation_id="obs_b",
            pose_revision=2,
            timestamp_ns=500,
            learned_ns=500,
            confidence=0.95,
            reason="retrieval_hit",
        )
        early = stream.poll_since(0, as_of_ns=200, pose_revision=1)
        self.assertEqual([d.entity_id for d in early], ["room:dining"])
        later = stream.poll_since(early[0].seq, as_of_ns=600, pose_revision=2)
        self.assertEqual([d.entity_id for d in later], ["inst:chair_b"])

    def test_retrospective_causal_isolation_stale_priors_and_se3_non_identity(self) -> None:
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("s0", 1, _se3_translation(0.0, 0.0, 0.0), published_ns=10)
        ledger.publish_submap_pose("s1", 1, _se3_translation(20.0, 0.0, 0.0), published_ns=20)

        # obs_0 with T_submap_obs != I (rotation pi/2 + translation (2, 3, 0))
        T_obs0 = np.eye(4, dtype=np.float64)
        T_obs0[0, 0], T_obs0[0, 1] = 0.0, -1.0
        T_obs0[1, 0], T_obs0[1, 1] = 1.0, 0.0
        T_obs0[:3, 3] = (2.0, 3.0, 0.0)
        ledger.record_observation(
            ImmutableObservation(
                "obs_0",
                100,
                "1",
                "s0",
                T_submap_obs=T_obs0,
                metadata={"room_label": "kitchen", "floor_label": "floor_1"},
            )
        )
        ledger.record_observation(
            ImmutableObservation(
                "obs_hall",
                150,
                "2",
                "s0",
                T_submap_obs=_se3_translation(5.0, 0.0, 0.0),
                metadata={"room_label": "hallway", "floor_label": "floor_1"},
            )
        )
        ledger.record_observation(
            ImmutableObservation(
                "obs_1",
                200,
                "3",
                "s1",
                T_submap_obs=_se3_translation(1.0, 0.0, 0.0),
                metadata={"room_label": "office", "floor_label": "floor_1"},
            )
        )
        ledger.record_observation(
            ImmutableObservation(
                "obs_future",
                900,
                "4",
                "s1",
                T_submap_obs=_se3_translation(8.0, 8.0, 0.0),
                metadata={"room_label": "office", "floor_label": "floor_1"},
            )
        )

        # Crop vectors + incompatible feature_model_ver vector (attached before instance links)
        ledger.attach_appearance_embedding(
            "obs_0",
            "1",
            "siglip_v1",
            (1.0, 0.0, 0.0, 0.0),
            produced_ns=105,
            crop_id="crop_mug",
        )
        ledger.attach_appearance_embedding(
            "obs_0",
            "1",
            "siglip_v1",
            (0.0, 1.0, 0.0, 0.0),
            produced_ns=115,
            crop_id="crop_plate",
        )
        ledger.attach_appearance_embedding(
            "obs_1",
            "3",
            "dino_v2",
            (1.0, 0.0, 0.0, 0.0),
            produced_ns=220,
        )
        ledger.attach_appearance_embedding(
            "obs_future",
            "4",
            "siglip_v1",
            (0.0, 0.0, 1.0, 0.0),
            produced_ns=960,
        )

        # Multi-temporal links on same instance + separate crop embeddings on obs_0
        ledger.attach_instance_observation(
            InstanceObservationLink(
                "l_mug_1",
                "mug",
                "obs_0",
                "1",
                100,
                110,
                (1.0, 0.0, 0.5),
                (0.2, 0.2, 0.2),
                "mug",
                0.9,
                "siglip_v1",
                appearance_key="obs_0::crop_mug",
            )
        )
        ledger.attach_instance_observation(
            InstanceObservationLink(
                "l_plate_1",
                "plate",
                "obs_0",
                "1",
                100,
                120,
                (0.0, 1.0, 0.5),
                (0.3, 0.3, 0.1),
                "plate",
                0.9,
                "siglip_v1",
                appearance_key="obs_0::crop_plate",
            )
        )
        ledger.attach_instance_observation(
            InstanceObservationLink(
                "l_lamp_early",
                "lamp",
                "obs_1",
                "3",
                200,
                210,
                (0.5, 0.0, 0.4),
                (0.2, 0.2, 0.4),
                "desk lamp",
                0.9,
                "siglip_v1",
            )
        )
        # Future observation moves lamp elsewhere at t=950; must NOT overwrite t<=500 query!
        ledger.attach_instance_observation(
            InstanceObservationLink(
                "l_lamp_future",
                "lamp",
                "obs_future",
                "4",
                900,
                950,
                (0.0, 0.0, 0.4),
                (0.2, 0.2, 0.4),
                "desk lamp",
                0.95,
                "siglip_v1",
            )
        )
        ledger.attach_instance_observation(
            InstanceObservationLink(
                "l_hall_vase",
                "vase",
                "obs_hall",
                "2",
                150,
                160,
                (0.0, 0.0, 0.5),
                (0.2, 0.2, 0.4),
                "vase",
                0.85,
                "siglip_v1",
            )
        )

        # Early prior at t=240 and future prior at t=920 on lamp
        ledger.record_reasoning_prior(
            ReasoningPrior(
                "p_early",
                200,
                240,
                "obs_1",
                "s1",
                "semantic_intuition",
                "early lamp clue",
                0.8,
            )
        )
        ledger.record_reasoning_prior(
            ReasoningPrior(
                "p_future",
                900,
                920,
                "obs_future",
                "s1",
                "semantic_intuition",
                "future lamp clue",
                0.95,
            )
        )

        # HybridSceneStore with T_submap_obs != I object and future-anchored object
        store = HybridSceneStore(
            objects=[
                HybridObjectRecord(
                    object_id="counter_0",
                    geometric_category="counter",
                    submap_id="s0",
                    anchor_observation_id="obs_0",
                    mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
                    mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
                    mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
                    center_anchor_xyz=(1.0, 0.0, 0.0),
                    center_world_xyz=(0.0, 0.0, 0.0),
                    obb_extent_lwh_m=(1.2, 0.8, 0.9),
                    obb_yaw_anchor_rad=0.0,
                    height_above_floor_m=0.9,
                    point_count=20,
                    semantic_label="counter",
                ),
                HybridObjectRecord(
                    object_id="future_safe",
                    geometric_category="safe",
                    submap_id="s1",
                    anchor_observation_id="obs_future",
                    mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
                    mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
                    mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
                    center_anchor_xyz=(0.0, 0.0, 0.0),
                    center_world_xyz=(28.0, 8.0, 0.0),
                    obb_extent_lwh_m=(0.5, 0.5, 0.5),
                    obb_yaw_anchor_rad=0.0,
                    height_above_floor_m=0.5,
                    point_count=10,
                    semantic_label="safe",
                ),
            ],
            skeleton_edges=[
                SkeletonEdge(
                    edge_id="skel_counter_lamp",
                    parent_id="counter_0",
                    child_id="lamp",
                    relation="near",
                    submap_id="s0",
                    anchor_observation_id="obs_1",
                    clearance_m=1.0,
                )
            ],
        )

        # Loop closure rev 2 moves s1 to x=2.0 at t=500.
        ledger.publish_submap_pose("s1", 2, _se3_translation(2.0, 0.0, 0.0), published_ns=500)

        # First sync ALL data up to t=1000 & rev=2 into retriever!
        retriever = TreeGraphRetriever()
        retriever.sync_from_sources(ledger, hybrid_store=store, as_of_ns=1000, pose_revision=2)

        # Verify T_submap_obs != I rotated/translated HybridObjectRecord: (1,0,0) -> (2, 4, 0)
        counter_world = retriever.voxel_index.resolve_world_xyz("inst:counter_0", as_of_ns=300)
        np.testing.assert_allclose(counter_world, (2.0, 4.0, 0.0), atol=1e-6)

        # Verify incompatible feature_model_ver (siglip_v1 vs dino_v2) did NOT create cross-view edge!
        app_edges = retriever.graph.get_edges(EDGE_APPEARANCE_CROSS_VIEW)
        for ae in app_edges:
            self.assertFalse(
                ("obs_0" in ae.src_id and "obs_1" in ae.dst_id)
                or ("obs_1" in ae.src_id and "obs_0" in ae.dst_id)
            )

        # Verify retrospective query at (as_of_ns=300, pose_revision=1) after t=1000 sync:
        # 1) Must NOT leak future safe or future lamp position (28, 8, 0.4) -> must see rev=1 (21.5, 0, 0.4)
        res_retro = retriever.retrieve(
            "desk lamp",
            as_of_ns=300,
            pose_revision=1,
            max_hops=0,
        )
        retro_lamp = next(c for c in res_retro.candidates if c.entity_id == "inst:lamp")
        np.testing.assert_allclose(retro_lamp.world_xyz, (21.5, 0.0, 0.4), atol=1e-6)

        # 2) Same-submap different-room isolation: kitchen pruning must NOT include hallway vase!
        res_kitchen = retriever.retrieve(
            "mug",
            query_visual_vec=(1.0, 0.0, 0.0, 0.0),
            feature_model_ver="siglip_v1",
            region_hints=("kitchen",),
            as_of_ns=300,
            pose_revision=1,
        )
        kitchen_ids = {c.entity_id for c in res_kitchen.candidates}
        self.assertIn("inst:mug", kitchen_ids)
        self.assertNotIn("inst:vase", kitchen_ids)
        # crop_id binding puts mug ahead of plate on obs_0
        self.assertEqual(res_kitchen.candidates[0].entity_id, "inst:mug")

        # 3) topo_bonus zero future prior leakage when query is at as_of_ns=300, max_hops=0
        # Attach a future prior directly to inst:mug at t=800 and check max_hops=0 at as_of_ns=300 vs 900.
        retriever.graph.upsert_node(
            GraphNode("prior:p_mug_fut", "prior", "mug future", "s0", "obs_0", created_ns=800)
        )
        retriever.graph.add_edge(
            GraphEdge("prior_edge:p_mug_fut", "inst:mug", "prior:p_mug_fut", EDGE_REASONING_PRIOR, 0.95, learned_ns=800)
        )
        r_before = retriever.retrieve("mug", as_of_ns=300, pose_revision=1, max_hops=0)
        mug_before = next(c for c in r_before.candidates if c.entity_id == "inst:mug")
        self.assertEqual(mug_before.features.topo_relation_score, 0.0)

        # 4) Stale prior invalidation + retrieve(as_of_ns=None) evidence learned_ns propagation
        retriever.graph.mark_edge_stale("prior_edge:p_mug_fut", stale_since_ns=850)
        r_mid = retriever.retrieve("mug", as_of_ns=820, pose_revision=1, max_hops=0)
        mug_mid = next(c for c in r_mid.candidates if c.entity_id == "inst:mug")
        self.assertGreater(mug_mid.features.topo_relation_score, 0.0)
        r_after_stale = retriever.retrieve("mug", as_of_ns=900, pose_revision=1, max_hops=0)
        mug_after_stale = next(c for c in r_after_stale.candidates if c.entity_id == "inst:mug")
        self.assertEqual(mug_after_stale.features.topo_relation_score, 0.0)

        # When as_of_ns=None, emitted SceneDelta uses max contributing evidence timestamp (>= 950)
        r_all = retriever.retrieve(
            "desk lamp",
            query_visual_vec=(0.0, 0.0, 1.0, 0.0),
            feature_model_ver="siglip_v1",
            as_of_ns=None,
            emit_deltas=True,
        )
        self.assertGreater(len(r_all.emitted_deltas), 0)
        top_delta = r_all.emitted_deltas[0]
        self.assertGreaterEqual(top_delta.learned_ns, 950)
        self.assertEqual(retriever.retrieve("mug", top_k=0).candidates, ())

        # 5) Test early rejection of future-anchored HybridObjectRecord
        r_early_sync = TreeGraphRetriever()
        r_early_sync.sync_from_sources(ledger, hybrid_store=store, as_of_ns=250, pose_revision=1)
        self.assertNotIn("inst:future_safe", r_early_sync.graph._nodes)

    def test_large_radius_voxel_edge_overwrite_and_concurrent_out_of_order_deltas(self) -> None:
        # 1) Large-radius entity bucket step in SubmapLocalVoxelIndex
        vox = SubmapLocalVoxelIndex(voxel_size_m=0.5)
        vox.set_submap_pose("s0", _se3_translation(0.0, 0.0, 0.0), pose_revision=1)
        vox.upsert_entity(entity_id="big_bed", submap_id="s0", p_submap=(0.0, 0.0, 0.0), radius_m=2.4)
        hits = vox.query_radius((2.3, 0.0, 0.0), radius_m=0.2)
        self.assertEqual([h[0] for h in hits], ["big_bed"])

        # 2) Bidirectional ::rev update when overwriting an existing GraphEdge
        g = SpatioTemporalMemoryGraph()
        g.upsert_node(GraphNode("a", "observation", "a", "s0"))
        g.upsert_node(GraphNode("b", "observation", "b", "s0"))
        g.add_edge(GraphEdge("e1", "a", "b", EDGE_TOPO_ADJACENCY, weight=0.9, valid=True))
        g.add_edge(GraphEdge("e1", "a", "b", EDGE_TOPO_ADJACENCY, weight=0.3, valid=False))
        self.assertFalse(g._edges["e1::rev"].valid)
        self.assertAlmostEqual(g._edges["e1::rev"].weight, 0.3, places=5)

        # 3) identity_swapped + out-of-order learned_ns poll_causal + concurrent threads
        stream = SceneDeltaStream()
        ev_swap = stream.emit(
            delta_kind="target_stale",
            entity_id="inst:chair",
            label="chair",
            observation_id="obs_1",
            pose_revision=1,
            timestamp_ns=900,
            learned_ns=900,
            confidence=0.9,
            reason="identity_swapped",
        )
        ev_backfill = stream.emit(
            delta_kind="place_discovered",
            entity_id="room:hall",
            label="hall",
            observation_id="obs_0",
            pose_revision=1,
            timestamp_ns=100,
            learned_ns=100,
            confidence=0.8,
            reason="new_region",
        )
        seen: set[int] = set()
        batch1, cursor1 = stream.poll_causal(since_seq=0, seen_seqs=seen, as_of_ns=500, pose_revision=1)
        self.assertEqual([d.seq for d in batch1], [ev_backfill.seq])
        self.assertEqual(cursor1, 0)  # Must NOT jump past blocked seq=1!

        batch2, cursor2 = stream.poll_causal(
            since_seq=cursor1, seen_seqs=seen, as_of_ns=1000, pose_revision=1
        )
        self.assertEqual([d.seq for d in batch2], [ev_swap.seq])
        self.assertEqual(cursor2, ev_backfill.seq)

        errors: list[Exception] = []

        def _writer() -> None:
            try:
                for i in range(40):
                    stream.emit(
                        delta_kind="target_candidate",
                        entity_id=f"inst:t{i}",
                        label="mug",
                        observation_id="obs_0",
                        pose_revision=1,
                        timestamp_ns=1000 + i,
                        learned_ns=1000 + i,
                        confidence=0.7,
                        reason="retrieval_hit",
                    )
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        def _reader() -> None:
            try:
                local_seen: set[int] = set()
                cur = 0
                for _ in range(40):
                    _, cur = stream.poll_causal(since_seq=cur, seen_seqs=local_seen)
            except Exception as exc:  # pragma: no cover
                errors.append(exc)

        threads = [threading.Thread(target=_writer), threading.Thread(target=_reader)]
        for th in threads:
            th.start()
        for th in threads:
            th.join()
        self.assertEqual(errors, [])

    def test_per_submap_pub_ns_voxel_replay_valid_false_delta_pub_ns_rebind_and_voxel_prune(self) -> None:
        # 1) Voxel out-of-order replay: B(t=500) then A(t=100) must NOT corrupt latest B!
        vox = SubmapLocalVoxelIndex(voxel_size_m=0.5)
        vox.set_submap_pose("s0", _se3_translation(0.0, 0.0, 0.0), pose_revision=1, published_ns=10)
        vox.upsert_entity(entity_id="mover", submap_id="s0", p_submap=(10.0, 0.0, 0.0), learned_ns=500)
        vox.upsert_entity(entity_id="mover", submap_id="s0", p_submap=(1.0, 0.0, 0.0), learned_ns=100)
        self.assertEqual([h[0] for h in vox.query_radius((10.0, 0.0, 0.0), 0.6, as_of_ns=600)], ["mover"])
        self.assertEqual([h[0] for h in vox.query_radius((1.0, 0.0, 0.0), 0.6, as_of_ns=200)], ["mover"])
        self.assertEqual(vox._entity_voxel["mover"], ("s0", (20, 0, 0)))

        # 2) is_edge_valid_at honors explicit valid=False even when endpoints are co-located,
        #    and preserves retrospective rev=1 invalidity after rev=2 loop closure!
        g = SpatioTemporalMemoryGraph(max_topo_distance_m=15.0)
        g.set_submap_pose("s0", _se3_translation(0.0, 0.0, 0.0), pose_revision=1, published_ns=10)
        g.set_submap_pose("s1", _se3_translation(20.0, 0.0, 0.0), pose_revision=1, published_ns=20)
        g.upsert_node(GraphNode("a", "instance", "a", "s0", created_ns=50, p_submap=np.zeros(3), world_xyz=np.zeros(3)))
        g.upsert_node(GraphNode("b", "instance", "b", "s0", created_ns=50, p_submap=np.zeros(3), world_xyz=np.zeros(3)))
        g.upsert_node(GraphNode("c", "instance", "c", "s1", created_ns=50, p_submap=np.zeros(3), world_xyz=np.array([20.0, 0.0, 0.0])))
        manual_false = GraphEdge("e_manual", "a", "b", EDGE_TOPO_ADJACENCY, weight=0.9, valid=False, distance_gated=False)
        cross_skel = GraphEdge("e_cross", "a", "c", EDGE_TOPO_ADJACENCY, weight=0.9, valid=False, distance_gated=True)
        g.add_edge(manual_false)
        g.add_edge(cross_skel)
        g.on_loop_closure({"s1": (2, _se3_translation(1.0, 0.0, 0.0), 500)}, pose_revision=2)
        self.assertFalse(g.is_edge_valid_at(manual_false))
        self.assertFalse(g.is_edge_valid_at(cross_skel, as_of_ns=100, pose_revision=1))
        self.assertTrue(g.is_edge_valid_at(cross_skel, as_of_ns=600, pose_revision=2))

        # 3) Per-submap published_ns preservation + SceneDelta learned_ns >= pose published_ns
        #    + appearance-before-link incremental rebinding + tree pruning constraining voxel recall
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("s0", 1, _se3_translation(0.0, 0.0, 0.0), published_ns=10)
        ledger.publish_submap_pose("s1", 1, _se3_translation(10.0, 0.0, 0.0), published_ns=20)
        ledger.record_observation(
            ImmutableObservation(
                "obs_kit", 100, "1", "s0",
                T_submap_obs=_se3_translation(0.0, 0.0, 0.0),
                metadata={"room_label": "kitchen", "floor_label": "floor_1"},
            )
        )
        ledger.record_observation(
            ImmutableObservation(
                "obs_hal", 150, "2", "s0",
                T_submap_obs=_se3_translation(0.5, 0.0, 0.0),
                metadata={"room_label": "hallway", "floor_label": "floor_1"},
            )
        )
        ledger.record_observation(
            ImmutableObservation(
                "obs_off", 200, "3", "s1",
                T_submap_obs=_se3_translation(0.0, 0.0, 0.0),
                metadata={"room_label": "office", "floor_label": "floor_1"},
            )
        )
        # Attach appearance vectors FIRST before InstanceObservationLinks exist
        ledger.attach_appearance_embedding("obs_kit", "1", "siglip_v1", (1.0, 0.0, 0.0), produced_ns=210)
        ledger.attach_appearance_embedding("obs_off", "3", "siglip_v1", (0.99, 0.1, 0.0), produced_ns=220)

        retriever = TreeGraphRetriever()
        retriever.sync_from_sources(ledger, as_of_ns=250, pose_revision=1)
        self.assertEqual(retriever.appearance_index._entries["obs_kit"].entity_id, "")
        prev_vec = retriever.appearance_index._entries["obs_kit"].vector

        # Now attach InstanceObservationLinks later (t=600) and loop-close s1 at t=700
        ledger.attach_instance_observation(
            InstanceObservationLink("lnk_k", "cup_k", "obs_kit", "1", 100, 600, (0.2, 0.0, 0.0), (0.2, 0.2, 0.2), "cup", 0.9, "siglip_v1")
        )
        ledger.attach_instance_observation(
            InstanceObservationLink("lnk_h", "vase_h", "obs_hal", "2", 150, 605, (0.0, 0.0, 0.0), (0.2, 0.2, 0.2), "vase", 0.9, "siglip_v1")
        )
        ledger.attach_instance_observation(
            InstanceObservationLink("lnk_o", "cup_o", "obs_off", "3", 200, 610, (0.0, 0.0, 0.0), (0.2, 0.2, 0.2), "cup", 0.9, "siglip_v1")
        )
        ledger.publish_submap_pose("s1", 2, _se3_translation(3.0, 0.0, 0.0), published_ns=700)
        retriever.sync_from_sources(ledger, as_of_ns=750, pose_revision=2)

        # Fix 1: s0's own published_ns=10 must NOT be overwritten by s1's max_pub_ns=700
        self.assertIsNotNone(retriever.graph.resolve_submap_pose("s0", as_of_ns=100, pose_revision=1))
        self.assertIsNotNone(retriever.voxel_index.resolve_submap_pose("s0", as_of_ns=100, pose_revision=1))

        # Fix 5 (#35) + vector identity: zero recompute/copy on rebind, and cross-view inst edge at 610
        self.assertEqual(retriever.appearance_index.recompute_count, 0)
        self.assertIs(retriever.appearance_index._entries["obs_kit"].vector, prev_vec)
        self.assertEqual(retriever.appearance_index._entries["obs_kit"].entity_id, "inst:cup_k")
        app_edges = retriever.graph.get_edges(EDGE_APPEARANCE_CROSS_VIEW)
        self.assertTrue(any(e.src_id == "inst:cup_k" and e.dst_id == "inst:cup_o" and e.learned_ns == 610 for e in app_edges))

        # #39 + #44 Fix 1, 2 & 7:
        # - Direct search(as_of_ns=250) sanitizes returned entry.entity_id == "" (reusing vector)
        # - Retro retrieve(as_of_ns=250) routes visual hit to obs:obs_kit & traverses [220, 600) obs<->obs
        # - Half-bound [600, 610) connects inst:cup_k <-> obs:obs_off in 1 hop (max_hops=1)!
        direct_early = retriever.appearance_index.search((1.0, 0.0, 0.0), as_of_ns=250)
        self.assertTrue(len(direct_early) >= 1)
        for ent_view, _ in direct_early:
            self.assertEqual(ent_view.entity_id, "")
            self.assertEqual(ent_view.entity_learned_ns, 0)
        self.assertIs(direct_early[0][0].vector, prev_vec)

        early_app_hits = retriever.appearance_index.search(
            (1.0, 0.0, 0.0), as_of_ns=250, allowed_entity_ids={"inst:cup_k"}
        )
        self.assertEqual(early_app_hits, [])
        res_early_app = retriever.retrieve(
            "office", query_visual_vec=(1.0, 0.0, 0.0), as_of_ns=250, pose_revision=1, max_hops=1
        )
        early_ids = {c.entity_id for c in res_early_app.candidates}
        self.assertIn("obs:obs_kit", early_ids)
        self.assertIn("obs:obs_off", early_ids)
        self.assertNotIn("inst:cup_k", early_ids)

        res_half_bound = retriever.retrieve(
            "office", query_visual_vec=(1.0, 0.0, 0.0), as_of_ns=605, pose_revision=1, max_hops=1
        )
        half_ids = {c.entity_id for c in res_half_bound.candidates}
        self.assertIn("inst:cup_k", half_ids)
        self.assertIn("obs:obs_off", half_ids)
        self.assertNotIn("inst:cup_o", half_ids)

        # #39 Fix 7: SceneDelta.pose_revision records actual resolved rev=1 under cap pose_revision=2
        res_s0_cap2 = retriever.retrieve(
            "cup",
            region_hints=("kitchen",),
            as_of_ns=750,
            pose_revision=2,
            emit_deltas=True,
        )
        cup_k_deltas = [d for d in res_s0_cap2.emitted_deltas if d.entity_id == "inst:cup_k"]
        self.assertEqual(len(cup_k_deltas), 1)
        self.assertEqual(cup_k_deltas[0].pose_revision, 1)

        # Fix 6 (#35): Tree pruning to kitchen constrains query_world_xyz voxel recall (must NOT leak hallway vase_h!)
        res_kit_vox = retriever.retrieve(
            "cup",
            query_world_xyz=(0.4, 0.0, 0.0),
            region_hints=("kitchen",),
            max_hops=0,
            as_of_ns=750,
            pose_revision=2,
        )
        self.assertNotIn("inst:vase_h", [c.entity_id for c in res_kit_vox.candidates])

        # Fix 4 (#35): Post-loop SceneDelta emitted with as_of_ns=None carries loop pose published_ns >= 700
        res_off = retriever.retrieve(
            "cup",
            region_hints=("office",),
            as_of_ns=None,
            emit_deltas=True,
        )
        cup_o_deltas = [d for d in res_off.emitted_deltas if d.entity_id == "inst:cup_o"]
        self.assertEqual(len(cup_o_deltas), 1)
        self.assertGreaterEqual(cup_o_deltas[0].learned_ns, 700)

    def test_causal_edge_cases_multi_instance_clear_non_rigid_voxel_unpublished_pose_and_cross_submap_diffusion(self) -> None:
        # 1) #39 Fix 3 + #44 Fix 2 & 3: single-instance (120) -> multi-instance disambiguation (200)
        #    keeps [120, 200) binding + cross-view edge intact while clearing >=200 back to ""
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("s0", 1, _se3_translation(0.0, 0.0, 0.0), published_ns=10)
        ledger.record_observation(ImmutableObservation("o_multi", 100, "1", "s0"))
        ledger.record_observation(ImmutableObservation("o_other", 105, "2", "s0"))
        ledger.attach_appearance_embedding("o_multi", "1", "siglip_v1", (1.0, 0.0), produced_ns=110)
        ledger.attach_appearance_embedding("o_other", "2", "siglip_v1", (0.99, 0.1), produced_ns=110)
        ledger.attach_instance_observation(
            InstanceObservationLink("lnk_a", "item_a", "o_multi", "1", 100, 120, (0.5, 0.0, 0.0), (0.2, 0.2, 0.2), "cup", 0.9, "siglip_v1")
        )
        ledger.attach_instance_observation(
            InstanceObservationLink("lnk_c", "item_c", "o_other", "2", 105, 130, (2.0, 0.0, 0.0), (0.2, 0.2, 0.2), "mug", 0.9, "siglip_v1")
        )
        r = TreeGraphRetriever()
        r.sync_from_sources(ledger, as_of_ns=150, pose_revision=1)
        self.assertEqual(r.appearance_index._entries["o_multi"].entity_id, "inst:item_a")

        ledger.attach_instance_observation(
            InstanceObservationLink("lnk_b", "item_b", "o_multi", "1", 100, 200, (1.0, 0.0, 0.0), (0.2, 0.2, 0.2), "bowl", 0.9, "siglip_v1")
        )
        r.sync_from_sources(ledger, as_of_ns=250, pose_revision=1)
        self.assertEqual(r.appearance_index._entries["o_multi"].entity_id, "")
        self.assertEqual(r.appearance_index._entity_to_keys.get("inst:item_a", []), [])

        # Retro query at as_of_ns=150 MUST still see inst:item_a AND traverse inst:item_a <-> inst:item_c!
        retro_search_150 = r.appearance_index.search((1.0, 0.0), as_of_ns=150, allowed_observation_ids={"o_multi"})
        self.assertEqual(retro_search_150[0][0].entity_id, "inst:item_a")
        self.assertEqual(
            [e for e in r.graph.get_edges(EDGE_APPEARANCE_CROSS_VIEW) if r.graph.is_edge_valid_at(e, as_of_ns=150) and e.src_id == "inst:item_a" and e.dst_id == "inst:item_c"].__len__(),
            1,
        )
        self.assertEqual(
            [e for e in r.graph.get_edges(EDGE_APPEARANCE_CROSS_VIEW) if r.graph.is_edge_valid_at(e, as_of_ns=250) and e.src_id == "obs:o_multi" and e.dst_id == "inst:item_c"].__len__(),
            1,
        )

        # 2) #39 Fix 4 + #44 Fix 5: non-rigid voxel loop update with empty submap_poses uses published_ns=500
        #    and preserves both (t=100, rev=1) and (t=500, rev=1)
        vox = SubmapLocalVoxelIndex(voxel_size_m=0.5)
        vox.set_submap_pose("s0", _se3_translation(0.0, 0.0, 0.0), pose_revision=1, published_ns=10)
        vox.upsert_entity(entity_id="deform_x", submap_id="s0", p_submap=(1.0, 0.0, 0.0), learned_ns=100, pose_revision=0)
        vox.on_loop_closure(
            {},
            non_rigid_local_updates={"deform_x": ("s0", (4.0, 0.0, 0.0))},
            published_ns=500,
        )
        np.testing.assert_allclose(vox.resolve_world_xyz("deform_x", as_of_ns=200, pose_revision=1), (1.0, 0.0, 0.0), atol=1e-6)
        np.testing.assert_allclose(vox.resolve_world_xyz("deform_x", as_of_ns=600, pose_revision=1), (4.0, 0.0, 0.0), atol=1e-6)

        # 3) #39 Fix 5 & 6 + #44 Fix 4, 6 & reverse-diffusion hint:
        #    - Early sync (200) vs late sync (800 -> retro 200) produce identical unpublished behavior (no T_ws=I!)
        #    - distance_gated=True edge with unpublished endpoint returns is_edge_valid_at == False
        #    - Reverse diffusion mug_b (sb, pub=700) -> table_a (sa, pub=10) propagates pub=700!
        ledger2 = CausalMemoryLedger()
        ledger2.publish_submap_pose("sa", 1, _se3_translation(0.0, 0.0, 0.0), published_ns=10)
        ledger2.record_observation(ImmutableObservation("oa", 100, "1", "sa", metadata={"room_label": "kitchen"}))
        ledger2.record_observation(ImmutableObservation("ob", 150, "2", "sb", metadata={"room_label": "den"}))
        ledger2.attach_instance_observation(
            InstanceObservationLink("la", "table_a", "oa", "1", 100, 110, (0.0, 0.0, 0.0), (1.0, 1.0, 0.8), "table", 0.9, "siglip_v1")
        )
        ledger2.attach_instance_observation(
            InstanceObservationLink("lb", "mug_b", "ob", "2", 150, 160, (0.5, 0.0, 0.0), (0.2, 0.2, 0.2), "mug", 0.9, "siglip_v1")
        )
        # Early sync before sb's first pose exists -> voxel query at (0.5, 0, 0) must NOT use T_ws=I for mug_b!
        r_early = TreeGraphRetriever()
        r_early.sync_from_sources(ledger2, as_of_ns=200, pose_revision=1)
        res_early_only = r_early.retrieve("mug", query_world_xyz=(0.5, 0.0, 0.0), region_hints=("den",), as_of_ns=200, pose_revision=1, max_hops=0)
        mug_early = next(c for c in res_early_only.candidates if c.entity_id == "inst:mug_b")
        self.assertIsNone(mug_early.world_xyz)
        self.assertEqual(r_early.voxel_index.query_radius((0.5, 0.0, 0.0), 1.0, as_of_ns=200, allowed_entity_ids={"inst:mug_b"}), [])

        # First pose for sb is published MUCH later at t=500, then loop-closed at t=700!
        ledger2.publish_submap_pose("sb", 1, _se3_translation(20.0, 0.0, 0.0), published_ns=500)
        ledger2.publish_submap_pose("sb", 2, _se3_translation(2.0, 0.0, 0.0), published_ns=700)
        r2 = TreeGraphRetriever()
        r2.sync_from_sources(ledger2, as_of_ns=800, pose_revision=2)
        cross_edge = GraphEdge("cross_ab", "inst:table_a", "inst:mug_b", EDGE_TOPO_ADJACENCY, weight=0.9, learned_ns=180, distance_gated=True)
        r2.graph.add_edge(cross_edge, bidirectional=True)

        # distance_gated edge is False at as_of_ns=200 (sb pose unpublished!)
        self.assertFalse(r2.graph.is_edge_valid_at(cross_edge, as_of_ns=200, pose_revision=1))

        # At as_of_ns=200, sb pose is NOT yet published -> world_xyz MUST be None (identical to early sync!)
        res_unpub = r2.retrieve("mug", query_world_xyz=(0.5, 0.0, 0.0), region_hints=("den",), as_of_ns=200, pose_revision=1, max_hops=0)
        mug_unpub = next(c for c in res_unpub.candidates if c.entity_id == "inst:mug_b")
        self.assertIsNone(mug_unpub.world_xyz)

        # Forward & reverse diffusion across cross_ab both propagate sb's pub=700 into SceneDelta!
        res_diff_fwd = r2.retrieve("table", region_hints=("kitchen",), as_of_ns=None, max_hops=1, emit_deltas=True)
        mug_deltas = [d for d in res_diff_fwd.emitted_deltas if d.entity_id == "inst:mug_b"]
        self.assertEqual(len(mug_deltas), 1)
        self.assertGreaterEqual(mug_deltas[0].learned_ns, 700)
        self.assertEqual(mug_deltas[0].pose_revision, 2)

        # Reverse diffusion: mug_b (sb, pub=700) -> table_a (sa, own pub=10) MUST propagate >= 700 to table_a!
        res_diff_rev = r2.retrieve("mug", region_hints=("den",), as_of_ns=None, max_hops=1, emit_deltas=True)
        table_deltas = [d for d in res_diff_rev.emitted_deltas if d.entity_id == "inst:table_a"]
        self.assertEqual(len(table_deltas), 1)
        self.assertGreaterEqual(table_deltas[0].learned_ns, 700)
        self.assertEqual(table_deltas[0].pose_revision, 1)

    def test_cross_view_appearance_top_k_cap_and_causal_monotonicity(self) -> None:
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("s0", 0, _se3_translation(0.0, 0.0, 0.0), published_ns=0)
        for k in range(24):
            oid = f"o_{k:02d}"
            ts = 100 * (k + 1)
            ledger.record_observation(ImmutableObservation(oid, ts, str(k), "s0"))
            ledger.attach_appearance_embedding(
                oid,
                str(k),
                "siglip_v1",
                (1.0, 0.002 * float(k), 0.0),
                produced_ns=ts,
            )

        r = TreeGraphRetriever()
        r.sync_from_sources(ledger, as_of_ns=1200)
        edges_mid = {
            e.edge_id
            for e in r.graph.get_edges(EDGE_APPEARANCE_CROSS_VIEW)
            if r.graph.is_edge_valid_at(e, as_of_ns=1200)
        }
        self.assertLessEqual(len(edges_mid), 12 * 5)
        self.assertGreater(len(edges_mid), 0)

        r.sync_from_sources(ledger, as_of_ns=2400)
        edges_full_undirected = {
            e.edge_id for e in r.graph.get_edges(EDGE_APPEARANCE_CROSS_VIEW)
        }
        # Uncapped complete graph on 24 obs has 24*23//2 = 276 undirected edges; top-5 <= 24*5 = 120
        self.assertLessEqual(len(edges_full_undirected), 24 * 5)
        edges_retro_mid = {
            e.edge_id
            for e in r.graph.get_edges(EDGE_APPEARANCE_CROSS_VIEW)
            if r.graph.is_edge_valid_at(e, as_of_ns=1200)
        }
        self.assertTrue(edges_mid.issubset(edges_retro_mid))

    def test_inst_and_geom_namespace_isolation_prevents_overwrite(self) -> None:
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("s0", 0, _se3_translation(0.0, 0.0, 0.0), published_ns=0)
        ledger.record_observation(ImmutableObservation("obs_0", 100, "1", "s0"))
        ledger.attach_instance_observation(
            InstanceObservationLink(
                "lnk_obj1",
                "obj_0001",
                "obs_0",
                "1",
                100,
                110,
                (1.0, 0.0, 0.0),
                (0.5, 0.5, 0.8),
                "chair",
                0.95,
                "siglip_v1",
            )
        )
        store = HybridSceneStore(
            objects=[
                HybridObjectRecord(
                    object_id="obj_0001",
                    geometric_category="desk_or_table",
                    submap_id="s0",
                    anchor_observation_id="obs_0",
                    mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
                    mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
                    mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
                    center_anchor_xyz=(8.0, 0.0, 0.0),
                    center_world_xyz=(8.0, 0.0, 0.0),
                    obb_extent_lwh_m=(1.2, 0.8, 0.75),
                    obb_yaw_anchor_rad=0.0,
                    height_above_floor_m=0.75,
                    point_count=30,
                    semantic_label="desk",
                ),
                HybridObjectRecord(
                    object_id="geom_0001",
                    geometric_category="desk_or_table",
                    submap_id="s0",
                    anchor_observation_id="obs_0",
                    mesh_vertices_anchor=np.zeros((3, 3), dtype=np.float32),
                    mesh_faces=np.array([[0, 1, 2]], dtype=np.int32),
                    mesh_colors_rgb=np.zeros((3, 3), dtype=np.uint8),
                    center_anchor_xyz=(5.0, 2.0, 0.0),
                    center_world_xyz=(5.0, 2.0, 0.0),
                    obb_extent_lwh_m=(1.0, 0.7, 0.7),
                    obb_yaw_anchor_rad=0.0,
                    height_above_floor_m=0.7,
                    point_count=25,
                    semantic_label="table",
                ),
            ]
        )
        r = TreeGraphRetriever()
        r.sync_from_sources(ledger, hybrid_store=store, as_of_ns=200, pose_revision=0)
        self.assertIn("inst:obj_0001", r.graph._nodes)
        self.assertIn("geom:obj_0001", r.graph._nodes)
        self.assertIn("geom:geom_0001", r.graph._nodes)

        ledger.publish_submap_pose("s0", 1, _se3_translation(3.0, 0.0, 0.0), published_ns=500)
        r.sync_from_sources(ledger, hybrid_store=store, as_of_ns=600, pose_revision=1)

        retro_inst, _ = r.graph.resolve_node_world_xyz(
            r.graph._nodes["inst:obj_0001"], as_of_ns=200, pose_revision=0
        )
        retro_geom, _ = r.graph.resolve_node_world_xyz(
            r.graph._nodes["geom:obj_0001"], as_of_ns=200, pose_revision=0
        )
        rev1_inst, _ = r.graph.resolve_node_world_xyz(
            r.graph._nodes["inst:obj_0001"], as_of_ns=600, pose_revision=1
        )
        np.testing.assert_allclose(retro_inst, (1.0, 0.0, 0.0), atol=1e-6)
        np.testing.assert_allclose(retro_geom, (8.0, 0.0, 0.0), atol=1e-6)
        np.testing.assert_allclose(rev1_inst, (4.0, 0.0, 0.0), atol=1e-6)

    def test_room_hypothesis_prior_links_tree_causally_without_future_leakage(self) -> None:
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("s_early", 0, _se3_translation(0.0, 0.0, 0.0), published_ns=0)
        ledger.publish_submap_pose("s_target", 0, _se3_translation(5.0, 0.0, 0.0), published_ns=0)
        ledger.record_observation(
            ImmutableObservation("obs_early", 100, "1", "s_early", metadata={"room_label": "bedroom"})
        )
        ledger.attach_instance_observation(
            InstanceObservationLink(
                "l_early", "bed_lamp", "obs_early", "1", 100, 110, (0.5, 0.0, 0.5), (0.3, 0.3, 0.4), "lamp", 0.9, "siglip_v1"
            )
        )
        ledger.record_observation(
            ImmutableObservation("obs_target", 150, "2", "s_target", metadata={})
        )
        ledger.attach_instance_observation(
            InstanceObservationLink(
                "l_target", "bedroom_mug", "obs_target", "2", 150, 160, (0.4, 0.0, 0.4), (0.2, 0.2, 0.2), "mug", 0.9, "siglip_v1"
            )
        )
        ledger.record_reasoning_prior(
            ReasoningPrior(
                prior_id="rp_bed",
                submap_id="s_target",
                observation_id="obs_target",
                prior_kind="room_hypothesis",
                label="bedroom",
                score=0.92,
                rationale="visual classifier",
                timestamp_ns=150,
                learned_ns=500,
            )
        )

        r = TreeGraphRetriever()
        r.sync_from_sources(ledger, as_of_ns=1000)

        pre_prune = r.tree.prune_candidates("mug", region_hints=("bedroom",), as_of_ns=200)
        self.assertFalse(pre_prune.fallback_triggered)
        self.assertIn("inst:bed_lamp", pre_prune.leaf_ids)
        self.assertNotIn("inst:bedroom_mug", pre_prune.leaf_ids)

        post_prune = r.tree.prune_candidates("mug", region_hints=("bedroom",), as_of_ns=600)
        self.assertFalse(post_prune.fallback_triggered)
        self.assertIn("room:bedroom", post_prune.matched_branch_ids)
        self.assertIn("inst:bedroom_mug", post_prune.leaf_ids)

    def test_generic_room_and_floor_stopwords_do_not_bypass_fallback(self) -> None:
        tree = HierarchicalMemoryTree()
        tree.add_node(node_id="building:main", level="building", label="building", created_ns=0)
        tree.add_node(
            node_id="floor:floor_0",
            level="floor",
            label="floor_0",
            created_ns=0,
            parent_ids=("building:main",),
        )
        tree.add_node(
            node_id="room:living_room",
            level="room",
            label="living_room",
            created_ns=10,
            parent_ids=("floor:floor_0",),
        )
        tree.add_node(
            node_id="room:dining_room",
            level="room",
            label="dining_room",
            created_ns=10,
            parent_ids=("floor:floor_0",),
        )
        tree.add_node(
            node_id="inst:sofa_0",
            level="leaf",
            label="sofa",
            created_ns=20,
            parent_ids=("room:living_room",),
        )
        tree.add_node(
            node_id="inst:table_0",
            level="leaf",
            label="table",
            created_ns=20,
            parent_ids=("room:dining_room",),
        )

        hit_living = tree.prune_candidates("sofa", region_hints=("living_room",))
        self.assertFalse(hit_living.fallback_triggered)
        self.assertEqual(hit_living.matched_branch_ids, ("room:living_room",))
        self.assertEqual(hit_living.leaf_ids, ("inst:sofa_0",))

        miss_attic = tree.prune_candidates("chair", region_hints=("nonexistent_attic_room_999",))
        self.assertTrue(miss_attic.fallback_triggered)
        self.assertEqual(miss_attic.matched_branch_ids, ())
        self.assertEqual(set(miss_attic.leaf_ids), {"inst:sofa_0", "inst:table_0"})

        miss_floor2 = tree.prune_candidates("chair", floor_hints=("floor_2",))
        self.assertTrue(miss_floor2.fallback_triggered)
        self.assertEqual(miss_floor2.matched_branch_ids, ())


if __name__ == "__main__":
    unittest.main()
