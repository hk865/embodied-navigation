"""Causal tree memberships, temporal edge histories and diffusion invariants."""

from __future__ import annotations

import unittest

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping.tree_graph_retrieval import (
    EDGE_APPEARANCE_CROSS_VIEW, EDGE_ODOMETRY_TEMPORAL, EDGE_TOPO_ADJACENCY,
    GraphEdge, GraphNode, HierarchicalMemoryTree, SpatioTemporalMemoryGraph,
)


class TreePrefixTests(unittest.TestCase):
    def test_soft_parent_support_obeys_time_revision_source_and_retraction(self):
        tree = HierarchicalMemoryTree()
        for room in ("west", "east"):
            tree.add_node(node_id=room, level="room", label=room, created_ns=1)
            tree.add_node(node_id=room + " lamp", level="leaf", label="lamp",
                          created_ns=2, parent_ids=(room,))
        tree.add_node(node_id="door", level="leaf", label="door", parent_ids=("west",),
                      created_ns=5)
        tree.add_node(node_id="door", level="leaf", label="door", parent_ids=("east",),
                      created_ns=30, required_revision=4, source_id="doorway")
        tree.link_parent(child_id="door", parent_id="east", created_ns=40,
                         required_revision=5, weight=0.5, source_id="prior")
        tree.mark_link_stale(child_id="door", parent_id="east", stale_since_ns=50,
                             required_revision=6, source_id="doorway")

        def east(t, r):
            return tree.prune_candidates("", region_hints=("east",), as_of_ns=t, pose_revision=r)

        self.assertNotIn("door", east(29, 9).leaf_ids)
        self.assertNotIn("door", east(100, 3).leaf_ids)
        self.assertEqual(east(35, 4).leaf_membership["door"], 0.5)
        self.assertEqual(east(35, 4).leaf_evidence["door"], (30, 4))
        self.assertEqual(east(60, 5).leaf_membership["door"], 0.5)
        self.assertAlmostEqual(east(60, 6).leaf_membership["door"], 1 / 3)
        self.assertEqual(east(60, 6).leaf_evidence["door"], (50, 6))

    def test_withdrawal_preserves_other_sources_and_fallback_evidence(self):
        tree = HierarchicalMemoryTree()
        tree.add_node(node_id="k", level="room", label="kitchen", created_ns=5,
                      required_revision=1, source_id="inference")
        tree.add_node(node_id="mug", level="leaf", label="mug", created_ns=6)
        tree.link_parent(child_id="mug", parent_id="k", created_ns=8, source_id="inference")
        tree.mark_source_stale("inference", stale_since_ns=12, required_revision=4)
        self.assertFalse(tree.prune_candidates("kitchen", pose_revision=3).fallback_triggered)
        result = tree.prune_candidates("kitchen", pose_revision=4)
        self.assertTrue(result.fallback_triggered)
        self.assertEqual(result.leaf_evidence["mug"], (12, 4))
        tree.add_node(node_id="k", level="room", label="kitchen", created_ns=9,
                      source_id="survey")
        tree.link_parent(child_id="mug", parent_id="k", source_id="survey", created_ns=10)
        self.assertFalse(tree.prune_candidates("kitchen", pose_revision=4).fallback_triggered)

    def test_unrelated_withdrawals_do_not_date_global_fallback(self):
        tree = HierarchicalMemoryTree()
        for room, ts in (("kitchen", 20), ("office", 80)):
            tree.add_node(node_id=room, level="room", label=room, created_ns=1)
            tree.add_node(node_id=room + "_lamp", level="leaf", label="lamp", created_ns=3)
            tree.link_parent(child_id=room + "_lamp", parent_id=room, created_ns=5)
            tree.mark_link_stale(child_id=room + "_lamp", parent_id=room,
                                 stale_since_ns=ts, required_revision=ts)
        self.assertEqual(tree.prune_candidates("sofa").leaf_evidence["office_lamp"], (3, 0))
        self.assertEqual(tree.prune_candidates("kitchen").leaf_evidence["office_lamp"], (20, 20))

    def test_late_description_and_leaf_do_not_leak(self):
        tree = HierarchicalMemoryTree()
        tree.add_node(node_id="r", level="room", label="room", created_ns=1)
        tree.add_node(node_id="r", level="room", label="room", description="studio",
                      created_ns=20, required_revision=4)
        tree.add_node(node_id="l", level="leaf", label="lamp", parent_ids=("r",),
                      created_ns=5, required_revision=2)
        self.assertFalse(tree.all_leaves(pose_revision=1))
        for time, revision in ((19, 5), (30, 3)):
            self.assertTrue(tree.prune_candidates("studio", as_of_ns=time,
                                                  pose_revision=revision).fallback_triggered)
        self.assertEqual(tree.prune_candidates("studio").leaf_evidence["l"], (20, 4))


class GraphPrefixTests(unittest.TestCase):
    def setUp(self):
        self.graph = SpatioTemporalMemoryGraph()
        for nid in "abcd":
            self.graph.upsert_node(GraphNode(nid, "instance", nid, "s", created_ns=2,
                                            p_submap=np.zeros(3)))

    def edge(self, eid, src, dst, weight=1.0, time=5, rev=1, **options):
        self.graph.add_edge(GraphEdge(eid, src, dst, EDGE_ODOMETRY_TEMPORAL, weight,
                                      learned_ns=time, pose_revision=rev), **options)

    def test_weights_future_seeds_and_stable_ties(self):
        self.edge("ab", "a", "b", time=10, rev=3)
        self.edge("ac", "a", "c", time=7)
        self.edge("bd", "b", "d")
        self.edge("cd", "c", "d")
        hit = self.graph.diffuse({"a": 1.0})["d"]
        self.assertEqual((hit.path, hit.evidence_ns, hit.required_revision),
                         (("a", "c", "d"), 7, 1))
        for opts in ({"seed_evidence_ns": {"a": 10}, "as_of_ns": 8},
                     {"seed_required_revision": {"a": 5}, "max_pose_revision": 2}):
            self.assertEqual(self.graph.diffuse({"a": 1.}, **opts), {})
        self.edge("zero", "a", "d", 0.)
        self.assertNotIn("d", self.graph.diffuse({"a": 1.}, max_hops=1, min_edge_weight=-1))
        for w in (-1, np.inf, np.nan, 1.1):
            with self.assertRaises(ValueError):
                self.edge("bad", "a", "d", w)
        with self.assertRaises(ValueError):
            self.graph.diffuse({"a": 1.}, hop_decay=1.1)

    def test_edge_redirection_replay_and_direction_history(self):
        self.edge("e", "a", "b", time=10)
        self.edge("e", "a", "b", time=15)
        hit = self.graph.diffuse({"b": 1.}, as_of_ns=16)["a"]
        self.assertEqual(hit.evidence_ns, 10)
        self.edge("e", "a", "c", time=20, rev=4, bidirectional=False)
        self.graph.mark_edge_stale("e", stale_since_ns=30, required_revision=5)
        self.assertIn("a", self.graph.diffuse({"b": 1.}, as_of_ns=35, max_pose_revision=3))
        self.assertNotIn("a", self.graph.diffuse({"b": 1.}, as_of_ns=25, max_pose_revision=4))
        self.assertIn("c", self.graph.diffuse({"a": 1.}, as_of_ns=35, max_pose_revision=4))
        self.assertNotIn("c", self.graph.diffuse({"a": 1.}, as_of_ns=35, max_pose_revision=5))
        self.assertEqual(self.graph.edge_redirect_count, 1)
        self.graph.remove_edge("e")
        self.assertFalse(list(self.graph.outgoing_edges("b", as_of_ns=12)))

    def test_ppr_mass_and_relation_balancing(self):
        for eid, dst in (("ab", "b"), ("duplicate", "b"), ("ac", "c")):
            self.edge(eid, "a", dst, bidirectional=False)
        self.graph.add_edge(GraphEdge("ad", "a", "d", EDGE_APPEARANCE_CROSS_VIEW, 0.5,
                                      learned_ns=9, pose_revision=3), bidirectional=False)
        for hops in (0, 1, 2, 5):
            hits = self.graph.diffuse({"a": 1}, diffusion_mode="ppr", hop_decay=0.8,
                                      max_hops=hops)
            self.assertAlmostEqual(sum(h.score for h in hits.values()), 1.)
            if hops == 1:
                self.assertAlmostEqual(hits["b"].score, 0.2)
                self.assertAlmostEqual(hits["d"].score, 0.4)
                self.assertEqual(hits["b"].required_revision, 3)

    def test_ppr_dangling_row_depends_on_withdrawal(self):
        self.edge("ab", "a", "b", bidirectional=False)
        self.graph.mark_edge_stale("ab", stale_since_ns=20, required_revision=7)
        hits = self.graph.diffuse({"a": 1}, diffusion_mode="ppr", max_hops=1)
        self.assertEqual((hits["a"].score, hits["a"].evidence_ns, hits["a"].required_revision),
                         (1.0, 20, 7))

    def test_nonrigid_and_rigid_evidence_is_historical(self):
        identity = np.eye(4)
        self.graph.set_submap_pose("s", identity, pose_revision=1, published_ns=3)
        self.graph.add_edge(GraphEdge("topo", "a", "b", EDGE_TOPO_ADJACENCY, .9,
                                      distance_gated=True))
        self.graph.update_local_anchor("b", (20, 0, 0), learned_ns=10, required_revision=4)
        self.assertIn("b", self.graph.diffuse({"a": 1}, as_of_ns=9))
        self.assertNotIn("b", self.graph.diffuse({"a": 1}, as_of_ns=11))
        with self.assertRaisesRegex(ValueError, "published_ns"):
            self.graph.on_loop_closure({"s": (5, identity)}, pose_revision=5)
        self.graph.on_loop_closure({"s": (5, identity, 23)}, pose_revision=5)
        self.graph.on_loop_closure({"s": (5, identity)}, pose_revision=5)
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            self.graph.on_loop_closure({"s": (5, 2 * identity)}, pose_revision=5)
        self.assertEqual(self.graph.resolve_submap_pose_with_meta("s", as_of_ns=22)[1], 1)

    def test_ordinary_graph_redirect_and_tree_stale_keep_time_first_order(self):
        # 普通图边由早期高修订双向重定向为晚期低修订单向边时，查询与最新缓存仍按时间优先选新版并失效旧反向边
        self.edge("e", "a", "b", time=10, rev=1, bidirectional=True)
        self.edge("e", "a", "c", time=20, rev=0, bidirectional=False)
        e_cur = self.graph._edge_at("e", 20, 1)
        self.assertIsNotNone(e_cur)
        assert e_cur is not None
        self.assertEqual(e_cur.dst_id, "c")
        self.assertEqual(self.graph._edges["e"].dst_id, "c")
        self.assertIsNone(self.graph._edge_at("e::rev", 20, 1))
        self.assertNotIn("e::rev", self.graph._edges)

        # 普通树链接在 (10,1) 建立后以默认 required_revision=0 在 t=20 标旧，查 (20,1) 必须撤销正支持
        tree = HierarchicalMemoryTree()
        tree.add_node(node_id="r", level="room", label="kitchen", created_ns=1)
        tree.add_node(node_id="l", level="leaf", label="mug", created_ns=2)
        tree.link_parent(child_id="l", parent_id="r", created_ns=10, required_revision=1, source_id="s")
        tree.mark_link_stale(child_id="l", parent_id="r", stale_since_ns=20, source_id="s")
        self.assertFalse(tree.prune_candidates("mug", region_hints=("kitchen",), as_of_ns=15, pose_revision=1).fallback_triggered)
        self.assertTrue(tree.prune_candidates("mug", region_hints=("kitchen",), as_of_ns=20, pose_revision=1).fallback_triggered)


class SkeletonSourceTests(unittest.TestCase):
    def test_door_and_stair_keep_contributors_on_disk(self):
        from tempfile import TemporaryDirectory
        from embodied_navigation.localization_mapping.semantic_mapping import (
            DoorwayEdge, HybridSceneStore, KeyframeSceneGraph, StairEdge,
        )

        poses = {name: np.eye(4) for name in ("a", "b", "c", "unrelated")}
        store = HybridSceneStore(anchor_poses_world=poses, anchor_submaps=dict.fromkeys(poses, "s"))
        scene = KeyframeSceneGraph()
        scene.doorways.append(DoorwayEdge("left", "right", [0., 0., 0.], 0.8, ["a", "b"]))
        scene.stairs.append(StairEdge("stairs", "lower", "upper", ["a", "b", "c"],
                                      [0., 0., 0.], [0., 0., 3.]))
        store.attach_scene_graph_skeleton(scene)
        with TemporaryDirectory() as folder:
            store.save(folder)
            restored = HybridSceneStore.load(folder)
        self.assertEqual({e.relation: e.source_observation_ids for e in restored.skeleton_edges},
                         {"doorway_pass": ("a", "b"), "stair_link": ("a", "b", "c")})
