"""Prefix, model-space and geometry contracts for the retrieval indexes."""

from __future__ import annotations

import math
import unittest

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping import (
    AppearanceMatrixIndex, CausalMemoryLedger, ImmutableObservation,
    InstanceObservationLink, SubmapLocalVoxelIndex,
)
from embodied_navigation.localization_mapping.semantic_mapping.tree_graph_retrieval._common import (
    _label_match_score,
)


class AppearancePrefixTests(unittest.TestCase):
    def add(self, index, key, time, vector, model="encoder"):
        index.add_entry(appearance_key=key, observation_id=key, frame_id=key,
                        produced_ns=time, vector=vector, feature_model_ver=model)

    def test_space_isolation_and_safe_norm(self):
        index = AppearanceMatrixIndex()
        self.add(index, "a", 1, [1e308, 1e308])
        self.add(index, "b", 2, [0., 1.], "second")
        self.add(index, "c", 3, [0., 1., 0.], "second")
        self.assertAlmostEqual(index.search([1e308, 1e308], as_of_ns=1)[0][1], 1., places=6)
        with self.assertRaisesRegex(ValueError, "feature_model_ver"):
            index.search([1., 1.])
        matches = index.search([1., 1.], feature_model_ver="second")
        self.assertEqual([entry.appearance_key for entry, _ in matches], ["b"])
        self.assertEqual(index.search([0., 0.]), [])
        self.assertEqual(index.update_neighbors(min_similarity=0, max_neighbors=4), ({}, set()))
        self.assertEqual(index.similarity_product_count, 0)
        self.assertEqual(index.matrix_row_count, 3)
        self.assertEqual(index.matrix_build_count, 3)
        self.assertEqual(_label_match_score(None, "desk"), 0)
        self.assertEqual(_label_match_score("desk", "desk"), 1)

    def test_zero_rows_and_nonpositive_cosine(self):
        index = AppearanceMatrixIndex()
        self.add(index, "missing", 0, [0., 0.])
        self.add(index, "orthogonal", 1, [0., 3.])
        self.add(index, "opposite", 2, [-3., 0.])
        self.assertEqual([(e.appearance_key, s) for e, s in index.search([1., 0.])],
                         [("orthogonal", 0.), ("opposite", -1.)])

    def test_closure_clears_old_embedding_without_rebinding_after_reopen(self):
        ledger = CausalMemoryLedger()
        for i in (1, 2, 3):
            oid = str(i)
            ledger.record_observation(ImmutableObservation(oid, i, oid, "s"))
            ledger.attach_appearance_embedding(oid, oid, "model", [1, 0], produced_ns=i)
        for i, status in ((1, "observed"), (2, "identity_swapped"), (3, "observed")):
            oid = str(i)
            ledger.attach_instance_observation(InstanceObservationLink(
                oid, "item", oid, oid, i, 10*i, (0, 0, 0), (1, 1, 1), "item", 1.,
                "model", appearance_key=oid, existence_status=status))
        idx = AppearanceMatrixIndex()
        idx.sync_from_ledger(ledger)
        before = idx._entries["1"]
        self.assertEqual(idx.entity_binding_at(before, 10), ("inst:item", 10))
        self.assertEqual(idx.entity_binding_at(before, 30), ("", 20))
        self.assertEqual(idx.entity_id_at(idx._entries["2"], 30), "")
        self.assertEqual(idx.entity_id_at(idx._entries["3"], 30), "inst:item")

    def test_late_arrival_replaces_previous_neighbor(self):
        idx = AppearanceMatrixIndex()
        self.add(idx, "early", 10, [.8, .6])
        self.add(idx, "late", 30, [1., 0.])
        idx.update_neighbors(min_similarity=.5, max_neighbors=1)
        self.add(idx, "middle", 20, [1., 0.])
        changed, removed = idx.update_neighbors(min_similarity=.5, max_neighbors=1)
        self.assertEqual(set(changed), {("early", "middle"), ("middle", "late")})
        self.assertEqual(removed, {("early", "late")})
        self.assertEqual(idx.similarity_product_count, 3)
        self.assertEqual(idx.update_neighbors(min_similarity=.5, max_neighbors=1), ({}, set()))
        self.assertEqual(idx.similarity_product_count, 3)
        self.assertEqual(idx.update_neighbors(min_similarity=.5, max_neighbors=0),
                         ({}, set(changed)))
        self.assertEqual(idx.similarity_product_count, 3)

    def test_multi_block_graph_matches_one_pass_after_late_arrivals(self):
        rng = np.random.default_rng(4)
        features = rng.normal(size=(269, 8))
        idx = AppearanceMatrixIndex()
        edges = {}
        for batch in (range(0, 269, 2), range(1, 269, 2)):
            for i in batch:
                self.add(idx, str(i), i, features[i])
            changed, removed = idx.update_neighbors(min_similarity=.35, max_neighbors=3)
            for pair in removed:
                del edges[pair]
            edges.update(changed)
        normalized = features / np.linalg.norm(features, axis=1, keepdims=True)
        reference = set()
        for i, row in enumerate(normalized):
            scores = normalized[:i] @ row
            best = sorted(((-float(v), str(j)) for j, v in enumerate(scores) if v >= .35))[:3]
            reference.update((key, str(i)) for _, key in best)
        self.assertEqual(set(edges), reference)
        self.assertEqual(idx.matrix_build_count, 2)
        self.assertEqual(idx.similarity_product_count, 269 * 268 // 2)

    def test_neighbor_rebuild_counter_tracks_previously_processed_rows(self):
        idx = AppearanceMatrixIndex()
        for oid in ("a", "b"):
            idx.add_entry(appearance_key=oid, observation_id=oid, frame_id=oid,
                          feature_model_ver="camera", produced_ns=1, vector=[1, 0])
        idx.update_neighbors(min_similarity=.5, max_neighbors=1)
        self.assertEqual(idx.recompute_count, 0)
        idx.update_neighbors(min_similarity=.9, max_neighbors=1)
        self.assertEqual(idx.recompute_count, 2)
        idx.update_neighbors(min_similarity=.9, max_neighbors=1)
        self.assertEqual(idx.recompute_count, 2)

    def test_same_time_mixed_instances_and_unbound_crop(self):
        ledger = CausalMemoryLedger()
        ledger.record_observation(ImmutableObservation("o", 1, "f", "s"))
        for crop in ("", "unknown", "explicit"):
            ledger.attach_appearance_embedding("o", "f", "model", [1, 0], produced_ns=2, crop_id=crop)
        for eid, ts, status, key in (("ignored", 3, "not_visible", "o::unknown"),
                                      ("a", 5, "observed", "o::explicit"),
                                      ("b", 5, "observed", None)):
            ledger.attach_instance_observation(InstanceObservationLink(
                eid, eid, "o", "f", 1, ts, (0, 0, 0), (1, 1, 1), "item", 1.,
                "model", appearance_key=key, existence_status=status))
        idx = AppearanceMatrixIndex()
        idx.sync_from_ledger(ledger)
        idx.sync_from_ledger(ledger, as_of_ns=3)
        at = lambda key, ts: idx.entity_id_at(idx._entries[key], ts)
        self.assertEqual(at("o", 5), "")
        self.assertEqual(at("o::unknown", 5), "")
        self.assertEqual(at("o::explicit", 4), "")
        self.assertEqual(at("o::explicit", 5), "inst:a")
        self.assertEqual(idx.matrix_row_count, 3)
        self.assertTrue(all(not view.binding_history for view, _ in idx.search([1, 0], as_of_ns=3)))


class VoxelGeometryTests(unittest.TestCase):
    def test_rotated_obb_and_submap_bounds(self):
        idx = SubmapLocalVoxelIndex(voxel_size_m=.2)
        angle = math.pi / 4
        rotation = np.array([[math.cos(angle), -math.sin(angle), 0],
                             [math.sin(angle), math.cos(angle), 0], [0, 0, 1]])
        for sid, x in (("near", 0), ("far", 5000)):
            pose = np.eye(4)
            pose[0, 3] = x
            idx.set_submap_pose(sid, pose, pose_revision=1, published_ns=1)
            idx.upsert_entity(entity_id=sid, submap_id=sid, p_submap=(0, 0, 0),
                              extent_xyz=(200, 2, 2), rotation_submap_obb=rotation,
                              learned_ns=2, pose_revision=1)
        corner = rotation @ np.array([100, 1, 1])
        self.assertEqual(idx.query_radius(corner, 1e-5)[0][0], "near")
        self.assertEqual(idx.last_submaps_visited, 1)
        self.assertLessEqual(idx.last_buckets_visited, 8)
        outside = rotation @ np.array([1, 1.3, 0])
        self.assertEqual(idx.query_radius(outside, .29), [])
        self.assertAlmostEqual(idx.query_radius(outside, .31)[0][1], .3)
        self.assertEqual(idx.query_radius(corner, .1, as_of_ns=1), [])

    def test_direct_distance_beyond_recall_radius_uses_pose_prefix(self):
        idx = SubmapLocalVoxelIndex()
        shifted = np.eye(4)
        shifted[0, 3] = 8
        idx.set_submap_pose("s", np.eye(4), pose_revision=1, published_ns=10)
        idx.on_loop_closure({"s": (2, shifted, 20)})
        idx.upsert_entity(entity_id="object", submap_id="s", p_submap=(0, 0, 0),
                          extent_xyz=(2, 4, 6), learned_ns=5)
        query = [10, 0, 0]
        self.assertIsNone(idx.distance_to_entity("object", query, as_of_ns=9))
        self.assertEqual(idx.query_radius(query, 4.5, as_of_ns=11), [])
        self.assertEqual(idx.distance_to_entity("object", query, as_of_ns=11), 9)
        self.assertEqual(idx.distance_to_entity("object", query, pose_revision=1), 9)
        self.assertEqual(idx.distance_to_entity("object", query), idx.query_radius(query, 4.5)[0][1])

    def test_direct_radius_and_world_position_follow_existence_prefix(self):
        idx = SubmapLocalVoxelIndex()
        idx.set_submap_pose("map", np.eye(4), pose_revision=1, published_ns=0)
        idx.upsert_entity(entity_id="thing", submap_id="map", p_submap=[0, 0, 0], learned_ns=1)
        idx.set_entity_active("thing", learned_ns=20, active=True)
        idx.set_entity_active("thing", learned_ns=10, active=False)
        self.assertEqual(idx.query_radius([0, 0, 0], 0, as_of_ns=10), [])
        self.assertIsNone(idx.resolve_world_xyz("thing", as_of_ns=19))
        self.assertEqual(idx.query_radius([0, 0, 0], 0, as_of_ns=9)[0][0], "thing")
        self.assertEqual(idx.query_radius([0, 0, 0], 0, as_of_ns=20)[0][0], "thing")

    def test_unpublished_revision_and_partial_batch_rejected(self):
        idx = SubmapLocalVoxelIndex()
        pose = np.eye(4)
        idx.set_submap_pose("s", pose, pose_revision=1, published_ns=10)
        idx.on_loop_closure({"s": (1, pose)})
        with self.assertRaisesRegex(ValueError, "published_ns"):
            idx.on_loop_closure({"s": (2, pose, 20), "t": (3, pose)})
        self.assertNotIn(2, idx._submap_pose_history["s"])
        with self.assertRaisesRegex(ValueError, "Conflicting"):
            idx.on_loop_closure({"s": (1, pose, 11)})
