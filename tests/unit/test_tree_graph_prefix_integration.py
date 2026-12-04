"""Public ledger/store to retrieval checks for retrospective evidence and geometry."""

from __future__ import annotations

import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping import (
    CausalMemoryLedger, DoorwayEdge, HybridSceneStore,
    ImmutableObservation, InstanceObservationLink, KeyframeSceneGraph,
    ReasoningPrior, StairEdge, TreeGraphRetriever,
)


def pose(x=0., yaw=0.):
    c, s = math.cos(yaw), math.sin(yaw)
    return np.array([[c, -s, 0., x], [s, c, 0., 0.], [0., 0., 1., 0.], [0., 0., 0., 1.]])


def record(ledger, oid, stamp, *, submap="s", **metadata):
    ledger.record_observation(ImmutableObservation(
        oid, stamp, oid, submap, feature_model_ver="camera",
        depth_16bit_png_ref=f"{oid}.png", metadata=metadata,
    ))


def link(ledger, oid, stamp, *, iid="cup", status="observed", version=1, x=1.,
         vector=None, learned=None):
    key = None
    if vector is not None:
        key, _ = ledger.attach_appearance_embedding(oid, oid, "camera", vector, produced_ns=stamp)
    ledger.attach_instance_observation(InstanceObservationLink(
        f"{oid}-{iid}", iid, oid, oid, stamp, stamp if learned is None else learned,
        (x, 0., 0.), (.2, .2, .2), "cup", 1., "camera", appearance_key=key,
        existence_status=status, instance_version=version, in_fov=True, occluded=False,
        within_range=True,
    ))


def synced(ledger, *, as_of_ns, pose_revision, **options):
    retriever = TreeGraphRetriever()
    retriever.sync_from_sources(ledger, as_of_ns=as_of_ns, pose_revision=pose_revision, **options)
    return retriever


def retrieve_ids(result):
    return [c.entity_id for c in result.candidates]


class LedgerPrefixTests(unittest.TestCase):
    def test_absent_unseen_swapped_and_new_version_prefix_equivalence(self):
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("s", 1, pose(), published_ns=1)
        for stamp, status, version, x in [
            (10, "observed", 1, 3), (20, "not_visible", 1, 30),
            (30, "observed_empty_at_old_pose", 1, 30), (40, "observed", 2, 7),
            (50, "identity_swapped", 2, 50), (60, "observed", 3, 11),
        ]:
            oid = f"o{stamp}"
            record(ledger, oid, stamp)
            link(ledger, oid, stamp, version=version, status=status, x=x, vector=[1, 0])
        # A late old-version positive cannot reopen the withdrawn identity.
        record(ledger, "late", 15)
        link(ledger, "late", 15, version=1, x=99., learned=55)
        full = synced(ledger, as_of_ns=100, pose_revision=1)
        for stamp, expected_x, source in [
            (10, 3., "o10"), (25, 3., "o10"), (35, None, None),
            (45, 7., "o40"), (55, None, None), (65, 11., "o60"),
        ]:
            with self.subTest(stamp=stamp):
                direct = synced(ledger, as_of_ns=stamp, pose_revision=1)
                query = dict(query_visual_vec=[1, 0], feature_model_ver="camera",
                             as_of_ns=stamp, pose_revision=1, emit_deltas=True)
                actual, reference = full.retrieve("cup", **query), direct.retrieve("cup", **query)
                self.assertEqual(actual.candidates, reference.candidates)
                self.assertEqual(retrieve_ids(actual), [] if source is None else ["inst:cup"])
                if source:
                    cand = actual.candidates[0]
                    self.assertEqual(cand.observation_id, source)
                    self.assertEqual(cand.world_xyz, (expected_x, 0., 0.))
                self.assertEqual([ev.observation_id for ev in actual.emitted_deltas],
                                 [source] if source else [])

    def test_room_prior_revision_and_published_event(self):
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("s", 1, pose(), published_ns=1)
        record(ledger, "view", 10, room_label="west", place_label="cup")
        ledger.record_reasoning_prior(ReasoningPrior(
            "hypothesis", 10, 30, "view", "s", "room_hypothesis", "kitchen", .8, map_revision=5,
        ))
        full = synced(ledger, as_of_ns=50, pose_revision=5)
        for stamp, rev in [(50, 1), (20, 5), (50, 5)]:
            with self.subTest(stamp=stamp, rev=rev):
                direct = synced(ledger, as_of_ns=stamp, pose_revision=rev)
                query = dict(region_hints=["kitchen"], as_of_ns=stamp,
                             pose_revision=rev, max_hops=0)
                got = full.retrieve("cup", **query)
                expect = direct.retrieve("cup", **query)
                self.assertEqual(got.candidates, expect.candidates)
                self.assertEqual(got.matched_branch_ids, expect.matched_branch_ids)
                self.assertEqual("room:kitchen" in got.matched_branch_ids, rev >= 5 and stamp >= 30)
        high = full.retrieve("cup", region_hints=["kitchen"], as_of_ns=50, pose_revision=5,
                             max_hops=0, emit_deltas=True)
        event, = high.emitted_deltas
        self.assertEqual((event.pose_revision, event.required_revision, event.learned_ns), (1, 5, 30))
        sub = full.delta_stream.subscribe(strict_contiguous=True)
        self.assertEqual(sub.poll(as_of_ns=50, pose_revision=1), [])
        self.assertEqual(sub.poll(as_of_ns=29, pose_revision=5), [])
        self.assertEqual(sub.poll(as_of_ns=30, pose_revision=5), [event])

    def test_matching_semantic_prior_can_supply_recall(self):
        ledger = CausalMemoryLedger()
        record(ledger, "view", 1)
        ledger.record_reasoning_prior(ReasoningPrior(
            "target", 1, 5, "view", "s", "semantic_intuition", "kettle", .8, map_revision=3))
        retriever = synced(ledger, as_of_ns=10, pose_revision=3)
        self.assertEqual(retriever.retrieve("kettle", pose_revision=2).candidates, ())
        self.assertEqual(retriever.retrieve("hammer", pose_revision=3).candidates, ())
        cand, = retriever.retrieve("kettle", pose_revision=3, max_hops=0).candidates
        self.assertEqual((cand.entity_id, cand.learned_ns, cand.required_revision), ("obs:view", 5, 3))

    def test_fusion_of_missing_modalities_and_topk_instance_dedup(self):
        ledger = CausalMemoryLedger()
        for i, (iid, vector) in enumerate([("A", [1, 0]), ("A", [1, 0]), ("B", [0.8, 0.6])], 1):
            oid = f"view{i}"
            record(ledger, oid, i)
            link(ledger, oid, i, iid=iid, vector=vector)
        retriever = synced(ledger, as_of_ns=10, pose_revision=0)
        def query(text, vec=None):
            return retriever.retrieve(text, query_visual_vec=vec, feature_model_ver="camera",
                                      top_k=2, as_of_ns=10, pose_revision=0, max_hops=0)
        self.assertEqual(query("").candidates, ())
        self.assertEqual(query("", [0., 0.]).candidates, ())
        lexical = query("cup")
        self.assertEqual(set(retrieve_ids(lexical)), {"inst:A", "inst:B"})
        for cand in lexical.candidates:
            self.assertIsNone(cand.world_xyz)
            self.assertAlmostEqual(cand.score, 1.)
        visual = query("", [1., 0.])
        self.assertEqual(retrieve_ids(visual), ["inst:A", "inst:B"])
        np.testing.assert_allclose([c.score for c in visual.candidates], [1., .8], atol=1e-6)
        mixed = query("cup", [1., 0.])
        self.assertEqual(retrieve_ids(mixed), ["inst:A", "inst:B"])
        self.assertGreater(mixed.candidates[1].score, .8)
        self.assertLess(mixed.candidates[1].score, 1.)

    def test_best_visual_view_and_geometry_anchor_are_reported_separately(self):
        ledger = CausalMemoryLedger()
        for stamp, vector in ((1, [1., 0.]), (2, [0., 1.])):
            oid = f"view{stamp}"
            record(ledger, oid, stamp)
            link(ledger, oid, stamp, vector=vector)
        retriever = synced(ledger, as_of_ns=2, pose_revision=0)
        result = retriever.retrieve("", query_visual_vec=[1., 0.], feature_model_ver="camera",
                                    emit_deltas=True, max_hops=0)
        for evidence in (result.candidates[0], result.emitted_deltas[0]):
            self.assertEqual(evidence.appearance_observation_id, "view1")
            self.assertEqual(evidence.observation_id, "view2")

    def test_nonrigid_revision_updates_graph_and_voxel_together(self):
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("s", 1, pose(), published_ns=1)
        record(ledger, "view", 10)
        link(ledger, "view", 10, x=1.)
        retriever = synced(ledger, as_of_ns=20, pose_revision=1)
        ledger.publish_submap_pose("s", 2, pose(), published_ns=40)
        retriever.sync_from_sources(ledger, as_of_ns=50, pose_revision=2,
                                    non_rigid_local_updates={"inst:cup": ("s", [21., 0., 0.], 45)})
        for stamp, rev, x in [(44, 2, 1.), (50, 1, 1.), (50, 2, 21.)]:
            with self.subTest(stamp=stamp, rev=rev):
                query = dict(as_of_ns=stamp, pose_revision=rev)
                at = retriever.retrieve("", query_world_xyz=[x, 0., 0.], max_hops=0, **query)
                self.assertEqual(retrieve_ids(at), ["inst:cup"])
                self.assertEqual(at.candidates[0].world_xyz, (x, 0., 0.))
                other = 22. - x
                away = retriever.retrieve("", query_world_xyz=[other, 0., 0.], max_hops=0, **query)
                self.assertEqual(away.candidates, ())

    def test_odometry_weight_uses_relative_translation_and_yaw(self):
        transform = pose(13, 1.2)
        # Include tilt in the global frame to exercise the full relative SE(3) contract.
        transform = transform @ np.array([[1, 0, 0, 0], [0, 0, -1, 0], [0, 1, 0, 0], [0, 0, 0, 1]])
        for absolute in (pose(), transform):
            ledger = CausalMemoryLedger()
            record(ledger, "a", 10)
            record(ledger, "b", 20)
            ledger.record_trajectory_step_from_poses(from_observation_id="a", to_observation_id="b",
                T_world_from=absolute, T_world_to=absolute @ pose(3., math.pi / 2))
            retriever = synced(ledger, as_of_ns=20, pose_revision=0)
            edge, = retriever.graph.get_edges()
            self.assertAlmostEqual(edge.weight, math.exp(-1.))
            self.assertAlmostEqual(edge.distance_m, 3.)


class HybridPrefixTests(unittest.TestCase):
    def test_point_cloud_plane_object_and_anchor_share_publication_and_input_revision(self):
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("s", 1, pose(), published_ns=1)
        ledger.publish_submap_pose("s", 4, pose(), published_ns=40)
        record(ledger, "a", 10)
        record(ledger, "b", 30)
        x, y = np.meshgrid(np.linspace(.1, 1.9, 22), np.linspace(.1, 1.9, 22))
        ground = np.column_stack([x.ravel(), y.ravel(), np.zeros(x.size)])
        y, z = np.meshgrid(np.linspace(.5, 1.2, 11), np.linspace(.2, .9, 11))
        panel = np.column_stack([np.ones(y.size), y.ravel(), z.ravel()])
        points = np.vstack([ground, panel])
        normals = np.vstack([np.tile([0, 0, 1], (len(ground), 1)),
                             np.tile([1, 0, 0], (len(panel), 1))])
        store = HybridSceneStore.build_from_point_observations(
            points_world=points, normals_world=normals, submap_ids=["s"] * len(points),
            observation_ids=["a" if i % 3 else "b" for i in range(len(points))],
            obs_poses_world={"a": pose(), "b": pose()}, pose_revision=1, published_ns=70,
        )
        store.reproject_poses({"b": pose()}, pose_revision=4)
        self.assertEqual(store.resolved_revisions, {"a": 1, "b": 4})
        plane, = store.planar_patches
        obj, = store.objects
        self.assertEqual(set(plane.source_observation_ids), {"a", "b"})
        self.assertEqual(set(obj.observation_ids), {"a", "b"})
        self.assertEqual((plane.anchor_observation_id, obj.anchor_observation_id), ("a", "a"))
        geometries = {f"geom:{obj.object_id}", f"geom:{plane.plane_id}"}
        with tempfile.TemporaryDirectory() as folder:
            store.save(folder)
            restored = HybridSceneStore.load(folder)
        self.assertEqual(restored.published_ns, 70)
        options = dict(hybrid_store=restored)
        full = synced(ledger, as_of_ns=100, pose_revision=4, **options)
        for stamp, rev, visible in [(15, 4, False), (35, 4, False), (60, 4, False),
                                     (75, 1, False), (75, 4, True)]:
            with self.subTest(stamp=stamp, rev=rev):
                direct = synced(ledger, as_of_ns=stamp, pose_revision=rev, **options)
                prefix = dict(as_of_ns=stamp, pose_revision=rev)
                for r in (direct, full):
                    near = r.voxel_index.query_radius([1, 1, .4], radius_m=3., **prefix)
                    self.assertEqual({row[0] for row in near}, geometries if visible else set())
                    got = r.retrieve(obj.geometric_category, max_hops=0, **prefix)
                    self.assertEqual(retrieve_ids(got), [f"geom:{obj.object_id}"] if visible else [])
                    anchors = [e for e in r.graph.outgoing_edges("obs:a", **prefix)
                               if e.metadata.get("relation") == "anchored_to"]
                    self.assertEqual([e.dst_id for e in anchors], [f"geom:{obj.object_id}"] if visible else [])
                    if visible:
                        self.assertEqual((got.candidates[0].learned_ns, got.candidates[0].required_revision),
                                         (70, 4))

    def test_ledger_build_publication_uses_same_clock_and_legacy_manifest_loads(self):
        ledger = CausalMemoryLedger()
        ledger.record_observation(ImmutableObservation("a", 9, "a", "s"))
        for options, expected in [({}, None), ({"as_of_ns": 10}, 10),
                                  ({"as_of_ns": 10, "published_ns": 25}, 25)]:
            with self.subTest(options=options):
                self.assertEqual(HybridSceneStore.build_from_causal_ledger(ledger, **options).published_ns,
                                 expected)
        with tempfile.TemporaryDirectory() as folder:
            HybridSceneStore(published_ns=12).save(folder)
            manifest = Path(folder) / "hybrid_store.json"
            data = json.loads(manifest.read_text())
            del data["published_ns"]
            manifest.write_text(json.dumps(data))
            self.assertIsNone(HybridSceneStore.load(folder).published_ns)

    def test_production_door_and_stair_endpoints_recall_from_each_side(self):
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("s", 1, pose(), published_ns=1)
        record(ledger, "threshold", 10, floor_id="down", room_id="west")
        record(ledger, "landing", 20, floor_id="up", room_id="hall")
        link(ledger, "threshold", 10)
        poses = {"threshold": pose(), "landing": pose(3.)}
        scene = KeyframeSceneGraph(keyframe_poses=poses)
        scene.doorways.append(DoorwayEdge("west", "east", [0., 0., 0.], 1., ["threshold"]))
        scene.stairs.append(StairEdge("flight", "down", "up", ["threshold", "landing"],
                                      [0., 0., 0.], [3., 0., 0.]))
        store = HybridSceneStore(anchor_poses_world=poses, pose_revision=1,
                                 anchor_submaps=dict.fromkeys(poses, "s"))
        self.assertEqual(store.attach_scene_graph_skeleton(scene), 2)
        retriever = synced(ledger, as_of_ns=40, pose_revision=1,
                           hybrid_store=store, hybrid_published_ns=30)
        edges = {e.metadata.get("relation"): (e.src_id, e.dst_id)
                 for e in retriever.graph.get_edges() if e.edge_id.startswith("topo_skel:")}
        self.assertEqual(set(edges["doorway_pass"]), {"room:down:west", "room:down:east"})
        self.assertEqual(edges["stair_link"], ("floor:down", "floor:up"))
        for branch, hint in [("room:down:east", {"region_hints": ["east"]}),
                             ("room:down:west", {"region_hints": ["west"]}),
                             ("floor:down", {"floor_hints": ["down"]}),
                             ("floor:up", {"floor_hints": ["up"]})]:
            with self.subTest(branch=branch):
                result = retriever.retrieve("cup", as_of_ns=40, pose_revision=1, max_hops=0, **hint)
                self.assertIn(branch, result.matched_branch_ids)
                self.assertIn("inst:cup", retrieve_ids(result))
        early = retriever.retrieve("cup", as_of_ns=29, pose_revision=1, max_hops=0,
                                   region_hints=["east"])
        self.assertNotIn("room:down:east", early.matched_branch_ids)
