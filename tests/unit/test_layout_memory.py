"""检验布局关系连接在两种召回的截断前生效，以及旧功能区的多房映射。"""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping import (
    CausalMemoryLedger, GlobalRegionMemory, HierarchicalMemoryStore, ImmutableObservation,
    InstanceObservationLink, KeyframeSceneGraph, TreeGraphRetriever,
)
from embodied_navigation.localization_mapping.semantic_mapping.layout.models import (
    Doorway, Floor, Room, SnapshotKey, SpatialRelation,
)
from embodied_navigation.localization_mapping.semantic_mapping.layout.view import Layout25DView


class LayoutMemoryTests(unittest.TestCase):
    def setUp(self):
        self.key = SnapshotKey("fixture", "run", 0, 9, 70, 1, "sensor")
        self.rooms = tuple(Room(rid, "floor", ((x, 0), (x+1, 0), (x+1, 1), (x, 1)),
                                anchor_ids=(rid+"-anchor",))
                           for rid, x in (("R3", 0), ("R8", 1)))
        edges = (SpatialRelation("b", "on_top_of", "bed", ("depth",), 20, None, 1),
                 SpatialRelation("a", "on_top_of", "bed", ("depth",), 20, None, 1, certainty="uncertain"))
        self.view = Layout25DView(self.key, "map", (Floor("floor", 0.),), rooms=self.rooms, relations=edges)
        self.subjects = self.view.relation_subject_ids("on_top_of", "bed")
        self.assertEqual(self.subjects, ("b",))

    def test_legacy_join_before_top_one(self):
        graph = KeyframeSceneGraph()
        graph.add_keyframe("k", np.eye(4), clearance_m=1.5)
        memory = HierarchicalMemoryStore(graph)
        for i, oid in enumerate(("a", "b")):
            memory.add_object(oid, "lamp", "k", [i * 2., 0., 0.])
        self.assertEqual(memory.coarse_to_fine_search("lamp", top_k_objects=1)["top_objects"][0]["object_id"], "a")
        ranked = memory.coarse_to_fine_search("lamp", top_k_objects=1, relation_subject_ids=self.subjects)
        self.assertEqual(ranked["top_objects"][0]["object_id"], "b")

    def test_tree_join_before_top_one(self):
        ledger = CausalMemoryLedger()
        ledger.publish_submap_pose("sub", 1, np.eye(4), published_ns=2)
        for i, entity in enumerate(("a", "b")):
            stamp = 20 + i
            ledger.record_observation(ImmutableObservation(entity, stamp, entity, "sub"))
            ledger.attach_instance_observation(InstanceObservationLink(
                entity, entity, entity, entity, stamp, stamp, (i*2., 0., .2), (.2, .2, .2),
                "lamp", .9, "camera",
            ))
        retriever = TreeGraphRetriever()
        retriever.sync_from_sources(ledger, as_of_ns=70, pose_revision=1)
        for entity in ("a", "b"):
            ranked = retriever.retrieve("lamp", relation_subject_ids=("inst:"+entity,),
                                        as_of_ns=70, pose_revision=1, top_k=1)
            self.assertEqual([r.entity_id for r in ranked.candidates], ["inst:"+entity])

    def test_legacy_region_and_double_door_edges(self):
        region = GlobalRegionMemory(HierarchicalMemoryStore(KeyframeSceneGraph()), None)
        region.regions["R1"] = SimpleNamespace(keyframe_ids=("R3-anchor", "R8-anchor"))
        self.assertEqual(region.room_ids_for_region("R1", self.view), ("R3", "R8"))
        doors = tuple(Doorway("D"+str(i), "floor", (1., i/5), (1.,0.), .8, "R3",
                              "R8" if i < 3 else None) for i in (1,2,3))
        graph = KeyframeSceneGraph()
        result = graph.query(room_id="R8", layout=replace(self.view, doors=doors))
        self.assertEqual([d["doorway_id"] for d in result["layout_doorways"]], ["D1", "D2"])
        self.assertEqual(result["layout_slice"]["end_offset"], self.key.end_offset)
