"""固定切片对照全量重建，覆盖撤销、迟到发布与三态体素。"""

from dataclasses import FrozenInstanceError, asdict
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.planning.map_view import PlannerMapView, SnapshotKey, planning_effect, snapshot_from_dict
from embodied_navigation.planning.support_layers import RobotProfile


class PlannerMapViewTests(unittest.TestCase):
    def setUp(self):
        self.view = PlannerMapView(RobotProfile(radius_m=.04, height_m=.3), truncation_m=.6)

    def scene(self, revision, delta, state="verified", other=True):
        key = dict(map_id="m", session_id="s", epoch=1, end_offset=revision+1, as_of_ns=revision+10,
                   pose_revision=revision, config_digest="c")
        anchor = np.eye(4)
        anchor[0, 3] = delta
        z = 0.
        floor = [(-.5,-.5,z), (2.,-.5,z), (2.,.5,z), (-.5,.5,z)]
        wall = [(0.,-.3,0.), (0.,.3,0.), (0.,.3,.4), (0.,-.3,.4)]
        ground = dict(surface_id="g", anchor_id="fixed", role="floor", state="verified", local_polygon=floor,
                      holes=[], offset_W=0., normal_W=[0,0,1], support_bounds_W=[floor[0], floor[2]])
        door = dict(surface_id="door", anchor_id="door", role="wall", state=state, local_polygon=wall,
                    holes=[], offset_W=-delta, normal_W=[1,0,0], support_bounds_W=[[delta,-.3,0],[delta,.3,.4]])
        rows = [dict(cell=[i,j,k], occupancy="free", state=None)
                for i in range(-5,21) for j in range(-5,6) for k in range(1,4)]
        return snapshot_from_dict(dict(
            key=key, frame_id="W", clock_id="sensor", grid_origin_W=[0,0,0], voxel_m=.1,
            anchors={"fixed": np.eye(4).tolist(), "door":anchor.tolist()},
            surfaces=[ground]+([door] if other else []), voxels=rows, objects=[], rays=[],
            dynamic_tracks=[], coverage={}, changed_bounds_W=[]))

    def test_move_and_remove_matches_clean_rebuild(self):
        first = self.view.update(self.scene(0, 0.))
        moved_input = self.scene(1, .3)
        moved = self.view.update(moved_input)
        rebuilt = PlannerMapView(self.view.profile, truncation_m=.6).update(moved_input)
        self.assertEqual(moved.nodes, rebuilt.nodes)
        self.assertEqual(moved.voxels.labels, rebuilt.voxels.labels)
        self.assertEqual(first.voxels.label((0,0,1)), "occupied")
        self.assertEqual(moved.voxels.label((0,0,1)), "free")
        self.assertEqual(moved.voxels.label((3,0,1)), "occupied")
        self.assertGreater(moved.nodes[(0,0,"g")].signed_distance_m, 0)
        self.assertLess(moved.nodes[(3,0,"g")].signed_distance_m, 0)
        for rev, state, present in ((2,"evicted",True), (3,"verified",True), (4,"verified",False)):
            snap = self.scene(rev, .3, state, present)
            increment = self.view.update(snap)
            reference = PlannerMapView(self.view.profile, truncation_m=.6).update(snap)
            self.assertEqual(increment.nodes, reference.nodes)
        self.assertAlmostEqual(increment.nodes[(3,0,"g")].signed_distance_m, .6)
        self.assertEqual(first.voxels.label((0,0,1)), "occupied")

    def test_frozen_history_and_identity(self):
        a, b = self.scene(0, 0), self.scene(1, .3)
        active = self.view.update(b)
        with self.assertRaisesRegex(ValueError, "stale"):
            self.view.update(a)
        self.assertIs(self.view.latest(), active)
        with self.assertRaises(TypeError):
            active.voxels.labels[(0,0,0)] = "free"
        with self.assertRaises(FrozenInstanceError):
            active.key.end_offset = 200
        with self.assertRaises(AttributeError):
            b.surfaces[0].role = "wall"
        source = SimpleNamespace(latest=lambda: b, slice=lambda t,r,*,end_offset: a if end_offset == a.key.end_offset else b)
        view = PlannerMapView(self.view.profile, source=source)
        self.assertEqual(view.latest().key, b.key)
        self.assertEqual(view.slice(a.key.as_of_ns, a.key.pose_revision, end_offset=a.key.end_offset).key, a.key)
        self.assertEqual(view.latest().key, b.key)
        self.assertEqual(SnapshotKey.from_key(SimpleNamespace(**vars(a.key))), a.key)

    def test_approach_stance_requires_free_sight_to_current_generation(self):
        base = dict(self.scene(1, .3, other=False))
        base["key"] = asdict(base["key"])
        pose = np.eye(4)
        pose[:3,3] = (.76,.05,.27)
        obj = dict(entity_id="cup", generation=2, state="verified", anchor_id="fixed",
                   T_W_object=pose.tolist(), half_axes_m=(.035,.035,.035), shape_kind="obb")
        eye_node = (1,0,"g")

        def observed(**updates):
            snap = snapshot_from_dict(dict(base, **updates))
            view = PlannerMapView(self.view.profile, truncation_m=.6).update(snap)
            return view.nodes[eye_node].xyz in view.approach_stances("cup")

        for shape in ("obb", "ellipsoid"):
            self.assertTrue(observed(objects=[dict(obj, shape_kind=shape)]))
        self.assertFalse(observed(objects=[dict(obj,state="evicted")]))
        wall = self.scene(1, .3).surfaces
        self.assertFalse(observed(surfaces=wall, objects=[obj]))
        no_sight = [v for v in base["voxels"] if v.cell[0] != 4]
        self.assertFalse(observed(voxels=no_sight, objects=[obj]))

    def test_three_states_and_immediate_obstacle(self):
        for state in ("candidate", "tentative"):
            snap = self.view.update(self.scene(0 if state == "candidate" else 1, 0., state))
            block = snap.voxels.block((0,0,1), (2,1,6))
            np.testing.assert_array_equal(block[:,0,0], [1,0])
            self.assertEqual(block[-1,-1,-1], -1)
            self.assertFalse(snap.nodes[(0,0,"g")].traversable)
        self.assertEqual(planning_effect("candidate"), planning_effect("tentative"))
        self.assertEqual(planning_effect("verified"), "persistent_support_or_static_obstacle")
        self.assertEqual(planning_effect("evicted"), "revoke_old_static_handoff_4d")
