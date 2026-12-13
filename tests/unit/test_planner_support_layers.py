"""支撑层、遮挡、楼梯方向与实测多边形的独立几何对照。"""

import unittest

import numpy as np

from embodied_navigation.planning.map_view import PlannerMapView, snapshot_from_dict
from embodied_navigation.planning.support_layers import RobotProfile


class SupportLayerTests(unittest.TestCase):
    def surface(self, sid, role="floor", z=0., *, x=(0,1), y=(0,1), normal=(0,0,1), state="verified", holes=()):
        ring = [(x[0],y[0],z), (x[1],y[0],z), (x[1],y[1],z), (x[0],y[1],z)]
        return dict(surface_id=sid, anchor_id="A", role=role, state=state, local_polygon=ring, holes=holes,
                    offset_W=-z*normal[2], normal_W=normal, support_bounds_W=[ring[0],ring[2]])

    def derive(self, surfaces, *, air=True, voxels=(), profile=None):
        rows = [dict(cell=[x,y,z], state=None, occupancy="free") for x in range(10) for y in range(10)
                for z in range(26)] if air else []
        snap = snapshot_from_dict(dict(key=dict(map_id="m", session_id="s", epoch=0, end_offset=1,
                                                as_of_ns=10, pose_revision=0, config_digest="c"),
                                       grid_origin_W=[0,0,0], voxel_m=.1, frame_id="W", clock_id="c",
                                       anchors={"A":np.eye(4).tolist()}, surfaces=surfaces, objects=[],
                                       dynamic_tracks=[], voxels=rows+list(voxels), changed_bounds_W=[], rays=[],
                                       coverage={}))
        return PlannerMapView(profile or RobotProfile(radius_m=.04, height_m=.31)).update(snap)

    def test_no_floor_from_air_or_unverified_surface(self):
        for state in ("candidate", "tentative", "evicted"):
            out = self.derive([self.surface("f", state=state)])
            self.assertEqual(len(out.nodes), 0)
        self.assertEqual(len(self.derive([]).nodes), 0)
        down = self.surface("down", normal=(0,0,-1))
        steep = self.surface("steep", normal=(.85,0,.5))
        unbounded = self.surface("no-bounds")
        unbounded["local_polygon"] = []
        out = self.derive([down, steep, unbounded])
        self.assertEqual(len(out.nodes), 0)

    def test_hole_cuts_thin_gap_and_two_levels(self):
        hole = [[(.29,.1,0), (.31,.1,0), (.31,.9,0), (.29,.9,0)]]
        out = self.derive([self.surface("lower", holes=hole), self.surface("upper", z=1.5)])
        self.assertEqual([n.xyz[2] for n in out.columns[(2,4)]], [0.,1.5])
        lower, upper = (2,4,"lower"), (2,4,"upper")
        self.assertNotIn((3,4,"lower"), out.neighbors(lower))
        self.assertIn((3,4,"upper"), out.neighbors(upper))
        self.assertNotIn(upper, out.neighbors(lower))

    def test_support_surface_low_beam_and_unknown_overhead(self):
        low = self.surface("table", role="support_surface", z=.25)
        high = self.surface("table", role="support_surface", z=1.1)
        out = self.derive([self.surface("f"), low])
        self.assertFalse(out.nodes[(4,4,"f")].traversable)
        out = self.derive([self.surface("f"), high])
        self.assertTrue(out.nodes[(4,4,"f")].traversable)
        self.assertEqual(out.nodes[(4,4,"table")].reason, "non_walking_surface")
        rows = [dict(cell=(4,4,z), state=None, occupancy="free") for z in (1,2)]
        out = self.derive([self.surface("f")], air=False, voxels=rows)
        node = out.nodes[(4,4,"f")]
        self.assertTrue(node.observed_support and node.known_free)
        self.assertFalse(node.overhead_known)
        self.assertFalse(node.traversable)

    def test_swept_footprint_catches_bridge_hole_and_bevel(self):
        profile = RobotProfile(radius_m=.12, height_m=.31)
        narrow = self.surface("bridge", y=(.39,.60))
        self.assertEqual(self.derive([narrow], profile=profile).nodes[(4,4,"bridge")].reason, "unsupported_footprint")
        hole = [[(.50,.525,0), (.51,.525,0), (.51,.535,0), (.50,.535,0)]]
        out = self.derive([self.surface("f", holes=hole)], profile=RobotProfile(radius_m=.08, height_m=.31))
        self.assertTrue(out.nodes[(4,4,"f")].traversable and out.nodes[(5,4,"f")].traversable)
        self.assertNotIn((5,4,"f"), out.neighbors((4,4,"f")))
        triangle = self.surface("tri")
        triangle["local_polygon"] = [(0,0,0),(1,0,0),(0,1,0)]
        self.assertEqual(self.derive([triangle], profile=profile).nodes[(4,4,"tri")].reason, "unsupported_footprint")

    def test_coplanar_patches_share_support_only_at_measured_seam(self):
        profile = RobotProfile(radius_m=.12, height_m=.31)
        left = self.surface("a", x=(0,.5))
        right = self.surface("b", x=(.5,1.))
        out = self.derive([left,right], profile=profile)
        self.assertIn((5,4,"b"), out.neighbors((4,4,"a")))
        left["support_bounds_W"] = [(0.,0.,0.), (.495,1.,0.)]
        out = self.derive([left,right], profile=profile)
        self.assertFalse(out.nodes[(4,4,"a")].traversable)
        self.assertNotIn((5,4,"b"), out.neighbors((4,4,"a")))

    def test_aggregate_floor_hit_and_new_independent_hit(self):
        floor = self.surface("f")
        row = dict(cell=(4,4,0), occupancy="occupied", state="verified", component_id="f",
                   evidence=[dict(event_id="floor-hit")])
        aggregate = dict(row, state="candidate", component_id=None)
        out = self.derive([floor], voxels=(row, aggregate))
        self.assertTrue(out.nodes[(4,4,"f")].traversable)
        new_hit = dict(aggregate, evidence=[dict(event_id="chair-leg")])
        out = self.derive([floor], voxels=(row, new_hit))
        self.assertFalse(out.nodes[(4,4,"f")].traversable)

    def test_supported_ramp_across_bucket_and_low_overhead_tread(self):
        pieces = []
        for i, bounds in enumerate(((0.,.5), (.5,1.))):
            floor = self.surface(str(i), x=bounds, normal=(-.2,0.,1.))
            ring = [(x,y,.2*x) for x,y,_ in floor["local_polygon"]]
            floor.update(local_polygon=ring, support_bounds_W=[ring[0],ring[2]], offset_W=0.)
            pieces.append(floor)
        out = self.derive(pieces)
        self.assertTrue(out.nodes[(4,4,"0")].traversable)
        self.assertIn((5,4,"1"), out.neighbors((4,4,"0")))
        for z in (.05, .15):
            out = self.derive([self.surface("lower"), self.surface("overhead", "stair_tread", z=z)])
            self.assertFalse(out.nodes[(4,4,"lower")].traversable)
            self.assertTrue(out.nodes[(4,4,"overhead")].traversable)

    def test_stairs_need_riser_and_direction_specific_geometry(self):
        low = self.surface("low", "floor", x=(0,.5))
        high = self.surface("high", "stair_tread", .15, x=(.5,1))
        ring = [(.5,0,0), (.5,1,0), (.5,1,.15), (.5,0,.15)]
        riser = dict(surface_id="r", role="stair_riser", anchor_id="A", state="verified", local_polygon=ring,
                     holes=[], normal_W=[1,0,0], offset_W=-.5, support_bounds_W=[ring[0],ring[2]])
        profile = RobotProfile(radius_m=.04, height_m=.31, max_step_up_m=.16, max_step_down_m=.12)
        a, b = (4,4,"low"), (5,4,"high")
        out = self.derive([low, high], profile=profile)
        self.assertNotIn(b, out.neighbors(a))
        out = self.derive([low, high, riser], profile=profile)
        self.assertIn(b, out.neighbors(a))
        self.assertNotIn(a, out.neighbors(b))
        narrow = self.surface("high", "stair_tread", .15, x=(.5,.59))
        out = self.derive([low, narrow, riser], profile=profile)
        self.assertNotIn(b, out.neighbors(a))
