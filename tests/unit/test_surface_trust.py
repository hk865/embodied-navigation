"""多廊道玻璃、镜面、斜入射与近处遮挡的确定性反例。"""

from dataclasses import replace
import unittest

import numpy as np

from embodied_navigation.localization_mapping.continuous_surface.optics import tile_trust
from embodied_navigation.localization_mapping.midterm_map import (
    DynamicOccupancyConfig, MidtermDynamicOccupancyEngine, MidtermSpatialMap, PointDynamicClass, RawRayFrame, RayVerdict,
    SphericalOccupancyConfig, SphericalOccupancyEngine, SurfaceElement, SurfaceTrust,
    VisualPatchRef, optical_hits, sensor_profile_preset, trace_ordered_rays,
)
from embodied_navigation.localization_mapping.semantic_mapping import (
    DYNAMIC, STATIC, LayeredMap, Observation, PointMask,
)
from embodied_navigation.simulation.dynanav.operator_map.grid import FREE, OCCUPIED, UNKNOWN, LevelGrid


GLASS = SurfaceTrust.TRANSMISSIVE_GLASS
MIRROR = SurfaceTrust.SPECULAR_MIRROR
SOLID = SurfaceTrust.SOLID
UNSURE = SurfaceTrust.UNKNOWN


def _surface(sid, x, y, trust, *, submap="hall"):
    return SurfaceElement(sid, submap, [x, y, 0.], [-1., 0., 0.], .75,
                          np.diag([.01, .1, .1]), 32, frozen=True, trust=trust)


def _frame(index, endpoints, origins):
    return RawRayFrame(index, index * 300_000_000, "hall", np.eye(4), np.eye(4), endpoints,
                       origins, np.arange(-len(endpoints), 0), ray_source="deskewed")


class TrustTests(unittest.TestCase):
    """只读位、冲突与下游，不用推断的材质替代物理量测。"""

    def test_four_states_are_independent_of_free_evidence(self):
        """未确认不表示可通行，透射不等于允许锚定。"""
        bits = {t: (t.can_see_through, t.blocks_traversal, t.can_anchor) for t in SurfaceTrust}
        self.assertEqual(bits, {
            SOLID: (False, True, True), GLASS: (True, True, False),
            MIRROR: (False, True, False), UNSURE: (False, False, False),
        })
        with self.assertRaises(AttributeError):
            GLASS.can_anchor = True
        for args in (dict(physical_front=False, transmitted=True),
                     dict(physical_front=True, transmitted=True, reflected=True),
                     dict(physical_front=True)):
            self.assertIs(SurfaceTrust.from_evidence(**args), UNSURE)

    def test_frozen_optical_evidence(self):
        """仅疑似反射的旧图不产生硬屏障，缺首交与多解也保持未知。"""
        layers = dict(first=np.array([1, 1, 1, 1, 1, 0], bool),
                      front=np.array([4, 0, 0, 4, 0, 0]),
                      candidate=np.array([0, 0, 0, 1, 0, 0], bool),
                      risk=np.array([0, 1, 1, 1, 1, 1], bool))
        np.testing.assert_array_equal(tile_trust(layers), [SOLID] + [UNSURE] * 5)
        layers.update(confirmed_transmission=np.array([0, 1, 0, 0, 1, 0], bool),
                      confirmed_reflection=np.array([0, 0, 1, 0, 1, 1], bool))
        trusted = tile_trust(layers)
        np.testing.assert_array_equal(trusted, [SOLID, GLASS, MIRROR, UNSURE, UNSURE, UNSURE])
        self.assertFalse(trusted.flags.writeable)

    def test_visual_selection_rechecks_current_host(self):
        """先存观测再改宿主可信状态，强约束不能沿用旧资格。"""
        store = MidtermSpatialMap()
        for sid, trust in enumerate((SOLID, MIRROR, GLASS, UNSURE), 1):
            store.upsert_surface(_surface(sid, sid, 0, trust))
            store.bind_visual_patch(VisualPatchRef(10 + sid, sid, "hall", 7, [sid, 0., 0.]))
        view = dict(submap_id="hall", camera_origin=np.zeros(3))
        self.assertEqual([p.visual_point_id for p in store.visual_anchors(range(10, 16), **view)], [11])
        store.upsert_surface(replace(store.get_surface(1), trust=MIRROR))
        self.assertFalse(store.visual_anchors([11], **view))
        self.assertTrue(store.get_visual_patch(11).valid)
        self.assertTrue(store.get_surface(1).active)
        store.retire_surface(1)
        self.assertNotIn(1, [s.surface_id for s in store.optical_surfaces("hall")])

    def test_solid_reference_behind_mirror(self):
        """同一个实体宿主在镜后不可建锚，从镜前同侧观察仍可使用。"""
        store = MidtermSpatialMap()
        store.upsert_surface(_surface(1, 4., 0., SOLID))
        ref = VisualPatchRef(10, 1, "hall", 7, [4., 0., 0.])
        store.bind_visual_patch(ref)
        for trust in (MIRROR, GLASS):
            store.upsert_surface(_surface(2, 2., .5, trust))
            self.assertFalse(store.visual_anchors([10], submap_id="hall", camera_origin=np.zeros(3)))
            visible = store.visual_anchors([10], submap_id="hall", camera_origin=np.array([3., 0., 0.]))
            self.assertEqual(visible, (ref,))
            self.assertFalse(store.visual_anchors([10], submap_id="other", camera_origin=np.zeros(3)))

    def test_delayed_semantic_mask_cannot_anchor_virtual_object(self):
        """共享实例中的反射运动不能污染实体，迟到掩码也不能生成镜中对象。"""
        points = np.array([[1., 0., 0.], [2., 0., 0.], [3., 0., 0.], [4., 0., 0.], [5., 0., 0.]])
        obs = Observation(1, 1, 100, 100, points, np.eye(4), "fixed", "lidar", "rig",
                          surface_trust=[SOLID, MIRROR, GLASS, UNSURE, MIRROR])
        with self.assertRaises(ValueError):
            replace(obs, surface_trust=(GLASS,))
        mask = PointMask(1, 1, 100, 100, "lidar", "rig", np.array([STATIC, DYNAMIC, STATIC, STATIC, STATIC]),
                         {"kind": "sim_oracle", "producer": "fixture"},
                         ("a", "a", "b", "c", "d"), {k: "desk" for k in "abcd"})
        layer = LayeredMap()
        result = layer.integrate(obs, mask)
        np.testing.assert_array_equal(result["static_indices"], [0])
        np.testing.assert_array_equal(result["unknown_indices"], [1, 2, 3, 4])
        np.testing.assert_array_equal(result["navigation_points"], points)
        self.assertEqual(result["surface_trust"], obs.surface_trust)
        self.assertTrue(layer.revise_mask(obs.observation_id, replace(mask, produced_ns=109), now_ns=110))
        self.assertEqual(len(layer.objects), 1)
        np.testing.assert_array_equal(layer.static_points(), points[:1])


class CorridorTests(unittest.TestCase):
    """三个平行通道分别包含透明隔断、镜面与普通物体。"""

    def setUp(self):
        """设定跨体素的圆面和处在同一局部坐标的另一子图。"""
        self.store = MidtermSpatialMap(voxel_size=.25)
        for sid, y, trust in ((1, 0., GLASS), (2, 2., MIRROR), (3, 4., UNSURE)):
            self.store.upsert_surface(_surface(sid, 2., y, trust))
        self.store.upsert_surface(_surface(4, 4., 0., SOLID))
        self.store.upsert_surface(_surface(5, 1., 4., MIRROR, submap="other"))

    def test_ordered_rays_preserve_near_obstacle(self):
        """首面穿透和远面假命中均不得投票；同一条束的近障、直击与未测各有独立语义。"""
        origins = np.zeros((7, 3))
        origins[:, 1] = [0., 2., 4., .51, 0., 0., 0.]
        outcomes = trace_ordered_rays(self.store, origins, np.tile([1., 0., 0.], (7, 1)),
                                      [4., 6., 6., 6., 1., 2., np.nan], max_range=7, submap_id="hall")
        for i in (0, 1, 3):
            self.assertTrue(outcomes[i].beyond_optical_boundary)
            self.assertLess(outcomes[i].safe_free_end, 2.)
            self.assertTrue(outcomes[i].verdicts)
            self.assertTrue(all(v.verdict == RayVerdict.UNKNOWN for v in outcomes[i].verdicts))
        self.assertEqual([v.surface_id for v in outcomes[0].verdicts], [1, 4])
        self.assertEqual([v.verdict for v in outcomes[2].verdicts], [RayVerdict.FREE])
        self.assertGreater(outcomes[2].safe_free_end, 5.)
        self.assertEqual(outcomes[4].verdicts[0].verdict, RayVerdict.OCCLUDED)
        self.assertLess(outcomes[4].safe_free_end, 1.)
        self.assertEqual(outcomes[5].verdicts[0].verdict, RayVerdict.HIT)
        self.assertEqual(outcomes[6].safe_free_end, 0.)

    def test_coarse_grid_never_marks_the_boundary_cell_free(self):
        """安全距离和首交仍可能落在同一粗格，必须按真实物理终点排除。"""
        store = MidtermSpatialMap()
        store.upsert_surface(_surface(7, 2.65, 0., GLASS))
        engine = MidtermDynamicOccupancyEngine(store, DynamicOccupancyConfig(free_voxel_size=1.))
        for i in range(1, 4):
            frame = _frame(i, np.array([[6., 0., 0.]]), np.zeros((1, 3)))
            engine.process_frame(frame)
            self.assertEqual(frame.points_lidar[0, 0], 6.)
        cells = np.array([[1., 0., 0.], [2.65, 0., 0.], [3., 0., 0.]])
        np.testing.assert_array_equal(engine.free_grid.is_ever_free(cells), [True, False, False])

    def test_two_occupancy_engines_and_history(self):
        """远回波不清退面元、不形成历史空闲证据，边界前则保留真实的空闲段。"""
        profiles = SphericalOccupancyConfig(sensor_profile_preset("os1_32"), min_valid_neighbors=1)
        engine = SphericalOccupancyEngine(self.store, profiles)
        other = MidtermSpatialMap()
        for sid in (1, 2, 4):
            other.upsert_surface(self.store.get_surface(sid))
        ordered = MidtermDynamicOccupancyEngine(other)
        origins = np.array([[0., 0., 0.], [0., 2., 0.], [0., 0., 0.]])
        end = np.array([[6., 0., 0.], [6., 2., 0.], [6., -3., 0.]])
        for i in range(1, 9):
            frame = _frame(i, end, origins)
            decision, evidence = engine.process_frame_with_evidence(frame)
            np.testing.assert_array_equal(evidence.in_range, [False, False, True])
            self.assertFalse(evidence.valid_votes[:2].any())
            for result in (ordered.process_frame(frame), decision):
                self.assertFalse(result.dynamic_mask[:2].any())
                self.assertTrue(all(c == PointDynamicClass.UNKNOWN for c in result.point_classes[:2]))
            for store in (self.store, other):
                for sid in (1, 2, 4):
                    self.assertTrue(store.get_surface(sid).active)
                    self.assertEqual(store.get_surface(sid).free_count, 0)
        self.assertTrue(ordered.free_grid.is_ever_free(np.array([[1., 0., 0.]]))[0])
        self.assertFalse(ordered.free_grid.is_ever_free(np.array([[3., 0., 0.]]))[0])
        # 在玻璃前加入移动前景，不得借用先前墙后的远距历史声称这里曾空闲。
        _, evidence = engine.process_frame_with_evidence(_frame(9, np.array([[1., 0., 0.]]), origins[:1]))
        self.assertTrue(evidence.in_range[0])
        self.assertEqual(evidence.free_votes[0], 0)
        self.assertFalse(evidence.seed_mask[0])

    def test_rebased_submap_to_semantics_and_bev(self):
        """子图旋转平移后首交落在物理边界，保留逐束杆臂和原始远回波。"""
        world = np.array([[0., -1., 0., 10.05], [1., 0., 0., 20.05],
                          [0., 0., 1., 0.], [0., 0., 0., 1.]])
        self.store.update_submap_pose("hall", world)
        sensor = world.copy()
        sensor[1, 3] += .5
        origins = np.array([[0., y, 0.] for y in (0., 2., 4., -2.)])
        ends = origins.copy()
        ends[:, 0] = [5.5, 5.5, 1., 3.]
        raw = Observation(1, 2, 20, 20, ends, sensor, "entry", "lidar", "rig",
                          surface_trust=(SOLID, SOLID, SOLID, UNSURE))
        resolved = raw.with_optical_boundaries(self.store, "hall", origins)
        self.assertEqual(resolved.observation_id, raw.observation_id)
        self.assertEqual(resolved.surface_trust, (GLASS, MIRROR, SOLID, UNSURE))
        np.testing.assert_array_equal(raw.points_sensor, ends)
        np.testing.assert_allclose(resolved.points_sensor[:, 0], [1.5, 1.5, 1., 3.])
        mask = PointMask(1, 2, 20, 20, "lidar", "rig", np.full(4, STATIC, np.uint8),
                         {"kind": "sim_oracle", "producer": "fixture"})
        result = LayeredMap().integrate(resolved, mask)
        np.testing.assert_array_equal(result["static_indices"], [2])
        grid = LevelGrid(.1)
        mapped_origins = origins @ sensor[:3, :3].T + sensor[:3, 3]
        grid.mark_surface_rays(mapped_origins[:, :2], result["navigation_points"][:, :2],
                               result["surface_trust"])
        self.assertIs(grid.surface_trust_at(*grid.index_of(10.05, 22.05)), GLASS)
        self.assertIs(grid.surface_trust_at(*grid.index_of(8.05, 22.05)), MIRROR)
        self.assertEqual(grid.code_at(*grid.index_of(10.05, 26.05)), UNKNOWN)
        self.assertEqual(grid.code_at(*grid.index_of(8.05, 24.05)), UNKNOWN)

    def test_first_intersection_drives_local_grid(self):
        """逐束原点、不同子图、近处遮挡与有限半径均影响实际首交。"""
        origins = np.array([[0., 0., 0.], [0., 2., 0.], [0., 4., 0.], [0., 0., 0.], [0., .8, 0.]])
        end = origins + np.array([[6., 0., 0.], [6., 0., 0.], [6., 0., 0.], [1., 0., 0.], [6., 0., 0.]])
        hits = optical_hits(self.store.optical_surfaces("hall"), origins, end)
        np.testing.assert_array_equal(hits.trust, [GLASS, MIRROR, UNSURE, UNSURE, UNSURE])
        np.testing.assert_allclose(hits.points[:2], [[2., 0., 0.], [2., 2., 0.]])
        self.assertTrue(np.isnan(hits.points[2:]).all())
        self.assertFalse(hits.points.flags.writeable)
        grid = LevelGrid(.1)
        grid.mark_surface_rays(origins[:, :2], hits.points[:, :2], hits.trust)
        for copy in (grid, grid.copy(), LevelGrid(.1).merge(grid)):
            self.assertIs(copy.surface_trust_at(20, 0), GLASS)
            self.assertIs(copy.surface_trust_at(20, 20), MIRROR)
            copy.mark_free_rays([0., .01], [(60, 0)])
            self.assertEqual(copy.code_at(10, 0), FREE)
            self.assertEqual(copy.code_at(20, 0), OCCUPIED)
            self.assertEqual(copy.code_at(37, 0), UNKNOWN)
            self.assertEqual(copy.code_at(20, 40), UNKNOWN)
