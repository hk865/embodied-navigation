"""多廊道玻璃、镜面、斜入射与近处遮挡的确定性反例。"""

from dataclasses import replace
import unittest

import numpy as np

from embodied_navigation.localization_mapping.continuous_surface.optics import tile_trust
from embodied_navigation.localization_mapping.midterm_map import (
    DegeneracyGuardConfig, MidtermSpatialMap, RawRayFrame, SphericalOccupancyConfig,
    SphericalOccupancyEngine, SurfaceElement, SurfaceTrust, VisualPatchCandidate,
    VisualPatchRef, dalio_incremental_select, optical_hits, score_and_select_visual_patches,
    sensor_profile_preset,
)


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

    def test_visual_gain_excludes_virtual_points_before_budget(self):
        """镜后与玻璃后给出最高灵敏度时，弱方向增益和预算只能分配给眼前的实体。"""
        store = MidtermSpatialMap()
        cfg = DegeneracyGuardConfig(degenerate_visual_budget=1)
        _, analysis = dalio_incremental_select(np.zeros((1, 6)), None, .04, cfg)
        self.assertTrue(analysis.is_degenerate)
        patches = []
        for sid, x, y, gain in ((1, 4., 0., 100.), (2, 4., 2., 80.), (3, 1., 1., 4.)):
            store.upsert_surface(_surface(sid, x, y, SOLID))
            ref = store.bind_visual_patch(VisualPatchRef(10 + sid, sid, "hall", 7, [x, y, 0.]))
            patches.append(VisualPatchCandidate(10 + sid, ref.local_pos, np.array([0, 0, 0, gain, 0, 0]), 1., .9))
        store.upsert_surface(_surface(4, 2., 0., MIRROR))
        store.upsert_surface(_surface(5, 2., 1., GLASS))
        view = dict(map_store=store, submap_id="hall", camera_origin=np.zeros(3))
        chosen, gain = score_and_select_visual_patches(iter(patches), analysis, cfg, **view)
        self.assertEqual([p.patch_id for p in chosen], [13])
        self.assertEqual(gain, 16.)
        self.assertEqual(score_and_select_visual_patches(patches[:2], analysis, cfg, **view), ((), 0.))
        # 同编号经热换绑定到新位置，旧观测不能获得新位置的资格。
        store.bind_visual_patch(VisualPatchRef(11, 3, "hall", 9, [1., 1., 0.]))
        self.assertEqual(score_and_select_visual_patches(patches[:1], analysis, cfg, **view), ((), 0.))
        store.upsert_surface(replace(store.get_surface(3), trust=UNSURE))
        self.assertEqual(score_and_select_visual_patches(patches, analysis, cfg, **view), ((), 0.))


class CorridorTests(unittest.TestCase):
    """三个平行通道分别包含透明隔断、镜面与普通物体。"""

    def setUp(self):
        """设定跨体素的圆面和处在同一局部坐标的另一子图。"""
        self.store = MidtermSpatialMap(voxel_size=.25)
        for sid, y, trust in ((1, 0., GLASS), (2, 2., MIRROR), (3, 4., UNSURE)):
            self.store.upsert_surface(_surface(sid, 2., y, trust))
        self.store.upsert_surface(_surface(4, 4., 0., SOLID))
        self.store.upsert_surface(_surface(5, 1., 4., MIRROR, submap="other"))

    def test_first_intersection_by_submap(self):
        """逐束原点、不同子图、近处遮挡与有限半径均影响实际首交。"""
        origins = np.array([[0., 0., 0.], [0., 2., 0.], [0., 4., 0.], [0., 0., 0.], [0., .8, 0.]])
        end = origins + np.array([[6., 0., 0.], [6., 0., 0.], [6., 0., 0.], [1., 0., 0.], [6., 0., 0.]])
        hits = optical_hits(self.store.optical_surfaces("hall"), origins, end)
        np.testing.assert_array_equal(hits.trust, [GLASS, MIRROR, UNSURE, UNSURE, UNSURE])
        np.testing.assert_allclose(hits.points[:2], [[2., 0., 0.], [2., 2., 0.]])
        self.assertTrue(np.isnan(hits.points[2:]).all())
        self.assertFalse(hits.points.flags.writeable)

    def test_spherical_history_excludes_rear_echoes(self):
        """远回波不能为镜面与透射首面后方制造穿空证据，也不能带来假运动。"""
        cfg = SphericalOccupancyConfig(sensor_profile_preset("os1_32"), min_valid_neighbors=1)
        engine = SphericalOccupancyEngine(self.store, cfg)
        origins = np.array([[0., 0., 0.], [0., 2., 0.], [0., 0., 0.]])
        end = np.array([[6., 0., 0.], [6., 2., 0.], [6., -3., 0.]])
        for i in range(1, 9):
            decision, evidence = engine.process_frame_with_evidence(_frame(i, end, origins))
            np.testing.assert_array_equal(evidence.in_range, [False, False, True])
            self.assertTrue(evidence.unknown_mask[:2].all())
            self.assertFalse(evidence.valid_votes[:2].any())
            self.assertFalse(decision.dynamic_mask[:2].any())
            for sid in (1, 2, 4):
                self.assertTrue(self.store.get_surface(sid).active)
                self.assertEqual(self.store.get_surface(sid).free_count, 0)
        _, evidence = engine.process_frame_with_evidence(_frame(9, np.array([[1., 0., 0.]]), origins[:1]))
        self.assertTrue(evidence.in_range[0])
        self.assertEqual(evidence.free_votes[0], 0)
        self.assertFalse(evidence.seed_mask[0])
