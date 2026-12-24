"""仅以合成平面核对共边拓扑、激光散布和绑定到实体的视觉外键。"""

from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.localization_mapping.continuous_surface.graph import (
    Charts, bind_surface, continuous_mesh, links, local_planes,
)
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh
from embodied_navigation.localization_mapping.surface_trust import SurfaceTrust


def _mesh(vertices, faces):
    return TriangleMesh(np.asarray(vertices, np.float32), np.asarray(faces, np.int32),
                        np.full((len(vertices), 3), 180, np.uint8))


def _corner():
    return _mesh([[0, 0, 0], [1, 0, 0], [0, 1, 0], [1, 1, 0], [1, 1, 1]],
                 [[0, 1, 2], [1, 3, 2], [1, 4, 3]])


class SheetTest(unittest.TestCase):
    def test_shared_edge_crosses_grid_but_not_fold(self):
        m = _corner()
        g = Charts.build(m)
        self.assertEqual(len(g.area), 3)
        a, b, c = g.sheet[g.tile]
        self.assertEqual(a, b)
        self.assertNotEqual(b, c)
        self.assertAlmostEqual(g.area.sum(), 1.5)
        self.assertEqual(g.neighbors.shape, (1, 2))

    def test_nonmanifold_and_vertex_touch_are_not_adjacency(self):
        f = np.array([[0, 1, 2], [1, 0, 3], [1, 0, 4], [4, 5, 6]])
        i, j = links(f, 7)
        self.assertEqual(len(i)+len(j), 0)

    def test_shared_vertices_locked_at_fold(self):
        m = _corner()
        g = Charts.build(m)
        before = m.vertices.copy()
        fit = dict(axis=g.normal, center=g.point+g.normal*.004, use=np.ones(3, bool),
                   offset_sigma=np.full(3, .003))
        revised = continuous_mesh(m, g, fit)
        np.testing.assert_array_equal(m.vertices, before)
        np.testing.assert_array_equal(revised.faces, m.faces)
        np.testing.assert_array_equal(revised.vertices[[1, 3]], m.vertices[[1, 3]])
        self.assertGreater(revised.vertices[2, 2], 0.)
        self.assertLess(revised.vertices[2, 2], .004)
        held = continuous_mesh(m, g, fit, border=1)
        np.testing.assert_array_equal(held.vertices, before)

    def test_laser_scatter_is_not_parameter_noise(self):
        xy = np.mgrid[-2:3, -2:3].reshape(2, -1).T*.05
        pts = np.c_[xy, np.ones(len(xy))*2]
        xx = pts.T @ pts
        g = SimpleNamespace(normal=np.array([[0., 0., -1.]]))
        planes = local_planes(g, np.array([len(pts)]), np.sum(pts, 0)[None],
                              xx[np.triu_indices(3)][None], np.array([4]))
        self.assertTrue(planes["use"][0])
        self.assertAlmostEqual(planes["offset_sigma"][0], .003)
        self.assertAlmostEqual(planes["scatter"][0, 2, 2], 0.)
        self.assertLess(planes["axis"][0, 2], -.99)
        data = dict(planes, tile_frames=np.c_[np.zeros(4, int), np.arange(4)],
                    radius=[.2], hits=[25])
        for trust in (SurfaceTrust.SPECULAR_MIRROR, SurfaceTrust.TRANSMISSIVE_GLASS, SurfaceTrust.UNKNOWN):
            with self.subTest(trust=trust):
                plane, refs = bind_surface("branch", 0, data, [13], [2], pts[4:5], trust=trust)
                self.assertEqual(refs, ())
                self.assertEqual(plane.visual_point_ids, ())
                self.assertTrue(plane.frozen)
                self.assertIs(plane.trust, trust)
        surface, patches = bind_surface("branch", 0, data, [13], [2], pts[4:5], trust=SurfaceTrust.SOLID)
        self.assertTrue(surface.frozen)
        self.assertEqual(patches[0].surface_id, surface.surface_id)
        self.assertEqual(patches[0].submap_id, "branch")
        self.assertEqual(surface.source_frames, (0, 1, 2, 3))
        self.assertEqual(surface.visual_point_ids, (13,))
        self.assertFalse(surface.covariance.flags.writeable)
