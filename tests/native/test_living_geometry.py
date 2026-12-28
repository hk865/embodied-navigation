"""用真实 USD 层级区分导航烘焙体、承重墙和可见家具。"""

from unittest import TestCase

import numpy as np
from pxr import Usd, UsdGeom

from embodied_navigation.simulation.street.living.district import _obstacle_roots, geometry


class NavigationVolumeTests(TestCase):
    def test_group_bounds_do_not_swallow_corridor_or_erase_sibling_mesh(self):
        stage = Usd.Stage.CreateInMemory()
        parent = UsdGeom.Xform.Define(stage, "/Root").GetPrim()
        for path in ("/Root/Helper", "/Root/Building/Scope/Walk", "/Root/Building/Scope/Cut"):
            stage.DefinePrim(path, "NavMeshVolume")
        for path in ("/Root/Chair", "/Root/Building/Scope/Wall", "/Root/Building/Desk"):
            UsdGeom.Cube.Define(stage, path)
        facts = dict(furniture=[])
        roots = list(_obstacle_roots(parent, facts))
        self.assertEqual({p.GetName() for p in roots}, {"Chair", "Wall", "Desk"})
        self.assertEqual(len(facts["navigation_volumes"]), 3)
        layout = dict(floor_m=0., bounds=[-4., -4., 4., 4.])
        obstacles, sight = geometry(stage, layout, facts, False)
        self.assertEqual(obstacles.shape, (3, 2, 3))
        np.testing.assert_array_equal(obstacles, sight)
        self.assertEqual(stage.GetPrimAtPath("/Root/Helper").GetTypeName(), "NavMeshVolume")

    def test_large_physical_mesh_keeps_full_extent(self):
        stage = Usd.Stage.CreateInMemory()
        UsdGeom.Cube.Define(stage, "/Root/Wall").CreateSizeAttr(80.)
        obstacles, _ = geometry(stage, dict(floor_m=0., bounds=[-2., -2., 2., 2.]),
                                dict(furniture=[]), False)
        np.testing.assert_array_equal(obstacles[0], [[-40.]*3, [40.]*3])
