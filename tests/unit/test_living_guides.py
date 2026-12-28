"""街口公共设施独立于剧本。检查读者视角、灯柱配对、可碰撞网格闭合与旧布场。"""

from collections import Counter
import unittest

import numpy as np

from embodied_navigation.common.runtime_io import load_json
from embodied_navigation.project import project_root
from embodied_navigation.simulation.street.living.guideposts import (
    HEIGHT, NORMAL, THICKNESS, WIDTH, mounts, plate,
)


STREET = project_root() / "configs/simulation/street"


def street_lamps(layout):
    return [dict(name=kind, xyz_m=[x, y, layout["floor_m"] + (lift[0] if lift else 0.)], angle=yaw)
            for kind, x, y, yaw, *lift in layout["objects"]]


class GuideSigns(unittest.TestCase):
    def test_geometry_all_orientations(self):
        for axis in NORMAL.values():
            center = np.array([.9, -.4, 2.2])
            normal = np.r_[axis, 0.]
            xyz, faces, uv = plate(center, normal)
            edges = Counter((a, b) for f in faces for a, b in zip(f, f[1:] + f[:1]))
            self.assertTrue(all(edges[b, a] == n == 1 for (a, b), n in edges.items()))
            self.assertEqual(len(uv), sum(len(f) for f in faces))
            self.assertTrue(np.all((np.asarray(uv) >= 0) & (np.asarray(uv) <= 1)))
            right = np.cross([0, 0, 1], normal)
            self.assertAlmostEqual(np.ptp(xyz @ normal), THICKNESS)
            self.assertAlmostEqual(np.ptp(xyz @ right), WIDTH)
            self.assertAlmostEqual(np.ptp(xyz[:, 2]), HEIGHT)
            for indices in faces:
                a, b, c = xyz[indices[:3]]
                self.assertGreater(np.dot(np.cross(b-a, c-a), a-center), 0)
            front = xyz[faces[0]] - center
            st = np.asarray(uv[:len(front)])
            # 在牌面中心系作相对误差检验，避免板边 UV 零点的反投影舍入除以零。
            np.testing.assert_allclose(st[:, 0] - .5, front @ right / WIDTH, rtol=1e-13)
            np.testing.assert_allclose(st[:, 1] - .5, front[:, 2] / HEIGHT, rtol=1e-13)

    def test_mount_without_runtime_events_or_private_route(self):
        data = load_json(STREET / "boulevard.json")
        lamps = street_lamps(data)
        for key in ("route", "cast", "gates"):
            del data[key]
        guides = list(mounts(data, lamps))
        self.assertEqual(len(guides), 6)
        for key, center, normal, rows in guides:
            pole = center - (.098 + THICKNESS/2)*normal
            self.assertTrue(any(r["name"] == "lamppost_single_01" and
                                np.allclose(pole[:2], r["xyz_m"][:2]) for r in lamps))
            self.assertGreater(center[2] - HEIGHT / 2 - data["floor_m"], 2.8)
            self.assertEqual(len(rows), 2)
            self.assertIn(key, data["pedestrian_signals"])
        data["guideposts"]["unknown"] = data["guideposts"]["east_n"]
        with self.assertRaisesRegex(ValueError, "灯柱"):
            list(mounts(data, lamps))

    def test_no_guides_in_hospital_or_earlier_recordings(self):
        self.assertEqual(list(mounts(load_json(STREET / "ward.json"), [])), [])
        self.assertEqual(list(mounts({}, [])), [])
