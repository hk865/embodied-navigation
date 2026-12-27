"""社区采集的时序、空间范围、二维相遇和客流口径。"""

from pathlib import Path
import unittest

import numpy as np

from embodied_navigation.common.runtime_io import load_json
from embodied_navigation.simulation.street.patrol import compile_patrol
from embodied_navigation.simulation.street.patrol_metrics import closest_approach, footfall, summarize_patrol
from embodied_navigation.simulation.street.patrol_route import in_bounds, patrol_frames

CONFIG = Path(__file__).resolve().parents[2] / "configs/simulation/street"


class StreetPatrolTests(unittest.TestCase):
    def test_continuous_closed_walk(self):
        cfg, path, count = compile_patrol(CONFIG, "sg_office", None)
        self.assertEqual(len(path), count)
        xy = np.array([(f.x, f.y) for f in path])
        bounds = np.array(cfg["bounds_m"]).reshape(2, 2)
        self.assertEqual(np.prod(bounds[1] - bounds[0]), 40000)
        self.assertTrue(in_bounds(xy, bounds).all())
        np.testing.assert_allclose(xy[0], xy[-1])
        self.assertEqual((path[0].yaw, path[0].pitch), (path[-1].yaw, path[-1].pitch))
        self.assertGreater(path[-1].meters, 950)
        speed = np.linalg.norm(np.diff(xy, axis=0), axis=1) * cfg["fps"]
        self.assertLessEqual(speed.max(), cfg["cruise_mps"] + 1e-6)
        yaw = np.unwrap(np.deg2rad([f.yaw for f in path]))
        self.assertLess(np.rad2deg(np.max(np.abs(np.diff(yaw)))) * cfg["fps"], 64)
        self.assertEqual({f.station for f in path if f.watching}, {s["id"] for s in cfg["stops"]})
        gap = path[int(cfg["events"][2]["after_s"] * cfg["fps"])]
        self.assertGreater(np.linalg.norm([gap.x+74, gap.y-4.55]), 30)

    def test_short_capture_keeps_original_route(self):
        cfg, path, n = compile_patrol(CONFIG, "ny_evening", 5)
        self.assertEqual(n, 5 * cfg["fps"])
        self.assertLess(n, len(path))
        with self.assertRaises(ValueError):
            compile_patrol(CONFIG, "unknown", None)
        with self.assertRaises(ValueError):
            compile_patrol(CONFIG, "sg_dusk", 0)

    def test_open_route_or_missing_stations_are_rejected(self):
        cfg = load_json(CONFIG / "community.json")
        path = load_json(CONFIG / "sidewalk.json")
        with self.assertRaises(ValueError):
            list(patrol_frames(cfg, path[:-1]))
        cfg["stops"][1]["at"] = 0
        with self.assertRaises(ValueError):
            list(patrol_frames(cfg, path))

    def test_linear_contact(self):
        t = closest_approach([[2, 0], [0, 2], [0, 0], [2, 1], [2, 0], [0, 2]],
                             [[-1, 0], [0, -2], [0, 0], [-1, 0], [2, 0], [0, 0]], 1)
        np.testing.assert_allclose(t, [1, 0.5, 0, 2, np.inf, np.inf])

    def test_crossings_and_distinct_entries(self):
        xy = np.array([[[-1, 0]], [[0, 0]], [[0, 0]], [[1, 0]], [[0, 0]], [[-1, 0]]])
        rect = [-4, -1, 4, 1]
        self.assertEqual(footfall(xy, rect)["crossings"], 2)
        self.assertEqual(footfall(xy, [-4, 1, 4, 2])["crossings"], 0)
        cfg = dict(corridors={"test": rect}, bounds_m=rect, review={"min_separation_m": 0.6})
        metrics = summarize_patrol(cfg, xy, np.zeros((6, 2)), np.arange(6) / 10)
        self.assertEqual(metrics["proxy_entries"], 2)
        self.assertAlmostEqual(metrics["seconds_in_proximity"], 0.3)
        self.assertEqual(metrics["screenline_crossings_per_h"], 14400)

    def test_departed_walkers_do_not_teleport_or_keep_counting(self):
        cfg = dict(corridors={"both": [-3, -1, 3, 1]}, bounds_m=[-3, -1, 3, 1],
                   review={"min_separation_m": 0.6})
        xy = np.array([[[-1, 0], [-2, 0]], [[-0.5, 0], [-2, 0]], [[np.nan, np.nan], [-2, 0]]])
        scores = summarize_patrol(cfg, xy, np.zeros((3, 2)), np.arange(3))
        self.assertEqual(scores["actors_remaining"], 1)
        self.assertAlmostEqual(scores["people_in_bounds_mean"], 5/3)
        self.assertEqual(scores["min_center_m"], 0.5)
        self.assertEqual(scores["corridors"]["both"]["crossings"], 0)
        self.assertEqual(scores["moving_over_2m"], 0)
