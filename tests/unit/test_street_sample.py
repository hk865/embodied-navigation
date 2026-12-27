"""街角样板的执行能力边界与收据验收条件。"""

from pathlib import Path
import unittest

from embodied_navigation.common.runtime_io import load_json
from embodied_navigation.simulation.street.capture import check_motion, summarize
from embodied_navigation.simulation.street.scene import passing_speed, validate_sample

CONFIG = Path(__file__).resolve().parents[2] / "configs/simulation/street"


class StreetSampleTests(unittest.TestCase):
    def setUp(self):
        self.case = load_json(CONFIG / "corner.json")
        self.cfg = load_json(CONFIG / "capture.json")

    def test_reject_unsupported_drama(self):
        validate_sample(self.case, self.cfg)
        with self.assertRaises(ValueError):
            validate_sample(load_json(CONFIG / "district.json"), self.cfg)
        self.case["events"]["departure"]["at_s"] = self.cfg["frames"] / self.cfg["fps"]
        with self.assertRaises(ValueError):
            validate_sample(self.case, self.cfg)

    def test_yield_is_relative_to_oncoming_walker(self):
        free = passing_speed(9, -0.12, 1.3, -1)
        other = passing_speed(2, -0.12, 1.3, -1)
        first = passing_speed(2, 0.12, 1.3, 1)
        self.assertEqual(free, (-1.3, 0))
        self.assertLess(other[1], 0)
        self.assertGreater(first[1], 0)
        self.assertLess(abs(other[0]), abs(free[0]))
        self.assertGreater(passing_speed(-5, -0.6, 1.3, -1)[1], 0)

    def test_passing_requires_separation_and_platform_motion(self):
        cfg = dict(road_pose_xyzyaw=[0, 0, 0, 0], rig_speed_mps=0.4)
        rows = [dict(t=t, gap_m=2 - 2*t,
                     actors=dict(rig=(max(0, t-0.5)*0.4, 0), forward=(t, 0.6), opposing=(2-t, -0.6), car=(0, 0)))
                for t in range(3)]
        self.assertAlmostEqual(check_motion(rows, cfg)["passing_lateral_m"], 1.2)
        rows[1]["actors"]["opposing"] = (1, 0.6)
        with self.assertRaises(ValueError):
            check_motion(rows, cfg)
        rows[2]["actors"]["rig"] = (0, 0)
        with self.assertRaisesRegex(ValueError, "传感器架"):
            check_motion(rows, cfg)

    def test_unchanged_endpoint_cannot_hide_missed_motion_step(self):
        cfg = dict(road_pose_xyzyaw=[0, 0, 0, 0], rig_speed_mps=0.45)
        rows = [dict(t=t, gap_m=2-2*t,
                     actors=dict(rig=(x, 0), forward=(t, 0.6), opposing=(2-t, -0.6), car=(0, 0)))
                for t, x in ((0, 0), (1, 0.225), (1.05, 0.225), (1.1, 0.27), (2, 0.675))]
        with self.assertRaisesRegex(ValueError, "传感器架"):
            check_motion(rows, cfg)

    def test_step_requires_articulation_and_vehicle_response(self):
        def row(t):
            return dict(t=t, commanded=t >= 1, actors=dict(car=(t * 2, 0, 0), forward=(t, 1, 0), opposing=(1 - t, 2, 0)),
                        feet={key: {"left": (t * 0.2, 0, 0), "right": (-t * 0.2, 0, 0)}
                              for key in ("forward", "opposing")},
                        gap_m=1 - 2 * t, points=1, rgb_std=1, depth_median_m=1, accel_z=9.81,
                        stamp_ns=t * 1_000_000_000)
        start, end = row(0), row(1)
        self.assertEqual(summarize([start, end], 1)["car_first_25cm_s"], 1)
        end["feet"] = start["feet"]
        with self.assertRaises(ValueError):
            summarize([start, end], 1)
        end = row(1)
        end["actors"]["car"] = start["actors"]["car"]
        with self.assertRaises(ValueError):
            summarize([start, end], 1)
