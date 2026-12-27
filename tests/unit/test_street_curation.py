"""离线事件的真实生效点、坐标、去重、遮挡与缺失证据测试。"""

import unittest

import numpy as np

from embodied_navigation.common.geometry import PinholeCamera
from embodied_navigation.simulation.street.curation import physical_events
from embodied_navigation.simulation.street.visibility import case_support, engine_rotation


def recorded_tracks():
    times = np.arange(12) * 100_000_000 + 6_400_000_000
    case = np.repeat([[1., 2., 3., 0., 0., 0.]], len(times), axis=0)
    car = np.zeros((len(times), 1, 6))
    car[4:, 0, 0] = 0.25
    return dict(stamp_ns=times, frame=np.arange(51, 63), rig=case.copy(), vehicles=car,
                cone=case.copy(), suitcase=case, precipitation=np.zeros(len(times)))


class StreetCurationTests(unittest.TestCase):
    def setUp(self):
        self.t = recorded_tracks()
        self.meta = dict(departure_s=0.2, removal_s=None, keep_case=False)
        self.hits = []

    def events(self):
        scene = dict(events=[dict(kind="rain", after_s=0.6)])
        return physical_events(self.t, {"cars": [{"id": 3}]}, self.hits, self.meta, scene)

    def test_effect_time_and_coordinate_conversion(self):
        self.t["precipitation"][8:] = 1
        self.t["suitcase"][5:] = np.nan
        self.meta["removal_s"] = 0.5
        car, absent, rain = self.events()
        self.assertEqual((car["command_s"], car["sim_time_s"]), (0.2, 0.4))
        self.assertEqual(absent["source_stamp_ns"], 6900000000)
        self.assertEqual(absent["xyz_m"], [1, -2, 3])
        self.assertIsNone(absent["first_visible_s"])
        self.assertIsNone(absent["first_reported_s"])
        self.assertEqual((rain["command_s"], rain["physical_effect_s"]), (0.6, 0.8))
        self.assertEqual(rain["anchor"], "rig_at_first_rain")
        self.assertEqual(rain["optical_trust"], "unknown")

    def test_no_command_only_event_no_unwitnessed_absence(self):
        self.t["vehicles"][:] = 0
        self.meta["keep_case"] = True
        self.assertEqual(self.events(), [])
        self.t["suitcase"][-1] = np.nan
        with self.assertRaises(ValueError):
            self.events()
        self.meta["removal_s"] = 1.1
        with self.assertRaises(ValueError):
            self.events()

    def test_contact_grouping_ignores_settling(self):
        self.hits.extend(dict(frame=f, vehicle=3, other_id=7, other="static.prop.trafficcone01")
                         for f in (50, 54, 56))
        self.hits.append(dict(frame=58, vehicle=3, other_id=8, other="walker.pedestrian.0030"))
        cone, car, person = self.events()
        self.assertEqual((cone["kind"], cone["callbacks"], cone["frame_index"]), ("cone_contact", 2, 3))
        self.assertEqual(person["severity"], "critical")
        self.assertEqual(person["anchor"], "vehicle_origin")
        self.assertEqual(person["xyz_m"], [0.25, 0, 0])
        self.assertNotIn("actor", person)
        self.assertIsNone(car["ghost_kind"])

    def test_depth_witness_distinguishes_blocked_hit_empty_and_missing(self):
        camera = PinholeCamera(300, 300, 100, 80)
        case = [4, 0, 0.78]
        outcomes = []
        for distance in (2, 4, 8):
            depth = np.full((160, 200), distance)
            evidence = case_support(depth, camera, np.zeros(6), case, 32)
            outcomes.append(evidence["outcome"])
        self.assertEqual(outcomes, ["not_visible", "present_measured", "observed_empty_at_old_pose"])
        self.assertIsNone(case_support(depth, camera, np.zeros(6), [-1, 0, 0.7], 41))
        self.assertIsNone(case_support(depth * np.nan, camera, np.zeros(6), case, 41))
        np.testing.assert_allclose(engine_rotation([0, 0, 0, 0, 30, 90])[:, 0],
                                   [0, np.sqrt(3) / 2, 0.5], atol=1e-7)
