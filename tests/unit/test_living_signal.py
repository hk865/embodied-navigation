"""核查灯箱、过街决策与离线复播使用同一物理时钟。"""

from unittest import TestCase

import numpy as np

from embodied_navigation.common.runtime_io import load_json
from embodied_navigation.project import project_root
from embodied_navigation.simulation.street.living.schedule import Schedule
from embodied_navigation.simulation.street.living.signal import signal_fixtures, install_signals, phase, transitions
from embodied_navigation.simulation.street.living.steering import Network


STREET = project_root() / "configs/simulation/street"


class PedestrianClockTests(TestCase):
    def test_physical_steps_and_replay_match_decisions(self):
        layout = load_json(STREET / "boulevard.json")
        schedule = Schedule(Network(layout, []), [], None)
        switches = list(transitions(layout["signal_s"], 200, 2 * 3800))
        self.assertEqual(switches, [(0, "red"), (2000, "green"), (3400, "amber"), (3800, "red"),
                                    (5800, "green"), (7200, "amber"), (7600, "red")])
        keys = dict(switches)
        for tick in range(7601):
            if tick in keys:
                visible = keys[tick]
            self.assertEqual(schedule.green(tick / 200), visible == "green")
            if not tick % 20:
                self.assertEqual(phase(layout["signal_s"], tick / 200), visible)

    def test_fractional_period_does_not_delay_the_stop_signal(self):
        durations = [.1, .2, .3]
        self.assertEqual(phase(durations, .3 - 1e-9), "green")
        self.assertEqual(phase(durations, .3), "amber")
        self.assertEqual(phase(durations, .6), "red")
        self.assertEqual(list(transitions(durations, 200, 240)),
                         [(0, "red"), (20, "green"), (60, "amber"), (120, "red"),
                          (140, "green"), (180, "amber"), (240, "red")])

    def test_invalid_period_cannot_skip_a_display_state(self):
        for period in ([10, 7], [10, 7, 0], [10, .002, 2], [10, 7, float("nan")]):
            with self.subTest(period=period), self.assertRaises(ValueError):
                list(transitions(period, 200, 2000))


class FixtureTests(TestCase):
    def test_boulevard_poles_leave_crossings_queues_and_stops_clear(self):
        layout = load_json(STREET / "boulevard.json")
        furniture = [dict(name=name, xyz_m=[x, y, layout["floor_m"] + (dz[0] if dz else 0.)], angle=yaw)
                     for name, x, y, yaw, *dz in layout["objects"]]
        mounted = list(signal_fixtures(layout, furniture))
        self.assertEqual(len(mounted), 6)
        boxes = []
        for _, lamp in mounted:
            x, y, z = lamp["xyz_m"]
            self.assertGreater(z - layout["floor_m"], 2.)
            boxes.append([[x - .15, y - .15, layout["floor_m"]], [x + .15, y + .15, z]])
        before, after = Network(layout, []), Network(layout, boxes)
        self.assertEqual(after.lanes, before.lanes)
        for key in after.opposite:
            for i in range(after.points[key].capacity):
                np.testing.assert_allclose(after.crosswalk_goal(key, rank=i), before.crosswalk_goal(key, rank=i))
        self.assertTrue(all(after.free(point.xy) for point in after.points.values()))
        self.assertTrue(all(after.free(np.asarray(actor[1:3])) for actor in layout["cast"]))
        route = np.asarray(layout["route"])
        self.assertTrue(all(after.connects(a, b[None])[0] for a, b in zip(route, route[1:])))

    def test_old_recording_and_hospital_do_not_install_new_signals(self):
        old = load_json(STREET / "boulevard.json")
        old.pop("pedestrian_signals", None)
        for layout in (old, load_json(STREET / "ward.json")):
            facts = {"furniture": [{"name": "crosswalk_signal_01"}]}
            install_signals(None, None, layout, facts)
            self.assertEqual(facts, {"furniture": [{"name": "crosswalk_signal_01"}]})

    def test_two_banks_reject_missing_boxes_poles_or_reversed_faces(self):
        spec = dict(pedestrian_signals=["north", "south"], crossings=[["north", "south"]],
                    points=dict(north=dict(xy=[0, 4]), south=dict(xy=[0, -4])))
        lamps = [dict(name="crosswalk_signal_01", xyz_m=[2, 4, 2.79], angle=180),
                 dict(name="crosswalk_signal_01", xyz_m=[2, -4, 2.79], angle=0)]
        poles = [dict(name="lamppost_single_01", xyz_m=[2, y, .34]) for y in (-4, 4)]
        self.assertEqual([k for k, _ in signal_fixtures(spec, poles + lamps)], ["north", "south"])
        for records in [poles + lamps[:1], poles[:1] + lamps, poles + lamps[::-1],
                        poles + [dict(lamps[0], angle=0), lamps[1]]]:
            with self.subTest(records=records), self.assertRaises(ValueError):
                list(signal_fixtures(spec, records))
