"""单段避险只读公开传感器，定向撤销不能吞掉后来到达的人工航点。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest

import numpy as np

from embodied_navigation.agent.adapters.street import StreetGo2
from embodied_navigation.agent.adapters.street_proximity import Arc, ProximityPolicy
from embodied_navigation.planning.exploration import waypoint_mailbox as mail
from embodied_navigation.simulation.dynanav.native_waypoints import NativeWaypointTracker


def patch(stamp, x=0, y=0, side=2):
    grid = np.full((192, 192), -1, np.int8)
    grid[96-x-side:96-x, 96-y-side:96-y] = 1
    return dict(local_occupancy=grid, stamp_ns=round(stamp*1e9), resolution_m=.1)


class Returns(unittest.TestCase):
    def test_unknown_is_not_an_obstacle_or_an_authorization(self):
        p = ProximityPolicy()
        self.assertIsNone(p.evaluate(patch(1, side=0), (1, 0, 0)))
        self.assertIsNone(p.evaluate(patch(2, 8), (0, 0, 0)))

    def test_horizon_changes_with_speed_and_sign(self):
        p = ProximityPolicy()
        self.assertEqual(p.evaluate(patch(1, 15), (1., 0., 0.))["reason"], "swept_return")
        self.assertIsNone(p.evaluate(patch(2, 15), (.3, 0., 0.)))
        self.assertIsNone(p.evaluate(patch(3, -11), (.9, 0., 0.)))
        self.assertIsNotNone(p.evaluate(patch(4, -11), (-.9, 0., 0.)))

    def test_left_turn_sweeps_left_but_not_right(self):
        v = (.95, 0., .15)
        p = ProximityPolicy()
        self.assertIsNotNone(p.evaluate(patch(1, 14, 5), v))
        self.assertIsNone(p.evaluate(patch(2, 14, -7), v))
        self.assertIsNotNone(p.evaluate(patch(3, 4, 3), (0, 0, .15)))

    def test_compensated_relative_motion_of_static_return(self):
        p = ProximityPolicy()
        for i in range(5):
            self.assertIsNone(p.evaluate(patch(1 + i*.1, 16-i, 9), (1, 0, 0)))
        np.testing.assert_allclose(p.recent[0], 0, atol=1e-12)
        np.testing.assert_allclose(Arc((1., 0., .1)).offsets(1.), (10*np.sin(.1), 10*(1-np.cos(.1)), .1))

    def test_crossing_requires_three_separate_frames(self):
        p = ProximityPolicy()
        v = (1, 0, 0)
        self.assertIsNone(p.evaluate(patch(1, 16, 12), v))
        self.assertIsNone(p.evaluate(patch(1.1, 15, 11), v))
        self.assertIsNone(p.evaluate(patch(1.1, 1, 1), v))
        hit = p.evaluate(patch(1.2, 14, 10), v)
        self.assertEqual(hit["reason"], "converging_returns")
        self.assertGreater(hit["relative_speed_mps"], 1.3)
        self.assertIsNone(p.evaluate(patch(1.6, 10, 6), v))

    def test_going_away_needs_no_stop(self):
        p = ProximityPolicy()
        for i in range(5):
            self.assertIsNone(p.evaluate(patch(1 + i*.1, 16-i, 6+i), (1, 0, 0)))


class Transaction(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        root = Path(tmp.name) / "capture"
        self.port = StreetGo2(root)
        self.addCleanup(self.port.close)
        self.folder = root / "interactive"
        self.native = NativeWaypointTracker(dict(speed_mps=1., slam_pose_source="livo_post_vio",
                                                 motion_end_s=80., interactive_mailbox=str(self.folder)))
        self.source = self.native.pose_source
        self.submit()
        self.tick()

    def submit(self):
        return mail.submit(self.folder, action="goto", goal=(2., 0., 0.), pose_source=self.source)

    def tick(self):
        now = time.perf_counter()
        return self.native.tick(1., 1., [0., 0., 0.], [1., 0., 0., 0.], None, 0., True, now, now,
                                frame_id="dynanav_lio_map", child_frame_id="go2_imu", pose_source=self.source)

    def test_output_contract_is_restricted_to_one_leg(self):
        row = json.loads(self.native.observation_path.read_text())
        row["command"]["truth"] = {"person": 4}
        row["waypoints"]["events"] = [77]
        self.native.observation_path.write_text(json.dumps(row))
        status, leg = self.port.leg_status(1)
        self.assertEqual(status, "tracking")
        self.assertEqual(set(leg), {"seq", "stamp_ns", "requested"})
        self.assertEqual(set(self.port.read_observation()), {"action_epoch", "pose"})
        self.assertEqual(self.port.cancel_leg(2), dict(status="unconfirmed"))

    def test_acceptance_and_live_observation_required(self):
        self.native.receipts_path.write_text("")
        self.assertEqual(self.port.cancel_leg(1), dict(status="unconfirmed"))
        self.assertEqual(self.submit()["seq"], 2)

    def test_concurrent_operator_supersedes_cancel_before_inbox_drain(self):
        self.assertEqual(self.port.leg_status(1)[0], "tracking")
        self.assertEqual(self.submit()["seq"], 2)
        self.assertEqual(self.port.cancel_leg(1)["status"], "superseded")
        self.assertEqual(self.submit()["seq"], 3)
        self.tick()
        self.assertEqual(self.port.cancel_leg(1)["status"], "inactive")

    def test_sequence_guard_rejects_misuse(self):
        for action, seq in (("goto", 1), ("cancel", True), ("cancel", 0)):
            with self.assertRaises(ValueError):
                mail.submit(self.folder, action=action, goal=(1, 1, 1), cancel_if_last=seq)
        with self.assertRaises(ValueError):
            self.port.leg_status(True)
        self.assertEqual(self.submit()["seq"], 2)

    def test_real_native_receipts_and_resume_without_epoch_bump(self):
        def tick_when_sent():
            start = time.perf_counter()
            while time.perf_counter()-start < 1.:
                if (mail.inbox_dir_for(self.folder) / "000002.json").exists():
                    self.tick()
                    return
                time.sleep(.005)

        tracker = Thread(target=tick_when_sent)
        tracker.start()
        outcome = self.port.cancel_leg(1, timeout_s=1.5)
        tracker.join()
        self.assertEqual(outcome, dict(status="cancelled", accepted=True, closed=True,
                                       stamp_ns=1_000_000_000, cancel_seq=2))
        self.assertEqual(self.submit()["seq"], 3)
        self.tick()
        self.assertEqual(self.port.leg_status(3)[0], "tracking")
        self.assertEqual(self.port.read_observation()["action_epoch"], 0)

    def test_dropped_ack_is_not_success(self):
        result = self.port.cancel_leg(1, timeout_s=.001)
        self.assertEqual(result["status"], "unconfirmed")
        self.assertFalse(result["closed"])
        self.assertFalse(result["accepted"])
