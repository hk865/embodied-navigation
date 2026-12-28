"""单段避险只读公开传感器，定向撤销不能吞掉后来到达的人工航点。"""

import json
import math
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Thread
import time
import unittest
from unittest.mock import Mock, patch as replace_input

import numpy as np

from embodied_navigation.agent.adapters import street_proximity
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

    def hold(self):
        now = time.perf_counter()
        self.native.tick(1., None, None, None, None, None, False, now, now,
                         frame_id="dynanav_lio_map", child_frame_id="go2_imu", pose_source=self.source)

    def test_hold_is_not_a_completed_leg(self):
        self.hold()
        self.assertEqual(self.port.leg_status(1), ("holding", None))
        self.assertIsNone(self.port.read_observation())
        self.tick()
        self.assertEqual(self.port.leg_status(1)[0], "tracking")

    def test_hold_can_cancel_only_the_still_exclusive_leg(self):
        self.hold()
        result = self.port.cancel_leg(1, timeout_s=.001)
        self.assertEqual(result["status"], "unconfirmed")
        self.assertIsNone(result["stamp_ns"])
        request = json.loads(self.native.request_path.read_text())
        self.assertEqual((request["action"], request["seq"], request["pose_source"]), ("cancel", 2, self.source))
        self.tick()
        self.assertEqual(self.port.leg_status(1), ("cancelled", None))

    def test_rejected_next_sequence_does_not_replace_current_leg(self):
        mail.submit(self.folder, action="goto", goal=(3., 0., 0.), pose_source=self.source,
                    extra=dict(action_epoch=1, preempt=True))
        self.tick()
        mail.submit(self.folder, action="goto", goal=(2., 1., 0.), pose_source=self.source,
                    extra=dict(action_epoch=0))
        self.tick()
        self.assertEqual(self.port.cancel_leg(2)["status"], "superseded")
        self.assertEqual(self.port.leg_status(2)[0], "tracking")
        self.assertEqual(mail.next_sequence(self.folder), 4)

    def test_non_goto_and_other_epoch_cannot_complete_accepted_leg(self):
        fields = dict(run_id="capture", protocol_version=1, seq=1, action_epoch=0)
        rows = [dict(fields, event=k) for k in ("yaw_complete", "cancel_accepted", "stop_accepted")]
        rows.extend([dict(fields, event="waypoint_reached", action_epoch=1),
                     dict(fields, event="waypoint_reached", action_epoch=False),
                     dict(fields, event="waypoint_reached", run_id=None),
                     dict(fields, event="waypoint_reached", protocol_version=True),
                     dict(fields, event="waypoint_reached", run_id="other"),
                     dict(fields, event="action_cancelled", action="yaw", cancelled_by_seq=2),
                     dict(fields, event="action_preempted", action="goto", preempted_action_epoch=1,
                          preempted_by_seq=2),
                     dict(fields, event="cancel_accepted", seq=2)])
        with self.native.receipts_path.open("a", encoding="utf-8") as out:
            for row in rows:
                out.write(json.dumps(row)+"\n")
        self.assertEqual(self.port.leg_status(1)[0], "tracking")
        self.assertEqual(self.port.leg_status(2), ("unconfirmed", None))
        with self.native.receipts_path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(dict(fields, event="waypoint_reached"))+"\n")
        self.assertEqual(self.port.leg_status(1), ("completed", None))

    def test_native_preemption_keeps_old_epoch_distinct(self):
        mail.submit(self.folder, action="goto", goal=(3., 0., 0.), pose_source=self.source,
                    extra=dict(action_epoch=1, preempt=True))
        self.tick()
        self.assertEqual(self.port.leg_status(1), ("preempted", None))
        self.assertEqual(self.port.leg_status(2)[0], "tracking")

    def test_missing_receipts_do_not_reuse_cached_acceptance(self):
        self.assertEqual(self.port.leg_status(1)[0], "tracking")
        self.native.receipts_path.unlink()
        self.assertEqual(self.port.cancel_leg(1, timeout_s=.01), dict(status="unconfirmed"))
        self.assertEqual(self.submit()["seq"], 2)

    def test_cancel_only_counts_acknowledgement_after_submission(self):
        row = dict(run_id="capture", protocol_version=1, event="cancel_accepted", seq=2, action_epoch=0)
        with self.native.receipts_path.open("a", encoding="utf-8") as out:
            out.write(json.dumps(row)+"\n")
        result = self.port.cancel_leg(1, timeout_s=.02)
        self.assertEqual(result["status"], "unconfirmed")
        self.assertFalse(result["accepted"])
        self.assertFalse(result["closed"])

    def test_redirect_or_invalid_wait_never_posts_a_cancel(self):
        for key in (".operator-state.lock", "waypoint-inbox", "request.json", "operator-state.json",
                    "receipts.jsonl", "observation.json"):
            with self.subTest(key=key), replace_input.object(Path, "is_symlink", lambda p: p == self.folder / key):
                with self.assertRaises(ValueError):
                    self.port.cancel_leg(1, timeout_s=.01)
        for timeout in (0., float("nan"), True):
            with self.subTest(timeout=timeout), self.assertRaises(ValueError):
                self.port.cancel_leg(1, timeout_s=timeout)
        self.assertEqual(self.submit()["seq"], 2)


class SingleLegMonitor(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.port = Mock()
        self.port.cancel_leg.return_value = dict(status="cancelled")
        self.tracking = ("tracking", dict(seq=1, stamp_ns=1_000_000_000, requested=(.5, 0., 0.)))
        self.holding = ("holding", None)
        self.clock = 0.

    def watch(self, states, views):
        folder = self.root / "measured/egoview"
        timer = Mock()
        timer.monotonic_ns.return_value = 1
        timer.monotonic.side_effect = lambda: self.clock
        timer.sleep.side_effect = lambda _: setattr(self, "clock", self.clock+.7)
        self.port.leg_status.side_effect = states
        meta = dict(status="observing", started_monotonic_ns=1)
        with (replace_input.object(street_proximity, "time", timer),
              replace_input.object(street_proximity, "observation_folder", return_value=folder),
              replace_input.object(street_proximity, "load_json", return_value=meta),
              replace_input.object(street_proximity, "StreetGo2", return_value=self.port),
              replace_input.object(street_proximity, "read_latest", side_effect=views)):
            folder.parent.mkdir(exist_ok=True)
            result = street_proximity.watch_leg(self.root, 1)
        self.port.close.assert_called_once()
        self.port.cancel_leg.assert_called_once_with(1)
        return result

    def test_brief_late_hold_recovers_without_reusing_previous_motion(self):
        states = [self.tracking, self.tracking, self.holding, self.tracking]
        result = self.watch(states, [patch(1., side=0), patch(1.1, side=0), patch(1.2, 4)])
        self.assertEqual(result["decision"]["reason"], "swept_return")
        self.assertEqual(result["samples"], 3)

    def test_sustained_hold_uses_observation_timeout(self):
        result = self.watch([self.holding]*4, [])
        self.assertEqual(result["decision"], dict(reason="lost_view"))
        self.assertEqual(result["samples"], 0)
        self.assertGreater(self.clock, 2.)

    def test_conflict_without_confirmed_handoff_is_not_success(self):
        self.port.cancel_leg.return_value = dict(status="superseded")
        result = self.watch([self.tracking, self.tracking], [patch(1., 4)])
        self.assertEqual(result["status"], "unconfirmed")
        self.assertEqual(result["status_after_conflict"], "tracking")

    def test_confirmed_preemption_never_requests_a_second_cancel(self):
        self.port.cancel_leg.return_value = dict(status="superseded")
        result = self.watch([self.tracking, ("preempted", None)], [patch(1., 4)])
        self.assertEqual(result["status"], "preempted")


def blob(step, x, y):
    """用分米指定二乘二占据块中心。"""
    return patch(1.+step*.1, x-1, y-1)


class TurnVelocity(unittest.TestCase):
    def test_prior_frame_components_do_not_create_a_hit(self):
        policy = ProximityPolicy()
        for i, x in enumerate((26, 24, 22)):
            self.assertIsNone(policy.evaluate(blob(i, x, -4), (0., 0., -.15)))

    def test_prior_frame_components_do_not_hide_a_hit(self):
        policy = ProximityPolicy()
        for i in range(3):
            hit = policy.evaluate(blob(i, -1-i, 14-i), (0., 0., -.15))
            if i < 2:
                self.assertIsNone(hit)
        self.assertIsNotNone(hit)
        self.assertEqual(hit["reason"], "converging_returns")
        np.testing.assert_allclose(hit["cell_xy_m"], [-.3, 1.2])

    def test_opposite_turns_cancel_once_without_rotating_fresh_velocity(self):
        # 相邻两个等长区间反向转过相同角度，首尾机身系重合。
        # 中间位置相消后，合成速度必须等于两步净位移除以总时间。
        policy = ProximityPolicy()
        for i, turn in enumerate((0., .15, -.15, .15)):
            result = policy.evaluate(blob(i, 16-i, 2), (0., 0., turn))
            if not i:
                continue
            old_point = complex((17-i)*.1, .2)
            expected = (complex((16-i)*.1, .2)-old_point*complex(math.cos(turn*.1), -math.sin(turn*.1)))/.1
            for actual in (policy.associations[0][1], policy.recent[0]):
                np.testing.assert_allclose(actual, [expected.real, expected.imag], atol=1e-12, rtol=0.)
            if i >= 2:
                self.assertEqual(result["reason"], "converging_returns")
                self.assertAlmostEqual(result["relative_speed_mps"], 1., places=12)
