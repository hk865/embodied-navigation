"""检验现场施救的感知原因、对象身份与封存后同帧证据。"""

import math
import unittest

import numpy as np

from embodied_navigation.simulation.street.living.perception import Percept, Visual
from embodied_navigation.simulation.street.living.qa import sheet
from embodied_navigation.simulation.street.living.scorecard import Ledger, validate_visibility
from living_fixtures import world


class RescueAttention(unittest.TestCase):
    def setUp(self):
        self.scene = world()
        self.helper = self.scene.people[7]

    def observe(self, now, distance=None, patient=6, onset=.1):
        self.scene.time = now
        seen = Percept()
        if distance is not None:
            xy = self.helper.xy + [distance, 0.]
            seen.visible.append(Visual("person_down", patient, np.r_[xy, .43], onset=onset))
        return self.scene._choose(self.helper, seen).label

    def test_head_sway_does_not_restart_kneeling(self):
        self.assertEqual(self.observe(.1, 1.3), "approach_aid")
        for i, distance in enumerate([1.24, 1.27, 1.23, 1.44]):
            self.assertEqual(self.observe(.2 + i/10, distance), "kneel_check")
        self.assertEqual(self.observe(3.9, 1.31), "beckon")
        self.assertEqual(self.observe(4., 1.46), "approach_aid")
        self.assertEqual([e["subject"] for e in self.scene.log if e["kind"] == "assistance"], [6])

    def test_reacquisition_required_before_first_help(self):
        self.assertEqual(self.observe(.1, 1.8), "approach_aid")
        self.helper.xy[0] += .7
        self.assertEqual(self.observe(.9), "look_for_patient")
        self.assertTrue(math.isinf(self.scene.people[6].assisted_at))
        self.assertEqual(self.observe(1., 1.1), "kneel_check")
        self.assertEqual(self.scene.people[6].assisted_at, 1.)

    def test_same_person_new_fall_and_new_patient_are_separate(self):
        self.assertEqual(self.observe(.1, 1.2), "kneel_check")
        self.assertEqual(self.observe(4., 1.2), "beckon")
        self.assertEqual(self.observe(4.1, 1.2, 8), "kneel_check")
        self.assertEqual(self.observe(4.2, 1.3, 8, 4.2), "approach_aid")
        self.assertEqual(self.observe(4.3, 1.1, 8, 4.2), "kneel_check")
        self.assertEqual(self.observe(8., 1.2, 6, 8.), "kneel_check")
        self.assertEqual(self.helper.label_since, 8.)


def directive(kind, time, actor=1, patient=0):
    return dict(kind=kind, index=actor, subject=patient, sim_time_s=time, cause="sight")


class FallProof(unittest.TestCase):
    def setUp(self):
        # 物理步与曝光严格配对。受助者从 0.4 秒倒地，1.3 秒脱离伏地，1.7 秒站稳。
        times = np.arange(1, 601) / 200
        self.pose = np.zeros((len(times), 3, 2, 7))
        self.pose[..., 6] = 1.
        self.pose[..., 2] = [.91, 1.58]
        self.pose[:, 1, :, 0] = 1.1
        self.pose[79:259, 0, :, 2] = [.21, .43]
        self.pose[259:339, 0, :, 2] = [.48, .61]
        robot = np.zeros((len(times), 7))
        robot[:, 6] = 1.
        motion = dict(times=times, bodies=self.pose, robot=robot)
        frame_times = times[19::20]
        self.labels = np.full((len(frame_times), 3), "idle", dtype="<U24")
        self.labels[6:19, 1] = "kneel_check"
        frames = dict(times=frame_times, labels=self.labels)
        self.sight = dict(times=frame_times, stamp_ns=np.rint(frame_times*1e9).astype("i8"))
        for k in ("actor_pixels", "head_pixels"):
            self.sight[k] = np.zeros_like(self.labels, dtype=np.int32)
        self.body = self.sight["actor_pixels"]
        self.head = self.sight["head_pixels"]
        self.body[3:17, 0] = 66
        self.head[3:12, 0] = 24
        self.head[12:17, 0] = 37
        director = dict(parts=["Hip", "Head"], props=[], actors=[
            dict(description="黄外衣"), dict(description="蓝长衫"), dict(description="红帽子")])
        layout = dict(floor_m=0., road=dict(y=[-4., -2.], floor_m=-.1), points={"seat": dict(xy=[0., 0.])})
        self.ledger = Ledger(motion, frames, director, layout, self.sight, "hospital")
        self.fall = directive("person_fall", .095, 0, None)
        self.aid = directive("assistance", .695)

    def question(self, events):
        return sheet(events, [], self.sight, [], self.ledger.motion, self.ledger.director)["questions"][7]

    def test_first_head_during_rise_cannot_diagnose_fall(self):
        self.sight["stamp_ns"][3] = -1
        self.sight["stamp_ns"][4] -= 1
        event, = self.ledger.events([self.fall])
        proof = event["prone_evidence"]
        self.assertEqual((proof["body_frames"], proof["head_frames"]), (8, 0))
        self.assertEqual((proof["body_peak_pixels"], proof["head_peak_pixels"]), (66, 24))
        self.assertEqual((proof["first_body_visible_s"], proof["first_head_visible_s"]), (.5, None))
        self.assertEqual(event["target_source_stamp_ns"], 499_999_999)
        self.assertIsNone(event["first_unoccluded_visible_s"])
        validate_visibility(event)
        proof["exposure_stamps_ns"].pop(0)
        with self.assertRaises(ValueError):
            validate_visibility(event)

    def test_rising_body_does_not_backfill_clothing_or_helper(self):
        self.head[4, 0] = 25
        self.body[:12, 0] = 25
        self.body[13:16, 1] = 64
        self.pose[279:369, 1, 1, 2] = .96
        events = self.ledger.events([self.fall, self.aid])
        fall, helper = events
        self.assertEqual(fall["first_diagnostic_visible_s"], .5)
        self.assertEqual(helper["patient_phase"], "rising")
        self.assertEqual(helper["end_s"], 1.7)
        self.assertFalse(self.question(events)["scorable"])
        clothes = sheet(events, [], self.sight, [], self.ledger.motion, self.ledger.director)["questions"][5]
        self.assertFalse(clothes["scorable"])

    def test_resume_same_patient_requires_new_low_pose_after_approach(self):
        self.labels[7:9, 1] = "approach_aid"
        self.pose[164:178, 1, 1, 2] = .82
        self.pose[208:229, 1, 1, 2] = .92
        self.head[4, 0] = 25
        self.body[8, 1] = 90
        events = self.ledger.events([self.fall, self.aid])
        patient, helper = events
        self.assertEqual(helper["patient_fall_event_id"], patient["event_id"])
        self.assertEqual(helper["patient_phase"], "prone")
        self.assertEqual((helper["physical_onset_s"], helper["end_s"]), (1.045, 1.15))
        self.assertIsNone(helper["first_visible_s"])
        self.assertFalse(self.question(events)["scorable"])
        self.body[10, 1] = 27
        events = self.ledger.events([self.fall, self.aid])
        self.assertEqual(self.question(events)["answer"], ["蓝长衫"])
        self.assertIn("sensors#/dynanav/depth@1100000000", self.question(events)["evidence_refs"])

    def test_restored_patient_invalidates_late_helper_even_before_recovery_command(self):
        self.pose[339:370, 1, 1, 2] = .96
        events = self.ledger.events([self.fall, self.aid, directive("recovery", 1.9, 0, None)])
        self.assertEqual([e["kind"] for e in events], ["person_fall"])
        excluded, = self.ledger.unconfirmed
        self.assertEqual(excluded["reason"], "after_recovery")
        self.assertEqual(excluded["lowered_s"], excluded["recovered_s"])
        self.assertEqual(excluded["patient_fall_event_id"], events[0]["event_id"])

    def test_target_change_cuts_off_resumed_pose(self):
        self.labels[7:9, 1] = "approach_aid"
        self.pose[199:259, 1, 1, 2] = .93
        patient, _ = self.ledger.events([self.fall, self.aid])
        changed = directive("witness_aid", .995, 1, 2)
        events = self.ledger.events([self.fall, self.aid, changed])
        self.assertNotIn("assistance", [e["kind"] for e in events])
        self.assertEqual(self.ledger.unconfirmed[-1]["patient_fall_event_id"], patient["event_id"])

    def test_remote_or_unrelated_crouch_cannot_help(self):
        self.pose[145:250, 1, 1, 2] = .88
        self.pose[:, 1, :, 0] = 3.
        for patient in (0, 1, 2, -2, None):
            with self.subTest(patient=patient):
                event, = self.ledger.events([self.fall, directive("assistance", .695, 1, patient)])
                self.assertEqual(event["kind"], "person_fall")
        self.pose[:, 1, :, 0] = 1.
        self.labels[6:19, 1] = "shoe"
        event, = self.ledger.events([self.fall, self.aid])
        self.assertEqual(event["kind"], "person_fall")

    def test_recurrent_falls_use_latest_patient_episode(self):
        self.pose[399:519, 0, :, 2] = [.2, .4]
        self.pose[421:446, 1, 1, 2] = .84
        self.labels[20:24, 1] = "kneel_check"
        events = self.ledger.events([self.fall, directive("person_fall", 1.85, 0, None),
                                     directive("assistance", 2.095)])
        first, second, helper = events
        self.assertNotEqual(first["event_id"], second["event_id"])
        self.assertEqual(helper["patient_fall_event_id"], second["event_id"])
