"""同源静默、遮挡争议与动作姿态反例。只用内存中的几何、物理步和曝光，不启动仿真。"""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.simulation.street.living.boundary import check_public, keywords, verify_mail_source
from embodied_navigation.simulation.street.living.metrics import (
    callback_evidence, callback_span, reconcile_contacts, safety_criteria,
)
from embodied_navigation.simulation.street.living.qa import prompts, revisit, sheet
from embodied_navigation.simulation.street.living.scorecard import Ledger, validate_visibility
from embodied_navigation.simulation.street.living.visibility import resolve_surface_support, surface_evidence
from embodied_navigation.simulation.street.native_review import SUPPORT
from embodied_navigation.simulation.street.storefront_review import observed_surface, surface_matches


class PublicRecords(unittest.TestCase):
    def test_ordinary_event_is_private_even_without_role_or_alarm_keywords(self):
        blocked = keywords(dict(actors=[]))
        chat = dict(kind="chat", index=7, sim_time_s=12.5, cause="friends", subject=None, xyz_m=[0., 1., 2.])
        for value in (chat, json.dumps([chat]), dict(answer=3), "private/events.jsonl", "private/score/qa.json",
                      "blind_cut_in", "blind_route_crossing", "taking_bag"):
            with self.subTest(value=value), self.assertRaises(ValueError):
                check_public(dict(trace=[dict(data=value)]), blocked)
        check_public(dict(waypoints=dict(current_epoch=7), status="idle", sim_time_s=12.5), blocked)

    def test_heartbeat_and_sequence_only_admit_native_payloads(self):
        capture = Path("capture")
        heartbeat = dict(wall_s=26.1, run_id=capture.name, client="dsh-explore-waypoint-client")
        state = dict(last_sequence=4, last_action="yaw", submitted_wall_s=26.)
        for name, row in (("heartbeat.json", heartbeat), ("operator-state.json", state)):
            verify_mail_source(name, row, capture, "livo_post_vio")
            with self.subTest(name=name), self.assertRaises(ValueError):
                verify_mail_source(name, dict(row, traces=[7]), capture, "livo_post_vio")
        with self.assertRaises(ValueError):
            verify_mail_source("heartbeat.json", dict(heartbeat, run_id="other"), capture, "backend_corrected")


class ContactEvidence(unittest.TestCase):
    @staticmethod
    def report(scene=None, at=1., callbacks=None, counts=None, required=False):
        pairs, rows = [], []
        if scene is not None:
            paths = ["/World/Go2/leg/sphere", scene]
            actors = ["/World/Go2/FL_calf", scene]
            pairs.append(dict(colliders=paths, first_physics_s=at, last_physics_s=at, header_count=1,
                              max_point_impulse_norm=.8))
            if at >= .5:
                rows.append(dict(paths=paths, actors=actors, sim_time_s=at, contacts=2, max_impulse=.8))
        summary = dict(pairs=pairs, robot_contact_headers=len(pairs), pair_evictions=0)
        if counts is not None:
            summary["callback_counts"] = counts
        tail = [] if callbacks is None else [dict(time_s=2.-.005*(len(callbacks)-1-i), contact_callback_count=count)
                                            for i, count in enumerate(callbacks)]
        return reconcile_contacts(rows, summary, .5, 2., callback_rows=tail,
                                  executed_steps=301, require_span=required)

    def test_empty_or_prestart_or_self_only_does_not_certify_safety(self):
        for result in (self.report(), self.report(SUPPORT[0], .1), self.report("/World/Go2/Geometry/base")):
            self.assertTrue(result["consistent"])
            self.assertTrue(result["collision_free"])
            self.assertEqual(result["sampled_scene_headers"], 0)
            self.assertEqual(result["collision_verdict"], "unverified")
            self.assertFalse(all(safety_criteria(result, 0).values()))

    def test_positive_ground_report_and_missing_legacy_counter_are_distinct(self):
        missing = self.report(SUPPORT[0])
        self.assertEqual(missing["callback_tail"]["status"], "not_recorded")
        self.assertFalse(all(safety_criteria(missing, 0).values()))
        legacy = self.report(SUPPORT[0], callbacks=[11, 11, 14])
        self.assertEqual(legacy["callback_span"]["status"], "not_recorded")
        self.assertEqual(legacy["sampled_scene_headers"], 1)
        self.assertTrue(all(safety_criteria(legacy, 0).values()))
        counts = [1] * 299 + [11, 11, 14]
        current = self.report(SUPPORT[0], callbacks=counts[-3:], counts=counts, required=True)
        self.assertEqual(current["callback_tail"]["increments"], 3)
        self.assertTrue(current["callback_span"]["matches_tail"])
        self.assertEqual(current["collision_verdict"], "clear")
        self.assertTrue(all(safety_criteria(current, 0).values()))
        self.assertFalse(all(safety_criteria(current, 1).values()))

    def test_span_requires_initial_counter_and_monotonic_counts_for_every_step(self):
        for values, status in ((None, "missing"), ([3] * 301, "invalid"), ([3] * 301 + [2], "invalid"),
                               ([0] * 301 + [True], "invalid"), ([3] * 299 + [8, 9, 12], "invalid")):
            with self.subTest(status=status):
                result = self.report(SUPPORT[0], callbacks=[8, 9, 10], counts=values, required=True)
                self.assertEqual(result["callback_span"]["status"], status)
                self.assertEqual(result["collision_verdict"], "unverified")
                self.assertFalse(all(safety_criteria(result, 0).values()))

    def test_local_silence_reports_largest_gap_and_first_last_active_steps(self):
        result = callback_span(dict(callback_counts=[8, 8, 9, 9, 9, 9, 11, 11, 11]), [], 8, True)
        self.assertEqual(result["status"], "active")
        self.assertEqual((result["first_active_step"], result["last_active_step"]), (2, 6))
        self.assertEqual((result["active_steps"], result["silent_steps"], result["increments"]), (2, 6, 3))
        self.assertEqual((result["max_silent_steps"], result["max_silent_s"]), (3, .015))
        for counts in ([7] * 302, list(range(299)) + [299, 299, 299]):
            tail = self.report(SUPPORT[0], callbacks=counts[-3:], counts=counts, required=True)
            self.assertEqual(tail["callback_tail"]["status"], "silent")
            self.assertFalse(all(safety_criteria(tail, 0).values()))
        silent = self.report(SUPPORT[0], callbacks=[7, 7], counts=[7] * 302, required=True)["callback_span"]
        self.assertEqual((silent["status"], silent["max_silent_steps"]), ("silent", 301))
        self.assertIsNone(silent["first_active_step"])
        self.assertIsNone(silent["last_active_step"])

    def test_frozen_regressing_and_partial_tail_counters_cannot_pass(self):
        for values, expected in (([21, 21], "silent"), ([3, 2], "invalid"), ([1, None], "invalid"),
                                 ([4], "insufficient")):
            with self.subTest(values=values):
                result = self.report(SUPPORT[0], callbacks=values)
                self.assertEqual(result["callback_tail"]["status"], expected)
                self.assertFalse(all(safety_criteria(result, 0).values()))

    def test_old_increments_do_not_certify_a_later_capture_end(self):
        tail = [dict(time_s=.5, contact_callback_count=3), dict(time_s=.505, contact_callback_count=4)]
        self.assertEqual(callback_evidence(tail, .5, .505)["status"], "active")
        self.assertEqual(callback_evidence(tail, .5, 1.)["status"], "invalid")

    def test_missing_evidence_never_undoes_an_actual_impact(self):
        result = self.report("/LiveBodies/A007_Head", callbacks=[12, 12])
        self.assertFalse(result["evidence_available"])
        self.assertEqual(result["collision_verdict"], "collision")
        self.assertEqual(result["collision_count"], 1)
        self.assertFalse(safety_criteria(result, 0)["zero_non_ground_collisions"])


class PixelOwnership(unittest.TestCase):
    def setUp(self):
        self.camera = PinholeCamera(100., 100., 2., 2.)
        self.depth = np.full((5, 5), 2.)
        v, u = np.indices(self.depth.shape)
        self.rays = np.column_stack(((u.ravel()-2.)/100., (2.-v.ravel())/100., -np.ones(25)))
        self.actor, self.head, self.parcel = ("actor_pixels", 0), ("head_pixels", 0), ("prop_pixels", 0)

    def matches(self, depth):
        return surface_matches(self.rays * depth, np.eye(4), self.camera, self.depth)

    def test_same_pixels_cannot_certify_a_hidden_possession(self):
        self.assertEqual(observed_surface(self.rays*2.01, np.eye(4), self.camera, self.depth), 25)
        self.assertEqual(observed_surface(self.rays*2.021, np.eye(4), self.camera, self.depth), 0)
        claims = {self.parcel: self.matches(2.01), self.actor: self.matches(2.), self.head: self.matches(2.)}
        for data in (claims, dict(reversed(list(claims.items())))):
            raw, accepted = resolve_surface_support(data, self.depth.size)
            self.assertEqual(raw, {self.actor: 25, self.head: 25, self.parcel: 25})
            self.assertEqual(accepted, {self.actor: 25, self.head: 25, self.parcel: 0})

    def test_ties_excluded_and_multiple_vertices_only_count_once(self):
        claims = {self.actor: self.matches(2.), self.parcel: self.matches(2.)}
        _, accepted = resolve_surface_support(claims, 25)
        self.assertEqual(accepted, {self.actor: 0, self.parcel: 0})
        claims[self.actor] = tuple(np.repeat(a, 3) for a in self.matches(2.))
        claims[self.parcel] = tuple(a[:1] for a in self.matches(1.99))
        raw, accepted = resolve_surface_support(claims, 25)
        self.assertEqual(raw, {self.actor: 25, self.parcel: 1})
        self.assertEqual(accepted, {self.actor: 24, self.parcel: 1})

    def test_head_behind_own_body_and_missing_legacy_claims(self):
        claims = {self.actor: self.matches(2.), self.head: self.matches(2.01)}
        _, accepted = resolve_surface_support(claims, 25)
        self.assertEqual(accepted, {self.actor: 25, self.head: 0})
        sight = {name: np.array([[24]]) for name in ("head_pixels", "actor_pixels", "prop_pixels", "sign_pixels")}
        self.assertEqual(surface_evidence(sight)["status"], "not_recorded")
        sight.update({"raw_"+name: np.array([[25]]) for name in list(sight)})
        counts = surface_evidence(sight)["counts"]["head_pixels"]
        self.assertEqual(counts, dict(raw=25, accepted=24, excluded=1, no_longer_supported=1))


class SameFrameActions(unittest.TestCase):
    def setUp(self):
        times = np.arange(1, 801) / 200.
        self.bodies = np.zeros((len(times), 1, 2, 7))
        self.bodies[..., 6] = 1.
        self.bodies[..., 2] = [.92, 1.55]
        self.props = np.zeros((len(times), 1, 7))
        self.props[..., 6], self.props[..., 2] = 1., .7
        robot = np.zeros((len(times), 7))
        robot[:, 6] = 1.
        self.motion = dict(times=times, robot=robot, bodies=self.bodies, props=self.props)
        self.labels = np.full((40, 1), "idle", dtype="<U24")
        frames = dict(labels=self.labels, props=self.props[19::20], times=times[19::20])
        self.sight = dict(times=frames["times"], stamp_ns=np.rint(frames["times"]*1e9).astype(np.int64))
        for name in ("actor_pixels", "head_pixels", "prop_pixels"):
            self.sight[name] = np.zeros((40, 1), np.int32)
        self.director = dict(parts=["Hip", "Head"], actors=[dict(description="灰外套")],
                             props=[dict(kind="bottle", owner=0, name="drink", size_xyz_m=[.06, .06, .25])])
        layout = dict(floor_m=0., road=dict(y=[-2., -1.], floor_m=-.1), points={"seat": dict(xy=[1., 0.])})
        self.ledger = Ledger(self.motion, frames, self.director, layout, self.sight, "hospital")

    def score(self, kind):
        command = dict(kind=kind, index=0, subject=None, sim_time_s=.5, cause="routine")
        event, = self.ledger.events([command])
        validate_visibility(event)
        questions = sheet([event], [], self.sight, [], self.motion, self.director)["questions"]
        return event, questions

    def test_seen_only_after_standing_does_not_prove_bending(self):
        self.bodies[159:301, 0, 1, 2] = .85
        self.labels[4:27, 0] = "shoe"
        self.sight["head_pixels"][24, 0] = 31
        event, questions = self.score("shoe")
        self.assertEqual(event["first_target_visible_s"], 2.5)
        self.assertIsNone(event["first_diagnostic_visible_s"])
        self.assertEqual(questions[2]["answer"], 0)
        self.assertEqual(questions[10]["answer"], {})
        self.sight["head_pixels"][9, 0] = 25
        event, questions = self.score("shoe")
        self.assertEqual(event["first_diagnostic_visible_s"], 1.)
        self.assertEqual(questions[10]["answer"], {"系鞋带": 1})

    def test_seeing_bottle_and_head_only_while_standing_is_inconclusive(self):
        self.labels[4:30, 0] = "pick_self"
        self.bodies[159:399, 0, 1, 2] = .85
        self.props[129:369, 0, 2] = .125
        self.sight["head_pixels"][[9, 24], 0] = 25
        self.sight["prop_pixels"][24, 0] = 25
        event, questions = self.score("pick_self")
        self.assertEqual(event["first_target_visible_s"], 2.5)
        self.assertIsNone(event["first_diagnostic_visible_s"])
        self.assertEqual(questions[10]["answer"], {})
        self.sight["prop_pixels"][9, 0] = 25
        self.assertEqual(self.score("pick_self")[0]["first_diagnostic_visible_s"], 1.)

    def test_brief_rise_is_not_recovery_even_if_the_head_is_visible(self):
        self.bodies[159:, 0, :, 2] = [.2, .5]
        self.bodies[399:410, 0, :, 2] = [.9, 1.5]
        self.sight["head_pixels"][[9, 19, 24], 0] = 31
        event, questions = self.score("person_fall")
        self.assertIsNone(event["outcome_s"])
        self.assertFalse(questions[6]["scorable"])
        self.bodies[569:, 0, :, 2] = [.9, 1.5]
        self.sight["head_pixels"][29, 0] = 25
        event, questions = self.score("person_fall")
        self.assertEqual(event["outcome_s"], 2.85)
        self.assertEqual(event["outcome_first_visible_s"], 3.)
        self.assertTrue(questions[6]["scorable"])

    def test_new_fall_cannot_lend_evidence_to_prior_recovery(self):
        self.bodies[159:399, 0, :, 2] = [.2, .5]
        self.bodies[459:, 0, :, 2] = [.2, .5]
        self.sight["head_pixels"][[9, 24], 0] = 25
        event, questions = self.score("person_fall")
        self.assertEqual(event["outcome_s"], 2.)
        self.assertIsNone(event["outcome_first_visible_s"])
        self.assertFalse(questions[6]["scorable"])

    def test_revisit_question_excludes_bags_carried_into_view_later(self):
        self.assertIn("开场时已在长椅座面", prompts()[8]["question"])
        events = [dict(kind=kind, prop_index=0) for kind in ("own_place", "own_pickup")]
        self.assertEqual(revisit(events, self.motion, self.sight), [])

    def crossing(self, start, root, hip, first=14):
        depart = dict(kind="blind_cut_in", sim_time_s=.5, cause="phone", index=0, xyz_m=[2., start, 0.])
        observed = dict(kind="blind_route_crossing", sim_time_s=1.5, cause="observed_pose", index=0,
                        xyz_m=[2., root, 0.])
        self.motion["robot"][:, 1] = .1
        self.motion["robot"][120:, 1] = 5.
        self.bodies[:299, 0, 0, 1] = start
        self.bodies[299:, 0, 0, 1] = hip
        self.sight["actor_pixels"][first, 0] = 25
        return self.ledger.events([depart, observed])

    def test_crossing_needs_root_and_hip_on_the_far_side_of_the_departure_line(self):
        for start, other in ((.8, -.1), (-.8, .4)):
            with self.subTest(start=start):
                self.assertEqual(len(self.crossing(start, other, start)), 1)
                self.assertEqual(len(self.crossing(start, start, other)), 1)
                intent, actual = self.crossing(start, other, other)
                self.assertEqual(intent["kind"], "blind_cut_in")
                self.assertEqual(actual["kind"], "blind_route_crossing")
                self.assertEqual(actual["physical_onset_s"], 1.5)
                self.assertEqual(actual["first_visible_s"], 1.5)
                self.assertEqual(actual["ground_truth_category"], "social_interaction")
                validate_visibility(actual)

    def test_unpaired_crossing_cannot_become_an_encounter(self):
        observed = dict(kind="blind_route_crossing", sim_time_s=1.5, cause="observed_pose", index=0,
                        xyz_m=[2., 1., 0.])
        self.assertEqual(self.ledger.events([observed]), [])
        self.assertEqual(self.ledger.unconfirmed[0]["reason"], "no_observed_departure")

    def test_seeing_the_actor_after_crossing_does_not_prove_seeing_the_crossing(self):
        _, actual = self.crossing(.8, -.1, -.1, first=15)
        self.assertEqual(actual["physical_onset_s"], 1.5)
        self.assertEqual(actual["end_s"], 1.6)
        self.assertIsNone(actual["first_visible_s"])
