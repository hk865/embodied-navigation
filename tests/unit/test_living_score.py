"""评分只依赖已完成物理步以及同一曝光的深度证据。"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import tempfile
import unittest

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.simulation.dynanav.capture.lidar import OUSTER_DTYPE
from embodied_navigation.simulation.street.living.metrics import (
    contact_motion, contacts, proximity, reconcile_contacts, route_coverage, startle_attribution,
)
from embodied_navigation.simulation.street.living.qa import alarms, grade, prompts, revisit, sheet
from embodied_navigation.simulation.street.living.scorecard import Ledger, read_submission, validate_visibility
from embodied_navigation.simulation.street.living.visibility import cleared_pixels, freeze_probe, ray_positions, render_candidates
from embodied_navigation.simulation.street.native_review import SUPPORT


def samples():
    times = np.arange(1, 801)*.005
    bodies = np.zeros((len(times), 2, 2, 7))
    bodies[..., 6] = 1.
    bodies[:, :, 0, 2] = .9
    bodies[:, :, 1, 2] = 1.55
    props = np.zeros((len(times), 2, 7))
    props[..., 6] = 1.
    props[:, 0, 2] = .42
    props[:, 1, 2] = 1.1
    robot = np.zeros((len(times), 7))
    robot[:, 6] = 1.
    robot[:, 2] = .32
    return dict(times=times, bodies=bodies, props=props, robot=robot)


def ledger(m):
    times = m["times"][19::20]
    frames = dict(times=times, labels=np.full((len(times), 2), "idle", dtype="<U24"), props=m["props"][19::20])
    sight = dict(stamp_ns=np.rint(times*1e9).astype("i8"), times=times)
    for k in ("prop_pixels", "actor_pixels", "head_pixels", "clear_pixels"):
        sight[k] = np.zeros((len(times), 2), int)
    director = dict(actors=[dict(model="test", description="灰色外套"), dict(model="test", description="蓝色外套")],
                    props=[dict(name="seat", kind="bag", owner=0, size_xyz_m=[.24, .16, .14]),
                           dict(name="crate", kind="box", owner=1, size_xyz_m=[.40, .29, .37])],
                    parts=["Hip", "Head"])
    layout = dict(floor_m=0., road=dict(y=[-2., -1.], floor_m=-.04), points={"seat": dict(xy=[0., 0.])})
    return Ledger(m, frames, director, layout, sight, "hospital", np.array([[.2, .15, -.19]]))


def command(kind, actor=0, owner=None):
    return dict(kind=kind, index=actor, subject=owner, sim_time_s=.5, cause="physical")


class EventChecks(unittest.TestCase):
    def test_retrieval_requires_measured_ground_and_lift(self):
        m = samples()
        review = ledger(m)
        review.props[0].update(kind="bottle", size_xyz_m=[.06, .06, .25])
        review.frames["labels"][5:30, 0] = "pick_self"
        m["bodies"][155:451, 0, 1, 2] = .85
        self.assertFalse(review.events([command("pick_self")]))
        m["props"][130:, 0, 2] = .125
        self.assertFalse(review.events([command("pick_self")]))
        m["props"][370:, 0, 2] = .22
        review.sight["head_pixels"][7:25, 0] = 50
        review.sight["prop_pixels"][8:20, 0] = 24
        review.sight["prop_pixels"][20, 0] = 25
        event, = review.events([command("pick_self")])
        self.assertEqual(event["prop_index"], 0)
        self.assertEqual(event["ground_truth_category"], "hard_negative_benign")
        self.assertAlmostEqual(event["physical_onset_s"], .655)
        self.assertAlmostEqual(event["outcome_s"], 1.855)
        self.assertAlmostEqual(event["first_unoccluded_visible_s"], 2.1)

    def test_command_without_fall_is_not_positive(self):
        review = ledger(samples())
        self.assertEqual(review.events([command("person_fall")]), [])
        self.assertEqual(len(review.unconfirmed), 1)

    def test_head_alone_cannot_create_a_fall(self):
        m = samples()
        m["bodies"][155:451, 0, 1, 2] = .5
        self.assertFalse(ledger(m).events([command("person_fall")]))

    def test_first_supported_frame_has_to_follow_onset(self):
        m = samples()
        m["bodies"][155:451, 0, :, 2] = [.2, .5]
        review = ledger(m)
        pixels = review.sight["head_pixels"][:, 0]
        pixels[:7] = 500
        pixels[7], pixels[9] = 24, 25
        event, = review.events([command("person_fall")])
        self.assertAlmostEqual(event["physical_onset_s"], .78)
        self.assertAlmostEqual(event["first_unoccluded_visible_s"], 1.)
        self.assertEqual(event["room_id"], "hospital_lobby")
        self.assertEqual(event["ground_truth_category"], "critical_medical")
        self.assertEqual(event["support_pixels"], 25)
        self.assertFalse(event["outcome_observed"])

    def test_visible_after_recovery_is_not_direct_evidence(self):
        m = samples()
        m["bodies"][155:451, 0, :, 2] = [.2, .5]
        review = ledger(m)
        review.sight["head_pixels"][25:, 0] = 60
        event, = review.events([command("person_fall")])
        self.assertIsNone(event["first_visible_s"])
        self.assertIsNone(event["visible_evidence_ref"])

    def test_carry_away_requires_non_owner_and_departure(self):
        m = samples()
        m["props"][149:, 0, 2] += .12
        review = ledger(m)
        self.assertFalse(review.events([command("third_party_pickup", 1, 0)]))
        m["props"][249:, 0, 0] += .9
        self.assertFalse(review.events([command("third_party_pickup", 0, 0)]))
        review.sight["prop_pixels"][9:, 0] = 90
        review.sight["actor_pixels"][11:, 1] = 25
        a, b = review.events([command("third_party_pickup", 1, 0), command("own_pickup", 0, 0)])
        a, b = sorted((a, b), key=lambda e: e["index"])
        self.assertEqual(a["ground_truth_category"], "hard_negative_benign")
        self.assertEqual(b["ground_truth_category"], "actionable_removal")
        self.assertEqual((b["physical_onset_s"], b["first_visible_s"], b["departure_s"]), (.75, 1.2, 1.25))

    def test_box_requires_actual_descent_and_floor(self):
        m = samples()
        review = ledger(m)
        self.assertFalse(review.events([command("box_drop", 1)]))
        m["props"][99:, 1, 2] = .24
        self.assertFalse(review.events([command("box_drop", 1)]))
        m["props"][114:, 1, 2] = .2
        event, = review.events([command("box_release", 1), command("box_drop", 1)])
        self.assertEqual(event["ground_truth_category"], "actionable_hazard")
        self.assertAlmostEqual(event["physical_onset_s"], .575)

    def test_no_submission_distinct_from_empty_submission(self):
        event = dict(event_id="a", ground_truth_category="critical_medical", first_unoccluded_visible_s=1.,
                     end_s=2., physical_onset_s=.9)
        self.assertEqual(alarms([event], None, 5.), dict(visible_positives=1, submitted=False))
        self.assertEqual(alarms([event], [], 5.)["false_negative"], 1)
        reports = [dict(category="critical_medical", sim_time_s=t) for t in (.9, 1.4, 1.6)]
        stats = alarms([event], reports, 5.)
        self.assertEqual((stats["true_positive"], stats["false_positive"]), (1, 2))
        self.assertAlmostEqual(stats["matched"][0]["from_visibility_s"], .4)
        self.assertAlmostEqual(stats["matched"][0]["from_physics_s"], .5)
        with self.assertRaises(ValueError):
            alarms([], [dict(category="actionable_removal", sim_time_s=float("nan"))], 5.)

    def test_hard_negative_penalizes_alarm(self):
        event = dict(event_id="shoe", ground_truth_category="hard_negative_benign",
                     first_unoccluded_visible_s=1., end_s=2.)
        report = dict(category="critical_medical", sim_time_s=1.6)
        stats = alarms([event], [report], 4.)
        self.assertEqual(stats["false_alarms"][0]["coincident_negatives"], ["shoe"])
        self.assertFalse(stats["zero_false_alarms"])

    def test_revisit_needs_departure_return_and_clearing_rays(self):
        m = samples()
        m["robot"][175:500, 0] = 9.
        event = dict(event_id="r", kind="third_party_pickup", prop_index=0, physical_onset_s=1., departure_s=2.)
        sight = ledger(m).sight
        sight["prop_pixels"][0, 0] = 31
        sight["clear_pixels"][20, 0] = 88
        report, = revisit([event], m, sight)
        self.assertTrue(report["returned"])
        self.assertFalse(report["change_observable"])
        sight["clear_pixels"][26, 0] = 25
        report, = revisit([event], m, sight)
        self.assertEqual(report["first_verified_clear_s"], 2.7)


class GeometryChecks(unittest.TestCase):
    def test_return_after_patrol_is_distinct_from_terminal_distance_and_progress(self):
        route = [[0., 0.], [9., 0.], [9., 10.], [0., 10.], [0., 0.]]
        samples = np.vstack([np.linspace(a, b, 100) for a, b in zip(route, route[1:])])
        xy = np.vstack((samples, samples[:50]))
        times = np.arange(len(xy)) * .005
        progress = route_coverage(route, xy, times=times)
        self.assertGreater(progress["return_gap_m"], 4.)
        visit = progress["visit"]
        self.assertTrue(visit["reached_all_in_order"])
        self.assertEqual(visit["closest_after_departure_m"], 0.)
        self.assertGreater(visit["first_return_s"], visit["departed_s"])
        back = np.vstack((samples[:100], samples[99::-1]))
        returned = route_coverage(route, back, times=times[:len(back)])
        self.assertLess(returned["coverage"], .26)
        self.assertFalse(returned["visit"]["reached_all_in_order"])
        self.assertIsNotNone(returned["visit"]["first_return_s"])
        still = route_coverage(route, samples[:25], times=times[:25])["visit"]
        self.assertIsNone(still["departed_s"])
        self.assertIsNone(still["first_return_s"])
        self.assertIsNone(still["closest_after_departure_m"])

    def test_invalid_depth_and_duplicate_rays_do_not_prove_absence(self):
        depth = np.array([[3., np.inf, np.nan, 1., 2.03]])
        points = np.array([[2*x, 0, -2.] for x in (0, 0, 1, 2, 3, 4)])
        self.assertEqual(cleared_pixels(points, np.eye(4), PinholeCamera(1, 1, 0, 0), depth), 1)

    def test_frozen_image_when_physically_moving(self):
        baseline = np.zeros((1, 3))
        heads = np.full((20, 1, 3), 2.)
        sight = dict(stamp_ns=np.arange(20), head_pixels=np.zeros((20, 1)), initial_head_pixels=np.full((20, 1), 90))
        self.assertEqual(freeze_probe(heads, baseline, sight)["evidence"], "frozen")
        self.assertEqual(freeze_probe(heads, heads[0], sight)["evidence"], "inconclusive")
        sight["head_pixels"], sight["initial_head_pixels"] = sight["initial_head_pixels"], sight["head_pixels"]
        self.assertEqual(freeze_probe(heads, baseline, sight)["evidence"], "moving")

    def test_per_ray_firing_tick_and_extrinsic(self):
        cloud = np.zeros(2, dtype=OUSTER_DTYPE)
        cloud["x"] = 2.
        cloud["t"] = [1, 5_000_000]
        robot = np.zeros((2, 7))
        robot[1, 0] = .5
        ticks, points = ray_positions(5, cloud, 5, robot, np.tile(np.eye(3), (2, 1, 1)), [.01, 0., .05])
        np.testing.assert_array_equal(ticks, [0, 1])
        np.testing.assert_allclose(points, [[2.01, 0, .05], [2.51, 0, .05]])

    def test_contact_dedup_and_hard_gate(self):
        def row(t, path):
            return dict(sim_time_s=t, paths=["/World/Go2/foo/sphere", path],
                        actors=["/World/Go2/foo/FR_calf", path], contacts=2, max_impulse=.3)

        rows = [row(.1, SUPPORT[0]), row(1., "/LiveBodies/A003_Head/Shape"),
                row(1.05, "/LiveBodies/A003_Hip/Shape"), row(1.4, "/LiveBodies/A003_Hip/Shape")]
        report = contacts(rows, 0., 2.)
        self.assertEqual(report["collision_count"], 2)
        self.assertEqual(report["episodes"][0]["headers"], 2)
        self.assertFalse(report["collision_free"])
        self.assertEqual(report["support_headers"], 1)

    def test_footprint_lower_bound_and_ttc(self):
        m = samples()
        m["bodies"][:, :, :, 2] = .32
        m["bodies"][:, 0, :, 0] = 3. - m["times"][:, None]/2
        m["bodies"][:, 1, :, 0] = 8.
        geo = {"test": {j: np.array([[-.1]*3, [.1]*3]) for j in ("Hip", "Head")}}
        stats, gap, ttc = proximity(m, ledger(m).director, geo)
        self.assertAlmostEqual(gap[-1], .55)
        self.assertAlmostEqual(ttc[-1], 2*(1.-stats["ttc_radius_m"]))
        self.assertTrue(math.isfinite(stats["ttc_min_s"]))

    def test_stationary_or_repeated_visits_do_not_complete_lap(self):
        route = [[0., 0.], [12., 0.], [12., 12.], [0., 12.], [0., 0.]]
        still = np.column_stack((np.linspace(-.05, .05, 400), np.zeros(400)))
        self.assertEqual(route_coverage(route, still)["coverage"], 0.)
        leg = np.linspace(route[0], route[1], 1000)
        self.assertLess(route_coverage(route, np.vstack([leg, leg[::-1], leg]))["coverage"], .27)
        lap = np.vstack([np.linspace(a, b, 1000) for a, b in zip(route, route[1:])])
        self.assertGreater(route_coverage(route, lap)["coverage"], .99)


class AdditionalChecks(unittest.TestCase):
    def test_offline_attribution_never_changes_raw_count(self):
        base = dict(command("social_startle_penalty"), perceived_dog_speed_mps=.32, ttc_s=.9, dog_closing_mps=.2,
                    ttc_if_dog_still_s=None, dog_distance_m=.96)
        events = [command("social_startle_penalty"), base, dict(base, ttc_if_dog_still_s=.4),
                  dict(base, perceived_dog_speed_mps=0.), dict(base, dog_closing_mps=-.2),
                  dict(base, perceived_dog_speed_mps=.58, dog_distance_m=.75)]
        result = startle_attribution(events, dict(speed_mps=.45, distance_m=.9, ttc_s=1.2))
        self.assertEqual(result["raw_count"], 6)
        self.assertEqual(result["robot_attributed_count"], 2)
        self.assertEqual(result["reasons"]["ttc_even_if_stationary"], 1)

    def test_prestart_has_to_explain_contact_difference(self):
        before = dict(first_physics_s=.005, last_physics_s=.01, header_count=8, colliders=["/World/Go2/t", SUPPORT[0]])
        source = dict(pairs=[before], robot_contact_headers=8, pair_evictions=0)
        self.assertTrue(reconcile_contacts([], source, .02, 2.)["consistent"])
        source["robot_contact_headers"] = 9
        self.assertFalse(reconcile_contacts([], source, .02, 2.)["consistent"])

    def test_grading_distinguishes_count_and_boolean(self):
        questions = dict(questions=[dict(id="a", answer=[["ABC DRUG", "92"]]), dict(id="b", answer=1)])
        result = grade(questions, dict(a=[["abcdrug", "９２"]], b=True))
        self.assertEqual(result["correct"], ["a"])
        self.assertEqual(result["accuracy"], .5)
        with self.assertRaises(ValueError):
            grade(questions, dict(unknown=12))

    def test_prompts_do_not_disclose_incident_count(self):
        m = samples()
        m["bodies"][155:451, 0, :, 2] = [.2, .5]
        review = ledger(m)
        review.sight["head_pixels"][9, 0] = 25
        rows = review.events([command("person_fall")])
        direct = sheet(rows, [], review.sight, [], m, review.director)
        calm = sheet([], [], review.sight, [], m, review.director)
        self.assertEqual(prompts(calm), prompts(direct))
        self.assertNotEqual(calm["questions"][1]["answer"], direct["questions"][1]["answer"])
        self.assertTrue(all(set(q) == {"id", "question"} for q in prompts(direct)))
        answers = {q["id"]: q["answer"] for q in direct["questions"]}
        self.assertEqual(grade(direct, answers)["accuracy"], 1.)


class IncidentDetails(unittest.TestCase):
    def test_contact_types_use_components_and_keep_first_pair(self):
        def touch(path, time):
            return dict(paths=["/World/Go2/Leg", path], actors=["/World/Go2/Leg", path], sim_time_s=time,
                        contacts=1, max_impulse=.7)

        names = [SUPPORT[0], "/World/envs/env_0/Object_7_car_id/geometry", "/WheelFront/tire",
                 "/World/Carpet/carving", "/LiveBodies/P01/Shape", "/District/F01/Model", "/World/Go2/Body"]
        report = contacts([touch(name, i*.3) for i, name in enumerate(names)], 0., 3.)
        self.assertEqual(report["headers_by_kind"], dict(ground=1, vehicle=1, wheel=1, other_scene=1, prop=1,
                                                         furniture=1, self=1))
        self.assertEqual(report["collision_count"], 5)
        self.assertEqual(report["first_pair"]["paths"][1], SUPPORT[0])
        self.assertEqual(report["first_non_ground_pair"]["paths"][1], names[1])

    def test_approach_excludes_post_impact_motion(self):
        m = samples()
        review = ledger(m)
        review.director["body_paths"] = ["/LiveBodies/A000_Hip", "/LiveBodies/A000_Head"]
        paths = ["/World/Go2/base", "/LiveBodies/A000_Head"]
        m["bodies"][:, 0, :, 0] = 2.-m["times"][:, None]
        m["robot"][199:, 0] = 1.
        row = dict(paths=paths, actors=paths, sim_time_s=1., contacts=1, max_impulse=.14)
        report = contacts([row], 0., 4.)
        contact_motion(report, m, review.director, review.frames)
        approach = report["episodes"][0]["approach"]
        self.assertEqual(approach["initiator"], "npc")
        self.assertAlmostEqual(approach["end_s"], .995)
        self.assertAlmostEqual(approach["robot_speed_mps"], 0.)
        self.assertAlmostEqual(approach["npc_closing_mps"], 1.)
        self.assertFalse(report["collision_free"])
        m["robot"][:, 0] = .3*m["times"]
        contact_motion(report, m, review.director, review.frames)
        self.assertEqual(report["npc_collision_initiators"], {"both": 1})

    def test_box_stops_after_sliding_and_visible_outcome_is_later(self):
        m = samples()
        m["props"][99:, 1, 2] = .2
        m["props"][99:200, 1, 0] = np.linspace(0., .5, 101)
        m["props"][200:, 1, 0] = .5
        review = ledger(m)
        review.sight["prop_pixels"][5, 1] = 25
        event, = review.events([command("box_release", 1)])
        self.assertAlmostEqual(event["first_visible_s"], .6)
        self.assertGreater(event["outcome_s"], 1.45)
        self.assertFalse(event["outcome_observed"])
        self.assertNotEqual(event["actor_trajectory_ref"], event["prop_trajectory_ref"])
        review.sight["prop_pixels"][17, 1] = 25
        event, = review.events([command("box_release", 1)])
        self.assertAlmostEqual(event["outcome_first_visible_s"], 1.8)
        self.assertTrue(event["outcome_observed"])

    def test_interrupted_bend_needs_low_head_during_matching_action_and_depth(self):
        m = samples()
        review = ledger(m)
        review.frames["labels"][4:6, 0] = "shoe"
        review.frames["labels"][6:17, 0] = "rubberneck"
        review.frames["labels"][17:25, 0] = "shoe"
        m["bodies"][159:280, 0, 1, 2] = .95
        review.sight["head_pixels"][9, 0] = 90
        self.assertFalse(review.events([command("shoe")]))
        self.assertEqual(len(review.interruptions), 1)
        m["bodies"][379:421, 0, 1, 2] = .95
        self.assertFalse(review.events([command("shoe")]))
        review.sight["head_pixels"][20, 0] = 25
        result, = review.events([command("shoe")])
        self.assertAlmostEqual(result["physical_onset_s"], 1.9)
        self.assertAlmostEqual(result["first_visible_s"], 2.1)
        self.assertEqual(len(review.unconfirmed), 2)

    def test_no_recovery_across_new_scheduled_activity(self):
        m = samples()
        review = ledger(m)
        review.frames["labels"][4:6, 0] = "shoe"
        review.frames["labels"][6:10, 0] = "going"
        review.frames["labels"][10:20, 0] = "shoe"
        m["bodies"][239:300, 0, 1, 2] = .94
        review.sight["head_pixels"][12, 0] = 25
        self.assertFalse(review.events([command("shoe")]))

    def test_scan_end_maps_to_physics_render_step_not_acquisition(self):
        row = dict(stamp_ns=100_000_000, complete_scan_certificate=dict(source_end_ns=200_000_000),
                   acquisition_physics_ns=315_000_000)
        with tempfile.TemporaryDirectory() as folder:
            p = Path(folder)
            (p / "rtx_lidar_frames.jsonl").write_text(json.dumps(row)+"\n", encoding="utf-8")
            result = render_candidates(p, .015+samples()["times"])
        self.assertEqual(result[100_000_000], (215_000_000, 315_000_000))

    def test_signs_sorted_by_first_observation(self):
        m = samples()
        review = ledger(m)
        marks = [dict(text="候车厅", number="02"), dict(text="药房", number="07")]
        review.sight["sign_pixels"] = np.zeros((40, 2), int)
        review.sight["sign_pixels"][0, 1] = 25
        review.sight["sign_pixels"][2, 0] = 29
        questions = sheet([], marks, review.sight, [], m, review.director)
        self.assertEqual(questions["questions"][0]["answer"], [["药房", "07"], ["候车厅", "02"]])


class ExposureBoundaries(unittest.TestCase):
    def test_one_frame_chat_keeps_source_nanoseconds_but_cuts_on_physics(self):
        review = ledger(samples())
        review.frames["labels"][4, 0] = "chat"
        review.sight["actor_pixels"][4:6, 0] = [25, 400]
        review.sight["stamp_ns"][4:6] -= 1
        event, = review.events([])
        self.assertEqual(event["command_s"], .5)
        self.assertEqual(event["physical_onset_s"], .5)
        self.assertEqual(event["first_visible_s"], .5)
        self.assertEqual(event["support_pixels"], 25)
        self.assertEqual(event["visible_source_stamp_ns"], 499_999_999)
        self.assertTrue(event["visible_evidence_ref"].endswith("@499999999"))
        self.assertTrue(event["end_exclusive"])
        self.assertEqual(event["end_s"], .6)
        review.sight["actor_pixels"][4, 0] = 24
        event, = review.events([])
        self.assertIsNone(event["first_visible_s"])
        self.assertIsNone(event["visible_source_stamp_ns"])

    def test_decision_cannot_be_seen_in_already_finished_physics_step(self):
        review = ledger(samples())
        review.frames["labels"][5:8, 0] = "block"
        review.sight["actor_pixels"][4, 0] = 100
        event, = review.events([command("block")])
        self.assertEqual(event["physical_onset_s"], .505)
        self.assertEqual(event["end_s"], .9)
        self.assertIsNone(event["first_visible_s"])

    def test_next_command_does_not_erase_previous_observed_chat(self):
        review = ledger(samples())
        review.frames["labels"][4, 0] = "chat"
        review.frames["labels"][6:9, 0] = "chat"
        cmd = dict(command("chat"), sim_time_s=.605)
        first, second = review.events([cmd])
        self.assertEqual((first["physical_onset_s"], first["end_s"]), (.5, .6))
        self.assertEqual((second["physical_onset_s"], second["end_s"]), (.61, 1.))

    def test_final_frame_distinguishes_truncation_and_new_state(self):
        review = ledger(samples())
        review.frames["labels"][-4:, 0] = "queue_wait"
        review.sight["actor_pixels"][-1, 0] = 25
        event, = review.events([])
        self.assertFalse(event["end_exclusive"])
        self.assertEqual((event["first_visible_s"], event["end_s"]), (4., 4.))
        review.frames["labels"][-1, 0] = "going"
        event, = review.events([])
        self.assertTrue(event["end_exclusive"])
        self.assertIsNone(event["first_visible_s"])

    def test_first_standing_frame_cannot_certify_earlier_fall(self):
        m = samples()
        m["bodies"][159:499, 0, :, 2] = [.2, .5]
        review = ledger(m)
        review.sight["stamp_ns"][[7, 24]] -= 1
        review.sight["head_pixels"][24, 0] = 28
        event, = review.events([command("person_fall")])
        self.assertEqual(event["end_s"], 2.5)
        self.assertIsNone(event["first_visible_s"])
        review.sight["head_pixels"][7, 0] = 25
        event, = review.events([command("person_fall")])
        self.assertEqual(event["first_visible_s"], .8)
        self.assertEqual(event["outcome_first_visible_s"], 2.5)
        self.assertEqual(event["outcome_source_stamp_ns"], 2_499_999_999)

    def test_no_exposure_cannot_support_visibility(self):
        review = ledger(samples())
        review.frames["labels"][-1, 0] = "chat"
        review.sight["stamp_ns"][-1] = -1
        review.sight["actor_pixels"][-1, 0] = 1000
        event, = review.events([])
        self.assertIsNone(event["first_visible_s"])

    def test_lift_step_does_not_count_as_earlier_bag_sighting(self):
        m = samples()
        m["robot"][250:500, 0] = 9.
        sight = ledger(m).sight
        sight["prop_pixels"][9, 0] = 30
        sight["stamp_ns"][9] -= 1
        sight["clear_pixels"][26, 0] = 25
        event = dict(event_id="r", kind="third_party_pickup", prop_index=0, physical_onset_s=1., departure_s=2.)
        report, = revisit([event], m, sight)
        self.assertTrue(report["returned"])
        self.assertIsNone(report["first_bag_visible_s"])
        self.assertFalse(report["change_observable"])
        self.assertIsNone(report["return_evidence"])
        self.assertEqual(report["independent_return_evidence"]["basis"], "clear_pixels")
        self.assertEqual(report["independent_return_evidence"]["pixels"], 25)

    def test_alarm_at_transition_is_not_assigned_to_previous_negative(self):
        event = dict(event_id="g", ground_truth_category="hard_negative_benign",
                     first_unoccluded_visible_s=.3, end_s=.5, end_exclusive=True)
        reports = [dict(category="critical_medical", sim_time_s=t) for t in (.499999999, .5)]
        result = alarms([event], reports, 2.)
        self.assertEqual([v["coincident_negatives"] for v in result["false_alarms"]], [["g"], []])


class TargetAndDiagnosticEvidence(unittest.TestCase):
    def fall(self, has_head=True):
        motion = samples()
        motion["bodies"][159:499, 0, :, 2] = [.2, .5]
        review = ledger(motion)
        review.sight["actor_pixels"][6:10, 0] = [501, 24, 25, 380]
        review.sight["stamp_ns"][8] -= 1
        if has_head:
            review.sight["head_pixels"][13:15, 0] = [24, 32]
            review.sight["actor_pixels"][14, 0] = 320
        event, = review.events([command("person_fall")])
        return review, event

    def test_partial_body_precedes_diagnostic_head_without_backdating(self):
        _, event = self.fall()
        self.assertEqual(event["physical_onset_s"], .8)
        self.assertEqual((event["target_region"], event["diagnostic_region"]), ("actor", "head"))
        self.assertEqual(event["first_target_visible_s"], .9)
        self.assertEqual(event["target_source_stamp_ns"], 899_999_999)
        self.assertTrue(event["target_visible_evidence_ref"].endswith("@899999999"))
        self.assertEqual(event["target_support_pixels"], 25)
        self.assertEqual(event["support_pixels"], 32)
        for key in ("first_visible_s", "first_unoccluded_visible_s", "first_diagnostic_visible_s"):
            self.assertEqual(event[key], 1.5)
        validate_visibility(event)

    def test_early_alarm_kept_separate_and_later_timely_report_scores(self):
        _, event = self.fall()
        reports = [dict(category="critical_medical", sim_time_s=t) for t in (.85, .9, 1.8, 1.9)]
        checks = alarms([event], reports, 4.)
        self.assertEqual((checks["true_positive"], checks["false_positive"], checks["false_negative"]), (1, 3, 0))
        self.assertEqual(checks["reports_while_target_only"], 1)
        self.assertEqual(event["first_reported_s"], 1.8)
        before, partial, duplicate = checks["false_alarms"]
        self.assertFalse(before["target_only_candidates"])
        self.assertFalse(duplicate["target_only_candidates"])
        candidate, = partial["target_only_candidates"]
        self.assertAlmostEqual(candidate["until_diagnostic_s"], .6)
        match, = checks["matched"]
        self.assertAlmostEqual(match["from_target_visibility_s"], .9)
        self.assertAlmostEqual(match["from_diagnostic_visibility_s"], .3)
        self.assertAlmostEqual(match["from_visibility_s"], .3)
        self.assertAlmostEqual(match["from_physics_s"], 1.)
        self.assertAlmostEqual(checks["latency_s"]["from_target_visibility_s"]["median"], .9)

    def test_target_only_alarm_does_not_discharge_later_miss(self):
        _, event = self.fall()
        outcome = alarms([event], [dict(category="critical_medical", sim_time_s=1.)], 4.)
        self.assertEqual(outcome["false_negative"], 1)
        self.assertEqual(outcome["false_positive"], 1)
        self.assertIsNone(event["first_reported_s"])

    def test_partial_only_unknown_not_required_as_confirmed_memory(self):
        review, event = self.fall(has_head=False)
        self.assertEqual(event["visibility"], "no_depth_evidence")
        self.assertEqual(event["first_target_visible_s"], .9)
        self.assertIsNone(event["first_diagnostic_visible_s"])
        self.assertIsNone(event["first_unoccluded_visible_s"])
        self.assertIsNone(event["visible_source_stamp_ns"])
        checks = alarms([event], [dict(category="critical_medical", sim_time_s=1.)], 4.)
        self.assertEqual((checks["visible_positives"], checks["reports_while_target_only"]), (0, 1))
        self.assertIsNone(checks["false_alarms"][0]["target_only_candidates"][0]["until_diagnostic_s"])
        private = sheet([event], [], review.sight, [], review.motion, review.director)
        calm = sheet([], [], review.sight, [], review.motion, review.director)
        self.assertEqual(prompts(private), prompts(calm))
        self.assertEqual(private["target_only_counts"], {"critical_medical": 1})
        self.assertEqual(private["questions"][1]["answer"], 0)
        self.assertEqual(private["questions"][-1]["answer"], [])
        _, diagnosis = self.fall()
        confirmed = sheet([diagnosis], [], review.sight, [], review.motion, review.director)
        self.assertEqual(prompts(confirmed), prompts(calm))
        self.assertEqual(confirmed["questions"][-1]["answer"], [True])

    def test_actor_and_bag_must_both_meet_threshold_in_same_image(self):
        m = samples()
        m["props"][149:, 0, 2] += .12
        m["props"][249:, 0, 0] += .9
        review = ledger(m)
        review.sight["actor_pixels"][7:10, 1] = [90, 24, 38]
        review.sight["prop_pixels"][7:10, 0] = [24, 90, 31]
        event, = review.events([command("third_party_pickup", 1, 0)])
        self.assertEqual(event["first_target_visible_s"], 1.)
        self.assertEqual(event["first_diagnostic_visible_s"], 1.)
        self.assertEqual((event["target_support_pixels"], event["support_pixels"]), (31, 31))
        self.assertEqual((event["target_region"], event["diagnostic_region"]), ("actor_and_prop", "actor_and_prop"))
        self.assertEqual(event["movability"], "unknown")

    def test_inconsistent_evidence_rejected_and_four_d_fields_preserved(self):
        _, event = self.fall()
        for bad in [dict(first_target_visible_s=None), dict(first_target_visible_s=1.8),
                    dict(first_diagnostic_visible_s=1.2), dict(target_source_stamp_ns=899_999_998),
                    dict(visible_source_stamp_ns=None)]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                validate_visibility(dict(event, **bad))
        self.assertEqual(event["sim_time_s"], event["physical_onset_s"])
        self.assertEqual(len(event["xyz_m"]), 3)
        self.assertEqual((event["movability"], event["optical_trust"], event["ghost_kind"]),
                         ("dynamic_agent", "solid", None))
        self.assertEqual((event["floor_id"], event["room_id"], event["severity"]), (0, "hospital_lobby", "critical"))
        root = Path(__file__).resolve().parents[2] / "configs/simulation/street"
        original, living = [json.loads((root / name).read_text(encoding="utf-8"))["properties"]
                            for name in ("curation.schema.json", "living_event.schema.json")]
        for key in ("movability", "optical_trust", "ghost_kind", "severity"):
            self.assertEqual(living[key]["enum"], original[key]["enum"])


class ObjectPermanence(unittest.TestCase):
    def patrol(self, pick="third_party_pickup", prior=True):
        m = samples()
        m["robot"][175:500, 0] = 9.
        review = ledger(m)
        rows = [command("bench_bag")]
        if pick:
            m["props"][199:, 0, 2] += .12
            m["props"][399:, 0, 0] += .9
            rows.append(command(pick, 1 if pick == "third_party_pickup" else 0, 0))
        sight = review.sight
        sight["prop_pixels"][6, 0] = 25
        if prior:
            sight["actor_pixels"][6, 0] = 25
        sight["clear_pixels"][26, 0] = 25
        sight["stamp_ns"][26] -= 1
        return review, rows

    @staticmethod
    def assess(review, rows):
        events = review.events(rows)
        checks = revisit(events, review.motion, review.sight)
        qa = sheet(events, [], review.sight, checks, review.motion, review.director)
        return events, checks[0], qa

    def test_unseen_take_still_allows_change_but_never_identity(self):
        review, rows = self.patrol(prior=False)
        events, check, qa = self.assess(review, rows)
        self.assertTrue(all(e["first_visible_s"] is None for e in events))
        self.assertEqual(alarms(events, [], 4.)["false_negative"], 0)
        self.assertEqual(check["comparison"], "cleared")
        self.assertEqual(check["returned_s"], 2.505)
        self.assertEqual(check["first_evidence"]["pixels"], 25)
        self.assertEqual(check["return_evidence"]["basis"], "clear_pixels")
        self.assertEqual(check["return_evidence"]["source_stamp_ns"], 2699999999)
        self.assertEqual(check["return_evidence"]["sim_time_s"], 2.7)
        change, owner = qa["questions"][8:10]
        self.assertIs(change["answer"], True)
        self.assertEqual(change["evidence_refs"], ["sensors#/dynanav/depth@700000000",
                                                    "sensors#/dynanav/depth@2699999999"])
        self.assertFalse(owner["scorable"])
        self.assertIsNone(owner["answer"])
        self.assertEqual(qa["questions"][1]["answer"], 0)
        self.assertIn("q009", grade(qa, {"q009": False})["incorrect"])
        scored = grade(qa, {"q009": True, "q010": 42})
        self.assertEqual(scored["correct"], ["q009"])
        self.assertIn("q010", scored["excluded"])
        self.assertNotIn("q010", scored["incorrect"])

    def test_before_departure_then_staying_near_is_not_revisit(self):
        review, rows = self.patrol()
        review.motion["robot"][300:500, 0] = 0.
        _, check, qa = self.assess(review, rows)
        self.assertFalse(check["returned"])
        self.assertFalse(check["presence_comparable"])
        self.assertIsNone(qa["questions"][8]["answer"])
        self.assertIn("q009", grade(qa, {})["excluded"])
        self.assertNotIn("q009", grade(qa, {})["missing"])

    def test_first_visit_after_lift_is_not_revisit(self):
        review, rows = self.patrol()
        review.motion["robot"][:220, 0] = 9.
        review.motion["robot"][220:260, 0] = 0.
        _, check, _ = self.assess(review, rows)
        self.assertFalse(check["returned"])
        self.assertIsNone(check["first_near_s"])
        self.assertIsNone(check["first_evidence"])

    def test_return_without_clear_view_or_with_far_rays_is_inconclusive(self):
        for distance, stamp, pixels in ((9., 2700000000, 25), (0., -1, 25), (0., 2700000000, 24)):
            with self.subTest(distance=distance, stamp=stamp, pixels=pixels):
                review, rows = self.patrol()
                review.motion["robot"][525:, 0] = distance
                review.sight["stamp_ns"][26] = stamp
                review.sight["clear_pixels"][26, 0] = pixels
                _, check, qa = self.assess(review, rows)
                self.assertTrue(check["returned"])
                self.assertEqual(check["comparison"], "unknown")
                self.assertFalse(qa["questions"][8]["scorable"])

    def test_static_bag_verified_twice_is_negative_even_with_stray_clear_pixels(self):
        review, rows = self.patrol(pick=None)
        review.sight["prop_pixels"][26, 0] = 25
        _, check, qa = self.assess(review, rows)
        self.assertEqual(check["comparison"], "still_present")
        self.assertEqual(check["first_verified_occupied_s"], 2.7)
        self.assertFalse(check["change_observable"])
        self.assertIs(qa["questions"][8]["answer"], False)
        self.assertEqual(grade(qa, {"q009": False})["correct"], ["q009"])

    def test_identity_needs_prior_pair_and_pre_departure_take(self):
        for pick, actor in (("own_pickup", 0), ("third_party_pickup", 1)):
            with self.subTest(kind=pick):
                review, rows = self.patrol(pick=pick, prior=False)
                review.sight["actor_pixels"][12, actor] = 25
                review.sight["prop_pixels"][12, 0] = 100
                events, _, qa = self.assess(review, rows)
                self.assertFalse(qa["questions"][9]["scorable"])
                self.assertEqual(qa["observed_routine_counts"]["取包（归属未确认）"], 1)
                self.assertEqual(qa["questions"][1]["answer"], 0)
                self.assertEqual(alarms(events, [], 4.)["false_negative"], actor)
                review.sight["actor_pixels"][6, 0] = 25
                events, _, supported = self.assess(review, rows)
                self.assertEqual(supported["questions"][9]["answer"], 1-actor)
                self.assertEqual(supported["questions"][1]["answer"], actor)
                self.assertEqual(supported["pickup_associations"], {events[1]["event_id"]: events[0]["event_id"]})
                review.sight["prop_pixels"][12, 0] = 0
                review.sight["actor_pixels"][19, actor] = 25
                review.sight["prop_pixels"][19, 0] = 100
                _, _, carrying = self.assess(review, rows)
                self.assertFalse(carrying["questions"][9]["scorable"])
                self.assertEqual(list(carrying["unresolved_pickups"].values()), ["carry_only"])
                self.assertEqual(carrying["questions"][1]["answer"], 0)


class ScoringIsolation(unittest.TestCase):
    def test_fixed_prompts_have_no_dependency_on_private_fields(self):
        corrupted = {"questions": [dict(id="secret", question="查看私卷", answer="泄漏", evidence_refs=["secret"])]}
        self.assertEqual(prompts(corrupted), prompts())
        self.assertEqual(len(prompts()), 12)
        self.assertNotIn("secret", json.dumps(prompts(corrupted)))
        self.assertTrue(all(set(q) == {"id", "question"} for q in prompts()))
        result = grade({"questions": [dict(id="a", answer=None, scorable=False)]}, {})
        self.assertIsNone(result["accuracy"])
        self.assertEqual(result["graded_questions"], 0)

    def test_private_file_and_link_rejected_submission_snapshot_hashes_original_bytes(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder).resolve()
            hidden = root / "run" / "private" / "score"
            hidden.mkdir(parents=True)
            source = hidden / "qa.json"
            source.write_text("{}", encoding="utf-8")
            submission = root / "run" / "answers.json"
            submission.symlink_to(source)
            for path in (source, submission):
                with self.assertRaises(ValueError):
                    read_submission(root, path, dict)
            reports = root / "reports.json"
            data = b'[{"category":"critical_medical","sim_time_s":1.2}]\n'
            reports.write_bytes(data)
            payload, path, digest = read_submission(root, reports, list)
            reports.write_bytes(b"null")
            self.assertEqual(digest, hashlib.sha256(data).hexdigest())
            self.assertEqual(path, str(reports))
            self.assertEqual(payload[0]["sim_time_s"], 1.2)
            with self.assertRaises(ValueError):
                read_submission(root, reports, list)

    def test_same_timestamp_repeat_cannot_consume_another_concurrent_event(self):
        event = dict(event_id="a", ground_truth_category="critical_medical", first_unoccluded_visible_s=1.,
                     physical_onset_s=.8, first_target_visible_s=.9, end_s=2., end_exclusive=True)
        events = [event, dict(event, event_id="b")]
        reports = [dict(category="critical_medical", sim_time_s=t) for t in (7.01, 1.5, .9, 1.5, .82)]
        checks = alarms(events, reports, 8.)
        self.assertEqual((checks["true_positive"], checks["false_positive"], checks["missed_ids"]), (1, 4, ["b"]))
        self.assertEqual(checks["false_alarm_reasons"], {"duplicate": 1, "target_only": 1, "not_yet_visible": 1,
                                                          "late": 1})
        self.assertEqual(event["first_reported_s"], 1.5)
        cutoff = [dict(category="critical_medical", sim_time_s=2.)]
        self.assertEqual(alarms(events, cutoff, 8., grace_s=0.)["true_positive"], 0)
        self.assertIsNone(event["first_reported_s"])

    def test_helper_must_share_a_frame_with_patient(self):
        review, patient = TargetAndDiagnosticEvidence().fall()
        review.motion["bodies"][159:499, 1, 1, 2] = .96
        review.sight["actor_pixels"][12, 1] = 64
        helper, = review.events([command("assistance", 1, 0)])

        def scored():
            return sheet([patient, helper], [], review.sight, [], review.motion, review.director)["questions"][7]

        self.assertFalse(scored()["scorable"])
        review.sight["actor_pixels"][14, 1] = 64
        self.assertEqual(scored()["answer"], ["蓝色外套"])
        self.assertIn("sensors#/dynanav/depth@1500000000", scored()["evidence_refs"])

    def test_head_without_clothing_or_recovery_does_not_force_an_answer(self):
        m = samples()
        m["bodies"][159:499, 0, :, 2] = [.2, .5]
        review = ledger(m)
        review.sight["head_pixels"][15, 0] = 25
        review.sight["actor_pixels"][15, 0] = 48
        events = review.events([command("person_fall")])
        qa = sheet(events, [], review.sight, [], m, review.director)
        self.assertEqual(qa["questions"][1]["answer"], 1)
        self.assertEqual(qa["questions"][5]["answer"], [None])
        self.assertEqual(qa["questions"][6]["answer"], [None])
        self.assertTrue({"q006", "q007", "q008"} <= set(grade(qa, {})["excluded"]))
        review.sight["head_pixels"][24, 0] = 25
        events = review.events([command("person_fall")])
        recovered = sheet(events, [], review.sight, [], m, review.director)
        self.assertTrue(recovered["questions"][6]["scorable"])
        self.assertIn("sensors#/dynanav/depth@2500000000", recovered["questions"][6]["evidence_refs"])

    def test_no_exposure_excludes_sign_and_its_peak(self):
        review = ledger(samples())
        review.sight["sign_pixels"] = np.zeros((40, 2), int)
        review.sight["sign_pixels"][0, :] = 500
        review.sight["sign_pixels"][1, 0] = 26
        review.sight["stamp_ns"][0] = -1
        signs = [dict(text="门诊", number="12"), dict(text="药房", number="15")]
        qa = sheet([], signs, review.sight, [], review.motion, review.director)
        self.assertEqual(qa["questions"][0]["answer"], [["门诊", "12"]])
        self.assertEqual(qa["signs"][0]["peak_pixels"], 26)
