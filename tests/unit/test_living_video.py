"""离线人审视频的共时性、机位选择与复播流完整性。"""

from io import BytesIO
import struct
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.simulation.street.rtx_audit import DEPTH, LIDAR, RGB
from embodied_navigation.visualization.living_panel import notes as _notes, peak as _peak
from embodied_navigation.visualization.living_shots import cameras, highlights
from embodied_navigation.visualization.living_video import common_indices, same_steps, spectator_image


def samples(topics):
    for i, (name, ns) in enumerate(topics):
        stamp = SimpleNamespace(sec=0, nanosec=ns)
        yield name, SimpleNamespace(header=SimpleNamespace(stamp=stamp)), i


class FramePairingTests(unittest.TestCase):
    def test_interleaved_exact_color_depth_and_quantized_scan_start(self):
        t = 100_000_000
        steps = np.arange(20_000_000, 3*t, 5_000_000)
        stream = samples([(RGB, t-1), (RGB, t*2), (DEPTH, t-1), (LIDAR, t), (LIDAR, t*2), (DEPTH, t*2)])
        result = list(same_steps(stream, steps, t, 2*t))
        self.assertEqual([stamp for stamp, _ in result], [t, 2*t])
        self.assertEqual(result[0][1][RGB].header.stamp.nanosec, t-1)

    def test_no_nearest_neighbour_fallback(self):
        t = 100_000_000
        steps = np.arange(20_000_000, 3*t, 5_000_000)
        for color, depth, laser in [(t, t-1, t), (t, t, t+2), (t, t, t+5_000_000)]:
            with self.subTest(laser=laser), self.assertRaises(ValueError):
                stream = samples([(RGB, color), (DEPTH, depth), (LIDAR, laser)])
                list(same_steps(stream, steps, t, 2*t))

    def test_unfinished_scan_and_missing_physics_frame(self):
        t = 100_000_000
        audit = {"stamps": {name: dict(first_ns=t, last_ns=last)
                            for name, last in ((RGB, 4*t), (DEPTH, 4*t), (LIDAR, 3*t))}}
        times = np.arange(1, 6) / 10
        self.assertEqual(common_indices(times, audit, 0., None).tolist(), [0, 1, 2])
        self.assertEqual(common_indices(times, audit, .2, .3).tolist(), [1])
        with self.assertRaises(ValueError):
            common_indices(times[[0, 1, 3]], audit, 0., .4)

    def test_wrong_pose_or_truncated_pixels_rejected(self):
        stream = struct.pack("<qq", 0, 100_000_000)
        for i, t in [(1, 100_000_000), (0, 200_000_000), (0, 100_000_000)]:
            with self.subTest(i=i, t=t), self.assertRaises(ValueError):
                spectator_image(BytesIO(stream), i, t)


class ShotTests(unittest.TestCase):
    def test_partial_view_is_not_hidden_or_upgraded_before_confirmation(self):
        row = dict(kind="person_fall", ground_truth_category="critical_medical", index=2,
                   physical_onset_s=4., first_target_visible_s=5., first_unoccluded_visible_s=9.,
                   end_s=18., outcome="已起身站稳")
        self.assertIn("尚无", _notes(row, [], 4., [])[2])
        detail = _notes(row, [], 5., [])[2]
        self.assertIn("局部可见 5.00", detail)
        self.assertIn("证据不足", detail)
        self.assertNotIn("9.00", detail)
        self.assertIn("前视首见 9.00", _notes(row, [], 9., [])[2])

    def test_review_never_preannounces_resolution(self):
        row = dict(kind="person_fall", ground_truth_category="critical_medical", index=2,
                   physical_onset_s=4., first_unoccluded_visible_s=9., end_s=18., outcome="已起身站稳")
        _, title, hint, _ = _notes(row, ["kneel_check"], 8., [])
        self.assertNotIn("站稳", title)
        self.assertIn("尚无", hint)
        _, title, hint, _ = _notes(row, [], 18., [])
        self.assertIn("已起身站稳", title)
        self.assertNotIn("离开", title)
        self.assertIn("9.00", hint)

    def test_revisit_and_phase_have_distinct_evidence(self):
        trail = [dict(returned_s=90., first_bag_visible_s=13., first_verified_clear_s=92.)]
        self.assertNotIn("移走", _notes(None, [], 90., trail)[1])
        self.assertIn("移走", _notes(None, [], 92., trail)[1])
        self.assertIn("13.00", _notes(None, [], 92., trail)[2])
        self.assertEqual(_peak(dict(peak_offsets_ms=[-10, -5])), "-10/-5 ms")

    def test_revisit_shows_no_future_or_implied_initial_evidence(self):
        row = dict(returned_s=11., first_bag_visible_s=None, first_verified_clear_s=None,
                   independent_return_evidence=dict(sim_time_s=12., basis="clear_pixels"))
        early = _notes(None, [], 11., [row])
        self.assertIn("首访未看清", early[2])
        self.assertNotIn("为空", early[2])
        later = _notes(None, [], 12., [row])
        self.assertIn("为空", later[2])
        self.assertNotIn("移走", later[1])
        row.update(first_bag_visible_s=.1, first_verified_occupied_s=12.)
        self.assertIn("仍在", _notes(None, [], 12., [row])[1])

    def test_priority_keeps_fall_even_when_unseen_from_front(self):
        times = np.arange(200) / 10
        robot = np.zeros((len(times), 7))
        regular = dict(kind="shoe", xyz_m=[1., 0., 0.], physical_onset_s=5.)
        accident = dict(kind="person_fall", xyz_m=[16., 0., 0.], physical_onset_s=6., end_s=15.,
                        first_unoccluded_visible_s=None)
        ids = highlights(times, robot, [regular, accident])
        self.assertEqual(int(ids[0]), -1)
        self.assertTrue(np.all(ids[60:160] == 1))

    def test_stable_track_avoids_view_blocking_facade(self):
        n = 10
        robot = np.tile([0., 0., .34, 0., 0., 0., 1.], (n, 1))
        frames = {"times": np.arange(n)/10, "robot": robot, "bodies": np.zeros((n, 1, 1, 7))}
        facts = {"sight": [[[-4., -.5, .0], [-2., .5, 5.]]]}
        eye, target, event, side = cameras(frames, {"parts": ["Head"]}, facts, [], True)
        self.assertTrue(np.all(event == -1))
        self.assertTrue(np.all(side == side[0]))
        self.assertTrue(np.all(eye[:, 2] <= 2.52))
        self.assertTrue(np.all(abs(eye[:, 1]) > .5))
        self.assertTrue(np.all(target[:, 0] > 0.))

    def test_revisit_highlight_follows_real_prop_without_moving_source(self):
        n = 45
        t = np.arange(n) / 10
        root = np.zeros((n, 1, 3))
        props = np.zeros((n, 1, 7))
        props[:, 0, 0] = np.linspace(0., 1., n)
        bodies = np.zeros((n, 1, 1, 7))
        bodies[:, 0, 0, 2] = 1.5
        frames = {"times": t, "robot": np.tile([12., 0., .3, 0., 0., 0., 1.], (n, 1)),
                  "root": root, "props": props, "bodies": bodies}
        director = {"parts": ["Head"], "props": [{"owner": 1, "kind": "bag"}]}
        event = dict(kind="third_party_pickup", physical_onset_s=2., index=0, subject=1, xyz_m=[0., 0., .7])
        _, aim, selected, _ = cameras(frames, director, {"sight": []}, [event], False)
        self.assertTrue(np.all(selected == 0))
        self.assertGreater(aim[-1, 0] - aim[0, 0], .3)
        self.assertTrue(np.all(root == 0.))
