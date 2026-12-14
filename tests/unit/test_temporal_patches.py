"""留一帧纹理一致性及遮挡、曝光和运动边界。"""

from dataclasses import replace
import unittest

import numpy as np

from embodied_navigation.localization_mapping.temporal_patches.replay import HeldOutDepth
from embodied_navigation.localization_mapping.temporal_patches.synthetic import observations
from embodied_navigation.localization_mapping.temporal_patches.window import PatchWindow, make_frame


class TemporalPatchTests(unittest.TestCase):
    def run_window(self, case, speed=0):
        window = PatchWindow()
        frames = list(observations(case, speed, seed=12))
        for frame in frames[:6]:
            self.assertIsNone(window.push(frame))
        row = window.push(frames[6])
        self.assertEqual(row.stamp_ns, frames[3].visual.stamp_ns)
        self.assertEqual(row.available_ns, frames[6].visual.stamp_ns)
        return row

    def test_static_texture_survives_camera_motion_and_exposure(self):
        for speed in (0, 2):
            row = self.run_window("stationary", speed)
            self.assertEqual(row.geometry.tolist(), ["support"])
            self.assertEqual(row.texture.tolist(), ["support"])

    def test_tangential_motion_despite_consistent_depth(self):
        for speed in (0, 2):
            row = self.run_window("tangential", speed)
            self.assertEqual(row.geometry.tolist(), ["support"])
            self.assertEqual(row.texture.tolist(), ["anomaly"])

    def test_hidden_or_missing_is_not_a_contradiction(self):
        for case in ("occluded", "missing"):
            row = self.run_window(case, 2)
            self.assertEqual(row.geometry.tolist(), ["unknown"])
            self.assertEqual(row.texture.tolist(), ["unknown"])
            self.assertEqual(row.occluded[0], 6 if case == "occluded" else 0)
            self.assertEqual(row.missing[0], 6 if case == "missing" else 0)

    def test_transient_depth_does_not_match_background_texture(self):
        row = self.run_window("transient", 2)
        self.assertEqual(row.geometry.tolist(), ["anomaly"])
        self.assertEqual(row.texture.tolist(), ["unknown"])

    def test_no_fabricated_evidence_from_weak_or_repeated_textures(self):
        self.assertEqual(len(self.run_window("untextured").points_world), 0)
        self.assertEqual(self.run_window("repeated").texture.tolist(), ["unknown"])

    def test_clock_jump_flushes_window(self):
        frames = list(observations("stationary", 0, 12))
        for gap in (0, -10, 500_000_000):
            window = PatchWindow()
            for frame in frames[:6]:
                window.push(frame)
            stamp = frames[5].visual.stamp_ns + gap
            trigger = replace(frames[6], visual=replace(frames[6].visual, stamp_ns=stamp))
            self.assertIsNone(window.push(trigger))
            self.assertEqual(len(window.frames), 1)

    def test_future_observations_never_modify_center(self):
        center = self.run_window("stationary")
        stale_foreground = list(observations("transient", 0, 12))[-1]
        check = HeldOutDepth()
        check.observe(stale_foreground, center)
        for i in range(1, 8):
            stamp = center.available_ns + i * 100_000_000
            frame = replace(stale_foreground, visual=replace(stale_foreground.visual, stamp_ns=stamp))
            self.assertEqual(check.counts, {})
            check.observe(frame, replace(center, stamp_ns=stamp - 300_000_000, available_ns=stamp))
        self.assertEqual(check.counts, {"support/support/anomaly": 1})
        self.assertEqual(center.geometry.tolist(), ["support"])
        self.assertEqual(center.texture.tolist(), ["support"])
        check.observe(frame, None)
        self.assertFalse(check.pending)

    def test_single_vote_per_world_voxel(self):
        frame = list(observations("stationary", 0, 12))[3]
        points = np.array([[0., 0., 3.1], [0.25, 0.25, 3.1], [-0.25, -0.25, 3.1]])
        result = make_frame(1, frame.visual.gray, frame.camera, np.eye(4), points)
        self.assertEqual(len(result.anchors), 2)
        self.assertEqual(set(np.floor(result.anchors[:, 0] / 0.5).astype(int)), {-1, 0})


if __name__ == "__main__":
    unittest.main()
