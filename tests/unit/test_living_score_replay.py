"""同戳比较只使用在线关键帧的整数纳秒，拒绝靠重拟合掩盖复播偏差。"""

from __future__ import annotations

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.backend.evaluation import TruthTrajectory
from embodied_navigation.simulation.street.native_score import matched_score, matching_indices
from embodied_navigation.simulation.street.rtx_audit import POST_VIO


class MatchedReplayTests(unittest.TestCase):
    def test_nanoseconds_are_not_rounded_or_intersected(self):
        online = [4_099_999_999, 6_100_000_000, 8_100_000_000]
        dense = [online[0], 5_100_000_000, online[1], 7_100_000_000, online[2], 9_100_000_000]
        np.testing.assert_array_equal(matching_indices(online, dense), [0, 2, 4])
        for ticks in ([], [online[0]+1, *dense[1:]], dense[:2]+dense[3:], dense[:-2],
                      dense+[dense[-1]], dense[::-1], list(map(float, dense))):
            with self.subTest(ticks=ticks), self.assertRaises(ValueError):
                matching_indices(online, ticks)
        for stamps in ([], online+online[-1:], online[::-1]):
            with self.subTest(stamps=stamps), self.assertRaises(ValueError):
                matching_indices(stamps, dense)

    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.native, self.replay, self.output = root / "native", root / "replay", root / "private"
        t = np.arange(11, dtype=float)
        self.ticks = t.astype(np.int64) * 10**9
        self.indices = np.array([0, 2, 4, 7, 9])
        self.mount = np.array([.11, .04, -.02])
        rotation = Rotation.from_euler("z", .2*t)
        self.truth = TruthTrajectory(t, np.column_stack((t/5, t/10, t/20)), rotation)
        trajectory = self.truth.interpolate(t)
        trajectory[:, :3, 3] += rotation.apply(self.mount) + [1., -3., .4]
        self.raw = trajectory[self.indices]
        self.poses = dict(lio=trajectory.copy(), post_vio=trajectory.copy())
        self.poses["post_vio"][:, 0, 3] += .02
        # 多出来的复播点故意偏离，不能混入同戳分数。
        self.poses["post_vio"][1, 0, 3] += 4.
        config = dict(post_vio_odometry_enabled=True,
                      post_vio_output_contract=dict(pose_source="livo_post_vio", state_stage="post_vio"))
        for folder, full in ((self.native, trajectory), (self.replay, self.poses["post_vio"])):
            target = folder / "observer/fastlivo_debug"
            target.mkdir(parents=True)
            (target.parent / "preflight.json").write_text(json.dumps(config), encoding="utf-8")
            log = np.zeros((len(t)*2, 7))
            log[:, 0] = np.repeat(t, 2)
            log[1::2, 4:7] = full[:, :3, 3]
            np.savetxt(target / "mat_out.txt", log, fmt="%.6g")
        (self.native / "capture").mkdir()
        (self.native / "capture/experiment.json").write_text(json.dumps(dict(odometry_topic=POST_VIO)),
                                                               encoding="utf-8")

    def review(self):
        return matched_score(self.output, self.truth, self.ticks[self.indices], self.raw, self.raw,
                             self.ticks, self.poses, self.mount, native=self.native, replay=self.replay)

    def test_one_common_alignment_preserves_mount_and_offset(self):
        result = self.review()
        self.assertTrue(result["comparable"])
        self.assertEqual((result["matched"], result["replay_total"], result["replay_only"]), (5, 11, 6))
        self.assertEqual(result["aligned_samples"], 3)
        self.assertEqual(result["initial_reference"], "input_odom")
        self.assertLess(result["metrics"]["input_odom"]["ate_3d_m"]["rmse"], 1.e-12)
        self.assertAlmostEqual(result["post_vio_minus_input_ate_rmse_m"], .02)
        self.assertAlmostEqual(result["pairwise_base"]["translation_m"]["rmse"], .02)
        self.assertLess(result["pairwise_base"]["rotation_deg"]["max"], 1.e-10)
        with np.load(self.output / "pairwise.npz") as data:
            np.testing.assert_array_equal(data["replay_index"], self.indices)
            np.testing.assert_array_equal(data["stamp_ns"], self.ticks[self.indices])
            np.testing.assert_allclose(data["err_3d_m"], .02, atol=1.e-12)

    def test_old_recording_without_proof_is_not_comparable(self):
        (self.native / "observer/fastlivo_debug/mat_out.txt").unlink()
        result = self.review()
        self.assertFalse(result["comparable"])
        self.assertIn("online_log", result["evidence"]["missing"])
        self.assertNotIn("metrics", result)
        self.assertFalse(self.output.exists())

    def test_wrong_pose_stage_is_not_comparable(self):
        self.poses["post_vio"] = self.poses["lio"].copy()
        result = self.review()
        self.assertFalse(result["comparable"])
        self.assertEqual(result["evidence"]["stage"], "replay")
        self.assertFalse(self.output.exists())

    def test_missing_frontend_contract_cannot_certify_pose_stage(self):
        (self.native / "observer/preflight.json").write_text("{}", encoding="utf-8")
        result = self.review()
        self.assertFalse(result["comparable"])
        self.assertEqual(result["evidence"]["stage"], "online")
        self.assertFalse(self.output.exists())
