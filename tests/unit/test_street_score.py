"""核验私有离线轨迹的原点、时间边界和来源身份。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.backend.evaluation import TruthTrajectory
from embodied_navigation.simulation.street.native_score import dense_score, verified_replay_source, score_group, synced_truth


class StreetScoreTests(unittest.TestCase):
    def test_dense_trace_preserves_both_stages_updates_and_shared_reference(self):
        seconds = np.arange(12, dtype=float)
        truth = TruthTrajectory(seconds, np.zeros((12, 3)), Rotation.identity(12))
        raw = np.tile(np.eye(4), (12, 1, 1))
        ticks = (seconds * 10**9).astype("i8").tolist()
        raw[:, 0, 3] += 4.
        moved = raw.copy()
        moved[:, 0, 3] += .1
        a = (ticks, dict(post_vio=raw, lio=moved), [True]*12)
        b = (ticks, dict(post_vio=moved, lio=raw), [True]*11+[False])
        with TemporaryDirectory() as name:
            out = Path(name)
            result = dense_score(out/"dense", truth, a, b, [0., 0., 0.])
            self.assertEqual(result["initial_reference"], "online_post_vio")
            self.assertEqual(result["changed_updates_ns"], [ticks[-1]])
            self.assertEqual(result["matched"], len(ticks))
            self.assertAlmostEqual(result["stages"]["post_vio"]["ate_delta_m"], .1)
            self.assertAlmostEqual(result["stages"]["lio"]["ate_delta_m"], -.1)
            self.assertAlmostEqual(result["stages"]["post_vio"]["pairwise_base"]["translation_m"]["rmse"], .1)
            self.assertEqual(result["stages"]["post_vio"]["aoe_delta_deg"], 0.)
            for corrupted in (ticks[1:], ticks + [ticks[-1]+1], [1]+ticks[1:], [0]+ticks[:-1]):
                with self.assertRaises(ValueError):
                    dense_score(out/"other", truth, (corrupted, *a[1:]), b, [0., 0., 0.])

    def test_mount_and_shared_initial_alignment_preserve_late_error(self):
        t = np.arange(11, dtype=float)
        rotation = Rotation.from_euler("z", t / 3)
        positions = np.column_stack((0.1 * t, 0.2 * t, 0.05 * t))
        truth = TruthTrajectory(t, positions, rotation)
        mount = np.array([0.12, 0.05, -0.04])
        raw = truth.interpolate(t)
        raw[:, :3, 3] += rotation.apply(mount) + [0.3, -0.2, 1.5]
        late = raw.copy()
        late[-1, 0, 3] += 0.2
        offset = raw.copy()
        offset[:, 1, 3] -= 0.4
        with TemporaryDirectory() as tmp:
            out = Path(tmp) / "private"
            result = score_group(out, truth, t * 10**9, dict(lio=raw, post=offset, delayed=late), mount)
            self.assertEqual(result["aligned_samples"], 6)
            metrics = result["metrics"]
            self.assertLess(metrics["lio"]["ate_3d_m"]["rmse"], 1e-12)
            self.assertAlmostEqual(metrics["post"]["ate_3d_m"]["rmse"], 0.4)
            self.assertAlmostEqual(metrics["delayed"]["ate_3d_m"]["rmse"], 0.2 / np.sqrt(len(t)))
            self.assertAlmostEqual(metrics["delayed"]["endpoint_translation_err_m"], 0.2)
            self.assertEqual(len((out / "truth.tum").read_text().splitlines()), len(t))
            with np.load(out / "lio.npz") as log:
                np.testing.assert_array_equal(log["stamp_ns"], t * 10**9)
                np.testing.assert_allclose(log["aligned_base"][:, :3, 3], positions, atol=1e-12)
                np.testing.assert_array_equal(log["raw_imu"], raw)

    def test_strict_observation_bounds(self):
        truth = TruthTrajectory(np.array([1.0, 2.0]), np.zeros((2, 3)), Rotation.identity(2))
        with TemporaryDirectory() as tmp:
            for ticks in ([], [999999999], [2000000001], [1000000000] * 2, [2000000000, 1000000000]):
                with self.subTest(ticks=ticks), self.assertRaises(ValueError):
                    score_group(Path(tmp) / "private", truth, ticks, {"lio": [np.eye(4)]}, [0, 0, 0])

    def test_reject_truth_gaps_and_shift_with_identical_count(self):
        imu = dict(received=3, first_ns=20000000, last_ns=30000001)
        with TemporaryDirectory() as tmp:
            stream = Path(tmp) / "truth.jsonl"
            def save(stamps):
                stream.write_text("".join(json.dumps(dict(time=t, position=[0, 0, 0],
                                                           quat_wxyz=[1, 0, 0, 0])) + "\n" for t in stamps))

            save([0.02, 0.025, 0.03])
            self.assertEqual(len(synced_truth(stream, imu).stamps_s), 3)
            for stamps in ([0.02, 0.03], [0.02, 0.024, 0.03], [0.025, 0.03, 0.035]):
                save(stamps)
                with self.assertRaises(ValueError):
                    synced_truth(stream, imu)

    def test_replay_requires_matching_sealed_source(self):
        with TemporaryDirectory() as tmp:
            runs = Path(tmp).resolve()
            src, play = runs / "native", runs / "play"
            src.mkdir()
            play.mkdir()
            (src / "manifest.json").write_text(json.dumps(dict(status="recorded", commit="capture")))
            (src / "audit.json").write_text(json.dumps(dict(complete=True, files={"bag": "digest"})))
            valid = dict(status="replayed", fast_livo_complete_scan=True, source_commit="capture",
                         source_bag="native/sensors", files={"bag": "digest"})
            receipt = play / "manifest.json"
            receipt.write_text(json.dumps(valid))
            self.assertEqual(verified_replay_source(play, runs)[0], src)
            for change in (dict(status="incomplete"), dict(fast_livo_complete_scan=False),
                           dict(source_commit="other"), dict(source_bag="../native/sensors"),
                           dict(source_bag="native/private"), dict(files={"bag": "other"})):
                receipt.write_text(json.dumps(dict(valid, **change)))
                with self.assertRaises(ValueError):
                    verified_replay_source(play, runs)
