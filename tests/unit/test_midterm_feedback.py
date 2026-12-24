"""有界窗、重锚滞回、三臂收据和两种时间口径的独立检查。"""

import json
from pathlib import Path
import shlex
import subprocess
import sys
import tempfile
import unittest

import numpy as np


ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "src/embodied_navigation/localization_mapping/midterm_map/native"
EXPERIMENT = ROOT / "experiments/slam-midterm-ba-frontend-feedback"


class WindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.binary = Path(scratch.name) / "window"
        flags = shlex.split(subprocess.check_output(["pkg-config", "--cflags", "eigen3"], text=True))
        subprocess.run(["g++", "-std=c++17", "-O1", *flags, "-I", NATIVE,
                        Path(__file__).with_suffix(".cpp"), NATIVE / "bundle.cpp",
                        NATIVE.parents[1] / "backend/_cpp/slam_backend_accel.cpp",
                        "-o", cls.binary], check=True)

    def check(self, scenario):
        subprocess.run([self.binary, scenario], check=True)

    def test_fifo_and_long_corridor(self):
        self.check("budget")

    def test_covisibility_parallax_and_reactivation(self):
        self.check("parallax")

    def test_gate_requires_consecutive_agreement_and_cooldown(self):
        self.check("gate")

    def test_gate_rejects_weak_and_unsupported_directions(self):
        self.check("weak")

    def test_joint_solve_pins_interior_anchor_and_rejects_low_overlap(self):
        self.check("planes")

    def test_map_requires_distinct_frames_and_transforms_covariance(self):
        self.check("votes")

    def test_repeated_frame_change_remains_rigid(self):
        self.check("rotation")


class TraceTest(unittest.TestCase):
    """用已知运动的冻结轨迹构造三臂收据，错误注入不得被记成有效结果。"""

    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, str(EXPERIMENT))
        try:
            import score
            cls.score = score
        finally:
            sys.path.pop(0)

    def setUp(self):
        scratch = tempfile.TemporaryDirectory()
        self.addCleanup(scratch.cleanup)
        self.path = Path(scratch.name)
        self.stamps = 10**18 + np.arange(56) * 100_000_000
        pose = [0, 0, 0, 0, 0, 0, 1]
        self.meta = {"counts": dict(I=1120, O=56, C=56)}
        (self.path / "run.log").write_text("回放完成 1120 56 56 56 12\n")
        (self.path / "resources.txt").write_text("0.2 8192\n")
        with (self.path / "online.txt").open("w") as output:
            for t in self.stamps:
                print(t, *pose, *pose, *pose, 1, file=output)
        keys = self.stamps[::5]
        with (self.path / "revisions.txt").open("w") as output:
            for index, end in enumerate(keys):
                for stamp in keys[max(0, index - 9):index+1]:
                    print(end, stamp, float(end > stamp)*.01, *pose[1:], file=output)

    def receipt(self, arm, swap, reset, weak=0):
        with (self.path / "events.txt").open("w") as out:
            print("stamp count resident anchor reactivated strength weak clusters observations steps retained "
                  "drift support swap_ns reanchored voxels visual select_ms ba_ms prepare_ms retire_ms total_ms", file=out)
            for index, t in enumerate(self.stamps[::5]):
                n = min(index+1, 10)
                event = index == 11
                print(t, n, n, 0, 0, .1, weak*event, 18, 62, 2, 1, .05, 400,
                      swap*event, reset*event, 200, 60, 1, 2, 10, 3, 16, file=out)
        files = {p.name: self.score.sha256_file(p) for p in self.path.glob("*.txt")}
        (self.path / "receipt.json").write_text(json.dumps(dict(returncode=0, seconds=.2, files=files)))
        return self.score.read_case(self.path, self.meta, "fifo", arm)

    def test_future_revision_only_affects_final(self):
        _, online, final, _, metrics = self.receipt("1", 0, 0)
        self.assertEqual(metrics["swaps"], 0)
        np.testing.assert_array_equal(online[:, 0, 3], 0)
        self.assertAlmostEqual(final[0, 0, 3], .01)
        self.assertAlmostEqual(final[-2, 0, 3], .002)
        self.assertAlmostEqual(final[-1, 0, 3], 0)

    def test_arm_contracts_and_latency(self):
        for arm, latency, rebase in [("1", 0, 0), ("2", 1300, 0), ("3", 2100, 1)]:
            metrics = self.receipt(arm, latency, rebase)[-1]
            self.assertEqual(metrics["swaps"], int(latency > 0))
            self.assertEqual(metrics["reanchors"], rebase)
            self.assertEqual(metrics["over_budget"], 0)
        self.assertEqual(self.receipt("2", 1_000_000, 0)[-1]["over_budget"], 1)

    def test_no_external_map_or_ungated_reset(self):
        for args in [("1", 100, 0), ("2", 100, 1), ("3", 0, 1), ("3", 100, 1, 1)]:
            with self.subTest(args=args), self.assertRaises(AssertionError):
                self.receipt(*args)
