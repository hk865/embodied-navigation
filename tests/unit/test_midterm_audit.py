"""核验原生和外置同轮身份、传感器缺口、修订和增量门限。"""

from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np


class PublicationAuditTests(unittest.TestCase):
    """用成对收据及刻意错位的版本检验跨轮拼接防护。"""

    @classmethod
    def setUpClass(cls):
        """使用实验入口的同一评分逻辑。"""
        folder = Path(__file__).resolve().parents[2] / "experiments/slam-midterm-ba-frontend-feedback"
        sys.path.insert(0, str(folder))
        try:
            import audit
            cls.audit = audit
        finally:
            sys.path.pop(0)

    def test_refuse_unpaired_baseline(self):
        """未配对的 0.508 米不能参与已配对的 1.654 米对照。"""
        native = dict(ate_m=None, endpoint_translation_diff_m=.508, identity={"trace_sha256": "first"})
        online = dict(ate_m=None, endpoint_translation_diff_m=1.654, identity={"trace_sha256": "paired"})
        with self.assertRaisesRegex(ValueError, "跨回放"):
            self.audit.paired_change(native, online)
        native.update(endpoint_translation_diff_m=1.747, identity=online["identity"])
        self.assertAlmostEqual(self.audit.paired_change(native, online)["difference"], -.093)

    def test_source_omissions_separate_boot_and_tail(self):
        """传感器覆盖统计不得把首尾未提供位姿的时间计为中途掉帧。"""
        t = 10**18 + np.arange(10) * 5_000_000
        self.assertEqual(self.audit.omissions(t, t[[3, 4, 6, 7]]), dict(before=3, inside=1, after=2))
        with self.assertRaises(AssertionError):
            self.audit.omissions(t, t[3:7] + 1)

    def test_reject_stale_commit_and_memory(self):
        """回执的时间、运行时版本、图版本、局部增量必须一致。"""
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            t = 10**18 + np.arange(12) * 500_000_000
            fields = "stamp retained pose_revision applied_revision swap_ns empty permit voxels reanchored visual invalidated weak support preserved lidar_roots visual_buckets"
            e = np.zeros(12, dtype=[(key, "i8") for key in fields.split()] + [("drift", "f8")])
            e["stamp"], e["retained"][2:], e["support"], e["drift"] = t, 1, 500, .05
            e["pose_revision"] = np.cumsum(e["retained"])
            e["applied_revision"][-1], e["swap_ns"][-1] = 10, 2000
            e["permit"][-1], e["voxels"][-1] = 1, 12
            poses = np.broadcast_to(np.eye(4), (56, 4, 4))
            source = p / "agent_revisions.txt"
            with source.open("w") as out:
                print("修订回执", file=out)
                for i, stamp in enumerate(t[2:], 1):
                    print(i, stamp, *([i]*4), 10, *([0, 0, 0, 0, 0, 0, 1]*2), file=out)
            result = self.audit.check_revisions(p, e, poses, poses, "3")
            self.assertEqual((result["revisions"], result["replaced"]), (10, 12))
            for field, error in (("applied_revision", 9), ("reanchored", 1), ("weak", 1), ("voxels", 129)):
                edited = e.copy()
                edited[field][-1] = error
                with self.subTest(field=field), self.assertRaises(AssertionError):
                    self.audit.check_revisions(p, edited, poses, poses, "3")
            source.write_text(source.read_text().replace("10 10 10 10 10 ", "10 10 9 10 10 "))
            with self.assertRaises(AssertionError):
                self.audit.check_revisions(p, e, poses, poses, "3")
