"""反例检查，避免把全局改姿、来源重复或先验差异归因为新关联。"""
import unittest

import numpy as np

from evaluate import ARMS, compare_trace, paired


def traces():
    return {arm: [dict(ds=ds, stage=stage, epoch=int(arm!="ref" and ds>40),
                       prior="pose", prior_cov="cov", rows=11)
                  for ds in (40,41,42) for stage in (2,1)] for arm in ARMS}


class RevisionAudit(unittest.TestCase):
    def test_control(self):
        rows = traces()
        rows["sync"][3]["rows"] = 12
        compare_trace(rows)

    def test_rigid_control(self):
        rows = traces()
        rows["world"][-1]["rows"] = 9
        with self.assertRaisesRegex(ValueError, "局部"):
            compare_trace(rows)

    def test_first_prior(self):
        rows = traces()
        rows["map"][2]["prior_cov"] = "other"
        with self.assertRaisesRegex(ValueError, "激光先验"):
            compare_trace(rows)

    def test_different_visual_prior(self):
        rows = traces()
        rows["sync"][3]["prior"] = "other"
        with self.assertRaisesRegex(ValueError, "首次先验"):
            compare_trace(rows)

    def test_changed_geometry(self):
        a = np.array([[1,4,9], [2,5,9], [3,9,4]])
        b = np.array([[1,4,8], [2,6,9], [4,9,4]])
        self.assertEqual(paired(a,b,1,2),
                         dict(before=3,after=3,common=2,changed=1,added=1,lost=1))

    def test_source_collision(self):
        with self.assertRaisesRegex(ValueError, "不唯一"):
            paired([[1,2],[1,3]], [[1,2]], 1, 2)


if __name__ == "__main__":
    unittest.main()
