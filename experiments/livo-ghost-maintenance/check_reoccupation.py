"""验证几何再占据和事件截尾。"""

import unittest
import numpy as np

from reoccupation import sweeps


class Reentry(unittest.TestCase):
    def test_intersection(self):
        centers = np.array([[1.8,0,0]]*4)
        axes = np.array([[1.,0,0]]*4)
        origin = np.array([[0.,0.,0.],[0.,0.,0.],[0.,0.,1.1],[0.,0.,0.]])
        rays = np.array([[1.,0,0]]*4)
        back = np.array([3.,1.85,3.,3.])
        first = np.array([4.,4.,4.,10.])
        for stamp, reentered, active in ((6., False, False), (10.5,True,True), (13.1,True,False)):
            mask, depth = sweeps(centers,axes,origin,rays,back,first,stamp)
            np.testing.assert_array_equal(mask,[reentered,False,False,False])
            np.testing.assert_array_equal(np.isfinite(depth),[active,False,False,False])

    def test_other_depth(self):
        centers = np.array([[2.,0,0],[3.,0,0]])
        axes = np.array([[1.,0,0]]*2)
        touched, depth = sweeps(centers,axes,np.zeros((1,3)),axes[:1],np.array([4.]),np.array([4.]),10.5)
        self.assertTrue(touched[0])
        self.assertAlmostEqual(depth[0],3.)


if __name__ == "__main__":
    unittest.main()
