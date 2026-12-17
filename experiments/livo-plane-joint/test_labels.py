"""验证前景替换的几何、切向与法向差异，以及标定投影对背景的排除。"""
import unittest
import numpy as np
from labels import panel, people


class TestReturns(unittest.TestCase):
    def test_visibility(self):
        origins=np.zeros((5,3))
        rotations=np.tile(np.eye(3),(5,1,1))
        times=np.array([0,2,4.5,6,7])
        x=np.array([[4.,0,0],[1.,0,0],[4.,2.,0],[4.,0.,3.]])
        for moving in (False,True):
            mask,t=panel(x,origins,rotations,times,2,moving)
            np.testing.assert_array_equal(mask,[True,False,False,False])
            np.testing.assert_allclose(t,[[1.8,0,0]])
            for i in (0,4):
                self.assertFalse(panel(x,origins,rotations,times,i,moving)[0].any())

    def test_motion(self):
        times=np.array([0,2.,3.,5.,6.])
        x=np.array([[4.,2.,0.]])
        for moving,expected in ((False,1.8),(True,1.35)):
            mask,t=panel(x,np.zeros((5,3)),np.tile(np.eye(3),(5,1,1)),times,4,moving)
            self.assertTrue(mask[0])
            self.assertAlmostEqual(t[0,0],expected)

    def test_occlusion(self):
        labels=np.zeros((480,640),np.uint8)
        labels[240,320]=1
        pts=np.zeros((12,3))
        pts[:,2]=[2.]*8+[3.,4.,.3,14.]
        mask,visible,inside=people(pts,labels,np.eye(3),np.zeros(3),[600,600],[320,240])
        self.assertEqual((visible,inside),(10,10))
        np.testing.assert_array_equal(mask,[True]*8+[False]*4)


if __name__=="__main__":
    unittest.main()
