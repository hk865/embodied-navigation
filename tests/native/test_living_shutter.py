"""由独立 OpenUSD 绑定检查安装基座锁存，包含真实转动、位移与非零安装姿态。"""

from unittest import TestCase

import numpy as np
from pxr import Gf, Usd, UsdGeom

from embodied_navigation.simulation.dynanav.capture.physics import MountedShutter


class MountedCameraTests(TestCase):
    def test_live_and_stale_articulation_do_not_move_the_exposure(self):
        stage = Usd.Stage.CreateInMemory()
        base = UsdGeom.Xform.Define(stage, "/Robot/Base")
        pos = base.AddTranslateOp()
        yaw = base.AddRotateZOp()
        cam = UsdGeom.Camera.Define(stage, "/Robot/Base/Lens")
        comparison = UsdGeom.Camera.Define(stage, "/Robot/Base/Rigid")
        for item in (cam, comparison):
            item.AddTranslateOp().Set(Gf.Vec3d(.3, 0., .13))
            item.AddRotateXYZOp().Set(Gf.Vec3f(90., 0., -90.))
        ops = cam.GetOrderedXformOps()
        installed = [op.Get() for op in ops]
        receipt = {}
        shutter = MountedShutter(cam, receipt)
        self.assertEqual(shutter.offset, 3)
        for i in range(1, 105):
            yaw.Set(4.25 * i)
            pos.Set(Gf.Vec3d(.05*i, -3., .5))
            if i % 20 == 0:
                pose = np.array(base.ComputeLocalToWorldTransform(0.))
                expected = np.array(comparison.ComputeLocalToWorldTransform(0.))
                # 在独立的父层制造过期记录，只有物理读回才代表曝光时刻。
                yaw.Set(0.)
                pos.Set(Gf.Vec3d(7., 4., 5.))
                shutter.sample(i, pose[3, :3], pose[:3, :3].T)
            if i >= 20:
                np.testing.assert_allclose(np.array(cam.ComputeLocalToWorldTransform(0.)), expected,
                                           rtol=0., atol=1.e-9)
                self.assertEqual([op.Get() for op in ops], installed)
        self.assertEqual(receipt["camera_exposure"]["samples"], 5)
        self.assertEqual(receipt["camera_exposure"]["last_sample_tick"], 100)
