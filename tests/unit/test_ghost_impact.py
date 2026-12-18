"""配对激光反事实的数值可辨识性和逐迭代时序。"""
import tempfile
from pathlib import Path
import unittest

import numpy as np

from embodied_navigation.localization_mapping.ghost_research.impact import (
    decode, impact, solve, validate_steps,
)


class TestInfluence(unittest.TestCase):
    def test_reconstructs_full_posterior(self):
        rng=np.random.default_rng(41)
        a=rng.normal(size=(19,19))
        covariance=a@a.T+.1*np.eye(19)
        rows=rng.normal(size=(24,6))
        residual=rng.normal(size=24)
        offset=rng.normal(size=19)
        h=rows.T@rows
        g=rows.T@residual
        extended=np.zeros((19,19))
        extended[:6,:6]=h
        full=np.linalg.solve(extended+np.linalg.inv(covariance),np.r_[g,np.zeros(13)]
                             +np.linalg.solve(covariance,offset))
        np.testing.assert_allclose(full[:6],solve(covariance[:6,:6],h,g,offset[:6]),atol=1e-11)

    def test_same_effect_at_both_ends(self):
        h=np.diag([20.,30.,40.,.1,3.,12.])
        change=np.diag([0.,0.,0.,.06,0.,0.])
        y=dict(H=np.stack([h,h-change]), loss=np.array([change]*2), P=np.array([np.eye(6)]*2),
               active=np.array([0.,1.]), g=np.ones((2,6)),drop=np.zeros((2,6)),prior=np.zeros((2,6)))
        y["step"]=solve(y["P"],y["H"],y["g"],y["prior"])
        q=impact(y)
        np.testing.assert_allclose(q["direct"],.6)
        np.testing.assert_allclose(q["delta_mm"],1000*(1/1.04-1/1.1))
        np.testing.assert_allclose(q["delta_mm"],q["along_mm"])
        np.testing.assert_allclose(q["error"],0.,atol=1e-12)

    def test_zero_information_is_not_measurement(self):
        z=np.zeros((2,6,6))
        y=dict(H=z,loss=z,P=z,active=np.zeros(2),g=np.zeros((2,6)),drop=np.zeros((2,6)),
               step=np.zeros((2,6)),prior=np.zeros((2,6)))
        q=impact(y)
        self.assertFalse(q["supported"].any())
        self.assertTrue(np.isnan(q["direct"]).all())

    def test_trial_and_formal_are_distinct(self):
        laser=dict(time=np.array([1.,2.]),matched=np.array([5,7]))
        y=dict(time=np.array([1.,1.,1.,2.,2.]),iteration=np.array([0,1,0,0,0]),
               formal=np.array([0,0,1,0,1]),rows=np.arange(3,8))
        np.testing.assert_array_equal(validate_steps(y,laser),[2,4])
        y["formal"][3]=1
        with self.assertRaises(ValueError):
            validate_steps(y,laser)

    def test_damaged_trace_is_rejected(self):
        with tempfile.TemporaryDirectory() as d:
            f=Path(d)/"trace"
            f.write_bytes(b"short")
            with self.assertRaisesRegex(ValueError,"truncated"):
                decode(f)
            data=np.zeros(144)
            data[11]=1.
            data.tofile(f)
            with self.assertRaisesRegex(ValueError,"threshold"):
                decode(f)

    def test_four_metre_scale_for_weak_rotation(self):
        h = np.diag([1., 8., 8., 1., 4., 5.])[None]
        change = np.diag([.5, 0., 0., 0., 0., 0.])[None]
        y = dict(H=h, loss=change, P=np.eye(6)[None], active=np.array([0.]),
                 g=np.ones((1,6)), drop=np.zeros((1,6)), prior=np.zeros((1,6)))
        y["step"] = solve(y["P"], h, y["g"], y["prior"])
        q = impact(y)
        np.testing.assert_allclose(q["delta_mm"], 0.)
        np.testing.assert_allclose(q["along_mm"], 4000*(1/1.5 - 1/2))
