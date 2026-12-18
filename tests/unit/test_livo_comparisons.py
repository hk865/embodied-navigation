"""固定近邻、撤面与未覆盖分母。配对射线不能在时空上错位。"""
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.livo_research.effects import contrasts, effects, nearest
from embodied_navigation.localization_mapping.livo_research.recovery import transitions
from embodied_navigation.localization_mapping.livo_research.rollup import PRIMARY, flat_rows
from embodied_navigation.localization_mapping.livo_research.validation import paired_blocks, paired_changes, relative


class TestLivoComparisons(unittest.TestCase):
    def test_schedule(self):
        x = np.array([2., 3., 7., 9.])
        np.testing.assert_array_equal(nearest(x, np.array([0., 2.9, 3.8, 8.6, 10.])), [0, 1, 1, 3, 3])

    def test_nonlinear_interaction_with_separate_baseline(self):
        data = []
        for arm in PRIMARY:
            s, d, v = arm
            pos = 100 + 3*int(s) + 2*int(d) + 11*int(s)*int(d) + "OGW".index(v)
            data.append(dict(sequence="sample", cpu="P", arm=arm, jump_m=1,
                             livo_rmse_mm=pos, lost_s=1 if arm=="11G" else None))
        series = {(r["fixed"],r["factor"]):r for r in effects(data, ())}
        self.assertEqual(len(series), len(list(contrasts())))
        self.assertEqual(series["O", "S"]["livo_rmse_mm"], 8.5)
        self.assertEqual(series["G", "SxD"]["livo_rmse_mm"], 11)
        self.assertEqual(series["11", "W-G"]["lost"], "11G")
        self.assertEqual(series["main","11W-00O"]["livo_rmse_mm"], 18)

    def test_views_is_not_a_matrix_arm(self):
        poses = dict(diag=dict(views=dict(n=1, applied=1, first_jump_at_s=None,
                                          max_jump1s_m=1., elapsed_s=1.)))
        result = dict(views=dict(common={}, unique=dict(rmse_mm=0.)))
        poses.update(aft_mapped_to_init=result,post_vio_odometry=result)
        info = dict(coverage=1., hit=1., near30=0., far30=0., leaves=1,
                    common={}, native={}, pair_base={})
        data = dict(depth=dict(pair=dict(views=info),matrix=dict(views=10)))
        row, = flat_rows("sample","E",poses,data)
        self.assertEqual(row["depth_hit"],1.)

    def test_near_to_missing_not_a_fix(self):
        pre = np.array([.3, .3, 1., 1., np.nan, 9.])
        post = np.array([np.nan, 1., np.nan, .95, 1., 1.])
        r = transitions(pre,post,np.ones(6),np.array([True]*5+[False]))
        self.assertEqual((r["fixed"],r["base_near"],r["uncovered"]), (1,2,1))
        self.assertEqual((r["n"],r["hit"],r["lost_good"],r["retained"]), (5,3,1,1))

    def test_paired_counts_preserve_tail_and_missing(self):
        d = dict(frames=np.array([[10.,1.,1.],[11.,2.,1.],[20.,3.,1.]]),
                 offsets=np.array([0,2,3,4]), ids=np.arange(4), truth=np.ones(4))
        a = dict(d,error=np.array([.02,np.nan,.32,.91]))
        b = dict(d,error=np.array([np.nan,.12,.04,.09]))
        x, y = paired_blocks(a,b,(10,))
        self.assertEqual((x["rays"], x["joint"], x["only_base"], x["only_arm"]), (3,1,1,1))
        self.assertEqual((y["rays"], y["hit_pp"]), (1,100.))
        self.assertAlmostEqual(x["paired_mae_delta_mm"],-280)
        with self.assertRaises(ValueError):
            list(paired_blocks(a,dict(b, ids=np.arange(4)[::-1])))

    def test_relative_increments_ignore_global_transform(self):
        t = np.arange(0,6.1,.1)
        reference = np.column_stack([t, t, np.sin(t), np.zeros_like(t),
                                     Rotation.from_euler("z",t).as_quat()])
        world = Rotation.from_euler("x",.4)
        mount = Rotation.from_euler("y",1.4)
        tr = reference.copy()
        tr[:,1:4] = world.apply(tr[:,1:4]) + [11.,21.,32.]
        tr[:,4:] = (world * Rotation.from_quat(tr[:,4:]) * mount.inv()).as_quat()
        first, last = relative(tr,reference,mount.as_matrix())
        self.assertEqual(first["pairs"],51)
        self.assertEqual(last["pairs"],11)
        self.assertLess(first["rms_degrees"],1.e-10)
        self.assertLess(last["rms_mm"],1.e-8)
        self.assertGreater(next(relative(tr,reference,np.eye(3)))["rms_degrees"],10)

    def test_same_number_of_hits_can_hide_loss_and_replacement(self):
        d = dict(frames=np.array([[0., 1., 2.]]), offsets=np.array([0, 5]),
                 ids=np.arange(5), truth=np.ones(5))
        a = dict(d, error=np.array([.02, .10, np.nan, .91, .45]))
        b = dict(d, error=np.array([np.nan, .12, .04, .09, .32]))
        c = paired_changes(a, b)
        self.assertEqual((c["gained"], c["lost"], c["hit_pp"], c["common"]), (2, 2, 0, 3))
        self.assertEqual((c["fixed"], c["filled"], c["erased"], c["displaced"]), (1, 1, 1, 1))
        with self.assertRaises(ValueError):
            paired_changes(a, dict(b, truth=np.arange(5)))

    def test_coverage_threshold_uses_the_exact_denominator(self):
        d = dict(frames=np.array([[0., 1., 2.]]), offsets=np.array([0, 200]),
                 ids=np.arange(200), truth=np.ones(200), error=np.zeros(200))
        b = dict(d, error=d["error"].copy())
        b["error"][0] = np.nan
        self.assertFalse(paired_changes(d, b)["below_limit"])
        b["error"][1] = np.nan
        self.assertTrue(paired_changes(d, b)["below_limit"])
