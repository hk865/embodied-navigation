"""前方原判不变，已确认从后侧追上的动点需按未来机身方向检查横切。"""

import unittest

import numpy as np

from embodied_navigation.agent.adapters.street_proximity import Arc, ProximityPolicy


def crossing(points, direction, step_ns=100_000_000):
    policy = ProximityPolicy()
    decisions = []
    for index, (x, y) in enumerate(points):
        grid = np.full((192, 192), -1, np.int8)
        row, col = 96 - direction*x, 96 - y
        grid[row-1:row+1, col-1:col+1] = 1
        view = dict(local_occupancy=grid, stamp_ns=1_000_000_000 + index*step_ns, resolution_m=.1)
        decisions.append(policy.evaluate(view, (float(direction), 0., 0.)))
    return decisions


class RearOvertaking(unittest.TestCase):
    def test_lateral_cut_after_overtaking(self):
        # 动点估速 (2, -1)。从后侧超过机身，末帧后 0.8 秒进入机身名义矩形。
        for sign in (1, -1):
            decisions = crossing([(-7, 11), (-6, 10), (-5, 9)], sign)
            self.assertEqual(decisions[:2], [None, None])
            self.assertEqual(decisions[2]['reason'], 'converging_returns')
            self.assertLessEqual(decisions[2]['horizon_s'], .8)
            self.assertAlmostEqual(decisions[2]['relative_speed_mps'], 2**.5)

    def test_holding_avoids_diagnostic_crossing(self):
        # 机身保持原地时，点团先离开纵向保护范围再进入横向范围。
        # 若维持请求，1.25 秒后中心位于本体内 (0.125, 0.10) 米。
        for sign in (1, -1):
            decisions = crossing([(-7, 34), (-6, 30), (-5, 26)], sign, 200_000_000)
            self.assertEqual(decisions[:2], [None, None])
            self.assertEqual(decisions[2]['reason'], 'converging_returns')
            self.assertLessEqual(decisions[2]['horizon_s'], 1.25)

    def test_no_cancellation_from_static_rear_or_non_crossing_follower(self):
        for sign in (1, -1):
            cases = ([(-3, 1), (-4, 1), (-5, 1)], [(-5, 8), (-5, 7), (-5, 6)],
                     [(-8, 8), (-7, 9), (-6, 10)], [(-21, 7), (-20, 6), (-19, 5)])
            for case in cases:
                self.assertEqual(crossing(case, sign), [None]*3)
            self.assertEqual(crossing([(-7, 11), (-6, 10), (-5, 9)], sign, 300_000_000), [None]*3)

    def test_front_trigger_keeps_priority(self):
        for sign in (1, -1):
            positions = np.array([[sign*1.8, 1.5], [-.5*sign, .9]])
            speeds = np.array([[0., -1.], [2.*sign, -1.]])
            times = np.arange(0., 1.251, .05)
            arc = Arc((sign, 0., 0.))
            expected = arc.intersects(positions[:1], speeds[:1], times, .31)
            self.assertIsNotNone(expected)
            self.assertEqual(arc.intersects(positions, speeds, times, .31), expected)
