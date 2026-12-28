"""验证批量感知和街具粗筛在边界、空场及常规输入上与逐条判定相同。"""

import math
import unittest

import numpy as np

from embodied_navigation.simulation.street.living.perception import cones
from embodied_navigation.simulation.street.living.steering import Network


class LivingDecisionBatch(unittest.TestCase):
    def test_batched_views_match_each_original_three_dimensional_product(self):
        cfg = dict(central=(35., 15.), peripheral=(85., 6.), phone_scale=.4)
        rng = np.random.default_rng(3207)
        for dtype in (np.float64, np.float32):
            eyes, axes = rng.normal(size=(2, 100, 3)).astype(dtype)
            axes /= np.linalg.norm(axes, axis=1, keepdims=True)
            eyes[:2] = 0.
            axes[:2] = (1., 0., 0.)
            phone = np.arange(len(eyes)) % 2 == 0
            points = list(eyes[:2])
            for scale in (1., .4):
                for angle, reach in (cfg["peripheral"], cfg["central"]):
                    theta = math.radians(angle * scale)
                    for a in (theta, np.nextafter(theta, 0.), np.nextafter(theta, np.inf)):
                        points.append([math.cos(a), math.sin(a), 0.])
                    r = dtype(reach * scale)
                    points.extend(([r, 0., 0.], [np.nextafter(r, dtype(np.inf)), 0., 0.]))
            points.extend(rng.uniform(-7., 7., (123, 3)))
            targets = np.array(points, dtype=dtype)
            observed = cones(eyes, axes, targets, cfg, phone)
            for i, (eye, axis) in enumerate(zip(eyes, axes)):
                delta = targets - eye
                norm = np.linalg.norm(delta, axis=-1)
                cos = delta @ axis / np.maximum(norm, 1e-9)
                expected = np.zeros(len(targets), dtype=np.int8)
                scale = cfg["phone_scale"] if phone[i] else 1.
                for code, (angle, distance) in enumerate((cfg["peripheral"], cfg["central"]), 1):
                    expected[(norm <= distance * scale) & (cos >= math.cos(math.radians(angle * scale)))] = code
                np.testing.assert_array_equal(observed[i], expected)
            self.assertEqual(cones(eyes, axes, targets[:0], cfg, phone).shape, (100, 0))

    def test_swept_step_matches_endpoint_and_whole_segment(self):
        spec = dict(bounds=[[-3., -3.], [3., 3.]], nodes=[[-2., -2.], [2., 2.]], points={})
        walls = [[[-.5, -.3, 0.], [.25, .1, 2.]], [[1., 1., 0.], [1., 2., 1.]]]
        cases = list(np.random.default_rng(903).uniform(-3.1, 3.1, (512, 2, 2)))
        edge = .1 + .31
        for y in (edge, np.nextafter(edge, np.inf), np.nextafter(edge, -np.inf)):
            cases.extend((([-2., y], [2., y]), ([0., y], [0., y]), ([0., y], [0., y + 1.e-11])))
        cases.extend((([0., 0.], [1., 0.]), ([-1., 0.], [0., 0.]),
                      ([1., 2.], [3., 3.]), ([3., 3.], [np.nextafter(3., np.inf), 3.])))
        for boxes in (walls, []):
            net = Network(spec, boxes)
            for a, b in np.asarray(cases):
                expected = net.free(b) and net.connects(a, b[None])[0]
                self.assertEqual(net.clear_step(a, b), expected)
