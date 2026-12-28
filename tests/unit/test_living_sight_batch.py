"""检验成批射线、四元数和运动目标的逐值等价性，不加载舞台或外部资产。"""

from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.simulation.street.living.kinematics import blend
from embodied_navigation.simulation.street.living.perception import Robot, Sense, StimulusBus, Visibility, Visual
from embodied_navigation.simulation.street.living.runtime import interpolate


def volume(count, boxes, seed):
    rng = np.random.default_rng(seed)
    centers = rng.uniform(-.2, .2, (count, 16, 3))
    sizes = rng.uniform(.03, .13, (count, 16, 3))
    vis = Visibility(boxes, centers, sizes)
    tf = np.tile(np.eye(4), (count, 16, 1, 1))
    tf[..., :3, 3] = rng.uniform(-1., 1., (count, 1, 3))
    vis.update(tf)
    return vis


class LivingSightBatch(unittest.TestCase):
    def compare_rays(self, vis, eyes, ends, observers, subjects):
        lines = zip(observers, subjects, eyes, ends)
        expected = [vis.clear(i, j, a, b) for i, j, a, b in lines]
        near = [vis.adjacent(a, b) for a, b in zip(eyes, ends)]
        np.testing.assert_array_equal(vis.trace(eyes, ends, observers, subjects), expected)
        np.testing.assert_array_equal(vis.trace(eyes, ends), near)

    def test_occluders_negative_source_and_parallel_axis(self):
        rng = np.random.default_rng(17)
        boxes = [[[-.12, -.20, -.05], [.44, .27, 1.04]], [[-.8, -.7, -.4], [-.25, .45, .8]]]
        for n in (1, 8, 24, 100):
            with self.subTest(n=n):
                vis = volume(n, boxes, n)
                a, b = rng.uniform(-1., 1., (2, 128, 3))
                b[:32, 0] = a[:32, 0]
                a[32:64, 0] = -.12
                b[32:64, 0] = -.12 - 1.e-11
                b[64:96, 2] = -.05
                a[96:] = b[96:]
                self.compare_rays(vis, a, b, rng.integers(0, n, 128), rng.integers(-5, n, 128))

    def test_empty_frame_and_unoccluded_start(self):
        vis = volume(2, [], 1)
        empty = np.empty((0, 3))
        self.compare_rays(vis, empty, empty, np.empty(0, int), np.empty(0, int))
        self.compare_rays(vis, np.array([[-1., 0., 0.]]), np.array([[1., 0., 0.]]),
                          np.array([0]), np.array([1]))

    def test_both_paths_keep_stimuli_and_neighbors_in_source_order(self):
        cfg = dict(perception=dict(pressure_m=2.2, phone_scale=.4, central=(35, 15), peripheral=(85, 6)),
                   reflex=dict(speed_mps=.45, distance_m=.9, ttc_s=1.2))
        vis = volume(5, [[[1., -.15, -.05], [1.1, .15, 2.]]], 2)
        bus = StimulusBus()
        hips = np.array([[0., 0., 1.], [.72, .15, 1.], [1.3, 0., 1.], [3., 2., 1.], [3., -2., 1.]])
        heads = hips + [0., 0., .62]
        axes = np.tile([.8, 0., -.6], (5, 1))
        robot = Robot(np.array([.8, -.2, .4]), np.array([-.7, .1]), 0.)
        people = [SimpleNamespace(xy=hip[:2], velocity=np.zeros(2), phone_active=not i, reaction_s=.7,
                                  traits=SimpleNamespace(distraction=.6)) for i, hip in enumerate(hips)]
        cue = Visual("box_down", -3, np.array([2., -.7, .2]))
        bus.images.extend([cue, Visual("gather", 1, hips[1]), Visual("person_down", 2, hips[2])])
        a, b = Sense(cfg, len(hips)), Sense(cfg, len(hips))
        for now in (0., .5, .8, 1.2):
            args = (now, people, heads, axes, hips, robot, bus, vis.clear, vis.adjacent)
            one = a.sample(*args)
            many = b.sample(*args, trace=vis.trace)
            for x, y in zip(one, many):
                self.assertEqual(x.neighbors, y.neighbors)
                self.assertEqual(x.visible, y.visible)
                self.assertEqual((x.ttc, x.channel, x.startled), (y.ttc, y.channel, y.startled))
            self.assertEqual(a.stimulus_since, b.stimulus_since)


def original_blend(a, b, w):
    sign = np.where(np.sum(a * b, axis=-1, keepdims=True) < 0, -1., 1.)
    q = a * (1 - w) + b * (sign * w)
    return q / np.linalg.norm(q, axis=-1, keepdims=True)


class LivingObjectiveInterpolation(unittest.TestCase):
    def test_quaternion_order_and_float_precision_are_unchanged(self):
        rng = np.random.default_rng(21)
        for dtype in (np.float32, np.float64):
            a, b = rng.normal(size=(2, 100, 101, 4)).astype(dtype)
            b[0] = -a[0]
            a[1, 0], b[1, 0] = [0, 0, 1, 0], [1, 0, 0, 0]
            for w in (0., .4, 1., rng.random((100, 1, 1)).astype(dtype)):
                expected = original_blend(a, b, w)
                self.assertEqual(blend(a, b, w).tobytes(), expected.tobytes())

    def test_every_five_millisecond_target_is_contiguous_and_unchanged(self):
        a, b = np.random.default_rng(32).normal(size=(2, 1671, 7)).astype(np.float32)
        for count in (1, 4, 5, 20):
            w = np.arange(1, count + 1, dtype=np.float32)[:, None, None] / count
            xyz = a[:, :3] + (b[:, :3] - a[:, :3]) * w
            quat = original_blend(a[:, 3:], b[:, 3:], w)
            expected = np.ascontiguousarray(np.concatenate([xyz, quat], axis=-1), np.float32)
            actual = interpolate(a, b, count)
            self.assertTrue(actual.flags.c_contiguous)
            self.assertEqual(actual.dtype, np.float32)
            self.assertEqual(actual.tobytes(), expected.tobytes())
