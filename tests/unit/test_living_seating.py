"""长椅的动作轨迹、实测高度校准、受阻停帧和提前起身。"""

from dataclasses import replace
import unittest

import numpy as np

from embodied_navigation.simulation.street.living import runtime
from embodied_navigation.simulation.street.living.kinematics import Rig
from embodied_navigation.simulation.street.living.motion import Drive, MotionBank, MotionGraph, key_frame
from embodied_navigation.simulation.street.living.seating import chair_clip, seat_height
from living_fixtures import world


def bench_rig():
    names = ["Hip", "NeckTwist01", "Head", "L_Mid1", "R_Mid1",
             "L_Thigh", "L_Calf", "L_Foot", "R_Thigh", "R_Calf", "R_Foot"]
    parents = [-1, 0, 1, 0, 0, 0, 5, 6, 0, 8, 9]
    return Rig({"joints": np.asarray(names), "parents": np.asarray(parents)})


class SeatingTests(unittest.TestCase):
    def test_schedule_owns_linear_motion_without_losing_reverse_step(self):
        pose = np.zeros((275, 2, 3), np.float32)
        rotations = np.zeros((275, 2, 4), np.float32)
        rotations[:, :, 3] = 1.
        # 用不同的前后行程和一个局部倒步验证投影，不改站立与落座的采样时长。
        pose[:, 0, 0] = np.interp(np.arange(len(pose)), (0, 15, 56, 211, 274), (.82, .35, 0., 0., .77))
        pose[:, 1, 0] = np.arange(81, 356)
        t, q = chair_clip(pose, rotations)
        self.assertEqual(t.shape, (244, 2, 3))
        np.testing.assert_allclose(t[[0, 90, 243], 0, :2], 0., atol=1.e-6)
        np.testing.assert_allclose(t[[0, 41, 196, 243], 1, 0], [81., 137., 292., 355.])
        self.assertLess(t[11, 0, 0], -.1)
        np.testing.assert_allclose(np.linalg.norm(q, axis=2), 1.)

    def test_height_adjustment_preserves_shoe_and_wrist_orientation(self):
        rig = bench_rig()
        t = np.zeros((2, len(rig.names), 3))
        t[:, 0, 2] = [.48, .94]
        q = np.zeros((*t.shape[:2], 4))
        q[..., 3] = 1.
        for j, side in ((5, 1), (8, -1)):
            t[:, j] = [0., .12 * side, -.01]
            t[:, j + 1] = [.40, 0., -.02]
            t[:, j + 2] = [.03, 0., -.39]
        before = rig.world(t, q)
        old = t.copy()
        vertices = np.array([[0., 0., -.17], [.08, .1, -.10]])
        seat_height(rig, t, q, vertices)
        after = rig.world(t, q)
        self.assertAlmostEqual(t[0, 0, 2] - .17, .357)
        np.testing.assert_array_equal(after[1], before[1])
        np.testing.assert_array_equal(t[:, 1:], old[:, 1:])
        np.testing.assert_allclose(after[0, [7, 10]], before[0, [7, 10]], atol=1.e-7)
        np.testing.assert_array_equal(after[:, 3:5, :3, :3], before[:, 3:5, :3, :3])

    def test_seated_drive_uses_already_swept_instant_only(self):
        scene = world()
        owner = next(p for p in scene.people if p.assignment == "owner")
        scene.time = 2.1
        drives = scene.drives(scene.time + scene.dt)
        self.assertEqual(drives[owner.index].action, "chair")
        self.assertAlmostEqual(drives[owner.index].elapsed, scene.time - owner.label_since)
        self.assertAlmostEqual(drives[0].elapsed, scene.time + scene.dt - scene.people[0].label_since)

    def test_substeps_freeze_when_entrance_or_exit_blocks(self):
        seated = Drive((0., 0., 0.), 0., action="chair", elapsed=.64, duration=9.)
        standing = replace(seated, elapsed=8.4)
        delayed = replace(standing, duration=9.1, elapsed=8.5)
        for index in range(1, 21):
            part = index / 20.
            still = runtime._drive(seated, seated, part, .1 * (1 - part))
            self.assertAlmostEqual(still.elapsed, seated.elapsed)
            pose = runtime._drive(standing, delayed, part, .1 * (1 - part))
            self.assertAlmostEqual(key_frame("chair", pose, 0, 243, 0., 0.),
                                   key_frame("chair", standing, 0, 243, 0., 0.))

    def test_shortened_rest_blends_from_the_current_pose(self):
        bank = MotionBank.__new__(MotionBank)
        bank.models = ["resident"]
        bank.rig = bench_rig()
        bank.ranges = {("resident", "chair"): (0, 243, 0.)}
        bank.t = np.zeros((1, 244, len(bank.rig.names), 3), np.float32)
        bank.t[0, :, 0, 0] = np.arange(244) * .0004
        bank.q = np.zeros((*bank.t.shape[:-1], 4), np.float32)
        bank.q[..., 3] = 1.
        graph = MotionGraph(bank, bank.models, [0.])
        resting = Drive((0., 0., 0.), 0., action="chair", elapsed=150.595, duration=1000.)
        before = graph.evaluate(147.695, [resting])
        shortening = replace(resting, elapsed=150.60, duration=152.445)
        after = graph.evaluate(147.70, [shortening])
        np.testing.assert_allclose(after.t, before.t, atol=1.e-6)
        end = graph.evaluate(147.94, [replace(shortening, elapsed=150.84)])
        self.assertGreater(end.t[0, 0, 0], before.t[0, 0, 0] + .03)
