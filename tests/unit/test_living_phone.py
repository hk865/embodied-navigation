"""读屏与举机分开检验。用不同臂长和胸廓朝向检查腕部逆解及刚性握持。"""

import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.simulation.street.living.handset import reading_pose
from embodied_navigation.simulation.street.living.kinematics import Rig


def reach(arm, yaw):
    # 只保留解算器访问的关节，肩部在胸廓左侧。原始手臂前伸。
    rig = Rig.__new__(Rig)
    rig.names = ["Chest", "L_Eye", "R_Eye", "L_Clavicle", "L_Upperarm", "L_Forearm", "L_Hand"]
    rig.arms = {"L": [3, 4, 5, 6]}
    rig.parents = np.array([-1, 0, 0, 0, 3, 4, 5])
    rig.groups = [([1, 2, 3], [0, 0, 0]), ([4], [3]), ([5], [4]), ([6], [5])]
    pose = [[0., 0., 1.37], [.10, .03, .16], [.10, -.03, .16], [0., .07, 0.],
            [0., .09, 0.], [arm, 0., 0.], [arm*.94, 0., 0.]]
    t = np.tile(pose, (3, 1, 1))
    q = np.tile([0., 0., 0., 1.], (3, len(pose), 1))
    walk = rig.world(t, q)
    q[:, 0] = Rotation.from_euler("z", yaw).as_quat()
    q[:, 6] = Rotation.from_euler("z", -np.pi/2).as_quat()
    before = rig.world(t, q)
    offset = np.array([.04, .08, .03])
    reading_pose(rig, walk, t, q, offset)
    after = rig.world(t, q)
    palm = after[:, 6]
    screen = palm[:, :3, 3] + palm[:, :3, :3] @ offset
    eyes = after[:, 1:3, :3, 3].mean(axis=1)
    return before, after, screen - eyes


class ReadingPoseTest(unittest.TestCase):
    def test_screen_is_readable_without_turning_palm_away_from_forearm(self):
        # 三种臂长用相同的掌心坐标系。指根方向取十款原骨架的局部单位均值。
        finger = np.array([-.053, .982, .179])
        for length in (.24, .27, .30):
            _, pose, line = reach(length, .72)
            forearm = pose[0, 6, :3, 3] - pose[0, 5, :3, 3]
            wrist = pose[0, 6, :3, :3]
            self.assertGreater((forearm @ wrist @ finger) / (np.linalg.norm(forearm) * np.linalg.norm(finger)),
                               np.cos(np.deg2rad(35.)))
            self.assertGreater(line[0] @ wrist[:, 1] / np.linalg.norm(line[0]), np.cos(np.deg2rad(35.)))

    def test_wrist_comes_in_without_moving_eyes_or_shortening_bones(self):
        for arm in (.24, .30):
            before, after, line = reach(arm, 0.)
            np.testing.assert_allclose(after[:, :4], before[:, :4])
            np.testing.assert_allclose(after[:, 4, :3, 3], before[:, 4, :3, 3])
            self.assertFalse(np.allclose(after[:, 4, :3, :3], before[:, 4, :3, :3]))
            for joint in (5, 6):
                def length(x):
                    return np.linalg.norm(x[:, joint, :3, 3] - x[:, joint-1, :3, 3], axis=1)

                np.testing.assert_allclose(length(after), length(before), atol=1.e-10)
            self.assertTrue(np.all(after[:, 5, 2, 3] < after[:, 6, 2, 3]))
            self.assertTrue(np.all(np.linalg.norm(line, axis=1) < .5))
            self.assertTrue(np.all(line[:, 2] < -.15))

    def test_torso_turn_carries_screen_without_changing_view_distance(self):
        _, _, line = reach(.27, 0.)
        _, _, turned = reach(.27, .8)
        np.testing.assert_allclose(np.linalg.norm(turned, axis=1), np.linalg.norm(line, axis=1), atol=1.e-8)
        np.testing.assert_allclose(turned, Rotation.from_euler("z", .8).apply(line), atol=1.e-8)
