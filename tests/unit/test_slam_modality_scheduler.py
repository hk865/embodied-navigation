"""验证辅助模态真实边际、归属和窗口条件化。"""

import unittest

import numpy as np

from embodied_navigation.localization_mapping.backend.modality_scheduler import (
    AidCandidate, proprio_aid, proprio_window_aid, schedule_modalities, texture_aid,
)
from embodied_navigation.localization_mapping.backend.observability import geometry_spectrum
from embodied_navigation.localization_mapping.proprio_observer.contract import ContactInnovation, ProprioWindow


def weak(*columns):
    diag = np.ones(6) * 4.
    diag[list(columns)] = 0.
    return geometry_spectrum(np.diag(diag), epsilon_d=1., coverage_complete=True)


def aid(kind, token, axis, strength, cost_s, **kwargs):
    row = np.eye(6)[axis]
    return AidCandidate(kind, strength*np.outer(row, row), row.copy(), (token,), cost_s, **kwargs)


class ModalityTests(unittest.TestCase):
    def test_textured_wall_zero_one_three_independent_views(self):
        for K in (0, 1, 3):
            pose = np.zeros((1 + K, 6))
            pose[0, 3] = 2.
            block = texture_aid(pose, np.ones((1 + K, 1)), np.ones(1 + K), np.ones(1 + K),
                                pixel_ids=tuple(str(i) for i in range(1 + K)),
                                history_rows=np.arange(1 + K) > 0, cost_s=.01)
            self.assertAlmostEqual(block.information[3, 3], 4.*K/(1+K))
            np.testing.assert_allclose(block.gradient, 0., atol=1e-12)

    def test_texture_retransmission_and_vio_ownership(self):
        pose = np.zeros((5, 6))
        pose[0, 3] = 1.
        block = texture_aid(pose, np.ones((5, 1)), np.zeros(5), np.ones(5),
                            pixel_ids=("scan:0", "scan:0", "prev:0", "prev:0", "prev:0"),
                            history_rows=(False, True, True, True, True), cost_s=.01)
        self.assertAlmostEqual(block.information[3, 3], .5)
        result = schedule_modalities(weak(3), np.eye(6), (block, block), stamp_ns=2)
        np.testing.assert_allclose(result.information, block.information)
        duplicate = schedule_modalities(weak(3), np.eye(6), (block,), stamp_ns=2,
                                        used_pixel_ids={"scan:0"})
        np.testing.assert_array_equal(duplicate.information, np.zeros((6, 6)))

    def test_recompute_rate_after_every_admission(self):
        a = aid("texture", "a", 1, 100., .05)
        b = aid("semi_static_aux", "b", 1, 90., .05)
        c = aid("proprio", "c", 2, 2., .1)
        result = schedule_modalities(weak(1, 2), np.eye(6), (b, c, a), stamp_ns=2, time_budget_s=.16)
        self.assertEqual([x.kind for x in result.selected], ["texture", "proprio"])
        self.assertAlmostEqual(result.aid_gains["texture"], 100 / 101)
        self.assertAlmostEqual(result.aid_gains["proprio"], 2 / 3)
        np.testing.assert_array_equal(result.gradient, a.gradient+c.gradient)

    def test_coverage_time_and_previously_owned_rows(self):
        candidates = (aid("texture", "old", 4, 1., .1, valid_until_ns=4),
                      aid("proprio", "future", 4, 2., .1, available_ns=8),
                      aid("semi_static_aux", "same-point", 4, 1., .1))
        for H, complete in ((np.eye(6), True), (np.eye(6)*.1, False)):
            spec = geometry_spectrum(H, epsilon_d=1., coverage_complete=complete)
            self.assertFalse(schedule_modalities(spec, np.eye(6), candidates, stamp_ns=6).selected)
        result = schedule_modalities(weak(4), np.eye(6), candidates, stamp_ns=6, used_observation_ids=["same-point"])
        self.assertFalse(result.selected)

    def test_overlapping_imu_window_and_observation_ids(self):
        a = aid("proprio", "one", 1, 4., .02, imu_windows=(("imu", 5, 11),))
        b = aid("proprio", "two", 2, 3., .02, imu_windows=(("imu", 10, 23),))
        replay = aid("proprio", "one", 2, 2., .02, imu_windows=(("other", 25, 29),))
        scheduled = schedule_modalities(weak(1, 2), np.eye(6), [a, b, replay], stamp_ns=30)
        self.assertEqual(scheduled.used_observation_ids, {"one"})
        np.testing.assert_array_equal(scheduled.information, a.information)
        duplicate = schedule_modalities(weak(1, 2), np.eye(6), [a, b, replay], stamp_ns=31,
                                        used_imu_windows=scheduled.used_imu_windows,
                                        used_observation_ids=scheduled.used_observation_ids)
        self.assertFalse(duplicate.selected)

    def test_contact_requires_cross_covariance_and_independent_joint_measurement(self):
        J = np.zeros((3, 12))
        J[:, 3:6] = J[:, 9:12] = np.eye(3)
        innov = ContactInnovation(3, 5, ("leg-left:4",), np.array([1., -1., .4]), 3*np.eye(3), J)
        cross = np.zeros((6, 12))
        cross[3:, 3:6] = np.eye(3)
        self.assertIsNone(proprio_aid(innov, np.eye(6), None, cost_s=.01, source_id="leg"))
        block = proprio_aid(innov, np.eye(6), cross, cost_s=.01, source_id="leg")
        np.testing.assert_array_equal(block.information[:3], np.zeros((3, 6)))
        np.testing.assert_allclose(block.information[3:, 3:], np.eye(3)*.5)
        np.testing.assert_allclose(block.gradient[3:], -innov.residual_W/2)
        self.assertFalse(schedule_modalities(weak(3), np.eye(6), [block], stamp_ns=4).selected)

    def test_ou_windows_equal_dense_joint_likelihood(self):
        cross = np.array([[.4, .1, 0.], [.1, .5, 0.], [0., 0., .2]])
        prev = ProprioWindow(0, 4, np.ones(3), 2*np.eye(3), None, np.eye(12))
        cur = ProprioWindow(4, 9, np.ones(3), np.eye(3), cross, np.eye(12))
        explicit_R = np.block([[prev.covariance_W, cross.T], [cross, cur.covariance_W]])
        J = np.eye(6)[:, [3, 2, 1, 4, 5, 0]]
        r = np.arange(6.)
        candidate = proprio_window_aid(prev, cur, J[:3], J[3:], r[:3], r[3:],
                                      source_id="imu", observation_ids=("j0", "j1"), cost_s=.1)
        np.testing.assert_allclose(candidate.information, J.T @ np.linalg.solve(explicit_R, J), atol=1e-13)
        np.testing.assert_allclose(candidate.gradient, J.T @ np.linalg.solve(explicit_R, r), atol=1e-13)
        self.assertFalse(schedule_modalities(weak(0, 1, 2), np.eye(6), [candidate], stamp_ns=9,
                                             used_imu_windows=(("imu", 1, 3),)).selected)
