"""在相同停车场输入上检验弱向补偿与辅助面撤权。"""

import unittest

import numpy as np

from embodied_navigation.localization_mapping.backend.information_selection import (
    PlaneObservation, commit_posterior, select_observations,
)
from embodied_navigation.localization_mapping.backend.modality_scheduler import schedule_modalities, semi_static_aid
from embodied_navigation.localization_mapping.backend.observability import PlaneModel, geometry_spectrum


class ParkingAisleTests(unittest.TestCase):
    def test_verified_parked_car_nose_reduces_longitudinal_error_until_revoked(self):
        normals = ([0., 0., 1.], [0., 1., 0.])
        rng = np.random.default_rng(880)
        stable = []
        for n in normals:
            plane = PlaneModel(str(n), np.zeros(3), n, np.eye(3)*1e4)
            for i in range(12):
                p = rng.normal(size=3)
                p -= (p @ n)*np.asarray(n)
                stable.append(PlaneObservation(str(len(stable)), p, plane, .01))

        def estimate(state, moving_offset=0.):
            car = PlaneModel("car-nose", np.zeros(3), [1., 0., 0.], np.eye(3)*1e3,
                             state=state, map_role="semi_static_aux")
            faces = [PlaneObservation("car"+str(i), [moving_offset, y, z], car, .05)
                     for i, (y, z) in enumerate(((1, 0), (-1, 0), (0, 1), (0, -1)))]
            T = np.eye(4)
            T[0, 3] = .5
            choice = select_observations(stable + faces, T, np.eye(6), budget=len(stable), epsilon_d=1.)
            geometry = choice.geometry
            spectrum = geometry_spectrum(geometry.effective, epsilon_d=1., coverage_complete=choice.coverage_complete)
            self.assertEqual(spectrum.status, "degenerate")
            np.testing.assert_allclose(spectrum.weak_projector, np.diag([0, 0, 0, 1, 0, 0]), atol=1e-12)
            aid = semi_static_aid(faces, T, cost_s=.03, static_probability=.65, valid_until_ns=15)
            options = [] if aid is None else [aid]
            schedule = schedule_modalities(spectrum, np.linalg.inv(geometry.total), options, stamp_ns=10,
                                          used_observation_ids=(obs.observation_id for obs in choice.selected))
            dx, _ = commit_posterior(np.eye(6), geometry.effective + schedule.information,
                                     geometry.gradient + schedule.gradient)
            return abs(.5 + dx[3]), schedule.aid_gains["semi_static_aux"]

        hard_delete_error, _ = estimate("candidate")
        aided_error, gain = estimate("verified")
        departed_error, departed_gain = estimate("tentative", moving_offset=2.)
        self.assertGreater(gain, .95)
        self.assertLess(aided_error, .03*hard_delete_error)
        self.assertEqual(departed_gain, 0.)
        self.assertEqual(departed_error, hard_delete_error)
