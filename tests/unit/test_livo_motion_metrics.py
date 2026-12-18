"""相邻位移实验只读核验。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from embodied_navigation.localization_mapping.livo_motion_metrics import (
    check_replacement, decision_digest, forward_metrics, sampled_update_digest, verify_position,
)


class MotionAuditTest(unittest.TestCase):
    def test_decision_matches_bytes_without_timing(self):
        with TemporaryDirectory() as tmp:
            p = Path(tmp) / "ghost.csv"
            p.write_text("time,query_ms,softened\n12,10,3\n")
            value = decision_digest(p)
            p.write_text("time,query_ms,softened\n12,20,3\n")
            self.assertEqual(value, decision_digest(p))
            p.write_text("time,query_ms,softened\n12,20,03\n")
            self.assertNotEqual(value, decision_digest(p))
            p.write_text("time,query_ms,softened\n12,20\n")
            with self.assertRaises(ValueError):
                decision_digest(p)

    def test_sampled_bytes_preserve_headers_and_flags(self):
        import hashlib
        import struct

        frames = [struct.pack("<dI", i/10., n) + bytes([i])*(n*16) for i, n in enumerate((3, 1, 2))]
        with TemporaryDirectory() as tmp:
            path = Path(tmp)/"updates.bin"
            path.write_bytes(b"".join(frames))
            expected = hashlib.sha256(frames[0]+frames[2]).hexdigest()
            self.assertEqual(expected, sampled_update_digest(path, [3, 1, 2], 2))
            with self.assertRaises(ValueError):
                sampled_update_digest(path, [3, 1, 1], 2)

    def test_first_change_and_no_double_use(self):
        zero = np.zeros(3)
        time = 1.7e9 + np.arange(3) * .1
        state = np.column_stack([time, zero])
        observation = dict(time=time, updated=np.ones(3), rows=np.array([1, 0, 3]))
        mask = np.array([0, 1, 0])
        rows = dict(time=time, weak=mask, status=8*mask, applied=mask, conflict=mask, cost_ms=zero)
        current = state.copy()
        current[1:, 1] = .2
        s = check_replacement(rows, observation, state, current, "conflict")
        self.assertEqual((s["replaced"], s["photometric"]), (1, 2))
        with self.assertRaises(ValueError):
            check_replacement(rows, observation, state, current, "observe")
        with self.assertRaises(ValueError):
            check_replacement(rows, observation, state, state, "conflict")
        with self.assertRaises(ValueError):
            check_replacement(rows, dict(observation, time=time+.1), state, current, "conflict")
        observation["rows"][1] = 12
        with self.assertRaises(ValueError):
            check_replacement(rows, observation, state, current, "conflict")

    def test_opposed_axis_sign(self):
        time = np.arange(3)
        a = np.column_stack([time, np.zeros(3)])
        b = a.copy()
        b[2, 1] = .1
        visual = dict(time=time, updated=np.ones(3), rows=np.array([1, 5, 0]))
        for sign in (1., -1.):
            obs = dict(time=time, weak=np.ones(3), status=np.full(3, 8),
                       applied=np.array([0, 0, 1]), conflict=np.ones(3), cost_ms=time,
                       measured_speed=sign*np.array([.20, .80, .80]),
                       imu_shift=np.zeros(3), sigma=np.full(3, .1),
                       lidar_step=sign*np.array([-.08, .02, -.02]))
            report = check_replacement(obs, visual, a, b, "opposed")
            self.assertEqual(report["replaced"], 1)

    def test_position_increment_recovery(self):
        signals = {k: np.array([0., v]) for k, v in dict(
            applied=1, wx=1., wy=0., wz=0., lidar_step=-.05, dt=.1, measured_speed=.95,
            imu_shift=.15, residual=1., gain=.8).items()}
        lio = np.array([[0., 0., 0., 0.], [.1, .05, 0., 0.]])
        vio = lio.copy()
        vio[0, 1] = .1
        for policy, increment in (("conflict", .08), ("direct", .104), ("opposed", .104)):
            vio[1, 1] = .05 + increment
            result = verify_position(signals, lio, vio, policy)
            self.assertEqual((result["opposed_before"], result["opposed_after"]), (1, 0))
            vio[1, 2] = .01
            with self.assertRaises(ValueError):
                verify_position(signals, lio, vio, policy)
            vio[1, 2] = 0.
        vio[0, 1] = .2
        with self.assertRaises(ValueError):
            verify_position(signals, lio, vio, "direct")

    def test_independent_window_and_rotation(self):
        pair = np.array([[50., 50.2], [70., 70.2], [117., 117.2]])
        valid = np.ones(6, bool)
        positions = np.zeros((6, 3))
        positions[1::2, 0] = [-.2, .2, -.2]
        rotations = np.repeat(np.array([[[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]]]), 6, axis=0)
        held = dict(t=pair, pnp_good=valid[::2], gyro_good=valid[::2],
                    pnp_speed=np.ones(3), speed=np.ones(3))
        out = forward_metrics(held, 0., (valid, positions, rotations))
        self.assertEqual([out[k] for k in ("valid", "reverse", "both")], [2, 1, 1])
        valid[1] = False
        with self.assertRaises(ValueError):
            forward_metrics(held, 0., (valid, positions, rotations))
