"""覆盖渲染提交回读、释放箱子、性能和显存的真实计数边界。"""

from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.simulation.street.living.sync import SyncAudit, milliseconds
from embodied_navigation.simulation.street.living.telemetry import measured_mib


class ArraySample:
    def __init__(self, value):
        self.value = value

    def Get(self, tick):
        if tick != 39:
            raise AssertionError("没有读取此次实际提交时间码")
        return self.value


class SyncAuditTest(unittest.TestCase):
    def test_not_only_first_resident_rotations_and_origins(self):
        positions = np.ones((2, 3, 3))
        positions[:, 0, :] = 0.
        rotation = np.zeros((2, 3, 4))
        rotation[:, :, -1] = 1.
        roots = np.array([[0., .5, -.2], [1., 2., 0.]])
        attrs = [(ArraySample(t.copy()), ArraySample(q.copy()), ArraySample(base.copy()))
                 for t, q, base in zip(positions, rotation, roots)]
        frame = SimpleNamespace(t=positions, q=rotation)
        frame.t[:, 0] = 500.
        audit = SyncAudit(2, 16, [])
        audit.resolve(attrs, frame, roots, 39)
        attrs[1][1].value[2, 0] = -.01
        with self.assertRaises(RuntimeError):
            audit.resolve(attrs, frame, roots, 39)
        attrs[1][1].value[2, 0] = 0.
        attrs[1][2].value[1] += .01
        with self.assertRaises(RuntimeError):
            audit.resolve(attrs, frame, roots, 39)
        self.assertEqual(audit.result()["skin_commits"], 1)

    def test_maxima_do_not_leak_between_people_or_held_items(self):
        target = np.zeros((34, 7))
        target[:, 6] = 1.
        audit = SyncAudit(2, 16, [{"name": "box"}, {"name": "phone"}])
        measured = target.copy()
        measured[16, 1] = .05
        measured[3, 6] = -1.
        measured[32, 0] = .01
        audit.compare(target, measured, None)
        measured[32, 0], measured[33, 0] = 5., .002
        audit.compare(target, measured, 32)
        report = audit.result()
        self.assertEqual(report["physics_steps"], 2)
        self.assertEqual(report["max_quat_one_minus_abs_dot"], 0.)
        self.assertEqual([p["max_target_error_m"] for p in report["actors"]], [0., .05])
        self.assertEqual([p["max_target_error_m"] for p in report["props"]], [.01, .002])
        self.assertEqual([p["kinematic_steps"] for p in report["props"]], [1, 2])

    def test_released_from_first_step_has_no_kinematic_evidence(self):
        target = np.zeros((17, 7))
        target[:, 6] = 1.
        audit = SyncAudit(1, 16, [{"name": "box"}])
        audit.compare(target, target, 16)
        self.assertIsNone(audit.result()["props"][0]["max_target_error_m"])

    def test_gpu_accounting_does_not_impute_another_pid_or_multiple_boards(self):
        self.assertEqual(measured_mib(28, "280, 2000\n28, 8600\n"), 8600)
        for rows in ["", "28, [N/A]\n", "280, 4000\n", "28, 2188\n28, 51\n"]:
            self.assertIsNone(measured_mib(28, rows))

    def test_compute_wall_time_units(self):
        span = milliseconds([.002, .001, .003])
        self.assertEqual((span["samples"], span["sum"], span["p50"]), (3, 6., 2.))
        self.assertAlmostEqual(span["p95"], 2.9)
