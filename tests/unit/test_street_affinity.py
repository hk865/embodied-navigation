"""只核验绑定前端的物理资源证据，辅助进程和录包环境不得继承其核限制。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from embodied_navigation.simulation.street import livo_affinity as affinity


def launch(cpu):
    return dict(command=["taskset", "--cpu-list", str(cpu), "mapper"], runner_sha256="binary")


class MapperAffinityTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folders = [Path(tmp.name) / name for name in ("online", "replay")]
        for p in self.folders:
            p.mkdir()

    def save(self, row, index=0):
        path = self.folders[index] / "affinity.json"
        path.write_text(json.dumps(row))

    def test_assigned_core_not_machine_wide_cpu_count(self):
        with patch.object(affinity.os, "sched_getaffinity", return_value={3, 6}):
            for cpu in (None, 3, 6):
                affinity.require_cpu(cpu)
            for cpu in (-1, 1, 9, "3", 3., True, False):
                with self.assertRaises(ValueError):
                    affinity.require_cpu(cpu)

    def capture(self, mask, cpu=3):
        p = self.folders[0]
        (p / "ready.json").write_text(json.dumps(dict(mapper_pid=177)))
        (p / "launch.json").write_text(json.dumps(launch(3)))
        with patch.object(affinity, "read_threads", return_value=mask), \
                patch.object(affinity.os, "sched_getaffinity", return_value={3}), \
                patch.object(affinity, "read_libraries", return_value={"opencv": "a"}), \
                patch.object(affinity, "sha256_file", return_value="binary"):
            affinity.record_affinity(p, cpu)
        return json.loads((p / "affinity.json").read_text())

    def test_missing_or_wider_thread_affinity_fails(self):
        for masks in ([], [dict(cpus=[3, 4], threads=1)], [dict(cpus=[3], threads=8), dict(cpus=[4], threads=1)]):
            with self.assertRaises(ValueError):
                self.capture(masks)
        with self.assertRaises(ValueError):
            self.capture([dict(cpus=[3], threads=5)], cpu=4)

    def test_matching_ready_evidence_and_changed_library(self):
        a = self.capture([dict(cpus=[3], threads=10)])
        same = [launch(3), launch(3)]
        self.assertFalse(affinity.affinity_evidence(self.folders, same)["mapper_affinity"])
        # 线程个数允许波动，绑定核心、已加载的库及文件摘要逐项相同。
        self.save(dict(a, masks=[dict(cpus=[3], threads=7)]), 1)
        checks = affinity.affinity_evidence(self.folders, same)
        self.assertTrue(checks["mapper_affinity"] and checks["mapper_libraries"])
        self.save(dict(a, libraries={"opencv": "b"}), 1)
        self.assertFalse(affinity.affinity_evidence(self.folders, same)["mapper_libraries"])
        self.assertFalse(affinity.affinity_evidence(self.folders, [launch(3), launch(0)])["mapper_affinity"])

    def test_previous_sessions_do_not_gain_fabricated_execution_proof(self):
        old = [{}, {}]
        self.assertEqual(affinity.affinity_evidence(self.folders, old), {})
        self.save({})
        self.assertFalse(affinity.affinity_evidence(self.folders, old)["mapper_affinity"])
