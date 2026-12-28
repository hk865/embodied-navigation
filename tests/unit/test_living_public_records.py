"""交互通道不接收问卷、导览标注与行人短时状态。避免解析器覆盖较早的记录。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from zipfile import ZipFile

import numpy as np

from embodied_navigation.simulation.street.living import boundary


class ReviewedMail(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name)
        self.blocked = boundary.keywords(dict(actors=[]))

    def test_private_supplements_cannot_return_to_inputs(self):
        for name in ("routine_evidence", "routine_evidence_recorded", "qa_scoring", "memory_items", "wayfinding",
                     "guideposts", "first_joint_ns", "watched_person", "watched_bag", "bag_seen",
                     "first_unattended", "startle_count", "social_startle_penalty", "patient_fall_event_id"):
            for row in ({name: 0}, json.dumps({name.upper(): []})):
                with self.subTest(name=name), self.assertRaises(ValueError):
                    boundary.check_public({"diagnostic": [row]}, self.blocked)

    def test_first_value_is_not_silently_overwritten(self):
        text = '{"diagnostics":{"extra":{"traits":1},"extra":null}}'
        with self.assertRaisesRegex(ValueError, "重复键"):
            boundary.check_public({"nested": text}, self.blocked)
        for file in ("observation.json", "receipts.jsonl", "index.jsonl"):
            path = self.folder / file
            path.write_text(text, encoding="utf-8")
            with self.subTest(file=file), self.assertRaisesRegex(ValueError, "重复键"):
                list(boundary._mail_rows(path))

    def test_scan_yaml_and_trace_reject_duplicate_fields(self):
        path = self.folder / "scan_parameters_6.yaml"
        path.write_text("/**:\n  ros__parameters:\n    trace: {actor: 1}\n    trace: 0\n", encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "重复键"):
            boundary._scan_evidence(path, path.name, self.blocked)
        path = self.folder / "summary.json"
        path.write_text('{"trace":{"actor":1},"trace":0}', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "重复键"):
            boundary._scan_evidence(path, "scan_voxel_6/summary.json", self.blocked)

    def test_map_provenance_and_column_names_are_unique(self):
        path = self.folder / "map.npz"
        columns = {k: np.ones(1) for k in boundary.MEASURED}
        columns["provenance_json"] = '{"trace":{"actor":1},"trace":0}'
        np.savez(path, **columns)
        with self.assertRaisesRegex(ValueError, "重复键"):
            boundary._map(path, self.blocked)
        with ZipFile(path, "a") as archive, self.assertWarns(UserWarning):
            archive.writestr("points_xyz_m.npy", b"extra")
        with self.assertRaisesRegex(ValueError, "未授权数组"):
            boundary._map(path, self.blocked)
