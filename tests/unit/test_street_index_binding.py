"""索引模式须重核七路源字节。源清单与旧审计彼此相等仍不足以证明当前分片未被替换。"""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.simulation.street.livo_integrity import source_receipt
from embodied_navigation.simulation.street.rtx_audit import mcap_inventory
from embodied_navigation.simulation.street.native_score import verified_replay_source
from embodied_navigation.simulation.street.view_index import VIEW_INDEX


class IndexSourceBinding(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.runs = Path(tmp.name).resolve()
        self.replay = self.runs / "replay"
        self.replay.mkdir()
        source = self.runs / "source"
        sensors = source / "sensors"
        sensors.mkdir(parents=True)
        self.data = sensors / "piece.mcap"
        self.data.write_bytes(b"abcd")
        files = mcap_inventory(sensors)
        atomic_write_json(source / "manifest.json", dict(status="recorded", commit="capture"))
        atomic_write_json(source / "audit.json", dict(complete=True, files=files))
        comparison = dict(view_input=VIEW_INDEX, files={VIEW_INDEX: "index"},
                          metadata_sha256={"estimates": "estimates"})
        self.ref = dict(status="replayed", fast_livo_complete_scan=True, source_commit="capture",
                        source_bag="source/sensors", files=files, source_receipt=source_receipt(source),
                        sensor_metadata_sha256="metadata", comparison=comparison)

    def verify(self, ref):
        atomic_write_json(self.replay / "manifest.json", ref)
        verified_replay_source(self.replay, self.runs)

    def test_raw_equal_length_substitution_and_unlisted_shard(self):
        self.data.write_bytes(b"bcda")
        with self.assertRaisesRegex(ValueError, "源包分片"):
            self.verify(self.ref)
        self.data.write_bytes(b"abcd")
        self.data.with_name("extra.mcap").write_bytes(b"x")
        with self.assertRaisesRegex(ValueError, "源包分片"):
            self.verify(self.ref)

    def test_index_cannot_fall_back_to_legacy_source_checks(self):
        for key in ("source_receipt", "sensor_metadata_sha256", "metadata_sha256"):
            ref = deepcopy(self.ref)
            del (ref["comparison"] if key == "metadata_sha256" else ref)[key]
            with self.subTest(key=key), self.assertRaisesRegex(ValueError, "索引复播缺少"):
                self.verify(ref)
        del self.ref["comparison"]["view_input"]
        with self.assertRaisesRegex(ValueError, "索引声明"):
            self.verify(self.ref)

    def test_index_required_before_scoring_even_with_the_original_raw_bytes(self):
        with self.assertRaisesRegex(ValueError, "同步记录"):
            self.verify(self.ref)
