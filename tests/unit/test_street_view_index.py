"""三路视图索引必须覆盖同一尾段，完整保留估计和原始 CDR 语义。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.simulation.street import livo_review
from embodied_navigation.simulation.street.rtx_audit import LIO_CLOUD, LIO_ODOMETRY, POST_STATUS, POST_VIO
from embodied_navigation.simulation.street.livo_replay import replay_budget
from embodied_navigation.simulation.street.livo_review import verified_output
from embodied_navigation.simulation.street.view_index import (
    VIEW_INDEX, VIEW_TOPICS, checked_payloads, write_index,
)


class ViewIndexTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()
        (self.root / "observer").mkdir()
        self.log = self.root / "observer/runner.log"
        self.log.write_text("".join(f"[DEMO_SYNC] camera={stamp} imu_count=20 complete=1\n"
                                    for stamp in ("4.000000000", "4.099999999", "4.200000000", "4.300000000")))
        self.stamps = [4_099_999_999, 4_200_000_000, 4_300_000_000]
        self.samples = [(t, {name: f"{name}-{t}".encode() for name in VIEW_TOPICS}, {}, i != 1)
                        for i, t in enumerate(self.stamps)]
        self.assertEqual(write_index(self.root, self.samples), 2)
        self.index = self.root / VIEW_INDEX
        self.receipt = dict(view_input=VIEW_INDEX, metadata_sha256={"estimates": "估计元数据"},
                            files={VIEW_INDEX: sha256_file(self.index), "estimates/poses.mcap": "估计"},
                            first_ns=self.stamps[0], last_ns=self.stamps[-1], paired=3, camera_before_estimates=2,
                            imu_count=80, sync_samples=4, visual_updates=2, without_visual_update=1)

    def verify(self, **changes):
        return verified_output(self.root, "view-input", {**self.receipt, **changes})

    def test_default_and_indexed_budget(self):
        self.assertEqual(replay_budget(2371), 2 * 1024**3 + 2371 * 4 * 1024**2)
        need = replay_budget(2371, indexed_views=True)
        self.assertGreaterEqual(need, 2 * 1024**3 + 2371 * 1_290_658)
        self.assertLess(need, 7 * 1024**3)

    def test_original_bytes_and_private_only(self):
        self.assertEqual(self.verify(), self.index)
        self.assertFalse((self.root / "view-input").exists())
        self.assertEqual(self.index.relative_to(self.root).parts[0], "private")
        self.assertNotIn(self.samples[0][1][VIEW_TOPICS[0]], self.index.read_bytes())
        self.assertEqual(list(checked_payloads(self.index, self.samples)), [s[:3] for s in self.samples])
        for topic in VIEW_TOPICS:
            changed = list(self.samples)
            stamp, payloads, group, updated = changed[1]
            changed[1] = stamp, {**payloads, topic: bytes(len(payloads[topic]))}, group, updated
            with self.assertRaisesRegex(ValueError, "CDR"):
                list(checked_payloads(self.index, changed))
        for sequence in (self.samples[:-1], self.samples + self.samples[-1:], self.samples[::-1]):
            with self.assertRaises(ValueError):
                list(checked_payloads(self.index, sequence))

    def test_wire_manifest_and_log_cannot_diverge(self):
        for key in ("first_ns", "last_ns", "paired", "camera_before_estimates", "imu_count",
                    "sync_samples", "visual_updates", "without_visual_update"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                self.verify(**{key: self.receipt[key] + 1})
        original = self.log.read_text()
        for replacement in (original.replace("4.200000000", "4.200000001"),
                            original.replace("complete=1", "complete=0", 1)):
            self.log.write_text(replacement)
            with self.assertRaises(ValueError):
                self.verify()
        self.log.write_text(original)
        self.index.write_bytes(self.index.read_bytes().replace(b'"bytes":', b'"bytes": ', 1))
        with self.assertRaises(ValueError):
            self.verify()

    def test_new_digest_cannot_hide_incomplete_or_invalid_index(self):
        lines = self.index.read_text().splitlines()
        for bad in (lines[:-1], lines + lines[:1], lines[::-1], [lines[0], lines[0], lines[2]],
                    [lines[0], lines[1].replace("4200000000", "4200000001"), lines[2]]):
            self.index.write_text("\n".join(bad) + "\n")
            with self.assertRaises(ValueError):
                self.verify(files={VIEW_INDEX: sha256_file(self.index)})
        for error in ("extra", "missing", "hash", "length", "type"):
            first = json.loads(lines[0])
            entry = first["cdr"][VIEW_TOPICS[0]]
            if error == "extra":
                first["cdr"]["/other"] = entry
            elif error == "missing":
                del first["cdr"][VIEW_TOPICS[1]]
            elif error == "hash":
                entry["sha256"] = "x" * 64
            elif error == "length":
                entry["bytes"] = 0
            else:
                first["stamp_ns"] = float(self.stamps[0])
            self.index.write_text("\n".join([json.dumps(first, separators=(",", ":")), *lines[1:]]) + "\n")
            with self.subTest(error=error), self.assertRaises(ValueError):
                self.verify(files={VIEW_INDEX: sha256_file(self.index)})

    def test_mixed_bags_and_missing_private_file_are_rejected(self):
        with self.assertRaises(ValueError):
            self.verify(files={**self.receipt["files"], "view-input/extra.mcap": "混入"})
        with self.assertRaises(ValueError):
            self.verify(view_input="elsewhere")
        extra = self.index.parent / "extra.mcap"
        extra.touch()
        with self.assertRaises(ValueError):
            self.verify()
        extra.unlink()
        self.index.unlink()
        with self.assertRaises(ValueError):
            self.verify()

    def test_unconfirmed_tail_does_not_publish_index(self):
        def broken():
            yield from self.samples
            raise ValueError("未确认尾段")

        replay = self.root / "unfinished"
        replay.mkdir()
        with self.assertRaisesRegex(ValueError, "未确认尾段"):
            write_index(replay, broken())
        self.assertFalse((replay / VIEW_INDEX).exists())

    def test_both_modes_require_raw_cloud_and_both_pose_stages(self):
        def read(indexed, error):
            ns = SimpleNamespace
            pos = ns(x=1., y=2., z=3.)
            group = {LIO_CLOUD: ns(header=ns(frame_id="dynanav_lio_map"), data=b"cloud")}
            for key in (LIO_ODOMETRY, POST_VIO):
                rotation = ns(x=0., y=0., z=0., w=0. if error == key else 1.)
                group[key] = ns(header=ns(frame_id="dynanav_lio_map"), child_frame_id="go2_imu",
                                pose=ns(pose=ns(position=pos, orientation=rotation)))
            if error == LIO_CLOUD:
                group[LIO_CLOUD].data = b""
            group[POST_STATUS] = ns(data=json.dumps(dict(image_stamp_ns=30, state_stage="post_vio",
                                                        pose_source="livo_post_vio",
                                                        visual_update_applied=None if error == POST_STATUS else True)))
            if indexed:
                group = {k: (v, k.encode()) for k, v in group.items()}
            estimates = ((t, group) for t in [30])
            images = ((t, b"rgb") for t in ([10, 30] if error == "sync" else [10, 20, 30]))
            with patch.object(livo_review, "estimate_groups", return_value=estimates), \
                    patch.object(livo_review, "recorded_images", return_value=images):
                return list(livo_review._view_pairs(self.root, self.root, [20, 30], 1, with_cdr=indexed))

        for indexed in (False, True):
            rows = read(indexed, None)
            self.assertEqual([row[0] for row in rows], [30])
            self.assertTrue(rows[0][3])
            if indexed:
                self.assertEqual(rows[0][1][LIO_CLOUD], LIO_CLOUD.encode())
            for defect in ("sync", LIO_CLOUD, LIO_ODOMETRY, POST_VIO, POST_STATUS):
                with self.subTest(indexed=indexed, defect=defect), self.assertRaises(ValueError):
                    read(indexed, defect)
