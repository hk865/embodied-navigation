"""用小型只读归档检查双联图边界。只比较传感器像素，不启 ROS、仿真器或控制器。"""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
from unittest import TestCase

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from embodied_navigation.perception.street_observer import TOPICS, coverage_counts, coverage_table
from embodied_navigation.simulation.street.living import boundary
from embodied_navigation.simulation.street.living.observer_audit import ObserverAudit
from embodied_navigation.visualization.street_bev import front_and_bev


START = 1_000_000_000
TTL = 400_000_000
FIRST = 199_999_999
LAST = 300_000_000


class EgoEvidenceTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.run = Path(tmp.name).resolve()
        self.root = self.run / "measured/egoview"
        self.samples = self.root / "samples"
        self.frames = {}

    def observer(self):
        return ObserverAudit(self.run, boundary._rgb)

    def finish(self):
        observer = self.observer()
        for stamp, image in self.frames.items():
            observer.check_rgb(stamp, image)
        return observer.finish()

    def create(self, stamps=(FIRST, LAST), kept=(FIRST, LAST), written=None):
        from PIL import Image

        self.samples.mkdir(parents=True)
        total = np.zeros((4, 3), dtype=np.int64)
        latest = dict(started_monotonic_ns=START, first_arrival_monotonic_ns=None, stamp_ns=None,
                      valid_until_monotonic_ns=None, coverage=coverage_table(total), stale=True)
        for i, stamp in enumerate(stamps):
            rgb = (np.arange(20 * 30 * 3).reshape(20, 30, 3) + i).astype("u1")
            self.frames[stamp] = SimpleNamespace(data=rgb.tobytes(), height=20, width=30)
            cells = np.full((192, 192), -1, dtype=np.int8)
            cells[i:8, 40:100] = 0
            cells[110:142, 66:72] = 1
            panel = front_and_bev(rgb, cells, .1)
            coverage = coverage_counts(cells)
            total += coverage
            arrival = START + i * 80_000_000
            arrays = dict(stamp_ns=stamp, rgb_stamp_ns=stamp, lio_cloud_stamp_ns=stamp, lio_odometry_stamp_ns=stamp,
                          first_arrival_monotonic_ns=arrival, started_monotonic_ns=START,
                          valid_until_monotonic_ns=arrival+TTL, coverage_counts=coverage, front_bev_rgb=panel,
                          resolution_m=.1, local_occupancy=cells)
            if stamp in kept:
                np.savez(self.samples / f"{stamp}.npz", **arrays)
            if stamp == stamps[-1]:
                np.savez(self.root / "latest.npz", **arrays)
                Image.fromarray(panel).save(self.root / "latest.png")
                latest.update(stamp_ns=stamp, first_arrival_monotonic_ns=arrival, valid_until_monotonic_ns=arrival+TTL,
                              coverage=coverage_table(coverage))
        n = len(stamps)
        info = dict(received=n, rejected_stamp=0, unpaired=0, silence_s=.1, longest_silence_s=1.)
        summary = dict(status="sigterm", elapsed_wall_s=1., started_monotonic_ns=START, ttl_ns=TTL,
                       streams={topic: info for topic in TOPICS}, matched=n, discarded_groups={},
                       pending_groups=0, superseded=0, invalid_measurements=0, rendered=n, stale_at_render=0,
                       first_stamp_ns=stamps[0] if stamps else None, last_stamp_ns=stamps[-1] if stamps else None,
                       stale=True, archive_written=len(kept) if written is None else written,
                       archive_retained=len(kept), coverage=coverage_table(total))
        atomic_write_json(self.root / "summary.json", summary)
        atomic_write_json(self.root / "latest.json", latest)

    def reject_json(self, file, transform):
        path = self.root / file
        old = load_json(path)
        value = load_json(path)
        transform(value)
        atomic_write_json(path, value)
        with self.assertRaises(ValueError):
            self.finish()
        atomic_write_json(path, old)

    def reject_sample(self, transform):
        path = self.samples / f"{FIRST}.npz"
        original = path.read_bytes()
        with np.load(path, allow_pickle=False) as arr:
            values = dict(arr)
        transform(values)
        np.savez(path, **values)
        with self.assertRaises(ValueError):
            self.finish()
        path.write_bytes(original)

    def test_disabled_is_explicit_and_distinct_from_stopped_empty(self):
        self.assertEqual(self.finish()["status"], "not_sampled")
        self.create((), ())
        report = self.finish()
        self.assertEqual(report["status"], "no_frames")
        self.assertTrue(report["enabled"])
        self.assertEqual(report["verified_unique_frames"], 0)

    def test_latest_is_not_double_counted_and_original_pixels_must_match(self):
        self.create()
        report = self.finish()
        self.assertEqual(report["status"], "verified")
        self.assertEqual(report["verified_unique_frames"], 2)
        self.assertEqual(report["retained_samples"], 2)
        self.assertEqual(report["unretained_frames"], 0)
        self.assertEqual(report["first_stamp_ns"], FIRST)
        self.assertEqual(len(report["files"]), 6)
        self.assertIn("无法独立", report["scope"])
        self.frames[FIRST] = self.frames[LAST]
        with self.assertRaisesRegex(ValueError, "重绘"):
            self.finish()

    def test_eviction_and_unsampled_intervals_only_bound_the_residual_counts(self):
        self.create((FIRST, LAST, LAST+10, LAST+100), (LAST,), 2)
        report = self.finish()
        self.assertEqual(report["verified_unique_frames"], 2)
        self.assertEqual(report["unretained_frames"], 2)
        self.assertEqual(report["rendered"], 4)
        self.reject_json("summary.json", lambda r: r.update(archive_written=1))

    def test_missing_or_shifted_raw_exposure(self):
        self.create()
        self.frames[FIRST+1] = self.frames.pop(FIRST)
        with self.assertRaisesRegex(ValueError, "缺少"):
            self.finish()

    def test_streams_stop_and_pairing_counters(self):
        self.create()
        for change in (dict(status="observing"), dict(status="failed"), dict(stale=False),
                       dict(matched=4), dict(archive_retained=1), dict(stale_at_render=3),
                       dict(ttl_ns=TTL+1), dict(pending_groups=1), dict(discarded_groups={"shutdown": 1}),
                       dict(started_monotonic_ns=START-1), dict(actor_name="不可保留")):
            with self.subTest(change=change):
                self.reject_json("summary.json", lambda row: row.update(change))
        self.reject_json("summary.json", lambda r: r["streams"].update({"/other": {}}))
        self.reject_json("summary.json", lambda r: r["streams"][TOPICS[0]].update(received=1))
        self.reject_json("summary.json", lambda r: r["streams"][TOPICS[1]].update(silence_s=1.1))
        self.reject_json("summary.json", lambda r: r["streams"][TOPICS[2]].update(npc_state={}))
        for change in (dict(stamp_ns=LAST-1), dict(stale=False), dict(stale=1), dict(actor_id=1),
                       dict(valid_until_monotonic_ns=1), dict(first_arrival_monotonic_ns=START)):
            self.reject_json("latest.json", lambda row: row.update(change))
        self.reject_json("latest.json", lambda r: r["coverage"]["front"].update(unknown_fraction=None))
        self.reject_json("summary.json", lambda r: r["coverage"]["left"].update(obstacle=500_000))

    def test_duplicate_json_key_cannot_hide_an_extra_field(self):
        self.create()
        file = self.root / "latest.json"
        file.write_bytes(b'{"stale":false,' + file.read_bytes()[1:])
        with self.assertRaisesRegex(ValueError, "重复键"):
            self.finish()

    def test_exact_three_sources_and_ttl_without_one_ns_slack(self):
        self.create()
        for field in ("rgb_stamp_ns", "lio_cloud_stamp_ns", "lio_odometry_stamp_ns", "stamp_ns",
                      "valid_until_monotonic_ns", "started_monotonic_ns", "first_arrival_monotonic_ns"):
            with self.subTest(field=field):
                self.reject_sample(lambda a: a.update({field: int(a[field])+1}))
        self.reject_sample(lambda a: a.pop("lio_cloud_stamp_ns"))
        self.reject_sample(lambda a: a.update(lio_odometry_stamp_ns=float(FIRST)))

    def test_npz_white_list_resolution_and_grid(self):
        self.create()
        self.reject_sample(lambda a: a.update(labels=np.zeros(2)))
        self.reject_sample(lambda a: a.update(resolution_m=.2))
        self.reject_sample(lambda a: a.update(local_occupancy=a["local_occupancy"].astype("i2")))
        self.reject_sample(lambda a: a["local_occupancy"].fill(2))
        self.reject_sample(lambda a: a["coverage_counts"].fill(0))
        self.reject_sample(lambda a: a.update(front_bev_rgb=a["front_bev_rgb"][:, :, :2]))
        for column in (30, 530):
            self.reject_sample(lambda a: a["front_bev_rgb"].__setitem__((40, column, 0), 242))
        with (self.samples / f"{FIRST}.npz").open("ab") as handle:
            handle.write(b"actor_id")
        with self.assertRaisesRegex(ValueError, "额外内容"):
            self.finish()

    def test_index_and_symlinks_cannot_redirect(self):
        self.create()
        sample = self.samples / f"{FIRST}.npz"
        changed = self.samples / f"{FIRST+1}.npz"
        sample.rename(changed)
        with self.assertRaises(ValueError):
            self.finish()
        changed.unlink()
        sample.symlink_to(self.root / "latest.npz")
        with self.assertRaisesRegex(ValueError, "链接"):
            self.finish()

    def test_png_and_directory_must_not_change_during_audit(self):
        self.create()
        inspector = self.observer()
        for stamp, frame in self.frames.items():
            inspector.check_rgb(stamp, frame)
        with (self.root / "latest.png").open("ab") as out:
            out.write(b"actor_id")
        with self.assertRaisesRegex(ValueError, "核验期间"):
            inspector.finish()
        with self.assertRaisesRegex(ValueError, "尾部"):
            self.finish()
