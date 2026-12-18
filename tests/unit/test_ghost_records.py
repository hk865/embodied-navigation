"""历史面退役记录的时序、身份和评价分母。"""
import csv
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from embodied_navigation.localization_mapping.ghost_research.records import (
    batches, deferred_outcomes, event_clocks, journal, peak, read_events,
)


class TestGhostRecords(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)
        self.event = dict(id=5, time=4, first_free=3., last_hit=1, votes=3, margin=.3,
                          half=.125, radius=.1, view_change=.06)

    def events(self, *rows):
        with (self.root/"ghost_events.csv").open("w") as f:
            w = csv.DictWriter(f, fieldnames=list(self.event))
            w.writeheader()
            w.writerows(rows)

    def test_last_hit_censored_and_box_volume(self):
        self.events(self.event, dict(self.event, id=6, view_change=.03, last_hit=-1))
        info = read_events(self.root, 2)
        self.assertEqual(info["last_known"], 1)
        self.assertEqual(info["last_hit_age_s"], 3.)
        self.assertEqual(info["exempt_without_hit"], 1)
        self.assertAlmostEqual(info["box_m3"], 2*.25**3)
        self.assertAlmostEqual(info["face_m2"], 2*.25**2)

    def test_short_history_and_late_hit_invalid(self):
        for edit in (dict(last_hit=3.1), dict(first_free=3.5), dict(votes=2), dict(margin=.2)):
            with self.subTest(**edit):
                self.events(dict(self.event, **edit))
                with self.assertRaises(ValueError):
                    read_events(self.root, 1)

    def test_missing_and_duplicate_records(self):
        self.events()
        self.assertEqual(read_events(self.root, 0), {})
        with self.assertRaisesRegex(ValueError, "incomplete"):
            read_events(self.root, 1)
        self.events(self.event, self.event)
        with self.assertRaisesRegex(ValueError, "duplicate"):
            read_events(self.root, 2)

    def test_receipt_and_trace(self):
        d = self.root/"reserve-off-E"/"sample"/"00O"
        d.mkdir(parents=True)
        cfg = dict(maintenance_workers=4, seconds=0, maintenance="off")
        receipt = dict(complete=True, config=cfg, post_vio_odometry=dict(n=3),
                       applied=2, elapsed_s=.2, library="sample")
        dest = d/"receipt.json"
        dest.write_text(json.dumps(receipt))
        self.assertEqual(list(batches(self.root)), [])
        (d/"laser.csv").touch()
        self.assertEqual(list(batches(self.root)), [d])
        self.assertEqual(journal(d)["frames"], 3)
        cfg["maintenance"] = "guarded"
        dest.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "missing maintenance"):
            journal(d)
        cfg["seconds"] = 1
        dest.write_text(json.dumps(receipt))
        with self.assertRaisesRegex(ValueError, "complete"):
            journal(d)

    def test_peak_units(self):
        p = self.root/"evidence.txt"
        p.write_text("Maximum resident set size (kbytes): 3072\n")
        self.assertEqual(peak(p), 3.)

    def test_true_laser_tail_and_false_tail(self):
        laser, pub = self.root/"laser.csv", self.root/"aft_mapped_to_init.tum"
        laser.write_text("time,n\n3.0,6\n4.0,7\n4.1,8\n")
        pub.write_text("3 2\n4 4\n4.10000001 2\n")
        data = np.array([(3., 0), (4., 1)], dtype=[("time", float), ("retired", int)])
        tail = event_clocks(self.root, data["time"])
        np.testing.assert_array_equal(tail, [4.1])
        self.events(self.event, dict(self.event, id=6, time=4.1))
        self.assertEqual(read_events(self.root, 1, data, tail)["events"], 2)
        self.events(self.event, dict(self.event, id=6, time=4.2))
        with self.assertRaisesRegex(ValueError, "unknown event time"):
            read_events(self.root, 1, data, tail)
        self.events(dict(self.event, id=6, time=4.1))
        with self.assertRaisesRegex(ValueError, "event mismatch"):
            read_events(self.root, 1, data, tail)
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            event_clocks(self.root, np.array([3., 4.1]))

    def test_cache_epoch_restart_keeps_tree_id(self):
        held = dict(id="4109", version="4", first_free="2", time="3", deferred="1")
        other = dict(held, id="48")
        events = [dict(held, time="42", version="1", first_free="39"), dict(other, time="4")]
        result = deferred_outcomes([held, dict(held, time="3.3"), other], events)
        self.assertEqual(result, dict(held=3, held_ids=2, late_removed_ids=2,
                                      held_episodes=2, same_episode_removed=1))
