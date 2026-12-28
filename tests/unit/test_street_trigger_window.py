"""仅凭本体测量留存单段抢占瞬间，验证存档对撤销判定和拒绝条件无影响。"""

from contextlib import ExitStack
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

import numpy as np

from embodied_navigation.agent.adapters import street_proximity as guard


class TriggerWindow(unittest.TestCase):
    def watch(self, points, *, enabled=True, cancel_status="cancelled", failure=False, close=False):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        folder = root / "measured" / "egoview"
        folder.mkdir(parents=True)
        port = Mock()
        events = []
        stamps = [1_000_000_000 + i * 100_000_000 for i in range(len(points))]
        views, states = [], []
        for stamp, location in zip(stamps, points):
            grid = np.full((192, 192), -1, dtype=np.int8)
            if location:
                x, y = location
                grid[94-x:96-x, 94-y:96-y] = 1
            views.append(dict(stamp_ns=stamp, resolution_m=.1, local_occupancy=grid,
                              front_bev_rgb="忽略图像", extra="不得落盘的额外字段"))
            states.append(("tracking", dict(seq=1, stamp_ns=stamp+100_000_000, requested=(1., 0., 0.))))
        states.append(("completed" if close else "tracking", None))
        port.leg_status.side_effect = states

        def cancel(seq):
            events.append("cancel")
            return dict(status=cancel_status)

        write = guard._write_trigger

        def save(path, rows):
            events.append("file")
            if failure:
                raise OSError("无法写入")
            write(path, rows)

        port.cancel_leg.side_effect = cancel
        with ExitStack() as stack:
            for name, val in [("observation_folder", Mock(return_value=folder)),
                              ("load_json", Mock(return_value=dict(status="observing", started_monotonic_ns=1))),
                              ("StreetGo2", Mock(return_value=port)), ("read_latest", Mock(side_effect=views)),
                              ("_write_trigger", save), ("time", Mock(monotonic_ns=Mock(return_value=1),
                                                                     monotonic=Mock(return_value=0.)))]:
                stack.enter_context(patch.object(guard, name, val))
            if failure:
                stack.enter_context(self.assertLogs(guard.__name__, level="WARNING"))
            options = dict(archive_trigger=True) if enabled else {}
            result = guard.watch_leg(root, 1, **options)
        port.close.assert_called_once()
        if close:
            port.cancel_leg.assert_not_called()
        else:
            port.cancel_leg.assert_called_once_with(1)
        log = next(folder.parent.glob("proximity-*.jsonl"))
        self.assertEqual(json.loads(log.read_text().splitlines()[-1])["status"], result["status"])
        return result, log.with_suffix(".npz"), events, views

    def test_dynamic_exact_last_five_recompute_and_whitelist(self):
        points = [None]*4 + [(16, 12), (15, 11), (14, 10)]
        off, absent, events, _ = self.watch(points, enabled=False)
        self.assertEqual(events, ["cancel"])
        self.assertFalse(absent.exists())
        result, path, events, views = self.watch(points)
        self.assertEqual(events, ["cancel", "file"])
        self.assertEqual(result, off)
        self.assertEqual(result["decision"]["reason"], "converging_returns")
        with np.load(path, allow_pickle=False) as f:
            self.assertEqual(set(f.files), {"stamp_ns", "control_stamp_ns", "requested", "resolution_m",
                                            "local_occupancy", "center_offsets", "centers_xy_m",
                                            "previous_index", "velocity_xy_mps"})
            np.testing.assert_array_equal(f["local_occupancy"], [v["local_occupancy"] for v in views[-5:]])
            np.testing.assert_array_equal(f["stamp_ns"], [v["stamp_ns"] for v in views[-5:]])
            np.testing.assert_array_equal(f["control_stamp_ns"], f["stamp_ns"]+100_000_000)
            np.testing.assert_array_equal(f["previous_index"], [-1, 0, 0])
            p = guard.ProximityPolicy()
            for i, stamp in enumerate(f["stamp_ns"]):
                replay = p.evaluate(dict(stamp_ns=int(stamp), resolution_m=f["resolution_m"][i],
                                         local_occupancy=f["local_occupancy"][i]), f["requested"][i])
                first, last = f["center_offsets"][i:i+2]
                np.testing.assert_array_equal(p.centers, f["centers_xy_m"][first:last])
                for j, v in p.recent.items():
                    np.testing.assert_array_equal(v, f["velocity_xy_mps"][first+j])
            self.assertEqual(replay, result["decision"])

    def test_static_first_frame_and_io_failure_cannot_convert_unconfirmed(self):
        expected, path, events, _ = self.watch([(5, 0)], cancel_status="unconfirmed")
        self.assertEqual(expected["decision"]["reason"], "swept_return")
        self.assertEqual(events, ["cancel", "file"])
        with np.load(path, allow_pickle=False) as f:
            self.assertEqual(f["local_occupancy"].shape, (1, 192, 192))
        actual, missing, events, _ = self.watch([(5, 0)], cancel_status="unconfirmed", failure=True)
        self.assertEqual(events, ["cancel", "file"])
        self.assertEqual(actual, expected)
        self.assertFalse(missing.exists())

    def test_completed_without_trigger_has_no_archive(self):
        result, path, events, _ = self.watch([None, None], close=True)
        self.assertEqual(result["status"], "completed")
        self.assertEqual(events, [])
        self.assertFalse(path.exists())

    def test_bound_and_exclusive_output(self):
        # 72×72 格，每团最少三格。真实八连通条件会让总团数进一步减少。
        n = 72 * 72 // 3
        centers = np.ones((n, 2))
        pairs = {i: (i, centers[i]) for i in range(n)}
        grid = np.zeros((192, 192), dtype=np.int8)
        rows = [(i, i, (1., 0., 0.), .1, grid, centers, pairs) for i in range(5)]
        with TemporaryDirectory() as tmp:
            path = Path(tmp) / "example.npz"
            guard._write_trigger(path, rows)
            self.assertLessEqual(path.stat().st_size, 512*1024)
            with np.load(path, allow_pickle=False) as f:
                np.testing.assert_array_equal(f["previous_index"][:n], -2)
                np.testing.assert_array_equal(f["previous_index"][n:2*n], np.arange(n))
            with self.assertRaises(FileExistsError):
                guard._write_trigger(path, rows)
