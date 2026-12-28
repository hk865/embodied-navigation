"""只读三路前视的同步、隔离、并发上限、过期和存档检验。无需 ROS。"""

from dataclasses import replace
import os
from pathlib import Path
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace as Struct
from unittest import TestCase
from unittest.mock import patch

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from embodied_navigation.visualization.street_bev import near_field_view
from embodied_navigation.perception.street_observer import (
    ExactTriples, Frame, FrameStore, LIO_CLOUD, LIO_ODOMETRY, NS, ObservationOptions,
    ObservationPump, PublisherGuard, RGB, TOPICS, coverage_counts, read_latest,
)


def header(stamp, frame="go2_camera_optical"):
    return Struct(frame_id=frame, stamp=Struct(sec=stamp // NS, nanosec=stamp % NS))


def input_frame(stamp, *, floor=True):
    """有限平面和一个高回波，沿用真实点云的列偏移与点内时间差。"""
    rgb = Struct(header=header(stamp), width=4, height=2, data=bytes((92, 25, 7) * 8),
                 encoding="rgb8", step=12, is_bigendian=False, actor_id="禁止透传")
    p = Struct(x=3.0, y=0.0, z=0.46)
    q = Struct(x=0.0, y=0.0, z=0.0, w=1.0)
    pose = Struct(header=header(stamp, "dynanav_lio_map"), child_frame_id="go2_imu",
                  pose=Struct(pose=Struct(position=p, orientation=q)))
    x, y = np.meshgrid(np.linspace(-3, 3, 60), np.linspace(-3, 3, 60))
    values = np.zeros((x.size if floor else 2, 12), dtype="<f4")
    if floor:
        values[:, 0], values[:, 1] = x.ravel() + p.x, y.ravel()
    values[0, :3] = [4.5, 0, 0.45]
    values[:, 9] = np.linspace(0, 99, len(values))
    columns = ("x", "y", "z", "normal_x", "normal_y", "normal_z", "intensity", "curvature")
    fields = [Struct(name=name, offset=offset, datatype=7, count=1)
              for name, offset in zip(columns, (0, 4, 8, 16, 20, 24, 32, 36))]
    cloud = Struct(header=header(stamp, "dynanav_lio_map"), fields=fields, height=1, width=len(values),
                   row_step=values.nbytes, point_step=48, data=values.tobytes(), is_bigendian=False)
    return Frame(stamp, time.monotonic_ns(), (rgb, cloud, pose))


class PairingTests(TestCase):
    def test_zoom_preserves_measured_cells_even_under_center_and_ticks(self):
        grid = np.full((192, 192), -1, dtype=np.int8)
        grid[96, 96] = grid[96, 86] = grid[76, 96] = grid[63, 66] = 1
        grid[95, 95] = 0
        before = grid.copy()
        image = near_field_view(grid, .1)
        self.assertEqual(image.shape, (384, 384, 3))
        self.assertEqual(int(np.all(image == [255, 171, 76], axis=-1).sum()), 3*36)
        self.assertEqual(int(np.all(image == [111, 200, 183], axis=-1).sum()), 36)
        np.testing.assert_array_equal(grid, before)

    def test_exact_intersection_discards_gaps_without_retiming(self):
        sync = ExactTriples()

        def give(topic, stamp):
            return sync.receive(topic, Struct(header=header(stamp)), now_ns=stamp + 100)

        for topic, stamp in ((RGB, 4), (LIO_CLOUD, 5), (RGB, 5), (RGB, 7), (LIO_ODOMETRY, 4)):
            self.assertIsNone(give(topic, stamp))
        frame = give(LIO_ODOMETRY, 5)
        self.assertEqual((frame.stamp_ns, frame.first_arrival_ns), (5, 105))
        self.assertEqual(len(frame.messages), 3)
        self.assertIsNone(give(LIO_CLOUD, 5))
        self.assertIsNone(give(RGB, 3))
        self.assertIsNone(give(RGB, -1))
        msg = Struct(header=header(9))
        msg.header.stamp.nanosec = NS
        self.assertIsNone(sync.receive(RGB, msg, 42))
        with self.assertRaises(ValueError):
            give("/dynanav/rtx_livo/post_vio_odometry", 17)
        sync.finish()
        self.assertEqual(sync.matched, 1)
        self.assertEqual(sync.rejected, {RGB: 3, LIO_CLOUD: 1, LIO_ODOMETRY: 0})
        for topic in TOPICS:
            self.assertEqual(sync.received[topic], sync.unpaired[topic] + sync.matched + sync.rejected[topic])

    def test_bound_backlog_and_resume_after_silence(self):
        sync = ExactTriples()
        for stamp in range(1, 88):
            sync.receive(RGB, Struct(header=header(stamp)), stamp)
            self.assertLessEqual(len(sync.pending), 32)
        self.assertEqual(sync.discarded["capacity"], 55)
        msg = Struct(header=header(87))
        sync.receive(LIO_ODOMETRY, msg, 100)
        self.assertEqual(sync.receive(LIO_CLOUD, msg, 101).stamp_ns, 87)
        self.assertEqual(sync.unpaired[RGB], 86)
        self.assertFalse(sync.pending)

    def test_publisher_conflicts_and_restarts(self):
        def endpoint(name, gid):
            return Struct(node_namespace="/dynanav", node_name=name, endpoint_gid=[gid])

        endpoints = {RGB: [endpoint("camera", 1)], LIO_CLOUD: [endpoint("lio", 2)],
                     LIO_ODOMETRY: [endpoint("lio", 3)]}
        node = Struct(get_publishers_info_by_topic=endpoints.get)
        guard = PublisherGuard()
        self.assertTrue(guard.check(node))
        endpoints[RGB].append(endpoint("other", 4))
        with self.assertRaises(RuntimeError):
            guard.check(node)
        endpoints[RGB] = [endpoint("camera", 5)]
        with self.assertRaises(RuntimeError):
            guard.check(node)
        endpoints[LIO_ODOMETRY] = [endpoint("other", 3)]
        with self.assertRaises(RuntimeError):
            PublisherGuard().check(node)

    def test_cardinal_bins_count_each_cell_once(self):
        cells = np.full((192, 192), -1, dtype=np.int8)
        cells[12, 95] = 0
        cells[95, 12] = cells[179, 95] = cells[95, 179] = 1
        counts = coverage_counts(cells)
        np.testing.assert_array_equal(counts[:, 0], [9215] * 4)
        np.testing.assert_array_equal(counts[:, 1], [1, 0, 0, 0])
        np.testing.assert_array_equal(counts[:, 2], [0, 1, 1, 1])
        cells[0, 0] = 2
        with self.assertRaises(ValueError):
            coverage_counts(cells)


class ObservationTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        env = patch.dict(os.environ, PROJECT_DATA_ROOT=tmp.name)
        env.start()
        self.addCleanup(env.stop)
        self.run = Path(tmp.name).resolve() / "embodied-navigation/runs/street-game-simulation/test"
        self.run.mkdir(parents=True)
        self.folder = self.run / "measured/egoview"
        self.options = ObservationOptions(self.folder, 18, (0.02, 0, -0.005), archive_count=2, stale_s=5.0)

    def test_scope_calibration_and_session(self):
        for changes in (dict(imu_mount=(1, 2)), dict(imu_mount=(1, 2, float("nan"))),
                        dict(domain=-1), dict(domain=233), dict(max_hz=0), dict(duration_s=-1),
                        dict(stale_s=float("inf")), dict(archive_count=-1)):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                replace(self.options, **changes)
        for target in ("native/capture/interactive", "private", "measured", "egoview", "interactive_frames"):
            with self.assertRaises(ValueError):
                FrameStore(replace(self.options, output=self.run / target))
        (self.run / "measured").symlink_to(self.run)
        with self.assertRaises(ValueError):
            FrameStore(self.options)
        (self.run / "measured").unlink()
        FrameStore(self.options)
        with self.assertRaises(FileExistsError):
            FrameStore(self.options)

    def test_real_geometry_tristate_and_bounded_immutable_samples(self):
        from PIL import Image

        store = FrameStore(self.options)
        for stamp in (NS, NS + 5, 2 * NS, 3 * NS):
            result = store.render(input_frame(stamp))
            self.assertEqual(result[0], stamp)
        self.assertEqual(store.written, 3)
        self.assertEqual(sorted(p.name for p in store.samples.iterdir()), ["2000000000.npz", "3000000000.npz"])
        with np.load(store.samples / "2000000000.npz", allow_pickle=False) as old:
            self.assertEqual(int(old["stamp_ns"]), 2 * NS)
        with np.load(self.folder / "latest.npz", allow_pickle=False) as now:
            self.assertEqual(set(now.files), {"front_bev_rgb", "stamp_ns", "resolution_m", "local_occupancy",
                                               "rgb_stamp_ns", "lio_cloud_stamp_ns", "lio_odometry_stamp_ns",
                                               "started_monotonic_ns", "first_arrival_monotonic_ns",
                                               "valid_until_monotonic_ns", "coverage_counts"})
            self.assertEqual(int(now["stamp_ns"]), 3 * NS)
            for source in ("rgb_stamp_ns", "lio_cloud_stamp_ns", "lio_odometry_stamp_ns"):
                self.assertEqual(int(now[source]), 3 * NS)
            self.assertEqual(now["front_bev_rgb"].shape, (384, 768, 3))
            with Image.open(self.folder / "latest.png") as png:
                np.testing.assert_array_equal(np.asarray(png), now["front_bev_rgb"])
            cells = now["local_occupancy"]
            self.assertEqual(set(np.unique(cells)), {-1, 0, 1})
            self.assertGreater(now["coverage_counts"][0, 2], 0)
            np.testing.assert_array_equal(now["coverage_counts"], coverage_counts(cells))

    def test_empty_floor_is_valid_unknown_and_malformed_data_never_replaces_good(self):
        store = FrameStore(replace(self.options, archive_count=0))
        frame = input_frame(NS, floor=False)
        self.assertEqual(store.render(frame)[2].sum(axis=0).tolist(), [192 * 192, 0, 0])
        self.assertFalse(list(store.samples.iterdir()))
        invalid = input_frame(2 * NS)
        invalid.messages[2].header.stamp.nanosec = 1
        self.assertIsNone(store.render(invalid))
        invalid = input_frame(3 * NS)
        invalid.messages[1].fields[0].name = "label"
        self.assertIsNone(store.render(invalid))
        with np.load(self.folder / "latest.npz") as view:
            self.assertEqual(int(view["stamp_ns"]), NS)

    def test_silence_and_partial_end_are_reported_with_no_frame(self):
        pump = ObservationPump(self.options)
        pump.tick()
        self.assertIsNone(read_latest(self.folder))
        pump.receive(RGB, input_frame(NS).messages[0])
        report = pump.close("duration")
        self.assertEqual(report["streams"][RGB]["unpaired"], 1)
        self.assertEqual(report["streams"][LIO_CLOUD]["received"], 0)
        self.assertGreater(report["streams"][LIO_CLOUD]["silence_s"], 0)
        self.assertEqual(report["matched"], 0)
        self.assertTrue(report["stale"])
        self.assertEqual(report, load_json(self.folder / "summary.json"))
        self.assertFalse((self.folder / "latest.npz").exists())

    def test_saturating_input_latest_only_ttl_and_shutdown(self):
        pump = ObservationPump(self.options)
        try:
            for i in range(1, 8):
                for topic, message in zip(TOPICS, input_frame(i * NS).messages):
                    pump.receive(topic, message)
            pump.tick()
            pump.active.result()
            pump.tick()
            latest = read_latest(self.folder)
            self.assertEqual(latest["stamp_ns"], 7 * NS)
            self.assertEqual(set(latest), {"stamp_ns", "local_occupancy", "resolution_m",
                                           "front_bev_rgb", "coverage_counts"})
            index = self.folder / "latest.json"
            status = load_json(index)
            self.assertIsNone(read_latest(self.folder, started_monotonic_ns=pump.started - 1))
            self.assertIsNotNone(read_latest(self.folder, started_monotonic_ns=pump.started))
            with patch("time.monotonic_ns", return_value=status["first_arrival_monotonic_ns"] - 1):
                self.assertIsNone(read_latest(self.folder))
            with patch("time.monotonic_ns", return_value=status["valid_until_monotonic_ns"]):
                self.assertIsNone(read_latest(self.folder))
            atomic_write_json(index, dict(status, stamp_ns=6 * NS))
            self.assertIsNone(read_latest(self.folder))
            atomic_write_json(index, status)
        finally:
            summary = pump.close("sigterm")
        self.assertIsNone(read_latest(self.folder))
        self.assertEqual((summary["matched"], summary["rendered"], summary["superseded"]), (7, 1, 6))
        self.assertEqual(summary["last_stamp_ns"], 7 * NS)
        self.assertTrue(summary["stale"])
        self.assertEqual(summary["ttl_ns"], 5 * NS)
        self.assertEqual(summary["archive_retained"], 1)
        self.assertGreater(summary["coverage"]["front"]["obstacle"], 0)

    def test_output_directory_replacement_cannot_redirect_samples(self):
        store = FrameStore(self.options)
        other = self.run / "interactive"
        other.mkdir()
        store.samples.rename(self.folder / "old_samples")
        store.samples.symlink_to(other)
        with self.assertRaises(RuntimeError):
            store.render(input_frame(NS))
        self.assertFalse(list(other.iterdir()))

    def test_discovery_gate_and_source_stamp_staleness(self):
        pump = ObservationPump(self.options)
        try:
            for topic, message in zip(TOPICS, input_frame(NS).messages):
                pump.receive(topic, message)
            pump.tick(lambda: False)
            self.assertIsNone(pump.active)
            self.assertIsNone(read_latest(self.folder))
            pump.tick(lambda: True)
            pump.active.result()
            pump.tick()
            self.assertIsNotNone(read_latest(self.folder))
            pump.receive(RGB, input_frame(6 * NS).messages[0])
            pump.tick()
            self.assertIsNone(read_latest(self.folder))
        finally:
            stats = pump.close("duration")
        self.assertEqual(stats["streams"][RGB]["unpaired"], 1)
        self.assertEqual(stats["rendered"], 1)

    def test_shutdown_during_archive_read_drops_the_snapshot(self):
        pump = ObservationPump(self.options)
        try:
            for topic, message in zip(TOPICS, input_frame(NS).messages):
                pump.receive(topic, message)
            pump.tick()
            pump.active.result()
            pump.tick()
            status = load_json(self.folder / "latest.json")
            with patch("embodied_navigation.perception.street_observer.load_json",
                       side_effect=[status, dict(status, stale=True)]):
                self.assertIsNone(read_latest(self.folder))
        finally:
            pump.close("sigterm")
