"""人群性能收据的离线契约，覆盖旧版、缺测、暂停、末帧排空和异场样本。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, mock

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.simulation.street.living import performance as perf
from embodied_navigation.simulation.street.rtx_audit import CLOCK, DEPTH, IMU, INFO, LIDAR, RGB, SCAN, compare_stamps


def receipts():
    """两幅曝光、三帧骨架。时钟保留一个纳秒的原生相机量化差别。"""
    steps = 60
    episode = dict(start_s=.015, end_s=.315, physical_steps=steps, frames=3, physics_hz=200,
                   decision_hz=10, decision_steps=3, skin_queue_steps=19, wall_s=2., sensor_fps_wall=1.5,
                   population=12, travel_m=0., motion_ms_p50_p95=[10., 14.])
    published = dict(imu=steps, rgb=2, rtx_lidar=2, rtx_complete_scan=2)
    flush = dict(before=dict(imu=steps, rgb=1, rtx_lidar=1, rtx_complete_scan=1),
                 after=published.copy(), physics_advanced=False)
    native = dict(physics_dt=.005, executed_physics_steps=steps, last_clock_check=dict(after_s=.315),
                  published=published, loop_wall_seconds=3., final_sensor_flush=flush,
                  rgb_native_capture=dict(callbacks=3, invalid_frame_count=1, invalid_reference_count=0))
    imu = list(range(20_000_000, 316_000_000, 5_000_000))
    rgb = [100_000_000, 199_999_999]
    lidar = [100_000_000, 200_000_000]
    groups = {IMU: imu, CLOCK: imu, LIDAR: lidar, SCAN: lidar, RGB: rgb, DEPTH: rgb, INFO: rgb}
    audit = dict(complete=True, totals_match=True, files={"sensors_0.mcap": dict(bytes=32, sha256="a"*64)},
                 unexpected_topics={}, payload_errors={},
                 stamps={name: compare_stamps(v, v, perf.PERIOD_NS[name]) for name, v in groups.items()})
    return episode, native, audit, np.array([.1, .2, .3]), rgb


def new_timing(episode):
    episode.update(process_id=345, skin_frames_per_wall_s=1.5, close_io_s=.03,
                   costs_ms=dict(plan=dict(samples=3, p50=10., p95=14., sum=34.),
                                 before_without_plan=dict(samples=60, p50=.3, p95=.5, sum=24.),
                                 after=dict(samples=60, p50=.8, p95=1.3, sum=54.)))


class TimingTests(TestCase):
    def test_old_sensor_fps_never_replaces_received_exposures(self):
        episode, native, audit, times, stamps = receipts()
        clock, ticks = perf.clocks(episode, native, times)
        row = perf.sensor_rates(audit, native, clock, ticks, stamps, stamps)
        self.assertEqual(clock["skin_frames_per_wall_s"], 1.5)
        self.assertAlmostEqual(clock["episode_rtf"], .15)
        self.assertAlmostEqual(clock["loop_rtf"], .1)
        self.assertEqual(row["topics"][RGB]["per_loop_wall_s"], 2/3.)
        self.assertEqual(row["topics"][IMU]["per_loop_wall_s"], 20.)
        self.assertEqual(row["topics"][CLOCK]["source_hz"], 200.)
        self.assertEqual(row["unexposed_ticks"], 1)
        self.assertEqual(row["unexposed_first_ns"], 300_000_000)
        self.assertEqual(row["invalid_frames"], 1)
        self.assertEqual(row["tail_published"]["rgb"], 1)
        self.assertIsNone(clock["costs_ms"]["plan"]["sum"])
        self.assertIsNone(clock["costs_ms"]["plan"]["share_of_episode"])
        self.assertIsNone(clock["close_io_s"])
        self.assertFalse(row["mcap_redecoded"])

    def test_new_timings_have_separate_samples_and_denominators(self):
        episode, native, _, times, _ = receipts()
        new_timing(episode)
        # 显式暂停时人物墙钟可长于扣掉暂停的采集环路。
        native["loop_wall_seconds"] = 1.
        result, _ = perf.clocks(episode, native, times)
        self.assertEqual(result["close_io_s"], .03)
        self.assertAlmostEqual(result["costs_ms"]["plan"]["share_of_episode"], .017)
        self.assertEqual(result["costs_ms"]["before_without_plan"]["samples"], 60)
        self.assertEqual(result["decision_per_wall_s"], 1.5)
        self.assertAlmostEqual(result["loop_rtf"], .3)
        self.assertAlmostEqual(result["episode_rtf"], .15)

    def test_inconsistent_timing_rejected(self):
        for key, value in (("frames", 2), ("decision_steps", 4), ("skin_frames_per_wall_s", .5),
                           ("end_s", .31), ("wall_s", 0.), ("close_io_s", float("nan"))):
            episode, native, _, times, _ = receipts()
            new_timing(episode)
            episode[key] = value
            with self.subTest(key=key), self.assertRaises(ValueError):
                perf.clocks(episode, native, times)
        for key, value in (("samples", 60), ("p95", 4.), ("sum", 2001.), ("sum", 0.)):
            episode, native, _, times, _ = receipts()
            new_timing(episode)
            episode["costs_ms"]["plan"][key] = value
            with self.subTest(key=key, value=value), self.assertRaises(ValueError):
                perf.clocks(episode, native, times)

    def test_same_count_but_shifted_clock_or_wrong_topic_rejected(self):
        for key in ("topic", "counter", "clock", "missing", "exact", "binding", "tail"):
            episode, native, audit, times, stamps = receipts()
            rendered = stamps.copy()
            rows = audit["stamps"]
            if key == "topic":
                rows["unrelated"] = rows.pop(INFO)
            if key == "counter":
                native["published"]["rtx_complete_scan"] -= 1
            if key == "clock":
                for topic in [IMU, CLOCK]:
                    rows[topic]["first_ns"] += 5_000_000
                    rows[topic]["last_ns"] += 5_000_000
            if key == "missing":
                rows[RGB]["missing"] = 1
            if key == "exact":
                rows[SCAN]["exact"] = False
            if key == "binding":
                rendered[-1] += 1
            if key == "tail":
                native["final_sensor_flush"]["physics_advanced"] = True
            timing, ticks = perf.clocks(episode, native, times)
            with self.subTest(key=key), self.assertRaises(ValueError):
                perf.sensor_rates(audit, native, timing, ticks, stamps, rendered)

    def test_quantized_exposure_cannot_jump_to_a_neighbor_tick(self):
        episode, native, audit, times, stamps = receipts()
        timing, ticks = perf.clocks(episode, native, times)
        stamps[-1] -= 1
        for key in (RGB, DEPTH, INFO):
            audit["stamps"][key] = compare_stamps(stamps, stamps, perf.PERIOD_NS[key])
        with self.assertRaises(ValueError):
            perf.sensor_rates(audit, native, timing, ticks, stamps, stamps)


class MemoryTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        self.board = self.folder / "gpu.csv"
        self.process = self.folder / "gpu_process.csv"
        self.board.write_text("timestamp, memory.used [MiB], memory.free [MiB], utilization.gpu [%], power.draw [W]\n"
                              "2026/12/10 12:01:01.100, 5001 MiB, 3191 MiB, 87 %, 92.0 W\n"
                              "2026/12/10 12:01:02.900, 4200 MiB, 3992 MiB, 90 %, [N/A]\n")
        self.process.write_text("UTC,pid,used_memory_mib\n"
                                "2026-12-10T04:01:01.100+00:00,345,1341\n"
                                "2026-12-10T04:01:01.100+00:00,1345,3541\n"
                                "2026-12-10T04:01:03.100+00:00,345,1652\n")

    def test_gpu_scope_and_units(self):
        audit = perf._gpu(self.folder, dict(process_id=345))
        board, proc = audit["board"], audit["process"]
        self.assertEqual(board["samples"], 2)
        self.assertEqual(board["used_mib"]["maximum"], 5001.)
        self.assertAlmostEqual(board["max_gap_s"], 1.8)
        self.assertEqual(board["power_w"]["n"], 1)
        self.assertEqual(proc["samples"], 2)
        self.assertEqual(proc["other_rows"], 1)
        self.assertAlmostEqual(proc["max_gap_s"], 2.)
        self.assertEqual(proc["used_mib"]["maximum"], 1652.)
        self.assertTrue(proc["peak_at"].endswith("+00:00"))

    def test_absent_process_is_never_reported_as_zero_or_board(self):
        self.assertEqual(perf._gpu(self.folder, {})["process"]["status"], "missing_pid")
        missing = perf._process(self.process, 45)
        self.assertEqual(missing["status"], "pid_not_observed")
        self.assertNotIn("used_mib", missing)
        self.process.unlink()
        self.assertEqual(perf._process(self.process, 345)["status"], "missing_file")
        self.board.write_text("")
        self.assertEqual(perf._card(self.board)["status"], "no_samples")

    def test_stale_marker_and_truncated_sample_log(self):
        marker = self.folder / "renderer.json"
        atomic_write_json(marker, dict(process_id=46))
        with self.assertRaises(ValueError):
            perf._gpu(self.folder, dict(process_id=345))
        atomic_write_json(marker, dict(process_id=345))
        receipt = self.folder / "gpu_sampling.json"
        atomic_write_json(receipt, dict(samples=2, process_samples=2, errors=1))
        self.assertEqual(perf._gpu(self.folder, dict(process_id=345))["sampling"]["errors"], 1)
        atomic_write_json(receipt, dict(samples=2, process_samples=3, errors=1))
        with self.assertRaises(ValueError):
            perf._gpu(self.folder, dict(process_id=345))

    def test_ambiguous_pid_timezone_and_repeated_records(self):
        original = self.process.read_text()
        for data in (original.replace("+00:00", ""), original.replace("+00:00", "+08:00"),
                     original.replace("1652", "1652 MiB"), original.replace("03.100", "01.100")):
            self.process.write_text(data)
            with self.subTest(data=data), self.assertRaises(ValueError):
                perf._process(self.process, 345)


def fixture(run):
    """仅生成独立契约单测所需的微型收据。"""
    episode, native, audit, times, rgb = receipts()
    private, capture = run / "private", run / "native/capture"
    private.mkdir(parents=True)
    capture.mkdir(parents=True)
    (run / "config").mkdir()
    config = run / "config/living.json"
    atomic_write_json(config, dict(decision_hz=10))
    atomic_write_json(run / "manifest.json", dict(status="recorded", director="private/plan.json", bag_complete=True,
                      native_os1=True, changes="", commit="c"*40, scene_sha256="a"*64, pose_source="livo_post_vio",
                      frames="基座", calibration="native/capture/result.json#sensor_installation"))
    atomic_write_json(private / "plan.json", dict(stage="urbanverse", population=12, layout="boulevard.json",
                      episode="living_patrol_full_loop", seed=100, source_sha256="d"*64, bank="测试动作库",
                      inputs={config.name: sha256_file(config)}))
    atomic_write_json(run / "audit.json", audit)
    atomic_write_json(private / "episode.json", episode)
    atomic_write_json(capture / "result.json", native)
    np.savez(private / "frames.npz", times=times, labels=np.full((3, 12), "going"))
    with (capture / "camera_frames.jsonl").open("w") as stream, (capture / "camera_render_pose.jsonl").open("w") as poses:
        for i, stamp in enumerate(rgb):
            binding = dict(reference_time=[stamp, 1_000_000_000], render_results=dict(LdrColor=i, DistanceToImagePlane=i))
            time = dict(binding_before=binding, binding_after=binding)
            stream.write(json.dumps(dict(published_time=stamp/1e9)) + "\n")
            poses.write(json.dumps(dict(rgb_source_s=stamp/1e9, native_rgb_time_evidence=time,
                                        renderer_view_matrix=np.eye(4).tolist())) + "\n")


class EvidenceTests(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.run = self.root / "runs/street-game-simulation/test"
        fixture(self.run)

    def test_seal_and_immutable_run_inputs(self):
        config = self.run / "config/living.json"
        atomic_write_json(config, dict(decision_hz=20))
        with self.assertRaises(ValueError):
            perf._collect(self.run, perf._sealed(self.run))
        atomic_write_json(self.run / "manifest.json", dict(status="starting"))
        with self.assertRaises(ValueError):
            perf._sealed(self.run)

    def test_private_reports_do_not_replace_or_rewrite_inputs(self):
        before = {p: sha256_file(p) for p in self.run.rglob("*") if p.is_file()}
        with mock.patch.object(perf, "data_root", return_value=self.root), mock.patch.object(perf, "check_volume"), \
                mock.patch.object(perf, "git", return_value=""):
            first, = perf.audit_performance([self.run])
            second, = perf.audit_performance([self.run])
            with self.assertRaises(ValueError):
                perf.audit_performance([self.run, self.run])
            with self.assertRaises(ValueError):
                perf.audit_performance([self.run / "native"])
        self.assertNotEqual(first, second)
        self.assertEqual(first.parent, self.run / "private")
        self.assertRegex(first.name, r"^performance-\d{8}T\d{6}\.\d{6}Z$")
        report = load_json(first / "manifest.json")
        self.assertEqual(report["status"], "reviewed")
        self.assertEqual(report["outputs"]["REPORT.md"], sha256_file(first / "REPORT.md"))
        self.assertEqual(report["outputs"]["metrics.json"], sha256_file(first / "metrics.json"))
        self.assertIn("未重读 MCAP", (first / "REPORT.md").read_text())
        self.assertEqual(before, {p: sha256_file(p) for p in before})

    def test_comparison_discloses_different_code_or_workload(self):
        row, _, _ = perf._collect(self.run, perf._sealed(self.run))
        peer = dict(row, source_clean=False, population=24, profile=dict(row["profile"], seed=101))
        text = "\n".join(perf.comparison([row, peer]))
        self.assertIn("有改动", text)
        self.assertIn("seed", text)
        self.assertIn("里程", text)
