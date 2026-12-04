"""Unit tests for V4 planar BA launcher wiring, preset validation, and node shutdown contract."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import re
import signal
import subprocess
import sys
import tempfile
import types
import unittest
from unittest import mock

import numpy as np

from embodied_navigation.localization_mapping.backend.backend import BackendConfig, SlamBackend
from embodied_navigation.localization_mapping.backend.keyframes import SCHEMA as KEYFRAME_SCHEMA
from embodied_navigation.localization_mapping.backend.map_store import MapStore

_UNIT_DIR = str(Path(__file__).resolve().parent)
if _UNIT_DIR not in sys.path:
    sys.path.insert(0, _UNIT_DIR)
from pct_budget_acceptance_fixtures import launch_without_external_processes

REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCHER_PATH = REPO_ROOT / "scripts" / "run_dynanav_native_exploration.sh"
V4_INDOOR_CONFIG = REPO_ROOT / "configs" / "localization_mapping" / "slam_combined_lidar_gravity_ba.json"
V4_OUTDOOR_CONFIG = REPO_ROOT / "configs" / "localization_mapping" / "slam_combined_lidar_ba_outdoor.json"
OLD_STABILIZED_CONFIG = REPO_ROOT / "configs" / "localization_mapping" / "slam_backend_stabilized.json"
NODE_MODULE = "embodied_navigation.localization_mapping.backend.node"


def _write_keyframe_dir(spool_dir: Path, seq: int, T_odom_body: np.ndarray, points_lidar: np.ndarray) -> None:
    kf_dir = spool_dir / f"kf_0_{seq}"
    kf_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "schema": KEYFRAME_SCHEMA,
        "epoch": 0,
        "sequence": seq,
        "stamp_ns": int((seq + 1) * 1_000_000_000),
        "T_odom_body": T_odom_body.tolist(),
        "T_body_lidar": np.eye(4, dtype=np.float64).tolist(),
    }
    (kf_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    lines = ["VERSION .7", "FIELDS x y z", "SIZE 4 4 4", "TYPE F F F", "COUNT 1 1 1",
             f"WIDTH {len(points_lidar)}", "HEIGHT 1", f"POINTS {len(points_lidar)}", "DATA ascii"]
    lines.extend(f"{p[0]:.6f} {p[1]:.6f} {p[2]:.6f}" for p in points_lidar)
    (kf_dir / "points_lidar.pcd").write_text("\n".join(lines) + "\n", encoding="utf-8")


def _synthetic_room_points(seed: int = 11) -> np.ndarray:
    rng = np.random.default_rng(seed)
    u = np.linspace(0.2, 3.6, 14)
    v = np.linspace(0.2, 3.6, 14)
    gx, gy = np.meshgrid(u, v)
    floor = np.column_stack([gx.ravel(), gy.ravel(), np.zeros(gx.size)])
    wy, wz = np.meshgrid(np.linspace(0.2, 3.6, 12), np.linspace(0.2, 2.4, 10))
    wall_x = np.column_stack([np.full(wy.size, 4.0), wy.ravel(), wz.ravel()])
    wx, wz2 = np.meshgrid(np.linspace(0.2, 3.6, 12), np.linspace(0.2, 2.4, 10))
    wall_y = np.column_stack([wx.ravel(), np.full(wx.size, 4.0), wz2.ravel()])
    cloud = np.vstack([floor, wall_x, wall_y])
    return cloud + rng.normal(0.0, 0.002, size=cloud.shape)


class V4PresetAndLauncherTests(unittest.TestCase):
    def test_launcher_help_documents_v4_default_and_outdoor_override(self) -> None:
        proc = subprocess.run(
            ["bash", str(LAUNCHER_PATH), "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--backend-config", proc.stdout)
        self.assertIn("slam_combined_lidar_gravity_ba.json", proc.stdout)
        self.assertIn("slam_combined_lidar_ba_outdoor.json", proc.stdout)

    def test_both_v4_presets_parse_strictly_with_backend_config(self) -> None:
        indoor = BackendConfig.from_json(V4_INDOOR_CONFIG)
        outdoor = BackendConfig.from_json(V4_OUTDOOR_CONFIG)

        for cfg in (indoor, outdoor):
            self.assertTrue(cfg.planar_ba_enabled)
            self.assertEqual(cfg.planar_ba_window_size, 30)
            self.assertEqual(cfg.planar_ba_every, 10)
            self.assertEqual(cfg.planar_ba_global_every, 50)
            self.assertEqual(cfg.planar_ba_outer_rounds, 2)
            self.assertEqual(cfg.planar_ba_iterations, 8)
            self.assertEqual(cfg.planar_ba_online_iterations, 6)
            self.assertTrue(cfg.use_measured_submaps)
            self.assertTrue(cfg.use_surface_verification)
            self.assertTrue(cfg.xicp_enabled)
            self.assertTrue(cfg.zupt_enabled)

        self.assertTrue(indoor.floor_gravity_world_calibration)
        self.assertTrue(indoor.floor_plane_enabled)
        self.assertTrue(indoor.floor_normal_gravity_enabled)
        self.assertEqual(indoor.floor_normal_graph_sigma_rad, 0.02)
        self.assertEqual(indoor.gravity_optimize_every, 10)

        self.assertFalse(outdoor.floor_gravity_world_calibration)
        self.assertFalse(outdoor.floor_plane_enabled)
        self.assertFalse(outdoor.floor_normal_gravity_enabled)
        self.assertIsNone(outdoor.floor_normal_graph_sigma_rad)
        self.assertEqual(outdoor.gravity_optimize_every, 0)

    def test_launcher_defaults_to_v4_indoor_and_supports_backend_config_override(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v4-launcher-default-") as directory:
            done, commands = launch_without_external_processes(directory, [])
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            backend_cmds = [
                argv
                for argv in commands
                if len(argv) >= 2 and argv[0] == "-m" and argv[1] == NODE_MODULE
            ]
            self.assertEqual(len(backend_cmds), 1, commands)
            cmd = backend_cmds[0]
            frozen_cfg = Path(cmd[cmd.index("--config") + 1])
            self.assertEqual(frozen_cfg.name, "slam_backend_config.json")
            self.assertEqual(
                json.loads(frozen_cfg.read_text(encoding="utf-8")),
                json.loads(V4_INDOOR_CONFIG.read_text(encoding="utf-8")),
            )
            parsed = BackendConfig.from_json(frozen_cfg)
            self.assertTrue(parsed.planar_ba_enabled)
            self.assertTrue(parsed.floor_gravity_world_calibration)
            self.assertEqual(Path(cmd[cmd.index("--save-map") + 1]).name, "map")
            self.assertEqual(Path(cmd[cmd.index("--status-file") + 1]).name, "backend_status.json")

        for rel_override, expect_ba, expect_floor_cal in (
            ("configs/localization_mapping/slam_combined_lidar_ba_outdoor.json", True, False),
            ("configs/localization_mapping/slam_backend_stabilized.json", False, False),
        ):
            with (
                self.subTest(override=rel_override),
                tempfile.TemporaryDirectory(prefix="v4-launcher-override-") as directory,
            ):
                done, commands = launch_without_external_processes(
                    directory, ["--backend-config", rel_override]
                )
                self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
                backend_cmds = [
                    argv
                    for argv in commands
                    if len(argv) >= 2 and argv[0] == "-m" and argv[1] == NODE_MODULE
                ]
                self.assertEqual(len(backend_cmds), 1, commands)
                frozen_cfg = Path(backend_cmds[0][backend_cmds[0].index("--config") + 1])
                expected_src = REPO_ROOT / rel_override
                self.assertEqual(
                    json.loads(frozen_cfg.read_text(encoding="utf-8")),
                    json.loads(expected_src.read_text(encoding="utf-8")),
                )
                parsed = BackendConfig.from_json(frozen_cfg)
                self.assertEqual(parsed.planar_ba_enabled, expect_ba)
                self.assertEqual(parsed.floor_gravity_world_calibration, expect_floor_cal)

    def test_launcher_cleanup_gives_backend_grace_window_for_v4_finalize_and_save(self) -> None:
        text = LAUNCHER_PATH.read_text(encoding="utf-8")
        # Non-backend sidecars (observer) must be killed before BACKEND receives SIGTERM.
        non_backend_pos = text.index('[[ -n "$BACKEND" && "$pid" == "$BACKEND" ]] && continue')
        backend_term_pos = text.index('if [[ -n "$BACKEND" ]] && owned_child_running "$BACKEND"; then')
        self.assertLess(non_backend_pos, backend_term_pos)
        backend_block = text[backend_term_pos : backend_term_pos + 500]
        match = re.search(r"deadline=\$\(\(SECONDS \+ (\d+)\)\)", backend_block)
        self.assertIsNotNone(match, backend_block)
        self.assertGreaterEqual(int(match.group(1)), 60)


class BackendNodeShutdownContractTests(unittest.TestCase):
    def test_node_main_drains_spool_runs_finalize_before_save_map_and_updates_status_file(self) -> None:
        with tempfile.TemporaryDirectory(prefix="v4-node-shutdown-") as td:
            root = Path(td)
            spool = root / "spool"
            save_map_dir = root / "map"
            status_file = root / "backend_status.json"
            world_cloud = _synthetic_room_points()

            poses = []
            for i in range(4):
                T = np.eye(4, dtype=np.float64)
                T[:3, 3] = [0.5 + 0.35 * i, 0.5 + 0.2 * i, 0.6]
                poses.append(T)
                if i < 3:
                    pts_lidar = (T[:3, :3].T @ (world_cloud - T[:3, 3]).T).T
                    _write_keyframe_dir(spool, i, T, pts_lidar)

            events: list[str] = []
            spin_calls = 0

            def module(name, **attributes):
                stub = types.ModuleType(name)
                stub.__dict__.update(attributes)
                return stub

            class _FakeTimer:
                def cancel(self):
                    events.append("timer_cancel")

            class _FakeNode:
                def __init__(self, name):
                    self._callbacks = []

                def create_publisher(self, *a, **kw):
                    return types.SimpleNamespace(publish=lambda msg: None)

                def create_subscription(self, *a, **kw):
                    return None

                def create_timer(self, period, cb, callback_group=None):
                    self._callbacks.append(cb)
                    return _FakeTimer()

                def destroy_timer(self, timer):
                    events.append("timer_destroy")

                def destroy_node(self):
                    events.append("node_destroy")

                def get_clock(self):
                    return types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: 0))

                def get_logger(self):
                    return types.SimpleNamespace(info=lambda *a: None, warning=lambda *a: None)

            class _FakeExecutor:
                def __init__(self, num_threads=2):
                    self._node = None

                def add_node(self, node):
                    self._node = node

                def spin_once(self, timeout_sec=0.1):
                    nonlocal spin_calls
                    spin_calls += 1
                    if spin_calls == 1:
                        for cb in self._node._callbacks:
                            cb()
                        # Add a late keyframe right before SIGTERM to verify post-shutdown drain.
                        pts3 = (poses[3][:3, :3].T @ (world_cloud - poses[3][:3, 3]).T).T
                        _write_keyframe_dir(spool, 3, poses[3], pts3)
                        os.kill(os.getpid(), signal.SIGTERM)

                def shutdown(self):
                    events.append("executor_shutdown")

            class _TransformStamped:
                def __init__(self):
                    self.header = types.SimpleNamespace(stamp=None, frame_id="")
                    self.child_frame_id = ""
                    self.transform = types.SimpleNamespace(
                        translation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                        rotation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                    )

            stubs = {
                "rclpy": module(
                    "rclpy",
                    init=lambda **kw: events.append("rclpy_init"),
                    shutdown=lambda: events.append("rclpy_shutdown"),
                ),
                "rclpy.node": module("rclpy.node", Node=_FakeNode),
                "rclpy.callback_groups": module("rclpy.callback_groups", MutuallyExclusiveCallbackGroup=object),
                "rclpy.executors": module("rclpy.executors", MultiThreadedExecutor=_FakeExecutor),
                "rclpy.signals": module("rclpy.signals", SignalHandlerOptions=types.SimpleNamespace(NO=0)),
                "geometry_msgs": module("geometry_msgs"),
                "geometry_msgs.msg": module("geometry_msgs.msg", TransformStamped=_TransformStamped),
                "nav_msgs": module("nav_msgs"),
                "nav_msgs.msg": module("nav_msgs.msg", Odometry=object),
                "std_msgs": module("std_msgs"),
                "std_msgs.msg": module("std_msgs.msg", String=lambda data="": types.SimpleNamespace(data=data)),
                "sensor_msgs": module("sensor_msgs"),
                "tf2_ros": module("tf2_ros", TransformBroadcaster=lambda node: types.SimpleNamespace(sendTransform=lambda *a: None)),
            }

            orig_sigint = signal.getsignal(signal.SIGINT)
            orig_sigterm = signal.getsignal(signal.SIGTERM)
            orig_finalize = SlamBackend.finalize
            orig_save_map = SlamBackend.save_map

            def _tracked_finalize(self_be):
                events.append("backend_finalize")
                return orig_finalize(self_be)

            def _tracked_save_map(self_be, directory):
                events.append("backend_save_map")
                return orig_save_map(self_be, directory)

            try:
                with (
                    mock.patch.dict(sys.modules, stubs),
                    mock.patch.object(SlamBackend, "finalize", _tracked_finalize),
                    mock.patch.object(SlamBackend, "save_map", _tracked_save_map),
                ):
                    sys.modules.pop(NODE_MODULE, None)
                    node_mod = importlib.import_module(NODE_MODULE)
                    rc = node_mod.main(
                        [
                            "--spool",
                            str(spool),
                            "--odometry-topic",
                            "/dynanav/rtx_livo/post_vio_odometry",
                            "--namespace",
                            "/dynanav/backend",
                            "--config",
                            str(V4_INDOOR_CONFIG),
                            "--save-map",
                            str(save_map_dir),
                            "--status-file",
                            str(status_file),
                        ]
                    )
            finally:
                signal.signal(signal.SIGINT, orig_sigint)
                signal.signal(signal.SIGTERM, orig_sigterm)

            self.assertEqual(rc, 0)
            self.assertLess(events.index("executor_shutdown"), events.index("backend_finalize"))
            self.assertLess(events.index("rclpy_shutdown"), events.index("backend_finalize"))
            self.assertLess(events.index("backend_finalize"), events.index("backend_save_map"))
            self.assertEqual(list(spool.iterdir()), [], "All keyframes must be drained from spool")

            loaded = MapStore.load(save_map_dir)
            self.assertEqual(len(loaded.keyframes), 4)
            status_data = json.loads(status_file.read_text(encoding="utf-8"))
            self.assertEqual(status_data["keyframes"], 4)
            self.assertGreaterEqual(status_data["stats"]["planar_ba_global_runs"], 1)

    def test_v4_backend_falls_back_cleanly_when_cpp_accel_unavailable(self) -> None:
        from embodied_navigation.localization_mapping.backend.keyframes import Keyframe

        world_cloud = _synthetic_room_points(seed=29)
        cfg = BackendConfig.from_json(V4_INDOOR_CONFIG)
        with (
            mock.patch("embodied_navigation.localization_mapping.backend.accel.get_accel_lib", return_value=None),
            tempfile.TemporaryDirectory(prefix="v4-no-cpp-") as td,
        ):
            backend = SlamBackend(cfg)
            for i in range(4):
                T = np.eye(4, dtype=np.float64)
                T[:3, 3] = [0.5 + 0.35 * i, 0.5 + 0.2 * i, 0.6]
                pts_lidar = (T[:3, :3].T @ (world_cloud - T[:3, 3]).T).T
                ev = backend.ingest(Keyframe((0, i), int((i + 1) * 1e9), T, np.eye(4), pts_lidar))
                self.assertNotIn("error", ev)

            summary = backend.finalize()
            self.assertFalse(summary["ran"])
            self.assertFalse(summary["used_cpp"])
            self.assertFalse(summary["committed"])

            out_dir = Path(td) / "map"
            backend.save_map(out_dir)
            loaded = MapStore.load(out_dir)
            self.assertEqual(len(loaded.keyframes), 4)


if __name__ == "__main__":
    unittest.main()
