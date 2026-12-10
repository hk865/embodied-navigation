"""Unit tests for planar BA launcher wiring, atomic persistence, shutdown barrier, and C++ fallback."""

from __future__ import annotations

import importlib
import json
import os
from pathlib import Path
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import types
import unittest
from unittest import mock

import numpy as np

_UNIT_DIR = str(Path(__file__).resolve().parent)
if _UNIT_DIR not in sys.path:
    sys.path.insert(0, _UNIT_DIR)

import slam_backend_fixtures as F
from embodied_navigation.localization_mapping.backend import accel
from embodied_navigation.localization_mapping.backend.backend import BackendConfig, SlamBackend
from embodied_navigation.localization_mapping.backend.keyframes import Keyframe
from embodied_navigation.localization_mapping.backend.map_store import MapStore
from pct_budget_acceptance_fixtures import REPO, launch_without_external_processes, prepare_launcher_fixture

REPO_ROOT = Path(__file__).resolve().parents[2]
LAUNCHER_PATH = REPO_ROOT / "scripts" / "run_dynanav_native_exploration.sh"
INDOOR_PLANAR_BA_CONFIG = REPO_ROOT / "configs" / "localization_mapping" / "slam_combined_lidar_gravity_ba.json"
OUTDOOR_PLANAR_BA_CONFIG = REPO_ROOT / "configs" / "localization_mapping" / "slam_combined_lidar_ba_outdoor.json"
STABILIZED_CONFIG = REPO_ROOT / "configs" / "localization_mapping" / "slam_backend_stabilized.json"
NODE_MODULE = "embodied_navigation.localization_mapping.backend.node"


def _make_ros_stubs(events: list[str], *, executor_cls=None, node_base_cls=None):
    def module(name, **attributes):
        stub = types.ModuleType(name)
        stub.__dict__.update(attributes)
        return stub

    class _TransformStamped:
        def __init__(self):
            self.header = types.SimpleNamespace(stamp=None, frame_id="")
            self.child_frame_id = ""
            self.transform = types.SimpleNamespace(
                translation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                rotation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
            )

    class _FakeTimer:
        def cancel(self):
            events.append("timer_cancel")

    class _DefaultNode:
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

    return {
        "rclpy": module(
            "rclpy",
            init=lambda **kw: events.append("rclpy_init"),
            shutdown=lambda: events.append("rclpy_shutdown"),
        ),
        "rclpy.node": module("rclpy.node", Node=node_base_cls or _DefaultNode),
        "rclpy.callback_groups": module("rclpy.callback_groups", MutuallyExclusiveCallbackGroup=object),
        "rclpy.executors": module("rclpy.executors", MultiThreadedExecutor=executor_cls),
        "rclpy.signals": module("rclpy.signals", SignalHandlerOptions=types.SimpleNamespace(NO=0)),
        "geometry_msgs": module("geometry_msgs"),
        "geometry_msgs.msg": module("geometry_msgs.msg", TransformStamped=_TransformStamped),
        "nav_msgs": module("nav_msgs"),
        "nav_msgs.msg": module("nav_msgs.msg", Odometry=object),
        "std_msgs": module("std_msgs"),
        "std_msgs.msg": module("std_msgs.msg", String=lambda data="": types.SimpleNamespace(data=data)),
        "sensor_msgs": module("sensor_msgs"),
        "tf2_ros": module(
            "tf2_ros",
            TransformBroadcaster=lambda node: types.SimpleNamespace(sendTransform=lambda *a: None),
        ),
    }


def _fixture_spool_frames(count: int = 4, *, drift_z_step: float = 0.0):
    world = F.make_world()
    frames = []
    for i in range(count):
        T_scene_body = F.loop_pose_at(1.2 * i)
        T_odom_body = F.inverse(F.loop_pose_at(0.0)) @ T_scene_body
        if i > 0 and drift_z_step != 0.0:
            T_odom_body = T_odom_body @ F.pose(z=drift_z_step * i)
        pts_lidar, _ = world.scan_body(T_scene_body, F.SEED + i, F.T_BODY_LIDAR)
        frames.append((int((i + 1) * 1_000_000_000), T_odom_body, pts_lidar))
    return frames


class PlanarBaPresetAndLauncherTests(unittest.TestCase):
    def _assert_pid_not_running(self, pid: int) -> None:
        """确认目标 PID 已退出或仅余未被 1 号进程收割的僵尸态。"""
        wait_ev = threading.Event()
        for _ in range(20):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                return
            try:
                stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
                if stat[stat.rindex(")") + 2 :].split()[0] == "Z":
                    return
            except (FileNotFoundError, ProcessLookupError):
                return
            wait_ev.wait(0.05)
        try:
            os.kill(pid, 0)
        except ProcessLookupError:
            return
        stat = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8")
        self.assertEqual(stat[stat.rindex(")") + 2 :].split()[0], "Z", stat)

    def test_launcher_help_documents_indoor_default_outdoor_override_and_cwd_note(self) -> None:
        proc = subprocess.run(
            ["bash", str(LAUNCHER_PATH), "--help"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            timeout=10,
        )
        self.assertEqual(proc.returncode, 0, proc.stderr)
        self.assertIn("--backend-config", proc.stdout)
        self.assertIn("--shutdown-grace-s", proc.stdout)
        self.assertIn("slam_combined_lidar_gravity_ba.json", proc.stdout)
        self.assertIn("slam_combined_lidar_ba_outdoor.json", proc.stdout)
        self.assertIn("caller's PWD", proc.stdout)

    def test_indoor_and_outdoor_planar_ba_presets_parse_strictly(self) -> None:
        indoor = BackendConfig.from_json(INDOOR_PLANAR_BA_CONFIG)
        outdoor = BackendConfig.from_json(OUTDOOR_PLANAR_BA_CONFIG)
        stabilized = BackendConfig.from_json(STABILIZED_CONFIG)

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

        self.assertFalse(stabilized.planar_ba_enabled)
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

    def test_launcher_defaults_to_indoor_planar_ba_logs_calibration_notice_and_supports_overrides(self) -> None:
        with tempfile.TemporaryDirectory(prefix="launcher-default-") as directory:
            done, commands = launch_without_external_processes(directory, [])
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertIn("floor_gravity_world_calibration=True", done.stdout)
            self.assertIn("slam_combined_lidar_ba_outdoor.json", done.stdout)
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
                json.loads(INDOOR_PLANAR_BA_CONFIG.read_text(encoding="utf-8")),
            )
            parsed = BackendConfig.from_json(frozen_cfg)
            self.assertTrue(parsed.planar_ba_enabled)
            self.assertTrue(parsed.floor_gravity_world_calibration)
            self.assertEqual(Path(cmd[cmd.index("--save-map") + 1]).name, "map")
            self.assertEqual(Path(cmd[cmd.index("--status-file") + 1]).name, "backend_status.json")
            lifecycle = (Path(directory) / "run" / "lifecycle.log").read_text(encoding="utf-8")
            self.assertIn("backend_config source=configs/localization_mapping/slam_combined_lidar_gravity_ba.json", lifecycle)

        for rel_override, expect_ba, expect_floor_cal in (
            ("configs/localization_mapping/slam_combined_lidar_ba_outdoor.json", True, False),
            ("configs/localization_mapping/slam_backend_stabilized.json", False, False),
        ):
            with (
                self.subTest(override=rel_override),
                tempfile.TemporaryDirectory(prefix="launcher-override-") as directory,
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

    def test_launcher_rejects_invalid_json_missing_config_bad_isaac_and_resolves_caller_pwd(self) -> None:
        with tempfile.TemporaryDirectory(prefix="launcher-bad-json-") as directory:
            bad_cfg = Path(directory) / "bad.json"
            bad_cfg.write_text("{not valid json", encoding="utf-8")
            done, commands = launch_without_external_processes(
                directory, ["--backend-config", str(bad_cfg)]
            )
            self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
            self.assertIn("Invalid backend config", done.stderr)
            self.assertEqual(commands, [])

        with tempfile.TemporaryDirectory(prefix="launcher-missing-cfg-") as directory:
            done, commands = launch_without_external_processes(
                directory, ["--backend-config", "does_not_exist.json"]
            )
            self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
            self.assertIn("Backend config not found", done.stdout + done.stderr)
            self.assertEqual(commands, [])

        with tempfile.TemporaryDirectory(prefix="launcher-bad-isaac-") as directory:
            missing_isaac = Path(directory) / "no_isaac"
            missing_isaac.mkdir()
            done, commands = launch_without_external_processes(
                directory, ["--isaac-root", str(missing_isaac)]
            )
            self.assertEqual(done.returncode, 2, done.stdout + done.stderr)
            self.assertIn("Isaac Sim launcher not executable", done.stdout + done.stderr)
            self.assertEqual(commands, [])

        # Cross-CWD relative --backend-config resolves against caller's PWD, not repo root.
        with tempfile.TemporaryDirectory(prefix="launcher-cross-cwd-") as directory:
            root = Path(directory)
            caller_dir = root / "caller_subdir"
            caller_dir.mkdir()
            rel_cfg = caller_dir / "rel_outdoor.json"
            shutil.copyfile(OUTDOOR_PLANAR_BA_CONFIG, rel_cfg)
            # First run from repo root with just the filename -> fails because not in repo root.
            bad_rel = launch_without_external_processes(directory, ["--backend-config", "rel_outdoor.json"])
            self.assertEqual(bad_rel[0].returncode, 2)
            # Run script from caller_subdir with relative "rel_outdoor.json" -> succeeds.
            env = dict(
                os.environ,
                BASH_ENV=str(root / "prelude.bash"),
                ACCEPTANCE_TRANSPORT=str(root / "python_transport.py"),
                PYTHONPATH=str(REPO / "src"),
            )
            done = subprocess.run(
                [
                    "bash",
                    str(root / "scripts/run_dynanav_native_exploration.sh"),
                    str(root / "run_cross"),
                    "--shutdown-grace-s", "2", "--until-stopped",
                    "--isaac-root",
                    str(root / "isaac_stub"),
                    "--backend-config",
                    "rel_outdoor.json",
                ],
                cwd=caller_dir,
                env=env,
                capture_output=True,
                text=True,
                timeout=10,
            )
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            frozen = json.loads((root / "run_cross/configuration/slam_backend_config.json").read_text())
            self.assertEqual(frozen, json.loads(OUTDOOR_PLANAR_BA_CONFIG.read_text()))

    def test_launcher_isolates_backend_pgid_orders_observer_stop_and_propagates_backend_failures(self) -> None:
        # 1. Verify isolated PGID, observer-before-backend stop order, and non-zero exit when map.json is missing.
        with tempfile.TemporaryDirectory(prefix="launcher-pgid-missing-map-") as directory:
            root = Path(directory)
            prepare_launcher_fixture(directory)
            timeline = root / "timeline.log"
            (root / "scripts/run_dynanav_lio.sh").write_text(
                f"""#!/usr/bin/env bash
while (($#)); do
    if [[ "$1" == --output-dir ]]; then out=$2; shift 2; continue; fi
    shift
done
mkdir -p "$out"
printf '{{}}\\n' > "$out/ready.json"
echo "observer_pgid=$(ps -o pgid= -p $$ | tr -d ' ')" >> "{timeline}"
trap 'echo "observer_term" >> "{timeline}"; exit 0' TERM INT
while true; do sleep 0.1; done
""",
                encoding="utf-8",
            )
            # Replace backend stub: record PGID, omit map.json on SIGTERM -> launcher must fail (exit 8).
            (root / "python_transport.py").write_text(
                f"""import json, os, pathlib, signal, subprocess, sys, threading, time
root = pathlib.Path(__file__).parent
timeline = pathlib.Path({str(timeline)!r})
args = sys.argv[1:]
if args and args[0] == 'scripts/run_dynanav_pct_scan.py':
    from unittest.mock import patch
    from embodied_navigation.simulation.dynanav import pct_scan_worker as worker
    with patch.object(worker, 'build_scan'), patch.object(worker, 'run'):
        worker.main(args[1:])
if args and args[0] == '-':
    raise SystemExit(subprocess.run([sys.executable, *args], stdin=sys.stdin).returncode)
if args and args[0] == 'scripts/run_with_bounded_log.py':
    run = pathlib.Path(args[args.index('--output')+1])
    (run/'interactive').mkdir(parents=True)
    time.sleep(.4)
elif args and args[0] == '-m':
    with timeline.open('a') as fh:
        sup_pid = os.getppid()
        fh.write(f"backend_start pid={{os.getpid()}} pgid={{os.getpgid(0)}} sup_pid={{sup_pid}} sup_pgid={{os.getpgid(sup_pid)}}\\n")
    stop = threading.Event()
    def _stop(_sig, _frame):
        with timeline.open('a') as fh:
            fh.write("backend_term\\n")
        stop.set()
    signal.signal(signal.SIGTERM, _stop)
    while not stop.is_set():
        signal.pause()
elif ((args and args[0] == 'scripts/explore_waypoint_client.py' and 'map' in args)
      or (args and args[0] == 'scripts/run_dynanav_pct_scan.py' and '--build-only' not in args)):
    while True:
        signal.pause()
""",
                encoding="utf-8",
            )
            env = dict(
                os.environ,
                BASH_ENV=str(root / "prelude.bash"),
                ACCEPTANCE_TRANSPORT=str(root / "python_transport.py"),
                PYTHONPATH=str(REPO / "src"),
            )
            done = subprocess.run(
                [
                    "bash",
                    str(root / "scripts/run_dynanav_native_exploration.sh"),
                    str(root / "run_order"),
                    "--shutdown-grace-s", "2", "--until-stopped",
                    "--isaac-root",
                    str(root / "isaac_stub"),
                ],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(done.returncode, 8, done.stdout + done.stderr)
            self.assertIn("without saving", done.stderr)
            events = timeline.read_text(encoding="utf-8").splitlines()
            obs_line = next(line for line in events if line.startswith("observer_pgid="))
            obs_pgid = obs_line.split("=", 1)[1].strip()
            start_line = next(line for line in events if line.startswith("backend_start"))
            m = re.search(r"pid=(\d+) pgid=(\d+) sup_pid=(\d+) sup_pgid=(\d+)", start_line)
            self.assertIsNotNone(m, start_line)
            backend_pgid, sup_pid, sup_pgid = m.group(2), m.group(3), m.group(4)
            # Backend child shares the supervisor's isolated PGID (distinct from launcher/observer PGID).
            self.assertEqual(backend_pgid, sup_pid)
            self.assertEqual(sup_pid, sup_pgid)
            self.assertNotEqual(backend_pgid, obs_pgid)
            self.assertLess(events.index("observer_term"), events.index("backend_term"))

        # 2. Verify non-zero backend exit propagates as non-zero launcher status.
        with tempfile.TemporaryDirectory(prefix="launcher-backend-nonzero-") as directory:
            root = Path(directory)
            prepare_launcher_fixture(directory)
            (root / "python_transport.py").write_text(
                """import pathlib, signal, subprocess, sys, time
args = sys.argv[1:]
if args and args[0] == 'scripts/run_dynanav_pct_scan.py':
    from unittest.mock import patch
    from embodied_navigation.simulation.dynanav import pct_scan_worker as worker
    with patch.object(worker, 'build_scan'), patch.object(worker, 'run'):
        worker.main(args[1:])
if args and args[0] == '-':
    raise SystemExit(subprocess.run([sys.executable, *args], stdin=sys.stdin).returncode)
if args and args[0] == 'scripts/run_with_bounded_log.py':
    run = pathlib.Path(args[args.index('--output')+1])
    (run/'interactive').mkdir(parents=True)
    time.sleep(.4)
elif args and args[0] == '-m':
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(42))
    while True:
        signal.pause()
elif ((args and args[0] == 'scripts/explore_waypoint_client.py' and 'map' in args)
      or (args and args[0] == 'scripts/run_dynanav_pct_scan.py' and '--build-only' not in args)):
    while True:
        signal.pause()
""",
                encoding="utf-8",
            )
            env = dict(
                os.environ,
                BASH_ENV=str(root / "prelude.bash"),
                ACCEPTANCE_TRANSPORT=str(root / "python_transport.py"),
                PYTHONPATH=str(REPO / "src"),
            )
            done = subprocess.run(
                [
                    "bash",
                    str(root / "scripts/run_dynanav_native_exploration.sh"),
                    str(root / "run_nonzero"),
                    "--shutdown-grace-s", "2", "--until-stopped",
                    "--isaac-root",
                    str(root / "isaac_stub"),
                ],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(done.returncode, 42, done.stdout + done.stderr)
            self.assertEqual((root / "run_nonzero/backend_exit.txt").read_text().strip(), "42")

        # 3. Verify orphaned grandchild in backend PGID is killed even when group leader exits cleanly on SIGTERM.
        with tempfile.TemporaryDirectory(prefix="launcher-pgid-orphan-") as directory:
            root = Path(directory)
            prepare_launcher_fixture(directory)
            child_pid_file = root / "orphan_child.pid"
            (root / "python_transport.py").write_text(
                f"""import pathlib, signal, subprocess, sys, threading, time
child_pid_file = pathlib.Path({str(child_pid_file)!r})
args = sys.argv[1:]
if args and args[0] == 'scripts/run_dynanav_pct_scan.py':
    from unittest.mock import patch
    from embodied_navigation.simulation.dynanav import pct_scan_worker as worker
    with patch.object(worker, 'build_scan'), patch.object(worker, 'run'):
        worker.main(args[1:])
if args and args[0] == '-':
    raise SystemExit(subprocess.run([sys.executable, *args], stdin=sys.stdin).returncode)
if args and args[0] == 'scripts/run_with_bounded_log.py':
    run = pathlib.Path(args[args.index('--output')+1])
    (run/'interactive').mkdir(parents=True)
    time.sleep(.4)
elif args and args[0] == '-m':
    proc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    child_pid_file.write_text(str(proc.pid))
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    stop.wait()
    if '--save-map' in args:
        save_dir = pathlib.Path(args[args.index('--save-map') + 1])
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / 'map.json').write_text('{{"schema":"embodied_navigation_map/v1","keyframes":[]}}\\n')
elif ((args and args[0] == 'scripts/explore_waypoint_client.py' and 'map' in args)
      or (args and args[0] == 'scripts/run_dynanav_pct_scan.py' and '--build-only' not in args)):
    while True:
        signal.pause()
""",
                encoding="utf-8",
            )
            env = dict(
                os.environ,
                BASH_ENV=str(root / "prelude.bash"),
                ACCEPTANCE_TRANSPORT=str(root / "python_transport.py"),
                PYTHONPATH=str(REPO / "src"),
            )
            done = subprocess.run(
                [
                    "bash",
                    str(root / "scripts/run_dynanav_native_exploration.sh"),
                    str(root / "run_orphan"),
                    "--shutdown-grace-s", "2", "--until-stopped",
                    "--isaac-root",
                    str(root / "isaac_stub"),
                ],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            orphan_pid = int(child_pid_file.read_text(encoding="utf-8").strip())
            self._assert_pid_not_running(orphan_pid)

        # 3b. Verify launcher NEVER issues `kill -KILL -- -<BACKEND>` once supervisor has exited.
        with tempfile.TemporaryDirectory(prefix="launcher-no-stale-pgid-kill-") as directory:
            root = Path(directory)
            prepare_launcher_fixture(directory)
            kill_log = root / "kill_pgid.log"
            (root / "prelude.bash").write_text(
                (root / "prelude.bash").read_text(encoding="utf-8")
                + f'\nkill() {{ if [[ "$*" == *"-KILL -- -"* ]]; then echo "$*" >> "{kill_log}"; fi; builtin kill "$@"; }}\n',
                encoding="utf-8",
            )
            env = dict(
                os.environ,
                BASH_ENV=str(root / "prelude.bash"),
                ACCEPTANCE_TRANSPORT=str(root / "python_transport.py"),
                PYTHONPATH=str(REPO / "src"),
            )
            done = subprocess.run(
                [
                    "bash",
                    str(root / "scripts/run_dynanav_native_exploration.sh"),
                    str(root / "run_clean_pgid"),
                    "--shutdown-grace-s", "2", "--until-stopped",
                    "--isaac-root",
                    str(root / "isaac_stub"),
                ],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            self.assertFalse(kill_log.exists(), f"Unexpected kill -KILL -- -PGID on clean exit: {kill_log.read_text() if kill_log.exists() else ''}")

        # 4. Verify startup early-exit write failure to capture_exit.txt does not mask capture exit code 42.
        with tempfile.TemporaryDirectory(prefix="launcher-early-cap-exit-") as directory:
            root = Path(directory)
            prepare_launcher_fixture(directory)
            run_dir = root / "run_early_cap"
            (root / "python_transport.py").write_text(
                f"""import pathlib, signal, subprocess, sys
run_dir = pathlib.Path({str(run_dir)!r})
args = sys.argv[1:]
if args and args[0] == 'scripts/run_dynanav_pct_scan.py':
    from unittest.mock import patch
    from embodied_navigation.simulation.dynanav import pct_scan_worker as worker
    with patch.object(worker, 'build_scan'), patch.object(worker, 'run'):
        worker.main(args[1:])
if args and args[0] == '-':
    raise SystemExit(subprocess.run([sys.executable, *args], stdin=sys.stdin).returncode)
if args and args[0] == 'scripts/run_with_bounded_log.py':
    # Pre-create capture_exit.txt as a directory so writing $CODE fails, then exit 42 before interactive exists.
    (run_dir / 'capture_exit.txt').mkdir(parents=True, exist_ok=True)
    raise SystemExit(42)
elif args and args[0] == '-m':
    stop = __import__('threading').Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    stop.wait()
    if '--save-map' in args:
        save_dir = pathlib.Path(args[args.index('--save-map') + 1])
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / 'map.json').write_text('{{"schema":"embodied_navigation_map/v1","keyframes":[]}}\\n')
elif ((args and args[0] == 'scripts/explore_waypoint_client.py' and 'map' in args)
      or (args and args[0] == 'scripts/run_dynanav_pct_scan.py' and '--build-only' not in args)):
    while True:
        signal.pause()
""",
                encoding="utf-8",
            )
            env = dict(
                os.environ,
                BASH_ENV=str(root / "prelude.bash"),
                ACCEPTANCE_TRANSPORT=str(root / "python_transport.py"),
                PYTHONPATH=str(REPO / "src"),
            )
            done = subprocess.run(
                [
                    "bash",
                    str(root / "scripts/run_dynanav_native_exploration.sh"),
                    str(run_dir),
                    "--shutdown-grace-s", "2", "--until-stopped",
                    "--isaac-root",
                    str(root / "isaac_stub"),
                ],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(done.returncode, 42, done.stdout + done.stderr)

    def test_launcher_supervisor_handles_sighup_fast_exit_and_multi_round_reap(self) -> None:
        for sig, backend_rc, label in (
            (signal.SIGHUP, 42, "sighup-42"),
            (signal.SIGTERM, 0, "sigterm-0"),
            (signal.SIGTERM, 127, "sigterm-127"),
        ):
            with self.subTest(signal=sig.name, backend_rc=backend_rc):
                with tempfile.TemporaryDirectory(prefix=f"launcher-sup-{label}-") as directory:
                    root = Path(directory)
                    prepare_launcher_fixture(directory)
                    sup_pid_file = root / "sup_pid.txt"
                    desc_file = root / "descendants.log"
                    timeline = root / "timeline.log"
                    child_code = (
                        "import os, pathlib, subprocess, sys, time; "
                        f"desc = pathlib.Path({str(desc_file)!r}); "
                        "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
                        "desc.open('a').write(f'{os.getpid()}\\n{gc.pid}\\n'); "
                        "time.sleep(30)"
                    )
                    (root / "python_transport.py").write_text(
                        f"""import os, pathlib, signal, subprocess, sys, time
sup_pid_file = pathlib.Path({str(sup_pid_file)!r})
desc_file = pathlib.Path({str(desc_file)!r})
timeline = pathlib.Path({str(timeline)!r})
args = sys.argv[1:]
if args and args[0] == 'scripts/run_dynanav_pct_scan.py':
    from unittest.mock import patch
    from embodied_navigation.simulation.dynanav import pct_scan_worker as worker
    with patch.object(worker, 'build_scan'), patch.object(worker, 'run'):
        worker.main(args[1:])
if args and args[0] == '-':
    raise SystemExit(subprocess.run([sys.executable, *args], stdin=sys.stdin).returncode)
if args and args[0] == 'scripts/run_with_bounded_log.py':
    run = pathlib.Path(args[args.index('--output') + 1])
    (run / 'interactive').mkdir(parents=True)
    time.sleep(0.25)
    deadline = time.monotonic() + 5.0
    while not sup_pid_file.is_file() and time.monotonic() < deadline:
        time.sleep(0.02)
    sup_pid = int(sup_pid_file.read_text().strip())
    os.kill(sup_pid, {int(sig)})
    while time.monotonic() < deadline:
        try:
            stat = pathlib.Path(f'/proc/{{sup_pid}}/stat').read_text()
            if stat[stat.rindex(')') + 2 :].split()[0] == 'Z':
                break
        except (FileNotFoundError, ProcessLookupError):
            break
        time.sleep(0.02)
    while not (run / 'stop_requested').exists():
        time.sleep(0.01)
elif args and 'stop' in args and '--run-dir' in args:
    (pathlib.Path(args[args.index('--run-dir') + 1]) / 'stop_requested').touch()
elif args and args[0] == '-m':
    save_dir = pathlib.Path(args[args.index('--save-map') + 1])
    def _on_term(_signum, _frame):
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / 'map.json').write_text('{{"schema":"embodied_navigation_map/v1","keyframes":[]}}\\n')
        timeline.open('a').write('backend_term\\n')
        os._exit({backend_rc})
    signal.signal(signal.SIGTERM, _on_term)
    subprocess.Popen([sys.executable, '-c', {child_code!r}])
    deadline = time.monotonic() + 5.0
    while time.monotonic() < deadline:
        if desc_file.is_file() and len(desc_file.read_text().splitlines()) >= 2:
            break
        time.sleep(0.01)
    sup_pid_file.write_text(str(os.getppid()))
    while True:
        signal.pause()
elif ((args and args[0] == 'scripts/explore_waypoint_client.py' and 'map' in args)
      or (args and args[0] == 'scripts/run_dynanav_pct_scan.py' and '--build-only' not in args)):
    while True:
        signal.pause()
""",
                        encoding="utf-8",
                    )
                    env = dict(
                        os.environ,
                        BASH_ENV=str(root / "prelude.bash"),
                        ACCEPTANCE_TRANSPORT=str(root / "python_transport.py"),
                        PYTHONPATH=str(REPO / "src"),
                    )
                    done = subprocess.run(
                        [
                            # 让子进程从默认 HUP 处置启动，覆盖测试宿主可能继承的忽略状态。
                            "env", "--default-signal=HUP",
                            "bash",
                            str(root / "scripts/run_dynanav_native_exploration.sh"),
                            str(root / "run_sup"),
                            "--shutdown-grace-s", "2", "--until-stopped",
                            "--isaac-root",
                            str(root / "isaac_stub"),
                        ],
                        cwd=root,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=15,
                    )
                    # Supervisor exits mid-capture in response to the direct signal -> launcher exits 7,
                    # while backend_exit.txt must preserve the real backend exit code (not 129/143).
                    self.assertEqual(done.returncode, 7, done.stdout + done.stderr)
                    self.assertEqual(
                        (root / "run_sup/backend_exit.txt").read_text(encoding="utf-8").strip(),
                        str(backend_rc),
                    )
                    self.assertIn("backend_term", timeline.read_text(encoding="utf-8"))
                    desc_pids = [int(p) for p in desc_file.read_text(encoding="utf-8").splitlines() if p.strip()]
                    self.assertEqual(len(desc_pids), 2)
                    wait_ev = threading.Event()
                    for dpid in desc_pids:
                        self._assert_pid_not_running(dpid)

        # Verify cleanup SIGTERM fast exit (0 and 127) and direct un-signaled exit 127 preserve real exit codes.
        for mode, backend_rc, expected_launcher_rc in (
            ("cleanup_term", 0, 0),
            ("cleanup_term", 127, 127),
            ("direct_exit", 127, 7),
        ):
            with (
                self.subTest(mode=mode, backend_rc=backend_rc),
                tempfile.TemporaryDirectory(prefix=f"launcher-sup-{mode}-{backend_rc}-") as directory,
            ):
                root = Path(directory)
                prepare_launcher_fixture(directory)
                if mode == "cleanup_term":
                    backend_body = (
                        "    def _on_term(_signum, _frame):\n"
                        "        save_dir.mkdir(parents=True, exist_ok=True)\n"
                        "        (save_dir / 'map.json').write_text('{\"schema\":\"embodied_navigation_map/v1\",\"keyframes\":[]}\\n')\n"
                        f"        os._exit({backend_rc})\n"
                        "    signal.signal(signal.SIGTERM, _on_term)\n"
                        "    while True:\n"
                        "        signal.pause()\n"
                    )
                    cap_delay = 0.4
                else:
                    backend_body = f"    time.sleep(0.15)\n    os._exit({backend_rc})\n"
                    cap_delay = 0.8
                (root / "python_transport.py").write_text(
                    f"""import os, pathlib, signal, subprocess, sys, time
args = sys.argv[1:]
if args and args[0] == 'scripts/run_dynanav_pct_scan.py':
    from unittest.mock import patch
    from embodied_navigation.simulation.dynanav import pct_scan_worker as worker
    with patch.object(worker, 'build_scan'), patch.object(worker, 'run'):
        worker.main(args[1:])
if args and args[0] == '-':
    raise SystemExit(subprocess.run([sys.executable, *args], stdin=sys.stdin).returncode)
if args and args[0] == 'scripts/run_with_bounded_log.py':
    run = pathlib.Path(args[args.index('--output') + 1])
    (run / 'interactive').mkdir(parents=True)
    time.sleep({cap_delay})
elif args and args[0] == '-m':
    save_dir = pathlib.Path(args[args.index('--save-map') + 1])
{backend_body}elif ((args and args[0] == 'scripts/explore_waypoint_client.py' and 'map' in args)
      or (args and args[0] == 'scripts/run_dynanav_pct_scan.py' and '--build-only' not in args)):
    while True:
        signal.pause()
""",
                    encoding="utf-8",
                )
                env = dict(
                    os.environ,
                    BASH_ENV=str(root / "prelude.bash"),
                    ACCEPTANCE_TRANSPORT=str(root / "python_transport.py"),
                    PYTHONPATH=str(REPO / "src"),
                )
                done = subprocess.run(
                    [
                        "bash",
                        str(root / "scripts/run_dynanav_native_exploration.sh"),
                        str(root / "run_rc"),
                        "--shutdown-grace-s", "2", "--until-stopped",
                        "--isaac-root",
                        str(root / "isaac_stub"),
                    ],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(done.returncode, expected_launcher_rc, done.stdout + done.stderr)
                self.assertEqual(
                    (root / "run_rc/backend_exit.txt").read_text(encoding="utf-8").strip(),
                    str(backend_rc),
                )

        # Verify PY_REAP_PGID: /proc PermissionError skip, pidfd re-check against PID reuse, multi-round reap, and fail-closed PermissionError.
        launcher_text = LAUNCHER_PATH.read_text(encoding="utf-8")
        self.assertNotIn("PY_REAP_PGID' || true", launcher_text)
        m_reap = re.search(r"<<'PY_REAP_PGID'\n(.*?)\nPY_REAP_PGID", launcher_text, flags=re.DOTALL)
        self.assertIsNotNone(m_reap)
        reap_code = m_reap.group(1)

        with tempfile.TemporaryDirectory(prefix="reap-pgid-proc-") as proc_tmp:
            proc_dir = Path(proc_tmp)
            sup_pid, pgid, reaper_pid = 9001, 9001, 9002
            (proc_dir / str(sup_pid)).mkdir()
            (proc_dir / str(sup_pid) / "stat").write_text(f"{sup_pid} (bash) S 1 {pgid} {pgid}\n")
            (proc_dir / "6001").mkdir()
            (proc_dir / "6001/stat").write_text("6001 (other_user) S 1 8888 8888\n")
            (proc_dir / "5001").mkdir()
            (proc_dir / "5001/stat").write_text(f"5001 (child) S {sup_pid} {pgid} {pgid}\n")
            (proc_dir / "5004").mkdir()
            (proc_dir / "5004/stat").write_text(f"5004 (old) S {sup_pid} {pgid} {pgid}\n")
            sent_kills: list[int] = []
            opened_fds: list[int] = []
            closed_fds: list[int] = []

            def _fake_pidfd_open(pid: int) -> int:
                fd = 10000 + pid
                opened_fds.append(fd)
                if pid == 5004:
                    (proc_dir / "5004/stat").write_text("5004 (reused) S 1 9999 9999\n")
                return fd

            def _fake_pidfd_send_signal(fd: int, sig: int) -> None:
                pid = fd - 10000
                sent_kills.append(pid)
                if pid == 5001:
                    shutil.rmtree(proc_dir / "5001")
                    (proc_dir / "5002").mkdir()
                    (proc_dir / "5002/stat").write_text(f"5002 (grandchild) S 5001 {pgid} {pgid}\n")
                elif pid == 5002:
                    shutil.rmtree(proc_dir / "5002")
                    raise ProcessLookupError(pid)
                elif pid == 5003:
                    raise PermissionError("EPERM")

            orig_close = os.close

            def _fake_close(fd: int) -> None:
                if fd >= 10000:
                    closed_fds.append(fd)
                    return
                orig_close(fd)

            def _fake_path(arg: str) -> Path:
                return proc_dir if arg == "/proc" else Path(arg)

            import contextlib, io, pathlib

            orig_read_text = pathlib.PosixPath.read_text

            def _fake_read_text(self_path: pathlib.PosixPath, *args, **kwargs) -> str:
                if self_path == proc_dir / "6001/stat":
                    raise PermissionError("hidepid")
                return orig_read_text(self_path, *args, **kwargs)

            with (
                mock.patch.object(sys, "argv", ["reap", str(sup_pid), "supervisor", "/tmp/run/map", "0"]),
                mock.patch.object(os, "getpgid", return_value=pgid),
                mock.patch.object(os, "getpid", return_value=reaper_pid),
                mock.patch.object(os, "pidfd_open", side_effect=_fake_pidfd_open),
                mock.patch.object(os, "close", side_effect=_fake_close),
                mock.patch.object(signal, "pidfd_send_signal", side_effect=_fake_pidfd_send_signal),
                mock.patch.object(pathlib, "Path", side_effect=_fake_path),
                mock.patch.object(pathlib.PosixPath, "read_text", autospec=True, side_effect=_fake_read_text),
            ):
                exec(compile(reap_code, "PY_REAP_PGID", "exec"), {})
            self.assertEqual(sent_kills, [5001, 5002])
            self.assertEqual(sorted(opened_fds), sorted(closed_fds))

            # Escaped mode: kills cmdline-verified seed descendants first, then seed; ignores unrelated PGID processes.
            sent_kills.clear()
            opened_fds.clear()
            closed_fds.clear()
            shutil.rmtree(proc_dir / str(sup_pid))
            shutil.rmtree(proc_dir / "5004")
            for pid, text, cmd in (
                (5010, f"5010 (node) S {sup_pid} {pgid} {pgid}\n", b"python3\0--save-map\0/tmp/run/map\0"),
                (5011, f"5011 (worker) S 5010 {pgid} {pgid}\n", b"python3\0-c\0worker\0"),
                (5013, f"5013 (leaf) S 5011 {pgid} {pgid}\n", b"python3\0-c\0leaf\0"),
                (5012, f"5012 (other) S 1 {pgid} {pgid}\n", b"bash\0unrelated\0"),
            ):
                (proc_dir / str(pid)).mkdir()
                (proc_dir / str(pid) / "stat").write_text(text)
                (proc_dir / str(pid) / "cmdline").write_bytes(cmd)

            def _fake_escaped_signal(fd: int, sig: int) -> None:
                pid = fd - 10000
                sent_kills.append(pid)
                shutil.rmtree(proc_dir / str(pid))

            with (
                mock.patch.object(sys, "argv", ["reap", str(sup_pid), "escaped", "/tmp/run/map", "100"]),
                mock.patch.object(os, "getpid", return_value=reaper_pid),
                mock.patch.object(os, "pidfd_open", side_effect=_fake_pidfd_open),
                mock.patch.object(os, "close", side_effect=_fake_close),
                mock.patch.object(signal, "pidfd_send_signal", side_effect=_fake_escaped_signal),
                mock.patch.object(pathlib, "Path", side_effect=_fake_path),
                mock.patch.object(pathlib.PosixPath, "read_text", autospec=True, side_effect=_fake_read_text),
            ):
                exec(compile(reap_code, "PY_REAP_PGID", "exec"), {})
            self.assertEqual(sent_kills, [5013, 5011, 5010])
            self.assertEqual(sorted(opened_fds), sorted(closed_fds))

            # Owned mode: kills descendants first, then launcher-owned supervisor last.
            sent_kills.clear()
            opened_fds.clear()
            closed_fds.clear()
            shutil.rmtree(proc_dir / "5012")
            (proc_dir / str(sup_pid)).mkdir()
            (proc_dir / str(sup_pid) / "stat").write_text(f"{sup_pid} (bash) S 100 {pgid} {pgid}\n")
            (proc_dir / "5020").mkdir()
            (proc_dir / "5020/stat").write_text(f"5020 (stuck) S {sup_pid} {pgid} {pgid}\n")
            with (
                mock.patch.object(sys, "argv", ["reap", str(sup_pid), "owned", "/tmp/run/map", "100"]),
                mock.patch.object(os, "getpid", return_value=reaper_pid),
                mock.patch.object(os, "pidfd_open", side_effect=_fake_pidfd_open),
                mock.patch.object(os, "close", side_effect=_fake_close),
                mock.patch.object(signal, "pidfd_send_signal", side_effect=_fake_escaped_signal),
                mock.patch.object(pathlib, "Path", side_effect=_fake_path),
                mock.patch.object(pathlib.PosixPath, "read_text", autospec=True, side_effect=_fake_read_text),
            ):
                exec(compile(reap_code, "PY_REAP_PGID", "exec"), {})
            self.assertEqual(sent_kills, [5020, sup_pid])
            self.assertEqual(sorted(opened_fds), sorted(closed_fds))

            opened_fds.clear()
            closed_fds.clear()
            (proc_dir / str(sup_pid)).mkdir()
            (proc_dir / str(sup_pid) / "stat").write_text(f"{sup_pid} (bash) S 1 {pgid} {pgid}\n")
            (proc_dir / "5003").mkdir()
            (proc_dir / "5003/stat").write_text(f"5003 (locked) S {sup_pid} {pgid} {pgid}\n")
            err_buf = io.StringIO()
            with (
                mock.patch.object(sys, "argv", ["reap", str(sup_pid), "supervisor", "/tmp/run/map", "0"]),
                mock.patch.object(os, "getpgid", return_value=pgid),
                mock.patch.object(os, "getpid", return_value=reaper_pid),
                mock.patch.object(os, "pidfd_open", side_effect=_fake_pidfd_open),
                mock.patch.object(os, "close", side_effect=_fake_close),
                mock.patch.object(signal, "pidfd_send_signal", side_effect=_fake_pidfd_send_signal),
                mock.patch.object(pathlib, "Path", side_effect=_fake_path),
                mock.patch.object(pathlib.PosixPath, "read_text", autospec=True, side_effect=_fake_read_text),
                contextlib.redirect_stderr(err_buf),
            ):
                with self.assertRaises(SystemExit) as cm:
                    exec(compile(reap_code, "PY_REAP_PGID", "exec"), {})
            self.assertEqual(cm.exception.code, 1)
            self.assertIn("EPERM", err_buf.getvalue())
            self.assertEqual(opened_fds, closed_fds)

    def test_launcher_handles_post_wait_term_and_external_sigkill_without_lock_leak(self) -> None:
        # 1. After backend_child is reaped, repeated SIGTERM to supervisor never signals old backend PID again.
        with tempfile.TemporaryDirectory(prefix="launcher-post-wait-term-") as directory:
            root = Path(directory)
            prepare_launcher_fixture(directory)
            sup_pid_file = root / "sup_pid.txt"
            backend_pid_file = root / "backend_pid.txt"
            child_pid_file = root / "child_pid.txt"
            sup_kill_log = root / "sup_kill.log"
            (root / "prelude.bash").write_text(
                (root / "prelude.bash").read_text(encoding="utf-8")
                + f'\nkill() {{ if [[ "$*" == *"-TERM "* ]]; then echo "$*" >> "{sup_kill_log}"; fi; builtin kill "$@"; }}\n',
                encoding="utf-8",
            )
            (root / "python_transport.py").write_text(
                f"""import os, pathlib, signal, subprocess, sys, time
sup_pid_file = pathlib.Path({str(sup_pid_file)!r})
backend_pid_file = pathlib.Path({str(backend_pid_file)!r})
child_pid_file = pathlib.Path({str(child_pid_file)!r})
args = sys.argv[1:]
if args and args[0] == 'scripts/run_dynanav_pct_scan.py':
    from unittest.mock import patch
    from embodied_navigation.simulation.dynanav import pct_scan_worker as worker
    with patch.object(worker, 'build_scan'), patch.object(worker, 'run'):
        worker.main(args[1:])
if args and args[0] == '-':
    raise SystemExit(subprocess.run([sys.executable, *args], stdin=sys.stdin).returncode)
if args and args[0] == 'scripts/run_with_bounded_log.py':
    run = pathlib.Path(args[args.index('--output') + 1])
    (run / 'interactive').mkdir(parents=True)
    time.sleep(0.25)
    deadline = time.monotonic() + 5.0
    while (not sup_pid_file.is_file() or not backend_pid_file.is_file()) and time.monotonic() < deadline:
        time.sleep(0.02)
    sup_pid = int(sup_pid_file.read_text().strip())
    backend_pid = int(backend_pid_file.read_text().strip())
    os.kill(sup_pid, signal.SIGTERM)
    while time.monotonic() < deadline:
        if not pathlib.Path(f'/proc/{{backend_pid}}/stat').exists():
            break
        time.sleep(0.01)
    for _ in range(3):
        try:
            os.kill(sup_pid, signal.SIGTERM)
        except ProcessLookupError:
            break
        time.sleep(0.005)
    time.sleep(0.35)
elif args and args[0] == '-m':
    save_dir = pathlib.Path(args[args.index('--save-map') + 1])
    def _on_term(_signum, _frame):
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / 'map.json').write_text('{{"schema":"embodied_navigation_map/v1","keyframes":[]}}\\n')
        os._exit(0)
    signal.signal(signal.SIGTERM, _on_term)
    child = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)'])
    child_pid_file.write_text(str(child.pid))
    backend_pid_file.write_text(str(os.getpid()))
    sup_pid_file.write_text(str(os.getppid()))
    while True:
        signal.pause()
elif ((args and args[0] == 'scripts/explore_waypoint_client.py' and 'map' in args)
      or (args and args[0] == 'scripts/run_dynanav_pct_scan.py' and '--build-only' not in args)):
    while True:
        signal.pause()
""",
                encoding="utf-8",
            )
            env = dict(
                os.environ,
                BASH_ENV=str(root / "prelude.bash"),
                ACCEPTANCE_TRANSPORT=str(root / "python_transport.py"),
                PYTHONPATH=str(REPO / "src"),
            )
            done = subprocess.run(
                [
                    "bash",
                    str(root / "scripts/run_dynanav_native_exploration.sh"),
                    str(root / "run_post_wait"),
                    "--shutdown-grace-s", "2", "--until-stopped",
                    "--isaac-root",
                    str(root / "isaac_stub"),
                ],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(done.returncode, 7, done.stdout + done.stderr)
            self.assertEqual((root / "run_post_wait/backend_exit.txt").read_text(encoding="utf-8").strip(), "0")
            backend_pid = backend_pid_file.read_text(encoding="utf-8").strip()
            term_lines = [ln for ln in sup_kill_log.read_text(encoding="utf-8").splitlines() if f"-TERM {backend_pid}" in ln]
            self.assertEqual(len(term_lines), 1, term_lines)
            self._assert_pid_not_running(int(child_pid_file.read_text(encoding="utf-8").strip()))

        # 2. External SIGKILL on supervisor PID (before cleanup and inside 90s grace window):
        #    backend had no fd 9, cleanup reaps backend -> worker -> grandchild, and flock + next run re-acquire fd 9.
        import fcntl, time

        for kill_phase in ("before_cleanup", "grace_window"):
            with (
                self.subTest(kill_phase=kill_phase),
                tempfile.TemporaryDirectory(prefix=f"launcher-sup-sigkill-{kill_phase}-") as directory,
            ):
                root = Path(directory)
                prepare_launcher_fixture(directory)
                prelude_text = (root / "prelude.bash").read_text(encoding="utf-8").replace("flock() { return 0; }\n", "")
                self.assertNotIn("flock()", prelude_text)
                (root / "prelude.bash").write_text(prelude_text, encoding="utf-8")
                lock_file = root / "embodied-navigation-isaac-exclusive.lock"
                lock_probe_file = root / "lock_probe.txt"
                sup_pid_file = root / "sup_pid.txt"
                pids_file = root / "backend_pids.log"
                fd9_file = root / "fd9.txt"
                grace_flag = root / "in_grace.flag"
                worker_code = (
                    "import os, pathlib, subprocess, sys, time; "
                    f"pf = pathlib.Path({str(pids_file)!r}); "
                    "gc = subprocess.Popen([sys.executable, '-c', 'import time; time.sleep(30)']); "
                    "pf.open('a').write(f'{os.getpid()}\\n{gc.pid}\\n'); "
                    "time.sleep(30)"
                )
                cap_hook = (
                    "    os.kill(int(sup_pid_file.read_text().strip()), signal.SIGKILL)\n    time.sleep(0.35)\n"
                    if kill_phase == "before_cleanup"
                    else "    time.sleep(0.05)\n"
                )
                term_handler = (
                    "    signal.signal(signal.SIGTERM, lambda *_: pathlib.Path("
                    f"{str(grace_flag)!r}).write_text('1'))\n"
                    if kill_phase == "grace_window"
                    else ""
                )
                (root / "python_transport.py").write_text(
                    f"""import fcntl, os, pathlib, signal, subprocess, sys, time
lock_file = pathlib.Path({str(lock_file)!r})
lock_probe_file = pathlib.Path({str(lock_probe_file)!r})
sup_pid_file = pathlib.Path({str(sup_pid_file)!r})
pids_file = pathlib.Path({str(pids_file)!r})
fd9_file = pathlib.Path({str(fd9_file)!r})
args = sys.argv[1:]
if args and args[0] == 'scripts/run_dynanav_pct_scan.py':
    from unittest.mock import patch
    from embodied_navigation.simulation.dynanav import pct_scan_worker as worker
    with patch.object(worker, 'build_scan'), patch.object(worker, 'run'):
        worker.main(args[1:])
if args and args[0] == '-':
    raise SystemExit(subprocess.run([sys.executable, *args], stdin=sys.stdin).returncode)
if args and args[0] == 'scripts/run_with_bounded_log.py':
    run = pathlib.Path(args[args.index('--output') + 1])
    (run / 'interactive').mkdir(parents=True)
    time.sleep(0.25)
    deadline = time.monotonic() + 5.0
    while (not sup_pid_file.is_file() or not pids_file.is_file() or len(pids_file.read_text().splitlines()) < 3) and time.monotonic() < deadline:
        time.sleep(0.02)
    assert not pathlib.Path('/proc/self/fd/9').exists()
    with lock_file.open('r+') as lfh:
        try:
            fcntl.flock(lfh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            fcntl.flock(lfh.fileno(), fcntl.LOCK_UN)
            lock_probe_file.write_text('unlocked')
        except BlockingIOError:
            lock_probe_file.write_text('locked')
{cap_hook}elif args and args[0] == '-m':
{term_handler}    fd9_file.write_text('open' if pathlib.Path('/proc/self/fd/9').exists() else 'closed')
    pids_file.open('a').write(f'{{os.getpid()}}\\n')
    subprocess.Popen([sys.executable, '-c', {worker_code!r}])
    deadline = time.monotonic() + 5.0
    while (not pids_file.is_file() or len(pids_file.read_text().splitlines()) < 3) and time.monotonic() < deadline:
        time.sleep(0.01)
    sup_pid_file.write_text(str(os.getppid()))
    while True:
        signal.pause()
elif ((args and args[0] == 'scripts/explore_waypoint_client.py' and 'map' in args)
      or (args and args[0] == 'scripts/run_dynanav_pct_scan.py' and '--build-only' not in args)):
    while True:
        signal.pause()
""",
                    encoding="utf-8",
                )
                killer_stop = threading.Event()
                killer_thread = None
                if kill_phase == "grace_window":
                    def _kill_in_grace() -> None:
                        deadline = time.monotonic() + 10.0
                        while not killer_stop.is_set() and time.monotonic() < deadline:
                            if grace_flag.is_file() and sup_pid_file.is_file():
                                os.kill(int(sup_pid_file.read_text().strip()), signal.SIGKILL)
                                return
                            killer_stop.wait(0.02)

                    killer_thread = threading.Thread(target=_kill_in_grace, daemon=True)
                    killer_thread.start()
                env = dict(
                    os.environ,
                    BASH_ENV=str(root / "prelude.bash"),
                    ACCEPTANCE_TRANSPORT=str(root / "python_transport.py"),
                    PYTHONPATH=str(REPO / "src"),
                )
                try:
                    done = subprocess.run(
                        [
                            "bash",
                            str(root / "scripts/run_dynanav_native_exploration.sh"),
                            str(root / "run_kill_sup"),
                            "--shutdown-grace-s", "2", "--until-stopped",
                            "--isaac-root",
                            str(root / "isaac_stub"),
                        ],
                        cwd=root,
                        env=env,
                        capture_output=True,
                        text=True,
                        timeout=15,
                    )
                finally:
                    killer_stop.set()
                    if killer_thread is not None:
                        killer_thread.join(timeout=5)
                self.assertNotEqual(done.returncode, 0)
                self.assertEqual(lock_probe_file.read_text(encoding="utf-8"), "locked")
                self.assertEqual(fd9_file.read_text(encoding="utf-8"), "closed")
                recorded = [int(p.strip()) for p in pids_file.read_text(encoding="utf-8").splitlines() if p.strip()]
                self.assertEqual(len(recorded), 3, recorded)
                for raw_pid in recorded:
                    self._assert_pid_not_running(raw_pid)

                with lock_file.open("r+") as lock_fh:
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
                    fcntl.flock(lock_fh.fileno(), fcntl.LOCK_UN)

                (root / "python_transport.py").write_text(
                    """import pathlib, signal, subprocess, sys, threading, time
args = sys.argv[1:]
if args and args[0] == 'scripts/run_dynanav_pct_scan.py':
    from unittest.mock import patch
    from embodied_navigation.simulation.dynanav import pct_scan_worker as worker
    with patch.object(worker, 'build_scan'), patch.object(worker, 'run'):
        worker.main(args[1:])
if args and args[0] == '-':
    raise SystemExit(subprocess.run([sys.executable, *args], stdin=sys.stdin).returncode)
if args and args[0] == 'scripts/run_with_bounded_log.py':
    run = pathlib.Path(args[args.index('--output') + 1])
    (run / 'interactive').mkdir(parents=True)
    time.sleep(0.2)
elif args and args[0] == '-m':
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    stop.wait()
    if '--save-map' in args:
        save_dir = pathlib.Path(args[args.index('--save-map') + 1])
        save_dir.mkdir(parents=True, exist_ok=True)
        (save_dir / 'map.json').write_text('{"schema":"embodied_navigation_map/v1","keyframes":[]}\\n')
elif ((args and args[0] == 'scripts/explore_waypoint_client.py' and 'map' in args)
      or (args and args[0] == 'scripts/run_dynanav_pct_scan.py' and '--build-only' not in args)):
    while True:
        signal.pause()
""",
                    encoding="utf-8",
                )
                done_next = subprocess.run(
                    [
                        "bash",
                        str(root / "scripts/run_dynanav_native_exploration.sh"),
                        str(root / "run_next"),
                        "--shutdown-grace-s", "2", "--until-stopped",
                        "--isaac-root",
                        str(root / "isaac_stub"),
                    ],
                    cwd=root,
                    env=env,
                    capture_output=True,
                    text=True,
                    timeout=15,
                )
                self.assertEqual(done_next.returncode, 0, done_next.stdout + done_next.stderr)

    def test_launcher_cleanup_gives_backend_grace_window_for_finalize_and_save(self) -> None:
        text = LAUNCHER_PATH.read_text(encoding="utf-8")
        non_backend_pos = text.index('[[ -n "$BACKEND" && "$pid" == "$BACKEND" ]] && continue')
        backend_term_pos = text.index('kill -TERM "$BACKEND"', non_backend_pos)
        self.assertLess(non_backend_pos, backend_term_pos)
        backend_block = text[backend_term_pos : backend_term_pos + 500]
        match = re.search(r"deadline=\$\(\(SECONDS \+ (\d+)\)\)", backend_block)
        self.assertIsNotNone(match, backend_block)
        self.assertGreaterEqual(int(match.group(1)), 60)

    def test_launcher_truth_pose_mode_skips_backend_unless_with_slam_observer(self) -> None:
        with tempfile.TemporaryDirectory(prefix="launcher-truth-only-") as directory:
            done, commands = launch_without_external_processes(directory, ["--truth-pose"])
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            backend_cmds = [
                argv for argv in commands if len(argv) >= 2 and argv[0] == "-m" and argv[1] == NODE_MODULE
            ]
            self.assertEqual(backend_cmds, [])
            self.assertFalse((Path(directory) / "run/configuration/slam_backend_config.json").exists())

        with tempfile.TemporaryDirectory(prefix="launcher-truth-observer-") as directory:
            done, commands = launch_without_external_processes(
                directory, ["--truth-pose", "--with-slam-observer"]
            )
            self.assertEqual(done.returncode, 0, done.stdout + done.stderr)
            backend_cmds = [
                argv for argv in commands if len(argv) >= 2 and argv[0] == "-m" and argv[1] == NODE_MODULE
            ]
            self.assertEqual(len(backend_cmds), 1)
            self.assertTrue((Path(directory) / "run/configuration/slam_backend_config.json").is_file())

    def test_launcher_rejects_directory_named_map_json(self) -> None:
        with tempfile.TemporaryDirectory(prefix="launcher-dir-mapjson-") as directory:
            root = Path(directory)
            prepare_launcher_fixture(directory)
            (root / "python_transport.py").write_text(
                """import pathlib, signal, subprocess, sys, threading, time
args = sys.argv[1:]
if args and args[0] == 'scripts/run_dynanav_pct_scan.py':
    from unittest.mock import patch
    from embodied_navigation.simulation.dynanav import pct_scan_worker as worker
    with patch.object(worker, 'build_scan'), patch.object(worker, 'run'):
        worker.main(args[1:])
if args and args[0] == '-':
    raise SystemExit(subprocess.run([sys.executable, *args], stdin=sys.stdin).returncode)
if args and args[0] == 'scripts/run_with_bounded_log.py':
    run = pathlib.Path(args[args.index('--output')+1])
    (run/'interactive').mkdir(parents=True)
    time.sleep(.3)
elif args and args[0] == '-m':
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    stop.wait()
    if '--save-map' in args:
        save_dir = pathlib.Path(args[args.index('--save-map') + 1])
        (save_dir / 'map.json').mkdir(parents=True, exist_ok=True)
elif ((args and args[0] == 'scripts/explore_waypoint_client.py' and 'map' in args)
      or (args and args[0] == 'scripts/run_dynanav_pct_scan.py' and '--build-only' not in args)):
    while True:
        signal.pause()
""",
                encoding="utf-8",
            )
            env = dict(
                os.environ,
                BASH_ENV=str(root / "prelude.bash"),
                ACCEPTANCE_TRANSPORT=str(root / "python_transport.py"),
                PYTHONPATH=str(REPO / "src"),
            )
            done = subprocess.run(
                [
                    "bash",
                    str(root / "scripts/run_dynanav_native_exploration.sh"),
                    str(root / "run_dirmap"),
                    "--shutdown-grace-s", "2", "--until-stopped",
                    "--isaac-root",
                    str(root / "isaac_stub"),
                ],
                cwd=root,
                env=env,
                capture_output=True,
                text=True,
                timeout=15,
            )
            self.assertEqual(done.returncode, 8, done.stdout + done.stderr)


class BackendNodeShutdownAndFallbackTests(unittest.TestCase):
    def test_node_main_waits_for_in_flight_poll_barrier_before_spool_drain(self) -> None:
        with tempfile.TemporaryDirectory(prefix="node-barrier-") as td:
            root = Path(td)
            spool = root / "spool"
            save_map_dir = root / "map"
            status_file = root / "backend_status.json"
            frames = _fixture_spool_frames(count=3)
            F.write_spool(spool, frames[:2], epoch=0, first_sequence=0)

            test_case = self
            events: list[str] = []
            poll_entered = threading.Event()
            release_poll = threading.Event()
            ingest_keys: list[tuple[int, int]] = []
            orig_ingest = SlamBackend.ingest

            def _tracked_ingest(self_be, kf):
                ingest_keys.append(kf.key)
                if kf.key == (0, 0):
                    poll_entered.set()
                    test_case.assertTrue(release_poll.wait(timeout=5.0))
                return orig_ingest(self_be, kf)

            class _BarrierExecutor:
                def __init__(self, num_threads=2):
                    self._node = None
                    self._worker = None

                def add_node(self, node):
                    self._node = node

                def spin_once(self, timeout_sec=0.1):
                    if self._worker is None:
                        self._worker = threading.Thread(
                            target=lambda: [cb() for cb in self._node._callbacks],
                            daemon=True,
                        )
                        self._worker.start()
                        test_case.assertTrue(poll_entered.wait(timeout=5.0))
                        # Write 3rd keyframe while poll() is blocked in kf_0_0, then SIGTERM immediately.
                        F.write_spool(spool, [frames[2]], epoch=0, first_sequence=2)
                        os.kill(os.getpid(), signal.SIGTERM)

                        def _unblock():
                            # Wait slightly so main() reaches begin_shutdown_and_wait() before unblocking.
                            threading.Event().wait(0.05)
                            release_poll.set()

                        threading.Thread(target=_unblock, daemon=True).start()

                def shutdown(self):
                    events.append("executor_shutdown")
                    # Intentionally DO NOT join self._worker (simulating Jazzy MultiThreadedExecutor.shutdown).

            stubs = _make_ros_stubs(events, executor_cls=_BarrierExecutor)
            orig_sigint = signal.getsignal(signal.SIGINT)
            orig_sigterm = signal.getsignal(signal.SIGTERM)
            try:
                with (
                    mock.patch.dict(sys.modules, stubs),
                    mock.patch.object(SlamBackend, "ingest", _tracked_ingest),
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
                            str(INDOOR_PLANAR_BA_CONFIG),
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
            self.assertEqual(sorted(ingest_keys), [(0, 0), (0, 1), (0, 2)])
            self.assertEqual(len(ingest_keys), 3, f"Duplicate ingest race detected: {ingest_keys}")
            self.assertEqual(list(spool.iterdir()), [])
            self.assertEqual(len(MapStore.load(save_map_dir).keyframes), 3)

    def test_node_main_runs_finalize_before_save_map_and_records_status(self) -> None:
        with tempfile.TemporaryDirectory(prefix="node-cpp-finalize-") as td:
            root = Path(td)
            spool = root / "spool"
            save_map_dir = root / "map"
            status_file = root / "backend_status.json"
            frames = _fixture_spool_frames(count=4, drift_z_step=0.04)
            F.write_spool(spool, frames[:3], epoch=0, first_sequence=0)

            events: list[str] = []
            spin_calls = 0

            class _SeqExecutor:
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
                        F.write_spool(spool, [frames[3]], epoch=0, first_sequence=3)
                        os.kill(os.getpid(), signal.SIGTERM)

                def shutdown(self):
                    events.append("executor_shutdown")

            stubs = _make_ros_stubs(events, executor_cls=_SeqExecutor)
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
                            str(INDOOR_PLANAR_BA_CONFIG),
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
            self.assertLess(events.index("executor_shutdown"), events.index("rclpy_shutdown"))
            self.assertLess(events.index("rclpy_shutdown"), events.index("backend_finalize"))
            self.assertLess(events.index("backend_finalize"), events.index("backend_save_map"))
            self.assertEqual(len(MapStore.load(save_map_dir).keyframes), 4)
            status_data = json.loads(status_file.read_text(encoding="utf-8"))
            self.assertEqual(status_data["keyframes"], 4)
            self.assertIsNotNone(status_data["finalize"])
            if accel.get_accel_lib() is not None:
                self.assertTrue(status_data["finalize"]["ran"])
                self.assertTrue(status_data["finalize"]["used_cpp"])
                self.assertGreater(status_data["finalize"]["clusters_used"], 0)
                self.assertGreater(status_data["finalize"]["accepted_steps"], 0)
                self.assertTrue(status_data["finalize"]["committed"])
                self.assertGreaterEqual(status_data["stats"]["planar_ba_global_runs"], 1)
                self.assertTrue(status_data["stats"]["planar_ba_cpp_available"])
                self.assertFalse(status_data["stats"]["planar_ba_degraded"])

    def test_node_main_waits_for_in_flight_on_odometry_barrier(self) -> None:
        with tempfile.TemporaryDirectory(prefix="node-odom-barrier-") as td:
            root = Path(td)
            spool = root / "spool"
            save_map_dir = root / "map"
            test_case = self
            events: list[str] = []
            odom_entered = threading.Event()
            release_odom = threading.Event()
            sub_callbacks = []

            class _OdomNode:
                def __init__(self, name):
                    pass

                def create_publisher(self, *a, **kw):
                    return types.SimpleNamespace(publish=lambda msg: events.append("odom_pub"))

                def create_subscription(self, _msg_type, _topic, cb, _qos, callback_group=None):
                    sub_callbacks.append(cb)

                def create_timer(self, period, cb, callback_group=None):
                    return types.SimpleNamespace(cancel=lambda: events.append("timer_cancel"))

                def destroy_timer(self, timer):
                    events.append("timer_destroy")

                def destroy_node(self):
                    events.append("node_destroy")

                def get_clock(self):
                    return types.SimpleNamespace(now=lambda: types.SimpleNamespace(to_msg=lambda: 0))

                def get_logger(self):
                    return types.SimpleNamespace(info=lambda *a: None, warning=lambda *a: None)

            class _OdomBarrierExecutor:
                def __init__(self, num_threads=2):
                    self._worker = None

                def add_node(self, node):
                    pass

                def spin_once(self, timeout_sec=0.1):
                    if self._worker is None:
                        msg = types.SimpleNamespace(
                            header=types.SimpleNamespace(frame_id="dynanav_lio_map", stamp=1),
                            pose=types.SimpleNamespace(
                                pose=types.SimpleNamespace(
                                    position=types.SimpleNamespace(x=0.0, y=0.0, z=0.0),
                                    orientation=types.SimpleNamespace(x=0.0, y=0.0, z=0.0, w=1.0),
                                )
                            ),
                        )
                        self._worker = threading.Thread(target=lambda: sub_callbacks[0](msg), daemon=True)
                        self._worker.start()
                        test_case.assertTrue(odom_entered.wait(timeout=5.0))
                        os.kill(os.getpid(), signal.SIGTERM)

                        def _unblock():
                            threading.Event().wait(0.05)
                            release_odom.set()

                        threading.Thread(target=_unblock, daemon=True).start()

                def shutdown(self):
                    events.append("executor_shutdown")

            stubs = _make_ros_stubs(events, executor_cls=_OdomBarrierExecutor, node_base_cls=_OdomNode)
            orig_sigint = signal.getsignal(signal.SIGINT)
            orig_sigterm = signal.getsignal(signal.SIGTERM)
            try:
                with mock.patch.dict(sys.modules, stubs):
                    sys.modules.pop(NODE_MODULE, None)
                    node_mod = importlib.import_module(NODE_MODULE)
                    orig_write_pose = node_mod.write_pose

                    def _blocking_write_pose(pose, T):
                        odom_entered.set()
                        test_case.assertTrue(release_odom.wait(timeout=5.0))
                        return orig_write_pose(pose, T)

                    with mock.patch.object(node_mod, "write_pose", _blocking_write_pose):
                        rc = node_mod.main(
                            [
                                "--spool",
                                str(spool),
                                "--odometry-topic",
                                "/dynanav/rtx_livo/post_vio_odometry",
                                "--namespace",
                                "/dynanav/backend",
                                "--config",
                                str(INDOOR_PLANAR_BA_CONFIG),
                                "--save-map",
                                str(save_map_dir),
                            ]
                        )
            finally:
                signal.signal(signal.SIGINT, orig_sigint)
                signal.signal(signal.SIGTERM, orig_sigterm)

            self.assertEqual(rc, 0)
            self.assertLess(events.index("odom_pub"), events.index("node_destroy"))

    def test_node_main_continues_cleanup_and_saves_map_when_spool_drain_rmtree_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="node-drain-err-") as td:
            root = Path(td)
            spool = root / "spool"
            save_map_dir = root / "map"
            status_file = root / "backend_status.json"
            F.write_spool(spool, _fixture_spool_frames(count=2), epoch=0, first_sequence=0)

            events: list[str] = []

            class _ImmediateExitExecutor:
                def __init__(self, num_threads=2):
                    pass

                def add_node(self, node):
                    pass

                def spin_once(self, timeout_sec=0.1):
                    os.kill(os.getpid(), signal.SIGTERM)

                def shutdown(self):
                    events.append("executor_shutdown")

            stubs = _make_ros_stubs(events, executor_cls=_ImmediateExitExecutor)
            orig_sigint = signal.getsignal(signal.SIGINT)
            orig_sigterm = signal.getsignal(signal.SIGTERM)
            try:
                with mock.patch.dict(sys.modules, stubs):
                    sys.modules.pop(NODE_MODULE, None)
                    node_mod = importlib.import_module(NODE_MODULE)
                    orig_rmtree = node_mod.shutil.rmtree

                    def _fail_first_spool_rmtree(path, *a, **kw):
                        p = Path(path)
                        if p.resolve().parent == spool.resolve() and p.name == "kf_0_0":
                            raise PermissionError("rmtree blocked")
                        return orig_rmtree(path, *a, **kw)

                    with mock.patch.object(node_mod.shutil, "rmtree", side_effect=_fail_first_spool_rmtree):
                        rc = node_mod.main(
                            [
                                "--spool",
                                str(spool),
                                "--odometry-topic",
                                "/dynanav/rtx_livo/post_vio_odometry",
                                "--namespace",
                                "/dynanav/backend",
                                "--config",
                                str(INDOOR_PLANAR_BA_CONFIG),
                                "--save-map",
                                str(save_map_dir),
                                "--status-file",
                                str(status_file),
                            ]
                        )
            finally:
                signal.signal(signal.SIGINT, orig_sigint)
                signal.signal(signal.SIGTERM, orig_sigterm)

            self.assertEqual(rc, 1)
            self.assertIn("node_destroy", events)
            self.assertIn("rclpy_shutdown", events)
            self.assertEqual(len(MapStore.load(save_map_dir).keyframes), 2)
            self.assertFalse((spool / "kf_0_1").exists(), "healthy trailing keyframe must still be drained")
            status_data = json.loads(status_file.read_text(encoding="utf-8"))
            self.assertIn("rmtree blocked", status_data["last_error"])

    def test_node_main_returns_nonzero_and_writes_status_when_save_map_fails(self) -> None:
        with tempfile.TemporaryDirectory(prefix="node-savemap-err-") as td:
            root = Path(td)
            spool = root / "spool"
            save_map_dir = root / "map"
            status_file = root / "backend_status.json"
            F.write_spool(spool, _fixture_spool_frames(count=2), epoch=0, first_sequence=0)

            events: list[str] = []

            class _ImmediateExitExecutor:
                def __init__(self, num_threads=2):
                    pass

                def add_node(self, node):
                    pass

                def spin_once(self, timeout_sec=0.1):
                    os.kill(os.getpid(), signal.SIGTERM)

                def shutdown(self):
                    events.append("executor_shutdown")

            stubs = _make_ros_stubs(events, executor_cls=_ImmediateExitExecutor)
            orig_sigint = signal.getsignal(signal.SIGINT)
            orig_sigterm = signal.getsignal(signal.SIGTERM)
            try:
                with (
                    mock.patch.dict(sys.modules, stubs),
                    mock.patch.object(SlamBackend, "save_map", side_effect=OSError("save failed")),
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
                            str(INDOOR_PLANAR_BA_CONFIG),
                            "--save-map",
                            str(save_map_dir),
                            "--status-file",
                            str(status_file),
                        ]
                    )
            finally:
                signal.signal(signal.SIGINT, orig_sigint)
                signal.signal(signal.SIGTERM, orig_sigterm)

            self.assertEqual(rc, 1)
            status_data = json.loads(status_file.read_text(encoding="utf-8"))
            self.assertIn("save failed", status_data["last_error"])

    def test_node_main_saves_map_and_records_error_when_finalize_raises(self) -> None:
        with tempfile.TemporaryDirectory(prefix="node-finalize-err-") as td:
            root = Path(td)
            spool = root / "spool"
            save_map_dir = root / "map"
            status_file = root / "backend_status.json"
            F.write_spool(spool, _fixture_spool_frames(count=2), epoch=0, first_sequence=0)

            events: list[str] = []

            class _ImmediateExitExecutor:
                def __init__(self, num_threads=2):
                    pass

                def add_node(self, node):
                    pass

                def spin_once(self, timeout_sec=0.1):
                    os.kill(os.getpid(), signal.SIGTERM)

                def shutdown(self):
                    events.append("executor_shutdown")

            stubs = _make_ros_stubs(events, executor_cls=_ImmediateExitExecutor)
            orig_sigint = signal.getsignal(signal.SIGINT)
            orig_sigterm = signal.getsignal(signal.SIGTERM)
            try:
                with (
                    mock.patch.dict(sys.modules, stubs),
                    mock.patch.object(SlamBackend, "finalize", side_effect=ValueError("simulated finalize failure")),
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
                            str(INDOOR_PLANAR_BA_CONFIG),
                            "--save-map",
                            str(save_map_dir),
                            "--status-file",
                            str(status_file),
                        ]
                    )
            finally:
                signal.signal(signal.SIGINT, orig_sigint)
                signal.signal(signal.SIGTERM, orig_sigterm)

            self.assertEqual(rc, 1)
            self.assertEqual(len(MapStore.load(save_map_dir).keyframes), 2)
            status_data = json.loads(status_file.read_text(encoding="utf-8"))
            self.assertIn("simulated finalize failure", status_data["finalize"]["error"])
            self.assertIn("simulated finalize failure", status_data["last_error"])

    def test_node_main_survives_runtime_status_write_error_and_flags_rejected_drain_frame(self) -> None:
        with tempfile.TemporaryDirectory(prefix="node-rt-status-drain-rej-") as td:
            root = Path(td)
            spool = root / "spool"
            save_map_dir = root / "map"
            status_file = root / "backend_status.json"
            frames = _fixture_spool_frames(count=3)
            F.write_spool(spool, [frames[0]], epoch=0, first_sequence=0)

            events: list[str] = []
            spin_calls = 0

            class _TwoPollExecutor:
                def __init__(self, num_threads=2):
                    self._node = None

                def add_node(self, node):
                    self._node = node

                def spin_once(self, timeout_sec=0.1):
                    nonlocal spin_calls
                    spin_calls += 1
                    if spin_calls == 1:
                        # Runtime status write error during poll #1 must NOT crash the spin loop.
                        for cb in self._node._callbacks:
                            cb()
                        F.write_spool(spool, [frames[1]], epoch=0, first_sequence=1)
                    elif spin_calls == 2:
                        # Poll #2 must still ingest kf_0_1 despite earlier status write error.
                        for cb in self._node._callbacks:
                            cb()
                        # Add one bad keyframe + one healthy keyframe for shutdown drain.
                        bad_dir = spool / "kf_0_2"
                        bad_dir.mkdir(parents=True)
                        (bad_dir / "metadata.json").write_text("{corrupt", encoding="utf-8")
                        (bad_dir / "points_lidar.pcd").write_text("DATA ascii\n0 0 0\n", encoding="utf-8")
                        F.write_spool(spool, [frames[2]], epoch=0, first_sequence=3)
                        os.kill(os.getpid(), signal.SIGTERM)

                def shutdown(self):
                    events.append("executor_shutdown")

            stubs = _make_ros_stubs(events, executor_cls=_TwoPollExecutor)
            orig_sigint = signal.getsignal(signal.SIGINT)
            orig_sigterm = signal.getsignal(signal.SIGTERM)
            try:
                with mock.patch.dict(sys.modules, stubs):
                    sys.modules.pop(NODE_MODULE, None)
                    node_mod = importlib.import_module(NODE_MODULE)
                    orig_write_status = node_mod.BackendNode.write_status_file

                    def _fail_runtime_status_only(self_node, payload=None):
                        if payload is not None:
                            raise OSError("transient runtime status error")
                        return orig_write_status(self_node, payload=None)

                    with mock.patch.object(node_mod.BackendNode, "write_status_file", _fail_runtime_status_only):
                        rc = node_mod.main(
                            [
                                "--spool",
                                str(spool),
                                "--odometry-topic",
                                "/dynanav/rtx_livo/post_vio_odometry",
                                "--namespace",
                                "/dynanav/backend",
                                "--config",
                                str(INDOOR_PLANAR_BA_CONFIG),
                                "--save-map",
                                str(save_map_dir),
                                "--status-file",
                                str(status_file),
                            ]
                        )
            finally:
                signal.signal(signal.SIGINT, orig_sigint)
                signal.signal(signal.SIGTERM, orig_sigterm)

            # Rejected keyframe during shutdown drain sets rc=1 while still draining healthy kf_0_3.
            self.assertEqual(rc, 1)
            self.assertEqual(len(MapStore.load(save_map_dir).keyframes), 3)
            self.assertTrue((spool / "rejected_kf_0_2").is_dir())
            self.assertFalse((spool / "kf_0_3").exists())
            self.assertEqual(json.loads(status_file.read_text(encoding="utf-8"))["keyframes"], 3)

    def test_map_store_save_rejects_corrupt_manifest_preserves_unrelated_files_and_cleans_expired(self) -> None:
        with tempfile.TemporaryDirectory(prefix="mapstore-atomic-") as td:
            root = Path(td)
            target = root / "map"
            frames = _fixture_spool_frames(count=2)
            store_a = MapStore()
            for idx, (stamp_ns, T, pts) in enumerate(frames):
                store_a.add(Keyframe((0, idx), stamp_ns, T, F.T_BODY_LIDAR, pts), T, np.zeros((20, 60)))
            store_a.save(target)
            old_files = [
                row["file"] for row in json.loads((target / "map.json").read_text(encoding="utf-8"))["keyframes"]
            ]
            # Add unrelated non-map files inside target directory that must never be deleted.
            (target / "README.txt").write_text("keep me", encoding="utf-8")
            (target / "extra_dir").mkdir()
            (target / "extra_dir" / "notes.json").write_text("{}", encoding="utf-8")

            store_b = MapStore()
            for idx, (stamp_ns, T, pts) in enumerate(frames):
                store_b.add(Keyframe((1, idx), stamp_ns, T, F.T_BODY_LIDAR, pts), T, np.ones((20, 60)))

            # 1. Failure during staging np.savez preserves old map & unrelated files.
            real_savez = np.savez
            calls = 0

            def _flaky_savez(*args, **kwargs):
                nonlocal calls
                calls += 1
                if calls == 2:
                    raise OSError("disk full mid-save")
                return real_savez(*args, **kwargs)

            with mock.patch("embodied_navigation.localization_mapping.backend.map_store.np.savez", side_effect=_flaky_savez):
                with self.assertRaises(OSError):
                    store_b.save(target)
            self.assertEqual(sorted(MapStore.load(target).keyframes.keys()), [(0, 0), (0, 1)])
            self.assertEqual((target / "README.txt").read_text(encoding="utf-8"), "keep me")
            self.assertTrue((target / "extra_dir" / "notes.json").is_file())
            self.assertEqual([p.name for p in target.glob(".save_tmp.*")], [])

            # 2. Failure during publish replace leaves old map.json + old .npz untouched (zero ENOENT / mixed-read).
            orig_replace = Path.replace

            def _fail_on_map_json(self_p, dst_p):
                if self_p.name == "map.json":
                    raise OSError("publish map.json failed")
                return orig_replace(self_p, dst_p)

            with mock.patch.object(Path, "replace", _fail_on_map_json):
                with self.assertRaises(OSError):
                    store_b.save(target)
            loaded_after_pub_fail = MapStore.load(target)
            self.assertEqual(sorted(loaded_after_pub_fail.keyframes.keys()), [(0, 0), (0, 1)])
            np.testing.assert_array_equal(loaded_after_pub_fail.descriptors[(0, 0)], np.zeros((20, 60)))
            self.assertEqual([p.name for p in target.glob(".save_tmp.*")], [])

            # 3. Successful overwrite cleans up expired old .npz files while keeping non-map files.
            store_b.save(target)
            self.assertEqual(sorted(MapStore.load(target).keyframes.keys()), [(1, 0), (1, 1)])
            for expired in old_files:
                self.assertFalse((target / expired).exists())
            self.assertEqual((target / "README.txt").read_text(encoding="utf-8"), "keep me")
            self.assertTrue((target / "extra_dir" / "notes.json").is_file())
            self.assertEqual([p.name for p in target.glob(".save_tmp.*")], [])

            # 4. Corrupt, mismatched, missing-file, or symlinked existing map.json rejects overwrite cleanly.
            corrupt_dir = root / "corrupt_map"
            corrupt_dir.mkdir()
            (corrupt_dir / "README.txt").write_text("untouched", encoding="utf-8")
            for bad_content in (
                "{not json",
                json.dumps({"schema": "wrong_schema", "keyframes": []}),
                json.dumps({"schema": "embodied_navigation_map/v1", "keyframes": [{"key": [0, 0], "file": "README.txt"}]}),
                json.dumps({"schema": "embodied_navigation_map/v1", "keyframes": [{"key": [0, 0], "file": "kf_0_9.npz"}]}),
                json.dumps({"schema": "embodied_navigation_map/v1", "keyframes": [{"key": [0, 0], "file": "kf_0_0.backup.npz"}]}),
                json.dumps({"schema": "embodied_navigation_map/v1", "keyframes": [{"key": [0, 0]}]}),
            ):
                (corrupt_dir / "map.json").write_text(bad_content, encoding="utf-8")
                with self.assertRaises(ValueError):
                    store_b.save(corrupt_dir)
                self.assertEqual((corrupt_dir / "README.txt").read_text(encoding="utf-8"), "untouched")
                self.assertEqual(list(corrupt_dir.glob("kf_*.npz")), [])

            sym_dir = root / "symlink_map"
            sym_dir.mkdir()
            (sym_dir / "outside.json").write_text(
                json.dumps({"schema": "embodied_navigation_map/v1", "voxel_m": 0.2, "keyframes": []}),
                encoding="utf-8",
            )
            (sym_dir / "map.json").symlink_to(sym_dir / "outside.json")
            with self.assertRaises(ValueError):
                store_b.save(sym_dir)
            self.assertTrue((sym_dir / "map.json").is_symlink())

            # 5. Concurrent save() + load() under directory lock never sees ENOENT or mixed-generation data.
            concurrent_dir = root / "concurrent_map"
            store_a.save(concurrent_dir)
            errors: list[Exception] = []

            def _writer():
                try:
                    for i in range(6):
                        (store_a if i % 2 == 0 else store_b).save(concurrent_dir)
                except Exception as exc:
                    errors.append(exc)

            def _reader():
                try:
                    for _ in range(12):
                        loaded = MapStore.load(concurrent_dir)
                        keys = sorted(loaded.keyframes.keys())
                        if keys == [(0, 0), (0, 1)]:
                            np.testing.assert_array_equal(loaded.descriptors[(0, 0)], np.zeros((20, 60)))
                            np.testing.assert_array_equal(loaded.descriptors[(0, 1)], np.zeros((20, 60)))
                        elif keys == [(1, 0), (1, 1)]:
                            np.testing.assert_array_equal(loaded.descriptors[(1, 0)], np.ones((20, 60)))
                            np.testing.assert_array_equal(loaded.descriptors[(1, 1)], np.ones((20, 60)))
                        else:
                            raise AssertionError(f"mixed-generation map keys: {keys}")
                except Exception as exc:
                    errors.append(exc)

            t_w = threading.Thread(target=_writer)
            t_r = threading.Thread(target=_reader)
            t_w.start()
            t_r.start()
            t_w.join(timeout=10.0)
            t_r.join(timeout=10.0)
            self.assertFalse(t_w.is_alive())
            self.assertFalse(t_r.is_alive())
            self.assertEqual(errors, [])

    def test_planar_ba_degraded_without_cpp_accel_falls_back_to_periodic_gravity_pgo(self) -> None:
        world = F.make_world()
        frames = []
        for idx in range(12):
            # Raise body 0.35 m above the z=0 floor so detect_floor_plane observes ground in [-0.70, -0.15] m.
            T_scene_body = F.pose(z=0.35) @ F.loop_pose_at(1.2 * idx)
            T_odom_body = F.inverse(F.pose(z=0.35) @ F.loop_pose_at(0.0)) @ T_scene_body
            pts_lidar, _ = world.scan_body(T_scene_body, F.SEED + idx, F.T_BODY_LIDAR)
            frames.append((int((idx + 1) * 1_000_000_000), T_odom_body, pts_lidar))
        cfg = BackendConfig.from_json(INDOOR_PLANAR_BA_CONFIG)
        with (
            mock.patch.object(accel, "get_accel_lib", return_value=None),
            mock.patch.object(accel, "get_accel_status", return_value=(False, "missing g++")),
            tempfile.TemporaryDirectory(prefix="ba-no-cpp-") as td,
        ):
            backend = SlamBackend(cfg)
            pgo_calls = 0
            orig_opt = backend.graph.optimize

            def _counting_opt(*a, **kw):
                nonlocal pgo_calls
                pgo_calls += 1
                return orig_opt(*a, **kw)

            backend.graph.optimize = _counting_opt  # type: ignore[method-assign]
            for idx, (stamp_ns, T, pts) in enumerate(frames):
                ev = backend.ingest(Keyframe((0, idx), stamp_ns, T, F.T_BODY_LIDAR, pts))
                self.assertNotIn("error", ev)

            stats = backend.observability_stats()
            self.assertTrue(stats["planar_ba_degraded"])
            self.assertFalse(stats["planar_ba_cpp_available"])
            self.assertEqual(stats["cpp_accel_error"], "missing g++")
            self.assertEqual(stats["planar_ba_global_runs"], 0)
            self.assertEqual(stats["planar_ba_window_runs"], 0)
            self.assertGreaterEqual(pgo_calls, 1, "periodic gravity_optimize_every PGO fallback must not be suppressed")

            summary = backend.finalize()
            self.assertFalse(summary["ran"])
            self.assertFalse(summary["used_cpp"])
            self.assertFalse(summary["committed"])
            self.assertGreaterEqual(backend.observability_stats()["planar_ba_skipped_no_cpp"], 1)

            # Early return from refine_window_planar_ba with <= 2 nodes must not inflate skipped_no_cpp.
            small_be = SlamBackend(cfg)
            small_be.ingest(Keyframe((0, 0), frames[0][0], frames[0][1], F.T_BODY_LIDAR, frames[0][2]))
            small_be.ingest(Keyframe((0, 1), frames[1][0], frames[1][1], F.T_BODY_LIDAR, frames[1][2]))
            small_be.refine_window_planar_ba(window_size=30)
            self.assertEqual(small_be.observability_stats()["planar_ba_skipped_no_cpp"], 0)

            out_dir = Path(td) / "map"
            backend.save_map(out_dir)
            self.assertEqual(len(MapStore.load(out_dir).keyframes), 12)

    def test_accel_load_handles_cache_permission_error_and_symbol_bind_error_cleanly(self) -> None:
        with tempfile.TemporaryDirectory(prefix="accel-bad-so-") as td:
            so_dir = Path(td) / "embodied_navigation" / "slam_backend_accel"
            so_dir.mkdir(parents=True)
            fake_lib = types.SimpleNamespace()  # Missing cpp_voxel_downsample -> AttributeError on bind
            orig_loaded, orig_lib, orig_err = accel._LOADED, accel._LIB, accel._LOAD_ERROR
            try:
                # 1. PermissionError while probing cached .so must degrade cleanly.
                accel._LOADED = False
                accel._LIB = None
                accel._LOAD_ERROR = None
                orig_is_file = Path.is_file

                def _deny_so_stat(self_p):
                    if self_p.name.startswith("libslam_backend_accel_"):
                        raise PermissionError("cache chmod 000")
                    return orig_is_file(self_p)

                with (
                    mock.patch.object(accel, "_cache_dir", return_value=so_dir),
                    mock.patch.object(Path, "is_file", _deny_so_stat),
                ):
                    avail, err = accel.get_accel_status()
                self.assertFalse(avail)
                self.assertIsNotNone(err)
                self.assertIn("cache/source", err)
                self.assertTrue(accel._LOADED)

                # 2. Cold-cache PermissionError in _find_eigen_include() must degrade cleanly and allow BackendNode init.
                accel._LOADED = False
                accel._LIB = None
                accel._LOAD_ERROR = None
                with (
                    mock.patch.object(accel, "_cache_dir", return_value=so_dir / "empty_cache"),
                    mock.patch.object(accel, "_find_eigen_include", side_effect=PermissionError("eigen chmod 000")),
                ):
                    avail, err = accel.get_accel_status()
                    self.assertFalse(avail)
                    self.assertIsNotNone(err)
                    self.assertIn("toolchain/Eigen3", err)
                    events: list[str] = []
                    with mock.patch.dict(sys.modules, _make_ros_stubs(events)):
                        sys.modules.pop(NODE_MODULE, None)
                        node_mod = importlib.import_module(NODE_MODULE)
                        args = node_mod.parse_args(
                            [
                                "--spool",
                                str(td),
                                "--odometry-topic",
                                "/odom",
                                "--namespace",
                                "/backend",
                                "--config",
                                str(INDOOR_PLANAR_BA_CONFIG),
                            ]
                        )
                        node = node_mod.BackendNode(args, SlamBackend(BackendConfig.from_json(INDOOR_PLANAR_BA_CONFIG)))
                        self.assertFalse(node.backend.observability_stats()["planar_ba_cpp_available"])

                # 3. Symbol bind AttributeError on stale .so must degrade cleanly with _LOADED=True.
                accel._LOADED = False
                accel._LIB = None
                accel._LOAD_ERROR = None
                with (
                    mock.patch.object(accel, "_cache_dir", return_value=so_dir),
                    mock.patch.object(accel.ctypes, "CDLL", return_value=fake_lib),
                ):
                    digest = accel.hashlib.sha256(accel._CPP_SOURCE.read_bytes()).hexdigest()[:16]
                    arch = accel.re.sub(r"[^A-Za-z0-9_.-]", "_", accel.platform.machine() or "unknown")
                    (so_dir / f"libslam_backend_accel_{arch}_{digest}.so").write_bytes(b"stub")
                    avail, err = accel.get_accel_status()
                self.assertFalse(avail)
                self.assertIsNotNone(err)
                self.assertIn("failed to load/bind", err)
                self.assertIsNone(accel.get_accel_lib())
            finally:
                accel._LOADED = orig_loaded
                accel._LIB = orig_lib
                accel._LOAD_ERROR = orig_err


if __name__ == "__main__":
    unittest.main()
