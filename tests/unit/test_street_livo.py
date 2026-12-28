"""验证回放只信源消息时刻与前端证据。覆盖掉帧、错误配对、阶段错置和环境继承。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET

from embodied_navigation.project import project_root
from embodied_navigation.simulation.street.livo_replay import (
    INPUTS, OUTPUTS, _freeze_input, _playback_environments,
)
from embodied_navigation.simulation.street.livo_review import paired_observations, pose_status, sync_samples
from embodied_navigation.simulation.street.recording import exact_groups
from embodied_navigation.simulation.street.rtx_audit import (
    CLOCK, IMU, LIO_CLOUD, LIO_ODOMETRY, POST_STATUS, POST_VIO, RGB, SCAN,
)


class LivoReplayTests(unittest.TestCase):
    def test_source_order_and_initialization_only(self):
        images = [(t, f"图像{t}") for t in (10, 20, 30, 40)]
        group = [(30, "甲"), (40, "乙")]
        ticks = [20, 30, 40]
        self.assertEqual(list(paired_observations(images, group, ticks, 2)),
                         [(30, "图像30", "甲"), (40, "图像40", "乙")])
        for seq, est, count in [(images, group[1:], 2), (images, group[:1], 2), (images, group, 0),
                                (images, group + [(50, "丙")], 2), (images, [(31, "甲"), (40, "乙")], 2),
                                (images[1:], group, 2), (images[:2] + images[3:], group, 2),
                                (images[:-1], group, 2), (images, group[::-1], 2)]:
            with self.assertRaises(ValueError):
                list(paired_observations(seq, est, ticks, count))

    def test_missing_status_and_false_are_distinct(self):
        state = dict(state_stage="post_vio", pose_source="livo_post_vio", image_stamp_ns=4_099_999_999,
                     visual_update_applied=False)

        def parse(changes):
            return pose_status(SimpleNamespace(data=json.dumps({**state, **changes})))

        self.assertIs(parse({})["visual_update_applied"], False)
        for patch_value in (dict(visual_update_applied=None), dict(visual_update_applied=1),
                            dict(pose_source="truth"), dict(state_stage="lio"), dict(image_stamp_ns=4.1)):
            with self.assertRaises(ValueError):
                parse(patch_value)

    def test_status_cannot_arrive_twice_or_be_absent(self):
        self.assertEqual(INPUTS, [CLOCK, IMU, RGB, SCAN])
        self.assertEqual(OUTPUTS, [LIO_CLOUD, LIO_ODOMETRY, POST_VIO, POST_STATUS])
        rows = [(key, t, 1000 + t) for t in (19, 29) for key in OUTPUTS]
        self.assertEqual([t for t, _ in exact_groups(rows, OUTPUTS, lambda k, m: m)], [19, 29])
        for seq in (rows[:-1], rows[:3] + rows[4:], rows + rows[-1:], rows + [("/truth", 39, 1040)]):
            with self.assertRaises(ValueError):
                list(exact_groups(seq, OUTPUTS, lambda k, m: m))

    def test_frontend_sync_trace_does_not_round_to_nearest_camera_tick(self):
        with TemporaryDirectory() as temp:
            log = Path(temp) / "runner.log"
            log.write_text("上游诊断\n[DEMO_SYNC] camera=4.099999999 lidar_newest=4.1 imu_count=21 complete=1\n"
                           "[DEMO_SYNC] camera=4.200000000 lidar_newest=4.3 imu_count=19 complete=0\n")
            self.assertEqual(sync_samples(log), [(4099999999, 21, 1), (4200000000, 19, 0)])

    def test_calibration_only_and_independent_installation_check(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            native, config = root / "native", root / "frozen"
            for path in (config, native / "configuration", native / "observer", native / "capture"):
                path.mkdir(parents=True)
            for name in ("fastlivo_livo.yaml", "fastlivo_rtx_os1_32.yaml", "camera_rgbd.yaml"):
                (native / "configuration" / name).write_text("{}")
            fields = dict(camera_intrinsics=[1, 1, 2, 2], camera_translation_in_base=[1, 0, 0],
                          camera_optical_R_from_IMU=[[1, 0, 0], [0, 1, 0], [0, 0, 1]],
                          camera_optical_translation_from_IMU=[-1, 0, 0], imu_translation_in_base=[0, 0, 0])
            hashes = dict(core_sha256="甲", runner_sha256="乙", parameter_sha256="丙", camera_config_sha256="丁")
            (native / "observer/launch.json").write_text(json.dumps(
                dict(hashes, camera_calibration=dict(selected_fields=dict(fields, truth=1)))))
            result = native / "capture/result.json"
            result.write_text(json.dumps(dict(sensor_installation=dict(fields, truth=1), truth=1)))
            self.assertEqual(_freeze_input(root, config), hashes)
            self.assertEqual(json.loads((config / "camera.json").read_text()), {"sensor_installation": fields})
            fields["imu_translation_in_base"] = [0.4, 0, 0]
            result.write_text(json.dumps(dict(sensor_installation=fields)))
            with self.assertRaises(ValueError):
                _freeze_input(root, config)

    def test_replay_matches_frozen_compute_budget_without_limiting_recorder(self):
        names = ("OMP_THREAD_LIMIT", "OMP_NUM_THREADS", "OPENCV_FOR_THREADS_NUM")
        with TemporaryDirectory() as temp, patch.dict("os.environ", dict.fromkeys(names, "4")):
            root = Path(temp)
            original, _ = _playback_environments(root, 93, root)
            estimator, tools = _playback_environments(root, 93, root, 1)
            for name in names:
                self.assertEqual(original[name], "4")
                self.assertEqual(tools[name], "4")
                self.assertEqual(estimator[name], "1")
            for invalid in (0, False, "1"):
                with self.assertRaises(ValueError):
                    _playback_environments(root, 93, root, invalid)

    def test_playback_keeps_message_package_and_limits_discovery(self):
        with TemporaryDirectory() as temp, patch.dict("os.environ", {"AMENT_PREFIX_PATH": "prior"}):
            root = Path(temp)
            estimator, tools = _playback_environments(root, 93, root)
            self.assertEqual(tools["AMENT_PREFIX_PATH"].split(":"), [str(root / "install/ros"), "prior"])
            self.assertEqual(estimator["AMENT_PREFIX_PATH"], "prior")
            for env in (estimator, tools):
                self.assertEqual(env["ROS_AUTOMATIC_DISCOVERY_RANGE"], "SYSTEM_DEFAULT")
                self.assertEqual(env["FASTRTPS_DEFAULT_PROFILES_FILE"], str(root / "config/replay_local.xml"))
            tree = ET.parse(project_root() / "configs/simulation/street/replay_local.xml")
            self.assertEqual(tree.findtext(".//{*}useBuiltinTransports"), "false")
            self.assertEqual([node.text for node in tree.findall(".//{*}interfaceWhiteList/{*}address")],
                             ["127.0.0.1"])
            self.assertEqual([node.text for node in tree.findall(".//{*}initialPeersList//{*}address")],
                             ["127.0.0.1"])
            transports = {node.findtext("{*}type"): node for node in tree.findall(".//{*}transport_descriptor")}
            self.assertEqual(set(transports), {"UDPv4", "SHM"})
            self.assertEqual(int(transports["SHM"].findtext("{*}segment_size")), 32 * 1024**2)
            self.assertEqual({n.text for n in tree.findall(".//{*}userTransports/{*}transport_id")},
                             {node.findtext("{*}transport_id") for node in transports.values()})
