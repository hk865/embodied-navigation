"""街区原生采集必须由本轮启动器发起，封存目录不可续写。"""

from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.simulation.dynanav.capture_go2_rgbd import CaptureConfig, run_capture
from embodied_navigation.simulation.street.living.launch import claim_session
from embodied_navigation.simulation.street.native import freeze_imu
from embodied_navigation.simulation.street.rtx_audit import POST_VIO
from embodied_navigation.project import project_root


class SessionTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = root = Path(tmp.name).resolve()
        self.private = root / "private"
        self.private.mkdir()
        atomic_write_json(self.private / "plan.json", {})
        stage = root / "district.usda"
        stage.write_text("#usda 1.0\n")
        self.output = root / "native/capture"
        self.output.mkdir(parents=True)
        self.manifest = dict(status="starting", director="private/plan.json", pose_source="livo_post_vio",
                             scene_sha256=sha256_file(stage))
        atomic_write_json(root / "manifest.json", self.manifest)
        self.profile = dict(point_cloud_source="rtx_lidar", rtx_camera_depth=True,
                            interactive_mailbox=str(self.output / "interactive"),
                            slam_pose_source="livo_post_vio", odometry_topic=POST_VIO)
        self.config = CaptureConfig(self.output, str(stage), self.profile, False, True, True, True)

    def test_one_writer_only_even_before_creation_of_facts(self):
        claim_session(self.config)
        with self.assertRaises(FileExistsError):
            claim_session(self.config)

    def test_estimator_profile_only_enables_online_bias_estimation(self):
        import yaml

        (self.root / "config").mkdir()
        configs = project_root() / "configs/simulation"
        target, receipt = freeze_imu(self.root, configs / "street/estimate_bias.json")
        origin = configs / "dynanav/fastlivo_livo.yaml"
        expected = yaml.safe_load(origin.read_text())
        expected["/**"]["ros__parameters"]["imu"]["ba_bg_est_en"] = True
        self.assertEqual(yaml.safe_load(target.read_text()), expected)
        self.assertEqual(receipt["changes"], {"ba_bg_est_en": True})
        self.assertEqual(receipt["original_sha256"], sha256_file(origin))
        self.assertEqual(receipt["frozen_sha256"], sha256_file(target))

    def test_incomplete_legacy_private_files_are_protected(self):
        (self.private / "events.jsonl").touch()
        with self.assertRaises(FileExistsError):
            claim_session(self.config)

    def test_archived_stage_cannot_be_reused_by_another_launcher(self):
        for config in (replace(self.config, output=self.root / "other"), self.config):
            if config is self.config:
                atomic_write_json(self.root / "manifest.json", dict(self.manifest, status="recorded"))
            with self.assertRaises(ValueError):
                run_capture(config)
            self.assertFalse((self.output / "result.json").exists())
            self.assertFalse((self.private / "session.lock").exists())

    def test_no_truth_capture_or_foreign_mailbox(self):
        for change in (dict(slam_pose_source="simulation_truth"), dict(point_cloud_source="rgbd"),
                       dict(odometry_topic="/dynanav/truth/odometry"), dict(rtx_camera_depth=False),
                       dict(interactive_mailbox=str(self.root / "interactive"))):
            with self.subTest(change=change), self.assertRaises(ValueError):
                claim_session(replace(self.config, experiment=dict(self.profile, **change)))
        with self.assertRaises(ValueError):
            claim_session(replace(self.config, gt_diagnostic=True))
        self.assertFalse((self.private / "session.lock").exists())

    def test_backend_needs_both_frozen_source_and_measured_topic(self):
        profile = dict(self.profile, slam_pose_source="backend_corrected",
                       odometry_topic="/dynanav/backend/corrected_odometry")
        config = replace(self.config, experiment=profile)
        with self.assertRaises(ValueError):
            claim_session(config)
        atomic_write_json(self.root / "manifest.json", dict(self.manifest, pose_source="backend_corrected"))
        claim_session(config)
