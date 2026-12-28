"""用实际启动配置验证前端参数冻结与复播的可比性。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import yaml

from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.project import project_root
from embodied_navigation.simulation.street.native import freeze_imu


class EstimatorFreezeTests(unittest.TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        (self.root / "config").mkdir()
        configs = project_root() / "configs/simulation"
        self.profile = configs / "street/estimate_bias.json"
        self.base = configs / "dynanav/fastlivo_livo.yaml"

    def test_only_selected_parameters_change_and_baseline_is_preserved(self):
        initial = sha256_file(self.base)
        for profile in (self.profile, None):
            for levels in (None, 1, 2, 3, 4):
                with self.subTest(profile=profile, levels=levels):
                    path, record = freeze_imu(self.root, profile, visual_levels=levels)
                    target = yaml.safe_load(self.base.read_text())
                    params = target["/**"]["ros__parameters"]
                    self.assertEqual(params["vio"]["patch_pyrimid_level"], 4)
                    if profile:
                        params["imu"]["ba_bg_est_en"] = True
                    if levels:
                        params["vio"]["patch_pyrimid_level"] = levels
                        self.assertEqual(record["visual_changes"], {"patch_pyrimid_level": levels})
                    else:
                        self.assertNotIn("visual_changes", record)
                    self.assertEqual(record["changes"], {"ba_bg_est_en": True} if profile else {})
                    self.assertEqual(yaml.safe_load(path.read_text()), target)
                    self.assertEqual(record["original_sha256"], initial)
                    self.assertEqual(sha256_file(path), record["frozen_sha256"])
        self.assertEqual(sha256_file(self.base), initial)

    def test_imu_file_cannot_override_visual_options_or_subscriptions(self):
        for text in ('{"patch_pyrimid_level":1}', '{}', '{"vio":{"img_en":false}}', '{"img_topic":"other"}'):
            profile = self.root / "request.json"
            profile.write_text(text)
            with self.subTest(text=text), self.assertRaises(ValueError):
                freeze_imu(self.root, profile, visual_levels=1)
        self.assertFalse((self.root / "config/estimator.yaml").exists())

    def test_external_layer_count_must_be_exact_and_in_range(self):
        for levels in (0, -1, True, 1., "1", 5):
            with self.subTest(levels=levels), self.assertRaises(ValueError):
                freeze_imu(self.root, None, visual_levels=levels)

    def test_visual_normal_only_affects_its_own_key(self):
        original = yaml.safe_load(self.base.read_text())
        self.assertIs(original["/**"]["ros__parameters"]["vio"]["normal_en"], True)
        for profile in (self.profile, None):
            for levels in (None, 2):
                reference, _ = freeze_imu(self.root, profile, visual_levels=levels)
                other = reference.read_bytes()
                for value in ("off", "on"):
                    path, record = freeze_imu(self.root, profile, visual_levels=levels, visual_normals=value)
                    expected = other if value == "on" else other.replace(b"normal_en: true", b"normal_en: false")
                    self.assertEqual(path.read_bytes(), expected)
                    self.assertIs(record["visual_changes"]["normal_en"], value == "on")
                    if levels is not None:
                        self.assertEqual(record["visual_changes"]["patch_pyrimid_level"], levels)
                    self.assertEqual(record["frozen_sha256"], sha256_file(path))
        for invalid in (False, True, 1, "yes", "false"):
            with self.assertRaisesRegex(ValueError, "法向"):
                freeze_imu(self.root, self.profile, visual_normals=invalid)
