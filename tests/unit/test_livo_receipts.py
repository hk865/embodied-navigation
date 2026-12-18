"""拒绝混核、截短、预算或开关不符的实验收据。"""
import unittest

from embodied_navigation.localization_mapping.livo_research.receipts import validate_settings


class TestMatrixSettings(unittest.TestCase):
    def setUp(self):
        self.config = dict(seconds=0., record=True, mcap="bag", support=True, dynamic=1,
                           visual=2, fraction=.65, uncertain=.25, map_stride=1)
        self.row = dict(complete=True, arm="11W", cpu=[0, 1, 2, 3], data="bag", config=self.config)

    def test_fixed_main_and_overlay(self):
        validate_settings(self.row, "11W", "P")
        self.config["maintenance_image"] = False
        validate_settings(self.row, "11W", "P", {"maintenance_image": False})
        with self.assertRaisesRegex(ValueError, "overlay"):
            validate_settings(self.row, "11W", "P", {"maintenance_image": True})

    def test_reject_other_cores_and_partial(self):
        for key, bad in (("cpu", [3, 8]), ("cpu", []), ("cpu", [10]), ("complete", False),
                         ("arm", "10W"), ("data", "other")):
            with self.subTest(key=key, value=bad), self.assertRaises(ValueError):
                validate_settings(dict(self.row, **{key: bad}), "11W", "P")

    def test_reject_distinct_evidence(self):
        for key, bad in (("record", False), ("seconds", 8), ("map_stride", 2), ("dynamic", 0),
                         ("support", False), ("visual", 0), ("fraction", .5), ("uncertain", .6)):
            row = dict(self.row, config=dict(self.config, **{key: bad}))
            with self.subTest(key=key), self.assertRaises(ValueError):
                validate_settings(row, "11W", "P")
