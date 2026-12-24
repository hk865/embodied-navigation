"""动画行人配置解析、运动学轨迹及退役参数保护单元测试（纯 CPU）。"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from embodied_navigation.simulation.dynanav.capture.animated_pedestrians import (
    AnimatedPedestrianSpec,
    parse_dynamic_pedestrians,
)
from embodied_navigation.simulation.dynanav.capture_go2_rgbd import parse_config


class AnimatedPedestriansTests(unittest.TestCase):
    """验证配置校验、三种路径模式运动学及旧开关拒绝守卫。"""

    def test_parse_valid_and_empty_configs(self) -> None:
        self.assertEqual(parse_dynamic_pedestrians(None), ())
        self.assertEqual(parse_dynamic_pedestrians([]), ())
        raw = [
            {
                "name": "ped_a",
                "start": [-11.0, -9.0, -3.3],
                "end": [-11.0, -6.0, -3.3],
                "speed_mps": 0.65,
                "mode": "sine",
                "shirt_color_rgb": [0.8, 0.1, 0.1],
            },
            {
                "name": "ped_b",
                "start": [0.0, 0.0, 0.0],
                "end": [4.0, 0.0, 0.0],
                "mode": "one_way",
            },
        ]
        specs = parse_dynamic_pedestrians(raw)
        self.assertEqual(len(specs), 2)
        self.assertAlmostEqual(specs[0].length, 3.0)
        self.assertEqual(specs[1].shirt_color_rgb, None)

    def test_parse_rejects_invalid_specs(self) -> None:
        with self.assertRaises(ValueError):
            parse_dynamic_pedestrians({"name": "not_list"})
        with self.assertRaises(ValueError):
            parse_dynamic_pedestrians([
                {"name": "dup", "start": [0, 0, 0], "end": [1, 0, 0]},
                {"name": "dup", "start": [0, 1, 0], "end": [1, 1, 0]},
            ])
        with self.assertRaises(ValueError):
            AnimatedPedestrianSpec("non_horiz", (0, 0, 0), (1, 0, 0.5))
        with self.assertRaises(ValueError):
            AnimatedPedestrianSpec("zero_len", (1, 1, 0), (1, 1, 0))
        with self.assertRaises(ValueError):
            AnimatedPedestrianSpec("bad_mode", (0, 0, 0), (2, 0, 0), mode="teleport")
        with self.assertRaises(ValueError):
            AnimatedPedestrianSpec("bad_name!", (0, 0, 0), (2, 0, 0))
        with self.assertRaises(ValueError):
            AnimatedPedestrianSpec("bad_rgb", (0, 0, 0), (2, 0, 0), shirt_color_rgb=(1.2, 0.0, 0.0))

    def test_pose_modes_and_heading_reversal(self) -> None:
        sine_spec = AnimatedPedestrianSpec("s", (0.0, 0.0, 0.0), (4.0, 0.0, 0.0), speed_mps=1.0, mode="sine")
        p0, h0, _ = sine_spec.pose(0.0)
        p_mid, h_mid, _ = sine_spec.pose(math.pi * 2.0)
        p_back, h_back, _ = sine_spec.pose(math.pi * 3.0)
        self.assertAlmostEqual(p0[0], 0.0, places=5)
        self.assertAlmostEqual(h0, 0.0, places=5)
        self.assertAlmostEqual(p_mid[0], 4.0, places=5)
        self.assertAlmostEqual(h_back, math.pi, places=5)
        self.assertAlmostEqual(p_back[0], 2.0, places=5)

        lin_spec = AnimatedPedestrianSpec("l", (0.0, 0.0, 0.0), (2.0, 0.0, 0.0), speed_mps=1.0, mode="linear")
        self.assertAlmostEqual(lin_spec.pose(1.0)[0][0], 1.0, places=5)
        self.assertAlmostEqual(lin_spec.pose(1.0)[1], 0.0, places=5)
        self.assertAlmostEqual(lin_spec.pose(3.0)[0][0], 1.0, places=5)
        self.assertAlmostEqual(lin_spec.pose(3.0)[1], math.pi, places=5)

        ow_spec = AnimatedPedestrianSpec("o", (0.0, 0.0, 0.0), (2.0, 0.0, 0.0), speed_mps=1.0, mode="one_way")
        end_pos, end_h, end_walk = ow_spec.pose(10.0)
        self.assertEqual(end_pos, (2.0, 0.0, 0.0))
        self.assertAlmostEqual(end_h, 0.0, places=5)
        self.assertAlmostEqual(end_walk, 2.0, places=5)

    def test_retired_flags_rejected_and_new_key_accepted(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "out"
            exp_file = Path(tmp) / "exp.json"
            for retired_key in ("pedestrian", "dynamic_hold"):
                exp_file.write_text(json.dumps({retired_key: True}), encoding="utf-8")
                with mock.patch.dict(os.environ, {"DYNANAV_EXPERIMENT": str(exp_file)}):
                    with self.assertRaises(ValueError):
                        parse_config(["capture_go2_rgbd", str(out), "scene.usd"])

            cfg_path = (
                Path(__file__).resolve().parents[2]
                / "configs/simulation/dynanav/twofloor_animated_pedestrians.json"
            )
            with mock.patch.dict(os.environ, {"DYNANAV_EXPERIMENT": str(cfg_path)}):
                cfg = parse_config(["capture_go2_rgbd", str(out), "scene.usd"])
            self.assertEqual(len(cfg.experiment["dynamic_pedestrians"]), 3)


if __name__ == "__main__":
    unittest.main()
