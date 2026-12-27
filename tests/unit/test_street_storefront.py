"""检验商铺动作的离线几何和时钟。用反例覆盖遮挡、异步与无事发生。"""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.simulation.street.body_collision import surface_hull, verify_motion
from embodied_navigation.simulation.street.native import add_cast
from embodied_navigation.simulation.street.storefront_review import events, observed_surface


class StorefrontTests(unittest.TestCase):
    def test_parent_layer_offset_is_in_native_clock_units(self):
        with tempfile.TemporaryDirectory() as target:
            root = Path(target)
            runs = root / "runs/street-game-simulation"
            take, out = runs / "take", runs / "out"
            private = take / "private"
            private.mkdir(parents=True)
            out.mkdir()
            street = runs / "street.usda"
            cast, sign = private / "cast.usdc", private / "fascia.png"
            for asset in (street, cast, sign):
                asset.write_bytes(asset.name.encode("ascii"))
            summary = dict(cast_sha256=sha256_file(cast), sign=dict(sha256=sha256_file(sign)))
            manifest = dict(status="rendered", kit_exit=0, fps=30, episode="parcel",
                            scene=str(street.relative_to(root)), scene_sha256=sha256_file(street))
            (take / "manifest.json").write_text(json.dumps(manifest))
            proof = private / "summary.json"
            proof.write_text(json.dumps(summary))
            with self.assertRaises(ValueError):
                add_cast(root, out, street, take, 45)
            summary["collision_body"] = "parent_xform"
            proof.write_text(json.dumps(summary))
            layer, rec = add_cast(root, out, street, take, 45)
            text = layer.read_text()
            self.assertIn("timeCodesPerSecond = 200", text)
            self.assertIn(f"offset = {rec['requested_offset_s'] * 200}", text)
            self.assertIn('animationClock = "physics"', text)
            self.assertIn('scoringBodies = ["/Parcel"', text)
            self.assertNotIn("Visitor", text)
            self.assertNotIn("events.jsonl", text)
            self.assertIsNone(rec["motion_verified"])
            # 曲线预排不能提前移动碰撞体、包裹或街区，也不得悄悄改变原始动作长度。
            queued = runs / "queued"
            queued.mkdir()
            with patch("embodied_navigation.simulation.street.native_skin.build_surface",
                       return_value={"cast_sha256": summary["cast_sha256"]}) as prep:
                layer, rec = add_cast(root, queued, street, take, 45, kit=root)
            prep.assert_called_once_with(root, cast, queued / "private", mode="schedule")
            text = layer.read_text()
            self.assertIn("@private/motion.usdc@ (offset = 1982)", text)
            self.assertIn("cast.usdc@ (offset = 2000)", text)
            self.assertIn("street.usda@\n", text)
            self.assertEqual(rec["geometry"]["skin_queue_period_s"], 0.09)
            self.assertNotIn("scale =", text)
            cast.write_bytes(b"changed")
            with self.assertRaises(ValueError):
                add_cast(root, out, street, take, 45)

    def test_static_or_missing_colliders_do_not_prove_motion(self):
        row = dict(first_hit=True, last_hit=True, last_at_initial_site=False,
                   initial_site_left=2, min_z_m=0.79, max_z_m=1.5)
        moving = {"Porter": row.copy(), "Parcel": row.copy()}
        self.assertTrue(verify_motion("parcel", moving, 0.3))
        self.assertFalse(verify_motion("keep", moving, 0.3))
        moving["Parcel"].update(last_at_initial_site=True, initial_site_left=0)
        self.assertFalse(verify_motion("parcel", moving, 0.3))
        self.assertTrue(verify_motion("keep", moving, 0.3))
        del moving["Porter"]
        self.assertFalse(verify_motion("keep", moving, 0.3))
        humans = {name: row.copy() for name in ("Walker", "Staff", "Visitor")}
        humans["Visitor"].update(max_z_m=2.0)
        self.assertTrue(verify_motion("fall", humans, 0.34))
        humans["Visitor"].update(min_z_m=1.9)
        self.assertFalse(verify_motion("fall", humans, 0.34))

    def test_deformed_depth_is_occlusion_sensitive(self):
        cam = PinholeCamera(10, 10, 4, 4)
        depth = np.full((9, 9), 2.0)
        p = np.array([[0, 0, -2], [0, 0, -2], [0.2, 0, -2], [0, 0, 2], [3, 0, -2]], dtype=float)
        self.assertEqual(observed_surface(p, np.eye(4), cam, depth), 2)
        depth[4, 4] = 1
        self.assertEqual(observed_surface(p, np.eye(4), cam, depth), 1)
        depth[4, 5] = np.inf
        self.assertEqual(observed_surface(p, np.eye(4), cam, depth), 0)

    def test_fall_not_backdated_to_first_animation_frame(self):
        time = np.arange(5) * 100000000
        head = np.array([[2, -5, z] for z in (1.9, 1.5, 0.62, 0.65, 1.9)])
        hip = np.array([[2, -5, z] for z in (1.2, 1.1, 0.43, 0.43, 1.2)])
        tracks = {"Visitor": hip, "head": head}
        fall, recovery = events(time, {"visitor": [2, -5, 0.34, -101]}, tracks, [40, 49, 24, 25, 0])
        self.assertEqual(fall["xyz_m"], [2, -5, 0.43])
        self.assertEqual(fall["physical_effect_s"], 0.2)
        self.assertEqual(fall["first_visible_s"], 0.3)
        self.assertIsNone(fall["first_reported_s"])
        self.assertIsNone(recovery["first_visible_s"])
        self.assertEqual(recovery["sim_time_s"], 0.4)

    def test_kept_case_and_no_visibility_before_departure(self):
        time = np.arange(4) * 100000000
        bag = np.array([[0, 0, 1], [0, 0, 1.1], [0.8, 0, 1.1], [1.2, 0, 1.2]])
        self.assertFalse(events(time, {}, {"Parcel": np.ones_like(bag)}, [50] * 4))
        lift, leave = events(time, {}, {"Parcel": bag}, [100, 0, 30, 12])
        self.assertIsNone(lift["first_visible_s"])
        self.assertEqual(leave["first_visible_s"], 0.2)
        self.assertEqual(leave["anchor"], "parcel_center")

    def test_sampled_convex_surface_normals_face_out(self):
        cloud = np.random.default_rng(4).normal(size=(1000, 3))
        cloud /= np.linalg.norm(cloud, axis=1, keepdims=True)
        vertices, faces, planes = surface_hull(cloud)
        a, b, c = vertices[faces].transpose(1, 0, 2)
        self.assertLessEqual(len(vertices), 32)
        self.assertLessEqual(len(faces), 60)
        self.assertTrue(np.all(np.sum(np.cross(b-a, c-a) * planes[:, :3], axis=1) > 0))
        self.assertTrue(np.all(planes[:, 3] < 0))
        self.assertAlmostEqual(vertices[:, 2].max(), cloud[:, 2].max())
