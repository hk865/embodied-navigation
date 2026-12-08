"""Regression coverage for transmitted attachment coordinates and surface evidence."""
from __future__ import annotations

import math
from pathlib import Path
import tempfile
from types import SimpleNamespace
from unittest.mock import Mock, patch
import unittest

import numpy as np

from embodied_navigation.agent.runtime import PrefixStableContextManager, ToolCall
from embodied_navigation.agent.tools.embodied_tools.navigation import (
    handle_goto_pixel, handle_scan_surroundings, resolve_pixel_query,
)
from embodied_navigation.agent.tools.observation_views import (
    ObservationFrameStore, SURROUND_VIEW_SPECS, backproject_pixel_3d,
    measure_detection_foreground_depth_m, render_surround_images,
)
from embodied_navigation.planning.exploration.habitat_memory_runner import DepthOccupancyGrid


class TestFrameGeometry(unittest.TestCase):
    def test_transmitted_mosaic_history_and_mono_fallback(self):
        rng = np.random.RandomState(0)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            obs = {}
            for i, sp in enumerate(SURROUND_VIEW_SPECS):
                obs[sp.color_uuid] = rng.randint(0, 256, (160, 160, 3), dtype=np.uint8)
                obs[sp.depth_uuid] = np.full((160, 160), i+1, dtype=np.float32)
            del obs["color_left"]
            frames = ObservationFrameStore()
            common = dict(frames_dir=root, frame_store=frames, seq=1,
                          surround_mode="mosaic2x2", keyframe_id="kf_a")
            initial, = render_surround_images(obs=obs, robot_pose=((2, 3, 0), 0), **common)
            ctx = PrefixStableContextManager(system_prompt="test", initial_task_prompt="test",
                                              allowed_image_roots=[root], image_compress_max_bytes=8192)
            msg = ctx._build_user_multimodal_msg("observe", [initial])
            self.assertIn("pixels=240x240", str(msg["content"][0]))
            ctx.acknowledge_frame_delivery([msg], omitted=True)
            with self.assertRaisesRegex(ValueError, "unsent_frame"):
                frames.resolve(None, [180, 60], "auto", False)
            ctx.acknowledge_frame_delivery([msg])
            tool = SimpleNamespace(frame_store=frames, daemon=SimpleNamespace(occ_grid=DepthOccupancyGrid()),
                                   cam_hfov_deg=90)
            obs["depth_right"][:] = 9
            # An intervening action produces a new front-only frame. Its transmission
            # occurs after the tool batch, so the original remains the implicit source.
            after, = render_surround_images(obs={"color_sensor": obs["color_sensor"],
                                                 "depth_sensor": obs["depth_sensor"]},
                                            robot_pose=((10, 10, 0), math.pi), **common)
            def query(xy, **kwargs):
                return resolve_pixel_query(tool, ToolCall("q", "query_pixel_3d",
                                                         dict(pixel_xy=xy, **kwargs)))[:2]
            point, error = query([180, 60])
            self.assertIsNone(error)
            self.assertEqual(point["view"], "right")
            self.assertEqual(point["source_robot_xyz"], (2, 3, 0))
            self.assertAlmostEqual(point["world_xyz"][1], 1.0)
            self.assertEqual(point["planar_depth_m"], 2)
            self.assertFalse(query([5, 140])[1].payload["valid"])  # missing RGB tile
            moved = ctx._build_user_multimodal_msg("moved", [after])
            self.assertEqual(query([180, 60])[0]["frame_id"], point["frame_id"])
            ctx.acknowledge_frame_delivery([moved])
            shifted, _ = query([0.5, 0.5], normalized=True)
            self.assertEqual(shifted["view"], "front")
            self.assertEqual(shifted["source_robot_xyz"], (10, 10, 0))
            remembered, _ = query([180, 60], frame_id=point["frame_id"])
            self.assertEqual(remembered["world_xyz"], point["world_xyz"])
            frames.clear_history()
            self.assertFalse(query([180, 60], frame_id=point["frame_id"])[1].payload["valid"])

    def test_separate_images_and_sensor_extrinsics(self):
        with tempfile.TemporaryDirectory() as tmp:
            obs = {"color_sensor": np.zeros((32, 48, 3), np.uint8),
                   "color_right": np.zeros((20, 20, 3), np.uint8),
                   "depth_right": np.full((40, 40), 1.0)}
            frames = ObservationFrameStore()
            atts = render_surround_images(obs=obs, frames_dir=Path(tmp), seq=1,
                                         surround_mode="separate4", frame_store=frames,
                                         sensor_poses={"depth_right": ((2, 1, -3), (1, 0, 0, 0))},
                                         robot_pose=((2, 3, 0), 0))
            for att in atts:
                label, delivered = att.on_encoded(20, 20)
                self.assertIn(att.frame_id, label)
                delivered()
            hit, err, _ = resolve_pixel_query(
                SimpleNamespace(frame_store=frames, daemon=SimpleNamespace(occ_grid=DepthOccupancyGrid()),
                                cam_hfov_deg=90),
                ToolCall("q", "query_pixel_3d", dict(pixel_xy=[0.5, 0.5], normalized=True,
                                                      frame_id=atts[1].frame_id)))
            self.assertIsNone(err)
            np.testing.assert_allclose(hit["world_xyz"], [2, 4, 1])
            self.assertAlmostEqual(hit["bearing_deg"], 90)

    def test_supported_holes_edges_and_normal_gates(self):
        def hit(depth):
            return backproject_pixel_3d(depth, [16, 16], robot_xyz_mem=(0, 0, 0), robot_yaw_rad=0)
        depth = np.full((32, 32), np.nan)
        depth[16, 15] = 1
        self.assertIsNone(hit(depth))
        depth[:] = 2
        depth[16, 16] = np.nan
        result = hit(depth)
        self.assertEqual(result["depth_source"], "supported_hole")
        np.testing.assert_allclose(result["surface_normal_world"], [-1, 0, 0], atol=np.finfo(float).eps)
        depth[:, :16] = 4
        self.assertIsNone(hit(depth))
        depth[16, 16] = 1
        self.assertEqual(hit(depth)["planar_depth_m"], 1)
        self.assertIsNone(hit(depth)["surface_normal_world"])
        depth[:] = np.nan
        depth[16, :] = 2
        self.assertIsNone(hit(depth)["surface_normal_world"])  # rank-one structure
        # A true but oblique plane. A wide-angle camera would put neighbors
        # outside the component, so use a long focal length for this patch.
        u = np.arange(320)
        for slope, expected in ((0.5, True), (1.5, False)):
            plane = np.tile(2 / (1+slope*(u-160)/160), (32, 1))
            result = backproject_pixel_3d(plane, [160, 16], robot_xyz_mem=(0, 0, 0), robot_yaw_rad=0)
            self.assertEqual(result["surface_normal_world"] is not None, expected)

    def test_swept_clearance_unknown_obstacle_and_range_limit(self):
        grid = DepthOccupancyGrid(resolution_m=0.1)
        pose = (0.05, 0.05, 0.0)
        self.assertEqual(grid.swept_clearance(pose, 0)["state"], "unknown")
        cells = grid._grid_for(0)
        for x in range(15):
            for y in range(-3, 4):
                cells[x, y] = 0
        self.assertEqual(grid.swept_clearance(pose, 0, max_range_m=1)["verified_free_m"], 1)
        cells[5, 1] = 1  # a center ray misses this obstacle
        hit = grid.swept_clearance(pose, 0)
        self.assertEqual(hit["state"], "occupied")
        self.assertLess(hit["obstacle_m"], 0.6)
        del cells[2, 0]
        hit = grid.swept_clearance(pose, 0)
        self.assertEqual(hit["state"], "unknown")
        self.assertLess(hit["verified_free_m"], hit["obstacle_m"])

    def test_goto_uses_source_retreat_but_current_travel_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            frames = ObservationFrameStore()
            depth = np.full((32, 32), 9.0, dtype=np.float32)
            depth[16, 16] = 1
            att, = render_surround_images(
                obs={"color_sensor": np.zeros((32, 32, 3), np.uint8), "depth_sensor": depth},
                frames_dir=Path(tmp), seq=1, frame_store=frames, robot_pose=((0, 0, 0), 0))
            att.on_encoded(32, 32)[1]()
            daemon = SimpleNamespace(occ_grid=DepthOccupancyGrid(),
                                     agent_pose=lambda: ((10, 0, 0), math.pi, None),
                                     is_within_observed_map=lambda *a, **kw: False)
            ctx = SimpleNamespace(frame_store=frames, daemon=daemon, cam_hfov_deg=90,
                                  active_target_getter=lambda: "chair", approach_norm="standard")
            result = handle_goto_pixel(ctx, ToolCall("q", "goto_pixel", dict(pixel_xy=[16, 16])))
            hit = result.payload["pixel_query"]
            self.assertEqual(hit["current_horizontal_dist_m"], 9)
            self.assertEqual(hit["standoff_direction_source"], "source_observer")
            self.assertTrue(hit["waypoint_truncated"])
            self.assertAlmostEqual(result.payload["goal_xyz"][0], 4.5)
            daemon.agent_pose = lambda: ((3, 0, 0), math.pi, None)
            result = handle_goto_pixel(ctx, ToolCall("q", "goto_pixel", dict(pixel_xy=[16, 16])))
            self.assertAlmostEqual(result.payload["goal_xyz"][0], 0.4)

    def test_scan_respects_primitive_angle_and_remaining_budget(self):
        ctx = Mock()
        ctx.active_target_getter.return_value = "chair"
        ctx.turn_step_val = 35
        ctx.daemon.current_detections = []
        ctx.daemon.ingest_sensor_frame.return_value = dict(robot_mem=[0]*3, yaw_deg=70, zone_id="z",
                                                           keyframe_id="k", zone_changed=False)
        ctx.step_primitives_fn.return_value = {"primitives": 2}
        with patch("embodied_navigation.agent.tools.embodied_tools.navigation.build_compact_map_digest",
                   return_value={}):
            result = handle_scan_surroundings(ctx, ToolCall("q", "scan_surroundings",
                                                            {"angle_deg": 230, "direction": "right"}))
        ctx.step_primitives_fn.assert_called_once_with("turn_right", 3)
        self.assertEqual(result.payload["executed_angle_deg"], 70)

    def test_axial_depth_fallback(self):
        det = SimpleNamespace(planar_depth_m=1.0, bearing_deg=45)
        self.assertAlmostEqual(measure_detection_foreground_depth_m(None, det), math.sqrt(2), places=3)
        del det.bearing_deg
        self.assertIsNone(measure_detection_foreground_depth_m(None, det))
