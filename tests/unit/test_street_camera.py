"""验证原生 RTX 扫描与独立光学深度在渲染、缓存和对账边界的隔离。"""

from collections import deque
from hashlib import sha256
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.simulation.dynanav.capture.frames import FrameStream
from embodied_navigation.simulation.dynanav.capture.sensors import RgbdRender
from embodied_navigation.simulation.street.rtx_audit import DEPTH, payload_problem


class StorefrontCameraTests(unittest.TestCase):
    def setUp(self):
        self.stream = RgbdRender(None, None, None, object(), None, rtx_cache=deque())
        self.pixels = np.full((512, 512, 4), 57, dtype=np.uint8)
        self.depth = np.full((512, 512), 3.125, dtype=np.float32)

    def bind(self, depth):
        self.stream._accept_native_render_frame(
            bound_data=dict(rgb_ann=self.pixels, depth_ann=depth, camera_params_ann={"lens": 24}),
            source_s=0.3, reference_time=(3, 10), acquisition_physics_s=0.315,
        )

    def test_depth_kept_with_original_render_even_after_buffer_reuse(self):
        self.bind(self.depth)
        self.depth[:] = 0
        self.pixels[:] = 0
        self.bind(self.depth)
        frame = self.stream.take_rtx_frame()
        self.assertFalse(self.stream.rtx_cache)
        self.assertEqual(frame["rgb"].shape, (512, 512, 3))
        self.assertEqual(frame["rgb"].min(), 57)
        self.assertEqual(frame["depth"].min(), 3.125)
        self.assertEqual(frame["time_s"], 0.3)

    def test_absent_or_incompatible_depth_never_uses_a_later_frame(self):
        for depth in (None, self.depth[:, :-1], self.depth.astype(np.uint16)):
            with self.subTest(), self.assertRaises(ValueError):
                self.bind(depth)
            self.assertFalse(self.stream.rtx_cache)

    def test_depth_neither_duplicates_calibration_nor_replaces_scan(self):
        calls = []
        rows = []
        pipeline = FrameStream.__new__(FrameStream)
        pipeline.publish_rtx_pending = lambda t: calls.append(("scan", t))
        pipeline._write_interactive_still = lambda *_: None
        pipeline.receipts = SimpleNamespace(result={}, journal=lambda *_: None)
        pipeline.video = SimpleNamespace(write=lambda *_: 1)
        pipeline.ros = SimpleNamespace(
            publish_rgb=lambda t, x: calls.append(("rgb", t)),
            publish_depth_and_info=lambda t, z, include_info: calls.append(("depth", t, include_info)))
        pipeline.gt_diagnostic = False
        pipeline.target_speed = 0
        pipeline.experiment = {}
        pipeline._process_rtx_frame(0.3, 0.315, self.pixels[:, :, :3], SimpleNamespace(get_data=lambda: self.pixels),
                                    rows, camera_depth=self.depth)
        self.assertEqual(calls, [("scan", 0.315), ("rgb", 0.3), ("depth", 0.3, False)])
        self.assertFalse(rows[0]["depth_backprojection_enabled"])
        self.assertEqual(rows[0]["depth_sha256"], sha256(self.depth.tobytes()).hexdigest())
        self.assertEqual(rows[0]["rgb_sha256"], sha256(self.pixels[:, :, :3].tobytes()).hexdigest())

    def test_all_misses_are_not_a_valid_recording(self):
        msg = SimpleNamespace(header=SimpleNamespace(frame_id="go2_camera_optical"), encoding="32FC1",
                              is_bigendian=False, height=512, width=512, step=2048, data=self.depth.tobytes())
        self.assertIsNone(payload_problem(DEPTH, msg))
        msg.data = np.full_like(self.depth, np.inf).tobytes()
        self.assertEqual(payload_problem(DEPTH, msg), "empty_depth")
        msg.step += 4
        self.assertEqual(payload_problem(DEPTH, msg), "invalid_depth_format")
