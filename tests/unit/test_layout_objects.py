"""检验物体掩码实测盒、遮挡来源及重复捕获去重。"""

from dataclasses import dataclass
from types import SimpleNamespace
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.localization_mapping.semantic_mapping.layout.rgbd_evidence import RGBDMapCapture
from embodied_navigation.localization_mapping.semantic_mapping.layout.rgbd_objects import ObjectCamera, measured_box
from embodied_navigation.localization_mapping.semantic_mapping.layout.surfaces import _object


def tilted_capture():
    """逐像素射线与倾斜长方体求交，构造真实相交面及背景掩码。"""
    y, x = np.mgrid[:88, :96]
    optics = PinholeCamera(85., 85., 47.5, 43.5)
    direction = optics.backproject(x, y, 1.)
    rotation = Rotation.from_euler('zyx', [13, 38, -25], degrees=True).as_matrix()
    center, half = np.array([.05, .07, 1.55]), np.array([.48, .31, .24])
    origin = -center @ rotation
    v = direction @ rotation
    a, b = (-half - origin) / v, (half - origin) / v
    entry = np.minimum(a, b).max(axis=2)
    exit_dist = np.maximum(a, b).min(axis=2)
    mask = (entry > 0) & (entry < exit_dist)
    return optics, np.where(mask, entry, 0.), mask, rotation, half


@dataclass(frozen=True)
class Evidence:
    event_id: str = 'ray'
    observation_id: str = 'c/front'
    capture_id: str = 'c'
    learned_ns: int = 100
    source_kind: str = 'depth'


class MaskObjectTests(unittest.TestCase):
    def test_two_visible_faces_tilt_and_planar_abstention(self):
        optics, depth, mask, rotation, half = tilted_capture()
        camera = ObjectCamera(None, optics, np.eye(4), depth.shape)
        pose, dims, _ = measured_box(camera, depth, mask)
        np.testing.assert_allclose(np.abs(rotation.T @ pose[:3, :3]), np.eye(3), atol=.02)
        self.assertTrue(np.all(np.asarray(dims) <= half + .005))
        np.testing.assert_allclose(dims, half, atol=.045)
        self.assertIsNone(measured_box(camera, np.ones_like(depth), mask))
        self.assertIsNone(measured_box(camera, depth, None))
        self.assertIsNone(measured_box(camera, depth, mask & (np.indices(depth.shape)[1] < 4)))

    def test_delayed_mask_attaches_once_and_never_supplies_bottom(self):
        optics, depth, mask, _, _ = tilted_capture()
        batches = []
        source = SimpleNamespace(map_id='map', session_id='session', submit_frame=batches.append,
                                 latest=lambda: SimpleNamespace(clock_id='sim', key=SimpleNamespace(as_of_ns=200)))
        capture = RGBDMapCapture(source, SimpleNamespace(FrameEvidenceBatch=lambda *ids, **x: x),
                                 SimpleNamespace(LocalObjectMeasurementEvent=lambda r, *x: SimpleNamespace(evidence=r,
                                                 entity_id=x[0], pose=x[1], dims=x[2], flags=x[-1])), None)
        capture._object_cameras[('c', 'front')] = ObjectCamera(Evidence(), optics, np.eye(4), depth.shape)
        det = SimpleNamespace(mask=mask, backend='segmenter', label='desk', score=.94, candidate_scores={})
        for cid in ('missing', 'c', 'c'):
            capture.record_objects(cid, 'front', depth, [('obj-5', det)])
        self.assertEqual(len(batches), 1)
        row, = batches[0]['object_measurements']
        self.assertEqual((row.evidence.capture_id, row.evidence.learned_ns), ('c', 200))
        item = SimpleNamespace(T_W_object=row.pose, half_axes_m=row.dims, shape_kind='obb', entity_id=row.entity_id,
                               orientation_observable=row.flags, map_role='semi_static_aux',
                               semantic_p=(('desk', 1.),), evidence=(row.evidence,), anchor_id='host',
                               tau_first_ns=100, tau_last_ns=None, generation=0)
        obj, surface = _object(item, ())
        self.assertTrue(obj.visible_extent_only)
        self.assertFalse(obj.bottom_xyz)
        self.assertIsNone(surface)


def world_with_segmenter(out_dir, **ports):
    """提供确定性 CPU 相机与一次二维分割，其余流程走实际守护进程。"""
    import math
    from tests.unit.b1_b3_b4_test_fixtures import _SurroundDummySim
    from embodied_navigation.agent.adapters.habitat_daemon import HabitatWorldDaemon
    from embodied_navigation.perception.vision_tools import VisionDetection

    optics, depth, mask, _, _ = tilted_capture()

    class Segmenter:
        def health(self):
            return {"ok": True, "backend": "segmentation"}

        def segment_text(self, image, prompts, **kwargs):
            y, x = np.nonzero(mask)
            return [VisionDetection("desk", .98, (x.min(), y.min(), x.max(), y.max()), mask, "segmenter")]

    class Sensor(_SurroundDummySim):
        def get_sensor_observations(self):
            return dict(super().get_sensor_observations(), capture_id=f"capture-{self.seq}",
                        observed_ns=self.start + self.seq * 200_000_000,
                        learned_ns=self.start + self.seq * 200_000_000)

    sim = Sensor()
    sim.seq = 0
    sim.start = 10_000_000_000
    hfov = math.degrees(2 * math.atan(depth.shape[1] / (2 * optics.fx)))
    sim.agents[0].agent_config = SimpleNamespace(radius=.15, sensor_specifications=[
        SimpleNamespace(uuid="depth_sensor", hfov=hfov)])
    sim.obs['depth_sensor'] = depth.astype(np.float32)
    sim.obs['color_sensor'] = np.zeros((*depth.shape, 3), dtype=np.uint8)
    return HabitatWorldDaemon(sim=sim, output_dir=out_dir, vision_client=Segmenter(),
                              vision_enhance_overlay=False, **ports)


class WorldObjectHookTests(unittest.TestCase):
    def test_accepted_mask_is_bound_to_physical_capture_and_instance(self):
        from pathlib import Path
        from tempfile import TemporaryDirectory

        with TemporaryDirectory() as tmp:
            world = world_with_segmenter(Path(tmp), layout_port=SimpleNamespace())
            hits = []
            world.rgbd_capture = SimpleNamespace(capture=lambda **inputs: None,
                                                  record_objects=lambda *args, **kwargs: hits.append(args))
            world.ingest_sensor_frame(force_keyframe=True, run_baseline_vision=True, active_target="desk")
            self.assertEqual(len(hits), 1)
            capture, sensor, depth, measurements = hits[0]
            self.assertEqual((capture, sensor), ("capture-0", "front"))
            entity, detection = measurements[0]
            self.assertEqual(world.memory.graph.objects[entity].label, "desk")
            self.assertEqual(detection.mask.shape, depth.shape)
