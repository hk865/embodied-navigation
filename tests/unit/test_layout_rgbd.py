"""验证光学深度的有限片、家具高度、孔洞、不确定外参与同捕获身份。"""

from dataclasses import dataclass
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.agent.adapters.habitat_daemon_ingest import CapturedRGBDView, ObservationIngestService
from embodied_navigation.localization_mapping.semantic_mapping.layout.rgbd_evidence import BodySample, RGBDMapCapture, measure_view


def camera_view(depth):
    pose = np.diag([1., -1., -1., 1.])
    pose[:3, 3] = (.07, -.03, 1.25)
    intrinsics = np.array(((20., 0., 11.5), (0., 20., 11.5), (0., 0., 1.)))
    return CapturedRGBDView('front', np.zeros(depth.shape + (3,), np.uint8), depth, intrinsics, pose, True)


class RGBDEvidenceTests(unittest.TestCase):
    def test_calibrated_floor_quads_and_measured_rays(self):
        view = camera_view(np.full((24, 24), 1.25))
        anchor = np.eye(4)
        anchor[0, 3] = 3.
        patches, rays = measure_view(view, anchor, 0.)
        self.assertTrue(patches and rays)
        self.assertEqual({p.role for p in patches}, {'floor'})
        self.assertTrue(all(np.allclose(np.asarray(p.polygon_K)[:, 2], 0.) for p in patches))
        self.assertTrue(all(np.allclose(p.normal_K, [0, 0, 1]) for p in patches))
        self.assertTrue(all(np.allclose(a, [-2.93, -.03, 1.25]) for _, a, _ in rays))
        self.assertTrue(all(abs(b[2]) < 1e-8 for _, _, b in rays))

    def test_tabletop_void_and_discontinuities(self):
        depth = np.full((24, 24), .55)
        patches, _ = measure_view(camera_view(depth), np.eye(4), 0.)
        self.assertTrue(patches)
        self.assertEqual({p.role for p in patches}, {'support_surface'})
        depth[10:15, 10:15] = np.nan
        depth[:6, :6] = 1.25
        patches, _ = measure_view(camera_view(depth), np.eye(4), 0.)
        self.assertLess(len(patches), 36)
        for p in patches:
            self.assertLess(np.ptp(p.points_K[:, 2]), 1e-8)
            self.assertFalse(any(s in {'10.10', '11.11', '12.12', '14.14'} for s in p.pixels))
        view = camera_view(depth)
        uncalibrated = CapturedRGBDView(view.sensor_id, view.rgb, depth, view.K, view.T_world_camera, False)
        self.assertEqual(measure_view(uncalibrated, np.eye(4), 0.), ((), ()))

    def test_trajectory_uses_committed_body_poses_and_filters_future_samples(self):
        @dataclass(frozen=True)
        class Map:
            key: object
            coverage: object
            anchors: dict

        adjusted = np.eye(4)
        adjusted[0, 3] = 2.
        def snapshot(t, end, transform):
            return Map(SimpleNamespace(as_of_ns=t, end_offset=end), SimpleNamespace(rays_available=True),
                       {'anchor': transform})
        writer = RGBDMapCapture(None, None, None, None)
        writer._body_samples.extend((
            BodySample('a', 0, 2, 10, 11, 'anchor', (0., -.3, 0.), (0., -.3, 0.)),
            BodySample('b', 0, 4, 20, 25, 'anchor', (0., .3, 0.), (0., .3, 0.)),
            BodySample('c', 0, 6, 30, 31, 'anchor', (0., .3, 0.), (0., .3, 0.)),
            BodySample('d', 1, 8, 40, 41, 'anchor', (0., -.4, 0.), (0., -.4, 0.)),
        ))
        for cutoff, end in ((20, 8), (60, 2)):
            self.assertEqual(writer._with_body(snapshot(cutoff, end, np.eye(4))).coverage.trajectory_segments, ())
        self.assertEqual(writer._with_body(snapshot(60, 8, adjusted)).coverage.trajectory_segments,
                         (((2., -.3, 0.), (2., .3, 0.)),))

    def test_capture_legacy_retries_and_multiview_use_single_identity(self):
        service = ObservationIngestService(SimpleNamespace(), None)
        obs = {'color_sensor': np.zeros((2, 2, 3), np.uint8), 'depth_sensor': np.ones((2, 2))}
        def key(episode):
            return service._sensor_capture_id(obs, episode, (0., 0., 0.), 0.)
        first = key(None)
        self.assertEqual(first, key(None))
        obs['depth_sensor'][0, 0] = 2.
        self.assertNotEqual(first, key(None))
        self.assertEqual(key(SimpleNamespace(sequence=2)), key(SimpleNamespace(sequence=2)))
        self.assertNotEqual(key(SimpleNamespace(sequence=2)), key(SimpleNamespace(sequence=3)))
        service.reset_capture_session()
        self.assertNotEqual(first, key(None))
