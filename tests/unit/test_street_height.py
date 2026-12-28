"""街道高度争议的只读测量试验，含重叠、缺测和图云异戳。"""

from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from embodied_navigation.simulation.street.living.height_evidence import audit_height


class StreetHeightTests(unittest.TestCase):
    def setUp(self):
        directory = TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.folder = Path(directory.name)
        self.raster = self.folder / 'height_chart_000.npz'
        cells = np.stack(np.meshgrid(np.arange(-18, 18), np.arange(-18, 18)), axis=-1).reshape(-1, 2)
        np.savez(self.raster, ix=cells[:, 0], iy=cells[:, 1], code=np.ones(len(cells), dtype=np.int32))
        self.count = len(cells)
        self.frame = 'dynanav_lio_map'
        pair = dict(stage='LIO', map_frame=self.frame, child_frame='go2_imu',
                    cloud_stamp_ns=500, pose_stamp_ns=500, reference_stamp_ns=500)
        self.chart = dict(npz_sha256=sha256(self.raster.read_bytes()).hexdigest(),
                          resolution_m=.12, classification_floor_z_m=0., odometry_map_frame=self.frame,
                          source_contract=dict(last_pair=pair, free_space_policy=dict(effective='floor')))
        # 首格该帧缺测，次格同时有贴面回波和离面半米的实际凸起。
        floor = np.column_stack(((cells[1:] + .5) * .12, np.full(len(cells)-1, .17)))
        self.xyz = np.vstack((floor, floor[0] + [0., 0., .5]))

    def snapshot(self, exact=True):
        self.raster.with_suffix('.json').write_text(json.dumps(self.chart), encoding='utf-8')
        np.savez(self.folder / 'latest_paired_cloud.npz', xyz=self.xyz, lio_pose_xyz=[[0., 0., .51]],
                 lio_pose_xyzw=[[0., 0., 0., 1.]], exact_integer_stamp_pair=exact, source_stamp_ns=[400],
                 cloud_stage='LIO', cloud_map_frame=self.frame, pose_map_frame=self.frame, pose_child_frame='go2_imu')
        return audit_height(self.folder)

    def test_distinguishes_unobserved_raised_and_low(self):
        report = self.snapshot()
        self.assertEqual(report['chart_minus_cloud_s'], 1.e-7)
        self.assertEqual(report['chart_occupied_without_current_return'], 1)
        self.assertAlmostEqual(report['local_plane']['center_above_anchor_m'], .17)
        cells = report['observed_on_both']
        self.assertEqual(cells['fixed_raised'], self.count - 1)
        self.assertEqual(cells['relative_raised'], 1)
        self.assertEqual(cells['chart_occupied_fixed_raised_only_low'], self.count - 2)
        self.assertEqual(sha256(self.raster.read_bytes()).hexdigest(), self.chart['npz_sha256'])

    def test_no_plane_cannot_be_treated_as_a_clear_floor(self):
        self.xyz = self.xyz[:12]
        report = self.snapshot()
        self.assertIsNone(report['local_plane'])
        self.assertIsNone(report['observed_on_both'])
        self.assertEqual(report['chart_occupied'], self.count)

    def test_rejects_unpaired_or_corrupt_inputs(self):
        with self.assertRaises(ValueError):
            self.snapshot(exact=False)
        self.chart['npz_sha256'] = '0' * 64
        with self.assertRaises(ValueError):
            self.snapshot()

    def test_real_threshold_is_preserved_even_on_a_level_plane(self):
        self.chart['classification_floor_z_m'] = .17
        report = self.snapshot()
        cells = report['observed_on_both']
        self.assertEqual(cells['fixed_raised'], 1)
        self.assertEqual(cells['relative_raised'], 1)
        self.assertEqual(cells['chart_occupied_fixed_raised_only_low'], 0)

    def test_rejects_mixed_chart_timestamps(self):
        self.chart['source_contract']['last_pair']['pose_stamp_ns'] = 600
        with self.assertRaises(ValueError):
            self.snapshot()

    def test_multiple_levels_are_not_silently_combined(self):
        (self.folder / 'height_chart_001.json').write_text('{}', encoding='utf-8')
        with self.assertRaises(ValueError):
            self.snapshot()
