"""检查医院实际冻结成因与西侧墙角，避免空传感器之外的路网失效。"""

import unittest

import numpy as np

from embodied_navigation.simulation.street.living.steering import Network
from living_fixtures import read


class WalkwayTests(unittest.TestCase):
    def test_indoor_bake_extent_blocks_all_pedestrian_paths(self):
        net = Network(read("ward"), [[[-48.8, -4.77, -3.82], [26.71, 37.23, 6.18]]])
        with self.assertRaisesRegex(ValueError, "全部人行线路"):
            net.measure_connectivity()

    def test_scoring_route_rounds_actual_wall_corner_and_seats(self):
        layout = read("ward")
        net = Network(layout, [
            [[-11.74, -2.85, 0.], [-9.64, -.75, 3.]],
            [[-8.74, -.08, 0.], [-3.94, 1.41, 1.09]],
            [[-1.13, -2.5, 0.], [.17, -1.64, .88]],
            [[6.74, .79, 0.], [8.04, 1.65, .88]],
        ])
        size = len(net.nodes)
        self.assertEqual(net.measure_connectivity(), dict(nodes=size, connected_nodes=size,
                                                          connected_pairs=size*(size-1)//2))
        path = np.array(layout["route"])
        for start, end in zip(path, path[1:]):
            self.assertTrue(net.connects(start, end[None])[0], (start, end))
