"""验证单侧门、联合截面、楼层隔离、带孔轮廓以及修订后的持续身份。"""

from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.localization_mapping.semantic_mapping.layout.geometry import point_in_room, ring_area
from embodied_navigation.localization_mapping.semantic_mapping.layout.models import Doorway, Floor, MeasuredFace, SnapshotKey, Wall
from embodied_navigation.localization_mapping.semantic_mapping.layout.view import Layout25DView
from embodied_navigation.localization_mapping.semantic_mapping.layout.partition import partition_layout


def rectangle(x0, y0, x1, y1, z=0.):
    return ((x0, y0, z), (x1, y0, z), (x1, y1, z), (x0, y1, z))


def floor(outer, *, holes=(), floor_id='floor', z=0.):
    face = MeasuredFace('tile', outer, holes, (0., 0., 1.), 'odometry', ('depth',))
    return Floor(floor_id, z, (face,), ('depth',))


def wall(wid, start, end, z=0., floor_id='floor'):
    return Wall(wid, floor_id, start, end, (0., 1.), z, z + 2.4, 'high_top_unknown', (wid,))


def scan(a, b, ref='depth'):
    return SimpleNamespace(capture_id=ref, origin_W=a, endpoint_W=b, return_kind='hit')


def snap(rays=(), voxels=(), odometry=None, trajectory=()):
    return SimpleNamespace(grid_origin_W=(0., 0., 0.), voxel_m=0.1, anchors={
        'odometry': np.eye(4) if odometry is None else odometry},
        rays=rays, voxels=voxels, coverage=SimpleNamespace(trajectory_xyz=trajectory))


def divider():
    return (wall('left', (-4., 0.), (-2.4, 0.)), wall('middle', (-1.6, 0.), (1.6, 0.)),
            wall('right', (2.4, 0.), (4., 0.)))


class LayoutPartitionTests(unittest.TestCase):
    def test_corridor_only_and_measured_crossing(self):
        walls = divider()
        rays = (scan((-2., -1., .35), (-2., 1.4, .35)), scan((2., -1., .35), (2., 1.4, .35)))
        corridor = floor(rectangle(-4., -2., 4., 0.))
        one_side = partition_layout(snap(rays), (corridor,), walls, ())
        self.assertEqual(len(one_side.rooms), 1)
        self.assertEqual(len(one_side.doors), 2)
        for d in one_side.doors:
            self.assertEqual(d.from_room, one_side.rooms[0].room_id)
            self.assertIsNotNone(d.near_anchor)
            self.assertIsNone(d.to_room)
            self.assertIsNone(d.far_anchor)
            self.assertFalse(d.explored)
            self.assertAlmostEqual(d.width_m, .8)
        both = floor(rectangle(-4., -2., 4., 3.))
        crossed = partition_layout(snap(rays, trajectory=((-2., -0.5, .3), (-2., .5, .3))),
                                   (both,), walls, (), previous=one_side)
        self.assertEqual(len(crossed.rooms), 2)
        self.assertEqual(len(crossed.doors), 2)
        self.assertEqual({frozenset((d.from_room, d.to_room)) for d in crossed.doors},
                         {frozenset(r.room_id for r in crossed.rooms)})
        self.assertEqual([d.doorway_id for d in crossed.doors], [d.doorway_id for d in one_side.doors])
        self.assertEqual(sum(d.explored for d in crossed.doors), 1)
        self.assertTrue(all(d.far_anchor is not None for d in crossed.doors))

    def test_voxel_evidence_with_no_ray_payload(self):
        w = divider()[:2]
        f = floor(rectangle(-4., -2., 4., 0.))
        ref = SimpleNamespace(capture_id='c', source_kind='rgbd')
        voxels = [SimpleNamespace(cell=(x, y, 3), occupancy='free', state=None, evidence=(ref,))
                  for x in (-21, -20) for y in range(-12, 5)]
        result = partition_layout(snap(voxels=voxels), (f,), w, ())
        self.assertEqual(len(result.doors), 1)
        self.assertIn('c', result.doors[0].evidence_refs)
        self.assertIsNone(result.doors[0].to_room)
        bad = [replace_ref_cell(v, i) for i, v in enumerate(voxels)]
        self.assertEqual(partition_layout(snap(voxels=bad), (f,), w, ()).doors, ())

    def test_negative_frontiers_window_and_low_walls(self):
        f = floor(rectangle(-4., -2., 4., 0.))
        w = divider()[:2]
        low = scan((-2., -1., .3), (-2., 1., .3))
        high = scan((-2., -1., 1.4), (-2., 1., 1.4))
        cases = [(w[:1], (low,)), (w, ()), (w, (high,)),
                 (w, (scan((-2., -1., .3), (-2., -.1, .3)),)),
                 (tuple(replace(v, z_max_m=.8) for v in w), (low,)),
                 (w + (replace(wall('sill', (-2.4, 0.), (-1.6, 0.)), z_max_m=.7),), (low, high))]
        for ws, rays in cases:
            with self.subTest(ws=ws, rays=rays):
                self.assertEqual(partition_layout(snap(rays), (f,), ws, ()).doors, ())

    def test_bilateral_gvd_finds_jambs_without_crossing_ray(self):
        f = floor(rectangle(-4., -3., 4., 3.))
        rays = tuple(scan((-3.9, y, 1.0), (4., y, 1.0)) for y in np.arange(-2.95, 3., .1))
        result = partition_layout(snap(rays), (f,), divider(), ())
        self.assertTrue(result.layers[0].ridge.any())
        self.assertEqual(len(result.doors), 2)
        self.assertTrue(all(d.to_room for d in result.doors))
        self.assertEqual(len(result.rooms), 2)
        corridor = (wall('back', (-4, -.45), (4, -.45)), wall('front', (-4, .45), (4, .45)))
        self.assertFalse(partition_layout(snap(rays), (f,), corridor, ()).doors)

    def test_courtyard_and_concavity_and_overlapping_floors(self):
        outer = ((0, 0, 0), (5, 0, 0), (5, 3, 0), (3, 3, 0), (3, 5, 0), (0, 5, 0))
        f = floor(outer, holes=(rectangle(1, 1, 2, 2),))
        upstairs = floor(rectangle(0, 0, 5, 5, z=3.5), floor_id='upper', z=3.5)
        geometry = partition_layout(snap(), (f, upstairs), (), ())
        self.assertEqual(len(geometry.rooms), 2)
        down, up = geometry.rooms
        self.assertAlmostEqual(ring_area(down.outer_xy) - ring_area(down.holes_xy[0]), 20.0)
        for p in ((1.5, 1.5), (4, 4)):
            self.assertFalse(point_in_room(p, down))
            self.assertTrue(point_in_room(p, up))
        self.assertFalse(geometry.doors)
        self.assertEqual(down.standing_xyz, ())

    def test_loop_motion_split_merge_monotonic_ids(self):
        f = floor(rectangle(-4., -2., 4., 2.))
        rays = (scan((-2., -1., .3), (-2., 1., .3)), scan((2., -1., .3), (2., 1., .3)))
        merged = partition_layout(snap(rays), (f,), (), ())
        split = partition_layout(snap(rays), (f,), divider(), (), previous=merged)
        self.assertEqual(len(split.rooms), 2)
        m = split.id_migrations[0]
        self.assertEqual((m.old_id, m.kind), (merged.rooms[0].room_id, 'split'))
        self.assertEqual(set(m.new_ids), {r.room_id for r in split.rooms})
        transform = np.eye(4)
        transform[:2, 3] = (12, -6)
        shifted = floor(rectangle(8, -8, 16, -4))
        walls = tuple(replace(w, wall_id='new-' + w.wall_id, start_xy=(w.start_xy[0] + 12, w.start_xy[1]-6),
                              end_xy=(w.end_xy[0]+12, w.end_xy[1]-6)) for w in divider())
        moved_rays = tuple(scan((r.origin_W[0]+12, -7, .3), (r.endpoint_W[0]+12, -5, .3)) for r in rays)
        moved = partition_layout(snap(moved_rays, odometry=transform), (shifted,), walls, (), previous=split)
        self.assertEqual([r.room_id for r in moved.rooms], [r.room_id for r in split.rooms])
        self.assertEqual([r.doorway_id for r in moved.doors], [r.doorway_id for r in split.doors])
        self.assertEqual(moved.id_migrations, split.id_migrations)
        merged_again = partition_layout(snap(moved_rays, odometry=transform), (shifted,), (), (), previous=moved)
        m = merged_again.id_migrations[-1]
        self.assertEqual((m.new_ids, m.kind), ((merged_again.rooms[0].room_id,), 'merge'))
        self.assertNotEqual(m.old_id, merged.rooms[0].room_id)

    def test_ring_corridor_with_two_doors_to_one_interior_room(self):
        f = floor(rectangle(-4, -4, 4, 4))
        walls = (wall('west', (-2, -2), (-2, 2)), wall('east', (2, -2), (2, 2)),
                 wall('sw', (-2, -2), (-.45, -2)), wall('se', (.45, -2), (2, -2)),
                 wall('nw', (-2, 2), (-.45, 2)), wall('ne', (.45, 2), (2, 2)))
        rays = (scan((0, -3, .3), (0, -1, .3)), scan((0, 3, .3), (0, 1, .3)))
        result = partition_layout(snap(rays), (f,), walls, ())
        self.assertEqual(len(result.rooms), 2)
        self.assertEqual(len(result.doors), 2)
        ring = next(r for r in result.rooms if r.holes_xy)
        self.assertTrue(point_in_room((3, 2), ring))
        self.assertFalse(point_in_room((0, 0), ring))
        self.assertEqual(set(ring.doorway_ids), {d.doorway_id for d in result.doors})
        self.assertTrue(ring.unknown_segments_xy)
        center = next(r for r in result.rooms if r != ring)
        self.assertEqual(center.unknown_segments_xy, ())

    def test_new_lower_floor_keeps_old_address_despite_renumbering(self):
        high = floor(rectangle(-4, -2, 4, 2, 3.5), floor_id='floor_0', z=3.5)
        walls = tuple(replace(w, floor_id='floor_0', z_min_m=3.5, z_max_m=5.9) for w in divider())
        rays = tuple(scan((x, -1, 3.8), (x, 1, 3.8)) for x in (-2, 2))
        prior = partition_layout(snap(rays), (high,), walls, ())
        high = replace(high, floor_id='floor_1')
        low = floor(rectangle(-4, -2, 4, 2), floor_id='floor_0')
        low_walls = tuple(replace(w, floor_id='floor_0') for w in divider())
        new_walls = low_walls + tuple(replace(w, floor_id='floor_1') for w in walls)
        new_rays = rays + tuple(scan((x, -1, .3), (x, 1, .3)) for x in (-2, 2))
        result = partition_layout(snap(new_rays), (low, high), new_walls, (), previous=prior)
        self.assertEqual({r.room_id for r in prior.rooms},
                         {r.room_id for r in result.rooms if r.floor_id == 'floor_1'})
        self.assertEqual({d.doorway_id for d in prior.doors},
                         {d.doorway_id for d in result.doors if d.floor_id == 'floor_1'})
        self.assertEqual(len({d.doorway_id for d in result.doors}), 4)
        self.assertEqual(len({r.room_id for r in result.rooms}), 4)

    def test_dynamic_door_occlusion_preserves_identity_without_marking_crossed(self):
        f = floor(rectangle(-4, -2, 4, 0))
        rays = (scan((-2, -1, .35), (-2, 1.4, .35)),)
        prior = partition_layout(snap(rays), (f,), divider(), ())
        tracking = snap()
        tracking.key = SimpleNamespace(as_of_ns=11)
        tracking.dynamic_tracks = (SimpleNamespace(available_ns=10, measured_ns=10, valid_until_ns=15,
                                                    anchor_id='odometry', local_box=((-2.4, -.7, 0), (-1.6, .4, 1.8))),)
        obs = partition_layout(tracking, (f,), divider(), (), previous=prior)
        self.assertEqual(obs.doors[0].doorway_id, prior.doors[0].doorway_id)
        self.assertIsNone(obs.doors[0].near_anchor)
        self.assertFalse(obs.doors[0].explored)
        self.assertTrue(obs.layers[0].blocked.any())
        tracking.key = SimpleNamespace(as_of_ns=16)
        later = partition_layout(tracking, (f,), divider(), (), previous=obs)
        self.assertFalse(later.layers[0].blocked.any())

    def test_observed_crossing_requires_directed_finite_door_section(self):
        key = SnapshotKey("building", "visit", 0, 4, 10, 1, "config")
        doorway = Doorway("D3", "f", (1., 2.), (0., 1.), 1., "R1", "R2",
                          near_anchor=(1., 1.5, 0.), far_anchor=(1., 2.5, 0.))
        view = Layout25DView(key, "map", doors=(doorway,))
        action = dict(doorway_id="D3", intent="cross", start=(1., 1., 0.))
        target = view.resolve_target(action, key)
        for start, end in [((1., 1.6, 0.), (1., 2.3, 0.)), ((1., 1.6, 0.), (1., 2., 0.)),
                           ((1., 2., 0.), (1., 2.3, 0.)), ((.4, 1.5, 0.), (1.3, 2.5, 0.))]:
            self.assertTrue(view.doorway_crossed(target, start, end))
            self.assertFalse(view.doorway_crossed(target, end, start))
        for start, end in [((.6, 2., 0.), (1.4, 2., 0.)), ((1., 2., 0.), (1., 2., 0.)),
                           ((1.7, 1.6, 0.), (1.7, 2.3, 0.)), ((1.5, 1.6, 0.), (1.5, 2.3, 0.)),
                           ((1., 1.6, 3.), (1., 2.3, 3.))]:
            self.assertFalse(view.doorway_crossed(target, start, end))
        reverse = view.resolve_target(dict(action, start=(1., 2.3, 0.)), key)
        self.assertTrue(view.doorway_crossed(reverse, (1., 2.3, 0.), (1., 1.6, 0.)))
        self.assertFalse(view.doorway_crossed(replace(target, snapshot_key=replace(key, end_offset=6)),
                                              (1., 1.6, 0.), (1., 2.3, 0.)))

    def test_occupancy_is_not_structure_and_buffers_are_immutable(self):
        f = floor(rectangle(-2, -2, 2, 2))
        obj = SimpleNamespace(floor_id='floor', footprint_xy=tuple(p[:2] for p in rectangle(-1, -1, 1, 1)))
        layer = partition_layout(snap((scan((-2, 0, .3), (2, 0, .3)),)), (f,), (), (obj,)).layers[0]
        x, y = layer.grid.indices((0, 0))
        self.assertTrue(layer.support[y, x])
        self.assertFalse(layer.walkable[y, x])
        with self.assertRaises(ValueError):
            layer.walkable.setflags(write=True)


def replace_ref_cell(voxel, index):
    ref = SimpleNamespace(capture_id=str(index), source_kind='rgbd')
    return SimpleNamespace(cell=voxel.cell, occupancy='free', state=None, evidence=(ref,))
