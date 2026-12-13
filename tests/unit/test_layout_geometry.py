"""布局几何的有限面、接触边界、多层归属与增量反例。"""

from dataclasses import replace
from types import SimpleNamespace
import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.localization_mapping.semantic_mapping.layout.geometry import footprint_overlap
from embodied_navigation.localization_mapping.semantic_mapping.layout.models import Doorway, Room, SnapshotKey
from embodied_navigation.localization_mapping.semantic_mapping.layout.relations import RelationIndex
from embodied_navigation.localization_mapping.semantic_mapping.layout.surfaces import derive_surfaces


KEY = SnapshotKey("m", "s", 0, 10, 100, 2, "config")


def rectangle(z, x=(-3, 3), y=(-3, 3)):
    return ((x[0], y[0], z), (x[1], y[0], z), (x[1], y[1], z), (x[0], y[1], z))


def face(name, role, vertices, normal=(0., 0., 1.), holes=(), state="verified"):
    points = np.array(vertices)
    return SimpleNamespace(surface_id=name, anchor_id="k", physical_group_id=name, role=role,
                           state=state, first_ns=5, normal_W=normal, local_polygon=vertices,
                           center_W=tuple(points.mean(axis=0)), holes=holes, plane_cov=None,
                           support_bounds_W=(tuple(points.min(axis=0)), tuple(points.max(axis=0))),
                           evidence_ids=(name,), map_role="permanent")


def object_at(name, center, half=(.15, .15, .1), orientation=(0, 0, 0), label="lamp"):
    matrix = np.eye(4)
    matrix[:3, :3] = Rotation.from_euler("xyz", orientation).as_matrix()
    matrix[:3, 3] = center
    return SimpleNamespace(entity_id=name, T_W_object=tuple(map(tuple, matrix)), shape_kind="obb",
                           half_axes_m=half, anchor_id="k", generation=1, orientation_observable=(True,)*3,
                           semantic_p=((label, 1.),), state="verified", map_role="semi_static_aux",
                           tau_first_ns=15, tau_last_ns=None,
                           evidence=(SimpleNamespace(event_id=name, capture_id="c"),))


def scene(surfaces, objects=()):
    return SimpleNamespace(key=KEY, voxel_m=.10, anchors={"k": np.eye(4)}, surfaces=surfaces, objects=objects)


def edges(geometry, rooms=(), doors=()):
    return {(r.subject_id, r.predicate, r.object_id): r
            for r in RelationIndex().update(geometry, rooms, doors, KEY)}


class LayoutGeometryTests(unittest.TestCase):
    def setUp(self):
        self.floor = face("ground", "floor", rectangle(0.))

    def test_holes_anchor_and_bounds_only(self):
        floor = face("ground", "floor", rectangle(0), holes=(rectangle(0, (0, 1), (0, 1)),))
        approx = face("box", "floor", rectangle(3))
        approx.local_polygon = ()
        snap = scene((floor, approx, face("candidate", "floor", rectangle(5), state="candidate")))
        snap.anchors["k"][1, 3] = 2
        floor.support_bounds_W = ((-3., -1., 0.), (3., 5., 0.))
        geo = derive_surfaces(snap)
        self.assertEqual(len(geo.floors), 1)
        patch = geo.floors[0].patches[0]
        self.assertEqual(patch.outer_xyz[0], (-3, -1, 0))
        self.assertEqual(patch.holes_xyz[0][0], (0, 2, 0))

    def test_bed_support_and_obb_contact(self):
        bed = object_at("bed", (0, 0, .3), (.8, .6, .3), label="bed")
        stable = object_at("stable", (0, 0, .72), orientation=(.07, .05, .3))
        hover = object_at("hover", (.35, 0, .80))
        edge = object_at("edge", (.85, 0, .7))
        tilt = object_at("tilt", (0., -.2, .73), half=(.1, .4, .1), orientation=(.6, .1, 0))
        geo = derive_surfaces(scene((self.floor,), (bed, stable, hover, edge, tilt)))
        self.assertEqual([f.z_m for f in geo.floors], [0.])
        self.assertEqual([(s.parent_id, s.kind) for s in geo.support_surfaces], [("bed", "bed_top")])
        rel = edges(geo)
        self.assertEqual(rel["stable","on_top_of","bed"].certainty, "confirmed")
        self.assertEqual(rel["hover","on_top_of","bed"].certainty, "uncertain")
        self.assertNotIn(("edge","on_top_of","bed"), rel)
        self.assertNotIn(("tilt","on_top_of","bed"), rel)
        self.assertNotIn(("bed","next_to","stable"), rel)
        self.assertGreater(len(geo.objects[1].footprint_xy), 4)

    def test_observed_side_and_finite_wall(self):
        wall = face("wall", "wall", ((0.,-1.,0.),(0.,1.,0.),(0.,1.,2.2),(0.,-1.,2.2)), (1.,0.,0.))
        roof = face("roof","other",rectangle(2.2), (0.,0.,-1.))
        objects = (object_at("front", (.20, 0, .15)), object_at("back", (-.20, 0, .15)),
                   object_at("beyond", (.2, 1.5, .15)), object_at("above", (.2, .5, 2.6)),
                   object_at("corner", (.23, .7, .15), orientation=(0, 0, math.pi/4)))
        geo = derive_surfaces(scene((self.floor, wall, roof), objects))
        self.assertEqual(geo.walls[0].kind, "full_height")
        rel = edges(geo)
        self.assertIn(("front","against_wall","wall"), rel)
        for i in ("back", "beyond", "above", "corner"):
            self.assertNotIn((i,"against_wall","wall"), rel)
        self.assertNotIn(("front","next_to","back"), rel)
        self.assertEqual(derive_surfaces(scene((self.floor,wall))).walls[0].kind, "high_top_unknown")

    def test_inside_room_with_hole_and_concavity(self):
        outer = ((0,0), (3,0), (3,3), (2,3), (2,1), (1,1), (1,3), (0,3))
        hole = ((.1,.1),(.9,.1),(.9,.9),(.1,.9))
        room = Room("R1","floor:ground",outer,(hole,))
        self.assertAlmostEqual(footprint_overlap(((-1,2),(4,2),(4,3),(-1,3)),outer), 2.)
        geo = derive_surfaces(scene((self.floor,), (object_at("in", (.5,2,.2)),
                                   object_at("hole", (.5,.5,.2)), object_at("outside", (1.5,2,.2)))))
        rel = edges(geo,(room,))
        self.assertEqual(rel["in","inside_room","R1"].overlap_ratio, 1.)
        self.assertNotIn(("hole","inside_room","R1"), rel)
        self.assertNotIn(("outside","inside_room","R1"), rel)

    def test_doors_and_floors_exclude_neighbors(self):
        objects = (object_at("first",(-.2,0,.1)), object_at("other",(.2,0,.1)), object_at("up",(-.2,0,3.1)))
        geo = derive_surfaces(scene((self.floor,face("upper","floor",rectangle(3))),objects))
        self.assertEqual([o.floor_id for o in geo.objects], ["floor:ground", "floor:ground", "floor:upper"])
        door = Doorway("D1","floor:ground",(0,0),(1,0),1)
        self.assertIn(("first","next_to","other"),edges(geo))
        rel = edges(geo, doors=(door,))
        self.assertFalse(any(r.predicate == "next_to" for r in rel.values()))

    def test_stair_treads_risers_and_disjoint_return(self):
        steps = [face(str(i), "stair_tread", rectangle(i*.16,(i*.29,i*.29+.28),(-.5,.5))) for i in range(4)]
        riser = face("r1","stair_riser",((.285,-.5,0),(.285,.5,0),(.285,.5,.16),(.285,-.5,.16)),(-1,0,0))
        stray = face("stray","stair_tread",rectangle(.8,(2.,2.28),(-.5,.5)))
        geo = derive_surfaces(scene((self.floor,*steps,riser,stray)))
        self.assertEqual(len(geo.stairs),1)
        stair = geo.stairs[0]
        self.assertEqual([s.surface_id for s in stair.treads],["0","1","2","3"])
        self.assertEqual([s.surface_id for s in stair.risers],["r1"])
        self.assertEqual(stair.direction_xy,(1.,0.))

    def test_infer_unlabelled_steps_from_treads_and_risers(self):
        steps = [face(f"flat{i}", "support_surface", rectangle(i*.16,(i*.29,i*.29+.28),(-.5,.5)))
                 for i in range(3)]
        rises = []
        for i in range(2):
            x, z = (i+1)*.29, i*.16
            rises.append(face(f"vertical{i}", "other", ((x,-.5,z),(x,.5,z),(x,.5,z+.16),(x,-.5,z+.16)),
                              (-1.,0.,0.)))
        self.assertFalse(derive_surfaces(scene((self.floor,*steps))).stairs)
        inferred = derive_surfaces(scene((self.floor,*steps,*rises))).stairs
        self.assertEqual(len(inferred),1)
        self.assertEqual(len(inferred[0].tread_patches),3)
        self.assertEqual({f.surface_id for f in inferred[0].risers},{"vertical0","vertical1"})

    def test_cell_clipped_walls_keep_unobserved_gap_and_support_union(self):
        tiles = []
        for i in range(8):
            for j in range(4):
                tile = face(f"floor:{i},{j}", "floor", rectangle(0, (0, 2), (0, 1)))
                tile.physical_group_id = "slab"
                tile.support_bounds_W = ((.25*i,.25*j,0), (.25*(i+1),.25*(j+1),0))
                tiles.append(tile)
        for i in range(12):
            if 4 <= i < 8:
                continue
            for j in range(8):
                tile = face(f"wall:{i},{j}", "wall", ((0,0,0),(3,0,0),(3,0,2),(0,0,2)), (0,1,0))
                tile.physical_group_id = "divider"
                tile.support_bounds_W = ((.25*i,0,.25*j),(.25*(i+1),0,.25*(j+1)))
                tiles.append(tile)
        obj = object_at("heavy", (.5,.5,.10), half=(.31,.31,.1))
        geo = derive_surfaces(scene(tiles, (obj,)))
        self.assertEqual(len(geo.floors[0].patches),32)
        self.assertEqual(len(geo.walls),2)
        intervals = sorted(sorted([w.start_xy[0],w.end_xy[0]]) for w in geo.walls)
        self.assertEqual(intervals,[[0.,1.],[2.,3.]])
        for w in geo.walls:
            self.assertEqual((w.z_min_m,w.z_max_m), (0.,2.))
            self.assertEqual(len(w.patches),32)
        edge = edges(geo)["heavy","on_top_of","floor:slab"]
        self.assertEqual(edge.certainty,"confirmed")
        self.assertAlmostEqual(edge.overlap_ratio,1.)

    def test_integral_lintel_above_ground_cutout(self):
        outline = ((0,0,0),(1,0,0),(1,0,2.05),(2,0,2.05),(2,0,0),(3,0,0),(3,0,2.5),(0,0,2.5))
        geo = derive_surfaces(scene((self.floor, face("wall","wall",outline,(0,1.,0)))))
        self.assertEqual(len(geo.walls),2)
        self.assertEqual(sorted(sorted([w.start_xy[0],w.end_xy[0]]) for w in geo.walls),[[0.,1.],[2.,3.]])

    def test_duplicate_support_fragments_do_not_multiply_coverage(self):
        partial = rectangle(.5,(.115, .5),(-.15,.15))
        supports = [face(f"measured-{i}","support_surface",partial) for i in range(4)]
        for f in supports:
            f.physical_group_id = "worktop"
        obj = object_at("cup",(0.,0.,.6))
        geo = derive_surfaces(scene((self.floor,*supports),(obj,)))
        self.assertGreater(len(geo.support_surfaces), 0)
        self.assertNotIn(("cup","on_top_of","worktop"), edges(geo))

    def test_incremental_moves_withdraw_old_neighbors(self):
        index = RelationIndex()
        def moved(x):
            return derive_surfaces(scene((self.floor,), (object_at("a",(0,0,.1)),object_at("b",(x,0,.1)),
                                                        object_at("c",(3.,0,.1)))))
        first = index.update(moved(.4),(),(),KEY)
        self.assertIn(("a","b"),[(r.subject_id,r.object_id) for r in first if r.predicate=="next_to"])
        current = moved(2.6)
        changed = index.update(current,(),(),replace(KEY,end_offset=11))
        self.assertEqual(changed,RelationIndex().update(current,(),(),replace(KEY,end_offset=11)))
        self.assertNotIn(("a","b"),[(r.subject_id,r.object_id) for r in changed if r.predicate=="next_to"])
        self.assertIn(("b","c"),[(r.subject_id,r.object_id) for r in changed if r.predicate=="next_to"])
