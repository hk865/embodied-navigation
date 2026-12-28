"""活体街区的因果性、决策优先级和场景引用独立验收。"""

from dataclasses import replace
from pathlib import Path
import unittest

import numpy as np

from embodied_navigation.simulation.street.living.board import board_uv
from embodied_navigation.simulation.street.living.citizens import NpcArchetype, seat_point
from embodied_navigation.simulation.street.living.perception import (
    Percept, StimulusBus, Visibility, Visual, cones, intersects,
)
from embodied_navigation.simulation.street.living.reaction import encounter, reflex, witness
from embodied_navigation.simulation.street.living.steering import half_plane, solve_velocity
from living_fixtures import dog, read, world


class ProfilesAndScenarios(unittest.TestCase):
    def test_advertising_board_projection_uses_only_panel_for_uv_bounds(self):
        yz = np.array([[2., 1.], [1., 1.], [1., 3.], [2., 3.], [3., 4.], [1.5, 2.]])
        front = np.array([True, True, True, True, False, False])
        uv = board_uv(yz, front)
        np.testing.assert_allclose(uv[0], [.002, .002])
        np.testing.assert_allclose(uv[2], [.998, .998])
        np.testing.assert_allclose(uv[4], [.002, .998])
        np.testing.assert_allclose(uv[5], [.5, .5])

    def test_mirror_bench_preserves_separation_and_approach_side(self):
        scene = world()
        item = scene.items["near_bench"]
        point = scene.net.points["near_bench"]
        other = replace(point, bag_side="left")
        self.assertEqual(point.bag_side, "right")
        np.testing.assert_allclose(scene.people[item.owner].xy, seat_point(point, -.30))
        np.testing.assert_allclose(item.xyz[:2] - seat_point(point, .26), (0., -.18), atol=1.e-8)
        np.testing.assert_allclose(seat_point(point, -.30), seat_point(other, .30))
        np.testing.assert_allclose(seat_point(point, .26), seat_point(other, -.26))
        self.assertAlmostEqual(np.linalg.norm(seat_point(point, -.30) - seat_point(point, .26)), .56)

    def test_layout_and_roles(self):
        spec = read("living")
        self.assertEqual(set(spec["archetypes"]), {e.value for e in NpcArchetype})
        self.assertIn({"$ref": "#/$defs/living"}, read("scenario.schema")["oneOf"])
        for name in spec["layouts"].values():
            layout = read(Path(name).stem)
            for role, x, y, angle, key, *_ in layout["cast"]:
                self.assertIn(key, layout["points"])
                self.assertIn(role, spec["archetypes"])
            for key in layout["departures"].values():
                self.assertIn(key, layout["points"])
            for pair in layout["crossings"]:
                self.assertTrue(all(k in layout["points"] for k in pair))
            self.assertEqual(layout["route"][0], layout["route"][-1])
        route = read("boulevard")["route"]
        length = np.linalg.norm(np.diff(route, axis=0), axis=1).sum()
        self.assertTrue(80 <= length <= 150)
        control = spec["episodes"]["calm_bustling_negative_control"]
        self.assertFalse(control["incidents"])
        self.assertGreaterEqual(control["count"], 15)

    def test_independent_seed_and_continuous_traits(self):
        first = world(n=12)
        extra = world(n=24)
        self.assertEqual([p.traits for p in first.people], [p.traits for p in extra.people[:12]])
        self.assertNotEqual(first.people[5].traits, world(seed=22).people[5].traits)
        self.assertTrue(1.4 <= first.people[0].speed <= 1.75)
        self.assertTrue(.5 <= first.people[1].reaction_s <= 1.2)
        self.assertTrue(.7 <= first.people[6].speed <= .95)
        self.assertTrue(all(.6 <= p.traits.bubble <= 2. for p in extra.people))

    def test_extra_population_starts_on_connected_sidewalks(self):
        dense = world(n=100)
        placed = len(dense.layout["cast"])
        small = world(n=40)
        for person in dense.people[placed:]:
            side = dense.net.bank(person.xy, -dense.net.radius)
            self.assertNotEqual(side, 0)
            self.assertTrue(dense.net.connects(person.xy, dense.net.graphs[side][0]).any())
            if person.index < len(small.people):
                previous = small.people[person.index]
                np.testing.assert_array_equal(previous.xy, person.xy)
                self.assertEqual(previous.traits, person.traits)

    def test_gates_require_motion_and_arrival(self):
        env = world()
        a = env.activities
        for i in range(300):
            a.advance(dog([-6.4, -4.35 + .04 * (i % 2)]))
        self.assertFalse(a.gates)
        for x in range(18):
            a.advance(dog([x, -4.35]))
        self.assertIn("blind", a.gates)
        self.assertNotIn("fall", a.gates)
        for y in range(-5, -13, -1):
            a.advance(dog([17, y]))
        self.assertIn("fall", a.gates)
        self.assertNotIn("removal", a.gates)

    def test_no_emergencies_with_same_opportunity_in_control(self):
        env = world(2)
        a = env.activities
        a.gates.update(env.layout["gates"])
        for i in (6, 10, 12):
            self.assertIsNone(a.next(env.people[i], 200., Percept()))
        self.assertFalse(set(row["kind"] for row in env.log) & {"person_fall", "third_party_pickup", "box_drop"})

    def test_ownership_requires_witnessed_departure(self):
        env = world()
        a, p, owner = env.activities, env.people[10], env.people[11]
        bag = a.items[p.home]
        seen = Percept(visible=[Visual("bag", -2, bag.xyz, owner.index)])
        for t in range(4):
            a.next(p, t, seen)
        self.assertFalse(p.saw_owner)
        seen.visible.append(Visual("attendant", owner.index, np.r_[owner.xy, 1.]))
        a.next(p, 4., seen)
        self.assertTrue(p.saw_owner)
        a.next(p, 8., Percept())
        self.assertFalse(p.left_item)
        seen.visible[-1] = Visual("attendant", owner.index, np.array([-8., -1., 1.]))
        a.next(p, 9., seen)
        a.next(p, 11., seen)
        self.assertEqual(p.phase_name, "scout")
        self.assertIsNone(bag.holder)
        a.next(p, 14., seen)
        self.assertEqual(p.phase_name, "toward_bag")
        p.xy = a.next(p, 14.1, seen).goal
        a.next(p, 15., seen)
        a.next(p, 16.4, seen)
        self.assertEqual((bag.holder, bag.state), (p.index, "removed"))
        self.assertEqual(env.log[-1]["kind"], "third_party_pickup")

    def test_box_impact_requires_observed_height(self):
        env = world(1)
        a = env.activities
        a.gates.add("drop")
        p = env.people[12]
        for t in (6., 7.6):
            a.next(p, t, Percept())
        a.landed([2., -4., 1.], 7.61)
        self.assertFalse(env.bus.sounds)
        for t in (8., 8.1):
            a.landed([2., -4., .5], t)
        self.assertEqual(len(env.bus.sounds), 1)
        self.assertEqual(sum(r["kind"] == "box_drop" for r in env.log), 1)


class Causality(unittest.TestCase):
    def test_binocular_range_and_occlusion(self):
        cfg = read("living")["perception"]
        xyz = np.array([[14, 0, 0], [0, 3, 0], [2, 4, 0], [6.1, 0, 0], [-1, 0, 0]])
        axis = np.array([1, 0, 0])
        np.testing.assert_array_equal(cones(np.zeros(3), axis, xyz, cfg, False), [2, 0, 1, 2, 0])
        np.testing.assert_array_equal(cones(np.zeros(3), axis, xyz, cfg, True), [0]*5)
        self.assertFalse(intersects(np.zeros(3), axis, np.array([2, -1, -1]), np.array([3, 1, 1])))
        vis = Visibility([], np.zeros((3, 1, 3)), np.full((3, 1, 3), .15))
        poses = np.tile(np.eye(4), (3, 1, 1, 1))
        poses[:, 0, 0, 3] = [0, 1, 3]
        vis.update(poses)
        self.assertFalse(vis.clear(0, 2, np.zeros(3), axis * 3))
        self.assertTrue(vis.clear(0, 1, np.zeros(3), axis))

    def test_delay_resets_behind_cover_and_sound_is_not_sight(self):
        env = world()
        p = env.people[1]
        eyes = np.array([np.r_[x.xy, 1.52] for x in env.people])
        axes = np.tile([1., 0., 0.], (len(eyes), 1))
        target = dog(p.xy + [4.5, 0])
        bus = StimulusBus()
        bus.emit(target.xyz, 12, 0)
        bus.images.append(Visual("person_down", 4, target.xyz))

        def perceive(t, clear):
            return env.senses.sample(t, env.people, eyes, axes, eyes, target, bus, lambda *_: clear)[1]

        first = perceive(0., False)
        self.assertEqual(first.bearing, 0.)
        self.assertIsNone(first.dog)
        self.assertFalse(first.visible)
        self.assertIsNone(perceive(1., True).dog)
        self.assertIsNone(perceive(1.2, False).dog)
        self.assertIsNone(perceive(1.9, True).dog)
        self.assertIs(perceive(3.6, True).dog, target)

    def test_startle_is_debounced_and_interest_expires(self):
        env = world()
        p = env.people[2]
        obs = Percept(dog=dog(p.xy - [1.5, 0]), channel="central", dog_distance=1.5)
        self.assertEqual(encounter(p, obs, 0., env.net, env.announce).label, "inspect")
        self.assertEqual(encounter(p, obs, 10., env.net, env.announce).label, "yield")
        obs.startled = True
        for t in (10., 10.2, 10.3):
            self.assertEqual(reflex(p, obs, t, env.net, env.announce).layer, "reflex")
        self.assertEqual(sum(r["kind"] == "social_startle_penalty" for r in env.log), 1)

    def test_aid_and_secondary_visual_stimulus(self):
        env = world()
        p = env.people[7]
        seen = Percept(visible=[Visual("person_down", 6, np.r_[p.xy + [1, 0], .4])])
        self.assertEqual(witness(p, seen, 0., env.net, env.announce).label, "kneel_check")
        p.label = "kneel_check"
        self.assertEqual(witness(p, seen, 4., env.net, env.announce).label, "beckon")
        other = env.people[8]
        stim = Percept(visible=[Visual("gather", 7, np.r_[p.xy, 1.])])
        self.assertEqual(witness(other, stim, 4., env.net, env.announce).label, "rubberneck")
        self.assertIsNone(other.incident)

    def test_orca_head_on_separates_reciprocally(self):
        delta, v = np.array([2., 0]), np.array([1., 0])
        plane = half_plane(delta, v, -v, .66, 1.5, .1, .5)
        result = solve_velocity(v, 1.5, [plane])
        self.assertGreater(abs(result[1]), .1)
        distances = [np.linalg.norm(delta - t * 2 * result) for t in np.linspace(0., 1.5, 200)]
        self.assertGreaterEqual(min(distances), .66 - 1e-6)
