"""独立验证人物索引与事件对象索引在批量操作、抢占及遮挡中不串位。"""

import math
import unittest

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import load_json
from embodied_navigation.project import project_root
from embodied_navigation.simulation.street.living.citizens import Intent
from embodied_navigation.simulation.street.living.kinematics import Rig
from embodied_navigation.simulation.street.living.motion import Drive, MotionBank, MotionGraph
from embodied_navigation.simulation.street.living.perception import (
    Percept, Robot, Sense, StimulusBus, Visibility, Visual, cones,
)
from embodied_navigation.simulation.street.living.reaction import witness
from embodied_navigation.simulation.street.living.steering import Network, steer
from embodied_navigation.simulation.street.living.world import LivingWorld


def patrol(n=18, seed=41027):
    cfg = project_root() / "configs/simulation/street"
    spec = load_json(cfg / "living.json")
    return LivingWorld(spec, load_json(cfg / spec["layouts"]["urbanverse"]),
                       load_json(cfg / "living_motion.json"), "living_patrol_full_loop", n, seed, [])


def hand_sequence():
    """一对左右不对称的手，根节点和头部均参与真实局部骨骼变换。"""
    bank = MotionBank.__new__(MotionBank)
    bank.models = ["resident"]
    bank.rig = Rig({
        "joints": np.array(["Hip", "Hip/NeckTwist01", "Hip/NeckTwist01/NeckTwist02",
                            "Hip/NeckTwist01/NeckTwist02/Head", "Hip/L_Mid1", "Hip/R_Mid1"]),
        "parents": np.array([-1, 0, 1, 2, 0, 0]),
    })
    bank.ranges = {("resident", "idle"): (0, 1, 0.)}
    bank.t = np.zeros((1, 2, 6, 3), dtype=np.float32)
    bank.t[..., 4, :] = [.2, .31, 1.1]
    bank.t[..., 5, :] = [.3, -.28, 1.0]
    bank.q = np.zeros((1, 2, 6, 4), dtype=np.float32)
    bank.q[..., 3] = 1.
    return bank


class LivingHandIdentity(unittest.TestCase):
    def test_person_then_hand_axis(self):
        for count in (1, 2, 12, 24):
            with self.subTest(count=count):
                bank = hand_sequence()
                graph = MotionGraph(bank, ["resident"] * count, [0.] * count)
                drives = [Drive((i * 1., i * .5, .3), math.pi/2) for i in range(count)]
                for seconds in (0., .1):
                    frame = graph.evaluate(seconds, drives)
                    self.assertEqual(frame.palms.shape, (count, 2, 3))
                    for i in range(count):
                        np.testing.assert_allclose(
                            frame.palms[i] - drives[i].position,
                            [[-.31, .2, 1.1], [.28, .3, 1.]], atol=2e-6,
                        )


class LivingIncidentIdentity(unittest.TestCase):
    def setUp(self):
        self.scene = patrol()
        self.responder = self.scene.people[7]

    def show(self, t, *targets):
        self.scene.time = t
        seen = Percept(visible=[
            Visual(kind, source, np.r_[self.responder.xy + [distance, 0.], .4])
            for kind, source, distance in targets
        ])
        return witness(self.responder, seen, t, self.scene.net, self.scene.announce)

    def test_change_of_target_cannot_assign_help_to_a_box(self):
        self.show(.1, ("person_down", 6, 2.))
        self.show(.2, ("box_down", -2, 1.))
        self.assertTrue(all(math.isinf(p.assisted_at) for p in self.scene.people))
        self.assertFalse(any(r["kind"] == "assistance" for r in self.scene.log))
        self.assertEqual(self.scene.log[-1]["kind"], "inspect_object")
        self.assertEqual(self.scene.log[-1]["subject"], -2)

    def test_priority_does_not_depend_on_broadcast_order(self):
        self.show(.1, ("box_down", -2, 1.), ("person_down", 6, 1.))
        self.assertEqual(self.scene.people[6].assisted_at, .1)
        self.show(.2, ("person_down", 6, 1.), ("box_down", -2, 1.))
        self.show(.3, ("person_down", 8, 1.))
        self.assertEqual(self.scene.people[8].assisted_at, .3)
        supplied = [e["subject"] for e in self.scene.log if e["kind"] == "assistance"]
        self.assertEqual(supplied, [6, 8])

    def test_hands_in_use_cannot_claim_kneeling_aid(self):
        self.responder.occupied_hands = True
        self.show(.1, ("person_down", 6, 1.))
        self.assertTrue(math.isinf(self.scene.people[6].assisted_at))
        self.assertNotIn("assistance", [e["kind"] for e in self.scene.log])


class LivingRouteRecovery(unittest.TestCase):
    def setUp(self):
        self.scene = patrol()
        self.p = self.scene.people[0]
        self.net = Network(self.scene.layout, [[[1., -1., 0.], [2., 1., 2.]]])
        self.scene.net = self.net

    def test_no_unroutable_strip_along_the_wall(self):
        # 紧贴前方障碍时，即便一步内刹不住，也不能进入路网判为不可离开的区域。
        self.p.xy = np.array([.677, 0.])
        self.p.velocity = np.array([.47, 0.])
        target = np.array([.1, 0.])
        step = steer(self.p, self.scene.people, Percept(), target, self.p.speed, self.net, .1, [])
        end = self.p.xy + .1 * step
        self.assertTrue(self.net.free(end))
        self.assertTrue(self.net.route(end, target))

    def test_redirect_on_small_move_back_onto_walkway(self):
        self.p.xy = np.array([.1, 0.])
        invalid = np.array([.71, 0.])
        valid = np.array([.65, 0.])
        self.assertIsNone(self.scene._waypoint(self.p, invalid))
        np.testing.assert_array_equal(self.scene._waypoint(self.p, valid), valid)

    def test_prior_detour_expires_on_retarget(self):
        self.p.xy = np.array([.1, 0.])
        self.scene._waypoint(self.p, np.array([.68, 0.]))
        self.p.detour = np.array([.1, .45])
        self.p.detour_until = 5.
        away = np.array([-.8, 0.])
        np.testing.assert_array_equal(self.scene._waypoint(self.p, away), away)

class LivingPerceptionCausality(unittest.TestCase):
    def test_looking_changes_the_visual_cone_without_turning_the_body(self):
        scene = patrol()
        bank = hand_sequence()
        # 头骨的局部右、上、前轴分别映射到世界的纵、竖、横轴。
        axes = np.array([[0., 0., 1.], [1., 0., 0.], [0., 1., 0.]])
        bank.q[:, :, 0] = Rotation.from_matrix(axes).as_quat()
        graph = MotionGraph(bank, ["resident"] * 2, [0., 0.])
        frame = graph.evaluate(0., [Drive((0., 0., 0.), 0., look=x) for x in (-.9, .9)])
        goal = np.array([[6., 8., 0.]])
        zones = [cones(np.zeros(3), gaze, goal, scene.cfg["perception"], False)[0] for gaze in frame.gaze]
        self.assertEqual(zones, [0, 2])
        np.testing.assert_allclose(frame.matrices[0, 0], frame.matrices[1, 0])

    def test_wall_allows_alarm_direction_but_not_reflex_target(self):
        scene = patrol()
        p = scene.people[0]
        p.xy = np.zeros(2)
        eye = np.array([[0., 0., 1.5]])
        axis = np.array([[-1., 0., 0.]])
        dog = Robot(np.array([1., 0., .64]), np.array([-.9, 0., 0.]), math.pi)
        wall = [[[.4, -1., 0.], [.6, 1., 2.]]]
        for obstacles, blocked in ((wall, True), ([], False)):
            sight = Visibility(obstacles, np.zeros((1, 1, 3)), np.full((1, 1, 3), .2))
            sight.update(np.eye(4)[None, None])
            observation = Sense(scene.cfg, 1).sample(
                0., [p], eye, axis, eye, dog, StimulusBus(), sight.clear,
            )[0]
            self.assertEqual(observation.bearing, 0.)
            self.assertEqual(observation.dog is None, blocked)
            self.assertEqual(observation.startled, not blocked)
            self.assertEqual(observation.channel, "" if blocked else "pressure")

    def test_repeated_observations_reproduce_motion_and_ledger(self):
        def trajectory():
            scene = patrol(n=12, seed=352)
            columns = []
            for step in range(35):
                heads = np.array([np.r_[p.xy, 1.62] for p in scene.people])
                angles = [p.yaw + p.look for p in scene.people]
                axes = np.column_stack([np.cos(angles), np.sin(angles), np.zeros(len(angles))])
                dog = Robot(np.array([-6.4 + .07 * step, -4.35, .64]), np.array([.7, 0., 0.]), 0.)
                motion = scene.decide(step * scene.dt, dog, heads, axes, heads - [0., 0., .7], lambda *_: True)
                columns.append([[*d.position, d.yaw, d.speed, d.look] for d in motion])
            return columns, scene.log

        one, events = trajectory()
        two, repeated = trajectory()
        np.testing.assert_array_equal(one, two)
        self.assertGreater(len(events), 1)
        self.assertEqual(events, repeated)

class LivingBenchOwnership(unittest.TestCase):
    def test_returning_owner_preempts_before_the_grip(self):
        scenario = patrol()
        watcher = scenario.people[10]
        item = scenario.items[watcher.home]
        owner = scenario.people[item.owner]
        bag = Visual("bag", -2, item.xyz, item.owner)
        present = Percept(visible=[bag, Visual("attendant", owner.index, np.r_[owner.xy, 1.])])
        distant = Percept(visible=[bag, Visual("attendant", owner.index, np.r_[-9., -1., 1.])])

        def step(t, observed):
            scenario.time = t
            return scenario.activities.next(watcher, t, observed)

        step(0., present)
        for t in (3., 6., 9.):
            step(t, distant)
        watcher.xy = step(9.2, distant).goal.copy()
        step(9.5, distant)
        self.assertEqual(watcher.phase_name, "pickup")
        for t in (9.8, 10.4, 11.):
            step(t, present)
        self.assertFalse(watcher.left_item)
        self.assertIsNone(item.holder)
        self.assertEqual(item.state, "bench")
        self.assertNotIn("third_party_pickup", [e["kind"] for e in scenario.log])

    def test_body_approach_is_speed_limited_before_pickup(self):
        scenario = patrol()
        carrier = scenario.people[9]
        first = scenario.activities.next(carrier, .1, Percept())
        self.assertEqual(first.label, "approach_bag")
        carrier.xy = first.goal + [0., -.22]
        initial = carrier.xy.copy()
        scenario.activities.next(carrier, .2, Percept())
        increment = np.linalg.norm(carrier.xy - initial)
        self.assertGreater(increment, 0.)
        self.assertLessEqual(increment, carrier.speed * scenario.dt)

    def test_evasion_does_not_replace_legs_with_a_stationary_carry(self):
        scene = patrol()
        courier = scene.people[12]
        self.assertEqual(scene.items["box"].holder, courier.index)
        courier.velocity = np.array([0., .9])
        for side in ("left", "right", "back"):
            scene.intents[courier.index] = Intent("flinch_" + side, pose=side, duration=.86, layer="reflex")
            pose = scene.drives(.3)[courier.index]
            self.assertEqual(pose.action, side)
            self.assertEqual(pose.overlay, "lift")
