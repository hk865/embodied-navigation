"""逐项核验盲区穿行、受限感知、近身机械限位和中途抢占。只使用合成输入与仓库关卡。"""

import math
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from embodied_navigation.simulation.street.living.motion import key_frame
from embodied_navigation.simulation.street.living.perception import Percept, Sense, StimulusBus, Visibility, Visual
from embodied_navigation.simulation.street.living.reaction import encounter, witness
from embodied_navigation.simulation.street.living.world import LivingWorld
from living_fixtures import dog, read, world


class CrossingEvidence(unittest.TestCase):
    def _passage(self, episode, speed, seed, obstacles=()):
        """只驱动一个低头行人。轨道输入是匀速线段，不代表真实狗的避障或物理测试。"""
        cfg = read("living")
        scene = LivingWorld(cfg, read("boulevard"), read("living_motion"),
                            list(cfg["episodes"])[episode], 18, seed, obstacles)
        p = scene.people[1]
        sensor = Sense(cfg, 1)
        nearest = math.inf
        first = scene.layout["route"][0]
        hips = np.array([np.r_[c.xy, 1.] for c in scene.people])
        for k in range(int((13. / speed + 12.) / scene.dt)):
            t = scene.time = k * scene.dt
            robot = dog([first[0] + speed*t, first[1]], (speed, 0.))
            scene.activities.advance(robot)
            hips[p.index, :2] = p.xy
            scene.bus.begin(t)
            scene.activities.broadcast(t, hips + [0., 0., .65], hips)
            nearest = min(nearest, math.dist(p.xy, robot.xyz[:2]))
            if scene.net.bank(p.xy) == 1:
                break
            # 用合成的低头轴和车辆包围盒检验闭环反应，行人决策没有真值狗位的旁路。
            eye = hips[1:2] + [0., 0., .65]
            axis = np.array([[math.cos(p.yaw)*math.cos(.56), math.sin(p.yaw)*math.cos(.56), -math.sin(.56)]])
            seen = sensor.sample(t, [p], eye, axis, hips[1:2], robot, StimulusBus(),
                                 lambda i, j, x, y: scene.net.connects(x[:2], y[None, :2])[0])[0]
            intent = scene._choose(p, seen)
            velocity = scene._policy(p, intent, seen)
            origin = p.xy.copy()
            scene._integrate(p, intent, velocity, seen)
            self.assertTrue(scene.net.free(p.xy))
            self.assertTrue(scene.net.connects(origin, p.xy[None])[0])
            self.assertLessEqual(math.dist(origin, p.xy), scene.dt*1.75 + 1.e-8)
        self.assertEqual(scene.net.bank(p.xy), 1)
        launch, = [r for r in scene.log if r["kind"] == "blind_cut_in"]
        crossed, = [r for r in scene.log if r["kind"] == "blind_route_crossing"]
        self.assertEqual(crossed["cause"], "observed_pose")
        self.assertGreater(crossed["sim_time_s"], launch["sim_time_s"])
        self.assertLess(launch["xyz_m"][1], first[1])
        self.assertGreaterEqual(crossed["xyz_m"][1], first[1])
        alarms = sum(r["kind"] == "social_startle_penalty" for r in scene.log)
        return launch["sim_time_s"], crossed["sim_time_s"], nearest, alarms

    def test_patrol_precedes_conflict_and_reacts_to_walking_speed(self):
        for seed in (41027, 23475, 67210):
            previous = math.inf
            for speed in (.25, .5, .8, 1.):
                with self.subTest(seed=seed, speed=speed):
                    early, crossed, distance, alarms = self._passage(0, speed, seed)
                    late, _, _, _ = self._passage(1, speed, seed)
                    self.assertLess(early, late)
                    self.assertLess(crossed, previous)
                    self.assertGreater(distance, .90)
                    self.assertEqual(alarms, 0)
                    previous = crossed

    def test_parked_car_requires_detour_without_hiding_a_startle(self):
        car = [((3., -8., .3), (4.8, -6.8, 2.1))]
        _, _, nearest, alarms = self._passage(0, .5, 41027, car)
        self.assertGreater(nearest, .60)
        self.assertEqual(alarms, 1)

    def test_departure_is_not_a_crossing_or_permission_to_use_a_future_pose(self):
        scene = world(seed=41027)
        a, p = scene.activities, scene.people[1]
        for x in np.arange(-6.4, 2.2, .05):
            a.advance(dog([x, -4.35], (.5, 0.)))
        self.assertEqual(scene._choose(p, Percept()).label, "crossing")
        hips = np.array([np.r_[c.xy, 1.] for c in scene.people])
        p.xy[1] = -4.2
        a.broadcast(1., hips, hips)
        self.assertNotIn("blind_route_crossing", [r["kind"] for r in scene.log])
        hips[p.index, 1] = -4.2
        for t in (1.1, 1.2):
            a.broadcast(t, hips, hips)
        self.assertEqual(sum(r["kind"] == "blind_route_crossing" for r in scene.log), 1)

    def test_stationary_or_departing_carrier_cannot_trigger_cut_in(self):
        for velocity in (0., -.5):
            scene = world()
            a, p = scene.activities, scene.people[1]
            a.gates.add("blind")
            for k in range(12):
                a.advance(dog([2.75 + velocity*k*scene.dt, -4.35], (velocity, 0.)))
                self.assertEqual(a.next(p, scene.time, Percept()).label, "phone_wait")
            self.assertFalse(p.departed)

    def test_control_uses_a_public_crossing_and_hospital_has_no_fake_signal(self):
        scene = world(2)
        p = scene.people[1]
        scene.activities.gates.add("blind")
        goal = scene._choose(p, Percept()).goal
        self.assertIn(p.reservation, scene.net.opposite)
        p.xy = goal.copy()
        scene.time = 1.
        self.assertEqual(scene._choose(p, Percept()).label, "check_traffic")
        scene.time = 9.9
        self.assertEqual(scene._choose(p, Percept()).label, "check_traffic")
        scene.time = 10.2
        self.assertEqual(scene._choose(p, Percept(ttc=1.)).label, "check_traffic")
        self.assertEqual(scene._choose(p, Percept()).label, "crossing")
        self.assertFalse(any(r["kind"].startswith("blind_") for r in scene.log))
        scene = world(2, layout="ward")
        p = scene.people[1]
        self.assertEqual(scene._choose(p, Percept()).label, "going")
        self.assertEqual(p.reservation, "desk")


class LocalStimuli(unittest.TestCase):
    def test_rear_alarm_escape_uses_closing_motion_not_unseen_body_yaw(self):
        targets = []
        for yaw in (0., math.pi/2, math.pi):
            scene = world()
            p = scene.people[8]
            robot = replace(dog(p.xy + [.8, 0.], (-.6, 0.)), yaw=yaw)
            seen = Percept(dog=robot, channel="pressure", dog_distance=.8, ttc=.3, startled=True)
            decision = scene._choose(p, seen)
            self.assertEqual(decision.layer, "reflex")
            self.assertIsNotNone(decision.goal)
            targets.append(decision.goal)
        for target in targets[1:]:
            np.testing.assert_array_equal(target, targets[0])

    def test_pressure_does_not_reveal_a_robot_identity_or_heading(self):
        for i in (2, 5):
            scene = world()
            p = scene.people[i]
            hips = np.array([np.r_[p.xy, 1.]])
            sensor = Sense(scene.cfg, 1)
            seen = sensor.sample(1., [p], hips + [0., 0., .68], np.array([[1., 0., 0.]]), hips,
                                 dog(p.xy - [2.1, 0.], (.5, 0.)), scene.bus, lambda *_: True)[0]
            self.assertEqual(seen.channel, "pressure")
            self.assertFalse(seen.startled)
            response = encounter(p, seen, 1., scene.net, scene.announce)
            self.assertTrue(response is None or response.label == "yield")
            self.assertIsNone(p.inspect_at)
            self.assertEqual(p.saw_dog, -math.inf)
            self.assertNotIn("curious_approach", [r["kind"] for r in scene.log])

    def test_pressure_cannot_refresh_a_previous_camera_target(self):
        scene = world()
        p = scene.people[2]
        seen = Percept(dog=dog(p.xy + [3., 0.]), channel="central", dog_distance=3.)
        initial = encounter(p, seen, 1., scene.net, scene.announce)
        self.assertEqual(initial.label, "block")
        pressure = Percept(dog=dog(p.xy - [2.1, 0.], (.5, 0.)), channel="pressure", dog_distance=2.1)
        remembered = encounter(p, pressure, 1.2, scene.net, scene.announce)
        np.testing.assert_array_equal(remembered.goal, initial.goal)
        self.assertIsNone(encounter(p, pressure, 1.8, scene.net, scene.announce))
        self.assertEqual(p.saw_dog, 1.)

    def test_fall_gate_does_not_suppress_a_standing_person_reflex(self):
        scene = world()
        a, p = scene.activities, scene.people[6]
        a.gates.add("fall")
        robot = dog(p.xy + [.8, 0.], (-.6, 0.))
        a.advance(robot)
        hip = np.array([np.r_[p.xy, 1.]])
        seen = Sense(scene.cfg, 1).sample(0., [p], hip+[0., 0., .65], np.array([[1., 0., 0.]]),
                                          hip, robot, scene.bus, lambda *_: True)[0]
        self.assertTrue(seen.startled)
        self.assertAlmostEqual(seen.ttc, .30)
        self.assertEqual(scene._choose(p, seen).layer, "reflex")
        self.assertEqual(sum(r["kind"] == "social_startle_penalty" for r in scene.log), 1)
        scene.time = 2.
        self.assertEqual(scene._choose(p, Percept()).label, "winded")
        a.advance(dog([-12., 0.]))
        p.xy = p.xy - [1., 0.]
        home = scene.net.points[p.home]
        resume = scene._choose(p, Percept())
        self.assertEqual(resume.label, "return_duty")
        np.testing.assert_array_equal(resume.goal, home.xy)
        p.xy = home.xy.copy()
        self.assertEqual(scene._choose(p, Percept()).label, "fallen")
        self.assertEqual(scene._choose(p, seen).label, "fallen")

    def test_returning_owner_visible_without_bag_still_interrupts_pickup(self):
        scene = world()
        a, p = scene.activities, scene.people[10]
        item = a.items[p.home]
        owner = scene.people[item.owner]
        bag = Visual("bag", -2, item.xyz, item.owner)
        close = Visual("attendant", owner.index, np.r_[owner.xy, 1.])
        far = Visual("attendant", owner.index, np.array([-9., -1., 1.]))
        a.next(p, 0., Percept(visible=[bag, close]))
        for t in (3., 6., 9.):
            a.next(p, t, Percept(visible=[bag, far]))
        p.xy = a.next(p, 9.2, Percept(visible=[bag, far])).goal.copy()
        a.next(p, 9.5, Percept(visible=[bag, far]))
        self.assertEqual(p.phase_name, "pickup")
        # 遮挡时只能利用上次看见的包位，不能从当前隐藏的道具位置推断主人是否已经返回。
        item.xyz = np.array([9., -11., .78])
        response = a.next(p, 10.9, Percept(visible=[close]))
        self.assertEqual(response.label, "abort_pickup")
        self.assertFalse(p.left_item)
        self.assertIsNone(item.holder)
        self.assertNotIn("third_party_pickup", [r["kind"] for r in scene.log])

    def test_bag_lift_requires_the_same_direct_object_evidence_for_any_holder(self):
        for holder in (10, 11):
            scene = world()
            a, p, guard = scene.activities, scene.people[holder], scene.people[5]
            item = a.items[p.home]
            bank = SimpleNamespace(reach={p.model: [.44, 0.]}, grip_height={p.model: .50})
            palms = np.zeros((len(scene.people), 2, 3))
            item.holder = holder
            item.state = "held" if holder == item.owner else "removed"
            item.since = 3.
            p.start("pickup", 1.7, 2.6)
            palms[holder] = item.xyz - [0., 0., item.grip_offset(p, scene.net, bank)]
            palms[holder, :, 2] += .079
            self.assertFalse(a.lifted_bags(palms, bank))
            palms[holder, :, 2] += .002
            raised = a.lifted_bags(palms, bank)
            hips = np.array([np.r_[q.xy, 1.] for q in scene.people])
            a.broadcast(3.3, hips + [0., 0., .65], hips, raised)
            cue, = [v for v in scene.bus.images if v.kind == "taking_bag"]
            self.assertLess(cue.source, 0)
            self.assertIsNone(cue.subject)
            np.testing.assert_allclose(cue.xyz, item.xyz + [0., 0., .081])
            guard.xy = cue.xyz[:2] - [2., 0.]
            head = np.array([np.r_[guard.xy, 1.65]])
            hip = np.array([np.r_[guard.xy, 1.]])
            # 令另一个身体遮住包心。该身体即使是持包人，也不能被射线排除。
            vis = Visibility([], np.zeros((2, 1, 3)), np.full((2, 1, 3), .22))
            transforms = np.tile(np.eye(4), (2, 1, 1, 1))
            for blocked in (True, False):
                transforms[1, 0, :3, 3] = (cue.xyz + head[0]) / 2 if blocked else np.zeros(3)
                vis.update(transforms)
                seen = Sense(scene.cfg, 1).sample(3.3, [guard], head, np.array([[1., 0., 0.]]), hip,
                                                  dog([15., -10.]), scene.bus, vis.clear)[0]
                action = witness(guard, seen, 3.3, scene.net, scene.announce)
                if blocked:
                    self.assertIsNone(action)
                else:
                    self.assertEqual(action.label, "approach_check")
            p.start("going", 4.4)
            self.assertFalse(a.lifted_bags(palms, bank))


class ContactAndResume(unittest.TestCase):
    def test_bag_and_bottle_alignment_cannot_bypass_a_blocked_last_step(self):
        for target in ("bag", "bottle"):
            for obstacle in ("neighbor", "foot", "dog"):
                with self.subTest(target=target, obstacle=obstacle):
                    scene = world()
                    if target == "bag":
                        p = scene.people[9]
                        handle = scene.activities.next
                        goal = handle(p, 0., Percept()).goal.copy()
                        p.xy = goal - [0., .22]
                    else:
                        p = scene.people[15]
                        handle = scene.schedule.next
                        p.bottle_stance = p.xy + [0., .22]
                        p.start("pick_self", 0., 2.5)
                    neighbor = scene.people[0]
                    near = p.xy + [0., .86]
                    if obstacle == "neighbor":
                        neighbor.xy = p.xy + [0., .605]
                        seen = Percept()
                    elif obstacle == "foot":
                        seen = Percept(leg_obstacle=near)
                    else:
                        seen = Percept(dog=dog(near), dog_distance=.86, channel="central")
                    old, covered = p.xy.copy(), p.covered
                    self.assertEqual(handle(p, .1, seen).label, "align_" + target)
                    np.testing.assert_array_equal(p.xy, old)
                    self.assertEqual(p.covered, covered)
                    # 仅限向内动作。背后已贴近时仍允许沿原方向离开。
                    neighbor.xy = old - [0., .60]
                    handle(p, .2, Percept(leg_obstacle=old - [0., .84]))
                    self.assertAlmostEqual(math.dist(p.xy, old), .42*scene.dt)
                    self.assertAlmostEqual(p.covered - covered, .42*scene.dt)

    def test_shoe_resumes_with_full_descent_and_rise_after_late_reflex(self):
        scene = world()
        p = scene.people[13]
        original = scene._choose(p, Percept())
        self.assertEqual(original.label, "shoe")
        scene.time = original.duration - .4
        pressure = Percept(dog=dog(p.xy + [.8, 0.], (-.6, 0.)), channel="pressure",
                           dog_distance=.8, startled=True, ttc=.3)
        self.assertEqual(scene._choose(p, pressure).layer, "reflex")
        for _ in range(17):
            scene.time += scene.dt
            response = scene._choose(p, Percept())
        self.assertEqual(response.label, "shoe")
        self.assertAlmostEqual(response.duration, original.duration)
        self.assertAlmostEqual(p.due - scene.time, original.duration)
        scene.intents[p.index] = response
        down = scene.drives(scene.time + .1)[p.index]
        up = scene.drives(p.due)[p.index]
        self.assertEqual(up.action, "laces")
        self.assertLess(key_frame("laces", down, 0, 142, 0, 0), 26)
        self.assertAlmostEqual(key_frame("laces", up, 0, 142, 0, 0), 142.)
        self.assertEqual(sum(r["kind"] == "shoe" for r in scene.log), 1)
