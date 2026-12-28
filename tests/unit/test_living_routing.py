"""独立审计预约、跨街与近距微操。试验场景只用仓库配置和可解析的简化几何。"""

from unittest import TestCase

import numpy as np

from embodied_navigation.simulation.street.living.motion import Drive, key_frame
from embodied_navigation.simulation.street.living.perception import Percept, Robot, Visual
from embodied_navigation.simulation.street.living.steering import Network, steer, sweep_fraction
from living_fixtures import world as district


class ReservationTests(TestCase):
    def check_capacity(self, schedule):
        all_ids = []
        for slots in (schedule.slots, schedule.in_transit):
            for key, users in slots.items():
                self.assertLessEqual(len(users), schedule.net.points[key].capacity)
                for index in users:
                    self.assertEqual(schedule.people[index].reservation, key)
                all_ids.extend(users)
        self.assertEqual(len(all_ids), len(set(all_ids)))

    def test_owner_and_return_bag_keep_priority_under_pressure(self):
        world = district(n=100)
        schedule = world.schedule
        for p in world.people:
            if p.assignment not in ("owner", "return_bag"):
                schedule.initial(p, 0.)
        self.check_capacity(schedule)
        for p in world.people:
            if p.assignment in ("owner", "return_bag"):
                self.assertEqual(schedule.slots[p.home], [p.index])

    def test_forced_departure_waits_for_a_free_slot_in_order(self):
        world = district(n=100)
        schedule = world.schedule
        target = world.layout["departures"]["owner"]
        count = world.net.points[target].capacity
        group = world.people[25:]
        for i, p in enumerate(group):
            admitted = schedule.reserve(p, target)
            p.start("going", 0.)
            self.assertEqual(admitted, i < count)
        self.assertEqual(schedule.next(group[count], .1, Percept()).label, "waiting")
        schedule.release(group[0])
        self.assertEqual(schedule.next(group[count+1], .2, Percept()).label, "waiting")
        schedule.next(group[count], .2, Percept())
        self.assertIn(group[count].index, schedule.slots[target])
        self.check_capacity(schedule)

    def test_busy_rest_point_reopens_after_recovery_but_never_closes_in_control(self):
        world = district(layout="ward")
        senior, walker = world.people[6], world.people[15]
        self.assertFalse(world.schedule.reserve(walker, senior.home))
        self.assertFalse(world.schedule.slots[senior.home])
        world.activities.gates.add("fall")
        self.assertEqual(world.activities.next(senior, 0., Percept()).label, "fallen")
        self.assertFalse(world.schedule.reserve(walker, senior.home))
        world.activities.next(senior, senior.due, Percept())
        self.assertTrue(world.schedule.reserve(walker, senior.home))
        self.check_capacity(world.schedule)
        control = district(episode=2, layout="ward")
        self.assertTrue(control.schedule.reserve(control.people[15], senior.home))

    def test_observer_looks_between_visible_owner_and_bag_without_peeking(self):
        world = district()
        observer, owner = world.people[10], world.people[11]
        observer.xy = np.zeros(2)
        bag = Visual("bag", -2, np.array([-2., .45, .7]), owner.index)
        nearby = Visual("attendant", owner.index, np.array([-2., -.45, 1.]), owner.index)
        seen = Percept(visible=[bag, nearby])
        look = world.activities.next(observer, 0., seen)
        self.assertAlmostEqual(look.focus, np.pi)
        self.assertLess(look.face, look.focus)
        self.assertTrue(observer.saw_owner)
        owner.xy = np.array([9., -8.])
        hidden = world.activities.next(observer, 8., Percept(visible=[bag]))
        self.assertAlmostEqual(hidden.focus, hidden.face)
        self.assertFalse(observer.left_item)
        self.assertEqual(hidden.label, "browse_bench")
        far = Visual("attendant", owner.index, np.array([-2., -2.20, 1.]), owner.index)
        world.activities.next(observer, 8.1, Percept(visible=[bag, far]))
        self.assertTrue(observer.left_item)
        self.assertEqual(observer.first_unattended, 8.1)
        self.assertNotEqual(observer.phase_name, "scout")

    def test_full_crossing_queues_do_not_lock_both_banks(self):
        world = district(n=24)
        schedule = world.schedule
        first = []
        for key, people in (("east_n", world.people[2:5]), ("east_s", world.people[6:9])):
            for i, p in enumerate(people):
                p.xy = world.net.crosswalk_goal(key, rank=i)
                schedule.reserve(p, key)
                p.start("check_traffic", 0.)
            first.append(people[0])
            self.assertEqual(len(schedule.slots[key]), world.net.points[key].capacity)
        for p in first:
            step = schedule.next(p, 11., Percept())
            self.assertEqual(step.label, "crossing")
            self.assertIn(p.index, schedule.in_transit[p.reservation])
            self.assertNotIn(p.index, schedule.slots[p.reservation])
        self.check_capacity(schedule)


class CrosswalkTests(TestCase):
    def setUp(self):
        self.world = district()
        self.schedule = self.world.schedule

    def begin(self, p, xy, target):
        p.xy = np.asarray(xy, float)
        p.start("going", 0.)
        self.assertTrue(self.schedule.reserve(p, target))
        return self.schedule.next(p, 0., Percept())

    def test_crossing_preserves_the_original_plan_in_both_directions(self):
        for who, source, start, goal in ((0, "zebra_n", [5.1, .15], "window"),
                                         (8, "zebra_s", [6.8, -11.2], "market")):
            with self.subTest(source=source):
                p = self.world.people[who]
                step = self.begin(p, start, goal)
                self.assertEqual(p.reservation, source)
                self.assertEqual(p.next_point, goal)
                self.assertEqual(self.world.net.bank(p.xy), self.world.net.bank(step.goal))
                p.xy = step.goal
                self.assertEqual(self.schedule.next(p, 1., Percept()).label, "check_traffic")
                for t, ttc in ((9.9, 6.), (10., 2.8), (17., 6.), (19., 6.)):
                    self.assertEqual(self.schedule.next(p, t, Percept(ttc=ttc)).label, "check_traffic")
                on_green = self.schedule.next(p, 29.1, Percept())
                self.assertEqual(on_green.label, "crossing")
                self.assertEqual(p.reservation, self.schedule.opposite[source])
                # 获准时若被阻塞，未进入车道就切换为黄灯，还要等待下一次绿灯。
                self.assertEqual(self.schedule.next(p, 36.2, Percept()).label, "check_traffic")
                self.assertEqual(self.schedule.next(p, 48.1, Percept()).label, "crossing")
                p.xy = (p.xy + on_green.goal) * .5
                self.assertEqual(self.schedule.next(p, 55., Percept()).label, "crossing")
                p.xy = on_green.goal
                self.assertEqual(self.schedule.next(p, 56., Percept()).label, "going")
                self.assertEqual(p.reservation, goal)
                self.assertTrue(all(p.index not in ids for ids in self.schedule.in_transit.values()))

    def test_group_queues_together_and_does_not_turn_back_after_arrival(self):
        a, b = self.world.people[16:18]
        first = self.begin(a, [17.8, .34], "south_east")
        second = self.begin(b, [18.6, .34], "south_east")
        self.assertEqual(a.reservation, b.reservation)
        self.assertGreaterEqual(np.linalg.norm(first.goal - second.goal), .64)
        a.xy, b.xy = first.goal, second.goal
        for p in (a, b):
            self.schedule.next(p, 1., Percept())
        across = self.schedule.next(a, 11., Percept())
        self.assertEqual(across.label, "crossing")
        advance = self.schedule.next(b, 11., Percept())
        self.assertEqual(advance.label, "going")
        np.testing.assert_allclose(advance.goal, first.goal)
        b.xy = advance.goal
        self.assertEqual(self.schedule.next(b, 12., Percept()).label, "crossing")
        a.xy = across.goal
        self.schedule.next(a, 15., Percept())
        self.assertEqual(a.reservation, "south_east")

    def test_same_bank_stays_local_and_blind_cut_in_does_not_get_a_green(self):
        p = self.world.people[0]
        self.begin(p, [5., .1], "market")
        self.assertEqual(p.reservation, "market")
        self.world.activities.gates.add("blind")
        phone = self.world.people[1]
        self.world.activities.next(phone, .8, Percept())
        intent = self.schedule.next(phone, .8, Percept())
        self.assertEqual(intent.label, "crossing")
        self.assertEqual(phone.reservation, self.world.layout["departures"]["blind"])
        self.assertNotIn("crossing", [r["kind"] for r in self.world.log])
        self.assertIn("blind_cut_in", [r["kind"] for r in self.world.log])

    def test_distracted_walkers_still_check_the_light_after_a_retreat(self):
        world = district(n=24)
        p = world.people[18]
        self.assertTrue(p.phone_active)
        self.assertEqual(p.assignment, "cross")
        approaching = world.schedule.next(p, 0., Percept())
        self.assertEqual(p.reservation, "west_s")
        p.xy = approaching.goal
        for t in (1., 9.9):
            self.assertEqual(world.schedule.next(p, t, Percept()).label, "check_traffic")
        self.assertEqual(world.schedule.next(p, 10.1, Percept(ttc=1.5)).label, "check_traffic")
        forward = world.schedule.next(p, 11., Percept())
        self.assertEqual(forward.label, "crossing")
        p.xy = (approaching.goal + forward.goal) * .5
        self.assertEqual(world.schedule.next(p, 12., Percept()).label, "crossing")
        p.xy = approaching.goal
        self.assertEqual(world.schedule.next(p, 17.1, Percept()).label, "check_traffic")
        self.assertEqual(world.schedule.next(p, 29.1, Percept()).label, "crossing")

    def test_entry_must_stay_green_until_the_foot_lands(self):
        p = self.world.people[0]
        goal = self.begin(p, [5.1, .15], "window").goal
        p.xy = goal
        self.schedule.next(p, 1., Percept())
        self.assertTrue(self.schedule.green(16.995))
        self.assertEqual(self.schedule.next(p, 16.995, Percept()).label, "check_traffic")
        self.assertEqual(self.schedule.next(p, 29.1, Percept()).label, "crossing")
        p.xy = goal + [2., 0.]
        self.assertEqual(self.schedule.next(p, 30., Percept()).label, "going")
        self.assertIn(p.index, self.schedule.slots["zebra_n"])
        self.assertNotIn(p.index, self.schedule.in_transit["zebra_s"])

    def test_arrivals_cannot_wait_on_the_crosswalk_for_their_next_trip(self):
        for i, y, bank in ((0, -4.1, 1), (8, -5.2, -1)):
            intent = self.begin(self.world.people[i], [18.6, y], "east_end")
            self.assertEqual(self.world.net.bank(intent.goal), bank)
            self.assertTrue(self.world.net.free(intent.goal))
            self.assertTrue(abs(intent.goal[0] - 18.1) >= 1.1 or
                            self.world.net.bank(intent.goal, -1.4) == bank)

    def test_drop_requires_impact_before_bystanders_can_alert_other_pedestrians(self):
        world = district(episode=1, n=24)
        carrier, guard, tourist = (world.people[i] for i in (12, 7, 8))
        world.activities.gates.add("drop")
        world.activities.next(carrier, 0., Percept())
        world.activities.next(carrier, 1.6, Percept())
        hips = np.array([np.r_[p.xy, 1.] for p in world.people])
        location = guard.xy + [1., 0.]

        def broadcast(t):
            world.time = t
            world.bus.begin(t)
            world.activities.broadcast(t, hips + [0., 0., .65], hips)
            return {cue.kind: cue for cue in world.bus.images}

        self.assertNotIn("box_down", broadcast(1.6))
        world.activities.landed(np.r_[location, .49], 2.)
        cues = broadcast(2.)
        self.assertNotIn("gather", cues)
        answer = world._choose(guard, Percept(visible=[cues["box_down"]]))
        self.assertEqual(answer.label, "kneel_check")
        self.assertEqual(world.log[-1]["kind"], "inspect_object")
        group = broadcast(2.1)["gather"]
        self.assertEqual(group.source, guard.index)
        glance = world._choose(tourist, Percept(visible=[group]))
        self.assertEqual(glance.label, "rubberneck")
        self.assertIsNone(tourist.incident)
        self.assertNotIn("assistance", [row["kind"] for row in world.log])

    def test_ward_has_no_imaginary_signal(self):
        world = district(layout="ward")
        person = world.people[0]
        person.xy = np.array([1., 1.])
        world.schedule.reserve(person, "door")
        person.start("going", 0.)
        step = world.schedule.next(person, .1, Percept())
        self.assertEqual(step.label, "going")
        np.testing.assert_array_equal(step.goal, world.net.points["door"].xy)


class PassingTests(TestCase):
    def test_guard_relocates_only_in_a_narrow_gap(self):
        layout = district(layout="ward").layout
        walls = [[[-2., -1., 0.], [-.4, 0., 2.]], [[.4, 0., 0.], [2., 1., 2.]]]
        graph = Network(layout, walls)
        open_space = np.array([5., -.8])
        np.testing.assert_array_equal(graph.duty_origin(open_space), open_space)
        original = np.zeros(2)
        target = graph.duty_origin(original)
        self.assertGreater(np.linalg.norm(target), .64)
        self.assertLess(np.linalg.norm(target), 1.6)
        self.assertTrue(graph.free(target, .7))
        self.assertTrue(graph.connects(original, target[None])[0])

    def test_near_foot_is_an_obstacle_without_identity(self):
        world = district()
        p = world.people[0]
        p.xy = np.array([0., 0.])
        goal = np.array([2., 0.])
        dog = Robot(np.array([.86, 0., .4]), np.zeros(3), 0.)
        known = Percept(dog=dog)
        near = Percept(leg_obstacle=dog.xyz[:2])
        moving = [steer(p, world.people, seen, goal, 1., world.net, .1, [])
                  for seen in (Percept(), known, near)]
        self.assertGreater(moving[0][0], moving[1][0])
        self.assertGreater(moving[0][0], moving[2][0])
        self.assertIsNone(near.dog)
        self.assertFalse(near.startled)

    def test_meeting_in_a_narrow_lane_uses_only_perceived_neighbors(self):
        world = district()
        first, second = world.people[0:2]
        first.xy = np.array([.70, 0.])
        second.xy = np.zeros(2)
        second.label = "going"
        second.blocked = 3.2
        target = np.array([3., 0.])
        steer(second, world.people, Percept(), target, 1., world.net, .1, [])
        self.assertIsNone(second.detour)
        steer(second, world.people, Percept(neighbors=[first.index]), target, 1., world.net, .1, [])
        self.assertIsNotNone(second.detour)
        self.assertTrue(world.net.connects(second.xy, second.detour[None])[0])
        self.assertGreater(np.linalg.norm(second.detour - first.xy), np.linalg.norm(first.xy - second.xy))

    def test_cornered_partner_can_be_helped_by_the_other_walker_backing_out(self):
        world = district()
        walker, other = world.people[:2]
        edge = world.net.top - .48
        wall = [[[-1.40, edge + .43, 0.], [-.26, edge + .86, 2.]]]
        net = Network(world.layout, wall)
        walker.xy = np.array([0., edge])
        other.xy = walker.xy + [.36, .48]
        walker.label = "going"
        walker.target = np.array([2., edge])
        seen = Percept(neighbors=[other.index])
        walker.blocked = 3.1
        steer(walker, world.people, seen, walker.target, 1., net, .1, [])
        self.assertIsNone(walker.detour)
        walker.blocked = 3.5
        step = steer(walker, world.people, seen, walker.target, 1., net, .1, [])
        self.assertIsNotNone(walker.detour)
        self.assertEqual(walker.detour[1], edge)
        self.assertLess(walker.detour[0], walker.xy[0])
        self.assertTrue(net.connects(walker.xy, walker.detour[None])[0])
        self.assertLess(step[0], 0.)
        self.assertGreaterEqual(step[1], 0.)
        self.assertLessEqual(np.linalg.norm(step), .23 + 1.e-10)
        self.assertGreater(np.linalg.norm(walker.xy + .1 * step - other.xy), .6)

    def test_busy_curb_does_not_trap_a_pedestrian_already_on_the_road(self):
        world = district()
        p = world.people[0]
        p.xy = np.array([1., world.net.bottom + .48])
        p.label = "going"
        p.target = np.array([1., -3.55])
        step = steer(p, world.people, Percept(), p.target, p.speed, world.net, .1, [])
        self.assertGreater(step[1], 0.)

    def test_close_range_braking_preserves_sideways_motion(self):
        world = district()
        p = world.people[0]
        p.xy = np.zeros(2)
        p.label = "going"
        p.target = np.array([1., .4])
        dog = Robot(np.array([.84, 0., .42]), np.zeros(3), 0.)
        v = steer(p, world.people, Percept(dog=dog), p.target, p.speed, world.net, .1, [])
        self.assertLessEqual(v[0], 1.e-8)
        self.assertGreater(abs(v[1]), .01)

    def test_seat_exit_waits_for_person_and_foot_in_the_landing_area(self):
        world = district()
        seat = world.net.points["far_bench"]
        person, passer = world.people[9], world.people[0]
        person.hold_origin = seat.xy + [0., -.88]
        person.xy = seat.xy + [0., -.10]
        person.start("seated", 0., 9.)
        person.label = "seated"
        start = person.xy.copy()
        passer.xy = person.hold_origin + [.18, -.10]

        def frame(t, seen):
            intent = world.schedule.chair(person, seat, t, seen=seen)
            drive = Drive((*person.xy, 0.), person.yaw, action=intent.pose,
                          elapsed=t - person.label_since, duration=intent.duration)
            return key_frame("chair", drive, 0, 243, 0., 0.)

        # 原定在九秒时站稳。有人挡住双脚位置时，骨架留在坐姿，根也不移动。
        for t in np.arange(7.4, 9.6, .1):
            self.assertLessEqual(frame(t, Percept()), 196.)
            np.testing.assert_allclose(person.xy, start)
        passer.xy = seat.xy + [3., 0.]
        foot = Percept(leg_obstacle=person.hold_origin + [0., -.35])
        self.assertLessEqual(frame(9.6, foot), 196.)
        np.testing.assert_allclose(person.xy, start)
        due = person.due
        for t in np.arange(9.7, due + .1, .1):
            before = person.xy.copy()
            frame(t, Percept())
            self.assertLessEqual(np.linalg.norm(person.xy - before), .07)
        np.testing.assert_allclose(person.xy, person.hold_origin, atol=1.e-7)

    def test_projected_transit_never_targets_the_carriageway_behind_a_parked_car(self):
        layout = district().layout
        graph = Network(layout, [[[-13.7, -8.42, .3], [-8.66, -5.56, 2.5]]])
        for rank in (-.5, .5, 1.):
            goal = graph.walkway_point("west_chat", -1, rank)
            self.assertIsNotNone(goal)
            self.assertEqual(graph.bank(goal), -1)
            self.assertTrue(graph.free(goal))
            path = graph.route(np.array([-10., -12.]), goal)
            self.assertTrue(path)
            self.assertTrue(all(graph.bank(point, .48) == -1 for point in path))

    def test_swept_steps_remain_separated_without_crossing_the_wall(self):
        # 圆盘相距六十厘米以上，随机方向在一步内相交，验证整个平移段。
        start = np.array([[i * .65, j * .71] for i in range(6) for j in range(4)])
        rng = np.random.default_rng(42)
        for _ in range(18):
            motion = rng.uniform(-.16, .16, size=start.shape)
            accepted = sweep_fraction(start, motion)
            self.assertTrue(np.all((accepted >= 0) & (accepted <= 1)))
            for t in (.15, .5, 1.):
                x = start + t * accepted[:, None] * motion
                spacing = np.linalg.norm(x[:, None] - x[None], axis=-1)
                self.assertGreaterEqual(np.min(spacing + np.eye(len(start))), .6 - 1.e-10)
