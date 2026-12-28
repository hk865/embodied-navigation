"""独立审计预约、跨街与近距微操。试验场景只用仓库配置和可解析的简化几何。"""

from unittest import TestCase

import numpy as np

from embodied_navigation.common.runtime_io import load_json
from embodied_navigation.project import project_root
from embodied_navigation.simulation.street.living.perception import Percept, Robot
from embodied_navigation.simulation.street.living.steering import Network, steer, sweep_fraction
from embodied_navigation.simulation.street.living.world import LivingWorld


def district(people=18, layout="boulevard"):
    directory = project_root() / "configs/simulation/street"
    config = load_json(directory / "living.json")
    return LivingWorld(config, load_json(directory / (layout + ".json")),
                       load_json(directory / "living_motion.json"), "living_patrol_full_loop", people, 41, [])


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
        world = district(people=100)
        schedule = world.schedule
        for p in world.people:
            if p.assignment not in ("owner", "return_bag"):
                schedule.initial(p, 0.)
        self.check_capacity(schedule)
        for p in world.people:
            if p.assignment in ("owner", "return_bag"):
                self.assertEqual(schedule.slots[p.home], [p.index])

    def test_forced_departure_waits_for_a_free_slot_in_order(self):
        world = district(people=100)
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

    def test_full_crossing_queues_do_not_lock_both_banks(self):
        world = district(people=24)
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
