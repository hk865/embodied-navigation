"""施救者从常规步行到短跑、制动、蹲伏的动作图条件。"""

from dataclasses import replace
import math
import unittest

import numpy as np

from embodied_navigation.simulation.street.living.citizens import Intent, NpcArchetype
from embodied_navigation.simulation.street.living.motion import Drive, choose_clip
from embodied_navigation.simulation.street.living.perception import Percept, Visual
from embodied_navigation.simulation.street.living.world import response_speed
from living_fixtures import read, world


class RescueMotion(unittest.TestCase):
    def test_flight_is_whitelisted_by_clip(self):
        spec = read("living_motion")
        self.assertLessEqual(set(spec["airborne"]), spec["motions"].keys())
        self.assertEqual(set(spec["airborne"]), {"fall", "left", "right", "back", "run"})

    def test_response_is_conditional_on_need_stamina_and_stopping_distance(self):
        scene = world()
        p = scene.people[7]
        target = p.xy + np.array([8., 0.])
        intent = Intent("approach_aid", target, pace=1.68)
        speed = response_speed(p, intent, target, scene.cfg)
        self.assertGreater(speed, 1.95)
        self.assertEqual(choose_clip(Drive((0., 0., 0.), 0., speed=speed), "brisk"), "run")
        self.assertAlmostEqual(response_speed(p, intent, p.xy + [.9, 0.], scene.cfg), intent.pace)
        for person in [replace(p, energy=.1), replace(p, role=NpcArchetype.ELDER),
                       replace(p, occupied_hands=True), replace(p, detour=target)]:
            self.assertEqual(response_speed(person, intent, target, scene.cfg), intent.pace)
        for mode in ["approach_check", "going", "yield", "blind_cut_in"]:
            self.assertEqual(response_speed(p, replace(intent, label=mode), target, scene.cfg), intent.pace)

    def test_short_run_from_visual_stimulus_requires_actual_displacement(self):
        scene = world()
        p = scene.people[7]
        p.xy, p.yaw = np.array([0., -12.]), 0.
        target = np.array([8., -12., .5])
        stimulus = Percept(visible=[Visual("person_down", 6, target, onset=.1)])
        states = []
        for i in range(48):
            scene.time = .1*(1+i)
            intent = scene._choose(p, stimulus)
            scene.intents[p.index] = intent
            v = scene._policy(p, intent, stimulus)
            old = p.xy
            scene._integrate(p, intent, v, stimulus)
            drive = scene.drives()[p.index]
            self.assertAlmostEqual(drive.speed, math.dist(old, p.xy)/scene.dt)
            states.append(choose_clip(drive, states[-1] if states else None))
        self.assertIn("run", states)
        self.assertIn("bend", states)
        self.assertAlmostEqual(math.dist(p.xy, target[:2]), 1., delta=.25)
