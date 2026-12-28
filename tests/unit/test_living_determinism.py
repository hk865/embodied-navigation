"""离线确定性复核的输入隔离、时间相位、严格比较与故障边界。"""

import json
from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np

from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.simulation.street.living import determinism as audit, runtime
from embodied_navigation.simulation.street.living.motion import Drive


def _write(path, item):
    path.write_text(json.dumps(item), encoding="utf-8")


def _samples():
    ticks = np.arange(4, 44)
    samples = np.zeros((len(ticks), 11))
    samples[:, 0] = ticks / 200.
    samples[:, 1] = ticks
    samples[:, 4] = 1.
    samples[:, 8] = -ticks
    return ticks, samples


class TestSealedInput(unittest.TestCase):
    def test_input_has_no_actor_state_or_event_dependency(self):
        with TemporaryDirectory() as work:
            runs = Path(work) / "runs/street-game-simulation"
            source = runs / "test"
            site, private, native = source / "config", source / "private", source / "native/capture"
            bank = runs / "bank"
            for folder in (site, private, native, bank / "config"):
                folder.mkdir(parents=True)
            for name in ("living.json", "living_motion.json", "street.json"):
                _write(site / name, {})
            _write(bank / "config/living_motion.json", {})
            _write(bank / "manifest.json", {})
            _write(source / "manifest.json", {})
            ticks, samples = _samples()
            _write(source / "audit.json", dict(stamps={audit.IMU: dict(expected=40, received=40,
                                                                       first_ns=20000000, last_ns=215000000)}))
            with (native / "truth_scoring_stream.jsonl").open("w") as stream:
                for r in samples:
                    stream.write(json.dumps(dict(time=r[0], position=r[1:4].tolist(), quat_wxyz=r[4:8].tolist(),
                                                 velocity=r[8:].tolist(), label="禁止使用")) + "\n")
            np.savez(private / "motion_samples.npz", times=ticks/200.,
                     robot=samples[:, [1, 2, 3, 5, 6, 7, 4]].astype(np.float32))
            _write(private / "facts.json", dict(obstacles=[], sight=[]))
            _write(private / "director.json", dict(props=[], geometry_sha256=sha256_file(private / "facts.json")))
            plan = dict(episode="test", seed=7, population=1, layout="street.json", bank="runs/street-game-simulation/bank",
                        inputs={p.name: sha256_file(p) for p in site.iterdir()})
            _write(private / "plan.json", plan)
            # 不创建任何封存角色、事件、动作帧或评测结果。驱动输入必须能独立构造。
            data = audit._inputs(source, runs, {})
            np.testing.assert_array_equal(data.samples, samples)
            self.assertFalse({"labels", "events", "actors", "joints_q"} & set(vars(data)))
            _write(private / "facts.json", dict(obstacles=[1], sight=[]))
            with self.assertRaisesRegex(ValueError, "几何"):
                audit._inputs(source, runs, {})
            (site / "street.json").write_text("[]")
            with self.assertRaisesRegex(ValueError, "冻结"):
                audit._inputs(source, runs, {})

    def test_bad_grid_and_base_are_rejected(self):
        with TemporaryDirectory() as work:
            path = Path(work) / "truth.jsonl"
            imu = dict(first_ns=20000000, last_ns=30000000, received=3)
            rows = [dict(time=t, position=[0, 0, 1], quat_wxyz=[1, 0, 0, 0], velocity=[0, 0, 0])
                    for t in (.02, .025, .03)]
            pose = np.tile([0., 0., 1., 0., 0., 0., 1.], (3, 1))
            archive = dict(times=np.array([.02, .025, .03]), robot=pose)
            for invalid in (.02, .025001, .03):
                rows[1]["time"] = invalid
                path.write_text("\n".join(map(json.dumps, rows)))
                with self.assertRaisesRegex(ValueError, "物理步"):
                    audit._clock(path, archive, imu, 3)
            rows[1]["time"] = .025
            path.write_text("\n".join(map(json.dumps, rows)))
            pose[1, 1] = .001
            with self.assertRaisesRegex(ValueError, "读回"):
                audit._clock(path, archive, imu, 3)

    def test_source_archive_requires_explicit_recorded_sha(self):
        for name in ("--output", "not-a-sha", "deadbeef", "abcdef"):
            with self.subTest(name=name), self.assertRaisesRegex(ValueError, "SHA"):
                audit._load_engine(None, name, "abcdef0" + "1"*33)


class TestComparison(unittest.TestCase):
    def test_no_rounding_no_sign_substitution_no_truncation(self):
        times = np.array([.1, .2])
        values = np.ones((2, 1, 1, 4), np.float32)
        for value in (np.nextafter(np.float32(1.), np.float32(2.)), -1.):
            replay = values.copy()
            replay[1, 0, 0, 3] = value
            result = audit._compare_array(values, replay, times)
            self.assertFalse(result["exact"])
            self.assertEqual((result["different"], result["first_time_s"]), (1, .2))
            self.assertEqual(result["first_index"], [1, 0, 0, 3])
        self.assertFalse(audit._compare_array(np.zeros(2), -np.zeros(2), times)["exact"])
        self.assertFalse(audit._compare_array(values, values[:1], times)["exact"])
        self.assertFalse(audit._compare_array(values, values.astype(np.float64), times)["exact"])
        with self.assertRaisesRegex(ValueError, "非法数值"):
            audit._compare_array(values, np.full_like(values, np.nan), times)

    def test_event_order_coordinates_and_tail(self):
        event = dict(kind="shoe", sim_time_s=.2, xyz_m=[1., 0., 0.])
        more = dict(event, kind="impact")
        wrong = dict(event, xyz_m=[np.nextafter(1., 0.), 0., 0.])
        self.assertTrue(audit._events([event, more], [event, more])["exact"])
        for sequence in ([more, event], [event], [event, more, more], [wrong, more]):
            result = audit._events([event, more], sequence)
            self.assertFalse(result["exact"])
            self.assertIsNotNone(result["first_index"])

    def test_counters_cannot_hide_behind_identical_frames(self):
        with TemporaryDirectory() as work:
            source = Path(work)
            private = source / "private"
            private.mkdir()
            _write(private / "director.json", dict(actors=[]))
            _write(private / "episode.json", dict(near=[4]))
            (private / "events.jsonl").write_text("")
            frames = dict(times=np.array([.1]), labels=np.array([["greet"]]), root=np.ones((1, 1, 3)))
            np.savez(private / "frames.npz", **frames)
            result = dict(actors=[], frames=frames, events=[], summary=dict(near=[3]), review={}, first_box_physics_tick=None)
            other = source / "other"
            other.mkdir()
            report = audit._verify(source, other, result)
            self.assertFalse(report["exact"])
            self.assertIn("near", report["counters_different"])
            self.assertEqual((private / "events.jsonl").read_text(), "")


class TestPhysicalTiming(unittest.TestCase):
    def test_invalid_window_does_not_create_a_smaller_comparison(self):
        for limits in ((1., 0.), (.11, .19), (.1, np.inf)):
            with self.assertRaises(ValueError):
                audit._window(np.array([.1, .2]), limits)

    def test_phase_and_no_peeking_before_independent_release(self):
        ticks, samples = _samples()
        calls, landed = [], []
        inputs = SimpleNamespace(ticks=ticks, samples=samples, config=dict(decision_hz=10, skin_queue_steps=19),
                                 motion=dict(models={}), box_xyz=np.repeat(ticks[:, None], 3, axis=1))
        zeros = np.zeros(1, int)
        person = SimpleNamespace(appearance=lambda _: {}, velocity=np.zeros(2), label="going", phase_name="tour")
        sense = SimpleNamespace(cone_ticks=zeros, blocks=zeros, acquisitions=zeros, near_ticks=zeros, footing_ticks=zeros)
        activities = SimpleNamespace(landed=lambda xyz, t: landed.append((int(xyz[0]), t)), travel=0., gates=set())
        box = SimpleNamespace(state="held")
        world = SimpleNamespace(people=[person], activities=activities, items={"box": box}, log=[], senses=sense,
                                observed=[SimpleNamespace(channel="central", ttc=1.)], reroutes=0, counters={})

        def decide(_, graph, now, robot, prior, frame, vis):
            calls.append((now, robot.xyz[0], robot.velocity[0], frame.t[0]))
            box.state = "released"
            return [Drive((20.*len(calls), 0., 0.), 0.)]

        def evaluate(t, d):
            return SimpleNamespace(t=np.array([t]), q=np.ones((1, 1, 4)), hulls=np.full((1, 1, 7), t))

        graph = SimpleNamespace(bank=SimpleNamespace(models=[]), rig=SimpleNamespace(parts=["hip"]), evaluate=evaluate)
        engine = SimpleNamespace(_drive=runtime._drive, _robot=runtime._robot, decide_drives=decide)
        init = (world, graph, [Drive((0., 0., 0.), 0.)], evaluate(0., None), None)
        with patch.object(audit, "load_stage", return_value=init):
            result = audit._run(engine, inputs, joint_window=(.2, .2))
        np.testing.assert_allclose(calls, [[.095, 19., -19., 0.], [.195, 39., -39., .195]], rtol=0., atol=1e-15)
        np.testing.assert_array_equal(result["frames"]["root"][:, 0, 0], [1., 21.])
        np.testing.assert_array_equal(result["frames"]["times"], [.1, .2])
        self.assertEqual(result["first_box_physics_tick"], 20)
        np.testing.assert_array_equal(result["window"]["times"], [.2])
        np.testing.assert_allclose(result["window"]["hull_targets"], .2, rtol=0., atol=1e-15)
        self.assertEqual(landed, [(k, k/200.) for k in range(20, 44)])
