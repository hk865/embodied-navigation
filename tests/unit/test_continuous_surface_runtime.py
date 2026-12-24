"""独立包导入、冻结地图验收、长支廊回退与采集配置的一致性。"""

from dataclasses import dataclass, replace
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.localization_mapping.continuous_surface import (
    CausalFeedback, FrozenSurface, Observation, Rays, TrackingPair,
)
from embodied_navigation.localization_mapping.continuous_surface.constraints import read_guard
from embodied_navigation.localization_mapping.continuous_surface.geometry import beam_measurements
from embodied_navigation.localization_mapping.surface_trust import SurfaceTrust
from embodied_navigation.simulation.dynanav.capture.publishing import publishing_options
from embodied_navigation.simulation.dynanav.capture_go2_rgbd import capture_steps, parse_config


_ROOT = Path(__file__).resolve().parents[2]


class _Wall:
    """解析求交三段平行廊道的端墙，用于可复现的独立留出束验收。"""

    def __init__(self, mesh):
        self.mesh = mesh

    def cast(self, pose, dirs, origins=None):
        """每条通道宽两米。相机共享光心，激光逐束给出原点。"""
        if origins is None:
            origins = np.zeros_like(dirs)
        origin = origins @ pose[:3, :3].T + pose[:3, 3]
        world = dirs @ pose[:3, :3].T
        return self.trace(origin, world)

    def trace(self, origin, world):
        """求从不同相机原点出发的非归一化视线首交。"""
        depth = (2. - origin[:, 0]) / world[:, 0]
        rows = origin[:, 1] + depth * world[:, 1]
        nearest = np.rint(rows / 3.).astype(int)
        hit = (abs(rows - 3. * nearest) < 1.) & (nearest >= 0) & (nearest < 3) & (depth > 0)
        return np.where(hit, depth, 0.), np.where(hit, nearest, -1), None


def _map(folder):
    normal = np.tile([1., 0., 0.], (3, 1))
    center = np.array([[2., i * 3., 0.] for i in range(3)])
    triangle = np.array([[0., -2., -2.], [0., 2., -2.], [0., 0., 2.]])
    vertices = (triangle + center[:, None, :]).reshape(9, 3)
    np.savez(folder / "physical.npz", vertices=vertices, faces=np.arange(9).reshape(3, 3),
             colors=np.zeros((9, 3), np.uint8))
    np.savez(folder / "support.npz", tile=np.arange(3), use=np.ones(3, bool), normal=normal,
             offset_sigma=np.full(3, .01), spread=np.full(3, .01), axis=normal, center=center,
             radius=np.ones(3), scatter=np.tile(np.eye(3), (3, 1, 1)), hits=[18, 22, 25],
             tile_frames=[[0, 7], [1, 7], [2, 7]])
    np.savez(folder / "layers.npz", first=np.ones(3, bool), front=[6, 0, 0],
             confirmed_transmission=np.array([0, 1, 0], bool),
             confirmed_reflection=np.array([0, 0, 1], bool))
    meta = {k: sha256_file(folder / (k + ".npz")) for k in ("support", "layers")}
    meta["revision"] = folder.name + "-" + sha256_file(folder / "physical.npz")
    (folder / "layers.json").write_text(json.dumps(meta))
    return FrozenSurface(folder, raycaster=_Wall)


def _rays(distance, ring):
    yz = np.linspace(-.22, .22, 64)
    points = np.column_stack([np.full(64, distance), yz, yz[::-1]])
    origins = np.zeros_like(points)
    return Rays(points, origins, *beam_measurements(points, origins), np.arange(64) + ring * 64,
                np.linspace(-.75, .15, 64), np.full(64, ring))


@dataclass(frozen=True)
class _Analysis:
    """固定仅可观平移的保护器回执，隔离外部分支，实现可复核的输入。"""

    eigenvalues: np.ndarray
    eigenvectors: np.ndarray
    weak_basis_Uw: np.ndarray
    observable_basis_Vf: np.ndarray
    is_degenerate: bool = True
    early_stopped: bool = False
    scale_l0_m: float = 1.


def _select(jac, delta, variance, config, *, prev_degenerate):
    eye = np.eye(6)
    status = _Analysis(np.array([0., 0., 0., 100., 100., 100.]), eye, eye[:, :3], eye[:, 3:])
    return np.ones(len(delta), bool), status


def _measurement():
    return Observation(100, np.eye(4), np.eye(4), None, _rays(2.012, 1), _rays(2.012, 2), "ready", 3, 4)


class RuntimeTests(unittest.TestCase):
    """覆盖独立定位包和控制链的确定性约束。"""

    def test_import_only_from_src(self):
        """新进程不得靠同名实验模块、智能体、消息中间件或渲染库补依赖。"""
        code = """
from importlib import import_module
import pkgutil
from pathlib import Path
import sys

from embodied_navigation.localization_mapping import continuous_surface as package
root = Path(package.__file__).resolve().parent
for info in pkgutil.iter_modules(package.__path__):
    module = import_module(package.__name__ + "." + info.name)
    assert Path(module.__file__).resolve().parent == root
for name, module in sys.modules.items():
    assert not name.startswith(("embodied_navigation.agent", "rclpy", "isaacsim", "embreex", "torch")), name
    assert "experiments" not in Path(getattr(module, "__file__", "") or "").parts, name
"""
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-B", "-c", code], check=True, cwd=tmp,
                           env=dict(os.environ, PYTHONPATH=str(_ROOT / "src")))

    def test_replay_without_neighbor_experiments(self):
        """复访回放与惯性对照也只需本目录和公共包，不加载两套重建脚本。"""
        roots = [_ROOT / "src", _ROOT / "experiments/continuous-surface-feedback"]
        with tempfile.TemporaryDirectory() as tmp:
            subprocess.run([sys.executable, "-B", "-c",
                            "import replay_feedback, inertial_prediction, online_prediction"],
                           check=True, cwd=tmp, env=dict(os.environ, PYTHONPATH=os.pathsep.join(map(str, roots))))

    def test_descriptor_host_and_revisit_barrier(self):
        """实体、玻璃和镜面都有完美匹配时只用实体。回访视线受阻时也不能用旧资格。"""
        with patch.object(sys, "path", [str(_ROOT / "experiments/continuous-surface-feedback"), *sys.path]):
            from descriptor_recovery import Descriptors

        with tempfile.TemporaryDirectory() as tmp:
            surface = _map(Path(tmp))
            pose = np.eye(4)
            pose[:3, :3] = np.roll(np.eye(3), 1, axis=0)
            flow = SimpleNamespace(camera=PinholeCamera(20., 20., 10., 10.))
            library = SimpleNamespace(poses=pose[None], flow=flow, read=lambda _: None, surface=surface)
            obs = replace(_measurement(), image=np.zeros((20, 80, 3), np.uint8))
            matcher = Descriptors(library)
            pixels = np.array([[10., 10.], [15., 10.], [40., 10.], [70., 10.]])
            features = np.eye(4, dtype=np.float32)
            with patch.object(matcher, "extract", return_value=(pixels, features)):
                np.testing.assert_array_equal(matcher.host(0)[2], [0, 0])
                matches, _ = matcher.gather(obs, pose, "single")
                np.testing.assert_array_equal(matches, pixels[:2])
                # 两条回访视线均在到达旧宿主前先遇到镜面。
                mirror = (np.full(2, .5), np.full(2, 2), None)
                with patch.object(surface.bvh, "trace", return_value=mirror):
                    self.assertIsNone(matcher.gather(obs, pose, "many"))

    def test_frozen_geometry_and_independent_beams(self):
        """只有实体产出强锚，三类物理面均参与点面匹配。反向留出束可以否决更新。"""
        guard = SimpleNamespace(DegeneracyGuardConfig=object, dalio_incremental_select=_select)
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "models" / "corridor-wing"
            folder.mkdir(parents=True)
            surface = _map(folder)
            surface = FrozenSurface.from_revision(tmp, surface.revision, raycaster=_Wall)
            with self.assertRaisesRegex(ValueError, "版本"):
                FrozenSurface.from_revision(tmp, "../" + surface.revision, raycaster=_Wall)
            with self.assertRaisesRegex(ValueError, "已发生变化"):
                FrozenSurface.from_revision(tmp, folder.name + "-" + "0" * 64, raycaster=_Wall)
            face = surface.trust_for_faces(np.array([0, 1, 2, -1]))
            np.testing.assert_array_equal(face, list(SurfaceTrust))
            self.assertFalse(face.flags.writeable)
            for tile, trust in enumerate(list(SurfaceTrust)[:3]):
                elem, patches = surface.bind_tile(tile, [15], [7], [[2., tile * 3., 0.]])
                self.assertIs(elem.trust, trust)
                self.assertEqual(len(patches), int(trust.can_anchor))
                pose = np.eye(4)
                pose[1, 3] = tile * 3.
                self.assertEqual(len(surface.match(pose, _rays(2., 1)).delta), 64)
            # 相同宿主标签下，前方的镜面、透射、漏交和远层都应拒绝。
            origin = np.zeros((5, 3))
            origin[:, 1] = [0., 3., 6., 9., 0.]
            targets = origin.copy()
            targets[:, 0] = [2., 4., 4., 2., 4.]
            anchors = surface.visual_anchors(np.zeros(5, dtype=int), origin, targets)
            np.testing.assert_array_equal(anchors, [True, False, False, False, False])
            self.assertFalse(anchors.flags.writeable)
            obs = _measurement()
            estimator = CausalFeedback(surface, guard)
            proposal, accepted = estimator.update(obs)
            self.assertTrue(accepted.applied)
            self.assertLess(accepted.after, accepted.before)
            self.assertEqual(accepted.cut, 3)
            self.assertAlmostEqual(proposal[0, 3], -.012, delta=.001)
            np.testing.assert_array_equal(obs.native, np.eye(4))
            with self.assertRaises(ValueError):
                estimator.update(obs)
            with self.assertRaises(ValueError):
                estimator.update(replace(obs, stamp_ns=110, max_event=5))
            rejected = CausalFeedback(surface, guard)
            unchanged, decision = rejected.update(replace(obs, check=_rays(1.988, 2)))
            self.assertEqual(decision.state, "worse")
            self.assertFalse(decision.applied)
            np.testing.assert_array_equal(unchanged, obs.native)
            (folder / "layers.npz").write_bytes(b"")
            with self.assertRaisesRegex(ValueError, "光学层"):
                FrozenSurface(folder, raycaster=_Wall)
            with self.assertRaisesRegex(ValueError, "摘要"):
                read_guard(folder / "layers.json")

    def test_two_branches_recover_in_fixed_map_frame(self):
        """依次走入无支撑支廊、返回主廊、转入另一支廊，起点换系与高频配对不跳变。"""
        initial = np.eye(4)
        initial[:3, :3] = Rotation.from_euler("z", .6).as_matrix()
        initial[:3, 3] = [5., -3., 0.]
        pair = TrackingPair(initial)
        samples = np.array([0., 0., 0., 0., 0., 9.81])
        frame = 0
        for supported, length, heading in ((True, 6, 0.), (False, 219, .0), (True, 13, .4),
                                            (False, 351, .4), (True, 12, -.2)):
            weights = []
            for _ in range(length):
                stamp = frame * 100_000_000
                native = np.eye(4)
                native[:3, :3] = Rotation.from_euler("z", heading).as_matrix()
                native[0, 3] = frame * .02
                physical = initial @ native
                corrected = physical.copy()
                corrected[:3, 3] += [.02, -.01, .004]
                anchor, weight = pair.correct(stamp, stamp, native, corrected, supported)
                weights.append(weight)
                np.testing.assert_allclose(anchor[:3, 3], physical[:3, 3] + weight * np.array([.02, -.01, .004]))
                for tick in range(stamp, stamp + 100_000_000, 5_000_000):
                    status, predicted = pair.predict(tick, samples, tick)
                    if frame:
                        self.assertEqual(status, "ready")
                        self.assertTrue(np.isfinite(predicted).all())
                frame += 1
            if supported:
                self.assertTrue(np.all(np.diff(weights) >= 0))
                self.assertEqual(weights[-1], 1.)
            else:
                self.assertTrue(np.all(np.diff(weights) <= 0))
                self.assertEqual(weights[:5], [1.] * 5)
                self.assertEqual(weights[14:], [0.] * (length - 14))
                np.testing.assert_allclose(predicted[1], initial @ predicted[0], atol=1.e-8)
            self.assertLessEqual(np.max(np.abs(np.diff(weights))), .15)

    def test_frozen_capture_beats_legacy_environment(self):
        """固定运行配置优先，两参数启动与旧探针保持兼容。"""
        legacy = dict(DYNANAV_RECORD_RELIABLE="1", DYNANAV_RTX_COMPLETE_SCAN="1",
                      DYNANAV_PUBLISH_TRACE="1", PROBE_STEPS="99", DYNANAV_EXPERIMENT="missing.json")
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, legacy):
            profile = {"duration_s": .01, "reliable_source_writers": False,
                       "rtx_complete_scan": False, "publish_trace": False}
            (Path(tmp) / "experiment.json").write_text(json.dumps(profile))
            cfg = parse_config(["capture", tmp, "scene.usd"])
            self.assertEqual(cfg.experiment, profile)
            self.assertEqual(list(capture_steps(cfg.experiment)), [0, 1])
            self.assertTrue(all(publishing_options({}).values()))
            self.assertFalse(any(publishing_options(profile).values()))
            for key in publishing_options({}):
                with self.assertRaises(ValueError):
                    publishing_options({key: "false"})
