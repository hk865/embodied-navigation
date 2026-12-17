"""仅用 Isaac Python 的 CPU 版 USD 接口检查步态、地面、顶点和实例隔离。"""

import argparse
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys
import unittest

import numpy as np
from pxr import Usd, UsdGeom, UsdShade

from walker import _assets, create_walker


class WalkerChecks(unittest.TestCase):
    """同一空场景放两位行人，分别验证运动周期与两实例之间的隔离。"""

    @classmethod
    def setUpClass(cls):
        cls.stage = Usd.Stage.CreateInMemory()
        UsdGeom.SetStageMetersPerUnit(cls.stage, 1.0)
        UsdGeom.SetStageUpAxis(cls.stage, "Z")
        cls.first = create_walker(cls.stage, "/World/Walker0", cls.data)
        cls.second = create_walker(cls.stage, "/World/Walker1", cls.data)
        cls.body = UsdGeom.Mesh.Get(cls.stage, "/World/Walker0/Body")
        model, motion = _assets(cls.data)
        source = Usd.Stage.Open(str(model))
        cls.bind = np.array(UsdGeom.Mesh.Get(source, "/Biped_Demo/Body_Mesh").GetPointsAttr().Get())
        cls.results = {
            "usd": Usd.GetVersion(),
            "asset_sha256": {p.name: sha256(p.read_bytes()).hexdigest() for p in (model, motion)},
            "cycle_m": cls.first.cycle_m,
            "vertices": len(cls.bind),
            "triangles": len(cls.first.faces),
        }

    def test_mesh(self):
        """每个面只属于一个已绑定材质的子集，USD 顶点与求交点精确相同。"""
        actor = self.first
        faces = np.array(self.body.GetFaceVertexIndicesAttr().Get()).reshape(-1, 3)
        np.testing.assert_array_equal(actor.mesh()[1], faces)
        groups = UsdShade.MaterialBindingAPI(self.body).GetMaterialBindSubsets()
        assignment = []
        for group in groups:
            self.assertTrue(UsdShade.MaterialBindingAPI(group.GetPrim()).ComputeBoundMaterial()[0])
            assignment.extend(group.GetIndicesAttr().Get())
        np.testing.assert_array_equal(sorted(assignment), np.arange(len(faces)))
        z = 0.013
        heights = []
        for i in range(161):
            actor.set_pose((-14, -9.2 + i * actor.cycle_m / 160, z), np.pi / 2,
                           actor.cycle_m * i / 160 / 1.08, 1.08)
            points, _ = actor.mesh()
            np.testing.assert_array_equal(np.asarray(self.body.GetPointsAttr().Get()), points)
            self.assertEqual(points[:, 2].min(), np.float32(z))
            heights.append(float(points[:, 2].max() - z))
        self.assertTrue(1.7 < min(heights) < max(heights) < 1.9)
        self.results.update(usd_matches_query_samples=len(heights),
                            height_m=[min(heights), max(heights)], material_groups=len(groups))

    def test_pose(self):
        """改变第二个人的方位和世界平移，第一人保持原位。"""
        self.first.set_pose((0, 0, 0), 0, 0.41, 1.08)
        before = self.first.mesh()[0].copy()
        delta = (1.5, -2.5, 0.25)
        self.second.set_pose(delta, np.pi / 2, 0.41, 1.08)
        expected = before[:, (1, 0, 2)] * (-1, 1, 1) + delta
        np.testing.assert_allclose(self.second.mesh()[0], expected, atol=3e-7, rtol=0)
        np.testing.assert_array_equal(np.asarray(self.body.GetPointsAttr().Get()), before)

    def test_stride(self):
        """区分仅平移与真正摆动，记录近地顶点的帧间位移，不能据此声称物理接触。"""
        actor = self.first
        pose = actor.poses.copy()
        seam = float(np.abs(pose[-1] - pose[0]).max())
        self.assertLess(seam, 1e-5)
        self.results.update(seam_max_abs_m=seam, keyframes=len(pose))
        pose[:, :, 2] -= pose[:, :, 2].min(axis=1)[:, None]
        x, y, _ = self.bind.T
        for sign, side in [(1, "left"), (-1, "right")]:
            foot = pose[:, (x * sign > 0) & (y < 0.06)]
            wrist = pose[:, x * sign > 0.71, 0].mean(axis=1)
            stride = foot[:, :, 0].mean(axis=1)
            corr = float(np.corrcoef(stride, wrist)[0, 1])
            lift = float(foot[:, :, 2].min(axis=1).max())
            self.assertLess(corr, -0.5)
            self.assertGreater(lift, 0.04)
            self.assertGreater(float(np.ptp(wrist)), 0.20)
            self.assertGreater(float(np.ptp(stride)), 0.60)
            foot[:, :, 0] += np.linspace(0, actor.cycle_m, len(pose))[:, None]
            low = foot[:, :, 2] < 0.005
            steps = np.linalg.norm(np.diff(foot, axis=0), axis=2)[low[:-1] & low[1:]]
            self.results[side] = dict(foot_swing_m=float(np.ptp(stride)), foot_lift_m=lift,
                                      hand_swing_m=float(np.ptp(wrist)), correlation=corr,
                                      near_ground_delta_m_p50_p95=np.percentile(steps, [50, 95]).tolist())


def plot_stride(actor, mesh, bind, out):
    """绘制同一周期的几何检查图。上方使用三角形正交投影，下方以绑定姿势区分双脚。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.collections import PolyCollection

    plt.rcParams.update({"font.family": ["Noto Sans CJK JP", "sans-serif"]})
    colors = np.zeros((len(actor.faces), 3))
    for group in UsdShade.MaterialBindingAPI(mesh.GetPrim()).GetMaterialBindSubsets():
        material = UsdShade.MaterialBindingAPI(group.GetPrim()).ComputeBoundMaterial()[0]
        shader = UsdShade.Shader.Get(mesh.GetPrim().GetStage(), str(material.GetPath()) + "/Surface")
        colors[np.asarray(group.GetIndicesAttr().Get())] = shader.GetInput("diffuseColor").Get()
    fig = plt.figure(figsize=(12, 8), constrained_layout=True)
    grid = fig.add_gridspec(2, 4, height_ratios=[3, 1])
    fig.suptitle("室内行人步态  /  CPU 蒙皮网格投影与足底高度", fontsize=17)
    for column, frame in enumerate((0, 10, 20, 30)):
        ax = fig.add_subplot(grid[0, column])
        actor.set_pose((0, 0, 0), 1.15, frame / (len(actor.poses) - 1), actor.cycle_m)
        points, faces = actor.mesh()
        tri = points[faces]
        order = np.argsort(tri[:, :, 0].mean(axis=1))
        normals = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
        normals /= np.maximum(np.linalg.norm(normals, axis=1, keepdims=True), 1e-10)
        lighting = np.clip(normals @ [0.60, 0.35, 0.71], 0, 1) * 0.82 + 0.27
        rgb = np.clip(colors * lighting[:, None], 0, 1) ** (1 / 2.2)
        ax.add_collection(PolyCollection(tri[order, :, 1:], facecolors=rgb[order],
                                         edgecolors="none", antialiased=False))
        ax.set(xlim=(-0.56, 0.56), ylim=(-0.02, 1.88), aspect="equal")
        ax.set_axis_off()
        ax.set_title(f"第 {frame} 帧", fontsize=11)
        ax.axhline(0, color="#9ca9b5", lw=1)
    ax = fig.add_subplot(grid[1, :])
    x, y, _ = bind.T
    z = actor.poses[:, :, 2]
    for side, name, color in ((1, "左脚", "#007777"), (-1, "右脚", "#db512a")):
        sole = z[:, (x * side > 0) & (y < 0.06)].min(axis=1)
        ax.plot((sole - z.min(axis=1)) * 100, color=color, label=name, lw=2)
    ax.set(xlim=(0, len(z) - 1), ylim=(-0.2, 8), ylabel="离地高度（厘米）",
           xlabel=f"原片段帧号（全周期 {actor.cycle_m:.3f} 米，按行走距离取样）")
    ax.grid(axis="y", alpha=0.2)
    ax.legend(ncol=2, loc="upper left", frameon=False)
    for edge in ("top", "right", "left"):
        ax.spines[edge].set_visible(False)
    fig.savefig(out, dpi=140)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("--plot", type=Path, help="可选的步态投影图路径")
    args = parser.parse_args()
    WalkerChecks.data = args.data
    suite = unittest.defaultTestLoader.loadTestsFromTestCase(WalkerChecks)
    result = unittest.TextTestRunner().run(suite)
    if not result.wasSuccessful():
        sys.exit(1)
    folder = Path(__file__).resolve().parent

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=folder, text=True).strip()

    files = ["walker.py", "check_walker.py"]
    receipt = dict(
        branch=git("branch", "--show-current"), commit=git("rev-parse", "HEAD"),
        status=git("status", "--short"), tests=result.testsRun, end="passed",
        sources={name: sha256((folder / name).read_bytes()).hexdigest() for name in files},
        scope="CPU 运动学自检，米制 Z 向上，+X 向前，步态时间由恒定速度与累计秒数确定。无物理或传感器输入。",
        report="experiments/livo-isaac-walk/REPORT.md", backup=None,
        command=('"$ISAAC_SIM_ROOT/python.sh" -B experiments/livo-isaac-walk/check_walker.py '
                 '"$PROJECT_DATA_ROOT/embodied-navigation"'),
        **WalkerChecks.results,
    )
    if args.plot:
        plot_stride(WalkerChecks.first, WalkerChecks.body, WalkerChecks.bind, args.plot)
        receipt["command"] += ' --plot "$OUT/' + args.plot.name + '"'
        receipt["plot_sha256"] = sha256(args.plot.read_bytes()).hexdigest()
    print(json.dumps(receipt, indent=2, ensure_ascii=False))
