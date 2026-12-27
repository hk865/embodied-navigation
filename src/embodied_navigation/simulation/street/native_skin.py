"""在独立 OpenUSD 进程准备骨骼渲染队列和私有表面取样。"""

import os
import subprocess

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import project_root


def reference_surface(cast):
    """只在独立的 OpenUSD 解释器读取已核验的原生层。取局部表面，绝不按预定动作时刻推断物体位置。"""
    from pxr import Usd, UsdGeom, UsdSkel
    from .rigging import Skin

    stage = Usd.Stage.Open(str(cast))
    if not stage or stage.GetCompositionErrors():
        raise RuntimeError("原生动作层依赖不完整")
    prop = stage.GetPrimAtPath("/Parcel")
    if prop:
        mesh = next(UsdGeom.Mesh(p) for p in Usd.PrimRange(prop) if p.IsA(UsdGeom.Mesh))
        points = np.asarray(mesh.GetPointsAttr().Get())
        world = np.asarray(mesh.ComputeLocalToWorldTransform(0))
        rigid = np.asarray(UsdGeom.Xformable(prop).ComputeLocalToWorldTransform(0))
        relative = world @ np.linalg.inv(rigid)
        return points @ relative[:3, :3] + relative[3, :3]
    visitor = stage.GetPrimAtPath("/Players/Visitor")
    body = Skin(next(p for p in Usd.PrimRange(visitor) if p.IsA(UsdSkel.Skeleton)))
    # 只采用主要蒙皮权重属于头部的顶点，避免衬衫、肩膀或抬手进入参考表面。
    from .body_collision import dominant_bones

    index = body.names.index("Head")
    points = body.points(0)[dominant_bones(body) == index]
    rigid = body.matrices(0)[index]
    vertices = (points @ body.world[:3, :3] + body.world[3, :3] - rigid[3, :3]) @ rigid[:3, :3].T
    return vertices[np.linalg.norm(vertices, axis=1) <= 0.26]


def prepare(cast, output, *, mode):
    surface = reference_surface(cast)
    target = output / "surface.npy"
    np.save(target, surface, allow_pickle=False)
    receipt = dict(cast_sha256=sha256_file(cast), surface_sha256=sha256_file(target), vertices=len(surface))
    if mode == "schedule":
        from pxr import Sdf

        # 只复制已录制好的动画曲线。碰撞体、刚体、相机、光源和物品都不进入这层。
        layer = Sdf.Layer.CreateNew(str(output / "motion.usdc"))
        original = Sdf.Layer.FindOrOpen(str(cast))
        layer.timeCodesPerSecond = original.timeCodesPerSecond
        if not Sdf.CopySpec(original, "/Motions", layer, "/Motions"):
            raise RuntimeError("无法单独排程骨骼曲线")
        layer.Save()
        receipt["motion_sha256"] = sha256_file(output / "motion.usdc")
    atomic_write_json(output / "surface.json", receipt)


def build_surface(isaac_root, cast, output, *, mode="sample"):
    """ROS 与独立 USD 绑定分进程使用，避免在控制进程加载另一套运行库。"""
    command = ("import sys; from pathlib import Path; "
               "from embodied_navigation.simulation.street.native_skin import prepare; "
               "prepare(Path(sys.argv[1]), Path(sys.argv[2]), mode=sys.argv[3])")
    with (output / "surface.log").open("x") as stream:
        subprocess.run([str(isaac_root / "python.sh"), "-B", "-c", command, str(cast), str(output),
                        mode], cwd=project_root(), env=dict(os.environ, PYTHONPATH="src"),
                       check=True, stdout=stream, stderr=subprocess.STDOUT)
    return load_json(output / "surface.json")
