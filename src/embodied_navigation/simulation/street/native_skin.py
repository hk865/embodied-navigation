"""在独立 OpenUSD 进程核查可见人物顶点，准备原生动态观测所需的几何。"""

import os
from pathlib import Path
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
    from .body_collision import _partition

    index = body.names.index("Head")
    points = body.points(0)[_partition(body) == index]
    rigid = body.matrices(0)[index]
    vertices = (points @ body.world[:3, :3] + body.world[3, :3] - rigid[3, :3]) @ rigid[:3, :3].T
    return vertices[np.linalg.norm(vertices, axis=1) <= 0.26]


def _bake(cast, target):
    from pxr import Usd, UsdGeom, UsdSkel
    from .rigging import Skin

    source = Usd.Stage.Open(str(cast))
    stage = Usd.Stage.CreateNew(str(target))
    layer = stage.GetRootLayer()
    layer.subLayerPaths = [os.path.relpath(cast, target.parent)]
    for dep in stage.GetUsedLayers():
        if dep not in (layer, stage.GetSessionLayer()):
            dep.SetPermissionToEdit(False)
    stage.SetTimeCodesPerSecond(source.GetTimeCodesPerSecond())
    stage.SetFramesPerSecond(source.GetFramesPerSecond())
    stage.SetStartTimeCode(source.GetStartTimeCode())
    stage.SetEndTimeCode(source.GetEndTimeCode())
    if not UsdSkel.BakeSkinning(Usd.PrimRange(stage.GetPrimAtPath("/Players"))):
        raise RuntimeError("无法将人物骨骼重放至独立变形层")
    # 标准烘焙只将 SkelRoot 降为 Xform。Kit 仍可能读取下层网格指向骨架的绑定并二次变形。
    # 只在烘焙覆盖层屏蔽这些继承项。角色的贴图绑定和独立物理骨段保持不变。
    for prim in list(Usd.PrimRange(stage.GetPrimAtPath("/Players"))):
        if prim.IsA(UsdSkel.Skeleton):
            prim.SetActive(False)
        elif prim.HasAPI(UsdSkel.BindingAPI):
            prim.RemoveAPI(UsdSkel.BindingAPI)
            for attr in prim.GetAuthoredAttributes():
                if attr.GetName().startswith(("primvars:skel:", "skel:")):
                    attr.Block()
            for rel in prim.GetAuthoredRelationships():
                if rel.GetName().startswith("skel:"):
                    rel.SetTargets([])
    layer.Save()
    # 按相同的可见蒙皮网格路径和顶点顺序复查，避免把隐藏的头盔和工牌纳入误差。
    errors = []
    for player in source.GetPrimAtPath("/Players").GetChildren():
        body = Skin(next(p for p in Usd.PrimRange(player) if p.IsA(UsdSkel.Skeleton)))
        for t in np.linspace(0, source.GetEndTimeCode(), 8).round().astype(int):
            expected = body.points(int(t)) @ body.world[:3, :3] + body.world[3, :3]
            points = []
            for attr, _ in body.meshes:
                mesh = UsdGeom.Mesh(stage.GetPrimAtPath(attr.GetPrim().GetPath()))
                transform = np.asarray(mesh.ComputeLocalToWorldTransform(int(t)))
                xyz = np.asarray(mesh.GetPointsAttr().Get(int(t)))
                points.append(xyz @ transform[:3, :3] + transform[3, :3])
            errors.append(float(np.linalg.norm(expected - np.concatenate(points), axis=1).max()))
    if not np.isfinite(errors).all() or max(errors) > 1e-4 or stage.GetCompositionErrors():
        raise RuntimeError("缓存顶点与同帧蒙皮不符")
    return dict(sha256=sha256_file(target), samples=len(errors), max_error_m=max(errors))


def prepare(cast, output, *, mode):
    surface = reference_surface(cast)
    target = output / "surface.npy"
    np.save(target, surface, allow_pickle=False)
    receipt = dict(cast_sha256=sha256_file(cast), surface_sha256=sha256_file(target), vertices=len(surface))
    if mode == "bake":
        receipt["cache"] = _bake(cast, output / "skin.usdc")
    elif mode == "schedule":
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
