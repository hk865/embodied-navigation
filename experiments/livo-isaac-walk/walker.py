"""对本地 Isaac 行走片段做一次 CPU 骨骼蒙皮，渲染与求交共用同一三角网格。"""

from functools import lru_cache
import math
from pathlib import Path
import sys

import numpy as np
from pxr import Gf, Sdf, Usd, UsdGeom, UsdShade, UsdSkel, Vt


def _assets(data_root):
    """先用数据卷指定的资产对，再查当前 Isaac 安装中的同名演示资产。"""
    assets = Path(data_root) / "runtime_assets" / "walker"
    pair = assets / "biped_demo_meters.usd", assets / "walk.skelanim.usd"
    if all(p.is_file() for p in pair):
        return pair
    for install in (*Path(sys.executable).parents, Path.home() / "isaacsim"):
        cache = install / "extscache"
        body = sorted(cache.glob("isaacsim.replicator.agent.core-*/data/test_scenes/test_biped/" + pair[0].name))
        gait = sorted(cache.glob("omni.anim.retarget.core-*/data/rigs/Human/assets/" + pair[1].name))
        if body and gait:
            return body[-1], gait[-1]
    raise FileNotFoundError(f"找不到 Isaac 步行动画与蒙皮模型，可将两份文件放在 {assets}")


def _costume(points, faces):
    """按绑定姿态划分材质，手臂摆到腿边时仍保持衣袖、手和裤子的分界。"""
    x, y, z = points[faces].mean(axis=1).T
    part = np.full(len(x), "Shirt", dtype="<U8")
    part[(y > 1.52) & (np.abs(x) < 0.092) | (np.abs(x) > 0.68)] = "Skin"
    part[(y > 1.64 + 0.8 * z) & (np.abs(x) < 0.10)] = "Hair"
    part[(y > 1.54) & (y < 1.635) & (z > 0.088)] = "Skin"
    part[(np.abs(x) > 0.64) & (np.abs(x) <= 0.68)] = "Trim"
    part[(y < 1.075)] = "Trim"
    part[y < 1.045] = "Pants"
    part[y < 0.105] = "Shoes"
    part[y < 0.018] = "Soles"
    return part


@lru_cache(maxsize=1)
def _cycle(model, motion):
    """在独立内存层完成整个周期的蒙皮，复用原片段的根部横摆和身体起伏。"""
    rig = Usd.Stage.CreateInMemory()
    human = UsdSkel.Root.Define(rig, "/Human")
    human.GetPrim().GetReferences().AddReference(str(model))
    skeleton = UsdSkel.Skeleton.Get(rig, "/Human/Root")
    body = UsdGeom.Mesh.Get(rig, "/Human/Body_Mesh")
    source = Usd.Stage.Open(str(motion))
    walk = UsdSkel.Animation(source.GetDefaultPrim())
    joints = walk.GetJointsAttr().Get()
    if joints != skeleton.GetJointsAttr().Get():
        raise ValueError("步行动画和人物模型的关节不一致")
    anim = UsdSkel.Animation.Define(rig, "/Walk")
    anim.CreateJointsAttr(joints)
    translations = anim.CreateTranslationsAttr()
    rotations = anim.CreateRotationsAttr()
    scales = anim.CreateScalesAttr()
    times = walk.GetTranslationsAttr().GetTimeSamples()
    for frame, sample in enumerate(times):
        # biped_demo_meters 骨架用米，动画中的局部平移用厘米。
        xyz = np.asarray(walk.GetTranslationsAttr().Get(sample)) * UsdGeom.GetStageMetersPerUnit(source)
        translations.Set(Vt.Vec3fArray.FromNumpy(xyz), frame)
        rotations.Set(walk.GetRotationsAttr().Get(sample), frame)
        scales.Set(walk.GetScalesAttr().Get(sample), frame)
    binding = UsdSkel.BindingAPI.Apply(skeleton.GetPrim())
    binding.CreateAnimationSourceRel().SetTargets([anim.GetPath()])
    cache = UsdSkel.Cache()
    cache.Populate(human, Usd.PrimDefaultPredicate)
    bones = cache.GetSkelQuery(skeleton)
    skin = cache.GetSkinningQuery(body.GetPrim())
    base = body.GetPointsAttr().Get()
    quads = np.asarray(body.GetFaceVertexIndicesAttr().Get()).reshape(-1, 4)
    faces = np.ascontiguousarray(quads[:, (0, 1, 2, 0, 2, 3)].reshape(-1, 3))
    parts = np.repeat(_costume(np.asarray(base), quads), 2)

    # 动画沿 +Z 行走，Y 向上。只移除匀速前进分量，保留每步的加减速。
    start = translations.Get(0)[0][2]
    distance = translations.Get(len(times) - 1)[0][2] - start
    lateral = np.mean([translations.Get(i)[0][0] for i in range(len(times) - 1)])
    poses = np.empty((len(times), len(base), 3), dtype=np.float32)
    for i, pose in enumerate(poses):
        points = Vt.Vec3fArray(base)
        if not skin.ComputeSkinnedPoints(bones.ComputeSkinningTransforms(i), points, i):
            raise RuntimeError(f"行走周期第 {i} 帧蒙皮失败")
        pose[:] = np.asarray(points)[:, [2, 0, 1]]
        pose[:, 0] -= start + distance * i / (len(times) - 1)
        pose[:, 1] -= lateral
    return poses, distance, faces, parts


def _clothe(body, parts, path):
    """给不同角色分配固定的上衣颜色，用材质子集直接绑定每个三角形。"""
    shirts = ((0.025, 0.19, 0.38), (0.62, 0.11, 0.035), (0.02, 0.28, 0.23))
    colors = {
        "Shirt": shirts[sum(path.encode()) % len(shirts)],
        "Trim": (0.04, 0.05, 0.07),
        "Skin": (0.66, 0.34, 0.19),
        "Hair": (0.045, 0.025, 0.015),
        "Pants": (0.045, 0.075, 0.14),
        "Shoes": (0.022, 0.025, 0.032),
        "Soles": (0.65, 0.64, 0.60),
    }
    stage = body.GetPrim().GetStage()
    binding = UsdShade.MaterialBindingAPI.Apply(body.GetPrim())
    for name, color in colors.items():
        mat = UsdShade.Material.Define(stage, path + "/" + name)
        shader = UsdShade.Shader.Define(stage, str(mat.GetPath()) + "/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.78)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        indices = Vt.IntArray.FromNumpy(np.flatnonzero(parts == name).astype(np.int32))
        group = binding.CreateMaterialBindSubset(name, indices)
        UsdShade.MaterialBindingAPI.Apply(group.GetPrim()).Bind(mat)
    binding.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)


class _Walker:
    """以累计步行路程确定步态，不改场景时间，也不推进物理仿真。"""

    def __init__(self, stage, path, data_root):
        self.poses, self.cycle_m, self.faces, parts = _cycle(*_assets(data_root))
        root = UsdGeom.Xform.Define(stage, path)
        root.SetResetXformStack(True)
        body = UsdGeom.Mesh.Define(stage, path + "/Body")
        body.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        body.CreateFaceVertexCountsAttr(Vt.IntArray(len(self.faces), 3))
        body.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(self.faces.ravel()))
        body.CreateDoubleSidedAttr(True)
        self._points = body.CreatePointsAttr()
        self._extent = body.CreateExtentAttr()
        _clothe(body, parts, path)
        self.set_pose((0, 0, 0), 0, 0, 0)

    def set_pose(self, xyz, yaw, seconds, speed):
        """世界足底中心（米）、朝向（弧度）、累计步行秒数和恒定速率（米每秒）。"""
        phase = (speed * seconds % self.cycle_m) * (len(self.poses) - 1) / self.cycle_m
        i = int(phase)
        blend = phase - i
        pose = (1 - blend) * self.poses[i] + blend * self.poses[i + 1]
        pose[:, 2] -= pose[:, 2].min()
        c, s = math.cos(yaw), math.sin(yaw)
        rotation = np.array(((c, s, 0), (-s, c, 0), (0, 0, 1)), dtype=np.float32)
        self._vertices = pose @ rotation + np.asarray(xyz, dtype=np.float32)
        self._points.Set(Vt.Vec3fArray.FromNumpy(self._vertices))
        bounds = np.stack((self._vertices.min(axis=0), self._vertices.max(axis=0)))
        self._extent.Set(Vt.Vec3fArray.FromNumpy(bounds))

    def mesh(self):
        """返回渲染所用的世界顶点与三角形索引，调用方按只读使用。"""
        return self._vertices, self.faces


def create_walker(stage, path, data_root):
    """在米制、Z 向上的场景中创建一个独立的步行角色。"""
    return _Walker(stage, str(path), data_root)
