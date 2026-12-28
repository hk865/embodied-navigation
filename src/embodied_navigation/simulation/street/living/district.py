"""在临时会话内摆放原生街具和建筑，按真实网格生成导航与遮挡边界。"""

from __future__ import annotations

import math

import numpy as np

from ..storefront_sign import install_sign
from .board import paint_menu
from .guideposts import install_guides
from .signal import install_signals
from .steering import bearing


def _translate(prim, delta):
    from pxr import Gf

    attr = prim.GetAttribute("xformOp:translate")
    attr.Set(attr.Get() + Gf.Vec3d(*delta, 0.))


def _paint(stage, layout):
    """在路面画斑马线，涂料不增加物理台阶。"""
    from pxr import UsdGeom

    bottom, top = layout["road"]["y"]
    z = layout["road"]["floor_m"] + .002
    vertices, faces = [], []
    for key, _ in layout["crossings"]:
        x = layout["points"][key]["xy"][0]
        for y in np.arange(bottom + .15, top - .28, .62):
            i = len(vertices)
            faces.extend([i, i + 1, i + 2, i + 3])
            vertices.extend([(x + dx, y + dy, z) for dx, dy in [(-.97, 0), (.97, 0), (.97, .32), (-.97, .32)]])
    mesh = UsdGeom.Mesh.Define(stage, "/Paint/Stripes")
    mesh.CreatePointsAttr(vertices)
    mesh.CreateFaceVertexCountsAttr([4] * (len(vertices) // 4))
    mesh.CreateFaceVertexIndicesAttr(faces)
    mesh.CreateSubdivisionSchemeAttr("none")
    mesh.CreateDisplayColorAttr([(.88, .86, .78)])


def assemble(stage, assets, private, layout, sign, city):
    from pxr import Gf, UsdGeom, UsdLux

    facts = {"signs": [], "furniture": []}
    if city:
        env = stage.GetPrimAtPath("/World/envs/env_0")
        objects = {p.GetName().split("_")[1]: p for p in env.GetChildren() if p.GetName().startswith("Object_")}
        for k, delta in layout["relocate"].items():
            _translate(objects[k], delta)
        for j, (k, x, y) in enumerate(layout["replicas"]):
            prim = stage.DefinePrim(str(env.GetPath()) + f"/Facade{j}")
            prim.GetReferences().AddInternalReference(objects[k].GetPath())
            _translate(prim, (x, y))
        info = install_sign(stage, private, sign)
        facts["signs"].append(dict(info, xyz_m=sign["xyz_m"], size_m=[6., .5]))
        if "menu_board" in layout:
            facts["menu_board"] = paint_menu(stage, private, objects[layout["menu_board"]])
        _paint(stage, layout)
        sun = UsdLux.DistantLight.Define(stage, "/Daylight")
        sun.CreateIntensityAttr(540)
        sun.CreateAngleAttr(2.5)
        sun.CreateColorAttr(Gf.Vec3f(1., .91, .80))
        sun.AddRotateXYZOp().Set(Gf.Vec3f(-28, -23, -20))
    for index, spec in enumerate(layout.get("signs", [])):
        info = install_sign(stage, private, spec, index)
        facts["signs"].append(dict(info, xyz_m=spec["xyz_m"], size_m=spec["size_m"], normal_y=spec["normal_y"]))
    source = assets / "furniture/nv_content/common_assets/props_general"
    UsdGeom.Xform.Define(stage, "/District")
    objects = [("bench_wrought_iron_02", *q["xy"], q["yaw_deg"] + 90)
               for q in layout["points"].values() if q["kind"] == "bench"]
    for j, (name, x, y, yaw, *dz) in enumerate(objects + layout["objects"]):
        path = f"/District/F{j:02d}"
        prim = UsdGeom.Xform.Define(stage, path)
        height = layout["floor_m"] + (dz[0] if dz else 0.)
        prim.AddTranslateOp().Set(Gf.Vec3d(x, y, height))
        prim.AddRotateZOp().Set(float(yaw))
        if name == "lamppost_single_01":
            prim.AddScaleOp().Set(Gf.Vec3f(.62))
        stage.DefinePrim(path + "/Model").GetReferences().AddReference(str(source / name / (name + ".usd")))
        facts["furniture"].append(dict(path=path, name=name, xyz_m=[x, y, height], angle=yaw))
    if city:
        install_signals(stage, assets, layout, facts)
        install_guides(stage, private, layout, facts)
    return facts


def _box(cache, prim):
    aligned = cache.ComputeWorldBound(prim).ComputeAlignedRange()
    if aligned.IsEmpty():
        raise ValueError(f"场景缺可见网格 {prim.GetPath()}")
    return np.array([aligned.GetMin(), aligned.GetMax()])


def obstacle_roots(parent, facts):
    """导航烘焙体描述通行域。只拆开含这类辅助体的容器，保留同一分组内的墙和家具。"""
    from pxr import Usd

    containers = set()
    volumes = []
    for prim in Usd.PrimRange(parent):
        if prim.GetTypeName() != "NavMeshVolume":
            continue
        volumes.append(str(prim.GetPath()))
        group = prim.GetParent()
        while group != parent and group not in containers:
            containers.add(group)
            group = group.GetParent()
    facts["navigation_volumes"] = volumes

    def solids(group):
        for prim in group.GetChildren():
            if prim in containers:
                yield from solids(prim)
            elif prim.GetTypeName() != "NavMeshVolume":
                yield prim

    yield from solids(parent)


def geometry(stage, layout, facts, city):
    """避碰取全尺寸足迹。长椅背和座面分开挡视线，避免把座面上的物品藏于实心盒。"""
    from pxr import Usd, UsdGeom, UsdPhysics

    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ["default", "render"])
    obstacle, occluder = [], []
    count = 0
    floor = layout["floor_m"]
    low, high = np.array(layout["bounds"]).reshape(2, 2)
    parent = stage.GetPrimAtPath("/World/envs/env_0" if city else "/Root")
    for prim in obstacle_roots(parent, facts):
        region = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        if region.IsEmpty():
            continue
        a, b = np.array(region.GetMin()), np.array(region.GetMax())
        if b[2] < floor + .13 or a[2] > floor + 1.95 or any(a[:2] > high + 1.) or any(b[:2] < low - 1.):
            continue
        occluder.append([a, b])
        obstacle.append([a, b])
    for entry in facts["furniture"]:
        root = stage.GetPrimAtPath(entry["path"])
        meshes = [p for p in Usd.PrimRange(root) if p.IsA(UsdGeom.Mesh)
                  and UsdGeom.Imageable(p).ComputeVisibility() != "invisible"]
        if not meshes:
            raise ValueError(f"缺少真实街具网格 {entry['name']}")
        for mesh in meshes:
            if not mesh.HasAPI(UsdPhysics.CollisionAPI):
                UsdPhysics.CollisionAPI.Apply(mesh)
                UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr("none")
                count += 1
            if not UsdPhysics.CollisionAPI(mesh).GetCollisionEnabledAttr().Get():
                UsdPhysics.CollisionAPI(mesh).CreateCollisionEnabledAttr(True)
        box = _box(cache, root)
        entry["bounds"] = box.tolist()
        xy = np.array(entry["xyz_m"][:2])
        if entry["name"] in ("lamppost_single_01", "patio_umbrella_01"):
            box[0, :2], box[1, :2] = xy - .15, xy + .15
        if box[0, 2] < floor + 1.85:
            obstacle.append(box)
        if entry["name"] == "bench_wrought_iron_02":
            front = bearing(math.radians(entry["angle"] - 90))
            seat = box.copy()
            seat[1, 2] = floor + .35
            back = box.copy()
            center = xy - .32 * front
            width = np.where(abs(front) > .9, .08, .64)
            back[0, :2], back[1, :2] = center - width, center + width
            occluder.extend([seat, back])
        else:
            occluder.append(box)
    facts.update(added_colliders=count, obstacles=np.asarray(obstacle).tolist(), sight=np.asarray(occluder).tolist())
    return np.asarray(obstacle), np.asarray(occluder)
