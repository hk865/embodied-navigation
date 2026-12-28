"""在同一舞台在线写入骨骼姿态、凸包刚体和握持道具。"""

from __future__ import annotations

import math

import numpy as np

from ..body_collision import create_hull
from ..rigging import bind
from ..storefront_cast import create_parcel
from .bottle import PersonalBottle
from .citizens import NpcArchetype
from .kinematics import transform_array
from .steering import bearing


def author_skins(stage, assets, bank, models, fabrics=None):
    from pxr import Gf, Usd, UsdGeom, UsdSkel, Vt

    root = assets / "people/Isaac/People/Characters"
    scales = Vt.Vec3hArray.FromNumpy(np.ones((len(bank.rig.joints), 3), np.float16))
    UsdGeom.Xform.Define(stage, "/Residents")
    attributes = []
    for i, name in enumerate(models):
        path = f"/Residents/A{i:03d}"
        base = UsdGeom.Xform.Define(stage, path).AddTranslateOp()
        rig = stage.DefinePrim(path + "/Rig")
        rig.GetReferences().AddReference(str(root / name / (name + ".usd")))
        if fabrics and fabrics[i]:
            outfit = fabrics[i]
            material = "opaque__fabric__" + outfit["key"]
            tint, = [p.GetAttribute("inputs:diffuse_tint") for p in Usd.PrimRange(rig)
                     if p.GetParent().GetName() == material and p.HasAttribute("inputs:diffuse_tint")]
            tint.Set(Gf.Vec3f(*outfit["rgb"]))
        skeleton = stage.GetPrimAtPath(path + bank.skeletons[name])
        animation = UsdSkel.Animation.Define(stage, path + "/Motion")
        animation.CreateJointsAttr(bank.rig.joints.tolist())
        animation.CreateScalesAttr(scales)
        attributes.append((animation.CreateTranslationsAttr(), animation.CreateRotationsAttr(), base))
        bind(skeleton, animation)
    return attributes


def commit_skins(attrs, frame, time_code=None, displacement=None):
    from pxr import Gf, Sdf, Usd, Vt

    # 将整个人的平移放在父变换，使渲染器的运动包围层次可以单独采样。
    # 骨架保留原始局部姿态。物理、私有存档和独立复播仍共用世界关节序列。
    positions = np.array(frame.t, dtype=np.float32, order="C", copy=True)
    positions[:, 0] = 0.
    roots = frame.t[:, 0] if displacement is None else displacement
    rotations = np.ascontiguousarray(frame.q, np.float32)
    sample = Usd.TimeCode.Default() if time_code is None else Usd.TimeCode(time_code)
    with Sdf.ChangeBlock():
        for i, (pos, rot, base) in enumerate(attrs):
            base.Set(Gf.Vec3d(*map(float, roots[i])), sample)
            pos.Set(Vt.Vec3fArray.FromNumpy(positions[i]), sample)
            rot.Set(Vt.QuatfArray.FromNumpy(rotations[i]), sample)


def _handset(stage, path):
    """按米制作圆角手持设备。机身与亮屏分别着色，轮廓同时用于接触。"""
    from pxr import UsdGeom, UsdPhysics

    device = UsdGeom.Xform.Define(stage, path)
    outline = []
    for i, (x, z) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for theta in np.linspace(i * np.pi / 2, (i + 1) * np.pi / 2, 6):
            outline.append((.028*x + .009*np.cos(theta), .068*z + .009*np.sin(theta)))
    n = len(outline)
    for k, (name, scale, color) in enumerate((("Case", 1., (.012, .016, .02)), ("Screen", .91, (.31, .58, .75)))):
        part = UsdGeom.Mesh.Define(stage, path + "/" + name)
        vertices = [(x * scale, y, z * scale) for y in (-.005 - .0005*k, .005 + .0005*k) for x, z in outline]
        ids = list(range(n)) + list(reversed(range(n, 2*n)))
        for j in range(n):
            m = (j+1) % n
            ids.extend([m, j, j+n, m+n])
        part.CreateSubdivisionSchemeAttr("none")
        part.CreatePointsAttr(vertices)
        part.CreateFaceVertexCountsAttr([n, n] + [4]*n)
        part.CreateFaceVertexIndicesAttr(ids)
        part.CreateDisplayColorAttr([color])
        if not k:
            UsdPhysics.CollisionAPI.Apply(part.GetPrim())
            UsdPhysics.MeshCollisionAPI.Apply(part.GetPrim()).CreateApproximationAttr("convexHull")
    UsdPhysics.RigidBodyAPI.Apply(device.GetPrim()).CreateKinematicEnabledAttr(True)
    return device, np.array([.074, .011, .154])


def create_prop(stage, path, assets, kind):
    """在线场景与独立复播共用相同的握持物尺寸和模型中心。"""
    from pxr import Usd, UsdGeom, UsdPhysics

    if kind == "phone":
        return _handset(stage, path)
    name, scale = {"bag": ("SM_MedicalBag_01a.usd", .334), "box": ("SM_MedicalBox_01g.usd", .58),
                   "bottle": ("SM_BottleA.usd", 1.)}[kind]
    prop, size = create_parcel(stage, path, assets / "indoor/Isaac/Environments/Hospital/Props" / name, scale)
    for mesh in Usd.PrimRange(prop.GetPrim()):
        if mesh.IsA(UsdGeom.Mesh) and mesh.HasAPI(UsdPhysics.CollisionAPI):
            UsdPhysics.MeshCollisionAPI.Apply(mesh).CreateApproximationAttr("convexHull")
    return prop, size


def _pose(ops, value):
    from pxr import Gf

    xyz, rotation = ops
    xyz.Set(Gf.Vec3d(*map(float, value[:3])))
    rotation.Set(Gf.Quatd(float(value[6]), *map(float, value[3:6])))


class Embodiment:
    def __init__(self, stage, assets, world, bank, frame):
        from pxr import UsdGeom, UsdPhysics

        self.root = "/LiveBodies"
        UsdGeom.Xform.Define(stage, self.root)
        self.paths, self.devices, self.extents = [], [], []
        self.world = world
        self.rig = bank.rig
        self.models = [p.model for p in world.people]
        self.grip_offsets = {}
        self.skins = author_skins(stage, assets, bank, self.models, [p.fabric for p in world.people])
        commit_skins(self.skins, frame)
        # 在渲染器挂接前把通道声明为时变，固定默认值只用于舞台静态检查。
        commit_skins(self.skins, frame, 0)
        commit_skins(self.skins, frame, 1)
        lo, hi = [], []
        for i, name in enumerate(self.models):
            for j, part in enumerate(bank.rig.parts):
                path = self.root + f"/A{i:03d}_{part}"
                points, faces = bank.geometry[name][part]
                ops = create_hull(stage, path, points, faces)
                _pose(ops, frame.hulls[i, j])
                self.paths.append(path)
                lo.append(points.min(axis=0))
                hi.append(points.max(axis=0))
        lo, hi = [np.array(x).reshape(len(self.models), -1, 3) for x in (lo, hi)]
        self.centers, self.half = (lo + hi) / 2, (hi - lo) / 2
        self.nhulls = len(self.paths)
        self.box_body = None
        self.box_index = None
        ops = []
        for key, item in world.items.items():
            path = self.root + f"/P{len(ops):02d}"
            prop, size = create_prop(stage, path, assets, item.kind)
            if item.kind == "box":
                self.box_body = UsdPhysics.RigidBodyAPI(prop.GetPrim())
                self.box_index = len(self.paths)
                UsdPhysics.MassAPI.Apply(prop.GetPrim()).CreateMassAttr(1.65)
            else:
                item.xyz[2] = world.net.height(item.xyz) + .35 + size[2]/2
                # 以接触瞬间掌心相对包中心的差值为固定握持偏移，跨路缘也不重算。
                for p in world.people:
                    if p.home == key:
                        x, y = bank.reach[p.model]
                        root_xy = item.xyz[:2] + x*bearing(item.yaw) + y*bearing(item.yaw + math.pi/2)
                        contact_z = world.net.height(root_xy) + bank.grip_height[p.model]
                        self.grip_offsets[p.index] = item.xyz[2] - contact_z
            self.extents.append(size.tolist())
            self.paths.append(path)
            ops.append((prop.AddTranslateOp(), prop.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)))
        for p in world.people:
            if p.role in (NpcArchetype.PHONE, NpcArchetype.CURIOUS) or p.assignment == "photo":
                path = self.root + f"/T{p.index:03d}"
                prop, size = create_prop(stage, path, assets, "phone")
                self.paths.append(path)
                self.devices.append(p.index)
                self.extents.append(size.tolist())
                ops.append((prop.AddTranslateOp(), prop.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)))
        self.bottles = {}
        for p in world.people:
            if p.carries_bottle:
                path = self.root + f"/B{p.index:03d}"
                prop, size = create_prop(stage, path, assets, "bottle")
                self.paths.append(path)
                self.bottles[p.index] = PersonalBottle(size[2], bank.bottle_reach[p.model], world.net.height)
                self.extents.append(size.tolist())
                ops.append((prop.AddTranslateOp(), prop.AddOrientOp(precision=UsdGeom.XformOp.PrecisionDouble)))
        self.initial = self.transforms(frame)
        for pair, value in zip(ops, self.initial[self.nhulls:]):
            _pose(pair, value)

    def transforms(self, frame, drives=None, seconds=0.):
        objects = []
        for item in self.world.items.values():
            if item.holder is not None:
                pair = frame.palms[item.holder]
                delta = pair[0] - pair[1]
                yaw = math.atan2(delta[1], delta[0])
                center = pair.mean(axis=0)
                if item.kind == "bag":
                    center[2] += self.grip_offsets[item.holder]
            else:
                center, yaw = item.xyz, item.yaw - math.pi / 2
            objects.append([*center, 0., 0., math.sin(yaw/2), math.cos(yaw/2)])
        if self.devices:
            matrices = frame.matrices[self.devices, self.rig.hands[0]].copy()
            matrices[:, :3, 3] += .043 * matrices[:, :3, 1]
            objects.extend(transform_array(matrices))
        for i, bottle in self.bottles.items():
            objects.append(bottle.target(frame.palms[i, 0], drives[i] if drives else None, seconds))
        return np.vstack([frame.hulls.reshape(-1, 7), np.asarray(objects, np.float32)])

    def attach(self):
        import isaacsim.core.experimental.utils.stage as stage_utils
        import omni.physics.tensors as tensors

        stage_id = stage_utils.get_stage_id(stage_utils.get_current_stage(backend="usd"))
        self.sim = tensors.create_simulation_view("numpy", stage_id=stage_id)
        self.sim.set_subspace_roots("/")
        self.view = self.sim.create_rigid_body_view(self.root + "/*")
        names = list(self.view.prim_paths)
        if set(names) != set(self.paths) or len(names) != len(self.paths):
            raise ValueError(f"人物刚体视图不完整 {len(names)}/{len(self.paths)}")
        self.order = np.array([names.index(p) for p in self.paths])
        self.in_view = np.argsort(self.order)
        self.active = np.arange(len(self.paths), dtype=np.uint32)
        self.released = False

    def send(self, values):
        if self.box_body is not None and not self.released and self.world.items["box"].state == "released":
            from pxr import Usd

            self.active = self.active[self.active != self.order[self.box_index]]
            stage = self.box_body.GetPrim().GetStage()
            with Usd.EditContext(stage, stage.GetSessionLayer()):
                self.box_body.GetKinematicEnabledAttr().Set(False)
            self.released = True
        self.view.set_kinematic_targets(values[self.in_view], self.active)

    def measured(self):
        return self.view.get_transforms()[self.order]
