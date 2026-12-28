"""在独立舞台烘焙官方人体动作，保留根位移和逐关节旋转。"""

from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import sha256_file


def _reference(stage, path, file):
    prim = stage.DefinePrim(path)
    if not prim.GetReferences().AddReference(str(file)):
        raise RuntimeError(f"人物引用失败 {file.name}")
    return prim


def begin_cast(stage, assets, kit_root, receipt):
    """先载入与旧版动作同尺度的米制骨架，不能直接给人物的另一套关节编号赋值。"""
    import omni.kit.commands
    from isaacsim.core.utils.extensions import enable_extension

    enable_extension("omni.anim.retarget.core")
    candidates = list(Path(kit_root).glob(
        "extscache/isaacsim.replicator.agent.core-*/data/test_scenes/test_biped/biped_demo_meters.usd"))
    if len(candidates) != 1:
        raise ValueError("需要唯一的原生米制人体参考骨架")
    _reference(stage, "/Basis", candidates[0])
    stage.DefinePrim("/Motions", "Scope")
    receipt["basis_sha256"] = sha256_file(candidates[0])

    def create(name, model, pose, motions):
        from pxr import Gf, Usd, UsdGeom, UsdSkel

        role = UsdGeom.Xform.Define(stage, "/Players/" + name)
        role.AddTranslateOp().Set(Gf.Vec3d(*pose[:3]))
        role.AddRotateZOp().Set(pose[3])
        character = assets / "Characters" / model / (model + ".usd")
        rig = _reference(stage, "/Players/" + name + "/Rig", character)
        sk = next(p for p in Usd.PrimRange(rig) if p.IsA(UsdSkel.Skeleton))
        targets, clips = [], {}
        for tag, path in motions.items():
            prim = _reference(stage, "/Source/" + tag, assets / path)
            translations = prim.GetAttribute("translations")
            # 两套库都标有厘米元数据，但旧表实际是米。只对新版厘米数据缩放一次。
            scale = 0.01 if path.startswith("MotionLibrary/") else 1.0
            # 张望片段只为旋转写时间样本，平移是恒定值。沿其旋转时间轴读取静态平移。
            samples = translations.GetTimeSamples() or prim.GetAttribute("rotations").GetTimeSamples()
            if not samples:
                raise ValueError(f"动作没有时间采样 {tag}")
            if not 0.7 < translations.Get(samples[0])[1][1] * scale < 1.3:
                raise ValueError(f"源动作髋关节尺度异常 {tag}")
            if scale != 1.0:
                values = [translations.Get(t) * scale for t in samples]
                for t, value in zip(samples, values):
                    translations.Set(value, t)
            targets.append(str(prim.GetPath()))
            clips[tag] = dict(source=path, frames=len(samples), end_code=samples[-1], translation_scale=scale,
                              sha256=sha256_file(assets / path))
        ok, _ = omni.kit.commands.execute(
            "CreateRetargetAnimations", source_skeleton_path="/Basis/Root", target_skeleton_path=str(sk.GetPath()),
            source_animation_paths=targets, target_animation_parent_path="/Motions", set_root_identity=False)
        result = {tag: UsdSkel.Animation.Get(stage, "/Motions/" + tag) for tag in motions}
        if not ok or not all(result.values()):
            raise RuntimeError(f"动作重定向失败 {name}")
        receipt[name] = dict(model=model, model_sha256=sha256_file(character), clips=clips)
        return sk, result

    return create


def bind(skeleton, anim):
    from pxr import UsdSkel

    if list(anim.GetJointsAttr().Get()) != list(UsdSkel.Skeleton(skeleton).GetJointsAttr().Get()):
        raise ValueError("重定向后关节次序与角色不符")
    UsdSkel.BindingAPI.Apply(skeleton).CreateAnimationSourceRel().SetTargets([anim.GetPath()])


def _channels(anim):
    return anim.GetTranslationsAttr(), anim.GetRotationsAttr(), anim.GetScalesAttr()


def repeat_stride(anim, end):
    """环形片段只拼接完整步幅，平移补偿来自本片段首尾的实际根变换。"""
    translation = anim.GetTranslationsAttr()
    times = translation.GetTimeSamples()
    delta = translation.Get(times[-1])[0] - translation.Get(times[0])[0]
    for attr in _channels(anim):
        for cycle in range(1, int(np.ceil(end / times[-1]))):
            for t in times[1:]:
                value = attr.Get(t)
                if attr == translation:
                    value[0] += delta * cycle
                attr.Set(value, t + cycle * times[-1])


def join_clips(stage, name, first, second, frames, start, length, offset=0, turn_deg=0, shift=(0, 0, 0)):
    """仅对交接区作关节球面插值。第二段绕落脚点对齐，保留两侧真实运动的采样速度。"""
    from pxr import Gf, UsdSkel

    out = UsdSkel.Animation.Define(stage, "/Motions/" + name)
    out.CreateJointsAttr(first.GetJointsAttr().Get())
    if (start + length > first.GetTranslationsAttr().GetTimeSamples()[-1] or
            frames - 1 - start + offset > second.GetTranslationsAttr().GetTimeSamples()[-1]):
        raise ValueError("拼接超出动作有效时间窗")
    angle = Gf.Quatf(Gf.Rotation(Gf.Vec3d(0, 0, 1), turn_deg).GetQuat())
    for t in range(frames):
        for channel, (a, b, dst) in enumerate(zip(_channels(first), _channels(second), _channels(out))):
            if t < start:
                dst.Set(a.Get(t), t)
                continue
            v = b.Get(t - start + offset)
            if channel == 0:
                v[0] = angle.Transform(v[0]) + Gf.Vec3f(*shift)
            if channel == 1:
                v[0] = angle * v[0]
            if t < start + length:
                u = a.Get(t)
                f = (t - start) / length
                weight = f * f * (3 - 2 * f)
                if channel == 1:
                    for k in range(len(v)):
                        v[k] = Gf.Slerp(weight, u[k], v[k])
                else:
                    v = u * (1 - weight) + v * weight
            dst.Set(v, t)
    return out


class Skin:
    """只采样当前可见蒙皮。不会拿隐藏头盔、道具或角色根节点当作皮肤。"""

    def __init__(self, skeleton):
        from pxr import Usd, UsdGeom, UsdSkel

        root = UsdSkel.Root.Find(skeleton)
        self.cache = UsdSkel.Cache()
        self.cache.Populate(root, Usd.PrimDefaultPredicate)
        self.skel = self.cache.GetSkelQuery(UsdSkel.Skeleton(skeleton))
        self.names = [str(x).split("/")[-1] for x in self.skel.GetJointOrder()]
        self.paths = list(map(str, self.skel.GetJointOrder()))
        self.meshes = []
        for p in Usd.PrimRange(root.GetPrim()):
            if p.IsA(UsdGeom.Mesh) and UsdGeom.Imageable(p).ComputeVisibility() != "invisible":
                query = self.cache.GetSkinningQuery(p)
                if query:
                    self.meshes.append((UsdGeom.Mesh(p).GetPointsAttr(), query))
        self.world = np.asarray(UsdGeom.Xformable(skeleton).ComputeLocalToWorldTransform(0))

    def points(self, t):
        trans = self.skel.ComputeSkinningTransforms(t)
        layers = []
        for attr, skin in self.meshes:
            points = attr.Get()
            if not skin.ComputeSkinnedPoints(trans, points, t):
                raise RuntimeError("无法计算动作的变形网格")
            layers.append(np.asarray(points))
        return np.concatenate(layers)

    def matrices(self, t):
        return np.asarray(self.skel.ComputeJointSkelTransforms(t)) @ self.world

    def joint(self, name, t):
        return self.matrices(t)[self.names.index(name), 3, :3]


def ground_contact(skeleton, animation, frames, *, airborne):
    """走路和驻足至少有一处支撑。摔倒、闪避和跑步允许腾空，只修复穿地。"""
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d
    from pxr import Gf

    skin = Skin(skeleton)
    translation = animation.GetTranslationsAttr()
    samples = [t for t in translation.GetTimeSamples() if t <= frames - 1]
    low = np.array([skin.points(t)[:, 2].min() for t in samples])
    lift = -low
    if airborne:
        required = np.maximum(0, -low)
        lift = np.maximum(required, gaussian_filter1d(maximum_filter1d(required, 3), 0.85))
    for t, shift in zip(samples, lift):
        if shift != 0:
            values = translation.Get(t)
            values[0] += Gf.Vec3f(0, 0, float(shift))
            translation.Set(values, t)
    return dict(uncorrected_min_z_m=float(low.min()), max_lift_m=float(lift.max()),
                max_lowering_m=max(0, -float(lift.min())), samples=len(samples))
