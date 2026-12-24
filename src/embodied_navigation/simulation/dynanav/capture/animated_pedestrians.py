"""可选的会话层骨骼动画行人组件：在米制 Z-up 场景中渲染真实步态行人并附带运动学胶囊碰撞体。

本模块顶层不导入 Isaac/pxr，可安全在纯 CPU 环境下解析配置与计算运动学轨迹。
所有 USD 修改严格限定在 ``stage.GetSessionLayer()``，不改动原始场景文件，且绝不向导航或定位侧泄露真值。
"""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import os
from pathlib import Path
import re
import sys
from typing import Any

import numpy as np

PEDESTRIAN_ROOT_PATH = "/World/DynamicPedestrians"
VALID_PEDESTRIAN_MODES = ("sine", "linear", "one_way")
_NAME_RE = re.compile(r"^[A-Za-z0-9_]+$")
_DEFAULT_SHIRTS: tuple[tuple[float, float, float], ...] = (
    (0.025, 0.19, 0.38),
    (0.62, 0.11, 0.035),
    (0.02, 0.28, 0.23),
)


@dataclass(frozen=True)
class AnimatedPedestrianSpec:
    """单个动画行人的水平往返或单向行走配置。"""

    name: str
    start: tuple[float, float, float]
    end: tuple[float, float, float]
    speed_mps: float = 0.65
    mode: str = "sine"
    radius_m: float = 0.24
    height_m: float = 1.72
    phase_offset_s: float = 0.0
    shirt_color_rgb: tuple[float, float, float] | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not _NAME_RE.match(self.name):
            raise ValueError(f"行人名称仅允许字母、数字与下划线: {self.name!r}")
        for field_name in ("start", "end"):
            raw = getattr(self, field_name)
            if not isinstance(raw, (list, tuple)) or len(raw) != 3:
                raise ValueError(f"行人 {self.name} 的 {field_name} 必须为三维坐标")
            vals = tuple(float(v) for v in raw)
            if not all(math.isfinite(v) for v in vals):
                raise ValueError(f"行人 {self.name} 的 {field_name} 含非有限数值")
            object.__setattr__(self, field_name, vals)
        if abs(self.start[2] - self.end[2]) > 0.05:
            raise ValueError(f"行人 {self.name} 的路径必须近似水平（|Δz| <= 0.05 m）")
        if self.length <= 1e-4:
            raise ValueError(f"行人 {self.name} 的起终点距离过短")
        speed = float(self.speed_mps)
        if not math.isfinite(speed) or speed <= 0.0:
            raise ValueError(f"行人 {self.name} 的 speed_mps 必须为正有限数")
        object.__setattr__(self, "speed_mps", speed)
        if self.mode not in VALID_PEDESTRIAN_MODES:
            raise ValueError(
                f"行人 {self.name} 的 mode 必须属于 {VALID_PEDESTRIAN_MODES}，实际为 {self.mode!r}"
            )
        radius = float(self.radius_m)
        if not math.isfinite(radius) or radius <= 0.0:
            raise ValueError(f"行人 {self.name} 的 radius_m 必须为正有限数")
        object.__setattr__(self, "radius_m", radius)
        height = float(self.height_m)
        if not math.isfinite(height) or height <= 0.5:
            raise ValueError(f"行人 {self.name} 的 height_m 必须大于 0.5 m")
        object.__setattr__(self, "height_m", height)
        phase_offset = float(self.phase_offset_s)
        if not math.isfinite(phase_offset):
            raise ValueError(f"行人 {self.name} 的 phase_offset_s 必须为有限数")
        object.__setattr__(self, "phase_offset_s", phase_offset)
        if self.shirt_color_rgb is not None:
            if not isinstance(self.shirt_color_rgb, (list, tuple)) or len(self.shirt_color_rgb) != 3:
                raise ValueError(f"行人 {self.name} 的 shirt_color_rgb 必须为三元组")
            rgb = tuple(float(c) for c in self.shirt_color_rgb)
            if not all(math.isfinite(c) and 0.0 <= c <= 1.0 for c in rgb):
                raise ValueError(f"行人 {self.name} 的 shirt_color_rgb 分量必须位于 [0, 1]")
            object.__setattr__(self, "shirt_color_rgb", rgb)

    @property
    def length(self) -> float:
        """起终点间的欧氏路径长度（米）。"""
        return math.dist(self.start, self.end)

    def pose(self, sim_time_s: float) -> tuple[tuple[float, float, float], float, float]:
        """计算给定仿真时刻下的 ``(足底世界坐标, 朝向弧度, 步态累计秒数)``。"""
        sim_t = float(sim_time_s)
        if not math.isfinite(sim_t) or sim_t < 0.0:
            raise ValueError("sim_time_s 必须为非负有限数")
        t = max(0.0, sim_t + self.phase_offset_s)
        length = self.length
        travel = t * self.speed_mps / length
        walk_s = t
        if self.mode == "sine":
            phase = 2.0 * travel
            frac = 0.5 * (1.0 - math.cos(phase))
            forward = math.sin(phase) >= 0.0
        elif self.mode == "one_way":
            frac = min(travel, 1.0)
            forward = True
            walk_s = min(t, length / self.speed_mps)
        else:
            phase = travel % 2.0
            frac = phase if phase <= 1.0 else 2.0 - phase
            forward = phase < 1.0
        position = (
            self.end
            if self.mode == "one_way" and t >= length / self.speed_mps
            else tuple(a + frac * (b - a) for a, b in zip(self.start, self.end))
        )
        base_heading = math.atan2(self.end[1] - self.start[1], self.end[0] - self.start[0])
        heading = base_heading if forward else (base_heading + math.pi)
        return position, heading, walk_s


def parse_dynamic_pedestrians(raw: Any) -> tuple[AnimatedPedestrianSpec, ...]:
    """解析并校验实验配置中的 ``dynamic_pedestrians`` 列表。"""
    if raw is None:
        return ()
    if not isinstance(raw, list):
        raise ValueError("dynamic_pedestrians 必须为列表")
    specs: list[AnimatedPedestrianSpec] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"dynamic_pedestrians[{idx}] 必须为对象字典")
        name = item.get("name")
        if name in seen_names:
            raise ValueError(f"dynamic_pedestrians 存在重复名称: {name!r}")
        spec = AnimatedPedestrianSpec(
            name=name,  # type: ignore[arg-type]
            start=item.get("start"),  # type: ignore[arg-type]
            end=item.get("end"),  # type: ignore[arg-type]
            speed_mps=item.get("speed_mps", 0.65),
            mode=item.get("mode", "sine"),
            radius_m=item.get("radius_m", 0.24),
            height_m=item.get("height_m", 1.72),
            phase_offset_s=item.get("phase_offset_s", 0.0),
            shirt_color_rgb=item.get("shirt_color_rgb"),
        )
        seen_names.add(spec.name)
        specs.append(spec)
    return tuple(specs)


def _discover_biped_assets(data_dir: Path | str | None = None) -> tuple[Path, Path]:
    """定位本地 Isaac 骨骼人形模型与步行动画资产对。"""
    if data_dir is not None:
        assets = Path(data_dir) / "runtime_assets" / "walker"
        pair = (assets / "biped_demo_meters.usd", assets / "walk.skelanim.usd")
        if all(p.is_file() for p in pair):
            return pair
    isaac_env = os.environ.get("ISAAC_SIM_ROOT")
    candidates: list[Path] = [*Path(sys.executable).parents]
    if isaac_env:
        candidates.append(Path(isaac_env))
    candidates.append(Path.home() / "isaacsim")
    seen: set[Path] = set()
    for install in candidates:
        if install in seen:
            continue
        seen.add(install)
        cache = install / "extscache"
        if not cache.is_dir():
            continue
        body = sorted(
            cache.glob("isaacsim.replicator.agent.core-*/data/test_scenes/test_biped/biped_demo_meters.usd")
        )
        gait = sorted(
            cache.glob("omni.anim.retarget.core-*/data/rigs/Human/assets/walk.skelanim.usd")
        )
        if body and gait:
            return body[-1], gait[-1]
    raise FileNotFoundError(
        "未找到本地 Isaac 步行资产 biped_demo_meters.usd 与 walk.skelanim.usd"
    )


def _partition_costume_parts(points: np.ndarray, quads: np.ndarray) -> np.ndarray:
    """按绑定姿态坐标划定 7 类服饰材质子集，确保摆臂时袖口与腿部材质不串色。"""
    x, y, z = points[quads].mean(axis=1).T
    part = np.full(len(x), "Shirt", dtype="<U8")
    part[(y > 1.52) & (np.abs(x) < 0.092) | (np.abs(x) > 0.68)] = "Skin"
    part[(y > 1.64 + 0.8 * z) & (np.abs(x) < 0.10)] = "Hair"
    part[(y > 1.54) & (y < 1.635) & (z > 0.088)] = "Skin"
    part[(np.abs(x) > 0.64) & (np.abs(x) <= 0.68)] = "Trim"
    part[y < 1.075] = "Trim"
    part[y < 1.045] = "Pants"
    part[y < 0.105] = "Shoes"
    part[y < 0.018] = "Soles"
    return part


@lru_cache(maxsize=1)
def _build_walk_cycle(
    model_path: str, motion_path: str
) -> tuple[np.ndarray, float, np.ndarray, np.ndarray, float]:
    """在独立内存层预蒙皮 81 帧步行周期，并转换至局部 +X 向前、Z 向上坐标系。"""
    from pxr import Usd, UsdGeom, UsdSkel, Vt

    rig = Usd.Stage.CreateInMemory()
    human = UsdSkel.Root.Define(rig, "/Human")
    human.GetPrim().GetReferences().AddReference(model_path)
    skeleton = UsdSkel.Skeleton.Get(rig, "/Human/Root")
    body = UsdGeom.Mesh.Get(rig, "/Human/Body_Mesh")
    source = Usd.Stage.Open(motion_path)
    walk = UsdSkel.Animation(source.GetDefaultPrim())
    joints = walk.GetJointsAttr().Get()
    if joints != skeleton.GetJointsAttr().Get():
        raise ValueError("步行动画与人形模型骨架关节列表不一致")

    anim = UsdSkel.Animation.Define(rig, "/Walk")
    anim.CreateJointsAttr(joints)
    translations = anim.CreateTranslationsAttr()
    rotations = anim.CreateRotationsAttr()
    scales = anim.CreateScalesAttr()
    times = walk.GetTranslationsAttr().GetTimeSamples()
    unit_scale = float(UsdGeom.GetStageMetersPerUnit(source))
    for frame_idx, sample_t in enumerate(times):
        # 模型骨架采用米制，动画局部平移需乘以源舞台单位比例
        xyz = np.asarray(walk.GetTranslationsAttr().Get(sample_t)) * unit_scale
        translations.Set(Vt.Vec3fArray.FromNumpy(xyz), frame_idx)
        rotations.Set(walk.GetRotationsAttr().Get(sample_t), frame_idx)
        scales.Set(walk.GetScalesAttr().Get(sample_t), frame_idx)

    binding = UsdSkel.BindingAPI.Apply(skeleton.GetPrim())
    binding.CreateAnimationSourceRel().SetTargets([anim.GetPath()])
    cache = UsdSkel.Cache()
    cache.Populate(human, Usd.PrimDefaultPredicate)
    bones = cache.GetSkelQuery(skeleton)
    skin = cache.GetSkinningQuery(body.GetPrim())

    base_pts = body.GetPointsAttr().Get()
    quads = np.asarray(body.GetFaceVertexIndicesAttr().Get()).reshape(-1, 4)
    faces = np.ascontiguousarray(quads[:, (0, 1, 2, 0, 2, 3)].reshape(-1, 3))
    parts = np.repeat(_partition_costume_parts(np.asarray(base_pts), quads), 2)

    # 原始动画沿 +Z 行走、Y 向上：仅剥离匀速前移与平均横摆，保留真实步态起伏
    start_fwd = float(translations.Get(0)[0][2])
    cycle_m = float(translations.Get(len(times) - 1)[0][2] - start_fwd)
    mean_lat = float(np.mean([translations.Get(i)[0][0] for i in range(len(times) - 1)]))
    poses = np.empty((len(times), len(base_pts), 3), dtype=np.float32)
    for frame_idx, pose in enumerate(poses):
        pts = Vt.Vec3fArray(base_pts)
        if not skin.ComputeSkinnedPoints(bones.ComputeSkinningTransforms(frame_idx), pts, frame_idx):
            raise RuntimeError(f"步行周期第 {frame_idx} 帧骨骼蒙皮失败")
        pose[:] = np.asarray(pts)[:, [2, 0, 1]]
        pose[:, 0] -= start_fwd + cycle_m * frame_idx / (len(times) - 1)
        pose[:, 1] -= mean_lat
        pose[:, 2] -= float(pose[:, 2].min())
    native_height_m = float(np.median(poses[:, :, 2].max(axis=1)))
    return poses, cycle_m, faces, parts, native_height_m


def _bind_costume_materials(
    stage: Any,
    body_mesh: Any,
    parts: np.ndarray,
    actor_path: str,
    shirt_rgb: tuple[float, float, float],
) -> None:
    """为 7 类服饰分区创建并绑定 ``UsdPreviewSurface`` 材质子集。"""
    from pxr import Gf, Sdf, UsdGeom, UsdShade, Vt

    colors = {
        "Shirt": shirt_rgb,
        "Trim": (0.04, 0.05, 0.07),
        "Skin": (0.66, 0.34, 0.19),
        "Hair": (0.045, 0.025, 0.015),
        "Pants": (0.045, 0.075, 0.14),
        "Shoes": (0.022, 0.025, 0.032),
        "Soles": (0.65, 0.64, 0.60),
    }
    binding = UsdShade.MaterialBindingAPI.Apply(body_mesh.GetPrim())
    for part_name, color in colors.items():
        mat_path = f"{actor_path}/Looks/{part_name}"
        mat = UsdShade.Material.Define(stage, mat_path)
        shader = UsdShade.Shader.Define(stage, f"{mat_path}/Surface")
        shader.CreateIdAttr("UsdPreviewSurface")
        shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
        shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(0.78)
        mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
        indices = Vt.IntArray.FromNumpy(np.flatnonzero(parts == part_name).astype(np.int32))
        subset = binding.CreateMaterialBindSubset(part_name, indices)
        UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(mat)
    binding.SetMaterialBindSubsetsFamilyType(UsdGeom.Tokens.partition)


class _ActorHandle:
    """单个会话层行人实例的网格与独立同级运动学胶囊句柄。"""

    def __init__(
        self,
        spec: AnimatedPedestrianSpec,
        translate_op: Any,
        rotate_z_op: Any,
        points_attr: Any,
        extent_attr: Any,
        collider_translate_op: Any,
        scale_factor: float,
    ) -> None:
        self.spec = spec
        self.translate_op = translate_op
        self.rotate_z_op = rotate_z_op
        self.points_attr = points_attr
        self.extent_attr = extent_attr
        self.collider_translate_op = collider_translate_op
        self.scale_factor = scale_factor


class AnimatedPedestrianRig:
    """管理会话层内全部骨骼步行行人及其同级运动学胶囊碰撞体。

    可视网格挂于 ``/World/DynamicPedestrians/<name>/Body``（局部帧更新顶点与包围盒，
    父级 Xform 负责平移与偏航以原生配合 Fabric/RTX TLAS），运动学胶囊独立挂于同级
    ``/World/DynamicPedestrians/<name>_Collider`` 以避免嵌套刚体警告。
    """

    def __init__(
        self,
        stage: Any,
        specs: tuple[AnimatedPedestrianSpec, ...],
        *,
        data_dir: Path | str | None = None,
    ) -> None:
        from pxr import Gf, UsdGeom, UsdPhysics, Vt

        if (
            str(UsdGeom.GetStageUpAxis(stage)) != "Z"
            or abs(UsdGeom.GetStageMetersPerUnit(stage) - 1.0) > 1e-9
        ):
            raise ValueError("AnimatedPedestrianRig 需要米制 Z-up USD 场景")
        self.stage = stage
        self.specs = tuple(specs)
        self.model_path, self.motion_path = _discover_biped_assets(data_dir)
        self._poses, self._cycle_m, self._faces, parts, native_height_m = _build_walk_cycle(
            str(self.model_path), str(self.motion_path)
        )
        self._actors: list[_ActorHandle] = []
        self._update_count = 0

        previous_target = stage.GetEditTarget()
        try:
            stage.SetEditTarget(stage.GetSessionLayer())
            UsdGeom.Xform.Define(stage, PEDESTRIAN_ROOT_PATH)
            for idx, spec in enumerate(self.specs):
                actor_path = f"{PEDESTRIAN_ROOT_PATH}/{spec.name}"
                xform = UsdGeom.Xform.Define(stage, actor_path)
                translate_op = xform.AddTranslateOp()
                rotate_z_op = xform.AddRotateZOp()
                translate_op.Set(Gf.Vec3d(*spec.start))
                rotate_z_op.Set(0.0)

                body = UsdGeom.Mesh.Define(stage, f"{actor_path}/Body")
                body.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
                body.CreateFaceVertexCountsAttr(Vt.IntArray(len(self._faces), 3))
                body.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(self._faces.ravel()))
                body.CreateDoubleSidedAttr(True)
                points_attr = body.CreatePointsAttr()
                extent_attr = body.CreateExtentAttr()
                shirt = spec.shirt_color_rgb or _DEFAULT_SHIRTS[idx % len(_DEFAULT_SHIRTS)]
                _bind_costume_materials(stage, body, parts, actor_path, shirt)

                # 同级运动学胶囊碰撞体：不嵌套在网格节点下，兼容 PhysX 与 Go2 接触监测
                col_path = f"{PEDESTRIAN_ROOT_PATH}/{spec.name}_Collider"
                col_xform = UsdGeom.Xform.Define(stage, col_path)
                col_translate = col_xform.AddTranslateOp()
                col_translate.Set(
                    Gf.Vec3d(spec.start[0], spec.start[1], spec.start[2] + spec.height_m * 0.5)
                )
                rb_api = UsdPhysics.RigidBodyAPI.Apply(col_xform.GetPrim())
                rb_api.CreateRigidBodyEnabledAttr(True)
                rb_api.CreateKinematicEnabledAttr(True)
                capsule = UsdGeom.Capsule.Define(stage, f"{col_path}/Capsule")
                capsule.CreateAxisAttr(UsdGeom.Tokens.z)
                capsule.CreateRadiusAttr(spec.radius_m)
                capsule.CreateHeightAttr(max(0.2, spec.height_m - 2.0 * spec.radius_m))
                capsule.CreatePurposeAttr(UsdGeom.Tokens.guide)
                UsdGeom.Imageable(capsule.GetPrim()).CreateVisibilityAttr(UsdGeom.Tokens.invisible)
                UsdPhysics.CollisionAPI.Apply(capsule.GetPrim()).CreateCollisionEnabledAttr(True)

                scale_factor = float(spec.height_m / max(0.5, native_height_m))
                self._actors.append(
                    _ActorHandle(
                        spec=spec,
                        translate_op=translate_op,
                        rotate_z_op=rotate_z_op,
                        points_attr=points_attr,
                        extent_attr=extent_attr,
                        collider_translate_op=col_translate,
                        scale_factor=scale_factor,
                    )
                )
        finally:
            stage.SetEditTarget(previous_target)

    def _sample_local_pose(self, walk_seconds: float, speed_mps: float, scale_factor: float) -> np.ndarray:
        """按累计步行距离插值局部坐标步态顶点（足底始终贴齐 ``z=0``）。"""
        n_frames = len(self._poses)
        phase = (speed_mps * walk_seconds % self._cycle_m) * (n_frames - 1) / self._cycle_m
        idx = min(int(phase), n_frames - 2)
        blend = phase - idx
        local_pts = ((1.0 - blend) * self._poses[idx] + blend * self._poses[idx + 1]).astype(
            np.float32, copy=True
        )
        local_pts *= scale_factor
        local_pts[:, 2] -= float(local_pts[:, 2].min())
        return local_pts

    def update(
        self,
        sim_time_s: float,
        *,
        robot_xyz: tuple[float, float, float] | list[float] | None = None,
        mesh_update_stride: int = 2,
        mesh_lod_distance_m: float = 14.0,
    ) -> list[dict[str, Any]]:
        """在会话层更新全部行人的世界位姿、运动学胶囊与按距离分频的骨骼网格。

        位置/朝向始终每拍更新（纯 TLAS 矩阵变换，零 BLAS 重建）；
        高模蒙皮顶点仅在首帧或距机器人水平 ``<= mesh_lod_distance_m`` 且同层时按 ``mesh_update_stride`` 刷新，
        以避免 ``librtx.rtxsensor`` 多子帧重建 BLAS 过载。``robot_xyz`` 仅供渲染 LOD，绝不用于导航。
        """
        from pxr import Gf, Vt

        sim_t = float(sim_time_s)
        stride = max(1, int(mesh_update_stride))
        lod_dist = max(0.0, float(mesh_lod_distance_m))
        do_mesh_tick = (self._update_count == 0) or (self._update_count % stride == 0)
        rows: list[dict[str, Any]] = []
        previous_target = self.stage.GetEditTarget()
        try:
            self.stage.SetEditTarget(self.stage.GetSessionLayer())
            for handle in self._actors:
                spec = handle.spec
                pos, heading, walk_s = spec.pose(sim_t)
                near_robot = True
                if self._update_count > 0 and robot_xyz is not None and len(robot_xyz) >= 3:
                    near_robot = (
                        abs(pos[2] - float(robot_xyz[2])) <= 3.0
                        and math.hypot(pos[0] - float(robot_xyz[0]), pos[1] - float(robot_xyz[1])) <= lod_dist
                    )
                if self._update_count == 0 or (do_mesh_tick and near_robot):
                    local_pts = self._sample_local_pose(walk_s, spec.speed_mps, handle.scale_factor)
                    bounds = np.stack((local_pts.min(axis=0), local_pts.max(axis=0)))
                    handle.points_attr.Set(Vt.Vec3fArray.FromNumpy(local_pts))
                    handle.extent_attr.Set(Vt.Vec3fArray.FromNumpy(bounds))
                handle.translate_op.Set(Gf.Vec3d(*pos))
                handle.rotate_z_op.Set(math.degrees(heading))
                handle.collider_translate_op.Set(
                    Gf.Vec3d(pos[0], pos[1], pos[2] + spec.height_m * 0.5)
                )
                rows.append(
                    {
                        "name": spec.name,
                        "sim_time_s": round(sim_t, 4),
                        "position_m": [round(v, 4) for v in pos],
                        "heading_rad": round(heading, 5),
                    }
                )
        finally:
            self.stage.SetEditTarget(previous_target)
        self._update_count += 1
        return rows

    def summary(self) -> dict[str, Any]:
        """返回写入 ``result.json`` 的行人安装摘要（仅供事后核验）。"""
        return {
            "count": len(self.specs),
            "session_only": True,
            "navigation_input": False,
            "root_path": PEDESTRIAN_ROOT_PATH,
            "assets": {
                "model": self.model_path.name,
                "motion": self.motion_path.name,
            },
            "cycle_m": round(float(self._cycle_m), 4),
            "keyframes": int(len(self._poses)),
            "triangles": int(len(self._faces)),
            "actors": [
                {
                    "name": s.name,
                    "start": list(s.start),
                    "end": list(s.end),
                    "speed_mps": s.speed_mps,
                    "mode": s.mode,
                    "radius_m": s.radius_m,
                    "height_m": s.height_m,
                }
                for s in self.specs
            ],
        }


__all__ = [
    "AnimatedPedestrianRig",
    "AnimatedPedestrianSpec",
    "PEDESTRIAN_ROOT_PATH",
    "VALID_PEDESTRIAN_MODES",
    "parse_dynamic_pedestrians",
]
