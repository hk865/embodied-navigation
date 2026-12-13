"""USD 会话层运动学动态行人生成与步进辅助模块。

本模块严格不保存任何资产或场景文件，所有行人刚体与外观均仅写入当前
``stage.GetSessionLayer()``。模块顶层不导入 ``pxr`` 或 Isaac Sim，以确保
纯 CPU 单元测试零仿真器依赖即可执行；仅在生成与步进时延迟加载 USD / RigidPrim。
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import re
from typing import Any, Sequence

ROOT_PRIM_PATH = "/World/DynamicPedestrians"
VALID_MODES = ("sine", "linear", "one_way")
_NAME_PATTERN = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


@dataclass(frozen=True)
class PedestrianPath:
    """描述单个水平往返或单向行走的运动学行人路径与包络尺寸。"""

    start: tuple[float, float, float]
    end: tuple[float, float, float]
    speed_mps: float = 0.6
    mode: str = "sine"
    name: str = "pedestrian_0"
    radius_m: float = 0.24
    height_m: float = 1.72

    def __post_init__(self) -> None:
        for attr in ("start", "end"):
            raw = getattr(self, attr)
            if len(raw) != 3:
                raise ValueError(f"{attr} 必须是三维坐标 (x, y, z)")
            coords = tuple(float(v) for v in raw)
            if not all(math.isfinite(v) for v in coords):
                raise ValueError(f"{attr} 包含非有限数值")
            object.__setattr__(self, attr, coords)
        if abs(self.start[2] - self.end[2]) > 1e-6:
            raise ValueError("行人路径必须保持水平（起点与终点 z 坐标须一致）")
        if self.length <= 1e-6:
            raise ValueError("行人路径起点与终点必须相距大于 1e-6 m")
        for attr in ("speed_mps", "radius_m", "height_m"):
            val = float(getattr(self, attr))
            if not math.isfinite(val) or val <= 0.0:
                raise ValueError(f"{attr} 必须为有限正数，实际为 {val!r}")
            object.__setattr__(self, attr, val)
        if self.mode not in VALID_MODES:
            raise ValueError(f"行人运动模式须为 {VALID_MODES} 之一，实际为 {self.mode!r}")
        if not isinstance(self.name, str) or not _NAME_PATTERN.fullmatch(self.name):
            raise ValueError(f"行人名称 {self.name!r} 不符合 USD prim 标识符要求")

    @property
    def length(self) -> float:
        """返回起终点之间的水平欧氏距离（m）。"""
        return math.dist(self.start, self.end)

    def pose(self, sim_time_s: float) -> tuple[tuple[float, float, float], float]:
        """计算给定仿真时刻的行人脚底世界坐标与朝向角（rad）。"""
        t = float(sim_time_s)
        if not math.isfinite(t) or t < 0.0:
            raise ValueError(f"仿真时间必须非负且有限，实际为 {sim_time_s!r}")
        travel = t * self.speed_mps / self.length
        if self.mode == "sine":
            # 正弦往返使端点处速度平滑过零，避免突兀换向。
            phase = 2.0 * travel
            fraction = 0.5 * (1.0 - math.cos(phase))
            forward = math.sin(phase) >= 0.0
        elif self.mode == "one_way":
            fraction = min(travel, 1.0)
            forward = True
        else:
            phase = travel % 2.0
            fraction = phase if phase <= 1.0 else 2.0 - phase
            forward = phase < 1.0
        if self.mode == "one_way" and travel >= 1.0:
            position = self.end
        else:
            position = tuple(a + fraction * (b - a) for a, b in zip(self.start, self.end))
        heading = math.atan2(self.end[1] - self.start[1], self.end[0] - self.start[0])
        if not forward:
            heading = math.atan2(math.sin(heading + math.pi), math.cos(heading + math.pi))
        return position, heading


def parse_pedestrians(raw: Any) -> tuple[PedestrianPath, ...]:
    """解析并校验实验配置中的 ``dynamic_pedestrians`` 列表。"""
    if raw is None:
        return ()
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes, dict)):
        raise ValueError("dynamic_pedestrians 必须为配置对象列表")
    specs: list[PedestrianPath] = []
    seen_names: set[str] = set()
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            raise ValueError(f"dynamic_pedestrians[{idx}] 必须为 JSON 对象")
        if "start" not in item or "end" not in item:
            raise ValueError(f"dynamic_pedestrians[{idx}] 缺少必需的 start / end 字段")
        spec = PedestrianPath(
            start=tuple(item["start"]),
            end=tuple(item["end"]),
            speed_mps=float(item.get("speed_mps", 0.6)),
            mode=str(item.get("mode", "sine")),
            name=str(item.get("name", f"pedestrian_{idx}")),
            radius_m=float(item.get("radius_m", 0.24)),
            height_m=float(item.get("height_m", 1.72)),
        )
        if spec.name in seen_names:
            raise ValueError(f"dynamic_pedestrians 存在重复名称: {spec.name!r}")
        seen_names.add(spec.name)
        specs.append(spec)
    return tuple(specs)


class KinematicPedestrianActor:
    """持有单个会话层运动学行人句柄并统计与机器人的几何距离。"""

    def __init__(self, stage: Any, path: PedestrianPath, prim_path: str, translate_op: Any, rotate_op: Any) -> None:
        self.stage = stage
        self.path = path
        self.prim_path = prim_path
        self._translate_op = translate_op
        self._rotate_op = rotate_op
        self._rigid_prim = None
        self.samples = 0
        self.travel_m = 0.0
        self.first_position_m: list[float] | None = None
        self.last_position_m: list[float] | None = None
        self.min_robot_distance_xy_m: float | None = None
        self.min_robot_distance_3d_m: float | None = None
        self.min_distance_sim_time_s: float | None = None

    def attach_physics(self) -> None:
        """在 ``setup_physics()`` 后绑定 RigidPrim，使 Fabric/PhysX 同步跟踪运动学变换。"""
        from isaacsim.core.experimental.prims import RigidPrim

        self._rigid_prim = RigidPrim(self.prim_path, reset_xform_op_properties=False)

    def update(self, sim_time_s: float) -> dict[str, Any]:
        """在物理步进前将行人更新到当前仿真时刻的目标位姿。"""
        position, heading = self.path.pose(sim_time_s)
        if self._rigid_prim is not None:
            half = 0.5 * heading
            self._rigid_prim.set_world_poses(
                positions=[list(position)],
                orientations=[[math.cos(half), 0.0, 0.0, math.sin(half)]],
            )
        else:
            from pxr import Gf, Usd

            previous_target = self.stage.GetEditTarget()
            try:
                self.stage.SetEditTarget(Usd.EditTarget(self.stage.GetSessionLayer()))
                self._translate_op.Set(Gf.Vec3d(*position))
                self._rotate_op.Set(math.degrees(heading))
            finally:
                self.stage.SetEditTarget(previous_target)
        pos_list = [float(v) for v in position]
        if self.first_position_m is None:
            self.first_position_m = list(pos_list)
        if self.last_position_m is not None:
            self.travel_m += math.dist(self.last_position_m, pos_list)
        self.last_position_m = pos_list
        self.samples += 1
        return {
            "name": self.path.name,
            "prim_path": self.prim_path,
            "sim_time_s": float(sim_time_s),
            "position_m": pos_list,
            "heading_rad": float(heading),
        }

    def observe_robot(self, sim_time_s: float, robot_xyz: Sequence[float]) -> dict[str, float] | None:
        """记录本步机器人质心与该行人中心之间的水平/三维最小距离。"""
        if self.last_position_m is None:
            return None
        rx, ry, rz = (float(robot_xyz[0]), float(robot_xyz[1]), float(robot_xyz[2]))
        px, py, pz = self.last_position_m
        dist_xy = math.hypot(rx - px, ry - py)
        ped_center_z = pz + 0.5 * self.path.height_m
        dist_3d = math.sqrt((rx - px) ** 2 + (ry - py) ** 2 + (rz - ped_center_z) ** 2)
        if self.min_robot_distance_xy_m is None or dist_xy < self.min_robot_distance_xy_m:
            self.min_robot_distance_xy_m = dist_xy
            self.min_distance_sim_time_s = float(sim_time_s)
        if self.min_robot_distance_3d_m is None or dist_3d < self.min_robot_distance_3d_m:
            self.min_robot_distance_3d_m = dist_3d
        return {"dist_xy_m": dist_xy, "dist_3d_m": dist_3d}

    def summary(self) -> dict[str, Any]:
        """导出供 ``result.json`` 存档的行人运动与交会摘要。"""
        return {
            "name": self.path.name,
            "prim_path": self.prim_path,
            "mode": self.path.mode,
            "speed_mps": self.path.speed_mps,
            "radius_m": self.path.radius_m,
            "height_m": self.path.height_m,
            "start_m": list(self.path.start),
            "end_m": list(self.path.end),
            "path_length_m": self.path.length,
            "samples": self.samples,
            "travel_m": self.travel_m,
            "first_position_m": self.first_position_m,
            "last_position_m": self.last_position_m,
            "min_robot_distance_xy_m": self.min_robot_distance_xy_m,
            "min_robot_distance_3d_m": self.min_robot_distance_3d_m,
            "min_distance_sim_time_s": self.min_distance_sim_time_s,
            "physics_attached": self._rigid_prim is not None,
        }


class KinematicPedestrianGroup:
    """批量管理会话层所有动态行人实例的生命周期与汇总。"""

    def __init__(self, actors: Sequence[KinematicPedestrianActor]) -> None:
        self.actors = tuple(actors)

    def attach_physics(self) -> None:
        for actor in self.actors:
            actor.attach_physics()

    def update(self, sim_time_s: float) -> list[dict[str, Any]]:
        return [actor.update(sim_time_s) for actor in self.actors]

    def observe_robot(self, sim_time_s: float, robot_xyz: Sequence[float]) -> list[dict[str, Any]]:
        rows: list[dict[str, Any]] = []
        for actor in self.actors:
            dist = actor.observe_robot(sim_time_s, robot_xyz)
            if actor.last_position_m is not None:
                row: dict[str, Any] = {
                    "name": actor.path.name,
                    "sim_time_s": float(sim_time_s),
                    "position_m": list(actor.last_position_m),
                }
                if dist is not None:
                    row.update(dist)
                rows.append(row)
        return rows

    def summary(self) -> dict[str, Any]:
        return {
            "session_layer_only": True,
            "count": len(self.actors),
            "actors": [actor.summary() for actor in self.actors],
        }


def _define_part(stage: Any, shape_cls: Any, path: str, *, translate: tuple[float, float, float], color: tuple[float, float, float], **attrs: float) -> None:
    """在会话层定义带碰撞和醒目纯色的可视人形部件。"""
    from pxr import Gf, UsdGeom, UsdPhysics

    shape = shape_cls.Define(stage, path)
    shape.CreateAxisAttr().Set(UsdGeom.Tokens.z) if hasattr(shape, "CreateAxisAttr") else None
    for name, value in attrs.items():
        getattr(shape, f"Create{name}Attr")().Set(float(value))
    xform = UsdGeom.Xformable(shape.GetPrim())
    xform.AddTranslateOp().Set(Gf.Vec3d(*translate))
    shape.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    UsdPhysics.CollisionAPI.Apply(shape.GetPrim())


def spawn_kinematic_pedestrians(stage: Any, specs: Sequence[PedestrianPath]) -> KinematicPedestrianGroup:
    """仅在 ``stage.GetSessionLayer()`` 内生成带碰撞体与可视几何的运动学行人。"""
    if not specs:
        return KinematicPedestrianGroup(())
    from pxr import Gf, Usd, UsdGeom, UsdPhysics

    actors: list[KinematicPedestrianActor] = []
    with Usd.EditContext(stage, stage.GetSessionLayer()):
        UsdGeom.Xform.Define(stage, ROOT_PRIM_PATH)
        for spec in specs:
            prim_path = f"{ROOT_PRIM_PATH}/{spec.name}"
            root_xform = UsdGeom.Xform.Define(stage, prim_path)
            root_prim = root_xform.GetPrim()
            rigid = UsdPhysics.RigidBodyAPI.Apply(root_prim)
            rigid.CreateKinematicEnabledAttr().Set(True)

            start_pos, heading = spec.pose(0.0)
            translate_op = root_xform.AddTranslateOp()
            rotate_op = root_xform.AddRotateZOp()
            translate_op.Set(Gf.Vec3d(*start_pos))
            rotate_op.Set(math.degrees(heading))

            scale = spec.height_m / 1.72
            radius = spec.radius_m
            geom_root = f"{prim_path}/Geometry"
            UsdGeom.Xform.Define(stage, geom_root)

            # 躯干采用醒目橙红色胶囊体，双腿与头部区分材质颜色以便 RTX LiDAR 与 RGB 识别。
            _define_part(
                stage, UsdGeom.Capsule, f"{geom_root}/Torso",
                translate=(0.0, 0.0, 1.06 * scale), color=(0.86, 0.28, 0.14),
                Radius=min(radius, 0.22), Height=0.46 * scale,
            )
            leg_radius = min(0.085, max(0.055, radius * 0.36))
            leg_offset = max(leg_radius + 0.02, radius * 0.42)
            for side, y_off in (("LegLeft", leg_offset), ("LegRight", -leg_offset)):
                _define_part(
                    stage, UsdGeom.Cylinder, f"{geom_root}/{side}",
                    translate=(0.0, y_off, 0.37 * scale), color=(0.16, 0.22, 0.36),
                    Radius=leg_radius, Height=0.74 * scale,
                )
            _define_part(
                stage, UsdGeom.Sphere, f"{geom_root}/Head",
                translate=(0.0, 0.0, 1.59 * scale), color=(0.90, 0.72, 0.58),
                Radius=0.12 * scale,
            )

            actors.append(KinematicPedestrianActor(stage, spec, prim_path, translate_op, rotate_op))
    return KinematicPedestrianGroup(actors)
