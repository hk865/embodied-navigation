"""Isaac Lab 并行 Go2、机身 IMU、腿部接触及独立地形碰撞网格。"""

import numpy as np

from embodied_navigation.robot.unitree.robogauge.contract import OFFICIAL_NAMES, Q0


LEGS = ("FR", "FL", "RR", "RL")


def terrain_profile(kind, rng):
    """生成沿行进方向的地表截面，原点为出生面，台阶包含垂直踢面。"""
    if kind == "stairs":
        x = [-4.0, 0.28]
        h = [0.0, 0.0]
        height = rng.uniform(0.04, 0.085)
        for i, level in enumerate([1, 2, 3, 2, 1, 0]):
            x.extend([x[-1], 0.28 + (i + 1) * 0.29])
            h.extend([level * height] * 2)
        return np.r_[x, 4.0], np.r_[h, 0.0]
    if kind == "steep_stairs":
        x = [-4.0, 0.25]
        h = [0.0, 0.0]
        height = rng.uniform(0.095, 0.145)
        for i, level in enumerate([1, 2, 3, 4, 3, 2, 1, 0]):
            x.extend([x[-1], 0.25 + (i + 1) * 0.28])
            h.extend([level * height] * 2)
        return np.r_[x, 4.0], np.r_[h, 0.0]
    if kind == "rough":
        x = np.linspace(-4, 4, 81)
        heights = rng.uniform(-0.03, 0.03, len(x))
        return x, heights - heights[len(x) // 2]
    if kind == "high_friction_rough":
        x = np.linspace(-4, 4, 81)
        heights = rng.uniform(-0.055, 0.055, len(x))
        return x, heights - heights[len(x) // 2]
    if kind == "blocked_wall":
        return np.array([-4.0, 4.0]), np.array([0.0, 0.0])
    x = np.array([-4.0, 4.0])
    return x, x * (rng.uniform(0.08, 0.18) if kind == "slope" else 0.0)


def _append_box_mesh(vertices, triangles, x0, x1, y0, y1, z0, z1):
    """向静态碰撞网格追加封闭六面体刚性障碍墙，外法线严格朝外。"""
    base = len(vertices)
    vertices.extend([
        (x0, y0, z0), (x1, y0, z0), (x1, y1, z0), (x0, y1, z0),
        (x0, y0, z1), (x1, y0, z1), (x1, y1, z1), (x0, y1, z1),
    ])
    # 顶面(+z)、底面(-z)、左面(-x)、右面(+x)、前面(-y)、后面(+y)
    faces = [
        (4, 5, 6), (4, 6, 7),
        (0, 3, 2), (0, 2, 1),
        (0, 4, 7), (0, 7, 3),
        (1, 2, 6), (1, 6, 5),
        (0, 1, 5), (0, 5, 4),
        (3, 7, 6), (3, 6, 2),
    ]
    triangles.extend([(base + a, base + b, base + c) for a, b, c in faces])


def _terrain_material_group(kind):
    """将地形映射到三种静态摩擦材质组之一。"""
    if kind == "slippery_low_friction":
        return "Ice"
    if kind == "high_friction_rough":
        return "HighGrip"
    return "Ground"


def add_terrain(stage, origins, terrains, rng):
    """按摩擦材料合并静态网格，避免逐环境创建大量独立刚体。"""
    from pxr import PhysxSchema, UsdGeom, UsdPhysics, UsdShade
    from pxr import Vt

    material_params = {
        "Ice": (0.06, 0.04),
        "HighGrip": (1.80, 1.60),
        "Ground": (0.85, 0.70),
    }
    for name, (static_mu, dynamic_mu) in material_params.items():
        vertices, triangles = [], []
        for (ox, oy, oz), kind in zip(origins, terrains):
            if _terrain_material_group(kind) != name:
                continue
            x, h = terrain_profile(kind, rng)
            base = len(vertices)
            for xi, zi in zip(x, h):
                vertices.extend([(ox + xi, oy - 4, oz + zi), (ox + xi, oy + 4, oz + zi)])
            for j in range(base, len(vertices) - 2, 2):
                triangles.extend([(j, j + 2, j + 1), (j + 2, j + 3, j + 1)])
            if kind == "blocked_wall":
                # 前后各布置一道实体障碍墙，使机器狗行进约一秒即顶死墙面但腿部继续蹬踏
                _append_box_mesh(vertices, triangles, ox + 0.50, ox + 0.70, oy - 4.0, oy + 4.0, oz, oz + 0.65)
                _append_box_mesh(vertices, triangles, ox - 0.70, ox - 0.50, oy - 4.0, oy + 4.0, oz, oz + 0.65)
        if not vertices:
            continue
        mesh = UsdGeom.Mesh.Define(stage, "/World/" + name)
        mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(np.asarray(vertices, dtype=np.float32)))
        mesh.CreateFaceVertexIndicesAttr(np.asarray(triangles).ravel().tolist())
        mesh.CreateFaceVertexCountsAttr([3] * len(triangles))
        mesh.CreateSubdivisionSchemeAttr("none")
        UsdPhysics.CollisionAPI.Apply(mesh.GetPrim())
        material = UsdShade.Material.Define(stage, "/World/" + name + "Material")
        props = UsdPhysics.MaterialAPI.Apply(material.GetPrim())
        props.CreateStaticFrictionAttr(static_mu)
        props.CreateDynamicFrictionAttr(dynamic_mu)
        PhysxSchema.PhysxMaterialAPI.Apply(material.GetPrim()).CreateFrictionCombineModeAttr("min")
        UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material, materialPurpose="physics")


def create_scene(asset, terrains, rng, device):
    """使用本地训练资产、显式力矩及 PhysX 实测传感器建立场景。"""
    import isaaclab.sim as sim_utils
    from isaaclab.actuators import ImplicitActuatorCfg
    from isaaclab.assets import ArticulationCfg
    from isaaclab.scene import InteractiveScene, InteractiveSceneCfg
    from isaaclab.sensors import ImuCfg
    from isaaclab_physx.sensors import ContactSensorCfg
    from isaaclab.utils.configclass import configclass

    def spawn_robot(path, cfg, **kwargs):
        prim = sim_utils.spawn_from_usd(path, cfg, **kwargs)
        for leg in LEGS:
            child = f"{prim.GetPath()}/Geometry/base/{leg}_hip/{leg}_thigh/{leg}_calf"
            sim_utils.activate_contact_sensors(child)
        return prim

    @configclass
    class Go2SceneCfg(InteractiveSceneCfg):
        """机器人、机身 IMU 与每条腿的小腿合并足端刚体。"""

        robot = ArticulationCfg(
            prim_path="{ENV_REGEX_NS}/Robot",
            spawn=sim_utils.UsdFileCfg(
                usd_path=str(asset), func=spawn_robot,
                articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                    enabled_self_collisions=False, solver_position_iteration_count=8,
                    solver_velocity_iteration_count=4)),
            init_state=ArticulationCfg.InitialStateCfg(
                pos=(0, 0, 0.35), joint_pos=dict(zip(OFFICIAL_NAMES, Q0))),
            actuators={"legs": ImplicitActuatorCfg(
                joint_names_expr=[".*"], stiffness=0.0, damping=0.0,
                effort_limit_sim=23.4, velocity_limit_sim=30.0)})
        imu = ImuCfg(prim_path="{ENV_REGEX_NS}/Robot/Geometry/base")


    sim = sim_utils.SimulationContext(sim_utils.SimulationCfg(device=device, dt=0.005))
    cfg = Go2SceneCfg(num_envs=len(terrains), env_spacing=9.0,
                     lazy_sensor_update=False, filter_collisions=False)
    surfaces = sorted({f"/World/{_terrain_material_group(name)}" for name in terrains})
    for leg in LEGS:
        parent = "{ENV_REGEX_NS}/Robot/Geometry/base"
        sensor = ContactSensorCfg(prim_path=f"{parent}/{leg}_hip/{leg}_thigh/{leg}_calf",
                                  filter_prim_paths_expr=surfaces, track_contact_points=True,
                                  max_contact_data_count_per_prim=16)
        setattr(cfg, leg, sensor)
    scene = InteractiveScene(cfg)
    add_terrain(sim_utils.get_current_stage(), scene.env_origins.cpu().numpy(), terrains, rng)
    sim.reset()
    return sim, scene
