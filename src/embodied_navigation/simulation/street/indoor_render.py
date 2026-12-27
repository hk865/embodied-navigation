"""室内原生渲染。只装彩色与深度相机，不装语义传感器，不发布世界状态。"""

import math

import numpy as np

from embodied_navigation.common.runtime_io import sha256_file
from .indoor_route import forward, habitat_route, indoor_poses, room_xyz


def _check_navmesh(finder, poses, height):
    """既查脚下落点，又查相邻点直行能否抵达，防止跨隔墙移动。"""
    base = poses[:, [0, 2, 1]] * [1, 1, -1] - [0, height, 0]
    if not all(finder.is_navigable(p) for p in base):
        raise ValueError("相机投影离开原生导航网")
    step = np.array([np.asarray(finder.try_step(a, b)) for a, b in zip(base, base[1:])])
    error = np.linalg.norm(base[1:] - step, axis=1)
    if not np.isfinite(error).all() or error.max() > 0.05:
        raise ValueError("直行步进被截断，请重新选择路线")
    return dict(navmesh_points=len(base), max_step_residual_m=float(error.max()),
                navmesh_edge_min_m=float(min(finder.distance_to_closest_obstacle(p) for p in base)))


def render_habitat(dataset, room, cfg, record, output):
    """预先核验连通性。不可达的负例不启动渲染器，也不输出虚构终点。"""
    import habitat_sim
    from habitat_sim.utils.common import quat_from_angle_axis

    scene = dataset / "val" / room["source"]
    source = scene / (scene.name.split("-", 1)[1] + ".basis.glb")
    nav = source.with_suffix(".navmesh")
    finder = habitat_sim.PathFinder()
    if not nav.is_file() or not finder.load_nav_mesh(str(nav)):
        raise FileNotFoundError(nav)
    track = habitat_route(finder, room)
    record.update(asset_sha256=sha256_file(source), navmesh_sha256=sha256_file(nav),
                  connected=track is not None, engine="Habitat-Sim")
    if (track is None) != (room["expect"] == "disconnected"):
        raise ValueError("导航网连通性与剧本不符")
    if track is None:
        record.update(status="disconnected", frames=0, sensors=None, ground_truth=None)
        return
    poses = np.array(list(indoor_poses(track, room_xyz(room["look"]), cfg)))
    record.update(_check_navmesh(finder, poses, cfg["rig_height_m"]))
    setup = habitat_sim.SimulatorConfiguration()
    setup.scene_dataset_config_file = str(dataset / "hm3d_annotated_basis.scene_dataset_config.json")
    setup.scene_id = str(source)
    setup.enable_physics = False
    setup.load_semantic_mesh = False
    agent = habitat_sim.agent.AgentConfiguration()
    specs = []
    for key, kind in [("rgb", habitat_sim.SensorType.COLOR), ("depth", habitat_sim.SensorType.DEPTH)]:
        spec = habitat_sim.CameraSensorSpec()
        spec.uuid, spec.sensor_type = key, kind
        spec.resolution = cfg["image_size"][::-1]
        spec.hfov = 90
        spec.position = [0.0, 0.0, 0.0]
        specs.append(spec)
    agent.sensor_specifications = specs
    sim = habitat_sim.Simulator(habitat_sim.Configuration(setup, [agent]))
    try:
        for i, pose in enumerate(poses):
            x, y, z, yaw, pitch = pose
            state = habitat_sim.AgentState()
            state.position = np.array([x, z, -y])
            state.rotation = (quat_from_angle_axis(math.radians(yaw - 90), np.array([0, 1, 0]))
                              * quat_from_angle_axis(math.radians(pitch), np.array([1, 0, 0])))
            sim.get_agent(0).set_state(state)
            obs = sim.get_sensor_observations()
            output(i, obs["rgb"][:, :, :3], obs["depth"].squeeze())
    finally:
        sim.close()
    return poses


def open_metric_stage(app, asset):
    """挂载米制舞台。相机和物理检查只写会话层。"""
    import omni.usd
    from pxr import UsdGeom

    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(asset)):
        raise RuntimeError("无法打开场景")
    for _ in range(240):
        app.update()
        if not ctx.get_stage_loading_status()[2]:
            break
    stage = ctx.get_stage()
    if (ctx.get_stage_loading_status()[2] or stage.GetCompositionErrors()
            or UsdGeom.GetStageMetersPerUnit(stage) != 1 or str(UsdGeom.GetStageUpAxis(stage)) != "Z"):
        raise RuntimeError("舞台载入未完成、组合有误或坐标约定发生变化")
    stage.SetEditTarget(stage.GetSessionLayer())
    return stage


def attach_rgbd(stage, cfg, focal_mm):
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom

    camera = UsdGeom.Camera.Define(stage, "/DeliveryCamera")
    transform = camera.AddTransformOp()
    w, h = cfg["image_size"]
    camera.GetFocalLengthAttr().Set(focal_mm)
    camera.GetHorizontalApertureAttr().Set(36)
    camera.GetVerticalApertureAttr().Set(36*h/w)
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(0.05, 350))
    rep.orchestrator.set_capture_on_play(False)
    product = rep.create.render_product("/DeliveryCamera", (w, h))
    rgb = rep.AnnotatorRegistry.get_annotator("rgb")
    depth = rep.AnnotatorRegistry.get_annotator("distance_to_image_plane")
    rgb.attach([product])
    depth.attach([product])
    return product, transform, rgb, depth


def render_hospital(app, asset, room, cfg, record, output):
    """在 USD 会话层放置相机，原始医院及其引用的资源保持只读。"""
    import omni.replicator.core as rep
    from pxr import Gf

    stage = open_metric_stage(app, asset)
    product, transform, rgb, depth = attach_rgbd(stage, cfg, 18)
    poses = np.array(list(indoor_poses(room["at"], np.asarray(room["look"]), cfg)))
    record.update(asset_sha256=sha256_file(asset), engine="Isaac Sim", connected=None)
    for i, pose in enumerate(poses):
        eye = Gf.Vec3d(*pose[:3])
        target = Gf.Vec3d(*(pose[:3] + forward(pose)))
        transform.Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())
        for _ in range(5 if i == 0 else 1):
            rep.orchestrator.step(rt_subframes=3, delta_time=0.0, pause_timeline=True)
        output(i, np.asarray(rgb.get_data())[:, :, :3], np.asarray(depth.get_data()).squeeze())
    return poses
