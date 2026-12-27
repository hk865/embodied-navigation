"""独立构建伊斯坦布尔街景派生层，在没有控制器和传感器时核对静态支撑。"""

from datetime import datetime, timezone
from pathlib import Path
import shutil
import traceback

from embodied_navigation.common.geometry.rigid import pose_from_xyz_yaw
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root
from .assets import ISTANBUL, REVISION, URBANVERSE
from .launch import check_volume, freeze


ROAD = "/World/NonWalkable_008/mesh/mesh"
LEFT = "/World/Walkable_004/mesh_left/mesh"
RIGHT = "/World/Walkable_004/mesh_right/mesh"
STREET_SURFACES = (ROAD, LEFT, LEFT + "_01", RIGHT)
WORLD_HASH = "c837aad8481ad19d0c78f0b71d5689da8fa660a6944ba7524dce7d6c524f6d40"


def source_files(source):
    """派生层只引用原件，主 USD 哈希无法发现子网格被替换或贴图别名丢失。"""
    textures = source / "SubUSDs/textures"
    if (source / "SubUSDs/materials/textures").resolve(strict=True) != textures.resolve(strict=True):
        raise ValueError("街道贴图别名与核验时不同")
    return {p.relative_to(source).as_posix(): sha256_file(p) for p in sorted(source.rglob("*")) if p.is_file()}


def _disable_unused_templates(stage):
    """原件三份未绑定模板引用缺失的材质库，先检查关系和继承绑定再在强层停用。"""
    from pxr import UsdShade

    templates = ["/World/Looks/" + name for name in
                 ("material_tmp", "material_walkable_stair_base", "material_walkable_stair_base2")]
    targets = {str(t) for p in stage.Traverse() for r in p.GetRelationships() for t in r.GetTargets()}
    bound = {str(UsdShade.MaterialBindingAPI(p).ComputeBoundMaterial()[0].GetPath())
             for p in stage.Traverse() if p.GetTypeName() in ("Mesh", "GeomSubset")}
    if (targets | bound).intersection(templates):
        raise ValueError("缺少依赖的模板已被用于场景，不可直接停用")
    for path in templates:
        stage.GetPrimAtPath(path).SetActive(False)
    return templates


def compose(original: Path, folder: Path):
    """强层只修复已知场景，保留原有 19 个网格碰撞体和材质引用。"""
    from pxr import Usd, UsdGeom, UsdPhysics

    if sha256_file(original / "World0.usd") != WORLD_HASH:
        raise ValueError("街景入口与核对的版本不符")
    assets = folder / "source"
    assets.mkdir()
    shutil.copyfile(original / "World0.usd", assets / "World0.usd")
    shutil.copytree(original / "SubUSDs", assets / "SubUSDs")
    (assets / "SubUSDs/materials/textures").symlink_to("../textures", target_is_directory=True)
    stage = Usd.Stage.CreateNew(str(folder / "street.usda"))
    layer = stage.GetRootLayer()
    layer.subLayerPaths.append("./source/World0.usd")
    # 原件为 Scope。预先建立原生机器人需要的 Xform，避免在 Fabric 挂接后改换整棵根图元的类型。
    stage.SetDefaultPrim(UsdGeom.Xform.Define(stage, "/World").GetPrim())
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    # 调试射线标记须在任何渲染器挂接前停用。只用原网格，避免隐形无限平面填补缺口。
    stage.GetPrimAtPath("/Visuals").SetActive(False)
    templates = _disable_unused_templates(stage)
    planes = [p for p in stage.Traverse() if p.GetTypeName() == "Plane" and p.HasAPI(UsdPhysics.CollisionAPI)]
    if len(planes) != 21:
        raise ValueError("原件共面碰撞数量已变更")
    for p in planes:
        p.SetActive(False)
    scene = stage.GetPrimAtPath("/physicsScene")
    scene.GetAttribute("physxScene:enableGPUDynamics").Set(False)
    scene.GetAttribute("physxScene:broadphaseType").Set("MBP")
    stage.GetPrimAtPath("/World/skyLight").GetAttribute("inputs:intensity").Set(1250.0)
    layer.Save()
    active = [str(p.GetPath()) for p in stage.Traverse()
              if p.HasAPI(UsdPhysics.CollisionAPI) and UsdPhysics.CollisionAPI(p).GetCollisionEnabledAttr().Get()]
    if stage.GetCompositionErrors() or len(active) != 19 or not set(STREET_SURFACES).issubset(active):
        raise RuntimeError("组合层缺少地面、道具碰撞或依赖项")
    return dict(active_colliders=active, planes_disabled=len(planes), visual_markers_active=False,
                unused_templates_disabled=templates, source_files=source_files(assets),
                dome_intensity=1250.0, renderer="RTX", physics="CPU", texture_alias="SubUSDs/materials/textures")


def _samples(spawn, frontage):
    """两处出生区各九点及两侧路缘，分别核实地面、路面与四厘米高差。"""
    pose = pose_from_xyz_yaw(frontage["spawn"], frontage["spawn_yaw"])
    for x in (-0.45, 0, 0.45):
        for y in (-0.30, 0, 0.30):
            yield spawn[0] + x, spawn[1] + y, ROAD, 0.30
            q = pose @ [x, y, 0, 1]
            yield float(q[0]), float(q[1]), RIGHT, 0.34
    for x in (-6.4, -3.5, 2.5, 4.6, 6.0):
        for y, expected in [(-2.25, LEFT), (-2.55, ROAD), (-6.15, ROAD), (-6.55, RIGHT)]:
            yield x, y, expected, 0.30 if expected == ROAD else 0.34


def preflight(app, scene, spawn, frontage):
    """支撑审计使用独立会话，审计用落球不保存到资产或任何机器人录制。"""
    import carb
    import omni.usd
    import omni.physx
    import isaacsim.core.experimental.utils.app as au
    from isaacsim.core.simulation_manager import SimulationManager
    from pxr import UsdGeom, UsdPhysics, Gf

    ctx = omni.usd.get_context()
    if not ctx.open_stage(str(scene)):
        raise RuntimeError("无法打开派生舞台")
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    if stage.GetPrimAtPath("/Visuals").IsActive() or stage.GetCompositionErrors():
        raise RuntimeError("不得保留调试图元或错误引用")
    balls = []
    px, py, _ = frontage["spawn"]
    for x, y, z in [(spawn[0], spawn[1], 0.30), (-6.4, -1.80, 0.34), (6.0, -7, 0.34), (px, py, 0.34)]:
        ball = UsdGeom.Sphere.Define(stage, "/Audit/Drop_" + str(len(balls)))
        ball.CreateRadiusAttr(0.06)
        ball.AddTranslateOp().Set(Gf.Vec3d(x, y, 1.4))
        UsdPhysics.CollisionAPI.Apply(ball.GetPrim())
        UsdPhysics.RigidBodyAPI.Apply(ball.GetPrim())
        UsdPhysics.MassAPI.Apply(ball.GetPrim()).CreateMassAttr(0.1)
        balls.append((ball, z + 0.06))
    SimulationManager.enable_fabric(False)
    SimulationManager.setup_simulation(dt=0.005, device="cpu")
    carb.settings.get_settings().set_bool("/physics/updateToUsd", True)
    au.play()
    app.update()
    query = omni.physx.get_physx_scene_query_interface()
    rays = []
    for x, y, path, z in _samples(spawn, frontage):
        # 首轮在停靠车辆内发射时得到零距离。保留该点，另从车顶以上做车体遮挡反例。
        car_sample = (x, y) == (-3.5, -6.55)
        height = 3.0 if car_sample else 1.0
        hit = query.raycast_closest(carb.Float3(x, y, height), carb.Float3(0.0, 0.0, -1.0), height + 0.2)
        collider = str(hit.get("collision", ""))
        actual = float(hit["position"][2]) if hit["hit"] else None
        exposed = collider == path and actual is not None and abs(actual - z) < 0.005
        blocked = "/Object_47_car_" in collider and actual is not None and actual > z
        rays.append(dict(x=x, y=y, origin_z=height, ground_collider=path, ground_z=z, collider=collider,
                         measured_z=actual, ground_exposed=exposed, expected_occluded=car_sample,
                         passed=blocked if car_sample else exposed))
    trace = []
    for step in range(300):
        SimulationManager.step(steps=1, update_fabric=False)
        omni.physx.get_physx_simulation_interface().fetch_results()
        omni.physx.get_physx_interface().update_transformations(False, True, False, False)
        trace.append([float(ball.ComputeLocalToWorldTransform(0).ExtractTranslation()[2]) for ball, _ in balls])
    checks = [dict(expected_z=z, final_z=trace[-1][i], min_z=min(t[i] for t in trace),
                   passed=all(abs(t[i] - z) < 0.01 for t in trace[-20:])) for i, (_, z) in enumerate(balls)]
    return dict(rays=rays, spheres=checks, heights_m=trace, steps=len(trace), period_s=0.005,
                passed=all(r["passed"] for r in rays + checks))


def prepare_urbanverse():
    from embodied_navigation.simulation.dynanav.capture.scene import start_simulation_app

    root = data_root()
    check_volume(root)
    source = root / "runtime_assets/street/urbanverse" / ISTANBUL
    folder = root / "runs/street-game-simulation" / datetime.now(timezone.utc).strftime("urbanverse-ready-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    meta = freeze(folder)
    meta.update(origin=f"{URBANVERSE}/tree/{REVISION}/{ISTANBUL}", source_sha256=WORLD_HASH,
                credit="UCLA-VAIL，Liu 等，UrbanVerse，CC BY 4.0，另建贴图别名及物理覆盖层",
                scene="street.usda", source=str(source.relative_to(root)), ground_truth="private/support.json",
                clock="独立物理步每步五毫秒", frames="场地米制右手系，竖直轴向上", sensors=None)
    app = None
    target = folder / "manifest.json"
    atomic_write_json(target, meta)
    try:
        # 本机 Kit 启动前加载独立的 pxr 会与其自带插件冲突，先初始化 Kit 再导入 USD。
        app = start_simulation_app(False, log_to_stdout=True)
        meta.update(compose(source, folder))
        meta["scene_sha256"] = sha256_file(folder / "street.usda")
        config = load_json(folder / "config/urbanverse_go2.json")
        frontage = load_json(folder / "config/frontage_go2.json")
        checks = preflight(app, folder / "street.usda", config["spawn"], frontage)
        meta["spawn_sha256"] = {name: sha256_file(folder / "config" / name)
                                for name in ("urbanverse_go2.json", "frontage_go2.json")}
        (folder / "private").mkdir(mode=0o700)
        atomic_write_json(folder / "private/support.json", checks, allow_nan=False, indent=2)
        meta.update(status="verified" if checks["passed"] else "inspect_support",
                    exposed=sum(x["ground_exposed"] for x in checks["rays"]),
                    rays_passed=sum(x["passed"] for x in checks["rays"]),
                    drops_passed=sum(x["passed"] for x in checks["spheres"]))
        print(meta["status"], meta["rays_passed"], meta["drops_passed"], flush=True)
        return checks["passed"]
    except BaseException:
        meta.update(status="incomplete", error=traceback.format_exc())
        raise
    finally:
        atomic_write_json(target, meta, ensure_ascii=False, indent=2)
        if app:
            app.close(exit_code=int(meta["status"] != "verified"))
