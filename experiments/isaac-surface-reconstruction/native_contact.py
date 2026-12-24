"""在新 Isaac 进程用真实重力落球，只给预测桌面启用三角网格碰撞。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from embodied_navigation.common.runtime_io import load_json, atomic_write_json, sha256_file
from capture_rig import attach_camera, camera_transform


def gravity(stage):
    """两种接触实验使用相同的重力场和连续碰撞检测。"""
    from pxr import UsdPhysics, PhysxSchema, Gf

    stage.SetTimeCodesPerSecond(120.)
    scene = UsdPhysics.Scene.Define(stage, "/World/Physics")
    scene.CreateGravityDirectionAttr(Gf.Vec3f(0., 0., -1.))
    scene.CreateGravityMagnitudeAttr(9.81)
    schema = PhysxSchema.PhysxSceneAPI.Apply(scene.GetPrim())
    schema.CreateTimeStepsPerSecondAttr(240)
    schema.CreateEnableCCDAttr(True)


def static_mesh(surface):
    """使用实际三角形，禁止用凸包封死孔洞。"""
    from pxr import UsdPhysics, PhysxSchema

    UsdPhysics.CollisionAPI.Apply(surface)
    UsdPhysics.MeshCollisionAPI.Apply(surface).CreateApproximationAttr("none")
    PhysxSchema.PhysxCollisionAPI.Apply(surface).CreateContactOffsetAttr(.0005)


def probes_at(stage, positions, radius, mass):
    """在指定落点布置半径和质量相同的物理探球。"""
    from pxr import UsdGeom, UsdPhysics, UsdShade, PhysxSchema, Sdf, Gf

    mat = UsdShade.Material.Define(stage, "/World/ProbeMaterial")
    shader = UsdShade.Shader.Define(stage, "/World/ProbeMaterial/Display")
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("emissiveColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(.97, .52, .043))
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    for i, pos in enumerate(positions):
        ball = UsdGeom.Sphere.Define(stage, f"/World/Probe_{i}")
        ball.CreateRadiusAttr(radius)
        ball.AddTranslateOp().Set(Gf.Vec3d(*pos))
        prim = ball.GetPrim()
        UsdPhysics.CollisionAPI.Apply(prim)
        PhysxSchema.PhysxCollisionAPI.Apply(prim).CreateContactOffsetAttr(.0005)
        UsdPhysics.RigidBodyAPI.Apply(prim)
        PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateEnableCCDAttr(True)
        UsdPhysics.MassAPI.Apply(prim).CreateMassAttr(mass)
        UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat)


def contact_layer(stage, center, table, cup, offsets, radius):
    """桌面碰撞与小球独立于重建模型。交互示例和无人值守测试使用相同参数。"""
    from pxr import UsdGeom, Gf

    gravity(stage)
    base = "/Reconstruction/"
    surface = stage.GetPrimAtPath(base+table["name"]+"/Surface")
    static_mesh(surface)
    body = UsdGeom.Xformable(stage.GetPrimAtPath(base+cup["name"]))
    body.GetOrderedXformOps()[0].Set(Gf.Vec3d(*(center+[-.285, 0., 0.])))
    probes_at(stage, [center + [x, y, .088] for x, y in offsets], radius, .003)


def simulate(app, args):
    """在独立场景运行重力落球并记录与预测桌面的接触。"""
    import carb
    import omni.usd
    import omni.timeline
    from pxr import Usd, UsdGeom, Gf
    from isaacsim.core.simulation_manager import SimulationManager

    src = args.asset/"scene.usdc"
    before = sha256_file(src)
    info = load_json(args.asset/"scene.json")
    cup = next(n for n in info["nodes"] if n["category"] == "cup")
    table = next(n for n in info["nodes"] if n["category"] == "dining table")
    center = np.array(cup["pivot"])
    offsets = [[x, y] for x in (-.016, 0., .016) for y in (-.016, 0., .016)]
    offsets.extend([[.066, 0.], [-.066, 0.], [0., -.066], [0., .066]])
    radius = .006
    cam = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*(center+[.11, -.235, .145])),
                                  Gf.Vec3d(*(center+[0., 0., .027])), Gf.Vec3d(0, 0, 1)).GetInverse()
    example = args.asset/"contact.usda"
    if args.example and not example.exists():
        bundle = Usd.Stage.CreateNew(str(example))
        bundle.GetRootLayer().subLayerPaths = ["./scene.usdc"]
        UsdGeom.SetStageUpAxis(bundle, UsdGeom.Tokens.z)
        UsdGeom.SetStageMetersPerUnit(bundle, 1.)
        bundle.SetDefaultPrim(bundle.GetPrimAtPath("/Reconstruction"))
        contact_layer(bundle, center, table, cup, offsets, radius)
        camera_transform(bundle, "/World/CloseUp", [960, 720, 604]).Set(cam)
        bundle.GetRootLayer().Save()
        del bundle
    stage_ctx = omni.usd.get_context()
    stage_ctx.open_stage(str(example if args.example else src))
    for _ in range(10):
        app.update()
    stage = stage_ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    if not args.example:
        contact_layer(stage, center, table, cup, offsets, radius)
    probes = [UsdGeom.Xformable(stage.GetPrimAtPath(f"/World/Probe_{i}")) for i in range(len(offsets))]
    start = [(center+[x, y, .088]).tolist() for x, y in offsets]
    args.out.mkdir(parents=True, exist_ok=False)
    carb.settings.get_settings().set("/rtx/post/aa/op", 2)
    opt, product, ann = attach_camera(stage, [960, 720, 604], ("rgb", "CameraParams"))
    opt.Set(cam)
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_time_codes_per_second(120.)
    for _ in range(18):
        app.update()
    timeline.play()
    rows = []
    for i in range(100):
        app.update()
        t = float(SimulationManager.get_simulation_time())
        xyz = np.array([list(p.ComputeLocalToWorldTransform(0).ExtractTranslation()) for p in probes])
        rows.append([t, *xyz.ravel().tolist()])
        camera = np.asarray(ann["CameraParams"].get_data()["cameraViewTransform"]).reshape(4, 4)
        if np.max(np.abs(camera @ np.asarray(cam)-np.eye(4))) < 5.e-5:
            rgb = ann["rgb"].get_data()[:, :, :3]
            Image.fromarray(rgb).save(args.out/f"{i:04d}.png", compress_level=2)
        if i % 18 == 0:
            print(i, round(t, 4), np.round(xyz[:, 2], 3), flush=True)
    timeline.stop()
    for a in ann.values():
        a.detach(product)
    if before != sha256_file(src):
        raise RuntimeError("源文件被修改")
    if t <= .25 or np.max(np.abs(np.array(start)[:, 2]-xyz[:, 2])) < .03:
        raise ValueError("落球未在当前会话有效步进")
    history = np.array(rows)[:, 1:].reshape(len(rows), len(probes), 3)
    below = (history[:, :, 2] < center[2]-.02).any(0)
    result = dict(asset=before, cup=cup["name"], table=table["name"], center=center.tolist(), radius=radius,
                  sphere_mass_kg=.003, offsets=offsets, start=start, positions=rows, fell_through=below.tolist(),
                  center_failures=int(below[:9].sum()), control_failures=int(below[9:].sum()),
                  wall_clock_independent=True, speed_hz=240, adhesion=False)
    if args.example:
        result["example"] = sha256_file(example)
    atomic_write_json(args.out/"contact.json", result, indent=2)
    print("穿过中心与外围", result["center_failures"], result["control_failures"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("asset", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--example", action="store_true", help="在资产旁创建并打开可播放的独立落球层")
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    from office_capture import start
    app = start()
    try:
        simulate(app, args)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        app.close()
