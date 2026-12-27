"""在已核验街区运行实体店招与骨骼人物。物理复播和渲染分别保留独立证据。"""

from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root, project_root
from .body_collision import verify_motion
from .indoor import RgbdRecording
from .indoor_render import attach_rgbd, open_metric_stage
from .launch import check_volume, freeze, validate_scenario
from .native import select_stage


def _set_clock(stage, frames, fps):
    from pxr import UsdGeom

    stage.SetTimeCodesPerSecond(fps)
    stage.SetFramesPerSecond(fps)
    stage.SetEndTimeCode(frames - 1)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)


def _prepare(app, directory, scene, case, full, spec, info):
    import omni.usd
    from pxr import Gf, Usd, UsdGeom, UsdLux
    from .body_collision import bake_body
    from .storefront_cast import cast
    from .storefront_sign import install_sign

    count = spec["frames"]
    fps = full["fps"]
    ctx = omni.usd.get_context()
    ctx.new_stage()
    stage = ctx.get_stage()
    _set_clock(stage, count, fps)
    private = directory / "private"
    info["cast"] = {}
    bodies = cast(stage, data_root() / "runtime_assets/street", os.environ["ISAAC_SIM_ROOT"],
                  case, spec, info["cast"])
    info["sign"] = install_sign(stage, private, full["sign"])
    sun = UsdLux.DistantLight.Define(stage, "/Daylight")
    sun.CreateIntensityAttr(540)
    sun.CreateAngleAttr(2.5)
    sun.CreateColorAttr(Gf.Vec3f(1.0, 0.91, 0.80))
    sun.AddRotateXYZOp().Set(Gf.Vec3f(-28, -23, -20))
    matrices, names, tracks, surfaces = {}, {}, {}, []
    for key, body in bodies.items():
        snapshot = info["cast"][key]
        transform, snapshot["hulls"] = bake_body(stage, key, body, count)
        matrices[key], names[key] = transform, body.names
        tracks[key] = transform[:, body.names.index("Hip"), 3, :3]
        positions = transform[:, :, 3, :3]
        np.savez_compressed(private / (key + ".npz"), joints=body.names, xyz_m=positions)
        floor = []
        for i in range(count):
            xyz = body.points(i)
            floor.append(xyz[:, 2].min())
            if key == "Visitor":
                surfaces.append(xyz @ body.world[:3, :3] + body.world[3, :3])
        snapshot.update(skin_height_min_m=float(min(floor)), skin_height_max_m=float(max(floor)),
                        joint_count=len(body.names))
        if key == "Visitor":
            tracks["head"] = positions[:, body.names.index("Head")]
    if "Porter" in bodies:
        prop = stage.GetPrimAtPath("/Parcel")
        tracks["Parcel"] = np.stack([np.asarray(prop.GetAttribute("xformOp:translate").Get(i)) for i in range(count)])
        mesh = next(UsdGeom.Mesh(p) for p in Usd.PrimRange(prop) if p.IsA(UsdGeom.Mesh))
        vertices = np.asarray(mesh.GetPointsAttr().Get())
        for i in range(count):
            transform = np.asarray(mesh.ComputeLocalToWorldTransform(i))
            surfaces.append(vertices @ transform[:3, :3] + transform[3, :3])

    if not stage.GetRootLayer().Export(str(private / "cast.usdc")):
        raise RuntimeError("无法保存人物动作")
    target = private / "community.usda"
    joined = Usd.Stage.CreateNew(str(target))
    _set_clock(joined, count, fps)
    joined.GetRootLayer().subLayerPaths = ["./cast.usdc", os.path.relpath(scene, private)]
    joined.GetRootLayer().Save()
    info["cast_sha256"] = sha256_file(private / "cast.usdc")
    return target, tracks, surfaces, matrices, names


def _render(app, target, full, spec, writer):
    import omni.timeline
    import omni.replicator.core as rep
    from pxr import Gf

    stage = open_metric_stage(app, target)
    product, transform, rgb, depth = attach_rgbd(stage, full, spec["focal_mm"])
    rep.set_global_seed(full["seed"])
    eye, focus = (Gf.Vec3d(*spec[key]) for key in ("eye_m", "look_m"))
    world_to_camera = Gf.Matrix4d().SetLookAt(eye, focus, Gf.Vec3d(0, 0, 1))
    transform.Set(world_to_camera.GetInverse())
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_end_time(spec["frames"] / full["fps"])
    timeline.pause()
    stamps = []
    try:
        for i in range(spec["frames"]):
            timeline.set_current_time(i / full["fps"])
            timeline.commit()
            for _ in range(6 if not i else 1):
                rep.orchestrator.step(rt_subframes=3, delta_time=0.0, pause_timeline=True)
            stamp = round(timeline.get_current_time() * 1e9)
            if stamp != round(i * 1e9 / full["fps"]):
                raise RuntimeError("动作时钟与渲染偏离")
            stamps.append(stamp)
            writer.write(i, np.asarray(rgb.get_data())[:, :, :3], np.asarray(depth.get_data()).squeeze())
    finally:
        rgb.detach()
        depth.detach()
        product.destroy()
    rep.orchestrator.stop()
    rep.orchestrator.wait_until_complete()
    return np.asarray(world_to_camera), np.array(stamps, dtype=np.int64)


def render_take():
    """仅由外层启动器在专用 Kit 解释器内调用。"""
    from embodied_navigation.simulation.dynanav.capture.scene import start_simulation_app

    directory = Path(sys.argv[1])
    case = load_json(directory / "manifest.json")["episode"]
    full = load_json(directory / "config/storefront.json")
    spec = full["fall" if case == "fall" else "parcel"]
    scene = Path(sys.argv[2])
    app = start_simulation_app(False, log_to_stdout=True)
    success = False
    try:
        from .body_collision import check_dynamics
        from .storefront_review import score_storefront

        info = {"collision_body": "parent_xform"}
        writer = RgbdRecording(directory, full)
        target, tracks, surfaces, matrices, names = _prepare(app, directory, scene, case, full, spec, info)
        transform, stamps = _render(app, target, full, spec, writer)
        # 物理复播单独重开舞台，避免物理时钟接管逐帧渲染的时间线。
        check = check_dynamics(app, open_metric_stage(app, target), matrices, names, tracks.get("Parcel"), full["fps"])
        atomic_write_json(directory / "private/physx.json", check, ensure_ascii=False, allow_nan=False)
        info["physics_rays"] = check["summary"]
        poses = np.tile(spec["eye_m"], (len(stamps), 1))
        writer.finish(poses, info)
        depths = [np.load(directory / f"depth/{i:05d}.npy", mmap_mode="r", allow_pickle=False)
                  for i in range(len(stamps))]
        score_storefront(directory, spec, depths, tracks, surfaces, transform, stamps, info)
        atomic_write_json(directory / "private/summary.json", info, ensure_ascii=False, allow_nan=False, indent=2)
        success = True
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=int(not success))


def run_storefront(episode, urbanverse, isaac_root):
    """用前台子进程的退出状态验收。即使已写出画面，异常退出也不计成功。"""
    root = data_root()
    check_volume(root, 3 * 1024**3)
    _, scene = select_stage(root, urbanverse)
    kit = isaac_root.resolve()
    bundle, = kit.glob("extscache/isaacsim.replicator.agent.core-*/pip_prebundle")
    folder = root / "runs/street-game-simulation" / datetime.now(timezone.utc).strftime(
        f"people-{episode}-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    meta = freeze(folder)
    cfg = load_json(folder / "config/storefront.json")
    meta.update(episode=episode, seed=cfg["seed"], fps=cfg["fps"], scene=str(scene.relative_to(root)),
                scene_sha256=sha256_file(scene), engine="Isaac Sim", sensors=["rgb/", "depth/"],
                clock="动画和图像使用同一舞台时间，另在独立会话按五毫秒物理步检查碰撞",
                frames="米制右手系，竖直轴向上。深度为沿相机前轴的米数。", ground_truth="private/",
                report="experiments/street-game-simulation/PEOPLE.md")
    manifest = folder / "manifest.json"
    atomic_write_json(manifest, meta, ensure_ascii=False)
    try:
        validate_scenario(folder / "config", cfg)
        env = dict(os.environ, ISAAC_SIM_ROOT=str(kit), PYTHONPATH=os.pathsep.join(["src", str(bundle)]))
        entry = "from embodied_navigation.simulation.street.storefront import render_take; render_take()"
        command = [str(kit / "python.sh"), "-Bu", "-c", entry, str(folder), str(scene)]
        with (folder / "kit.log").open("w") as log:
            result = subprocess.run(command, cwd=project_root(), env=env, stdout=log, stderr=subprocess.STDOUT)
        meta["kit_exit"] = result.returncode
        result.check_returncode()
        data = load_json(folder / "private/summary.json")
        meta.update(summary="private/summary.json", rendered=data["frames"], events=data["observed_events"],
                    visible=data["visible_events"], preview_sha256=data["preview_sha256"])
        valid = data["frames"] == cfg["fall" if episode == "fall" else "parcel"]["frames"]
        valid &= data["observed_events"] == (0 if episode == "keep" else 2)
        valid &= verify_motion(episode, data["physics_rays"], cfg["fall"]["visitor"][2])
        if not valid:
            raise RuntimeError("画面、事件或物理检查未通过，请复核私有收据")
        meta["status"] = "rendered"
        print(episode, meta["status"], meta["rendered"], meta["events"], meta["visible"], flush=True)
    except BaseException:
        meta.update(status="incomplete", error=traceback.format_exc())
        raise
    finally:
        atomic_write_json(manifest, meta, ensure_ascii=False, indent=2, allow_nan=False)
