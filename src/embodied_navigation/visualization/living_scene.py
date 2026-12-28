"""仅在独立的离线渲染进程内打开已封存关卡，重放真实骨架、机身与道具。"""

from __future__ import annotations

import os
from pathlib import Path
import struct
import sys
import traceback
from types import SimpleNamespace

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.geometry.rigid import transform_from_position_quaternion
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root
from embodied_navigation.simulation.street.indoor_render import attach_rgbd, open_metric_stage
from embodied_navigation.simulation.street.living.district import assemble
from embodied_navigation.simulation.street.living.embodiment import author_skins, commit_skins, create_prop
from embodied_navigation.simulation.street.living.motion import MotionBank
from embodied_navigation.simulation.street.storefront_review import observed_surface

from .living_shots import FOCAL_MM, IMAGE_SIZE


def _world_op(prim):
    from pxr import UsdGeom

    obj = UsdGeom.Xformable(prim)
    op = obj.MakeMatrixXform()
    # 物理回读是世界位姿。Go2 各腿的 USD 刚体有父子层级，不能再叠加一遍父变换。
    obj.SetResetXformStack(True)
    return op


def robot_ops(stage, source, paths):
    from pxr import UsdPhysics

    go2 = stage.DefinePrim("/World/Go2")
    go2.GetReferences().AddReference(str(source))
    expected = {str(p.GetPath()) for p in stage.Traverse()
                if str(p.GetPath()).startswith("/World/Go2/") and p.HasAPI(UsdPhysics.RigidBodyAPI)}
    if set(paths) != expected or len(paths) != len(expected):
        raise ValueError("Go2 链接列表与已封存姿态不符")
    go2.GetVariantSets().GetVariantSet("Physics").SetVariantSelection("none")
    return [_world_op(stage.GetPrimAtPath(str(path))) for path in paths]


def _set_world(ops, values, tick):
    from pxr import Gf

    for op, value in zip(ops, values):
        matrix = transform_from_position_quaternion(value[:3], value[3:])
        op.Set(Gf.Matrix4d(matrix.T.tolist()), tick)


def _bake(stage, data, todo, camera, attrs, links, props):
    """显式时间样本让渲染器在每个采样点重新求值，避免只更新默认值导致蒙皮静止。"""
    from pxr import Gf, Sdf

    rate = stage.GetTimeCodesPerSecond()
    transforms = []
    with Sdf.ChangeBlock():
        for shot in todo:
            i = shot["index"]
            tick = float(data["times"][i]) * rate
            eye, aim = (Gf.Vec3d(*shot[k]) for k in ("eye_m", "target_m"))
            transform = Gf.Matrix4d().SetLookAt(eye, aim, Gf.Vec3d(0, 0, 1))
            transforms.append(np.asarray(transform))
            pose = SimpleNamespace(t=data["joints_t"][i], q=data["joints_q"][i])
            commit_skins(attrs, pose, time_code=tick)
            _set_world(links, data["links"][i], tick)
            _set_world(props, data["props"][i], tick)
            camera.Set(transform.GetInverse(), tick)
    return transforms


def _compose(stage, run, out, plan, director, paths):
    assets = data_root() / "runtime_assets/street"
    layout = load_json(run / "config" / plan["layout"])
    sign = load_json(run / "config/storefront.json")["sign"]
    facts = assemble(stage, assets, out, layout, sign, plan["stage"] == "urbanverse")
    if "guideposts" in layout:
        # 导向牌只在原场配置存在时复原。旧片不根据当前检出的街道新增路标。
        original = load_json(run / "private/facts.json")["furniture"]
        saved = {item["pole"]: item["sha256"] for item in original if item["name"] == "guidepost"}
        painted = {item["pole"]: item["sha256"] for item in facts["furniture"] if item["name"] == "guidepost"}
        if saved != painted or painted.keys() != layout["guideposts"].keys():
            raise ValueError("旁观导向牌与原场不匹配")
    models = [p["model"] for p in director["actors"]]
    bank = MotionBank(data_root() / plan["bank"], models, geometry_only=True)
    attrs = author_skins(stage, assets, bank, models, [p.get("fabric") for p in director["actors"]])
    links = robot_ops(stage, data_root() / "runtime_assets/robot/go2_description/go2_description.usda", paths)
    props = []
    for i, meta in enumerate(director["props"]):
        obj, extent = create_prop(stage, f"/Handheld/Item{i:02d}", assets, meta["kind"])
        if not np.allclose(extent, meta["size_xyz_m"], atol=1e-5):
            raise ValueError("原生道具尺寸发生变化")
        props.append(_world_op(obj.GetPrim()))
    return attrs, props, links, bank


def _surface_check(bank, models, bodies, view, lens, depth):
    """复查近场头部表面与旁观相机深度，不把旁观相机用于前视可见性评分。"""
    head = bodies[:, bank.rig.parts.index("Head")]
    near = np.argsort(np.linalg.norm(head[:, :3] - np.linalg.inv(view)[3, :3], axis=1))[:6]
    surfaces = []
    for j in near:
        points = bank.surfaces[models[j]]["Head"]
        m = transform_from_position_quaternion(head[j, :3], head[j, 3:])
        surfaces.append(points[::max(1, len(points)//900)] @ m[:3, :3].T + head[j, :3])
    return int(observed_surface(np.vstack(surfaces), view, lens, depth))


def _render(app, run, out, pipe):
    import omni.replicator.core as rep
    import omni.timeline

    private = run / "private"
    plan, director = (load_json(private / k) for k in ("plan.json", "director.json"))
    todo = load_json(out / "shots.json")
    frame_file = private / "frames.npz"
    if sha256_file(frame_file) != todo["source_sha256"]:
        raise ValueError("封存的人物与机器狗姿态已变化")
    with np.load(frame_file, allow_pickle=False) as saved:
        data = {k: saved[k] for k in ("times", "links", "link_paths", "bodies", "props", "joints_t", "joints_q")}
    stage = open_metric_stage(app, run / "district.usda")
    # 匿名层默认每秒二十四个时间码。先统一单位，再重建编辑目标，避免两层间的隐式换算。
    session = stage.GetSessionLayer()
    session.timeCodesPerSecond = stage.GetTimeCodesPerSecond()
    stage.SetEditTarget(session)
    attrs, props, links, bank = _compose(stage, run, out, plan, director, data["link_paths"])
    product, camera, rgb, depth = attach_rgbd(stage, {"image_size": IMAGE_SIZE}, FOCAL_MM)
    w, h = IMAGE_SIZE
    fx = w * FOCAL_MM / 36.
    lens = PinholeCamera(fx, fx, w / 2., h / 2.)
    timeline = omni.timeline.get_timeline_interface()
    timeline.pause()
    views = _bake(stage, data, todo["frames"], camera, attrs, links, props)
    rep.set_global_seed(plan["seed"])
    models = [p["model"] for p in director["actors"]]
    audit = []
    try:
        for j, shot in enumerate(todo["frames"]):
            i = shot["index"]
            t = float(data["times"][i])
            timeline.set_current_time(t)
            timeline.commit()
            for _ in range(5 if not j else 1):
                rep.orchestrator.step(rt_subframes=3, delta_time=0., pause_timeline=True)
            stamp = round(timeline.get_current_time() * 1e9)
            if stamp != shot["physics_ns"] or stamp != round(t * 1e9):
                raise ValueError("离线渲染时钟偏离该帧原始物理时刻")
            pixels = np.ascontiguousarray(np.asarray(rgb.get_data())[:, :, :3])
            meters = np.asarray(depth.get_data()).squeeze()
            if (pixels.shape != (h, w, 3) or pixels.dtype != np.uint8 or not pixels.any()
                    or meters.shape != (h, w) or not (np.isfinite(meters) & (meters > 0)).any()):
                raise ValueError(f"旁观镜头没有产生可用的同帧彩深 {i}")
            score = _surface_check(bank, models, data["bodies"][i], views[j], lens, meters)
            audit.append(score)
            pipe.write(struct.pack("<qq", i, stamp))
            pipe.write(memoryview(pixels))
            if not j % 50:
                print(f"已渲染 {j+1}/{len(todo['frames'])}，物理帧 {i}", flush=True)
    finally:
        rgb.detach()
        depth.detach()
        product.destroy()
    rep.orchestrator.stop()
    rep.orchestrator.wait_until_complete()
    atomic_write_json(out / "renderer.json", dict(
        frames=len(audit), image_size=IMAGE_SIZE, focal_mm=FOCAL_MM, links=len(links), residents=len(attrs),
        props=len(props), head_matching_pixels=audit, frames_with_head_depth=int(np.sum(np.array(audit) >= 25)),
        definition="旁观相机范围内最近六名居民的头部采样顶点，深度误差不超过两厘米，按像素去重。"),
        ensure_ascii=False, indent=2)


def render_kit():
    """由宿主进程启动，仅写私有派生目录和继承的单向匿名管道。"""
    from embodied_navigation.simulation.dynanav.capture.scene import start_simulation_app

    run, out = Path(sys.argv[1]), Path(sys.argv[2])
    pipe = os.fdopen(int(sys.argv[3]), "wb")
    app = start_simulation_app(False, log_to_stdout=True)
    success = False
    try:
        with pipe:
            _render(app, run, out, pipe)
        success = True
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=int(not success))
