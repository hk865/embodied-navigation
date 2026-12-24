"""在独立 Isaac 会话采集停稳或运动中的同光心 RGB、光轴深度和完整 OS1 扫描。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np

import exposure_packet

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file


def stage_scene(app, data, config):
    """仅在临时会话层布景，保持 Office 与传感器原件不变。"""
    import omni.usd
    from pxr import UsdGeom, Gf
    from embodied_navigation.simulation.dynanav.capture.scene import (
        prepare_rtx_scene_stage, attach_prepared_rtx_stage,
    )

    source = data / config["office"]
    sid, receipt = prepare_rtx_scene_stage(source)
    ctx = omni.usd.get_context()
    attach_prepared_rtx_stage(ctx, sid, update=app.update)
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    stage.SetTimeCodesPerSecond(60.)
    for move in config["arrangement"]:
        prim = stage.GetPrimAtPath(move["prim"])
        xf = UsdGeom.Xformable(prim)
        bounds = UsdGeom.BBoxCache(0, ["default", "render"]).ComputeWorldBound(prim).ComputeAlignedRange()
        center = Gf.Vec3d(*bounds.GetMidpoint())
        center[2] = bounds.GetMin()[2]
        transform = xf.GetLocalTransformation() * Gf.Matrix4d().SetTranslate(-center)
        turn = Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0, 0, 1), move["turn"]))
        result = transform * turn * Gf.Matrix4d().SetTranslate(Gf.Vec3d(*move["base"]))
        xf.ClearXformOpOrder()
        xf.AddTransformOp(opSuffix="placement").Set(result)
    from appearance import decorate
    decorate(stage, config)
    return stage, receipt["source_sha256_after"]


def camera_transform(stage, path, calibration):
    """采集、回放和独立接触示例使用相同的针孔设置。"""
    from pxr import UsdGeom, Gf

    width, height, focal = calibration
    camera = UsdGeom.Camera.Define(stage, path)
    camera.GetFocalLengthAttr().Set(float(32 * focal / width))
    camera.GetHorizontalApertureAttr().Set(32.)
    camera.GetVerticalApertureAttr().Set(float(32 * height / width))
    camera.GetClippingRangeAttr().Set(Gf.Vec2f(.06, 90.))
    return camera.AddTransformOp()


def attach_camera(stage, calibration, signals):
    """按标定布置相机并连接所需的渲染信号。"""
    import omni.replicator.core as rep

    width, height, _ = calibration
    path = "/World/Observer"
    optical = camera_transform(stage, path, calibration)
    product = rep.create.render_product(path, (width, height))
    annotators = {}
    for name in signals:
        ann = rep.annotators.get(name)
        ann.attach(product)
        annotators[name] = ann
    return optical, product, annotators


def desired_view(eye, target):
    """从观测路线求两个同心传感器的行向量位姿。"""
    from pxr import Gf
    mat = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye), Gf.Vec3d(*target), Gf.Vec3d(0, 0, 1)).GetInverse()
    view = np.asarray(mat).copy()
    return view, np.stack([-view[2], -view[0], view[1], view[3]])


def sensors(stage, source, config):
    """相机光轴为原生雷达的前轴，光学右、下分别对应雷达的负左和负上。"""
    from pxr import UsdGeom, Gf
    from office_capture import lidar_sensor

    signals = ("rgb", "distance_to_image_plane", "CameraParams", "instance_id_segmentation",
               "rpFabricTime", "IsaacReadSimulationTime")
    optical, product, annotators = attach_camera(stage, config["camera"], signals)
    sensor, writer = lidar_sensor(source, np.zeros(3))
    xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Probe"))
    xf.ClearXformOpOrder()
    laser = xf.AddTransformOp(opSuffix="scan")

    def set_pose(eye, target):
        view, lv = desired_view(eye, target)
        optical.Set(Gf.Matrix4d(*view.ravel()))
        laser.Set(Gf.Matrix4d(*lv.ravel()))
        return view, lv

    return set_pose, product, annotators, sensor, writer


def wait_sample(app, writer, cam, view, laser, minimum):
    """滤掉移动过程的扫描，依据实际起止位置和姿态复核整圈与相机同步。"""
    from pxr import Gf
    writer.queue.clear()
    err = None
    for turn in range(100):
        app.update()
        if writer.failed:
            raise writer.failed
        if not writer.queue:
            continue
        scan = writer.queue.pop(-1)
        writer.queue.clear()
        if turn < minimum:
            continue
        proj = cam.get_data()
        real = np.linalg.inv(np.asarray(proj["cameraViewTransform"]).reshape(4, 4))
        err = [np.abs(real - view).max()]
        for coord, rot in (("origin", "end_q"), ("start", "start_q")):
            q = scan[rot].astype(float)
            rotation = Gf.Matrix3d(Gf.Quatd(q[3], *q[:3]))
            err += [np.linalg.norm(scan[coord] - laser[3, :3]), np.abs(rotation - laser[:3, :3]).max()]
        if np.max(err) < 5e-5:
            if scan["end_ns"] - scan["stamp"] != 100_000_000 or scan["sensor"] != "SENSOR":
                raise ValueError(f"扫描时长或参考系不匹配 {scan.get('stamp')}")
            return scan, real, proj, turn + 1, np.array(err).tolist()
    if err is None:
        raise RuntimeError("等待雷达整圈数据超时")
    raise RuntimeError(f"传感器未对齐 {err} {scan['end_q']} {laser}")


def run(app, args):
    """按预定轨迹采集同光心图像、光轴深度和整扫激光。"""
    import carb
    import omni.timeline

    cfg = load_json(args.config)
    source_hash = sha256_file(__file__)
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    for sub in ("rgb", "depth", "instances", "laser"):
        (out / sub).mkdir()
    atomic_write_json(out / "config.json", cfg)
    carb.settings.get_settings().set("/rtx/post/aa/op", 2)
    stage, scene_hash = stage_scene(app, args.data, cfg)
    asset = args.data / cfg["laser"]
    set_pose, product, ann, lidar, writer = sensors(stage, asset, cfg)
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_time_codes_per_second(60.)
    continuous = "ticks_per_scan" in cfg
    events = exposure_packet.camera_events(product, ann) if continuous else None
    timeline.play()
    names, frames = {}, []
    motion = []
    views = cfg["views"]
    start = 0
    if continuous:
        view, laser = set_pose(views[0]["eye"], views[0]["target"])
        wait_sample(app, writer, ann["CameraParams"], view, laser, 55)
        start = 1-cfg["ticks_per_scan"]
    for tick in range(start, len(views)):
        row = views[max(0, tick)]
        if continuous:
            # 先测过渲染流水线的延迟，提前发出运动指令。实际曝光姿态须另行逐帧验收。
            command = views[min(max(0, tick + cfg["render_ahead"]), len(views)-1)]
            set_pose(command["eye"], command["target"])
            view, laser = desired_view(row["eye"], row["target"])
            app.update()
            if writer.failed:
                raise writer.failed
            if not writer.queue:
                continue
            scan = writer.queue.pop(0)
            if writer.queue or tick != len(frames)*cfg["ticks_per_scan"]:
                raise RuntimeError(f"扫描丢失或堆积 {tick} {len(frames)}")
            updates = cfg["ticks_per_scan"]
            _, real, params, arrays = events.get(scan["end_ns"])
            for lag in range(updates-1, -1, -1):
                stamp, transform, _, _ = events.get(scan["end_ns"]-round(lag*1.e9/60))
                motion.append(dict(tick=tick-lag, camera_ns=stamp, view=transform.tolist()))
            err = [float(np.abs(real-view).max()), float(np.linalg.norm(scan["origin"]-laser[3, :3]))]
        else:
            view, laser = set_pose(row["eye"], row["target"])
            scan, real, params, updates, err = wait_sample(app, writer, ann["CameraParams"], view, laser,
                                                          55 if not tick else 13)
            arrays = exposure_packet.sample_arrays(ann)
        i = len(frames)
        if not i:
            atomic_write_json(out / "camera.json", {k: np.asarray(v).tolist() for k, v in params.items()
                                                    if np.asarray(v).size <= 32}, indent=2)
        key = f"{i:04d}"
        stats = exposure_packet.save_sample(arrays, scan, out, key, names)
        if continuous:
            record = {k: np.asarray(scan[k]).tolist() for k in ("start", "start_q", "origin", "end_q")}
            record.update(motion=scan["motion"], coordinate=scan["sensor"], raw_count=len(scan["xyz"]))
            stats["sweep"] = record
        pose = real.T @ np.diag([1., -1., -1., 1.])
        frames.append(dict(key=key, split=row["split"], T_world_camera=pose.tolist(),
                           T_world_lidar=laser.T.tolist(), start_ns=scan["stamp"], last_tick_ns=scan["begin_ns"], end_ns=scan["end_ns"],
                           updates=updates, alignment_error=err, **stats))
        if i % 10 == 0:
            print("已采集", i+1, scan["end_ns"], updates, stats["hits"], stats["depth"],
                  round(stats["mean_rgb"], 2), flush=True)
            atomic_write_json(out / "progress.json", frames)
    timeline.stop()
    if continuous:
        atomic_write_json(out / "motion.json", motion)
        if max(max(f["alignment_error"]) for f in frames) >= 5.e-5:
            raise ValueError("运动采集实测曝光没有对齐预定机位，请复核渲染延迟")
    atomic_write_json(out / "labels.json", names, indent=2)
    atomic_write_json(out / "manifest.json", dict(
        calibration=cfg["camera"], office=scene_hash, sensor=sha256_file(asset),
        motion=sha256_file(out / "motion.json") if continuous else None,
        config=sha256_file(out / "config.json"), source=source_hash,
        packet_source=sha256_file(exposure_packet.__file__),
        labels=sha256_file(out / "labels.json"), frames=frames), indent=2)
    print("采集完成", len(frames), flush=True)
    if continuous:
        events.detach()
    for annotation in ann.values():
        annotation.detach(product)
    writer.detach()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("data", "config", "out"):
        parser.add_argument("--" + name, type=Path, required=True)
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    from office_capture import start
    sim = start()
    try:
        run(sim, args)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        sim.close()
