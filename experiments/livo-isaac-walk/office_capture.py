"""在 Isaac Sim 的原 Office 场景，以固定光心记录 OS1 第一回波与同场景画面。"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np


def start():
    from isaacsim import SimulationApp
    return SimulationApp(dict(headless=True, multi_gpu=False, renderer="RaytracedLighting",
                              width=768, height=432, limit_cpu_threads=8, sync_loads=True,
                              disable_viewport_updates=True, enable_motion_bvh=True,
                              extra_args=["--/rtx-transient/stableIds/enabled=true",
                                          "--/app/settings/persistent=0",
                                          "--/app/extensions/registryEnabled=false",
                                          "--/app/fastShutdown=true", "--/log/file=",
                                          "--/log/enableStandardStreamOutput=true"]))


def lidar_sensor(source, xyz):
    import omni.replicator.core as rep
    from isaacsim.sensors.experimental.rtx import (
        Lidar, LidarSensor, parse_generic_model_output_data, parse_stable_id_map_data, parse_object_ids,
    )
    lidar = Lidar.create("/World/Probe", usd_path=str(source), aux_output_level="EXTRA",
                         tick_rate=10., accumulate_outputs=True, translations=np.array(xyz,dtype=float),
                         attributes={"omni:sensor:Core:outputFrameOfReference":"SENSOR",
                                     "omni:sensor:Core:outputMotionCompensationState":"NONCOMPENSATED",
                                     "omni:sensor:Core:elementsCoordsType":"CARTESIAN"})
    sensor = LidarSensor(lidar, annotators=[])

    class OfficeReturns(rep.Writer):
        def __init__(self):
            self.data_structure = "renderProduct"
            self.annotators = [rep.annotators.get(s) for s in ("GenericModelOutput","StableIdMap")]
            self.queue = []
            self.last = -1
            self.failed = None
            self.callbacks = 0

        def write(self, data):
            try:
                self.callbacks += 1
                for product in data.get("renderProducts",{}).values():
                    def field(k):
                        v = product.get(k)
                        return v.get("data") if isinstance(v,dict) else v
                    raw = field("GenericModelOutput")
                    if raw is None:
                        continue
                    scan = parse_generic_model_output_data(raw)
                    if not scan or not scan.scanComplete or not scan.numElements:
                        continue
                    stamp = int(scan.timestampNs)
                    if stamp <= self.last:
                        continue
                    self.last = stamp
                    paths = parse_stable_id_map_data(field("StableIdMap"))
                    ids = parse_object_ids(scan.objId)
                    kinds = {k: int("/World/Walker0/" in str(v)) for k,v in paths.items()}
                    labels = np.fromiter((kinds.get(q,-1) for q in ids), dtype=np.int8)
                    points = np.column_stack([scan.x,scan.y,scan.z]).astype("f4")
                    if self.callbacks == 1:
                        print("实例路径",[(k,v) for k,v in paths.items() if kinds[k]],flush=True)
                    self.queue.append(dict(stamp=stamp, xyz=points, label=labels,
                                           offset=np.array(scan.timeOffsetNs).copy(),
                                           channel=np.array(scan.channelId).copy(),
                                           flags=np.array(scan.flags).copy(),
                                           origin=np.array(scan.frameEnd.posM),
                                           start=np.array(scan.frameStart.posM),
                                           start_q=np.array(scan.frameStart.orientation),
                                           end_q=np.array(scan.frameEnd.orientation),
                                           begin_ns=int(scan.frameStart.timestampNs),
                                           end_ns=int(scan.frameEnd.timestampNs),
                                           motion=scan.motionCompensationState.name,
                                           sensor=scan.frameOfReference.name))
            except BaseException as exc:
                self.failed = exc

    rep.WriterRegistry.register(OfficeReturns)
    sensor.attach_writer("OfficeReturns")
    return sensor,sensor._writers["OfficeReturns"]


def setup(app, data, xyz, focus, info, *, mobile=False):
    import omni.usd
    import omni.replicator.core as rep
    from pxr import Gf, UsdGeom
    from embodied_navigation.simulation.dynanav.capture.scene import prepare_rtx_scene_stage, attach_prepared_rtx_stage
    scene = data/"build_cache/offline_office_freeze_20261111T030623Z/office_deinstanced_flattened.usdc"
    sid,receipt = prepare_rtx_scene_stage(scene)
    info["office"] = receipt["source_sha256_after"]
    ctx = omni.usd.get_context()
    attach_prepared_rtx_stage(ctx,sid,update=app.update)
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    stage.SetTimeCodesPerSecond(60.)
    print("场景",scene.name,receipt["expanded_instance_count"],flush=True)
    cam = UsdGeom.Camera.Define(stage,"/World/Observer")
    cam.GetFocalLengthAttr().Set(16.0)
    cam.GetHorizontalApertureAttr().Set(32.0)
    cam.GetVerticalApertureAttr().Set(18.0)
    cam.GetClippingRangeAttr().Set(Gf.Vec2f(.055,90.))
    op = cam.AddTransformOp()
    def look(eye, target):
        op.Set(Gf.Matrix4d().SetLookAt(Gf.Vec3d(*eye),Gf.Vec3d(*target),Gf.Vec3d(0,0,1)).GetInverse())
    look(xyz,focus)
    # 创建传感器前注册可见实例。无行人时将同一实例移至场景之外，避免身份表漏掉动态显隐的物体。
    from walker import create_walker
    actor = create_walker(stage,"/World/Walker0",data)
    actor.set_pose((0,0,-500),0,0,0)
    rp = rep.create.render_product("/World/Observer",(768,432))
    rgb = rep.annotators.get("rgb")
    rgb.attach(rp)
    asset = data/"runtime_assets/sensors/isaacsim_6_0_1_rc7/OS1_REV6_32ch10hz1024res.usd"
    lidar,writer = lidar_sensor(asset, np.zeros(3) if mobile else xyz)
    return stage,look,rp,rgb,lidar,writer,actor


def capture(args,app):
    import omni.timeline
    from PIL import Image
    from return_pairs import collect
    routes = json.loads((Path(__file__).parent/"routes.json").read_text())
    xyz,focus,a,b = map(lambda x:np.array(x,dtype=float),routes[args.zone])
    info = {"zone":args.zone,"geometry":routes[args.zone]}
    stage,look,rp,rgb,lidar,writer,actor = setup(app,args.data,xyz,focus,info)
    if args.zone=="stairs":
        a[2] += .01
        b[2] += .01
    timeline = omni.timeline.get_timeline_interface()
    timeline.set_time_codes_per_second(60.)
    timeline.play()
    speed = 1.08
    delta = b-a
    yaw = float(np.arctan2(delta[1],delta[0]))
    duration = np.linalg.norm(delta)/speed
    half = int(np.ceil((duration+4.2)*10))
    info.update(velocity_mps=speed,walk_s=duration,scans_per_group=half)
    frames = args.out/"frames"
    frames.mkdir()
    entries = []
    visible = False
    begin = None
    for k in range(6*(2*half+25)):
        if begin is None and len(writer.queue) >= half+6:
            begin = k
        sec = (k-begin)/60 if begin is not None else -1.
        walk = sec-1.4
        if 0 <= walk <= duration:
            visible = True
            actor.set_pose(a+delta*(walk/duration),yaw,walk,speed)
        elif visible:
            actor.set_pose((0,0,-500),0,0,0)
            visible = False
        app.update()
        if writer.failed:
            raise writer.failed
        if k%120==0:
            print("步",k,writer.callbacks,len(writer.queue),flush=True)
        if begin is not None and (k-begin)%3==0:
            img = np.asarray(rgb.get_data())
            path = f"{len(entries):04d}.jpg"
            Image.fromarray(img[:,:,:3]).save(frames/path,quality=92)
            entries.append(dict(path=path,update=k,t=sec,walker=visible,
                                latest_scan=writer.last,foot=(a+delta*walk/duration).tolist() if visible else None))
        if len(writer.queue)>=2*half+6:
            break
    timeline.stop()
    info.update(frames=entries,start_update=begin)
    (args.out/"timing.json").write_text(json.dumps(info,ensure_ascii=False,indent=2))
    shots = writer.queue[6:6+2*half]
    print("扫描",len(shots),len(shots[0]["channel"]),shots[0]["origin"],flush=True)
    print("人像",[(s["label"]==1).sum().item() for s in shots],flush=True)
    if len(shots)!=2*half:
        raise RuntimeError("雷达扫描时钟未按 10 Hz 推进")
    collect(shots,xyz,args.out,args.zone)
    (args.out/"success").write_text("ok\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("data",type=Path)
    parser.add_argument("out",type=Path)
    parser.add_argument("zone")
    args = parser.parse_args()
    sys.argv[:] = sys.argv[:1]
    app = start()
    try:
        capture(args,app)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stdout.flush()
        sys.stderr.flush()
        raise
    finally:
        app.close()
