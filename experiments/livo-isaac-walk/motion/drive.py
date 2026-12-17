"""按原生扫描时钟采集移动场景。真值和角色标注与估计输入分开落盘。"""
import argparse
import json
from pathlib import Path
import struct
import sys

import numpy as np
from PIL import Image

from office_capture import start, setup
from trajectory import Course, START, STOP, ROUTES


def check_pose(course, s):
    if s["motion"] != "NONCOMPENSATED" or s["sensor"] != "SENSOR":
        raise ValueError("坐标系或运动补偿配置错误")
    if s["end_ns"] != s["stamp"]+100000000:
        raise ValueError("非完整扫描")
    checks = []
    for tm, pt, q in [(s["begin_ns"],s["start"],s["start_q"]),(s["end_ns"],s["origin"],s["end_q"])]:
        expected,yaw,_ = course.state(tm*1.e-9)
        checks.append([float(np.linalg.norm(expected-pt)),float(abs(2*np.arctan2(q[2],q[3])-yaw))])
    return checks


def send(s, cloud, labels):
    xyz = s["xyz"]
    keep = ((s["flags"]&64)!=0) & np.isfinite(xyz).all(1) & (np.linalg.norm(xyz,axis=1)>.3)
    ind = np.flatnonzero(keep)
    ind = ind[np.argsort(s["offset"][ind],kind="stable")]
    records = np.empty(len(ind),dtype=[("xyz","<f4",3),("ns","<u4"),("ch","<u2")])
    records["xyz"] = xyz[ind]
    records["ns"] = s["offset"][ind]
    records["ch"] = s["channel"][ind]
    if records["ch"].max()>31 or records["ns"].max()>=100000000:
        raise ValueError("通道或时标错误")
    cloud.write(struct.pack("<qI",s["stamp"],len(ind)))
    records.tofile(cloud)
    mark = s["label"][ind]
    mark.tofile(labels)
    return len(ind), int((mark==1).sum()),int((mark<0).sum())


def capture(app, args):
    import carb
    import omni.timeline
    import omni.replicator.core as rep
    from pxr import UsdGeom,Gf
    carb.settings.get_settings().set("/rtx/post/aa/op",2)
    course = Course(args.zone)
    out = Path.cwd()
    course.export(out)
    (out/"images").mkdir()
    meta = dict(zone=args.zone,scene=args.mode,updates_hz=60,period_ns=100000000)
    eye,_,_ = course.state(0)
    stage,look,rp,rgb,lidar,writer,actor = setup(app,args.data,eye,eye+[course.sign,0,0],meta,mobile=True)
    xf = UsdGeom.Xformable(stage.GetPrimAtPath("/World/Probe"))
    xf.ClearXformOpOrder()
    op = xf.AddTransformOp(opSuffix="motion")
    camera = rep.annotators.get("CameraParams")
    camera.attach(rp)
    tl = omni.timeline.get_timeline_interface()
    tl.set_time_codes_per_second(60.)
    tl.play()
    rows = []
    with open("cloud.bin","xb") as cloud, open("person.i8","xb") as labels, open("images.csv","x") as images:
        print("stamp_ns,path",file=images)
        for k in range(STOP*60+12):
            # 用恒速标定的阶段差使整扫结束位姿与轨迹时间对齐，每圈独立复核。
            t = (k+3)/60
            eye,yaw,_ = course.state(t)
            op.Set(Gf.Matrix4d().SetRotate(Gf.Rotation(Gf.Vec3d(0,0,1),np.rad2deg(yaw))).SetTranslateOnly(Gf.Vec3d(*eye)))
            forward = course.sign*np.array([np.cos(yaw),np.sin(yaw),0.])
            look(eye,eye+forward)
            if args.mode=="walk":
                actor.set_pose(*course.walker(t))
            app.update()
            if writer.failed:
                raise writer.failed
            if not writer.queue:
                continue
            s=writer.queue.pop(0)
            if s["stamp"]<START*10**9:
                continue
            if s["stamp"]!=START*10**9+len(rows)*100000000:
                raise ValueError("扫描时标发生中断")
            check=check_pose(course,s)
            count,hits,unknown=send(s,cloud,labels)
            stamp=s["end_ns"]
            info=camera.get_data()
            cam=np.linalg.inv(np.asarray(info["cameraViewTransform"]).reshape(4,4))
            p,angle,_=course.state(stamp*1.e-9)
            aim=course.sign*np.array([np.cos(angle),np.sin(angle),0.])
            err=[float(np.linalg.norm(cam[3,:3]-p)),float(np.linalg.norm(-cam[2,:3]-aim))]
            frame=f"images/{stamp}.jpg"
            Image.fromarray(np.ascontiguousarray(rgb.get_data()[:,:,:3])).save(frame,quality=92)
            print(stamp,frame,sep=",",file=images)
            rec=dict(stamp_ns=s["stamp"],end_ns=stamp,update=k,count=count,person=hits,unknown=unknown,
                     start=s["start"].tolist(),start_ns=s["begin_ns"],start_q=s["start_q"].tolist(),
                     xyz=s["origin"].tolist(),q=s["end_q"].tolist(),camera=cam.tolist(),
                     lidar_error=check,camera_error=err)
            rows.append(rec)
            if len(rows)%20==0:
                print("完成圈数",len(rows),hits,"位姿偏差",check,err,flush=True)
            if stamp==STOP*10**9:
                break
    tl.stop()
    (out/"frames.json").write_text(json.dumps(rows))
    meta.update(steps=len(rows),counts={key:sum(r[key] for r in rows) for key in ("count","person","unknown")},
                camera_max=np.max([r["camera_error"] for r in rows],axis=0).tolist(),
                lidar_max=np.max([r["lidar_error"] for r in rows],axis=(0,1)).tolist())
    print(meta,flush=True)
    (out/"summary.json").write_text(json.dumps(meta,indent=2))
    if len(rows)!=(STOP-START)*10 or (meta["counts"]["person"]>0)!=(args.mode=="walk"):
        raise ValueError("时长或人物身份不符")
    if max(meta["lidar_max"]+meta["camera_max"])>1.e-4:
        raise ValueError("检查扫描或相机时间对应")
    (out/"complete").write_text("ok\n")


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data",type=Path)
    parser.add_argument("zone",choices=list(ROUTES))
    parser.add_argument("mode",choices=["static","walk"])
    args=parser.parse_args()
    sys.argv=sys.argv[:1]
    app=start()
    try:
        capture(app,args)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        app.close()
