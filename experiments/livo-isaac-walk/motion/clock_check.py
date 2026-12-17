"""对原生观测作时标核验。保留整扫名义图像时间，由渲染相机矩阵关联到实际拍摄步。"""
import csv
import json
from pathlib import Path

import numpy as np

from trajectory import Course, START, STOP


def certify(root):
    meta=json.loads((root/"summary.json").read_text())
    course=Course(meta["zone"])
    frames=json.loads((root/"frames.json").read_text())
    nominal=root/"images_nominal.csv"
    with nominal.open() as stream:
        rows=list(csv.DictReader(stream))
    if len(frames)!=len(rows) or len(rows)!=(STOP-START)*10:
        raise ValueError("非完整采集")
    corrected=[]
    held=[]
    errors=[]
    for s,row in zip(frames,rows):
        ns=s["end_ns"]
        if ns!=int(row["stamp_ns"]):
            raise ValueError("名义时刻不符")
        t=ns*1e-9
        view=np.array(s["camera"])
        for delta in (0,1,-1):
            pos,yaw,_=course.state(t+delta/60)
            c, sn = np.cos(yaw),np.sin(yaw)
            forward=course.sign*np.array([c,sn,0.])
            right=course.sign*np.array([sn,-c,0.])
            err=max(np.linalg.norm(view[3,:3]-pos),np.linalg.norm(-view[2,:3]-forward),
                    np.linalg.norm(view[0,:3]-right))
            if err<1.e-4:
                break
        else:
            raise ValueError("渲染位姿未与相邻采样步匹配")
        errors.append(err)
        corrected.append([ns+round(delta*1e9/60),row["path"]])
        start,end=s["lidar_error"]
        if max(*start,end[0])>1.e-4:
            raise ValueError("原生扫描与控制轨迹不符")
        if end[1]>1.e-4:
            if not np.array_equal(s["start_q"],s["q"]) or end[1]>.0015:
                raise ValueError("雷达姿态未匹配本步或前一渲染步")
            held.append(ns)
    audit=dict(camera_retimed_ns=[[int(old["stamp_ns"]),new[0]] for old,new in zip(rows,corrected)
                                  if int(old["stamp_ns"])!=new[0]],max_camera_error=max(errors),
               lidar_end_orientation_held_ns=held,raw_lidar_max=meta["lidar_max"])
    (root/"timing.json").write_text(json.dumps(audit,indent=2))
    with (root/"images.csv").open("x") as stream:
        csv.writer(stream,lineterminator="\n").writerows([["stamp_ns","path"],*corrected])
    (root/"complete").write_text("ok\n")


if __name__=="__main__":
    import sys
    certify(Path(sys.argv[1]))
