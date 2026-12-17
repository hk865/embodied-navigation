"""与记录顺序回放共用相机服务、原生二进制审计和轨迹检查，不读取真值或人物身份。"""
import argparse
import csv
import hashlib
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[2]/"livo-value-evidence"))
from launch import audit, execute, prepare, sha


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def digest(items):
    return hashlib.sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()


def inspect(folder):
    """查验原生帧数、时间和所有传感器输入的摘要，限制读取到三路传感器。"""
    hashes = {k: sha(folder/k) for k in ("calib.json", "cloud.bin", "imu.csv", "images.csv")}
    counts = {}
    for k, label in (("imu.csv", "imu"), ("images.csv", "image")):
        with (folder/k).open(newline="") as stream:
            rows = list(csv.reader(stream))[1:]
        if not rows or np.any(np.diff([int(t[0]) for t in rows]) <= 0):
            raise ValueError(k)
        counts[label] = len(rows)
        if k == "images.csv":
            for row in rows:
                hashes[row[1]] = sha(folder/row[1])
    ns = []
    size = (folder/"cloud.bin").stat().st_size
    n = 0
    with (folder/"cloud.bin").open("rb") as stream:
        while stream.tell() < size:
            stamp, count = struct.unpack("<qI",stream.read(12))
            ns.append(stamp)
            stream.seek(count*18,1)
            n += count
        if not ns or stream.tell() != size or np.any(np.diff(ns) != 100000000):
            raise ValueError("invalid scan sequence")
    counts["lidar"] = len(ns)
    return counts, n, hashes


def freeze(args):
    prepare(args)
    camera = json.loads((args.bag/"calib.json").read_text())
    cfg = yaml.safe_load((args.output/"camera.yaml").read_text())
    cp = cfg["/**"]["ros__parameters"]
    for name in ("fx", "fy", "cx", "cy"):
        cp["cam_"+name] = float(camera[name])
    cp.update(cam_width=int(camera["width"]), cam_height=int(camera["height"]))
    (args.output/"camera.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    cfg = yaml.safe_load((args.output/"frontend.yaml").read_text())
    param = cfg["/**"]["ros__parameters"]
    param["common"].update(lid_topic="/os1/points",imu_topic="/os1/imu",img_topic="/office/color")
    param["extrin_calib"].update(extrinsic_T=[0.]*3,extrinsic_R=np.eye(3).ravel().tolist(),
                                 Rcl=np.array(camera["Rcl"], float).ravel().tolist(),
                                 Pcl=np.array(camera["Pcl"], float).ravel().tolist())
    param["preprocess"].update(scan_line=32, lidar_type=3)
    # 原网格计数先做整数除法，取能整除 768 和 432 的网格宽，避免边界残列。
    param["vio"]["grid_size"] = 24
    param["evo"]["seq_name"] = args.bag.name
    param["experiment"] = dict(sensors=str(args.bag), record=True, inject_panel=False, return_mode=0)
    same = digest(dict(frontend=cfg,camera=cp))
    param["experiment"]["retirement"] = int(args.output.name=="B1")
    (args.output/"frontend.yaml").write_text(yaml.safe_dump(cfg,sort_keys=False))
    return same


def run_arm(args, signature, counts, points):
    out = args.output
    common = freeze(args)
    report = dict(arm=out.name,input_sha256=signature,common_config_sha256=common,
                  complete=False, cpu=sorted(os.sched_getaffinity(0)), domain=os.environ["ROS_DOMAIN_ID"])
    env = dict(os.environ, TMPDIR=str(out), ROS_HOME=str(out/"ros"),
               ROS_LOG_DIR=str(out/"logs"), FASTRTPS_DEFAULT_PROFILES_FILE=str(out/"transport.xml"),
               LD_LIBRARY_PATH=str(args.library)+":"+os.environ["LD_LIBRARY_PATH"])
    try:
        execute(args,env,report)
        audit(args,report)
        report["complete"] = False
        if any(report["input"][k]!=v for k,v in counts.items()) or int((out/"points.txt").read_text())!=points:
            raise RuntimeError("sensor counts mismatch")
        events = np.atleast_1d(np.genfromtxt(out/"retirement.csv",names=True,delimiter=","))
        selector = int(out.name=="B1")
        if not len(events) or not (events["mode"]==selector).all():
            raise RuntimeError("retirement mode mismatch")
        report.update(retired=int(events["retired"].sum()),points=points)
        if report["applied"]<1:
            raise RuntimeError("no VIO update")
        report["complete"] = True
    finally:
        (out/"receipt.json").write_text(json.dumps(report,indent=2,ensure_ascii=False)+"\n")
        print(args.bag.name,out.name,report.get("applied"),report.get("retired"),report["complete"],flush=True)
    return report


def run(run_dir, base, name):
    folder = run_dir/"input"/name
    dest = run_dir/"results"/name
    dest.mkdir(parents=True,exist_ok=False)
    counts, points, hashes = inspect(folder)
    here = Path(__file__).parent
    md = dict(branch=git("branch","--show-current"),commit=git("rev-parse","HEAD"),
              status=git("status","--porcelain"),diff=git("diff","HEAD","--",str(here/"replay*")),
              sources={p.name:sha(p) for p in here.glob("replay*") if p.is_file()},
              inputs=hashes,counts=counts,points=points,complete=False,
              command='bash experiments/livo-isaac-walk/motion/replay.sh "$run" '+name)
    (dest/"inputs.json").write_text(json.dumps(md,indent=2,ensure_ascii=False)+"\n")
    reports = []
    for arm in ("ref","B1"):
        args=SimpleNamespace(install=run_dir/"frontend",library=base/"frozen/maintenance",
                             template=base.parent/"O/matrix/Dynamic01/B1",output=dest/arm,
                             bag=folder,arm="ref",seconds=-1.0,extra=None)
        reports.append(run_arm(args,digest(hashes),counts,points))
    for key in ("windows","binary","library","input_sha256","common_config_sha256","calib"):
        if reports[0][key]!=reports[1][key]:
            raise RuntimeError("paired mismatch "+key)
    md["complete"] = True
    (dest/"inputs.json").write_text(json.dumps(md,indent=2,ensure_ascii=False)+"\n")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir",type=Path)
    parser.add_argument("base",type=Path)
    parser.add_argument("names",nargs="+")
    opts=parser.parse_args()
    for name in opts.names:
        run(opts.run_dir,opts.base,name)
