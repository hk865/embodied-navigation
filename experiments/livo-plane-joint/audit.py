"""核对输入、标签、消融开关及逐帧数据，禁止用点数推断真实运动。"""
import argparse
import json
from pathlib import Path
import struct
import subprocess

import numpy as np

from evaluate import FILES, GROUPS, HERE, ts
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file


def check(test, context):
    if not test:
        raise ValueError(str(context))


def numeric(path):
    x=np.genfromtxt(path, names=True, delimiter=",")
    check(all(np.isfinite(x[c]).all() for c in x.dtype.names), path)
    return x


def verify_input(root, seq, masks):
    """按点序核验标签、替换比例、最近帧时间和回波方向。"""
    path=root/"matrix"/seq/"capture"/"xyz.bin"
    result={"xyz":sha256_file(path)}
    for label,field in (("R","people"),("S","panel"),("N","panel")):
        if label=="N":
            masks=numeric(root/"masks"/(seq+"-N.csv"))
        frozen=root/"masks"/(seq+"-"+label+".bin")
        with path.open("rb") as xyz,frozen.open("rb") as marks:
            for row in masks:
                head=xyz.read(20)
                check(marks.read(20)==head, frozen)
                _,n,_=struct.unpack("<dIQ",head)
                m,=struct.unpack("<I",marks.read(4))
                check(n==row["raw"] and m==row[field],frozen)
                points=np.fromfile(xyz,"<f4",n*3).reshape(-1,3)
                items=np.fromfile(marks,[("i","<u4"),("p","<f4",(3,))],m)
                ids=items["i"].astype(int)
                check(len(items)==m and np.all(np.diff(ids)>0) and (ids<n).all(),frozen)
                if m and label!="R":
                    new=items["p"]
                    original=points[ids]
                    check((np.linalg.norm(new,axis=1)<=np.linalg.norm(original,axis=1)+1e-6).all()
                          and (np.linalg.norm(new,axis=1)>.49999).all()
                          and np.allclose(np.einsum("ij,ij->i",new,original),
                                          np.linalg.norm(new,axis=1)*np.linalg.norm(original,axis=1),
                                          rtol=1e-5),frozen)
            check(not marks.read(1) and not xyz.read(1),frozen)
        result[label]=sha256_file(frozen)
    return result


def check_returns(path, masks, mode, arm):
    a=numeric(path/"returns.csv")
    check((a["mode"]==mode).all() and np.array_equal(a["frame"],masks["frame"])
          and np.array_equal(a["raw"],masks["raw"]),path)
    if mode==1:
        return {"frames":len(a)}
    marked=masks["people" if arm[0]=="R" else "panel"]
    check(np.array_equal(a["labels"],marked) and np.array_equal(a["discarded"],marked*(mode>=6)),path)
    check((a["selected"]<=a["first"]).all() and (a["last_selected"]<=a["last"]).all(),path)
    if mode==6:
        check(not a["marked"].any() and not a["selected"].any(),path)
    x={c:int(a[c].sum()) for c in ("raw","labels","discarded","cells","marked","mixed","first",
                                   "selected","last","last_selected")}
    x["mapping_mismatch"]=int(abs(a["cells"]-a["marked"]).sum())
    x["active_frames"]=int((a["selected"]>0).sum())
    x["labeled_frames"]=int((a["labels"]>0).sum())
    x["kept_mae_mm"]=1000*a["kept_abs"].sum()/(x["first"]-x["selected"])
    if x["selected"]:
        x["labeled_mae_mm"]=1000*a["marked_abs"].sum()/x["selected"]
        for c in ("dp_mm","da_mrad"):
            x[c]=np.percentile(a[c][a["selected"]>0],[50,95,100]).tolist()
    return x


def check_joint(folder, arm, n):
    c,i,h=map(int,arm[1:])
    a=numeric(folder/"scales.csv")
    b=numeric(folder/"correlation.csv")
    check(len(a)==n and (a["mode"]==5*h).all() and bool(a["changed"].sum())==bool(h),folder)
    check((b["mode"]==c).all() and (b["iteration"]==0).sum()==n and bool(b["multiple"].sum())==bool(c),folder)
    result=dict(history=int(a["changed"].sum()),correlation=int(b["multiple"].sum()))
    if i:
        v=numeric(folder/"influence.csv")
        check(len(v)==n and np.all(v["mode"]==1) and v["all_touched"].sum()>0,folder)
        result.update(influence=int(v["last_touched"].sum()))
    return result


def collect(root,seq,libraries,external):
    base=root/"matrix"/seq
    masks=numeric(root/"masks"/(seq+".csv"))
    check(masks["offset_ms"].max()<=2,seq)
    inputs=verify_input(root,seq,masks)
    detector=load_json(root/"masks/detector.json")
    check(sha256_file(root/"masks"/(seq+".npz"))==detector[seq]["sha256"],seq)
    inputs["masks"]=detector[seq]["sha256"]
    model=root/"models"/(seq+".txt")
    calibration=load_json(root/"models/scores.json")["results"][seq]
    check(calibration["train"]!=seq and sha256_file(model)==calibration["model_sha256"],seq)
    inputs["history"]=sha256_file(model)
    identity,ref=ts._verified(base/"ref")
    entries={}
    for arm in ["ref","capture",*(arm for group in GROUPS.values() for arm in group)]:
        path=base/arm
        sig,z=ts._verified(path)
        check(identity==sig and ref["cpu"]==[0,1,2,3] and z["binary"]==ref["binary"]
              and z["config"]["seconds"]==30 and len(masks)==z[ts.STAGES[0]]["n"],path)
        expected=dict(ref["config"])
        kind="control"
        stats={}
        if arm.startswith("J"):
            kind="joint"
            c,i,h=map(int,arm[1:])
            expected.update(correlation_mode=c,influence_mode=1 if i else -1)
            if h:
                expected.update(quality_mode=5,quality_model=str(model))
            stats=check_joint(path,arm,len(masks))
        elif arm!="ref":
            kind="returns"
            mode=1 if arm=="capture" else int(arm[1])
            expected.update(return_mode=mode)
            if mode>1:
                expected.update(inject_panel=arm[0]!="R",labels=str(root/"masks"/(seq+"-"+arm[0]+".bin")))
            selection=numeric(root/"masks"/(seq+"-N.csv")) if arm.startswith("N") else masks
            stats=check_returns(path,selection,mode,arm)
        check(expected==z["config"] and z["library"]==libraries[kind],path)
        files=(*FILES,"receipt.json","returns.csv","influence.csv","scales.csv","correlation.csv")
        entries[arm]=dict(stats=stats,sha256={f:sha256_file(path/f) for f in files if (path/f).is_file()},
                          applied=z["applied"],lio_p95_ms=z["timing_ms"]["2"][1],rss_kib=z["peak_child_kib"])
    for arm in ("capture","R2","J000"):
        check(all(entries["ref"]["sha256"][f]==entries[arm]["sha256"][f] for f in FILES),arm)
    for arm, (directory, other) in external.items():
        path=directory/"matrix"/seq/other
        check(all(entries[arm]["sha256"][f]==sha256_file(path/f) for f in FILES),path)
    scores={}
    for group,arms in GROUPS.items():
        path=root/"evaluation"/group/(seq+".json")
        record=load_json(path)
        check(record["rules"]["evaluate.py"]==sha256_file(HERE/"evaluate.py"),path)
        for arm in ("O",*arms):
            for f,h in record["checks"]["sha256"][arm].items():
                check(entries["ref" if arm=="O" else arm]["sha256"][f]==h,path)
        scores[group]=sha256_file(path)
    return dict(inputs=inputs,arms=entries,scores=scores,binary=ref["binary"],source=ref["data"])


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument("root",type=Path)
    p.add_argument("--singletons",nargs=3,type=Path,metavar=("C","I","P"))
    args=p.parse_args()
    root=args.root.resolve()
    external={}
    if args.singletons:
        c,i,h=args.singletons
        external={"J100":(c,"C"),"J010":(i,"IS"),"J001":(h,"P5")}
    libs={k:root/d/"frozen"/k for k,d in (("control","base"),("returns","base"),("joint","combined"))}
    hashes={k:sha256_file(v/"libfast_livo2_core.so") for k,v in libs.items()}
    records={s:collect(root,s,hashes,external) for s in ("Dynamic01","Dynamic03")}
    sha=lambda *args:subprocess.check_output(["git",*args],text=True).strip()
    manifest=dict(branch="exp/livo-revisit-weight",audit_commit=sha("rev-parse","HEAD"),
        commits={p.stem:p.read_text().strip() for p in root.glob("*.sha")},
        worktree=sha("status","--porcelain"),detector=load_json(root/"masks/detector.json"),
        libraries=hashes,sources={k:sha256_file(v/"sources.sha256") for k,v in libs.items()},
        singletons={k:str(v[0]) for k,v in external.items()},records=records,
        inputs="matrix/<seq>/<arm>/{receipt.json,frontend.yaml,camera.yaml}",
        coordinates="camera_init，ROS 消息时标，无尺度刚体对齐",
        reference="cache/slam_baselines/M3DGR_<seq>/gt.tum",
        report="experiments/livo-plane-joint/REPORT.md",entry="experiments/livo-plane-joint/reproduce.sh",
        backup="数据卷和本地分支，无外部副本",status="complete")
    atomic_write_json(root/"manifest.json",manifest,indent=2,ensure_ascii=False,allow_nan=False)
    print(json.dumps({s:len(v["arms"]) for s,v in records.items()}))


if __name__=="__main__":
    main()
