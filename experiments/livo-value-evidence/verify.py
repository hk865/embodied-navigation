"""检查真实串行回放三组收据和原始观测到定位、建图行的覆盖。"""
import csv
import hashlib
import json
from pathlib import Path
import sys
import subprocess
import numpy as np


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def check(flag, label):
    if not flag:
        raise ValueError(label)


def audit(root):
    off, summary, detail = [root/name for name in ("off", "summary", "detail")]
    receipts = [json.loads((p/"receipt.json").read_text()) for p in (off, summary, detail)]
    for r in receipts:
        check(r["complete"] and r["code"] == 0, "incomplete")
    for k in ("data", "cpu", "calib", "binary", "windows", "applied"):
        check(all(r[k] == receipts[0][k] for r in receipts), k)
    for k in ("imu","lidar","image","first_ns","last_ns"):
        check(len({r["input"][k] for r in receipts}) == 1, k)
    check(receipts[1]["library"] == receipts[2]["library"], "instrument library")
    results = {}
    for name in ("aft_mapped_to_init.tum","post_vio_odometry.tum","windows.csv","image_updates.csv",
                 "lidar_digest.csv","map_digest.csv","visual_digest.csv"):
        paths = [summary,detail] if "digest" in name else [off,summary,detail]
        hashes = {digest(path/name) for path in paths}
        check(len(hashes) == 1, f"mismatch {name}")
        results[name] = hashes.pop()
    def read(name):
        with (detail/(name+".csv")).open() as stream:
            return list(csv.DictReader(stream))
    lio = [r for r in read("lidar_digest") if int(r["final"])]
    writes = read("map_digest")
    frames = [int(row["frame"]) for row in writes]
    check(frames == list(range(1,len(writes)+1)) == [int(r["frame"]) for r in lio], "frame")
    sizes = np.array([int(r["count"]) for r in writes])
    times = np.array([int(r["stamp_ns"]) for r in writes],dtype=np.int64)
    check(len(lio) == receipts[0]["aft_mapped_to_init"]["n"],"lio")
    check(np.all(np.diff(times)>0), "timestamps")
    offsets = np.r_[0, np.cumsum(sizes)]
    points = np.memmap(detail/"map_rows.bin",dtype="<f8",mode="r").reshape(-1,8)
    rows = np.memmap(detail/"lidar_rows.bin",dtype="<f8",mode="r").reshape(-1,12)
    for a,counts in [(points,sizes),(rows,[int(r["count"]) for r in lio])]:
        check(np.array_equal(a[:,0],np.repeat(frames,counts)) and np.isfinite(a).all(),"array")
        for idx,block in enumerate(np.split(a,np.cumsum(counts)[:-1])):
            check(np.all(np.diff(block[:,1])>0) and np.all((block[:,1]>=0)&(block[:,1]<sizes[idx])),"index")
    raw = np.loadtxt(detail/"raw_links.csv",delimiter=",",dtype=np.int64,skiprows=1,ndmin=2)
    slots = np.searchsorted(times,raw[:,0])
    check(np.array_equal(times[slots],raw[:,0]),"original stamp")
    check(np.all((raw[:,1]>=0)&(raw[:,1]<sizes[slots])), "original row")
    check(np.all(raw[:,4]>=raw[:,5]) and np.all(raw[:,2:4]>=0),"identity")
    check(len(np.unique((raw[:,2]<<32)+raw[:,3]))==len(raw),"repeated raw observation")
    linked = np.bincount(offsets[slots]+raw[:,1],minlength=len(points))
    check(np.all(linked>0), "missing origin")
    views = read("visual_digest")
    check(len(views)==receipts[0]["post_vio_odometry"]["n"],"vio")
    src = read("visual_sources")
    ids = {int(row["point"]) for row in src}
    check(len(ids)==len(src)==sum(int(r["created"]) for r in views),"point IDs")
    for s in src:
        check(1<=int(s["lidar_frame"])<=len(sizes) and
              0<=int(s["pv_row"])<sizes[int(s["lidar_frame"])-1],"visual origin")
    candidates = read("visual_candidates")
    check(all(int(c["point"]) in ids for c in candidates),"references")
    solves = read("visual_uses")
    check(all(s["solver_mask"].count("1")==int(s["patch_uses"]) for s in solves),"mask")
    return dict(checksums=results, inputs=receipts, lidar_frames=len(lio),
                visual_frames=len(views), raw_links=len(raw), map_inputs=len(points),
                matched=len(rows), visual_points=len(src), visual_candidates=len(candidates),
                visual_solves=len(solves), max_per_centroid=int(linked.max()),
                commit=subprocess.check_output(["git","rev-parse","HEAD"], text=True).strip())


if __name__=="__main__":
    print(json.dumps(audit(Path(sys.argv[1])),ensure_ascii=False,indent=2))
