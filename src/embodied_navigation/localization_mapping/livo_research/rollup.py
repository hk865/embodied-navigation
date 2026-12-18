"""按原生执行核型汇总回放，固定结果分母并保留失败。"""
import csv
import hashlib
from itertools import product
import json
from pathlib import Path

import numpy as np

from .map_query import Depth, Laser, predict, renderer, summarize
from .trajectory import score

PRIMARY = tuple("".join(row) for row in product("01", "01", "OGW"))
GROUPS = ("matrix", "repeat", "extra", "sweep", "base", "raw", "bounds", "cross",
          "orig", "guard", "ref", "plus", "clear", "reserve")
ALIASES = dict(base="stock", ref="stock", raw="recorded", orig="recorded",
               bounds="safety", guard="safety")


def index(root, seq, cpu):
    """同一核型相同算法多次完成时，以第一次完整回放为准并检查一致性。"""
    rows, repeated = {}, []
    for prefix in GROUPS:
        for label in (prefix, prefix+"-"+cpu):
            for path in sorted((root/label/seq).glob("*/receipt.json")):
                record = json.loads(path.read_text())
                if not record["complete"]:
                    raise ValueError(f"incomplete: {path}")
                if not all((k < 8) == (cpu == "P") for k in record["cpu"]):
                    continue
                arm = ALIASES.get(prefix, path.parent.name)
                if arm in rows:
                    keys = ("windows.csv", "aft_mapped_to_init.tum", "post_vio_odometry.tum",
                            "planes.bin", "updates.bin")
                    repeated.append(dict(group=label, arm=arm, identical={
                        k: digest(rows[arm]/k) == digest(path.parent/k)
                        for k in keys if (rows[arm]/k).exists()}))
                else:
                    rows[arm] = path.parent
    return rows, repeated


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def matrix_arms(dirs):
    return [a for a in PRIMARY if a in dirs]


def predictions(dirs, data, library, output, gap, laser):
    render = renderer(library)
    source = Laser(data) if laser else Depth(data)
    output.mkdir(parents=True, exist_ok=True)
    paths = {}
    for name, folder in dirs.items():
        if not (folder/"planes.bin").is_file():
            continue
        path = output/(name+".npz")
        paths[name] = path
        # 缓存按输入、平面文件、轨迹、时距及评分实现识别，禁止跨组误用。
        stamp = path.with_suffix(".key")
        files = [data, library, Path(__file__).with_name("map_query.py"), Path(__file__).with_name("metrics.py"),
                 *(folder/f for f in ("planes.bin", "post_vio_odometry.tum", "frontend.yaml", "camera.yaml"))]
        key = "\n".join([str(gap), str(laser), *[digest(f) for f in files]])
        if not (path.is_file() and stamp.is_file() and stamp.read_text() == key):
            predict(folder, source, render, gap, path)
            stamp.write_text(key)
    matrix = {a: paths[a] for a in matrix_arms(paths)}
    pairs = {}
    for k, path in paths.items():
        with np.load(path) as f:
            delta = f["pred"]-f["truth"]
        choice = {"00O": paths["00O"], k: path}
        subset = summarize(choice)
        row = subset[k]
        row.update(near30=float((delta < -.30).mean()), far30=float((delta > .30).mean()),
                   pair_base=subset["00O"]["common"])
        pairs[k] = row
    return {"matrix": summarize(matrix), "pair": pairs}


def flat_rows(seq, cpu, poses, maps):
    v = "post_vio_odometry"
    for name, diag in poses["diag"].items():
        row = dict(sequence=seq, cpu=cpu, arm=name, n=diag["n"], applied=diag["applied"],
                   lost_s=diag["first_jump_at_s"], tail_matched=diag.get("tail_matched"),
                   jump_m=diag["max_jump1s_m"], runtime_s=diag["elapsed_s"],
                   eigen_ratio=diag.get("information_ratio", [None]*3)[2])
        for stage, short in (("aft_mapped_to_init", "lio"), (v, "livo")):
            if stage in poses:
                p = poses[stage][name]
                row.update({short+"_"+k: x for k, x in p["common"].items()})
                row[short+"_unique_mm"] = p["unique"]["rmse_mm"]
            else:
                h = poses[stage+"_anchors"][name]
                row.update({short+"_end_"+k: x for k, x in h["T_Cend_Cstart"].items()})
                row[short+"_file_mm"] = h["published"]["position_mm"]
        if v+"_control" in poses:
            row["rotation_rms_deg"] = poses[v+"_attitude"][name]["rms_deg"]
            row["control_mm"] = poses[v+"_control"][name]["aligned_mm"]
            row["last_segment_mm"] = poses[v+"_control"][name]["signed_mm"][1]
        for feature, key in (("laser", "laser"), ("image", "patch")):
            row.update({key+"_"+k: v for k, v in diag.get(feature, {}).items()})
        for source, stats in maps.items():
            if name not in stats["pair"]:
                continue
            loc = stats["pair"][name]
            short = {k: loc[k] for k in ("coverage", "hit", "near30", "far30", "leaves")}
            for section in ("native", "common", "pair_base"):
                for k, x in loc[section].items():
                    short[section+"_"+k] = x
            if name in PRIMARY and name in stats["matrix"]:
                short.update({"joint_"+k: x for k, x in stats["matrix"][name]["common"].items()})
            row.update({source+"_"+k: x for k, x in short.items()})
        yield row


def table(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(rows)


def summarize_group(root, seq, cpu, gt, auxiliary, gap=1., partial=False):
    dirs, repeated = index(root, seq, cpu)
    if not partial and set(matrix_arms(dirs)) != set(PRIMARY):
        raise ValueError(f"missing: {set(PRIMARY)-dirs.keys()}")
    if "00O" not in dirs:
        raise ValueError("missing 00O")
    stage = root/"scores"/f"delay-{gap:g}"/cpu/seq
    stage.mkdir(parents=True, exist_ok=True)
    poses = score(seq, dirs, gt)
    coverage = {k: str(d.relative_to(root)) for k, d in dirs.items()}
    info = dict(groups=coverage, repeated=repeated, poses=poses)
    (stage/"pose.json").write_text(json.dumps(info, indent=2, allow_nan=False)+"\n")
    sources = ({"laser": auxiliary/"heldout.npz"} if seq == "Hilti_Exp18" else
               {"depth": root/"depth"/(seq+".npz"), "avia": auxiliary/"avia.npz"})
    maps = {}
    for name, path in sources.items():
        maps[name] = predictions(dirs, path, root/"render.so", stage/name, gap, name!="depth")
        (stage/(name+".json")).write_text(json.dumps(maps[name], indent=2, allow_nan=False)+"\n")
    rows = list(flat_rows(seq, cpu, poses, maps))
    table(stage/"summary.csv", rows)
    return rows
