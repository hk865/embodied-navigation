"""使用未进入估计的测距通道，以相同原始光束比较各臂两张树的预测。"""

from __future__ import annotations

import importlib
import importlib.util
from pathlib import Path
import sys

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from .records import DEVELOPMENT, PLANE, Series, nearest
from .study import write_csv
from .visibility import classify, VOTES


def load_scoring(source):
    """复用联合实验的逐束插值与首交渲染。外部包单独加载，不覆盖本分支。"""
    root = source/"src"/"embodied_navigation"/"localization_mapping"/"livo_research"
    spec = importlib.util.spec_from_file_location("joint_livo_audit", root/"__init__.py")
    package = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = package
    spec.loader.exec_module(package)
    query = importlib.import_module(spec.name+".map_query")
    files = (root/"map_query.py", root/"metrics.py", root.parent/"_cpp"/"livo_experiment"/"render_leaves.cpp")
    return query, {str(p): sha256_file(p) for p in files}


def data_path(auxiliary, seq):
    if seq == "Hilti_Exp18":
        return auxiliary/seq/"heldout.npz"
    if seq not in DEVELOPMENT:
        raise ValueError(f"非开发序列 {seq}")
    return auxiliary/("M3DGR_"+seq)/"avia.npz"


def ray_targets(source, render, folder, record_path, reference, width):
    """按标定光束计算本臂地图首交；仅对参考臂另外查疑点与簇。"""
    maps = Series(folder/"planes.bin", PLANE)
    trace = np.loadtxt(folder/"post_vio_odometry.tum", ndmin=2)
    source.bind(folder, trace)
    identity = load_json(record_path/"input.json")
    for filename in ("planes.bin", "post_vio_odometry.tum", "frontend.yaml"):
        if sha256_file(folder/filename) != identity["sha256"][filename]:
            raise ValueError(f"离线复核后输入发生变动 {folder/filename}")
    with np.load(record_path/"records.npz") as f:
        samples = f["sample_frame"]
        if reference:
            frames, rows = f["frame"], f["row"]
            subsets = dict(proposal=f["proposal"], selected=f["selected"], clustered=f["size"] >= 5)
    details, coverage = [], []
    for frame in samples:
        t = maps.time[frame]
        when = int(nearest(maps.time, t+3.))
        scan = int(nearest(source.time, t+5.))
        delay = float(source.time[scan]-t)
        status = dict(frame=int(frame), t=float(t), next=int(when), scan=scan, delay_s=delay, rays=0)
        coverage.append(status)
        if abs(delay-5.) > .26 or abs(maps.time[when]-t-3.) > .26:
            continue
        keys, truth, origins, rays = source.targets(scan)
        status["rays"] = len(keys)
        if not len(keys):
            continue
        planes = maps[frame]
        row = dict(frame=np.full(len(keys), frame, "i4"), scan=np.full(len(keys), scan, "i4"),
                   ray=keys.astype("i4"), truth=truth, now=render(planes, width, origins, rays),
                   later=render(maps[when], width, origins, rays))
        if reference:
            here = frames == frame
            for name, mask in subsets.items():
                value = render(planes[rows[here & mask]], width, origins, rays)
                row[name] = np.abs(row["now"]-value) <= .001
        details.append(row)
    if not details:
        return None, coverage
    return {k: np.concatenate([d[k] for d in details]) for k in details[0]}, coverage


def numbers(error, common):
    """逐束计数。未知不参与条件误差分位，但始终进入全射线分母。"""
    valid = np.isfinite(error)
    result = dict(n=len(error), covered=int(valid.sum()), hit=int((np.abs(error) <= .10).sum()),
                  short=int((error < -.30).sum()), missing=int((~valid).sum()),
                  inaccurate=int((valid & (np.abs(error) > .10)).sum()))
    for label, mask in (("native", valid), ("common", common)):
        result[label+"_n"] = int(mask.sum())
        result[label+"_mm"] = (np.percentile(np.abs(error[mask])*1000., [50, 90]).tolist()
                               if mask.any() else None)
    return result


def same_rays(reference, data):
    """固定传感器测量、时间及光束编号，拒绝先按可见位置求交集。"""
    if any(not np.array_equal(reference[k], data[k]) for k in ("frame", "scan", "ray", "truth")):
        raise ValueError("各臂留出光束时刻、编号或实测距离有差异")
    return reference["truth"]


def compare(reference, data):
    """相同原始传感器射线编号共同评分。禁止逐点配对不同轨迹下的面。"""
    truth = same_rays(reference, data)
    first = np.abs(reference["now"]-truth) <= .10
    both = first & (np.abs(reference["later"]-truth) <= .10)
    background = truth-reference["now"] > .30
    masks = {"all": np.ones(len(truth), bool), "hit": first, "stable": both}
    for key in ("proposal", "selected", "clustered"):
        masks[key] = reference[key]
        masks[key+"_background"] = reference[key] & background
        masks[key+"_counter"] = reference[key] & first
    out = {}
    for name, mask in masks.items():
        stage = {}
        for when in ("now", "later"):
            error = data[when][mask]-truth[mask]
            base = reference[when][mask]-truth[mask]
            common = np.isfinite(error) & np.isfinite(base)
            stage[when] = numbers(error, common)
            stage[when]["base_common_mm"] = numbers(base, common)["common_mm"]
        hit = np.abs(data["now"][mask]-truth[mask]) <= .10
        later = np.abs(data["later"][mask]-truth[mask]) <= .10
        stage["gained"] = int((~hit & later).sum())
        stage["lost"] = int((hit & ~later).sum())
        stage["frames"] = int(np.unique(reference["frame"][mask]).size)
        out[name] = stage
    return out


def verify(panel, joint, auxiliary, source_tree, destination, sample):
    """冻结同一面元复核结果，再引入留出传感器，保持因果决策隔离。"""
    meta = load_json(panel/"panel.json")
    seq = meta["sequence"]
    source_path = data_path(auxiliary, seq)
    query, hashes = load_scoring(source_tree)
    library = joint/"render.so"
    render = query.renderer(library)
    laser = query.Laser(source_path)
    hashes.update({str(p): sha256_file(p) for p in (library, source_path, panel/"panel.json")})
    destination.mkdir(parents=True, exist_ok=False)
    report = dict(source=str(source_path), cpu=meta["cpu"], sequence=seq, sample=sample, sha256=hashes,
                  subset_votes={}, summary={}, coverage={})
    reference = None
    for name, path in meta["paths"].items():
        if name == "00O" and "reuse" in meta:
            original = Path(meta["reuse"])/"holdout"/meta["cpu"]/seq/sample
            saved = load_json(original/"summary.json")
            if any(saved["sha256"].get(k) != v for k, v in hashes.items() if k != str(panel/"panel.json")):
                raise ValueError(f"评分器或预留激光数据已更改，不能复用 {original}")
            with np.load(original/"00O.npz") as f:
                reference = dict(f)
            report["sha256"][str(original/"00O.npz")] = sha256_file(original/"00O.npz")
            report["summary"][name] = saved["summary"][name]
            report["coverage"][name] = saved["coverage"][name]
            report["subset_votes"] = saved["subset_votes"]
            continue
        record_path = panel/name/sample
        width = query.config(Path(path))["lio"]["voxel_size"]
        data, count = ray_targets(laser, render, Path(path), record_path, name == "00O", width)
        report["coverage"][name] = count
        if data is None:
            report["summary"][name] = None
            continue
        if name == "00O":
            reference = data
            for key in ("proposal", "selected", "clustered"):
                diff = (data["truth"]-data["now"])[data[key]]
                votes = classify(diff)
                report["subset_votes"][key] = {k: int((votes == i).sum()) for i, k in enumerate(VOTES)}
        if reference is None:
            raise ValueError("缺失有效参考光束")
        report["summary"][name] = compare(reference, data)
        np.savez_compressed(destination/(name+".npz"), **data)
    rows = [dict(arm=arm, **row) for arm, frames in report["coverage"].items() for row in frames]
    write_csv(destination/"coverage.csv", rows)
    atomic_write_json(destination/"summary.json", report, ensure_ascii=False, indent=2, allow_nan=False)
    print(seq, meta["cpu"], sample, report["subset_votes"], flush=True)
    return report
