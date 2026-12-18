"""读取完整联合实验，逐图核对定位、地图写入和行人代理。不向前端供数。"""
from collections import Counter
import csv
import hashlib
import json
from pathlib import Path
import struct
import sys

import cv2
import numpy as np
import yaml

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.geometry.rigid import pose_transform
from embodied_navigation.localization_mapping.backend.baseline_benchmark import associate_trajectories


RECORD = np.dtype([("xyz", "<f4", (3,)), ("flags", "<u4")])
HEADER = struct.Struct("<dI")
BITS = dict(stable=1, dynamic=2, matched=4, inserted=8, rejected=16)
LABELS = ("main", "raw", "strict", "tight")


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def receipt(folder):
    path = folder / "receipt.json"
    rec = json.loads(path.read_text())
    if rec["complete"] is not True or rec["arm"] != folder.name or rec["config"]["map_stride"] != 1:
        raise ValueError(f"incomplete arm or subsampled updates: {folder.name}")
    return rec


def point_records(folder):
    """逐帧核对激光统计，拒绝部分写完、截断或来源不一致的输入。"""
    rec = receipt(folder)
    data = np.memmap(folder / "updates.bin", dtype=np.uint8, mode="r")
    times, scans = [], []
    offset = 0
    with (folder / "laser.csv").open() as stream:
        for row in csv.DictReader(stream):
            stamp, n = HEADER.unpack_from(data, offset)
            offset += HEADER.size
            items = np.frombuffer(data, dtype=RECORD, count=n, offset=offset)
            offset += n * RECORD.itemsize
            expected = [int(row[k]) for k in ("stable", "foreground", "matched", "inserted", "removed")]
            flags = items["flags"]
            observed = [int(np.count_nonzero(flags & flag)) for flag in BITS.values()]
            if abs(stamp - float(row["time"])) > 1e-6 or n != int(row["points"]) or expected != observed:
                raise ValueError((folder.name, stamp, n, row["points"], expected, observed))
            if np.any((flags & 20) == 20):
                raise ValueError("matched and rejected")
            times.append(stamp)
            scans.append(items)
    if offset != len(data) or len(times) != rec["aft_mapped_to_init"]["n"] or np.any(np.diff(times) <= 0):
        raise ValueError((folder.name, "unexpected record length or order", len(times), offset, len(data)))
    return np.array(times), scans


def calibration(folder, shape):
    def params(name):
        return yaml.safe_load((folder / name).read_text())["/**"]["ros__parameters"]
    c = params("camera.yaml")
    if (shape != (c["cam_height"], c["cam_width"]) or c["cam_model"] != "Pinhole"
            or c["scale"] != 1 or any(c["cam_d"+str(i)] for i in range(4))):
        raise ValueError("need matching rectified camera")
    camera = PinholeCamera(*(c["cam_"+key] for key in ("fx", "fy", "cx", "cy")))
    e = params("frontend.yaml")["extrin_calib"]
    r_ci = np.reshape(e["Rcl"], (3, 3)) @ np.reshape(e["extrinsic_R"], (3, 3)).T
    t_ci = np.asarray(e["Pcl"]) - r_ci @ e["extrinsic_T"]
    return camera, r_ci, t_ci


def camera_points(points, pose, r_ci, t_ci):
    """后激光位姿给出世界中的 IMU，行向量右乘得回相机坐标。"""
    wi = pose_transform(pose[1:4], pose[[7, 4, 5, 6]])
    return (points - wi[:3, 3]) @ (wi[:3, :3] @ r_ci.T) + t_ci


def near_depth(camera, xyz, depth):
    """保留索引，避免把同一像素里的不同深度回波全部划为人体。"""
    z = xyz[:, 2]
    use = np.flatnonzero((z >= .4) & (z <= 6))
    u, v = np.rint(camera.project(xyz[use])).astype(np.int64).T
    fov = (u >= 0) & (v >= 0) & (u < depth.shape[1]) & (v < depth.shape[0])
    u, v, use = u[fov], v[fov], use[fov]
    d = depth[v, u] * .001
    valid = (d >= .4) & (d <= 6)
    normalized = np.abs(d - z[use]) / (.08 + .025*d)
    agreed = valid & (normalized <= 1)
    totals = dict(points=len(xyz), fov=len(use), valid=int(valid.sum()))
    return use[agreed], u[agreed], v[agreed], normalized[agreed], totals


def regions(mask, u, v):
    data = mask.astype(np.uint8)
    inner = cv2.erode(data, np.ones((5, 5), np.uint8))[v, u] > 0
    outer = cv2.dilate(data, np.ones((7, 7), np.uint8))[v, u] == 0
    return inner, outer


def variants(mask, strict, u, v, norm):
    inside, outside = regions(mask, u, v)
    yield "main", inside, outside, norm <= 1
    raw = mask[v, u]
    yield "raw", raw, ~raw, norm <= 1
    yield "strict", *regions(strict, u, v), norm <= 1
    yield "tight", inside, outside, norm <= .5


def counts(flags, prefix):
    data = {prefix: len(flags)}
    for name, bit in BITS.items():
        data[prefix+"_"+name] = int(np.count_nonzero(flags & bit))
    return data


def frame(scan, pose, calib, depth, mask, strict):
    xyz = camera_points(scan["xyz"], pose, *calib[1:])
    ix, u, v, norm, base = near_depth(calib[0], xyz, depth)
    flags = scan["flags"][ix]
    for variant, inside, outside, near in variants(mask, strict, u, v, norm):
        metrics = dict(base, near=int(near.sum()))
        for name, region in (("human", inside), ("outside", outside), ("edge", ~(inside | outside))):
            metrics.update(counts(flags[region & near], name))
        yield variant, metrics


def matching(t, update_t, pose_t):
    scans = dict(zip(*associate_trajectories(t, update_t, .001)))
    poses = dict(zip(*associate_trajectories(t, pose_t, .001)))
    for i in sorted(scans.keys() & poses.keys()):
        j, k = scans[i], poses[i]
        if abs(update_t[j] - pose_t[k]) <= .001:
            yield int(i), int(j), int(k)


def arm_scores(folder, exposures):
    times, scans = point_records(folder)
    poses = np.loadtxt(folder / "aft_mapped_to_init.tum")
    t = exposures["t"]
    calib = calibration(folder, exposures["depth"].shape[1:])
    frames = {}
    for i, j, k in matching(t, times, poses[:, 0]):
        data = frame(scans[j], poses[k], calib, *(exposures[key][i] for key in ("depth", "mask", "strict")))
        timing = dict(image=i, rgb_ns=int(exposures["rgb_ns"][i]), update=j, pose=k,
                      offset_us=(times[j]-t[i])*1e6, pose_us=(poses[k, 0]-t[i])*1e6)
        frames[i] = timing, dict(data)
    return frames


def summary(frames, keys, label):
    total = Counter()
    for i in keys:
        total.update(frames[i][1][label])
    out = dict(total)
    for region in ("human", "outside"):
        for name in BITS:
            out[f"{region}_{name}_pct"] = pct(total[f"{region}_{name}"], total[region])
        reject = total[region+"_rejected"]
        out[region+"_would_match_reject_pct"] = pct(reject, reject + total[region+"_matched"])
    human = total["human_matched"]
    interior = human + total["outside_matched"]
    out["human_in_matches_pct"] = pct(human, interior + total["edge_matched"])
    out["human_in_interior_matches_pct"] = pct(human, interior)
    out["frames"] = len(keys)
    out["frames_human"] = sum(frames[i][1][label]["human"] > 0 for i in keys)
    return out


def pct(a, b):
    return 100*a/b if b else None


def table(path, rows):
    with path.open("x") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)


def score(mask_root, data_root, result, arms):
    result.mkdir()
    mask_file = mask_root / (data_root.name + ".npz")
    with np.load(mask_file) as source:
        source = {k: source[k] for k in ("t", "rgb_ns", "depth_ns", "mask", "strict", "depth")}
    if np.any(source["depth_ns"] != source["rgb_ns"]):
        raise ValueError("depth and color not synchronized")
    hashes = {mask_file.name: digest(mask_file), "script": digest(Path(__file__))}
    scores, reports = {}, {}
    for arm in arms:
        folder = data_root / arm
        rec = receipt(folder)
        if "M3DGR_"+data_root.name not in rec["data"]:
            raise ValueError((arm, "incorrect source"))
        frames = arm_scores(folder, source)
        scores[arm] = frames
        rows = [dict(timing, label=label, **metrics) for timing, data in frames.values()
                for label, metrics in data.items()]
        table(result / (arm+".csv"), rows)
        paths = ("receipt.json", "camera.yaml", "frontend.yaml", "updates.bin", "laser.csv", "aft_mapped_to_init.tum")
        hashes[arm] = {p: digest(folder / p) for p in paths}
        reports[arm] = dict(config=rec["config"], n_rgb=len(source["t"]), n_match=len(frames),
                            missing=sorted(set(range(len(source["t"]))) - set(frames)))
    common = sorted(set.intersection(*(set(frames) for frames in scores.values())))
    if not common:
        raise ValueError("no simultaneous frames")
    rows = []
    for arm, frames in scores.items():
        for variant in LABELS:
            for span, indices in (("common", common), ("full", list(frames))):
                s = summary(frames, indices, variant)
                rows.append(dict(arm=arm, label=variant, span=span, **s))
                if variant == "main" and span == "common":
                    print(data_root.name, arm, "images", s["frames"], "human", s["human"],
                          "matched", s["human_matched"], "inserted", s["human_inserted"],
                          *(round(s[k] or 0., 3) for k in ("human_dynamic_pct", "human_stable_pct",
                            "human_matched_pct", "human_inserted_pct", "outside_dynamic_pct")), flush=True)
    table(result / "summary.csv", rows)
    report = dict(source=data_root.name, arms=reports, common=common, sha256=hashes, complete=True)
    (result / "receipt.json").write_text(json.dumps(report, indent=2)+"\n")


if __name__ == "__main__":
    cv2.setNumThreads(1)
    score(*map(Path, sys.argv[1:4]), sys.argv[4:])
