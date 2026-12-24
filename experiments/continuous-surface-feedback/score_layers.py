"""冻结预测后才载入原始场景和独立机位。按材质、原语与观测统计，未重建的目标也计漏检。"""

import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from assessment import HeldOut
from depth_layers import Reference, accumulate, summarize
from frozen_layers import load_masks, label_rays
from observations import beam_measurements, read_beams
from surface_mesh import FirstReturn, load
from visits import MAPS, VISITS, prior_files

ENTRANCE = "MI_DoorEntrance_glass"


def capture(source, visit):
    """定位指定复访趟次的采集记录。"""
    return source/VISITS[visit]/"evaluation"/("synchronized" if visit == "A" else "first")


def metrics(n, tp, total):
    """按预测数、命中数和目标总数计算精确率与召回率。"""
    precision = tp/n if n else None
    recall = tp/total if total else None
    return dict(tp=tp, fp=n-tp, fn=total-tp, precision=precision, recall=recall,
                f1=2.*tp/(n+total) if n+total else None)


def evaluate(source, run, name, visit, out, estimate=None, refocus=False, spacing=False, boundary=False, paths=False,
             native=False, repeat=False):
    """在独立机位投影已冻结的分层预测，将未建目标计入漏检。"""
    if visit in name and (name, visit) != ("A", "A"):
        raise ValueError("禁止在含复访自身的联合图上算独立迁移成绩")
    folder = run/"models"/name
    meta, layers, methods = load_masks(folder, refocus, spacing, boundary, paths, repeat)
    tile = np.load(folder/"support.npz")["tile"]
    revised = FirstReturn(load(folder/"physical.npz"))
    original = FirstReturn(load(prior_files(source, name)[1]))
    scene = source/"diagnostic"/"final_reference"
    labels = load_json(scene/"prims.json")["prims"]
    materials = np.asarray([p["material"] for p in labels])
    anchor = np.load(source/"replication"/"evaluation"/"truth.npz")["anchor"]
    reference = Reference(scene, anchor, ENTRANCE)
    iid = np.load(scene/"scene.npz")["index"]
    entrance = materials == ENTRANCE
    glass = np.char.endswith(np.char.lower(materials), "_glass")
    held = HeldOut(capture(source, visit), 1)
    poses = held.poses
    if native and not estimate:
        raise ValueError("需要对应帧的曝光外参")
    if estimate:
        with np.load(estimate) as records:
            exposure = records["exposure"]
            if native:
                packet = source/VISITS[visit]/"sensors"/"post_vio_odometry.npz"
                with np.load(packet) as raw:
                    np.testing.assert_array_equal(raw["stamp_ns"], records["trace"]["stamp"])
                    # 在同一曝光外参下仅撤去地图修正，避免把姿态变化误读成材质检测的变化。
                    exposure = raw["poses"] @ np.linalg.inv(records["poses"]) @ exposure
            poses = {key: exposure[int(key)] for key in poses}
    valid_frames = 0
    stat = np.zeros((len(materials)+1, len(methods)+3), np.int64)
    subsets = defaultdict(Counter)
    by_frame = []
    joint = defaultdict(Counter)
    for key, matrix in held.poses.items():
        rays = held.rays
        truth, prim, _ = reference.whole.cast(np.array(matrix), rays)
        ids = np.where(prim >= 0, iid[prim], len(materials)).astype(int)
        pose = np.asarray(poses[key])
        if np.isfinite(pose).all():
            depth, face, _ = revised.cast(pose, rays)
            valid_frames += 1
        else:
            face = np.full(len(ids), -1)
            depth = np.zeros(len(ids))
        present = face >= 0
        cells = tile[face]
        correct_layer = present & (np.abs(truth-depth) <= .05)
        primary = present & layers["candidate"][cells]
        arrays = [np.ones(len(ids), bool), present, primary & correct_layer]
        predicted = dict(label_rays(layers, methods, face, tile))
        arrays += list(predicted.values())
        for key_method in ("refined", "transmission", "repeated", "reinforced", "all_risks"):
            if key_method not in predicted:
                continue
            region = predicted[key_method] & np.r_[glass, False][ids]
            depth_error = np.abs(truth[region]-depth[region])
            joint[key_method].update(cm=int((depth_error <= .01).sum()), five_cm=int((depth_error <= .05).sum()))
        for j, mask in enumerate(arrays):
            stat[:, j] += np.bincount(ids[mask], minlength=len(stat))
        door = reference.selected[prim] & (prim >= 0)
        by_frame.append((int(key), int(door.sum()), int(primary.sum()), int((door & primary).sum())))
        if not estimate:
            ends, origins = read_beams(held.root, key)
            vectors, ranges = beam_measurements(ends, origins)
            laser_pose = np.asarray(held.laser_poses[key])
            first, tag, _ = reference.whole.cast(laser_pose, vectors, origins)
            group = np.where(tag >= 0, iid[tag], len(materials)).astype(int)
            target = reference.selected[tag] & (tag >= 0)
            group_names = np.append(materials, "miss")[group]
            spans = dict(all=np.ones(len(first), bool), entrance=target,
                         edges=np.isin(group_names, ["MI_DoorEntrance", "MI_Elevator", "MI_DrinksMachine"]),
                         floor=np.char.startswith(group_names, "MI_Floor"))
            for mode, model in (("original", original), ("continuous", revised)):
                predicted, _, _ = model.cast(laser_pose, vectors, origins)
                for suffix, selected in spans.items():
                    accumulate(subsets, mode+"_"+suffix, predicted, ranges, selected)
    hist = stat.sum(0)
    result = dict(revision=meta["revision"], prediction=meta["layers"], focus=meta.get("focus"),
                  spacing=meta.get("spacing"), boundary=meta.get("boundary"), visit=visit, map=name,
                  paths=meta.get("paths"), pixel_count=int(hist[0]), coverage=int(hist[1]), frames=len(poses), valid_frames=valid_frames,
                  view=sha256_file(estimate) if estimate else "reference", ranges=summarize(subsets))
    for label, target in (("entrance", entrance), ("glass", glass)):
        row = stat[:-1][target].sum(0)
        result[label] = {k: metrics(int(hist[j]), int(row[j]), int(row[0])) for j, k in enumerate(methods, 3)}
        result[label]["matched_depth"] = metrics(int(hist[methods.index("candidate")+3]), int(row[2]), int(row[0]))
        result[label]["total"] = int(row[0])
        result[label]["mapped"] = int(row[1])
    result["materials"] = {}
    for m in np.unique(materials):
        row = stat[:-1][materials == m].sum(0)
        if row[0]:
            result["materials"][m] = dict(n=int(row[0]), **{k: int(row[j]) for j, k in enumerate(methods, 3)})
    if joint:
        result["use_recorded_pose"] = native
        result["macro_recall"] = {}
        for method, counts in joint.items():
            result["macro_recall"][method] = float(np.mean([
                stats[method]/stats["n"] for key_name, stats in result["materials"].items()
                if key_name.lower().endswith("_glass")]))
            measurement = result["glass"][method]
            for code, distance in (("cm", 10), ("five_cm", 50)):
                result["glass"][method+f"_{distance}mm"] = metrics(
                    measurement["tp"]+measurement["fp"], counts[code], result["glass"]["total"])
    result["panes"] = [(labels[i]["prim"], int(stat[i, 0]), int(stat[i, methods.index("candidate")+3]))
                       for i in np.flatnonzero(entrance)]
    out.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out/(visit+".npz"), counts=stat, frames=np.array(by_frame, np.int64))
    if repeat:
        result["repeat"] = meta["repeat"]
    atomic_write_json(out/(visit+".json"), result, indent=2)
    print(visit, result["entrance"]["candidate"], result["glass"]["candidate"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("name", choices=MAPS)
    parser.add_argument("visit", choices=VISITS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--estimate", type=Path)
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--refocus", action="store_true")
    parser.add_argument("--spacing", action="store_true")
    parser.add_argument("--boundary", action="store_true")
    parser.add_argument("--paths", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    evaluate(**vars(parser.parse_args()))
