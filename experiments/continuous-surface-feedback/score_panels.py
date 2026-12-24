"""只读台架评分通道。以六个面框内部的所有留出像素与光束为分母，敞口也有独立分母。"""

import argparse
from pathlib import Path
import numpy as np

from embodied_navigation.common.geometry.rigid import inverse_transform
from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from observations import Rig, read_laser
from pose_eval import trajectory
from frozen_layers import load_masks, label_rays
from echo_pairs import pair_slots
from contact_field import query as query_field
from surface_mesh import FirstReturn, load


def panel_names(scene):
    """从评分场景读取面板及敞口的标识。"""
    fields = list(scene["order"])
    if "split" in fields:
        fields[fields.index("split")] = "split_clear"
        fields += ["split_solid"]
    return fields


def apertures(scene, pose, rays, full=False):
    """以所有下边框定位同一测试平面，内侧收进各边宽度的 5%，排除厚框外沿。"""
    trim = [b for b in scene["objects"] if b["material"] == "rim" and b["size"][1] > 1.]
    y = np.unique([b["center"][1] for b in trim])
    panes = [b for b in scene["objects"] if b["material"] == "clear"]
    x = panes[0]["center"][0]-.5*panes[0]["size"][0]
    z = panes[0]["center"][2]
    width, height = np.array(panes[0]["size"])[1:]*(.5 if full else .45)
    world = rays @ pose[:3, :3].T
    depth = (x-pose[0, 3])/np.maximum(world[:, 0], 1.e-9)
    cross = pose[:3, 3]+world*depth[:, None]
    valid = (world[:, 0] > .05) & (np.abs(cross[:, 2]-z) < height)
    ids = np.full(len(valid), len(panel_names(scene)))
    if full:
        # 射线须同时穿过边框前缘和板面才看得见板。敞口还要穿过后缘。
        rim = next(b for b in scene["objects"] if b["material"] == "rim" and b["size"][2] > 1.)
        opening = (y[1]-y[0]-rim["size"][1])*.5
        front, back = (rim["center"][0]+rim["size"][0]*np.array([-.5, .5]))
        slope = world[:, 1:]/np.maximum(world[:, :1], 1.e-9)
        entry, exit_point = (pose[1:3, 3]+slope*(d-pose[0, 3]) for d in (front, back))
    for i, lateral in enumerate(y):
        inside = valid & (np.abs(cross[:, 1]-lateral) < width)
        if full:
            inside &= (np.abs(entry[:, 0]-lateral) < opening) & (np.abs(entry[:, 1]-z) < height)
            if scene["order"][i] == "open":
                inside &= (np.abs(exit_point[:, 0]-lateral) < opening) & (np.abs(exit_point[:, 1]-z) < height)
        ids[inside] = i
        if scene["order"][i] == "split":
            clear = next(b for b in scene["objects"] if b["material"] == "split_clear")
            on_glass = np.all(np.abs(cross[:, 1:]-clear["center"][1:]) <=
                              np.array(clear["size"])[1:]*.5, axis=1)
            ids[inside & ~on_glass] = len(y)
    return ids, depth


def layer_statistics(path, graph, matches, truth):
    """仅用留出板框内同深度投影最多的面分组。间距取全部可量角点，含小于决策门限及负值。"""
    with np.load(path/"spacing.npz") as record, np.load(path/"tracks.npz") as tracks:
        groups = graph["sheet"][tracks["tile"][record["ids"]]]
        gap, measured = record["gap"], record["measured"]
    estimates = {}
    for label, hist in zip(panel_names(truth), matches):
        if not hist.any():
            estimates[label] = None
            continue
        selected = int(hist.argmax())
        values = gap[measured & (groups == selected)]*1000
        estimates[label] = dict(sheet=selected, pixels=int(hist[selected]), samples=len(values),
                                share=float(hist.max()/hist.sum()),
                                setup_m=truth.get("spacing", {}).get(label),
                                mm=np.percentile(values, [10, 50, 90]).tolist() if len(values) else None)
    return estimates


def evaluate(folder, model, name, out, full=False, refocus=False, spacing=False, boundary=False, paths=False, repeat=False):
    """按留出像素与光束的完整分母评估台架分层预测。"""
    path = model/"models"/name
    receipt, evidence, methods = load_masks(path, refocus, spacing, boundary, paths, repeat)
    data = dict(np.load(path/"support.npz"))
    field = None
    if receipt.get("returns") is not None:
        with np.load(path/"paths.npz") as raw:
            field = {k: raw[k] for k in ("corners", "support", "rate")}
    model_map = FirstReturn(load(path/"physical.npz"))
    truth = load_json(folder/"scoring"/"reference.json")
    query = load_json(model/"query.json")
    index = load_json(folder/"sensors"/"index.json")
    rays = Rig(*index["calibration"]).rays().reshape(-1, 3)
    anchor = inverse_transform(np.asarray(truth["poses"][min(truth["poses"])]))
    gt = np.stack([anchor @ truth["poses"][k] for k in query])
    stats = trajectory(np.array(list(query.values())), gt)
    labels = panel_names(truth)+["outside"]
    count = {name: {} for name in labels}
    sheet = data["sheet"][data["tile"]]
    matches = np.zeros((len(labels)-1, int(sheet.max())+1), dtype=np.int64)

    def record(key, mask, ids):
        sums = np.bincount(ids[mask], minlength=len(labels))
        for tag, n in zip(labels, sums):
            count[tag][key] = count[tag].get(key, 0)+int(n)

    for key, pose in query.items():
        source = np.array(truth["poses"][key])
        zones, depth = apertures(truth, source, rays, full)
        pred, face, weights = model_map.cast(np.array(pose), rays)
        hit = face >= 0
        record("pixels", np.ones(len(face), bool), zones)
        near = hit & (np.abs(depth-pred) < .05)
        record("surface", near, zones)
        if spacing:
            include = near & (zones < len(matches))
            np.add.at(matches, (zones[include], sheet[face[include]]), 1)
        record("background", hit & (pred-depth > .3), zones)
        for method, mask in label_rays(evidence, methods, face, data["tile"]):
            record(method, mask, zones)
        if field is not None:
            local = query_field(field, face, weights, data["tile"], evidence)
            if repeat:
                local["reinforced_pair"] = local["resolved"] | (hit & evidence["repeated"][data["tile"][face]])
            for method, mask in local.items():
                record(method, mask, zones)
        beam = read_laser(folder/"sensors", key)
        distance = np.linalg.norm(beam, axis=1)
        ids, z = apertures(truth, source, beam/distance[:, None], full)
        record("rays", np.ones(len(beam), bool), ids)
        record("near", np.abs(distance-z) < .05, ids)
        record("far", distance-z > .3, ids)
        if receipt.get("returns") is not None:
            paired = pair_slots(dict(np.load(folder/"sensors"/"echoes"/(key+".npz"))))
            order = np.argsort(paired.nearest)
            np.testing.assert_allclose(paired.distance[paired.nearest[order]], distance, atol=1.e-5)
            record("dual", paired.farther[order] >= 0, ids)
    intervals = layer_statistics(path, data, matches, truth) if spacing else {}
    if receipt.get("returns") is not None:
        observations = np.load(path/"paths.npz")["pairs"]
        sheets = data["sheet"][observations[:, 0].astype(int)]
        for item in intervals.values():
            if item is None:
                continue
            dist = observations[sheets == item["sheet"], 2]*1000.
            item.update(dual_samples=len(dist), dual_mm=np.percentile(dist, [10, 50, 90]).tolist() if len(dist) else None)
    if repeat:
        fits = np.load(path/"repeat.npz")["fits"]
        for item in intervals.values():
            if item is None:
                continue
            rows = fits[:, item["sheet"]]
            item["passes_mm"] = [float(v*1000) if np.isfinite(v) else None for v in rows[:, 0]]
            item["accepted"] = bool(np.any(evidence["repeated"][data["sheet"] == item["sheet"]]))
    for key in labels:
        m = count[key]
        print(name, key, m["pixels"], "激光近交", round(m["near"]/max(1, m["rays"]), 3),
              "网格/视差/光学/双证据/镜像", np.round([m[k]/max(1, m["pixels"]) for k in
              ("surface", "local", "optical", "coherent", "candidate")], 3), flush=True)
    atomic_write_json(out, dict(name=name, calibration=index["calibration"], pose=stats, counts=count,
                                prediction=receipt["layers"], focus=receipt.get("focus"),
                                spacing=receipt.get("spacing"), boundary=receipt.get("boundary"),
                                intervals=intervals, paths=receipt.get("paths"), returns=receipt.get("returns"),
                                **({"repeat": receipt["repeat"]} if repeat else {}),
                                full=full, frames=len(query)), indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("folder", "model"):
        parser.add_argument(key, type=Path)
    parser.add_argument("name")
    parser.add_argument("out", type=Path)
    parser.add_argument("--full", action="store_true")
    parser.add_argument("--refocus", action="store_true")
    parser.add_argument("--spacing", action="store_true")
    parser.add_argument("--boundary", action="store_true")
    parser.add_argument("--paths", action="store_true")
    parser.add_argument("--repeat", action="store_true")
    evaluate(**vars(parser.parse_args()))
