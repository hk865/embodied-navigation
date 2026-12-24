"""保持留出投影、机位和分母不变，单独评估已冻结的不同标定下的复测结论。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from calibration_stress import variants, stable_masks
from observations import Rig
from score_panels import apertures, panel_names
from surface_mesh import FirstReturn, load


def evaluate(capture, model, reference, dest, out, recalibrate=False):
    """在相同留出机位和统计分母下比较各标定方案。"""
    baseline = load_json(reference)
    scene = load_json(capture/"scoring"/"reference.json")
    names = panel_names(scene)
    folder = model/"models"/"offsets"
    snapshot = load_json(folder/"layers.json")
    if snapshot["layers"] != baseline["prediction"]:
        raise ValueError("参考评分与原有预测不对应")
    bvh = FirstReturn(load(folder/"physical.npz"))
    query = load_json(model/"query.json")
    rays = Rig(*baseline["calibration"]).rays().reshape(-1, 3)
    with np.load(folder/"support.npz") as g:
        tile = g["tile"]
        size = len(g["sheet"])
    weights = np.zeros((len(names), size), np.int64)
    total = np.zeros(len(names), np.int64)
    for key, camera in query.items():
        group, _ = apertures(scene, np.asarray(scene["poses"][key]), rays, True)
        _, face, _ = bvh.cast(np.asarray(camera), rays)
        total += np.bincount(group, minlength=len(names)+1)[:-1]
        hit = (face >= 0) & (group < len(names))
        np.add.at(weights, (group[hit], tile[face[hit]]), 1)
    np.testing.assert_array_equal(total, [baseline["counts"][key]["pixels"] for key in names])
    results, raw_masks = {}, {}
    cases = dict(variants())
    if recalibrate:
        cases.update(narrow=(0., 0., 0.), broad=(0., 0., 0.))
    for name, values in cases.items():
        path = dest/name/"repeat.npz"
        meta = load_json(path.with_name("result.json"))
        if (meta["repeat"] != sha256_file(path) or meta["perturbation"] != list(values)
                or meta["input"] != snapshot["revision"]):
            raise ValueError("标定、预测或底图与评分设定不符")
        with np.load(path) as z:
            raw_masks[name] = z["repeated"]
            support = weights @ raw_masks[name]
            if name == "nominal":
                np.testing.assert_array_equal(support, [baseline["counts"][k]["repeated"] for k in names])
            vote = {}
            for panel, count, n in zip(names, support, total):
                sheet = baseline["intervals"][panel]["sheet"]
                raw = z["fits"][:, sheet, 0]*1000.
                vote[panel] = dict(coverage=count/n, passes=[float(a) if np.isfinite(a) else None for a in raw])
        results[name] = vote
    for key, mask in stable_masks(raw_masks).items():
        results[key] = {panel: dict(coverage=n/m) for panel, n, m in zip(names, weights @ mask, total)}
    report = dict(total=dict(zip(names, total.tolist())), results=results)
    atomic_write_json(out, report, indent=2)
    for name, row in results.items():
        print(name, " ".join(f"{k} {v['coverage']:.3f}" for k, v in row.items()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("capture", "model", "reference", "dest", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--recalibrate", action="store_true")
    evaluate(**vars(parser.parse_args()))
