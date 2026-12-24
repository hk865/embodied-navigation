"""移动同一个预测杯子后，在第二次采集的留出机位检查原支撑点附近。"""

import argparse
from collections import defaultdict
from pathlib import Path

import cv2
import numpy as np

from embodied_navigation.common.geometry.rigid import transform_points
from embodied_navigation.common.runtime_io import load_json, atomic_write_json, sha256_file
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh
from assessment import HeldOut, scores
from observations import read_rgb
from surface_mesh import FirstReturn, texture_lookup


class Moved:
    """按预测实例拆分顶点，杯子平移不会拖动相邻桌面。"""

    def __init__(self, directory, action, prior=False):
        info = load_json(directory/"scene.json")
        with np.load(directory/"surface.npz") as surface:
            tags = surface["instances"]
            v = surface["vertices"]+np.array(info["origin"])
            f = surface["faces"]
            self.uv = surface["uv"]
        self.uv[:, :, 1] = 1-self.uv[:, :, 1]
        self.image = cv2.imread(str(directory/"atlas.png"))[:, :, ::-1].copy()
        if prior:
            pos = load_json(directory/"contact.json")["vertex_start"]
            with np.load(directory/"contact.npz") as extra:
                v[pos:] = extra["prior"]
        obj = next(node for node in info["nodes"] if node["name"] == action["object"])
        use = tags == obj["index"]
        vertices, mapping = np.unique(f[use], return_inverse=True)
        shift = np.asarray(action["final"]) - np.asarray(action["initial"])
        f[use] = len(v) + mapping.reshape(-1, 3)
        v = np.vstack([v, v[vertices] + shift])
        self.bvh = FirstReturn(TriangleMesh(v, f, np.zeros_like(v, np.uint8)))

    def query(self, pose, rays):
        """在移动物件后的场景中查询每条射线的交点。"""
        z, face, bary = self.bvh.cast(pose, rays)
        rgb = texture_lookup(self.image, self.uv, face, bary, (len(z), 1))
        return z, rgb.reshape(-1, 3)


def evaluate(args):
    """在移杯后的留出视角检查原支撑点附近的预测。"""
    record = load_json(args.asset/"contact.json")
    if record["source"] != sha256_file(args.original/"scene.json"):
        raise ValueError("原模型与补片不匹配")
    with np.load(args.asset/"contact.npz") as f:
        center = f["origin"]
    action = load_json(args.replay/"receipt.json")["moved"]
    models = dict(unknown=Moved(args.original, action), plane=Moved(args.asset, action, prior=True),
                  revisit=Moved(args.asset, action))
    held = HeldOut(args.capture, 1)
    errors = defaultdict(list)
    colors = defaultdict(list)
    rows = []
    for k, T in held.poses.items():
        pose = np.asarray(T)
        z, masks = held.view(k, pose)
        region = masks["SM_TableC6"]
        truth = z[region]
        rays = held.rays[region]
        xy = transform_points(pose, rays*truth[:, None])[:, :2]-center[:2]
        distance = np.linalg.norm(xy, axis=1)
        keep = distance < .105
        rgb = read_rgb(args.capture, k)[region][keep].astype(float)
        rays, truth, distance = rays[keep], truth[keep], distance[keep]
        subsets = dict(core=distance < .030, footprint=distance < .055, border=distance >= .055)
        rows.append(dict(key=k, **{a: int(m.sum()) for a, m in subsets.items()}))
        for name, model in models.items():
            depth, color = model.query(pose, rays)
            for part, mask in subsets.items():
                errors[(name, part)].append(np.where(depth > 0, depth-truth, np.nan)[mask])
                if name != "plane":
                    colors[(name, part)].append(color[mask]-rgb[mask])
    result = defaultdict(dict)
    for key, chunks in errors.items():
        name, group = key
        err = np.concatenate(chunks)
        pred = err[np.isfinite(err)]
        item = scores(pred, len(err))
        item["ok1"] = float(np.sum(np.abs(pred) <= .001)/len(err))
        item["ok3"] = float(np.sum(np.abs(pred) <= .003)/len(err))
        if key in colors:
            diff = np.concatenate(colors[key])
            item["rgb_mae"] = float(np.mean(np.abs(diff)))
            item["psnr"] = float(-10*np.log10(np.mean((diff/255.)**2)))
        result[name][group] = item
        print(name, group, item["n"], *(round(item[x], 4) for x in ("mae_mm", "ok1", "ok3", "ok10")),
              round(item.get("psnr", 0.), 2))
    atomic_write_json(args.out, dict(held=sha256_file(args.capture/"withheld.json"), action=action,
                      frames=rows, evidence=record, groups=dict(result)), indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("original", "asset", "capture", "replay", "out"):
        parser.add_argument(key, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    evaluate(args)
