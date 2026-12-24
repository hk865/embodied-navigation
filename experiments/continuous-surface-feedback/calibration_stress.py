"""向相机模型注入跨两段共享的标定偏差，固定激光面，从建图照片重新提取光流证据。"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from frozen_layers import load_masks
from near_layer import NearLayer
from repeat_parallax import repeat
from visual_support import aggregate


def variants():
    """枚举两段图像共同使用的相机标定扰动。"""
    yield "nominal", (0., 0., 0.)
    for i, (field, steps) in enumerate((("z_mm", (1, 5, 15)), ("yaw_mdeg", (25, 250, 1000)), ("focal_permille", (1, 5, 10)))):
        for step in steps:
            for value in (step, -step):
                yield field+f"{value:+d}", tuple(float(value if k == i else 0) for k in range(3))


def stable_masks(predictions):
    """各轴小扰动、全部扰动分别求一致正票与翻转区。不外推到未抽样的联合标定。"""
    params = dict(variants())

    def within(bound):
        return [key for key, value in params.items() if np.all(np.abs(value) <= bound)]

    fine = within([1., 25., 1.])
    inner = within([5., 250., 5.])
    output = {}
    for name, entries in (("fine", fine), ("small", inner), ("wide", list(params))):
        votes = np.stack([predictions[k] for k in entries])
        output[name] = votes.all(0)
        output[name+"_uncertain"] = votes.any(0) & ~output[name]
    return output


def calibrated(body, rig, z_mm, yaw_mdeg, focal_permille):
    """在光学局部坐标上右乘相机安装扰动。焦距按比例改变，固定主点。"""
    mount = np.eye(4)
    mount[:3, :3] = Rotation.from_euler("y", yaw_mdeg/1000., degrees=True).as_matrix()
    mount[2, 3] = z_mm/1000.
    camera = list(rig)
    camera[2] *= 1.+focal_permille/1000.
    return {key: (np.asarray(pose) @ mount).tolist() for key, pose in body.items()}, camera


def trial(model, dest, name, recovery=None):
    """按指定标定重新提取图像证据，记录恢复前后的对照材料。"""
    folder = model/"models"/"offsets"
    raw = model/"input" if recovery is None else dest/"focal_permille+5"
    info, layers, _ = load_masks(folder, False)
    g = dict(np.load(folder/"support.npz"))
    root = dest/name
    config = load_json(raw/"training.json")
    parameters = dict(variants())[name] if recovery is None else (0., 0., 0.)
    photo, rig = calibrated(load_json(raw/"photo.json"), config["calibration"], *parameters)
    if recovery is not None:
        if "combined" not in recovery:
            raise ValueError("缺少可观测的焦距候选，不能重算")
        if (recovery["camera"] != sha256_file(raw/"training.json")
                or recovery["input"] != sha256_file(raw/"photo.json")):
            raise ValueError("焦距估计来自不同标定或不同位姿")
        rig[2] = recovery["combined"]
    root.mkdir(parents=True)
    (root/"rgb").symlink_to((raw/"rgb").resolve())
    (root/"physical.npz").symlink_to((folder/"physical.npz").resolve())
    (root/"support.npz").symlink_to((folder/"support.npz").resolve())
    atomic_write_json(root/"training.json", dict(config, calibration=rig))
    atomic_write_json(root/"photo.json", photo)
    aggregate(root, root, name)
    tracks = dict(np.load(root/"tracks.npz"))
    result = repeat(g, tracks, NearLayer(root, root, g), layers["first"])
    path = root/"repeat.npz"
    np.savez_compressed(path, **result)
    if name == "nominal":
        with np.load(folder/"repeat.npz") as reference:
            for k, actual in result.items():
                np.testing.assert_array_equal(actual, reference[k])
    atomic_write_json(root/"result.json",
                      dict(input=info["revision"], camera=rig, perturbation=parameters,
                           tracks=sha256_file(root/"tracks.npz"), repeat=sha256_file(path)), indent=2)
    print(name, int(result["repeated"].sum()), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--names", nargs="+", choices=dict(variants()), default=list(dict(variants())))
    parser.add_argument("--recovery", type=Path)
    args = parser.parse_args()
    if args.recovery:
        value = load_json(args.recovery)
        trial(args.model, args.dest, "broad" if value["broad"] else "narrow", value)
    else:
        for key in args.names:
            trial(args.model, args.dest, key)
