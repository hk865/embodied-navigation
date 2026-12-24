"""直接比较已保存的 MapStore 质心和另一趟实测点集，不采样三角网格。"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from cross_score import common_pose
from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from observations import inside, read_laser
from robot_stream import key


def distance_summary(distance):
    """汇总实测点与已保存地图质心之间的距离。"""
    return dict(count=len(distance), median_mm=float(np.median(distance)*1000.),
                p95_mm=float(np.percentile(distance, 95)*1000.),
                within30=float((distance <= .03).mean()), within100=float((distance <= .10).mean()))


def cloud_samples(source, poses, region):
    """按位姿与指定区域提取独立点云样本。"""
    blocks = []
    for name, pose in poses.items():
        xyz = transform_points(np.asarray(pose), read_laser(source, name))
        blocks.append(xyz[inside(xyz, region)])
    return np.concatenate(blocks)


def compare_saved(query, model):
    """直接核对已存地图质心与另一趟实测点集。"""
    if model.resolve() == query.resolve():
        raise ValueError("MapStore 评估需要另一趟独立的测量")
    ref = query/"scoring"/"synchronized"
    region = np.asarray(load_json(ref/"training.json")["region"])
    measured = cloud_samples(ref, load_json(ref/"beam_poses.json"), region)
    reference = cKDTree(measured)
    saved = model/"survey"/"saved"
    t = common_pose(query, model)
    survey = dict(np.load(model/"survey"/"stream.npz"))
    output = model/"common"/query.name
    output.mkdir(parents=True, exist_ok=True)
    scores = {}
    for name in ("post", "anchor", "final"):
        cameras = survey[name][survey["kf"]] @ inverse_transform(survey["T_cb"])
        if name != "anchor":
            table = load_json(saved/(name+".json"))
            np.testing.assert_allclose(cameras, [table[key(i)] for i in survey["kf"]], atol=1.e-9, rtol=0.)
        model_points = cloud_samples(saved, {key(i):t @ c for i, c in zip(survey["kf"], cameras)}, region)
        model_tree = cKDTree(model_points)
        precision = distance_summary(reference.query(model_points, workers=4)[0])
        recall = distance_summary(model_tree.query(measured, workers=4)[0])
        scores[name] = dict(map_to_scan=precision, scan_to_map=recall)
        print(name, precision["within30"], recall["within30"], flush=True)
    atomic_write_json(output/"centroids.json", dict(query=query.name, model=model.name, scores=scores), indent=2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("query", type=Path)
    cli.add_argument("model", type=Path)
    compare_saved(**vars(cli.parse_args()))
