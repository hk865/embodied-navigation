"""离线消融。只复核同一扫内已有动态回波附近的点，检验视觉的独立增量。"""

from pathlib import Path

import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from baseline import NAMES, checked_file, frame_slices, load_sequence


def local_support(xyz, seeds, radius, minimum):
    """以冻结的原始动态点为种子。新接纳的点不能继续向外传播。"""
    result = np.zeros(len(xyz), dtype=bool)
    if np.count_nonzero(seeds) >= minimum:
        tree = cKDTree(xyz[seeds])
        result[~seeds] = tree.query_ball_point(xyz[~seeds], radius, return_length=True) >= minimum
    return result


def compare_support(base: Path, evidence: Path, output: Path) -> None:
    """共同可见域的几何对照、共同匹配域的几何对照和补偿视觉确认。"""
    digest = sha256_file(base / "manifest.json")
    source = evidence / "manifest.json"
    index = load_json(source)
    if index["base_sha256"] != digest or index["variant"] != "compensated":
        raise ValueError("需要本次冻结基准对应的补偿光流")
    # 采用本次 2A 的聚类尺度作为球半径，不复用聚类的连通扩张判决。
    radius = 0.20
    output.mkdir(parents=True, exist_ok=False)
    results = {"neighbors": {}, "matched": {}, "supported": {}}
    for key in results:
        (output / key).mkdir()
    for name in NAMES:
        rec, path = load_sequence(base, name)
        minimum = rec["effective"]["cluster_min_seeds"]
        with np.load(path, allow_pickle=False) as data:
            visible, lidar, xyz = data["visible"], data["lidar"], data["visible_xyz_odom"]
        path = checked_file(evidence / f"{name}.npz", index["sequences"][name]["masks_sha256"])
        with np.load(path, allow_pickle=False) as data:
            checked, motion = data["checked"], data["motion"]
        near = np.zeros_like(visible)
        for _, raw, probes in frame_slices(rec["frames"]):
            keep = visible[raw]
            near[raw][keep] = local_support(xyz[probes], lidar[raw][keep], radius, minimum)
        for key, domain, votes in (
            ("neighbors", visible, near),
            ("matched", checked, near & checked),
            ("supported", checked, near & motion),
        ):
            file = output / key / f"{name}.npz"
            np.savez_compressed(file, checked=domain, motion=votes)
            results[key][name] = dict(masks_sha256=sha256_file(file), minimum=minimum)
    for key, rows in results.items():
        atomic_write_json(output / key / "manifest.json", dict(
            variant=key, base_sha256=digest, input_sha256=sha256_file(source), radius_m=radius,
            sequences=rows,
        ), indent=2, allow_nan=False)
