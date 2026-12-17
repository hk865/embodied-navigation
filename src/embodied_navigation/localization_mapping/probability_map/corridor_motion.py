"""按历史短窗核验走廊相机前向速度，独立留出的影像仅用于离线评分。"""

import numpy as np

from embodied_navigation.common.runtime_io import sha256_file
from .trajectory_score import STAGES, _load, _verified, poses


def held_motion(folder):
    """核验原始时刻没有与回放影像重复，运动估计只能取留出对的子集。"""
    image = np.load(folder / "input_image_ns.npy")
    with np.load(folder / "heldraw.npz") as raw:
        pairs = raw["pairs"]
    if np.intersect1d(image, pairs).size:
        raise ValueError("overlapping holdout images")
    with np.load(folder / "heldmotion.npz") as motion:
        held = {k: motion[k] for k in ("t", "pnp_good", "pnp_speed", "gyro_good", "speed")}
    if not set(map(tuple, held["t"])).issubset(map(tuple, pairs * 1e-9)):
        raise ValueError("mismatched holdout timestamps")
    return held


def forward(trace, calib, held):
    """沿用 livo-weak-motion 的前向定义，以每条发布流首点为时间零点。"""
    rci = np.reshape(calib["Rcl"], (3, 3)) @ np.reshape(calib["extrinsic_R"], (3, 3)).T
    pci = np.asarray(calib["Pcl"]) - rci @ calib["extrinsic_T"]
    ric = np.linalg.inv(rci)
    pic = -ric @ pci
    t0 = trace[0, 0]
    start = held["t"][:, 0] - t0
    mask = (start >= 50.) & (start < 117.) & held["pnp_good"]
    pairs = held["t"][mask]
    timeline = np.r_[pairs.ravel(), t0+50., t0+117.]
    ok, p, r = poses(trace, timeline, True)
    if not ok.all() or not len(pairs):
        raise ValueError("incomplete held-out trajectory")
    center, axes = p + r @ pic, (r @ ric)[:, :, 2]
    advance = np.sum(axes[::2] * (center[1::2] - center[::2]), axis=1)
    velocity = advance[:-1] / (pairs[:, 1]-pairs[:, 0])
    ref = held["pnp_speed"][mask]
    reverse = (velocity < -.15) & (ref > .4)
    both = reverse & held["gyro_good"][mask] & (held["speed"][mask] > .4)
    median, p95 = np.percentile(abs(velocity-ref), [50, 95])
    return dict(zero_s=float(t0), valid=len(ref), pnp_forward=int((ref > .4).sum()),
                reverse=int(reverse.sum()), both=int(both.sum()), front_m=float(advance[-1]),
                mae_median=float(median), mae_p95=float(p95),
                conflict_indices=np.flatnonzero(mask)[reverse].tolist())


def compare(folder, groups):
    """每臂核验冻结输入和首发时间，杜绝不完整或不同窗的静默比较。"""
    held = held_motion(folder)
    expected = np.load(folder / "input_image_ns.npy") * 1e-9
    checked = None
    result = {}
    for arm, path in groups.items():
        common, _ = _verified(path)
        stamps = np.genfromtxt(path / "windows.csv", delimiter=",", names=True)
        image = stamps["stamp"][stamps["stage"] == 1]
        if len(image) > len(expected) or not np.allclose(image, expected[:len(image)], rtol=0, atol=1e-6):
            raise ValueError("input camera stream differs from holdout split")
        row = {k: forward(_load(path / (k+".tum")), common[0]["extrin_calib"], held) for k in STAGES}
        identity = common, tuple(row[k]["zero_s"] for k in STAGES)
        if checked is not None and checked != identity:
            raise ValueError("unpaired inputs")
        checked = identity
        result[arm] = row
    sources = {f: sha256_file(folder/f) for f in ("heldmotion.npz", "heldraw.npz", "input_image_ns.npy")}
    return dict(sources=sources, interval_s=[50, 117], groups=result)
