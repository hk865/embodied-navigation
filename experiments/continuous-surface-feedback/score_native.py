"""独立检验原生状态的等价性、实际量测替换和同戳位姿误差，不把世界系输出修正当成滤波改进。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json
from native_receipt import decode, validate, verify_pair
from pose_eval import trajectory
from score_feedback import position_mm, reference
from visits import VISITS


def compare(source, folder, visit, arms, control_folder=None):
    """核对原生状态等价性、实际量测替换及同戳误差。"""
    results = {}
    ref = reference(source, visit)
    with np.load(source/VISITS[visit]/"sensors"/"post_vio_odometry.npz") as logged:
        stamp, recorded = logged["stamp_ns"], logged["poses"]
    control, baseline = validate((control_folder or folder)/visit/"original")
    common, where, at = np.intersect1d(stamp, baseline[:, 0].astype(np.int64), return_indices=True)
    if not len(common) or not np.all(np.diff(where) == 1):
        raise ValueError("参考与估计的连续公共时间不足")
    initial = decode(baseline[at])
    fixed = ref[where]
    before = position_mm(initial, fixed)
    results["recorded"] = trajectory(recorded[where], fixed)
    results["timing"] = dict(count=len(common), reference=len(stamp), returned=len(baseline),
                             first=int(common[0]), last=int(common[-1]),
                             replay_difference_mm=float(np.max(position_mm(initial, recorded[where]))))
    for arm in arms:
        info, raw = validate(folder/visit/arm)
        verify_pair(info, control)
        np.testing.assert_array_equal(raw[:, :2], baseline[:, :2])
        if arm == "local":
            np.testing.assert_array_equal(raw[:, 9:], baseline[:, 9:])
        delta = raw[:, 9:]-baseline[:, 9:]
        pose = decode(raw[at])
        err = position_mm(pose, fixed)
        summary = trajectory(pose, fixed)
        summary.update(frames=len(err), selection=info.get("guard"), variant=info["arm"], prior=info["prior"],
                       peak_mm=float(err.max()), worse_5mm=int((err > before+5.).sum()),
                       improved_5mm=int((err < before-5.).sum()), max_state_abs=np.max(abs(delta), axis=0).tolist(),
                       velocity_delta=float(np.max(np.linalg.norm(delta[:, 7:10], axis=1))),
                       covariance_delta=float(np.max(abs(delta[:, 16:]))),
                       iterations=int(raw[:, 3].sum()), rows=int(raw[:, 4].sum()), replaced=int(raw[:, 5].sum()),
                       admitted=int(raw[:, 6].sum()), removed=int(raw[:, 7].sum()),
                       removed_frames=int((raw[:, 7] > 0).sum()), p95_ms=info["p95_ms"],
                       over_period=int(np.sum(raw[:, 2] > 100.)))
        results[arm] = summary
        print(visit, arm, len(common), *(round(float(x), 4) for x in (summary["anchor_rmse_mm"],
              summary["anchor_deg"], summary["per_step"]["mm"], summary["per_10"]["mm"],
              err.max(), summary["worse_5mm"], summary["replaced"], summary["removed"])), flush=True)
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "folder", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--control", type=Path)
    parser.add_argument("--visits", nargs="+", default=["B", "C", "D"])
    parser.add_argument("--arms", nargs="+", default=["original", "local", "map", "vision", "both"])
    cli = parser.parse_args()
    scores = {v: compare(cli.source, cli.folder, v, cli.arms, cli.control) for v in cli.visits}
    atomic_write_json(cli.out, scores, indent=2)
