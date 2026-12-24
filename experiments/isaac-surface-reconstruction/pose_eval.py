"""轨迹评估只在估计完成后读取参考位姿，分开首帧定标、全程刚体对齐和相对误差。"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.backend.trajectory_metrics import (
    align_umeyama_se3, position_errors, relative_pose_errors,
)
from observations import Training


def trajectory(estimate, truth):
    """分开评估首帧对齐、整轨刚体对齐和相对运动误差。"""
    xyz, ref = estimate[:, :3, 3], truth[:, :3, 3]
    er, gr = estimate[:, :3, :3], truth[:, :3, :3]
    rotation, offset = align_umeyama_se3(xyz, ref)
    anchor = position_errors(xyz, ref)[0]
    aligned = position_errors(xyz @ rotation.T + offset, ref)[0]
    angular = np.degrees(Rotation.from_matrix(er.transpose(0, 2, 1) @ gr).magnitude())

    def rms(a):
        return float(np.sqrt(np.mean(a*a)))

    def relative(start, end):
        r, t = relative_pose_errors(er, xyz, gr, ref, start, end)
        return dict(mm=rms(np.linalg.norm(t, axis=1))*1000.,
                    deg=rms(np.degrees(Rotation.from_matrix(r).magnitude())))

    return dict(length_m=float(np.linalg.norm(np.diff(ref, axis=0), axis=1).sum()),
                anchor_rmse_mm=rms(anchor)*1000, aligned_rmse_mm=rms(aligned)*1000, anchor_deg=rms(angular),
                end_to_end=relative([0], [-1]), per_step=relative(slice(None, -1), slice(1, None)),
                per_10=relative(slice(None, -10), slice(10, None)),
                anchor_p95_mm=float(np.percentile(anchor, 95)*1000))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("capture", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("estimates", type=Path, nargs="+")
    args = parser.parse_args()
    training = Training.open(args.capture)
    truth = training.poses(args.capture / "fixed.json")
    result = {}
    for estimate in args.estimates:
        summary = trajectory(training.poses(estimate), truth)
        print(estimate.stem, round(summary["anchor_rmse_mm"], 3), round(summary["aligned_rmse_mm"], 3),
              round(summary["end_to_end"]["mm"], 3), round(summary["anchor_deg"], 4))
        result[estimate.stem] = summary
    atomic_write_json(args.out, result, indent=2)
