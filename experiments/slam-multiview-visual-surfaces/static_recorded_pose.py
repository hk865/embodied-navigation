"""用同档案前端输出的位姿重新建面，检验外部参考与前端自洽性的影响。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.geometry.rigid import pose_transform, transform_points
from embodied_navigation.common.runtime_io import atomic_write_json
from static_appearance import GAPS
from static_archive import Archive
from static_evaluate import WINDOWS, evaluate_window, score
from static_pose_probe import evaluate as pose_probe
from static_stability import evaluate as select


def replay(source, out):
    """调用同档案的前端输出位姿重新建面并记录对照。"""
    archive = Archive(source)
    # 用原流额外保存的世界点核对变换方向。核对后仍从惯导局部点及帧头位姿重建。
    poses, max_error = [], 0.0
    for h, points, _ in archive.records:
        pose = pose_transform(h[3:6], h[6:10])
        poses.append(pose)
        if len(points):
            error = transform_points(pose, points["local"]) - points["world"]
            max_error = max(max_error, float(np.abs(error).max()))
    archive.poses = np.stack(poses)
    print("已记录前端位姿还原世界点的最大分量偏差", max_error, flush=True)
    out.mkdir(parents=True, exist_ok=False)
    for split, windows in (("train", WINDOWS), ("heldout", GAPS)):
        root = out / split
        root.mkdir()
        rows = []
        for start, cut in windows:
            data, _ = evaluate_window(archive, start, cut, root / f"start-{start}.npz")
            rows.append(data)
        atomic_write_json(root / "scores.json", dict(files=archive.hashes, pose_source="frame_header",
                                                    max_world_error_m=max_error, overall=score(rows)),
                          indent=2, allow_nan=False)
        selection = out / ("selection-" + split)
        select(root, selection)
        pose_probe(archive, root, selection, out / ("pose-" + split))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    replay(args.archive, args.output)
