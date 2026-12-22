"""评分侧分解轨迹形变与参考系偏移。刚体配准只能用于诊断，不参与建图、定位或对外交付。"""

import argparse
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.localization_mapping.backend.trajectory_metrics import align_umeyama_se3
from assessment import geometry
from observations import Training
from pose_eval import trajectory
from shutter import exposure_pose
from surface_mesh import load, save


def diagnose(survey, evaluation, models, output, arms):
    """只用各臂的建模帧求单个六自由度变换，再在相同保留机位评分，无尺度调整。"""
    output.mkdir(parents=True)
    with np.load(evaluation/"truth.npz") as truth, np.load(survey/"stream.npz") as stream:
        render = truth["camera"]
        header = truth["body"] @ np.linalg.inv(stream["T_cb"])
        complete = np.concatenate([truth["history"], render])
        prefix = len(truth["history"])
    summary = {}
    for item in arms:
        name, subset, stage = item.split(":")
        source = survey/subset
        train = Training.open(source)
        ix = np.array(list(map(int, train.keys)))
        observations = train.poses(source/(stage+".json"))
        target = (render if (source/"path.npz").is_file() else header)[ix]
        metrics = trajectory(observations, target)
        if (source/"photo.json").is_file() and stage == "planes":
            photos = np.stack([exposure_pose(complete, i+prefix) for i in ix])
            metrics["exposure"] = trajectory(train.poses(source/"photo.json"), photos)
        r, t = align_umeyama_se3(observations[:, :3, 3], target[:, :3, 3])
        mesh_path = models/name/"fit/refined.npz"
        mesh = load(mesh_path)
        mesh.vertices[:] = mesh.vertices @ r.T + t
        moved = output/(name+".npz")
        save(moved, mesh)
        results = geometry(evaluation/"synchronized", moved, 2)
        metrics["diagnostic_only"] = dict(source=sha256_file(mesh_path), rotation=r.tolist(), offset=t.tolist(),
                                           degrees=float(np.degrees(Rotation.from_matrix(r).magnitude())),
                                           all=results["groups"]["all"])
        summary[name] = metrics
        print(name, round(metrics["anchor_rmse_mm"], 3), round(metrics["aligned_rmse_mm"], 3),
              round(metrics["anchor_deg"], 4), round(metrics["diagnostic_only"]["degrees"], 4),
              round(results["groups"]["all"]["ok10"]*100., 3), flush=True)
    atomic_write_json(output/"summary.json", summary, indent=2)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for field in ("survey", "evaluation", "models", "output"):
        cli.add_argument(field, type=Path)
    cli.add_argument("arms", nargs="+", help="模型名:观测目录名:位姿名")
    diagnose(**vars(cli.parse_args()))
