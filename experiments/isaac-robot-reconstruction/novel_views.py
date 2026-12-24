"""从评分通道构造抬高和转向的新视角。单独起 Isaac 进程，不包含机器人、激光及重建网格。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys

import numpy as np
from PIL import Image

from embodied_navigation.common.runtime_io import load_json, atomic_write_json, sha256_file
from capture_rig import attach_camera, stage_scene
from native_replay import read_frame
from view_plan import OFFICE


def lifted(poses, reverse=False):
    """沿真实经过的位置架设另一台相机，保持水平位置不变，升高并交替左右看。"""
    for j, (key, pose) in enumerate(poses.items()):
        camera = np.array(pose)
        forward = camera[:3, 2]
        yaw = np.arctan2(forward[1], forward[0]) + np.deg2rad(27*np.sin(j*.59))
        if reverse:
            yaw += np.pi
        pitch = np.deg2rad(12+9*np.cos(j*.41))
        camera[2, 3] += .62+.26*np.sin(j*.34)
        camera[:3, 0] = [np.sin(yaw), -np.cos(yaw), 0.]
        camera[:3, 2] = [np.cos(yaw)*np.cos(pitch), np.sin(yaw)*np.cos(pitch), -np.sin(pitch)]
        camera[:3, 1] = np.cross(camera[:3, 2], camera[:3, 0])
        yield key, camera


def checks(evaluation, poses, body_to_camera, camera):
    """独立核对标称消息时刻、坐标帧对应位姿、相邻渲染位姿插值三种解释。"""
    from shutter import exposure_pose
    with np.load(evaluation/"truth.npz") as archive:
        base = archive["body"] @ body_to_camera
    yield "static", poses.items()
    yield "nominal", ((k, base[int(k)]) for k in poses)
    yield "blend", ((k, exposure_pose(camera, int(k))) for k in poses)


def collect(app, data, evaluation, office, check_stream, reverse):
    """在评分场景采集抬高或转向后的独立参考视角。"""
    import carb
    import omni.timeline
    from pxr import Gf

    stage, digest = stage_scene(app, data, dict(office=office, arrangement=[]))
    training = load_json(evaluation/"held"/"training.json")
    poses = load_json(evaluation/"held"/"withheld.json")
    if reverse:
        training["calibration"] = [960, 720, 604.]
    with np.load(evaluation/"truth.npz") as archive:
        undo = np.linalg.inv(archive["anchor"])
        camera = archive["camera"]
    carb.settings.get_settings().set("/rtx/post/aa/op", 2)
    optical, product, signals = attach_camera(stage, training["calibration"],
                                              ("rgb", "distance_to_image_plane", "CameraParams"))
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    groups = [("repeat", list(poses.items())[::5]), ("raised", lifted(poses))]
    if reverse:
        groups = [("reverse", lifted(poses, reverse=True))]
    if check_stream:
        with np.load(check_stream) as monitor:
            groups = checks(evaluation, poses, np.linalg.inv(monitor["T_cb"]), camera)
    for group, selected in groups:
        dest = evaluation/group
        (dest/"rgb").mkdir(parents=True)
        (dest/"depth").mkdir()
        rows, cameras = [], {}
        for key, pose in selected:
            world = undo @ pose
            matrix = Gf.Matrix4d(*((world @ np.diag([1., -1., -1., 1.])).T.ravel()))
            color, depth, row = read_frame(app, optical, signals, key, matrix, 14 if rows else 80)
            Image.fromarray(color).save(dest/"rgb"/(key+".png"), compress_level=2)
            Image.fromarray(depth).save(dest/"depth"/(key+".png"), compress_level=2)
            cameras[key] = np.asarray(pose).tolist()
            rows.append(row)
            if len(rows) % 12 == 0:
                print(group, key, row["pixels"], row["mean"], flush=True)
        atomic_write_json(dest/"config.json", dict(laser_poses=None, instances=False))
        atomic_write_json(dest/"training.json", {**training, "keys": []})
        atomic_write_json(dest/"withheld.json", cameras)
        atomic_write_json(dest/"receipt.json", dict(frames=rows, office=digest,
                          source=sha256_file(evaluation/"held"/"withheld.json")), indent=2)
    timeline.stop()
    for annotator in signals.values():
        annotator.detach(product)
    if sha256_file(data / office) != digest:
        raise RuntimeError("采样后源场景变化")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data", type=Path)
    parser.add_argument("evaluation", type=Path)
    parser.add_argument("--office", default=OFFICE)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check-stream", type=Path)
    mode.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    from office_capture import start
    app = start()
    try:
        collect(app, **vars(args))
    finally:
        app.close()
