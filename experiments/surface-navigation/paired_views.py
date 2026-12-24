"""在控制系与测量图坐标系分开时，给原生可视化程序提供同一趟的真实激光位姿。"""

import argparse
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import atomic_write_json, load_json


def level_target(xy, height, transform):
    """把操作者选择的同层平面落点投进控制系。约束子坐标原点高度，避免姿态误差随距离放大。"""
    xy = np.asarray(xy)
    z = (height-transform[2, 3]-transform[2, :2] @ xy)/transform[2, 2]
    return (transform @ np.r_[xy, z, 1.])[:3]


def project_level(mission, folder, xy):
    """在测量图与控制系之间转换同层目标。"""
    raw = load_json(folder/"raw_native_observation.json")
    evidence = load_json(folder/"summary.json")
    if evidence["run"] != mission.name:
        raise ValueError("落点与运行代次不匹配")
    if raw["frame_id"] == evidence["cloud_map_frame"]:
        matrix = np.eye(4)
    else:
        link = load_json(folder/"paired"/"views.json")["alignment"]
        if link["target"] != raw["frame_id"] or link["source"] != evidence["cloud_map_frame"]:
            raise ValueError("落点的坐标变换与图像不一致")
        matrix = np.array(link["transform"])
    height = raw["pose"]["position_xyz_m"][2]
    point = level_target(xy, height, matrix)
    print(*(round(float(a), 5) for a in point))


def paired_views(mission, folder, span):
    """生成同一趟指定时段内可互相核对的测量视图。"""
    import dynanav_sop

    raw = load_json(folder/"raw_native_observation.json")
    evidence = load_json(folder/"summary.json")
    origin = mission.parent/(mission.name+"-input")
    if evidence["run"] != mission.name or evidence["ros_domain_id"] != (origin/"domain.txt").read_text().strip():
        raise ValueError("测量记录不属于本次运行")
    with (origin/"cloud"/"paired_source_stamps.jsonl").open() as stream:
        pair = next(r for line in stream if (r := json.loads(line))["source_stamp_s"] == evidence["last_source_stamp_s"])
    if (not pair["exact_integer_stamp_pair"] or pair["pose_frame"] != evidence["cloud_map_frame"]
            or pair["pose_child"] != raw["child_frame_id"]):
        raise ValueError("同阶段位姿与激光点云坐标不一致")
    sim = raw["current_sim_s"]
    rotation = Rotation.from_quat(pair["pose_xyzw"]).as_matrix()
    marker = dict(generation_id=mission.name, current_sim_s=sim,
                  pose=dict(frame=pair["pose_frame"], child_frame=pair["pose_child"],
                            position_xyz_m=pair["pose_xyz"], stamp_s=pair["source_stamp_s"],
                            yaw_rad=float(np.arctan2(rotation[1, 0], rotation[0, 0])),
                            source="lio_estimate", sim_age_s=sim-pair["source_stamp_s"]))
    view = folder/"paired"
    view.mkdir()
    atomic_write_json(view/"measurement.json", marker)
    levels, notes = dynanav_sop.plot_levels(load_json(folder/"map.json"), marker, view, mission, repo=Path.cwd())
    command = [sys.executable, str(Path(dynanav_sop.__file__).with_name("render_live_3d_views.py")),
               "--cloud", str(folder/"measured_partial_cloud.npz"), "--observation", str(view/"measurement.json"),
               "--output-dir", str(view), "--prefix", "scene", "--expected-run-id", mission.name,
               "--observation-run-id", mission.name, "--roi-span", str(span), "--z-span", "8"]
    output = subprocess.run(command, check=True, capture_output=True, text=True)
    with (mission/"capture"/"interactive"/"planner_alignment.jsonl").open() as stream:
        transform = max((r for line in stream if line.endswith("\n") and (r := json.loads(line))["stamp_ns"]
                         <= round(raw["odom_stamp_s"]*1.e9)), key=lambda r: r["stamp_ns"])
    if transform["target"] != raw["frame_id"] or transform["source"] != pair["pose_frame"]:
        raise ValueError("导航锚点和测量图坐标系不对应")
    atomic_write_json(view/"views.json", dict(views=json.loads(output.stdout), levels=levels, notes=notes,
                      alignment=transform, source=pair), indent=2)
    print("激光位姿", marker["pose"], "控制系", raw["frame_id"], "变换时间", transform["stamp_ns"])
    print(np.round(transform["transform"], 5))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mission", type=Path)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--span", type=float, default=18.)
    parser.add_argument("--level", type=float, nargs=2)
    args = parser.parse_args()
    if args.level is None:
        paired_views(args.mission, args.folder, args.span)
    else:
        project_level(args.mission, args.folder, args.level)
