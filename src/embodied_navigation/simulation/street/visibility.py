"""私有评测器将引擎位姿与原始深度相交，只标注确有深度证据的首帧。"""

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.geometry import PinholeCamera
from embodied_navigation.localization_mapping.semantic_mapping.four_d_tracking.kinematics import (
    evaluate_free_ray_visibility,
)
from .recording import sensor_frames


def engine_rotation(pose):
    """按 CARLA 原生左手欧拉角约定，把局部前右上列向量转到场地系。"""
    return Rotation.from_euler("xyz", np.asarray(pose[3:]) * [-1, -1, 1], degrees=True).as_matrix()


def _world_hits(depth, camera, rig, u, v):
    d = depth[v, u]
    ok = np.isfinite(d) & (d > 0) & (d < 999.9)
    optical = camera.backproject(u[ok], v[ok], d[ok])
    local = optical[:, [2, 0, 1]] * [1, 1, -1]
    return local @ engine_rotation(rig).T + rig[:3]


def case_support(depth, camera, rig, case_origin, stamp):
    """只对静态行李箱下半部取样，近处遮挡不计为空。视距上限与原有射线可见性口径一致。"""
    center = np.asarray(case_origin, float) - [0, 0, 0.78]
    if np.linalg.norm(center - rig[:3]) > 15:
        return None
    local = (center - rig[:3]) @ engine_rotation(rig)
    if local[0] <= 0:
        return None
    optical = local[[1, 2, 0]] * [1, -1, 1]
    x, y = np.meshgrid(np.linspace(-0.09, 0.09, 9), np.linspace(-0.16, 0.16, 9))
    sample = np.column_stack((x.ravel(), y.ravel(), np.zeros(x.size))) + optical
    pixels = np.unique(np.rint(camera.project(sample)).astype(int), axis=0)
    u, v = pixels.T
    ok = (u >= 0) & (u < depth.shape[1]) & (v >= 0) & (v < depth.shape[0])
    if not np.any(ok):
        return None
    hits = _world_hits(depth, camera, rig, u[ok], v[ok])
    if len(hits) < 25:
        return None
    evidence = evaluate_free_ray_visibility(
        instance_id="case", observation_id=str(stamp), observation_time_ns=stamp,
        system_learned_ns=stamp, pose_revision=0, box_center_world=center,
        box_extent_xyz=[0.68, 0.68, 0.82], ray_origins_world=rig[None, :3], ray_hits_world=hits)
    return dict(rays=evidence.total_rays_cast, hits=evidence.hitting_rays, clear=evidence.clearing_rays,
                occluded=evidence.occluded_before_box_rays, outcome=evidence.outcome)


def _vehicle_change(reference, depth, camera, rig, car, half):
    """仅在起步时固定观察位检测车身区域的实测深度变化，排除场景中其他运动。"""
    v, u = np.nonzero(np.abs(depth[::4, ::4] - reference[::4, ::4]) > 0.10)
    pts = _world_hits(depth, camera, rig, u*4, v*4)
    xyz = (pts - car[:3]) @ engine_rotation(car)
    return int(np.sum((np.abs(xyz[:, 0]) <= half[0]) & (np.abs(xyz[:, 1]) <= half[1]) &
                      (xyz[:, 2] > 0.2) & (xyz[:, 2] < 2 * half[2])))


def _mark(row, i, tracks, method):
    stamp = int(tracks["stamp_ns"][i])
    row["first_visible_s"] = (stamp - int(tracks["stamp_ns"][0])) / 1e9
    row["visible_evidence_ref"] = f"bag/#/street/depth@{stamp}"
    row["visibility"] = method


def review_visibility(bag, tracks, rows, bindings):
    """逐帧扫描同一集。保留行李时也测原位置，检查误报。接触与天气不从外观猜测。"""
    departure = next((r for r in rows if r["kind"] == "vehicle_pullout"), None)
    absence = next((r for r in rows if r["kind"] == "remove_out_of_view"), None)
    for item in (departure, absence):
        if item:
            item["visibility"] = "no_depth_evidence"
    case = tracks["suitcase"][0, :3]
    initial = tracks["rig"][0]
    checks = {"case": [], "vehicle": []}
    count = 0
    for i, (stamp, group) in enumerate(sensor_frames(bag)):
        if i >= len(tracks["stamp_ns"]) or stamp != tracks["stamp_ns"][i]:
            raise ValueError("原始传感器和私有轨迹时钟不相符")
        count += 1
        rig = tracks["rig"][i]
        measure_car = (departure and i >= departure["frame_index"] and departure["first_visible_s"] is None
                       and np.allclose(initial, rig, atol=1e-4, rtol=0))
        if i > 0 and not measure_car and np.linalg.norm(case - rig[:3]) > 16:
            continue
        image = group["/street/depth"]
        if image.encoding != "32FC1" or image.is_bigendian or image.step != 4 * image.width:
            raise ValueError("期望紧排小端米制深度")
        depth = np.frombuffer(image.data, "<f4").reshape(image.height, image.width)
        k = group["/street/camera_info"].k
        camera = PinholeCamera(k[0], k[4], k[2], k[5])
        if i == 0:
            reference = depth.copy()
        if measure_car:
            support = _vehicle_change(reference, depth, camera, rig, tracks["vehicles"][i, 0],
                                      bindings["cars"][0]["half_size"])
            checks["vehicle"].append(dict(index=i, changed_samples=support))
            if support >= 32:
                _mark(departure, i, tracks, "depth_change")
        evidence = case_support(depth, camera, rig, case, stamp)
        if evidence:
            checks["case"].append(dict(index=i, **evidence))
            if (absence and i >= absence["frame_index"] and absence["first_visible_s"] is None
                    and evidence["clear"] >= 25 and evidence["outcome"] == "observed_empty_at_old_pose"):
                _mark(absence, i, tracks, "clearing_rays")
    if count != len(tracks["stamp_ns"]):
        raise ValueError("传感器包过早结束")
    checks["frames_checked"] = count
    return checks
