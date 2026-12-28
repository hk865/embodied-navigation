"""只在离线评分域对齐动作、变形表面和 RTX 对应深度。"""

import json

import numpy as np

from embodied_navigation.common.geometry.camera import PinholeCamera
from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from .curation import outdoor_event, validate_event


def surface_matches(points, world_to_camera, camera, depth, *, include_projection=False):
    """返回与实测深度相差不超过两厘米的像素序号和模型深度。保留重合点供多物体遮挡复核。"""
    xyz = points @ world_to_camera[:3, :3] + world_to_camera[3, :3]
    xyz *= [1, -1, -1]
    xyz = xyz[xyz[:, 2] > 0.05]
    u, v = np.rint(camera.project(xyz)).astype(int).T
    height, width = depth.shape
    ok = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v = u[ok], v[ok]
    z = xyz[ok, 2]
    match = np.abs(depth[v, u] - z) <= 0.02
    pixels = v * width + u
    if include_projection:
        return pixels, match
    return pixels[match], z[match]


def observed_surface(points, world_to_camera, camera, depth):
    """单物体观测沿用逐像素去重计数。"""
    pixels, _ = surface_matches(points, world_to_camera, camera, depth)
    return len(np.unique(pixels))


def events(stamps, cfg, tracks, counts, *, native_images=None):
    """按帧观察状态转换，不能把动作开始、抓取指令或道具暂时被挡视为真实事件。"""
    result = []

    origin = int(stamps[0]) if native_images is None else 0

    def record(kind, i, xyz, ref, last):
        human = ref == "Visitor"
        row = outdoor_event(stamps, i, ident=kind, kind=kind, xyz=xyz, origin_ns=origin,
                            anchor="hip_joint" if human else "parcel_center",
                            evidence=f"private/tracks.npz#{ref}[{i}]", moving="dynamic_agent" if human else "unknown",
                            severity="warning" if kind == "pedestrian_fall" else "info")
        row["visibility"] = "no_depth_evidence"
        seen = np.flatnonzero(np.asarray(counts[i:last]) >= 25)
        for offset in seen:
            first = i + int(offset)
            if native_images is None:
                stamp = int(stamps[first])
                evidence = f"depth/{first:05d}.npy"
            else:
                stamp = native_images[first]["source_stamp_ns"]
                evidence = f"sensors#/dynanav/depth@{stamp}"
            if stamp >= int(stamps[i]):
                row.update(visibility="surface_depth", first_visible_s=(stamp - origin) / 1e9,
                           visible_evidence_ref=evidence)
                break
        result.append(row)

    if "Visitor" in tracks:
        head = tracks["head"][:, 2] - cfg["visitor"][2]
        hips = tracks["Visitor"]
        settled = np.flatnonzero((head < 0.65) & (hips[:, 2] - cfg["visitor"][2] < 0.45))
        if settled.size and head[0] > 1.35:
            index = int(settled[0])
            raised = np.flatnonzero((np.arange(len(head)) > index) & (head > 1.35) &
                                    (hips[:, 2] - cfg["visitor"][2] > 0.78))
            end = int(raised[0]) if raised.size else len(head)
            record("pedestrian_fall", index, hips[index], "Visitor", end)
            if raised.size:
                record("pedestrian_recovery", end, hips[end], "Visitor", len(head))
    else:
        bag = tracks["Parcel"]
        lifted = np.flatnonzero(bag[:, 2] - bag[0, 2] >= 0.08)
        left = np.flatnonzero(np.linalg.norm(bag[:, :2] - bag[0, :2], axis=1) >= 0.80)
        if lifted.size:
            i = int(lifted[0])
            end = int(left[0]) if left.size else len(bag)
            record("parcel_lift", i, bag[i], "Parcel", end)
            if end > i and end < len(bag):
                record("parcel_departure", end, bag[end], "Parcel", len(bag))
    return result


def score_storefront(folder, spec, frames, tracks, surfaces, transform, stamps, record):
    from jsonschema import Draft202012Validator

    h, w = frames[0].shape
    f = spec["focal_mm"] * w / 36
    camera = PinholeCamera(f, f, (w - 1) / 2, (h - 1) / 2)
    counts = []
    for i, depth in enumerate(frames):
        points = surfaces[i]
        if "Visitor" in tracks:
            points = points[np.linalg.norm(points - tracks["head"][i], axis=1) <= 0.26]
        counts.append(observed_surface(points, transform, camera, depth))
    result = events(stamps, spec, tracks, counts)
    np.savez_compressed(folder / "private/tracks.npz", **tracks, stamp_ns=stamps, matching_pixels=counts)
    validator = Draft202012Validator(load_json(folder / "config/curation.schema.json"))
    for item in result:
        validate_event(item, validator)
    with (folder / "private/events.jsonl").open("x", encoding="utf-8") as out:
        for item in result:
            out.write(json.dumps(item, ensure_ascii=False, allow_nan=False) + "\n")
    record["observed_events"] = len(result)
    record["visible_events"] = sum(event["first_visible_s"] is not None for event in result)
    record["calibration"] = dict(fx=f, fy=f, cx=camera.cx, cy=camera.cy,
                                 world_to_usd_camera_row_matrix=transform.tolist())
    atomic_write_json(folder / "private/depth_matches.json", counts)
