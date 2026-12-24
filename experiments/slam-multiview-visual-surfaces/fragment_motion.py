"""同一预测框的两个运动假设。当前帧仅用几何预测提问，用主体关联复核归属。"""

from __future__ import annotations

import argparse
from collections import deque
from pathlib import Path

import cv2
import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.common.geometry import PinholeCamera
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.localization_mapping.midterm_map.visual_motion import FlowConfig, centered_patches
from embodied_navigation.localization_mapping.midterm_map.visual_projection import nearest_depth, project_inside
from baseline import NAMES, checked_file, frame_slices, load_sequence, read_gray

CFG = FlowConfig()


def _texture(view, xyz, cam):
    """仅允许有首回波深度支撑的可见投影，低纹理保持未知。"""
    uv, depth, valid = project_inside(xyz, cam, view["pose"], view["image"].shape, 4)
    ids = np.flatnonzero(valid)
    u, v = np.rint(uv[ids]).astype(int).T
    keep = np.abs(view["depth"][v, u] - depth[ids]) <= CFG.depth_tolerance_m
    ids = ids[keep]
    features = np.full((len(xyz), 49), np.nan, np.float32)
    if len(ids):
        patches = centered_patches(view["image"], uv[ids].astype(np.float32))
        norms = np.linalg.norm(patches, axis=1, keepdims=True)
        features[ids] = patches / np.where(norms > 0, norms, np.nan)
    return uv, features


def _correlation(a, b):
    return np.einsum("ij,ij->i", a, b)


def query_motion(now, history, xyz, offsets_ns, velocity, track_id, cam):
    """比较固定空间点、恒速回推与按束时校正的恒速回推。各点使用真实曝光间隔。"""
    velocity = np.asarray(velocity)
    corrected = xyz - velocity * (offsets_ns[:, None] * 1e-9)
    _, current = _texture(now, xyz, cam)
    _, shifted = _texture(now, corrected, cam)
    masks = [np.ones(len(xyz), bool) for _ in range(5)]
    available, uncorrected, timed_available, timed, attached = masks
    for gap in (CFG.short_gap_s, CFG.long_gap_s):
        refs = [(abs(dt - gap), dt, ref) for ref in history
                if abs((dt := (now["stamp"] - ref["stamp"]) * 1e-9) - gap) <= CFG.gap_tolerance_s]
        if not refs:
            return [np.zeros(len(xyz), bool) for _ in masks]
        _, dt, ref = min(refs, key=lambda item: item[0])
        # 仅使用当时可见、已由该实例的常规主体确认的激光点，不累积附属点。
        subject = ref["subjects"].get(track_id)
        if subject is None:
            attached[:] = False
        else:
            attached &= subject.query(xyz - velocity * dt)[0] <= 0.20
        uv, unchanged = _texture(ref, xyz, cam)
        stationary = _correlation(current, unchanged)
        for query, feature, valid, motion in (
            (xyz, current, available, uncorrected), (corrected, shifted, timed_available, timed),
        ):
            projected, old = _texture(ref, query - velocity * dt, cam)
            moving = _correlation(feature, old)
            valid &= np.isfinite(stationary) & np.isfinite(moving)
            motion &= (moving >= CFG.min_zncc) & (moving > stationary)
            motion &= np.linalg.norm(projected - uv, axis=1) >= CFG.min_speed_px_s * dt
    return masks


def _sequence(name, source, reference, prediction, output, sequence, candidate):
    rec, file = load_sequence(reference / "paired", name)
    cam = PinholeCamera(**rec["camera"])
    with np.load(file, allow_pickle=False) as f:
        visible, coords = f["visible"], f["visible_xyz_odom"]
    path = checked_file(reference / "candidates" / f"{name}.npz", candidate["masks_sha256"])
    with np.load(path, allow_pickle=False) as f:
        primary = np.where(f["early"], f["point_track_ids"], -1)
    with np.load(checked_file(prediction / f"{name}.npz", sequence["masks_sha256"])) as f:
        rows = dict(f)
    idx = rows["index"]
    history = deque(maxlen=4)
    keys = ("box", "both_views", "motion", "timed_views", "timed", "history", "history_timed",
            "protected_history", "timed_new", "history_new")
    result = {key: np.zeros(len(idx), bool) for key in keys}
    for (meta, raw, vis), frame in zip(frame_slices(rec["frames"]), sequence["frames"], strict=True):
        if (meta["frame_id"], meta["image_ns"]) != (frame["frame"], frame["stamp_ns"]):
            raise ValueError("激光候选和图像时序不一致")
        path = checked_file(source / "input" / name / meta["image_path"], meta["image_sha256"])
        gray = read_gray(path, tuple(rec["shape"]))
        pose = np.asarray(meta["T_cam_odom"])
        xyz = coords[vis]
        z = nearest_depth(xyz, cam, pose, gray.shape).astype(np.float32)
        w = 2 * CFG.depth_radius_px + 1
        now = dict(pose=pose, image=gray, stamp=meta["image_ns"],
                   depth=cv2.erode(z, np.ones((w, w), np.uint8)), subjects={})
        lo, hi = np.searchsorted(idx, (raw.start, raw.stop))
        points = rows["xyz"][lo:hi]
        boxes = []
        for pred in frame["predictions"]:
            box = np.abs(points - pred["center"]) <= 0.5 * np.asarray(pred["extent"]) + 0.20
            boxes.append(box.all(axis=1))
        for pred, box in zip(frame["predictions"], boxes):
            ids = lo + np.flatnonzero(box & (np.sum(boxes, axis=0) == 1))
            if not len(ids):
                continue
            tid = pred["track_id"]
            v, move, tv, timed, history_hit = query_motion(
                now, history, rows["xyz"][ids], rows["offset_ns"][ids], pred["velocity"], tid, cam,
            )
            if tid not in frame["primary_ids"]:
                continue
            protected = rows["locked"][ids] | rows["support"][ids]
            outside = ~rows["broad"][ids]
            result["box"][ids] = True
            for key, mask in dict(
                both_views=v, motion=move & v, timed_views=tv, timed=timed & tv, history=history_hit,
                history_timed=history_hit & timed & tv, protected_history=history_hit & ~protected,
                timed_new=timed & tv & outside, history_new=history_hit & outside,
            ).items():
                result[key][ids] = mask
        # 本帧主体只对后续帧开放。
        tracks = primary[raw][visible[raw]]
        for tid in np.unique(tracks[tracks > 0]):
            now["subjects"][int(tid)] = cKDTree(xyz[tracks == tid])
        history.append(now)
    out = output / f"{name}.npz"
    np.savez_compressed(out, index=idx, **result)
    print(name, len(idx), int(result["box"].sum()), flush=True)
    return sha256_file(out)


def predict(source, reference, prediction, output):
    """对同一预测区域比较运动假设，并以主体匹配复核碎片归属。"""
    output.mkdir(parents=True, exist_ok=False)
    cv2.setNumThreads(2)
    manifest = load_json(prediction / "manifest.json")
    cand = checked_file(reference / "candidates/manifest.json", manifest["candidates"])
    checked_file(reference / "paired/manifest.json", manifest["paired"])
    candidates = load_json(cand)["sequences"]
    hashes = {k: _sequence(k, source, reference, prediction, output, manifest["sequences"][k], candidates[k])
              for k in NAMES}
    atomic_write_json(output / "manifest.json", dict(
        prediction=sha256_file(prediction / "manifest.json"), sequences=hashes, config=vars(CFG),
    ), indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("source", "reference", "prediction", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    predict(**vars(parser.parse_args()))
