"""从语义锚点查询同一支撑面上边界微弱的矩形物件。只导出可撤回的区域假设。"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np
from observations import Training
from planar_edges import (
    projected_boxes,
    rectangle,
    relief,
    reproject,
    seeds,
    sides,
    support_height,
)
from scipy.spatial import cKDTree
from surface_mesh import FirstReturn, load

from embodied_navigation.common.runtime_io import (
    atomic_write_json,
    load_json,
    sha256_file,
)


def detect(train, model, output):
    """只读取隔帧彩色图。复用项目开放词表接口，保存原始框供对照。"""
    import torch
    from PIL import Image

    from embodied_navigation.perception.vision_tool_server import GroundingDinoBackend

    network = GroundingDinoBackend(model, "cuda")
    prompts = ["mouse pad", "keyboard", "computer mouse", "computer monitor", "office desk"]
    frames, latency = {}, []
    for key in train.keys[::2]:
        image = Image.open(train.root / "rgb" / (key + ".png")).convert("RGB")
        torch.cuda.synchronize()
        start = time.perf_counter()
        frames[key] = network.segment_text(
            image, prompts, score_threshold=0.15, max_detections=80, include_masks=False
        )
        torch.cuda.synchronize()
        latency.append(1000.0 * (time.perf_counter() - start))
    atomic_write_json(
        output,
        {
            "training": sha256_file(train.root / "training.json"),
            "weights": sha256_file(model / "model.safetensors"),
            "prompts": prompts,
            "score_threshold": 0.15,
            "frames": frames,
            "latency_ms": np.percentile(latency[1:], [50, 95]).tolist(),
        },
        indent=2,
    )


def confirm(raised, support):
    """至少三条边各见三帧。第四边也要有测量，锚点附近还应有实测凸起。"""
    return bool(raised > 0.05 and (support >= 3).sum() >= 3 and support.min() >= 1)


def assign_regions(positions, regions, height):
    """在网格首交处附加区域标签。同一表面仅让可信度更高的候选认领。"""
    labels = np.zeros(len(positions), np.int32)
    active = np.flatnonzero(np.abs(positions[:, 2] - height) <= 0.012)
    xy = positions[active, :2]
    tree = cKDTree(xy)
    for i in sorted(range(len(regions)), key=lambda j: regions[j]["quality"]):
        x, y, a, b, degrees = regions[i]["rect"]
        c, s = np.cos(np.deg2rad(degrees)), np.sin(np.deg2rad(degrees))
        ids = np.asarray(tree.query_ball_point([x, y], np.hypot(a, b)), dtype=int)
        local = (xy[ids] - [x, y]) @ np.array([[c, -s], [s, c]])
        within = (np.abs(local) <= [a, b]).all(1)
        labels[active[ids[within]]] = i + 1
    return labels


def infer(train, pose_path, geometry, predictions, output):
    """将直接框拟合、固定尺寸、单幅与多幅图、独立核验保存在同一坐标系。"""
    boxes = load_json(predictions)
    if boxes["training"] != sha256_file(train.root / "training.json"):
        raise ValueError("二维检测与建模序列不一致")
    poses = dict(zip(train.keys, train.poses(pose_path)))
    mesh = load(geometry)
    height = float(support_height(mesh))
    bvh = FirstReturn(mesh)
    groups, variants, cache = {}, {}, {}

    for group, query in (("mouse", "computer mouse"), ("pad", "mouse pad")):
        tracks = seeds(boxes["frames"], train.rig, height, poses, query, 0.25)
        groups[group] = tracks
        variants[group + "_boxes"] = [
            {"track": i, "rect": [*projected_boxes(track, train.rig, poses), 0], "quality": 0.0}
            for i, track in enumerate(tracks)
        ]
        if group != "mouse":
            continue
        # 仅在鼠标附近比较矩形先验和图像证据。控制项也保留无有效图像的锚点。
        variants["mouse_constant"] = [
            {"track": i, "rect": [*t["center"][:2], 0.11, 0.11, 0], "quality": 0.0}
            for i, t in enumerate(tracks)
        ]
        variants.update(mouse_one=[], mouse_many=[], mouse_confirmed=[])
        for i, track in enumerate(tracks):
            used, images = reproject(track, train, poses, cache, bvh)
            track["used"] = used
            if not len(images):
                continue
            for name, part in (("one", images[:1]), ("many", images)):
                result = rectangle(part, track["center"])
                track[name] = result
                variants["mouse_" + name].append(
                    {"track": i, "rect": result["rect"], "quality": result["quality"]}
                )
            item = variants["mouse_many"][-1]
            votes = sides(images, track["center"], item["rect"])
            support = (votes >= 0.55).sum(0)
            raised = relief(bvh, track["center"])
            item.update(raised=raised, support=support.tolist())
            if confirm(raised, support):
                variants["mouse_confirmed"].append(item)
    atomic_write_json(
        output,
        {
            "mesh": sha256_file(geometry),
            "poses": sha256_file(pose_path),
            "detections": sha256_file(predictions),
            "height": height,
            "groups": groups,
            "variants": variants,
        },
        indent=2,
    )
    print("候选数量", {key: len(value) for key, value in variants.items()}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for cmd, names in (
        ("detect", ("capture", "model", "output")),
        ("infer", ("capture", "poses", "mesh", "boxes", "output")),
    ):
        sub = commands.add_parser(cmd)
        for name in names:
            sub.add_argument(name, type=Path)
    args = parser.parse_args()
    cv2.setNumThreads(2)
    observed = Training.open(args.capture)
    if args.command == "detect":
        detect(observed, args.model, args.output)
    else:
        infer(observed, args.poses, args.mesh, args.boxes, args.output)
