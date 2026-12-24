"""读回实际交付的纹理网格，在另一趟机器人独立留出视角上评估。"""

import argparse
from pathlib import Path

import cv2
import numpy as np
import trimesh

from appearance_eval import Render, quality
from assessment import HeldOut
from cross_score import common_pose
from embodied_navigation.common.geometry.rigid import inverse_transform
from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file


def readback(root, rig):
    """由导出的面顺序校验米制顶点、图集和 UV，再使用实际 GLB 中的颜色。"""
    export = root/"delivery"
    meta = load_json(export/"scene.json")
    scene = trimesh.load(export/"scene.glb", force="scene", process=False)
    node, = scene.graph.nodes_geometry
    matrix, name = scene.graph[node]
    part = scene.geometry[name]
    points = trimesh.transform_points(part.vertices, matrix)
    coordinates = points @ np.asarray(meta["glb_from_usd"]) + np.asarray(meta["origin"])
    renderer = Render(root, "baked", rig)
    source = renderer.bvh.mesh
    # 导出时每个三角面独立拆点，读取时不能按位置合并相邻面的不同纹理坐标。
    np.testing.assert_allclose(coordinates[part.faces], source.vertices[source.faces], rtol=0., atol=5.e-6)
    uv = part.visual.uv[part.faces].copy()
    uv[:, :, 1] = 1.-uv[:, :, 1]
    np.testing.assert_allclose(uv, np.load(root/"filtered"/"uv.npy"), rtol=0., atol=1.e-7)
    atlas = np.asarray(part.visual.material.baseColorTexture.convert("RGB"))
    np.testing.assert_array_equal(atlas, cv2.imread(str(export/"atlas.png"))[:, :, ::-1])
    renderer.uv = uv.astype(np.float32)
    renderer.atlas = atlas
    return renderer


def score(query, model, stage):
    """读回交付网格，在另一趟独立视角评分几何和纹理。"""
    if query.resolve() == model.resolve():
        raise ValueError("外观对照需要独立行走")
    root = model/"appearance"/stage
    held = HeldOut(query/"scoring"/"synchronized", 1)
    renderer = readback(root, held.rig)
    matrix = inverse_transform(common_pose(query, model))
    cameras = {k: matrix @ np.asarray(t) for k, t in held.poses.items()}
    result = quality(held, renderer, None, cameras=cameras)
    result.update(query=query.name, model=model.name, stage=stage, transform=matrix.tolist(),
                  faces=renderer.bvh.mesh.num_faces, reference=sha256_file(held.root/"withheld.json"),
                  glb=sha256_file(root/"delivery"/"scene.glb"))
    atomic_write_json(root/"delivery"/(query.name+".json"), result, indent=2)
    print(model.name, stage, result["groups"]["all"], flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("query", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("stage", choices=("post", "anchor", "final"))
    cv2.setNumThreads(2)
    score(**vars(cli.parse_args()))
