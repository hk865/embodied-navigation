"""对完全独立的首次行走重放评分射线。只用各趟首帧确定坐标换算，不拟合整段。"""

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from assessment import geometry
from embodied_navigation.common.geometry.rigid import inverse_transform, transform_points
from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from surface_mesh import load, save


def common_pose(query, model):
    """每趟评分系由本趟原生里程计第一帧定义。"""
    with np.load(query/"scoring"/"truth.npz") as a, np.load(model/"scoring"/"truth.npz") as b:
        return a["anchor"] @ inverse_transform(b["anchor"])


SURFACES = dict(field="field/surface.npz", compact="fit/compact.npz", smooth="fit/smooth.npz",
                rays="rays/refined.npz", refined="fit/refined.npz")


def cross_score(query, model, stages, surface="refined"):
    """用首次行走的独立射线比较不同阶段的重建表面。"""
    if query.resolve() == model.resolve():
        raise ValueError("跨趟对照需要独立采集")
    reference = query/"scoring"/"synchronized"
    output = model/"common"/query.name
    if surface != "refined":
        output = output/surface
    output.mkdir(parents=True, exist_ok=True)
    t = common_pose(query, model)
    for stage in stages:
        path = model/"models"/stage/SURFACES[surface]
        mesh = load(path)
        mesh.vertices = transform_points(t, mesh.vertices)
        # 只保留主对照的换系副本。消融用的三角网格可以由源文件和评分变换重建。
        with TemporaryDirectory(dir=output) as temp:
            target = (output if surface == "refined" else Path(temp))/(stage+".npz")
            save(target, mesh)
            result = geometry(reference, target, step=2)
        result.update(transform=t.tolist(), source=sha256_file(path), query=query.name, model=model.name)
        atomic_write_json(output/(stage+".json"), result, indent=2)
        print(model.name, stage, {k: result["groups"][k]["ok30"] for k in ("all", "laser")}, flush=True)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("query", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("--stages", nargs="+", default=["post", "anchor", "final"])
    cli.add_argument("--surface", choices=SURFACES, default="refined")
    cv2.setNumThreads(2)
    cross_score(**vars(cli.parse_args()))
