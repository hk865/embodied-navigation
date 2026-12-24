"""导出毫米噪声下可重复观测的切平面与失准纹理的局部范围。原始统计仍留在冻结图中。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from frozen_layers import load_masks, visual_exclusion
from surface_mesh import load
from visits import MAPS


def export(run, name, out, geometry="laser", noise="measured"):
    """将冻结图中的切平面、噪声和纹理支持范围导出给原生对照。"""
    folder = run/"models"/name
    meta, masks, _ = load_masks(folder, refocus=True, spacing=True, boundary=True)
    g = dict(np.load(folder/"support.npz"))
    mesh = load(folder/"physical.npz")
    select = g["use"] & masks["first"]
    values, basis = np.linalg.eigh(g["scatter"][select])
    tangent = basis[:, :, 1:]
    # 只在已观测切平面的支撑椭圆内替换目标，防止将窄边外推到平行的另一面。
    ellipse = (tangent/np.maximum(values[:, None, 1:], .018**2)) @ tangent.transpose(0, 2, 1)
    radius = np.minimum(.24, g["radius"][select]+.015)
    variance = g["offset_sigma"][select]**2 + g["spread"][select]**2
    # 消融保持面片集合、切向支持、查询半径不变。只改目标平面或法向残差的方差。
    if noise == "uniform":
        variance = np.full_like(variance, .01**2)
    center, normal = ("point", "normal") if geometry == "mesh" else ("center", "axis")
    rows = np.c_[g[center][select], g[normal][select], radius, variance, ellipse.reshape(-1, 9)]
    reject = visual_exclusion(masks, g["tile"], slice(None))
    centers = mesh.vertices[mesh.faces[reject]].mean(1)
    out.parent.mkdir(exist_ok=True, parents=True)
    with out.open("x") as f:
        f.write(f"{len(rows)} {len(centers)}\n")
        np.savetxt(f, rows, "%.12g")
        np.savetxt(f, centers, "%.9g")
    report = dict(map=name, geometry=geometry, noise=noise, layers=meta, planes=len(rows),
                  excluded_centroids=len(centers),
                  sha256=sha256_file(out))
    atomic_write_json(out.with_suffix(".json"), report, indent=2)
    print(name, len(rows), len(centers), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("name", choices=MAPS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--geometry", choices=("laser", "mesh"), default="laser")
    parser.add_argument("--noise", choices=("measured", "uniform"), default="measured")
    export(**vars(parser.parse_args()))
