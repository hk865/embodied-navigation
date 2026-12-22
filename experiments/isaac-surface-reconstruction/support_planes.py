"""从重力对齐的实测三角面估计大面积平层，单独导出静态接触形状。"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
from scipy.ndimage import gaussian_filter1d
from scipy.signal import find_peaks

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.localization_mapping.semantic_mapping.object_mesh_memory import TriangleMesh
from surface_mesh import load, save


def plateaus(vertices, faces, lower, *, minimum_area=.6):
    """用投影面积计票，峰值附近按面积取中位高度，容纳地板和地毯不同标高。"""
    a, b, c = vertices[faces].transpose(1, 0, 2)
    vec = np.cross(b-a, c-a)
    area = np.abs(vec[:, 2]) * .5
    height = (a[:, 2]+b[:, 2]+c[:, 2])/3.
    flat = (2.*area > .985*np.linalg.norm(vec, axis=1)) & (height < lower+.35)
    edges = lower+np.arange(-1, 353)*.001
    hist = np.histogram(height[flat], edges, weights=area[flat].astype(float))[0]
    peaks = find_peaks(gaussian_filter1d(hist, 1.1), distance=7)[0]
    levels = []
    for peak in peaks:
        band = flat & (np.abs(height-(edges[peak]+.0005)) < .003)
        values = height[band]
        order = np.argsort(values)
        weights = np.cumsum(area[band][order], dtype=float)
        if len(weights) and weights[-1] >= minimum_area:
            level = values[order[np.searchsorted(weights, weights[-1]*.5)]]
            levels.append((float(level), float(weights[-1])))
    return levels, flat, area


def level_mesh(mesh, lower):
    """仅移动有水平证据的顶点，保持拓扑、台阶、未观测孔洞以及原始视觉网格。"""
    vertices, faces = mesh.vertices.copy(), mesh.faces
    levels, flat, area = plateaus(vertices, faces, lower)
    evidence = np.bincount(faces.ravel(), np.repeat(flat*area, 3), minlength=len(vertices))
    total = np.bincount(faces.ravel(), np.repeat(area, 3), minlength=len(vertices))
    marked = evidence > .55*total
    count = []
    if levels:
        z = np.array([item[0] for item in levels])
        closest = np.argmin(np.abs(vertices[:, 2, None]-z), axis=1)
        for i, level in enumerate(z):
            selected = marked & (closest == i) & (np.abs(vertices[:, 2]-level) <= .004)
            vertices[selected, 2] = level
            count.append(int(selected.sum()))
    return TriangleMesh(vertices, faces, mesh.colors_rgb), dict(levels_m_m2=levels, vertices=count)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mesh", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    reference = load(args.mesh)
    args.output.mkdir(parents=True, exist_ok=False)
    adjusted, report = level_mesh(reference, float(reference.vertices[:, 2].min()))
    save(args.output/"support.npz", adjusted)
    report.update(source=sha256_file(args.mesh), adjusted=sha256_file(args.output/"support.npz"))
    print(report)
    atomic_write_json(args.output/"support.json", report, indent=2)
