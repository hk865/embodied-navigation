"""只为评分导出原始 USD 的可见三角面及其材质绑定，不向拟合阶段提供场景数据。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.geometry.rigid import transform_points
from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file


def extract(scene, output):
    """限于已展开的静态场景，明确拒绝会遗漏或错误标记几何的资产。"""
    from pxr import Usd, UsdGeom, UsdShade

    stage = Usd.Stage.Open(str(scene))
    cache = UsdGeom.XformCache()
    scale = UsdGeom.GetStageMetersPerUnit(stage)
    if UsdGeom.GetStageUpAxis(stage) != "Z":
        raise ValueError("评分姿态要求场景为 Z 轴向上")
    prims, vertices, faces, index = [], [], [], []
    base = 0
    for prim in stage.Traverse():
        if prim.IsInstance() or prim.IsA(UsdGeom.PointInstancer):
            raise ValueError(f"请先展开实例 {prim.GetPath()}")
        if not prim.IsA(UsdGeom.Mesh):
            continue
        mesh = UsdGeom.Mesh(prim)
        if mesh.ComputeVisibility() == "invisible" or mesh.ComputePurpose() not in ("default", "render"):
            continue
        if UsdGeom.Subset.GetAllGeomSubsets(mesh):
            raise ValueError(f"需要先分开带独立材质的面集 {prim.GetPath()}")
        if not np.all(np.asarray(mesh.GetFaceVertexCountsAttr().Get()) == 3):
            raise ValueError(f"请先三角化 {prim.GetPath()}")
        material = UsdShade.MaterialBindingAPI(prim).ComputeBoundMaterial()[0]
        label = material.GetPath().name if material else "unbound"
        points = np.asarray(mesh.GetPointsAttr().Get(), float)
        triangles = np.asarray(mesh.GetFaceVertexIndicesAttr().Get(), np.int32).reshape(-1, 3)
        # USD 的行向量矩阵先变换到场景坐标，再统一长度单位。
        transform = np.asarray(cache.GetLocalToWorldTransform(prim))
        vertices.append(transform_points(transform.T, points)*scale)
        faces.append(triangles+base)
        index.append(np.full(len(triangles), len(prims), np.int32))
        prims.append(dict(prim=str(prim.GetPath()), material=label, triangles=len(triangles)))
        base += len(points)
    output.mkdir(parents=True, exist_ok=False)
    np.savez(output/"scene.npz", vertices=np.vstack(vertices), faces=np.vstack(faces),
             index=np.concatenate(index))
    atomic_write_json(output/"prims.json", dict(source=scene.name, sha256=sha256_file(scene),
                                                scale=scale, prims=prims), indent=2)
    print(len(prims), sum(map(len, faces)), base)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("scene", type=Path)
    cli.add_argument("output", type=Path)
    extract(**vars(cli.parse_args()))
