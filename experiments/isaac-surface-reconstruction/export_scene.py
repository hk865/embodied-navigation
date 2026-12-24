"""从重建的三角面、图集和预测部件导出米制 GLB 与 USD。与原场景及原模型路径解耦。"""

from __future__ import annotations

import argparse
from pathlib import Path
import shutil
import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file


def unlit(tree):
    """纹理已包含采集时光照，要求查看器按原外观显示。"""
    tree.setdefault("extensionsUsed", []).append("KHR_materials_unlit")
    for entry in tree["materials"]:
        entry.setdefault("extensions", {})["KHR_materials_unlit"] = {}


def package(binding, semantics, out, atlas=None, layers=None, assignment="supported"):
    """将重建网格、图集和预测部件整理为可交付场景。"""
    from surface_mesh import load

    mesh = load(binding/"painted.npz")
    atlas = atlas or binding/"baked"
    if load_json(atlas/"atlas.json")["mesh"] != sha256_file(binding/"painted.npz"):
        raise ValueError("颜色和三角形编号失配")
    uv = np.load(atlas/"uv.npy")
    uv[:, :, 1] = 1.-uv[:, :, 1]
    if semantics:
        geometry = load_json(binding/"binding.json")["mesh"]
        if layers:
            meta = load_json(layers/"layers.json")
            if sha256_file(layers/"layered.npz") != geometry:
                raise ValueError("补充层与纹理绑定不符")
            geometry = meta["dense"]
        if load_json(semantics/"components.json")["mesh"] != geometry:
            raise ValueError("三角形和语义归属不匹配")
        ids = np.load(semantics/(assignment+".npz"))["assembled"]
        names = load_json(semantics/(assignment+".json"))["assembled"]
        if layers:
            if len(ids) != meta["base"]:
                raise ValueError("底图面数和语义编号不匹配")
            ids = np.r_[ids, np.full(meta["supplement"], len(names), np.int32),
                        np.full(meta["panels"], len(names)+1, np.int32)]
            names.extend(["lidar supplement", "vertical strips"])
    else:
        ids = np.ones(len(mesh.faces), np.int32)
        names = ["unknown", "subject"]
    out.mkdir(exist_ok=False, parents=True)
    shutil.copyfile(atlas/"atlas.png", out/"atlas.png")
    write_assets(mesh.vertices, mesh.faces, uv, ids, names, out, sha256_file(binding/"painted.npz"))


def write_assets(points, triangles, uv, ids, names, out, source, base=None):
    """按面归属导出带纹理的独立米制资产。"""
    import trimesh
    from PIL import Image
    from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets._common import safe_entity_name
    from embodied_navigation.localization_mapping.semantic_mapping.offline_recon_assets.mesh_derivation import (
        compute_vertex_normals,
    )

    material = trimesh.visual.material.PBRMaterial(name="Observed", metallicFactor=0., roughnessFactor=1.,
               doubleSided=True, baseColorTexture=Image.open(out/"atlas.png"))
    scene = trimesh.Scene()
    normals = compute_vertex_normals(points, triangles).astype(np.float32)
    if base is None:
        base = (points.min(0)+points.max(0))*.5
        base[2] = 0.
    vertices = points-base
    orientation = np.array([[1., 0., 0.], [0., 0., 1.], [0., -1., 0.]])
    nodes = []
    for i in np.unique(ids):
        faces = ids == i
        tri = triangles[faces].ravel()
        pts = vertices[tri]
        pivot = (pts.max(0)+pts.min(0))*.5
        pivot[2] = pts[:, 2].min()
        if i == 0:
            pivot[:] = 0.
        label = names[i] if i else "remainder"
        name = safe_entity_name(f"{label}_{i}")
        tex = trimesh.visual.TextureVisuals(uv=uv[faces].reshape(-1, 2), material=material)
        part = trimesh.Trimesh(vertices=(pts-pivot) @ orientation.T,
                               faces=np.arange(len(tri)).reshape(-1, 3), vertex_normals=normals[tri] @ orientation.T,
                               visual=tex, process=False)
        mat = np.eye(4)
        mat[:3, 3] = orientation @ pivot
        scene.add_geometry(part, node_name=name, geom_name=name, transform=mat)
        nodes.append(dict(index=int(i), name=name, category=label, pivot=pivot.tolist(), count=int(faces.sum()),
                          size=np.ptp(pts, 0).tolist()))
    data = trimesh.exchange.gltf.export_glb(scene, include_normals=True, tree_postprocessor=unlit)
    (out/"scene.glb").write_bytes(data)
    np.savez(out/"surface.npz", vertices=vertices, normals=normals, faces=triangles, uv=uv, instances=ids)
    atomic_write_json(out/"scene.json", dict(origin=base.tolist(), glb_from_usd=orientation.tolist(), nodes=nodes,
                      appearance="illumination_baked", collision=False, units="m",
                      source=source, atlas=sha256_file(out/"atlas.png")), indent=2)
    print(len(nodes), len(triangles), len(data), flush=True)


def make_material(stage):
    """为导出场景创建纹理材质。"""
    from pxr import Sdf, UsdShade, Gf

    types = Sdf.ValueTypeNames
    mat = UsdShade.Material.Define(stage, "/Reconstruction/Observed")
    surface = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Surface"))
    surface.CreateIdAttr("UsdPreviewSurface")
    surface.CreateInput("diffuseColor", types.Color3f).Set(Gf.Vec3f(0.))
    surface.CreateInput("roughness", types.Float).Set(1.)
    reader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Reader"))
    reader.CreateIdAttr("UsdPrimvarReader_float2")
    reader.CreateInput("varname", types.Token).Set("st")
    reader.CreateOutput("result", types.Float2)
    texture = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Atlas"))
    texture.CreateIdAttr("UsdUVTexture")
    texture.CreateInput("file", types.Asset).Set(Sdf.AssetPath("./atlas.png"))
    texture.CreateInput("sourceColorSpace", types.Token).Set("sRGB")
    texture.CreateInput("st", types.Float2).ConnectToSource(reader.ConnectableAPI(), "result")
    texture.CreateOutput("rgb", types.Float3)
    surface.CreateInput("emissiveColor", types.Color3f).ConnectToSource(texture.ConnectableAPI(), "rgb")
    mat.CreateSurfaceOutput().ConnectToSource(surface.ConnectableAPI(), "surface")
    return mat


def display_sheets(points, normals, indices, uv, offset):
    """背面发光在仿真回放中丢失。仅为显示导出微分离的正反两面，保持纹理顶点对应。"""
    positions = np.vstack([points+normals*offset, points-normals*offset])
    oriented = np.vstack([normals, -normals])
    faces = np.vstack([indices, indices[:, ::-1]+len(points)])
    texture = np.vstack([uv, uv[:, ::-1]])
    return positions, oriented, faces, texture


def primary_layer(out):
    """独立显示基于光轴深度和射线精化的底图，保留原始文件和节点名。"""
    from pxr import Usd, UsdGeom

    info = load_json(out/"scene.json")
    stage = Usd.Stage.CreateNew(str(out/"primary.usda"))
    stage.GetRootLayer().subLayerPaths = ["./scene.usdc"]
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    stage.SetDefaultPrim(stage.GetPrimAtPath("/Reconstruction"))
    for node in info["nodes"]:
        if "display_offset_m" in node:
            prim = stage.GetPrimAtPath("/Reconstruction/"+node["name"])
            UsdGeom.Imageable(prim).MakeInvisible()
    stage.GetRootLayer().Save()


def usd(out):
    """把已整理的独立资产写入可重载的场景文件。"""
    from pxr import Sdf, Usd, UsdGeom, Vt, UsdShade, Gf

    info = load_json(out/"scene.json")
    stage = Usd.Stage.CreateNew(str(out/"scene.usdc"))
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    UsdGeom.SetStageMetersPerUnit(stage, 1.)
    base = UsdGeom.Xform.Define(stage, "/Reconstruction")
    stage.SetDefaultPrim(base.GetPrim())
    mat = make_material(stage)
    with np.load(out/"surface.npz") as source:
        vertices, normals = source["vertices"], source["normals"]
        faces, uvs, ids = source["faces"], source["uv"], source["instances"]
    for node in info["nodes"]:
        path = base.GetPath().AppendChild(node["name"])
        obj = UsdGeom.Xform.Define(stage, path)
        obj.AddTranslateOp().Set(Gf.Vec3d(*node["pivot"]))
        obj.GetPrim().SetCustomDataByKey("category", node["category"])
        where = ids == node["index"]
        indices, local = np.unique(faces[where], return_inverse=True)
        local_v = (vertices[indices] - np.array(node["pivot"])).astype(np.float32)
        local_n, local_uv = normals[indices], uvs[where]
        local = local.reshape(-1, 3)
        sheet = node["category"] in ("vertical strips", "lidar supplement")
        if sheet:
            # 两面完全重合时，光追会在同一深度选中错误的发光面。
            node["display_offset_m"] = .0001
            local_v, local_n, local, local_uv = display_sheets(
                local_v, local_n, local, local_uv, node["display_offset_m"])
        node["usd_faces"] = len(local)
        geo = UsdGeom.Mesh.Define(stage, path.AppendChild("Surface"))
        geo.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(local_v))
        geo.CreateNormalsAttr(Vt.Vec3fArray.FromNumpy(local_n))
        geo.SetNormalsInterpolation(UsdGeom.Tokens.vertex)
        geo.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(local), 3, np.int32)))
        geo.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(local.astype(np.int32).ravel()))
        geo.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
        geo.CreateDoubleSidedAttr(not sheet)
        tex = UsdGeom.PrimvarsAPI(geo).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray,
                                                  UsdGeom.Tokens.faceVarying)
        tex.Set(Vt.Vec2fArray.FromNumpy(local_uv.reshape(-1, 2)))
        UsdShade.MaterialBindingAPI.Apply(geo.GetPrim()).Bind(mat)
    stage.GetRootLayer().Save()
    atomic_write_json(out/"scene.json", info, indent=2)
    if any("display_offset_m" in n for n in info["nodes"]):
        primary_layer(out)
    print("完成导出", len(info["nodes"]), len(faces))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--binding", type=Path)
    parser.add_argument("--semantics", type=Path)
    parser.add_argument("--atlas", type=Path)
    parser.add_argument("--layers", type=Path)
    parser.add_argument("--assignment", choices=["supported", "exclusive", "repeated"], default="supported")
    parser.add_argument("--usd", action="store_true")
    args = parser.parse_args()
    if args.usd:
        usd(args.out)
    else:
        package(args.binding, args.semantics, args.out, args.atlas, args.layers, args.assignment)
