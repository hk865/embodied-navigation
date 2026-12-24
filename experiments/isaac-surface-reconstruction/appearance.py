"""给对照组布置临时材质和棚灯。此模块仅用于仿真采集。"""

import numpy as np


def chair_panels(mesh):
    """分开原资产上不连通的椅背、坐垫、扶手、支架和脚轮，以便赋予不同材质。"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    points = np.asarray(mesh.GetPointsAttr().Get())
    face = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    count = np.asarray(mesh.GetFaceVertexCountsAttr().Get())
    _, inv = np.unique(points.round(2), axis=0, return_inverse=True)
    first = inv[face[np.r_[0, count.cumsum()[:-1]]]]
    graph = coo_matrix((np.ones(len(face)), (inv[face], np.repeat(first, count))))
    total, part = connected_components(graph, directed=False)
    names = []
    for p in range(total):
        xyz = points[part[inv] == p]
        lo, hi = xyz.min(0), xyz.max(0)
        if hi[2] < 8:
            name = "Rubber"
        elif hi[2] < 40:
            name = "Steel"
        elif hi[2] > 110 and lo[2] < 45:
            name = "Shell"
        elif lo[2] > 45 and lo[2] < 61 or hi[2] > 72:
            name = "Fabric"
        elif lo[2] > 40 and np.ptp(xyz[:, 1]) > 45:
            name = "Fabric"
        elif lo[2] > 62:
            name = "Rubber"
        else:
            name = "Steel"
        names.append(name)
    return np.asarray(names)[part[first]]


def finish(stage, key, color, roughness, metallic):
    """为采集对照创建指定颜色、粗糙度与金属度的材质。"""
    from pxr import UsdShade, Sdf, Gf

    mat = UsdShade.Material.Define(stage, "/World/Finishes/" + key)
    shader = UsdShade.Shader.Define(stage, mat.GetPath().AppendChild("Preview"))
    shader.CreateIdAttr("UsdPreviewSurface")
    shader.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    shader.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(roughness)
    shader.CreateInput("metallic", Sdf.ValueTypeNames.Float).Set(metallic)
    mat.CreateSurfaceOutput().ConnectToSource(shader.ConnectableAPI(), "surface")
    return mat


def decorate(stage, config):
    """所有覆盖均写入会话层，同场黑色原材质对照不覆盖。"""
    from pxr import Usd, UsdShade, UsdGeom, UsdLux, Gf

    if "coaster" in config:
        coaster(stage, config["coaster"])
    for index, move in enumerate(config["arrangement"]):
        if "fabric" in move:
            mesh = UsdGeom.Mesh(stage.GetPrimAtPath(move["prim"] + "/SM_ChairOffice"))
            labels = chair_panels(mesh)
            base = np.array(move["fabric"])
            palette = dict(Fabric=(base, .61, .02), Shell=(base * .36, .42, .12),
                           Steel=((.33, .38, .41), .26, .69), Rubber=((.036, .045, .06), .48, .05))
            api = UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim())
            for name, args in palette.items():
                subset = api.CreateMaterialBindSubset(name, np.flatnonzero(labels == name).tolist())
                UsdShade.MaterialBindingAPI.Apply(subset.GetPrim()).Bind(finish(stage, name + str(index), *args))
        elif "tint" in move:
            mat = finish(stage, "Finish" + str(index), move["tint"], .56, .05)
            for prim in Usd.PrimRange(stage.GetPrimAtPath(move["prim"])):
                if prim.IsA(UsdGeom.Mesh):
                    UsdShade.MaterialBindingAPI.Apply(prim).Bind(mat, UsdShade.Tokens.strongerThanDescendants)
    for index, (pos, size, power, temp) in enumerate(config.get("lights", [])):
        light = UsdLux.SphereLight.Define(stage, "/World/Fill" + str(index))
        light.AddTranslateOp().Set(Gf.Vec3d(*pos))
        light.CreateRadiusAttr(size)
        light.CreateIntensityAttr(power)
        light.CreateEnableColorTemperatureAttr(True)
        light.CreateColorTemperatureAttr(temp)


def coaster(stage, spec):
    """制作同外廓的托盘对照，凹槽只改变杯底遮住的部分，平面上方保持一致。"""
    from pxr import UsdGeom, UsdShade, Vt

    n = 96
    t = 2*np.pi*np.arange(n)/n
    cx, cy, floor = spec["base"]
    top = floor+spec["height"]
    low = top-spec["depth"]
    radii = [(spec["radius"], floor), (spec["radius"], top), (spec["opening"], top)]
    if top > low:
        radii.append((spec["opening"], low))
    rings = [np.column_stack([cx+r*np.cos(t), cy+r*np.sin(t), np.full(n, z)]) for r, z in radii]
    vertices = np.vstack([*rings, [cx, cy, low], [cx, cy, floor]])
    faces = []
    for i in range(n):
        j = (i+1) % n
        for k in range(len(rings)-1):
            a, b = k*n+i, k*n+j
            faces.extend([[a, b, b+n], [a, b+n, a+n]])
        faces.extend([[a+n, b+n, len(vertices)-2], [j, i, len(vertices)-1]])
    mesh = UsdGeom.Mesh.Define(stage, "/World/Coaster/Body")
    mesh.CreateSubdivisionSchemeAttr(UsdGeom.Tokens.none)
    mesh.CreatePointsAttr(Vt.Vec3fArray.FromNumpy(vertices.astype(np.float32)))
    mesh.CreateFaceVertexCountsAttr(Vt.IntArray.FromNumpy(np.full(len(faces), 3, np.int32)))
    mesh.CreateFaceVertexIndicesAttr(Vt.IntArray.FromNumpy(np.array(faces, np.int32).ravel()))
    material = finish(stage, "Coaster", [.56, .22, .105], .72, .035)
    UsdShade.MaterialBindingAPI.Apply(mesh.GetPrim()).Bind(material)
