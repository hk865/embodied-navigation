"""在街区原装餐馆立牌的真实三角面上绘制双面搪瓷广告，不改变网格或碰撞。"""

from __future__ import annotations

import numpy as np

from embodied_navigation.common.runtime_io import sha256_file
from ..storefront_sign import bind_texture


def _poster(path):
    """上部是金色端盘剪影。下部在窄板上绘制杯碟、蒸汽、谷穗和装饰线，不增加店名答案。"""
    from PIL import Image, ImageDraw

    gold, red, cream, green = "#e7a74d", "#a63e2c", "#fff1d2", "#143c3b"
    image = Image.new("RGB", (600, 1240), gold)
    paint = ImageDraw.Draw(image)
    paint.rectangle((0, 155, 599, 1240), fill=red)
    paint.line((320, 156, 364, 226, 414, 156), fill=cream, width=14)
    for row in (254, 296, 338):
        for x in (332, 386):
            paint.ellipse((x-7, row-7, x+7, row+7), fill=gold)
    paint.rounded_rectangle((228, 391, 610, 1250), radius=18, fill=green, outline=gold, width=10)
    paint.rounded_rectangle((252, 418, 572, 1208), radius=34, outline=cream, width=4)
    for y in (498, 1114):
        paint.polygon([(412, y-20), (426, y), (412, y+20), (398, y)], fill=gold)
        for x in (301, 443):
            paint.line((x, y, x+80, y), fill=cream, width=4)
    paint.ellipse((289, 672, 532, 916), outline=gold, width=4)
    paint.ellipse((442, 765, 493, 831), outline=cream, width=13)
    paint.pieslice((330, 693, 465, 850), 0, 180, fill=cream)
    paint.line((329, 853, 476, 853), fill=gold, width=11)
    for x in (367, 400, 433):
        paint.line([(x, 750), (x-6, 740), (x-6, 728), (x+5, 714)], fill=gold, width=6, joint="curve")
    for x, y, direction in ((321, 610, 1), (502, 973, -1)):
        paint.line((x-16*direction, y+26, x+171*direction, y-23), fill=gold, width=4)
        for k in range(5):
            a, b = x + direction*29*k, y+22-8*k
            for sign in (-1, 1):
                paint.polygon(((a, b), (a+direction*8, b+sign*18), (a+direction*29, b+sign*26)), fill=cream)
    image.save(path)


def board_uv(yz, panel):
    """以正面实际宽高映射纹理。横轴向右对应世界负 Y，支架边缘取邻近色。"""
    surface = yz[panel]
    coords = (yz - surface.min(axis=0)) / np.ptp(surface, axis=0)
    coords[:, 0] = 1 - coords[:, 0]
    return np.clip(coords, .002, .998)


def paint_menu(stage, folder, prim):
    """按立牌网格的世界投影写入独立贴图。原模型的面组、支腿和几何保持原样。"""
    from pxr import Gf, Usd, UsdGeom

    mesh = next(UsdGeom.Mesh(p) for p in Usd.PrimRange(prim) if p.IsA(UsdGeom.Mesh))
    shape = mesh.GetPrim()
    uv = UsdGeom.PrimvarsAPI(shape).GetPrimvar("st")
    if uv.GetInterpolation() != "faceVarying" or uv.IsIndexed():
        raise ValueError("广告牌的原始纹理坐标布局已变化")
    xform = np.asarray(UsdGeom.XformCache().GetLocalToWorldTransform(shape))
    points = np.asarray(mesh.GetPointsAttr().Get()) @ xform[:3, :3] + xform[3, :3]
    indices = np.asarray(mesh.GetFaceVertexIndicesAttr().Get())
    groups = {p.GetName(): p for p in shape.GetChildren() if p.IsA(UsdGeom.Subset)}
    if set(groups) != {"FrontCol", "material", "Chris_01", "Chris_Sh"}:
        raise ValueError("街角餐馆立牌的材质分组已变化")
    face_ids = np.repeat(np.arange(len(mesh.GetFaceVertexCountsAttr().Get())),
                         mesh.GetFaceVertexCountsAttr().Get())
    panel = np.isin(face_ids, np.asarray(UsdGeom.Subset(groups["FrontCol"]).GetIndicesAttr().Get()))
    coords = board_uv(points[indices, 1:3], panel)
    uv.Set([Gf.Vec2f(float(a), float(b)) for a, b in coords])
    texture = folder / "menu.png"
    _poster(texture)
    bind_texture(stage, list(groups.values()), "/Storefront/Menu", texture)
    return dict(prim=str(prim.GetPath()), texture=texture.name, sha256=sha256_file(texture))
