"""街口游客导向牌。牌面来自固定公共设施，与本场角色、事件、巡逻进度和评分相互独立。"""

from __future__ import annotations

import math

import numpy as np

from embodied_navigation.common.runtime_io import sha256_file
from ..storefront_sign import bind_texture
from .signal import signal_fixtures


NORMAL = {"east": (1., 0.), "west": (-1., 0.), "north": (0., 1.), "south": (0., -1.)}
WIDTH, HEIGHT, THICKNESS = 2.52, .90, .068
TEXTURE_SIZE = (1680, 600)
ROW_CENTERS = (163, 437)
ARROW_X = 176
LETTER_X = 345


def mounts(layout, furniture):
    """借现有行人灯的立柱安装。板面高于灯罩，沿法线伸出。旧布场没有路牌则保持原样。"""
    guides = layout.get("guideposts")
    if not guides:
        return
    if not set(guides) <= set(layout.get("pedestrian_signals", [])):
        raise ValueError("路牌引用的路口未装行人灯柱")
    for key, lamp in signal_fixtures(layout, furniture):
        if key not in guides:
            continue
        spec = guides[key]
        normal = np.array((*NORMAL[spec["face"]], 0.))
        # 现有灯杆按场地缩放后该段半径为 99–103 毫米。背板嵌入 1–5 毫米，避开灯箱与灯罩。
        center = np.asarray(lamp["xyz_m"]) + (0., 0., .905) + normal * (.098 + THICKNESS / 2)
        yield key, center, normal, spec["rows"]


def plate(center, normal):
    """以从正面观察时的屏幕右方为横轴。生成圆角、封闭板边和有厚度的背面。"""
    up = np.array([0., 0., 1.])
    right = np.cross(up, normal)
    rim = []
    radius = .052
    for corner, (x, y) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        for k in range(5):
            phase = (corner + k / 4.) * math.pi * .5
            rim.append(((WIDTH * .5 - radius) * x + radius * math.cos(phase),
                        (HEIGHT * .5 - radius) * y + radius * math.sin(phase)))
    count = len(rim)
    points = np.asarray([center + sign * .5 * THICKNESS * normal + u * right + v * up
                         for sign in (1, -1) for u, v in rim])
    faces = [list(range(count)), list(reversed(range(count, 2 * count)))]
    st = [(u/WIDTH + .5, v/HEIGHT + .5) for u, v in rim]
    for i in range(count):
        j = (i + 1) % count
        faces.append([j, i, i + count, j + count])
    st.extend([(.003, .003)] * (5 * count))
    return points, faces, st


def arrow_shape(y, direction):
    """贴图绘制和离线深度核查共用箭头轮廓。横向按正面读者的左右计算。"""
    arrow = np.array([[-28, 96], [28, 96], [28, -6], [78, 43], [113, 6],
                      [0, -110], [-113, 6], [-78, 43], [-28, -6]])
    angle = {"left": -1, "right": 1, "ahead": 0}[direction]
    matrix = np.eye(2, dtype=int) if not angle else np.array([[0, angle], [-angle, 0]])
    return arrow @ matrix + (ARROW_X, y)


def lettering(path, rows):
    """同街共用深蓝底、金色箭头和白字。箭头按牌面的读者视角排布，不显示试验编号。"""
    from PIL import Image, ImageDraw, ImageFont

    ink, gold, white = "#103649", "#ffcf65", "#fff9ec"
    image = Image.new("RGB", TEXTURE_SIZE, "#62727a")
    draw = ImageDraw.Draw(image)
    draw.rounded_rectangle((5, 5, 1674, 594), radius=32, fill=ink)
    draw.rounded_rectangle((19, 19, 1660, 580), radius=23, outline=white, width=7)
    draw.line((62, 300, 1618, 300), fill="#8cacb8", width=4)
    for y, (text, direction) in zip(ROW_CENTERS, rows):
        draw.polygon([tuple(p) for p in arrow_shape(y, direction)], fill=gold)
        font = ImageFont.truetype("DejaVuSans-Bold.ttf", 206)
        if font.getlength(text) > 1210:
            font = font.font_variant(size=int(206 * 1210 / font.getlength(text)))
        l, t, r, b = font.getbbox(text)
        draw.text((LETTER_X - l, y - (t+b)/2), text, font=font, fill=white)
        for x in (50, 1630):
            draw.ellipse((x-7, y-7, x+7, y+7), fill="#b4b9bb")
    image.save(path)


def install_guides(stage, folder, layout, facts):
    """与灯杆、座椅走同一条物理网格和视线遮挡通路。指路文字不代替到店的双框证据。"""
    from pxr import Sdf, UsdGeom

    for i, (key, center, normal, rows) in enumerate(mounts(layout, facts["furniture"])):
        name = f"/District/Guide{i:02d}"
        texture = folder / f"guide_{i:02d}.png"
        lettering(texture, rows)
        points, faces, st = plate(center, normal)
        UsdGeom.Xform.Define(stage, name)
        mesh = UsdGeom.Mesh.Define(stage, name + "/Rim")
        mesh.CreatePointsAttr(points.astype(np.float32))
        mesh.CreateFaceVertexCountsAttr([len(face) for face in faces])
        mesh.CreateFaceVertexIndicesAttr([index for face in faces for index in face])
        mesh.CreateSubdivisionSchemeAttr("none")
        uv = UsdGeom.PrimvarsAPI(mesh).CreatePrimvar("st", Sdf.ValueTypeNames.TexCoord2fArray, "faceVarying")
        uv.Set(st)
        bind_texture(stage, [mesh.GetPrim()], name, texture)
        facts["furniture"].append(dict(path=name, name="guidepost", xyz_m=center.tolist(),
                                       angle=math.degrees(math.atan2(normal[1], normal[0])), pole=key,
                                       texture=texture.name, sha256=sha256_file(texture)))
