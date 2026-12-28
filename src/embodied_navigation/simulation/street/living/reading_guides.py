"""只在整帧识字完成后核对导向牌文字和箭头表面。不得用于开车或替代店招得分。"""

from __future__ import annotations

import math

import numpy as np

from embodied_navigation.common.runtime_io import load_json, sha256_file
from ..storefront_review import surface_matches
from .guideposts import HEIGHT, LETTER_X, ROW_CENTERS, TEXTURE_SIZE, THICKNESS, WIDTH, arrow_shape, mounts
from .reading_boxes import box_evidence, compact, supported_indices
from .visibility import MIN_PIXELS, in_view, resolve_surface_support


def _arrow_pixels(polygon):
    """在原始贴图坐标中采样箭头内部。使用半开射线计数，不能把外接矩形的蓝底当作箭头。"""
    lo, hi = polygon.min(axis=0), polygon.max(axis=0)
    u, v = np.meshgrid(*(np.arange(a + .5, b, 3.) for a, b in zip(lo, hi)))
    inside = np.zeros(u.shape, bool)
    for (x, y), (end_x, end_y) in zip(polygon, np.roll(polygon, -1, axis=0)):
        if y != end_y:
            inside ^= ((y > v) != (end_y > v)) & (u < x + (v - y) * (end_x - x) / (end_y - y))
    return u[inside], v[inside]


def regions(post, center, normal, rows):
    """每行单独给出文字带与箭头的几何采样，按实际厚度和 UV 放到正面。"""
    front = center + normal * (THICKNESS / 2)
    right = np.cross([0., 0., 1.], normal)
    scale = np.array([WIDTH, HEIGHT]) / TEXTURE_SIZE

    def surface(u, v):
        x = np.asarray(u).reshape(-1, 1) * scale[0] - WIDTH / 2
        z = HEIGHT / 2 - np.asarray(v).reshape(-1, 1) * scale[1]
        return front + right * x + [0., 0., 1.] * z

    for line, (y, (text, direction)) in enumerate(zip(ROW_CENTERS, rows)):
        # 字体始于横坐标 345，最宽 1210。略留边界，避开箭头、边框和相邻行。
        begin, end = LETTER_X - 12, 1570
        points = surface(*np.meshgrid(np.linspace(begin, end, 211), np.linspace(y-113, y+113, 41)))
        arrow = surface(*_arrow_pixels(arrow_shape(y, direction)))
        plane = dict(xyz_m=surface((begin+end)/2, y)[0], normal_xy=normal[:2],
                     size_m=np.asarray([end-begin, 226]) * scale)
        yield dict(pole=post, row=line, text=text, direction=direction), plane, points, arrow


def open_guides(run, plan, manifest, refs):
    """用本轮实际安装记录及纹理摘要约束私有投影。历史无导向牌场次不补画。"""
    layout = load_json(run / "config" / plan["layout"])
    if not layout.get("guideposts"):
        return None
    private = run / "private"
    facts = private / "facts.json"
    refs["private/facts.json"] = sha256_file(facts)
    if refs["private/facts.json"] != manifest["inputs"]["facts.json"]:
        raise ValueError("导向牌实体记录不属于本次封存")
    furniture = load_json(facts)["furniture"]
    installed = [r for r in furniture if r["name"] == "guidepost"]
    fixtures = list(mounts(layout, furniture))
    if len(installed) != len(fixtures):
        raise ValueError("导览牌数量与灯柱不一致")
    lines = []
    for item, (key, center, normal, rows) in zip(installed, fixtures):
        texture = private / item["texture"]
        if (texture.resolve().parent != private or texture.is_symlink() or sha256_file(texture) != item["sha256"]
                or item["pole"] != key or not np.array_equal(item["xyz_m"], center)
                or abs(math.degrees(math.atan2(normal[1], normal[0])) - item["angle"]) > 1e-6):
            raise ValueError("导向牌位置、朝向或贴图与本次封存不符")
        refs[str(texture.relative_to(run))] = item["sha256"]
        lines.extend(regions(key, center, normal, rows))
    return GuideEvidence(lines)


class GuideEvidence:
    """同帧判读，不把不同时间的文字与方向拼到一起，也不把牌面曝光折算成到店。"""

    def __init__(self, lines):
        self.plane = [r[1] for r in lines]
        self.surfaces = [(r[2], r[3]) for r in lines]
        self.targets = [dict(**r[0], text_supported=0, arrow_supported=0, joint_supported=0, strict=0,
                             folded=0, strict_joint=0, folded_joint=0, first_joint_ns=None, best=None,
                             readings=[]) for r in lines]
        self.count = 0

    def accept(self, stamp, view, camera, depth, boxes, assigned):
        self.count += 1
        eye = np.linalg.inv(view)[3, :2]
        matches = {}
        for j, plane in enumerate(self.plane):
            center = plane["xyz_m"]
            if ((eye - center[:2]) @ plane["normal_xy"] > 0
                    and in_view(center, WIDTH, view, camera, depth.shape)):
                for kind, points in zip(("text", "arrow"), self.surfaces[j]):
                    matches[kind, j] = surface_matches(points, view, camera, depth)
        if not matches:
            return
        _, counts = resolve_surface_support(matches, depth.size)
        for j, item in enumerate(self.targets):
            text, arrow = counts.get(("text", j), 0), counts.get(("arrow", j), 0)
            item["text_supported"] += int(text >= MIN_PIXELS)
            item["arrow_supported"] += int(arrow >= MIN_PIXELS)
            if min(text, arrow) >= MIN_PIXELS:
                item["joint_supported"] += 1
                if item["first_joint_ns"] is None:
                    item["first_joint_ns"] = stamp
            if text < MIN_PIXELS:
                continue
            row = dict(stamp_ns=stamp, text_pixels=text, arrow_pixels=arrow)
            best = item["best"]
            if best is None or (arrow, text) > (best["arrow_pixels"], best["text_pixels"]):
                item["best"] = row
            if not assigned[j]:
                continue
            checks = box_evidence(boxes, assigned[j], self.surfaces[j][0], view, camera, depth, text)
            words = [boxes[k]["text"] for k in supported_indices(checks)]
            item["readings"].append(dict(**row, evidence=checks, supported_text=words))
            for mode, convert in (("strict", str), ("folded", compact)):
                if any(convert(s) == convert(item["text"]) for s in words):
                    item[mode] += 1
                    if arrow >= MIN_PIXELS:
                        item[mode + "_joint"] += 1

    def summary(self):
        return dict(sampled=self.count, min_pixels=MIN_PIXELS, rows=self.targets,
                    definition="逐行记录文字带与对应箭头内部的独立同帧深度支持。只计牌面正面。"
                               "按原始整帧识字框最近归属和框内深度评文字，严格逐字，宽松忽略大小写和空格。"
                               "方向字段为设施标注。箭头有几何支持不等同于读出方向，不算到店或记忆命中。")
