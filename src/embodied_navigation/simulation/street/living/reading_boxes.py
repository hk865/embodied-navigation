"""识字完成后的私有文字框归属与独立深度复核。"""

import numpy as np


def compact(text):
    return "".join(text.casefold().split())


def match_boxes(boxes, indices, sign):
    """独立文本框才可配对。保留前导零和标点，不拼接相邻文字，不从合框截取子串。"""
    name, number = sign["text"], str(sign["number"])

    def distinct(i, j):
        # 同一块区域重复检测出两串字符时，不可充作两块相互独立的标牌文字。
        a, b = (np.asarray(boxes[k]["quad"], dtype=float) for k in (i, j))
        return any(np.any((p.mean(axis=0) < q.min(axis=0)) | (p.mean(axis=0) > q.max(axis=0)))
                   for p, q in ((a, b), (b, a)))

    def hits(convert):
        words = [i for i in indices if convert(boxes[i]["text"]) == convert(name)]
        digits = [i for i in indices if convert(boxes[i]["text"]) == convert(number)]
        both = any(i != j and distinct(i, j) for i in words for j in digits)
        return dict(name=bool(words), number=bool(digits), pair=both, name_boxes=words, number_boxes=digits)

    strict, folded = hits(str), hits(compact)
    merged = [compact(name + number), compact(number + name)]
    joined = [i for i in indices if compact(boxes[i]["text"]) in merged]
    wrong = sorted(set(indices) - set(folded["name_boxes"] + folded["number_boxes"] + joined))
    return dict(strict=strict, folded=folded, merged_boxes=joined, other_boxes=wrong)


def depth_boxes(boxes, indices, sign, points, view, camera, depth, support):
    """复用评分器的投影、舍入与容差。只比较框内已采样的牌面像素，避免斜视或近拍稀疏采样误差。"""
    checks = box_evidence(boxes, indices, points, view, camera, depth, support)
    return confirmed_boxes(boxes, checks, sign)


def box_evidence(boxes, indices, points, view, camera, depth, support):
    """以同一规则核验店招和导览文字的中心与框内可见比例。"""
    from ..storefront_review import surface_matches

    checks = []
    if indices:
        pixels, hits = surface_matches(points, view, camera, depth, include_projection=True)
        projected = np.unique(pixels)
        measured = np.isin(projected, np.unique(pixels[hits]))
        # 旧卷只保留跨实体消歧后的总数。保守地假定所有争用像素都在当前文字框内。
        unresolved = int(measured.sum()) - support
        if unresolved < 0:
            raise ValueError("逐框复核的牌面支持少于已封存的同一曝光")
        v, u = np.divmod(projected, depth.shape[1])
        for i in indices:
            quad = np.asarray(boxes[i]["quad"], dtype=float)
            edges = np.roll(quad, -1, axis=0) - quad
            cross = edges[:, 0, None]*(v-quad[:, 1, None]) - edges[:, 1, None]*(u-quad[:, 0, None])
            inside = np.all(cross >= 0, axis=0) | np.all(cross <= 0, axis=0)
            count = int(inside.sum())
            lower = max(0, int(measured[inside].sum()) - unresolved)
            center = False
            if count:
                x, y = quad.mean(axis=0)
                radius = (u[inside]-x)**2 + (v[inside]-y)**2
                center = int(measured[inside][radius == radius.min()].sum()) > unresolved
            checks.append(dict(index=i, projected=count, supported_lower_bound=lower,
                               center_supported=center, disputed=unresolved))
    return checks


def supported_indices(checks):
    return [item["index"] for item in checks if item["center_supported"] is True
            and 0 <= item["projected"]/2 < item["supported_lower_bound"] <= item["projected"]]


def confirmed_boxes(boxes, checks, sign):
    """只有中心与严格多数均有支持的框可参与额外配对。原判卷不受影响。"""
    accepted = supported_indices(checks)
    return dict(boxes=accepted, evidence=checks, strict=match_boxes(boxes, accepted, sign)["strict"])
