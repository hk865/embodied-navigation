"""绘制按试次配对的 ATE 与首位姿对齐误差曲线。"""
from functools import lru_cache
import math

from PIL import Image, ImageDraw, ImageFont


LABELS = {"stairs": "楼梯平台", "corridor": "走廊", "lobby": "大厅", "room": "会议室"}
TITLES = {"lio": "激光首发", "post": "视觉后"}
INK, SOFT, CLOUD = "#1a3446", "#536d7b", "#edf3f5"
ORIGINAL, TRIAL = "#3a6499", "#08826d"


@lru_cache(maxsize=8)
def font(size, bold=False):
    family = "NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc"
    return ImageFont.truetype(family, size=size, index=2)


def sheet(title, caption, height):
    canvas = Image.new("RGB", (1500, height), "white")
    draw = ImageDraw.Draw(canvas)

    def text(x, y, msg, size=22, fill=INK, anchor="lm", bold=False):
        draw.text((x, y), msg, font=font(size, bold), fill=fill, anchor=anchor)

    text(42, 46, title, 35, bold=True)
    text(42, 98, caption, 22, SOFT)
    for x, color, name in ((1080, ORIGINAL, "原树"), (1240, TRIAL, "清退 B1")):
        draw.rounded_rectangle((x, 37, x+40, 50), 6, fill=color)
        text(x+58, 43, name, 24, color, bold=True)
    return canvas, draw, text


def plot(tables, out):
    data = {(r["stage"], r["zone"], r["scene"], r["arm"]): r["ate_mm"] for r in tables["summary"]}
    zones = [k for k in LABELS if any(z == k for _, z, _, _ in data)]
    stages = [v for v in TITLES if any(s == v for s, _, _, _ in data)]
    height = 295 + 142*len(zones)
    chart, draw, label = sheet("移动自车的绝对轨迹误差", "位置 RMSE，毫米。每臂独立刚体对齐，尺度固定。差值为清退减原树，负值表示改善。", height)
    for j, stage in enumerate(stages):
        w = 1250/len(stages)
        x = 214+j*w
        label(x, 161, TITLES[stage], 25, bold=True)
        for dx, msg in ((274, "原树"), (164, "清退"), (52, "差值")):
            label(x+w-dx, 161, msg, 21, SOFT, "rm")
        for i, zone in enumerate(zones):
            for k, scene in enumerate(("walk", "static")):
                row = 2*i+k
                y = 229+71*row
                if j == 0:
                    draw.rectangle((32, y-34, 1468, y+35), fill="#f1f6f8" if k == 0 else "white")
                    label(45, y, LABELS[zone], 22, bold=k == 0)
                    label(151, y, "有人" if k == 0 else "无人", 19, SOFT)
                keys = [(stage, zone, scene, arm) for arm in ("ref", "B1")]
                if any(key not in data for key in keys):
                    label(x, y, "未发布", 21, SOFT)
                    continue
                ref, b1 = (data[key] for key in keys)
                diff = b1-ref
                for v, dy, dx, col in ((ref, -11, 274, ORIGINAL), (b1, 11, 164, TRIAL)):
                    end = x+max(1, (w-368)*v/max(max(data.values()), .01))
                    draw.rectangle((x, y+dy-6, end, y+dy+6), fill=col)
                    label(x+w-dx, y, f"{v:.2f}", 22, col, "rm")
                col = "#ae4127" if diff > 0 else "#006749"
                label(x+w-52, y, f"{diff:+.2f}", 22, col, "rm", True)
    draw.line((32, height-67, 1468, height-67), fill=CLOUD, width=3)
    label(42, height-35, "同一室内环境的短轨迹。无人组的自车也运动，激光首发与视觉后属于同一次融合回放。", 21, SOFT)
    chart.save(out/"ate.png")
    curves = tables["initial"]
    widest = max(max(r["ref_mm"], r["B1_mm"]) for r in curves if r["scene"] == "walk")
    top = max(5., math.ceil(widest / 5.)*5.)
    chart, draw, label = sheet("有行人时的定位误差随时间变化", "仅用首个共同位姿对齐。纵轴为三维位置误差（毫米），横轴为试次时间（秒）。", 253+208*len(zones))
    for i, zone in enumerate(zones):
        y = 194+208*i
        label(38, y+70, LABELS[zone], 23, bold=True)
        for j, stage in enumerate(stages):
            w = 1290/len(stages)
            x = 190+w*j
            if not i:
                label(x+(w-80)/2, y-42, TITLES[stage], 25, anchor="mm", bold=True)
            rows = [r for r in curves if (r["zone"], r["stage"], r["scene"]) == (zone, stage, "walk")]
            if not rows:
                continue
            for v in (0, top/2, top):
                p = y+140*(1-v/top)
                draw.line((x, p, x+w-80, p), fill="#d7e1e7", width=2)
                label(x-11, p, f"{v:g}", 18, SOFT, "rm")
            width = w-80
            lo, hi = math.floor(rows[0]["t_s"]), math.ceil(rows[-1]["t_s"])
            value = lambda t: x+width*(t-lo)/(hi-lo)
            for t in range(lo, hi+1, max(1, math.ceil((hi-lo)/7))):
                label(value(t), y+163, str(t), 18, SOFT, "mm")
            for name, color in (("ref_mm", ORIGINAL), ("B1_mm", TRIAL)):
                pts = [(value(r["t_s"]), y+140*(1-r[name]/top)) for r in rows]
                for k in range(1, len(rows)):
                    if rows[k]["t_s"]-rows[k-1]["t_s"] <= .16:
                        draw.line((pts[k-1], pts[k]), fill=color, width=3)
    label(42, chart.height-37, "竖轴统一。此图保留首发之后的漂移，与全段对齐的 ATE 口径不同。", 21, SOFT)
    chart.save(out/"initial.png")
