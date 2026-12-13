"""在独立的像素画布上绘制 Habitat 占据栅格与语义标注。"""

from __future__ import annotations

import math
import tempfile
from pathlib import Path
from typing import Any, Mapping, Sequence

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from embodied_navigation.visualization.layout_floorplan import (
    draw_layout, layout_bounds, snapshot_suffix, visible_floor,
)


def _ticks(low: float, high: float, divisions: int) -> np.ndarray:
    """选取以米为单位、适合画布长度的等距坐标刻度。"""
    target = (high - low) / divisions
    decade = 10 ** math.floor(math.log10(target))
    step = next(s * decade for s in (1, 2, 2.5, 5, 10) if s * decade >= target)
    return np.arange(math.ceil(low / step), math.floor(high / step) + 1) * step


def _layout(xmin, xmax, ymin, ymax, plot_width, plot_height, local):
    """按原图的点距和坐标轴字号裁去外白边，保留负号与多位刻度所占的空间。"""
    dpi = 110 if local else 115
    fontsize = dpi * 7 / 72
    xticks = _ticks(xmin, xmax, max(1, min(9, int(plot_width / (3 * fontsize)))))
    yticks = _ticks(ymin, ymax, max(1, min(9, int(plot_height / (2 * fontsize)))))
    digit, minus, dot = (6.75, 9, 3.375) if local else (7.125, 9.375, 3.625)

    def label_width(tick):
        return sum(minus if c == "-" else dot if c == "." else digit for c in f"{tick:g}")

    tick_offset = 10.694 if local else 27.57
    left = tick_offset + max((label_width(t) for t in yticks), default=0)
    right = 0
    for tick in xticks:
        x = (tick - xmin) / (xmax - xmin) * plot_width
        half = label_width(tick) / 2
        left = max(left, half - x)
        right = max(right, x + half - plot_width)
    pad = dpi * 0.1
    canvas_width = int(plot_width + left + right + 2 * pad)
    canvas_height = int(plot_height + (40.86 if local else 58.15) + 2 * pad)
    return xticks, yticks, round(left + pad), canvas_width, canvas_height


def _text_bounds(font, text):
    """返回相对默认绘制原点的文字边界，兼容旧版 Pillow 的位图字体。"""
    if hasattr(font, "getbbox"):
        return font.getbbox(text)
    width, height = font.getsize(text)
    return 0, 0, width, height


def _draw_label(draw, pos, text, font, fill, *, x_align=0, y_align=0, background=None, outline=None):
    """按文字框的比例定位，0、0.5、1 分别对应起边、中心和末边。"""
    left, top, right, bottom = _text_bounds(font, text)
    width, height = right - left, bottom - top
    x = round(pos[0] - x_align * width)
    y = round(pos[1] - y_align * height)
    if background is not None:
        draw.rectangle((x, y, x + width, y + height), fill=background, outline=outline)
    # 新版默认字体的字形可能偏离绘制原点，须将字形边界对齐到背景框。
    draw.text((x - left, y - top), text, font=font, fill=fill)


def _draw_semantics(draw, pixel, zones, objects, rz, font, size) -> None:
    same_floor = [
        z for z in zones if isinstance(z.get("center_xyz"), (list, tuple))
        and len(z["center_xyz"]) >= 3 and abs(float(z["center_xyz"][2]) - rz) <= 1.5
    ][:14]
    regions = {str(z.get("zone_id") or z.get("region_id")): z for z in same_floor
               if z.get("zone_id") or z.get("region_id")}
    positions = {key: pixel(*z["center_xyz"][:2]) for key, z in regions.items()}
    drawn = set()
    for key, zone in regions.items():
        start = positions[key]
        for conn in zone.get("connected_regions") or ():
            if not isinstance(conn, dict):
                continue
            target = str(conn.get("to") or "")
            pair = tuple(sorted((key, target)))
            if target not in regions or pair in drawn:
                continue
            drawn.add(pair)
            end = positions[target]
            if conn.get("via") == "open_passage":
                # 两端区域可能位于画面外，虚线只遍历穿过画面的部分。
                dx, dy = end[0] - start[0], end[1] - start[1]
                length = math.hypot(dx, dy)
                if length:
                    dx, dy = dx / length, dy / length
                    cx, cy = size[0] / 2, size[1] / 2
                    radius = math.hypot(cx, cy)
                    center = (cx - start[0]) * dx + (cy - start[1]) * dy
                    first = max(0, math.floor((center - radius) / 8) * 8)
                    stop = math.ceil(min(length, center + radius))
                    for offset in range(first, stop, 8):
                        last = min(length, offset + 4)
                        draw.line((start[0] + offset*dx, start[1] + offset*dy,
                                   start[0] + last*dx, start[1] + last*dy), fill="#60a5fa", width=2)
            else:
                draw.line((start, end), fill="#60a5fa", width=2)
    for key, zone in regions.items():
        label = str(zone.get("primary_label") or zone.get("zone_type") or "open")[:14]
        status = "*" if zone.get("status") == "inspected_closeup" else "~"
        text = f"{key}{status}:{label}"
        _draw_label(draw, positions[key], text, font, "#93c5fd", x_align=0.5, y_align=0.5,
                    background="#0f172a", outline="#334155")

    for obj in objects[:16]:
        xyz, label = obj.get("world_xyz"), str(obj.get("label") or "").strip()
        if not isinstance(xyz, (list, tuple)) or len(xyz) < 3 or not label or abs(float(xyz[2]) - rz) > 1.5:
            continue
        x, y = pixel(*xyz[:2])
        draw.ellipse((x-4, y-4, x+4, y+4), fill="#10b981")
        draw.text(pixel(float(xyz[0])+0.12, float(xyz[1])-0.14), label[:12], font=font, fill="#a7f3d0")


def render_floorplan(
    out_path: str | Path, grid: Mapping[tuple[int, int], int], resolution: float,
    trail: Sequence[tuple[float, float, float]], robot_xyz: Sequence[float], yaw: float,
    candidates: Sequence[dict[str, Any]], *, half_extent: float | None = None,
    zones: Sequence[dict[str, Any]] = (), objects: Sequence[dict[str, Any]] = (), layout=None,
) -> Path:
    """沿相同世界坐标比例绘制自由格、占据格、轨迹、朝向和任务标记。"""
    rx, ry, rz = map(float, robot_xyz[:3])
    local = half_extent is not None
    floor_id = visible_floor(layout, (rx, ry, rz)) if layout is not None else None
    # 同一栅格的键和值取自同一快照，允许写线程在绘图期间继续摄入。
    grid = dict(grid)
    points = (np.array(list(grid), dtype=np.float64).reshape(-1, 2) + 0.5) * resolution
    states = np.fromiter(grid.values(), dtype=np.uint8, count=len(points))
    if local:
        xmin, xmax = rx - half_extent, rx + half_extent
        ymin, ymax = ry - half_extent, ry + half_extent
        plot_width = plot_height = 4.2 * 110 * 0.77
    else:
        # 包含机器人位置，四周预留 1.5 米，空图的视野至少为十米。
        low = np.minimum(points.min(axis=0, initial=np.inf), (rx, ry)) - 1.5
        high = np.maximum(points.max(axis=0, initial=-np.inf), (rx, ry)) + 1.5
        if layout is not None:
            bounds = np.asarray(list(layout_bounds(layout, floor_id))).reshape(-1, 2)
            low = np.minimum(low, bounds.min(axis=0, initial=np.inf) - 1.5)
            high = np.maximum(high, bounds.max(axis=0, initial=-np.inf) + 1.5)
        span = np.maximum(high - low, 10)
        xmin, ymin = (low + high - span) / 2
        xmax, ymax = (low + high + span) / 2
        scale = min(5 * 115 * 0.775 / span[0], 5 * 115 * 0.77 / span[1])
        plot_width, plot_height = span * scale
    width, height = max(1, round(plot_width)), max(1, round(plot_height))
    xticks, yticks, left, canvas_width, canvas_height = _layout(
        xmin, xmax, ymin, ymax, plot_width, plot_height, local,
    )
    sx, sy = width / (xmax - xmin), height / (ymax - ymin)
    top = 31 if local else 32

    def pixel(x, y):
        return (round((x - xmin) * sx), round((ymax - y) * sy))

    pixels = np.empty((height, width, 3), dtype=np.uint8)
    pixels[:] = (32, 36, 43) if local else (29, 33, 40)
    if len(points):
        keep = ((points[:, 0] >= xmin) & (points[:, 0] <= xmax)
                & (points[:, 1] >= ymin) & (points[:, 1] <= ymax))
        points, states = points[keep], states[keep]
        xcell = np.rint((points[:, 0] - xmin) * sx).astype(np.intp)
        ycell = np.rint((ymax - points[:, 1]) * sy).astype(np.intp)
        for state, color in enumerate(((215, 222, 232), (17, 19, 24)) if local else
                                      ((220, 227, 236), (15, 17, 22))):
            x, y = xcell[states == state], ycell[states == state]
            # 先画自由格，再覆盖稍大的占据格。
            offsets = np.arange(-2, 2 + state)
            cols = (x[:, None, None] + offsets).clip(0, width-1)
            rows = (y[:, None, None] + offsets[:, None]).clip(0, height-1)
            pixels[rows, cols] = color
    plot = Image.fromarray(pixels)
    draw = ImageDraw.Draw(plot)
    font = ImageFont.load_default()
    if not local:
        for tick in xticks:
            x, _ = pixel(tick, ry)
            draw.point([(x, y) for y in range(0, height, 4)], fill="#334155")
        for tick in yticks:
            _, y = pixel(rx, tick)
            draw.point([(x, y) for x in range(0, width, 4)], fill="#334155")

    if layout is not None:
        draw_layout(plot, pixel, layout, floor_id, font)
    path = [pixel(x, y) for x, y, z in tuple(trail) if abs(z - rz) <= (1 if local else 1.2)]
    if len(path) >= 2:
        draw.line(path, fill="#3b82f6", width=2)
    if not local and layout is None:
        _draw_semantics(draw, pixel, zones, objects, rz, font, plot.size)
    x, y = pixel(rx, ry)
    draw.ellipse((x-6, y-6, x+6, y+6), fill="#22c55e", outline="white")
    ux, uy = math.cos(yaw), math.sin(yaw)
    stem, head, half = (0.55, 0.25, 0.11) if local else (0.6, 0.28, 0.125)
    bx, by = rx + ux*stem, ry + uy*stem
    draw.line(((x, y), pixel(bx, by)), fill="white", width=2)
    draw.polygon([pixel(bx - uy*half, by + ux*half), pixel(bx + ux*head, by + uy*head),
                  pixel(bx + uy*half, by - ux*half)], fill="#22c55e", outline="white")
    for cand in candidates:
        xy, cid = cand.get("xy"), cand.get("id")
        if not isinstance(xy, (list, tuple)) or len(xy) < 2 or not cid:
            continue
        x, y = pixel(float(xy[0]), float(xy[1]))
        stair = not local and str(cid).startswith("S")
        color = "#d946ef" if stair else "#f97316" if str(cid).startswith("M") else "#eab308"
        if stair:
            draw.polygon([(x, y-7), (x+7, y), (x, y+7), (x-7, y)], fill=color, outline="black")
        else:
            draw.ellipse((x-6, y-6, x+6, y+6), fill=color, outline="black")
        pos = pixel(float(xy[0]) + 0.14, float(xy[1]) + 0.14)
        _draw_label(draw, pos, str(cid), font, "white", y_align=1, background=color)

    title = f"2D Depth Map (z={rz:.2f}m)" if local else f"Global 2.5D Floorplan (z={rz:.2f}m | 1 div=grid m)"
    title_left, _, title_right, _ = _text_bounds(font, title)
    full_width = max(canvas_width, title_right - title_left + 22)
    left += (full_width - canvas_width) // 2
    canvas = Image.new("RGB", (full_width, canvas_height), "#15181e")
    canvas.paste(plot, (left, top))
    labels = ImageDraw.Draw(canvas)
    _draw_label(labels, (left + width/2, 14), title, font, "white", x_align=0.5, y_align=0.5)
    for tick in xticks:
        x, _ = pixel(tick, ry)
        _draw_label(labels, (left + x, top + height + 5), f"{tick:g}", font, "white", x_align=0.5)
    for tick in yticks:
        _, y = pixel(rx, tick)
        _draw_label(labels, (left - 5, top + y), f"{tick:g}", font, "white", x_align=1, y_align=0.5)
    if not local:
        _draw_label(labels, (left + width/2, canvas.height - 10), "X (m)", font, "#cbd5e1",
                    x_align=0.5, y_align=0.5)
        labels.text((3, top + height/2 - 12), "Y (m)", font=font, fill="#cbd5e1")
    out = Path(out_path)
    if layout is not None:
        out = out.with_name(f"{out.stem}-{snapshot_suffix(layout, canvas)}{out.suffix}")
    return publish_png(canvas, out)


def publish_png(image, out_path):
    """原子发布整张图，防止读取并发写入的半张 PNG。"""
    out = Path(out_path)
    out.parent.mkdir(parents=True, exist_ok=True)
    # 同一路径的并发请求只发布完整 PNG，失败时撤去本次临时文件。
    with tempfile.NamedTemporaryFile(dir=out.parent, delete=False) as stream:
        tmp = Path(stream.name)
        try:
            image.save(stream, format="PNG", compress_level=1)
            stream.flush()
            tmp.replace(out)
        finally:
            tmp.unlink(missing_ok=True)
    return out
