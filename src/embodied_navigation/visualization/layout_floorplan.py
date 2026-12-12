"""在全局及机器人局部图上绘制同一版实测结构和定向家具。"""

from __future__ import annotations

from dataclasses import asdict
import hashlib
import json
import math

from PIL import Image, ImageDraw

ROOM_COLORS = ("#526782", "#456a64", "#736447", "#675572", "#4b6876", "#725852")


def visible_floor(layout, robot_xyz):
    room = layout.room_at(robot_xyz)
    if room is not None:
        return room.floor_id
    robot_z = robot_xyz[2]
    floors = [f for f in layout.floors if f.z_m <= robot_z + 0.12]
    return max(floors, key=lambda f: f.z_m).floor_id if floors else None


def layout_bounds(layout, floor_id):
    for r in layout.rooms:
        if r.floor_id == floor_id:
            yield from r.outer_xy
    for w in layout.walls:
        if w.floor_id == floor_id:
            yield w.start_xy
            yield w.end_xy
    for obj in layout.objects:
        if obj.floor_id == floor_id:
            yield from obj.footprint_xy
    for s in layout.support_surfaces:
        if s.floor_id == floor_id:
            yield from (p[:2] for p in s.face.outer_xyz)
    for stair in layout.stairs:
        if stair.floor_id == floor_id:
            for tread in stair.treads:
                yield from (p[:2] for p in tread.outer_xyz)


def snapshot_suffix(view, image):
    """将切片身份和画面一起寻址，同版不同姿态或缩放的附件可并存。"""
    h = hashlib.sha256(json.dumps(asdict(view.snapshot_key), sort_keys=True).encode())
    h.update(str(image.size).encode())
    h.update(image.tobytes())
    return h.hexdigest()[:24]


def _line_arrow(draw, start, end, color, dashed=False):
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    if length < 1:
        return
    dx, dy = dx / length, dy / length
    if dashed:
        for i in range(0, math.ceil(length), 6):
            j = min(i + 3, length)
            draw.line((start[0]+dx*i, start[1]+dy*i, start[0]+dx*j, start[1]+dy*j), fill=color, width=2)
    else:
        draw.line((start, end), fill=color, width=2)
    x, y = end
    draw.polygon((end, (x-5*dx+3*dy, y-5*dy-3*dx), (x-5*dx-3*dy, y-5*dy+3*dx)), fill=color)


def draw_layout(plot, pixel, view, floor_id, font):
    """保留内孔原像素，门洞截面和箭头均使用当前图的米制投影。"""
    draw = ImageDraw.Draw(plot)
    for room in view.rooms:
        if room.floor_id != floor_id:
            continue
        mask = Image.new("1", plot.size)
        pen = ImageDraw.Draw(mask)
        pen.polygon([pixel(*p) for p in room.outer_xy], fill=1)
        for hole in room.holes_xy:
            pen.polygon([pixel(*p) for p in hole], fill=0)
        color = ROOM_COLORS[sum(room.room_id.encode()) % len(ROOM_COLORS)]
        plot.paste(color, (0, 0, *plot.size), mask)
        if room.standing_xyz:
            draw.text(pixel(*room.standing_xyz[0][:2]), room.room_id, font=font, fill="white")
    for wall in view.walls:
        if wall.floor_id == floor_id:
            draw.line((pixel(*wall.start_xy), pixel(*wall.end_xy)), fill="#121922", width=4)
    for obj in view.objects:
        if obj.floor_id == floor_id and len(obj.footprint_xy) >= 3:
            draw.polygon([pixel(*p) for p in obj.footprint_xy], fill="#856b49", outline="#f1c881")
    for s in view.support_surfaces:
        if s.floor_id == floor_id:
            ring = [pixel(*p[:2]) for p in s.face.outer_xyz]
            if ring:
                draw.line(ring + ring[:1], fill="#f4d09d")
    for stair in view.stairs:
        if stair.floor_id != floor_id or not stair.treads:
            continue
        centers = []
        for tread in stair.treads:
            ring = [pixel(*p[:2]) for p in tread.outer_xyz]
            if ring:
                draw.polygon(ring, outline="#e5a3ed")
                centers.append(tuple(sum(p[i] for p in ring) / len(ring) for i in (0, 1)))
        if len(centers) >= 2:
            _line_arrow(draw, centers[0], centers[-1], "#edb7ff")
            draw.text(centers[0], "-", font=font, fill="white")
            draw.text(centers[-1], "+", font=font, fill="white")
    for door in view.doors:
        if door.floor_id != floor_id:
            continue
        x, y = door.center_xy
        nx, ny = door.normal_xy
        h = door.width_m * 0.5
        draw.line((pixel(x-ny*h, y+nx*h), pixel(x+ny*h, y-nx*h)), fill="#8ed5ce", width=2)
        start = pixel(x, y)
        if door.to_room is None:
            _line_arrow(draw, start, pixel(x+0.65*nx, y+0.65*ny), "#fff1a3", dashed=True)
        draw.text((start[0]+2, start[1]+2), door.doorway_id, font=font, fill="white")
