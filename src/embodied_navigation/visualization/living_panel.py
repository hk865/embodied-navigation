"""私有复核画面。右侧传感器来自原包，左侧重放机位与地图来自同一物理步。"""

from __future__ import annotations

from functools import lru_cache
import math

import numpy as np


SIZE = (1920, 1080)
INK = "#0d151f"
CARD = "#172536"
RULE = "#324254"
SOLID = "#f3f7fa"
DIM = "#aac0cf"
MINT = "#54e5c2"
GOLD = "#ffca71"
RED = "#ff806d"
VIOLET = "#b8b0ff"

EPISODES = {
    "living_patrol_full_loop": "街区环线巡逻",
    "gauntlet_crowd_reactivity": "高密度人机交会",
    "calm_bustling_negative_control": "日常负对照",
}
TYPES = {"critical_medical": ("急救", RED), "actionable_removal": ("移取", RED),
         "actionable_hazard": ("障碍", RED), "hard_negative_benign": ("日常", MINT),
         "social_interaction": ("互动", GOLD)}
ACTIONS = {
    "person_fall": "行人跌倒", "third_party_pickup": "第三人取包", "box_drop": "货箱落地",
    "left_bag": "主人空手离开", "own_pickup": "本人取回包裹", "own_place": "长椅放包",
    "blind_cut_in": "低头横穿", "social_startle_penalty": "受惊闪避", "block": "好奇靠近",
    "shoe": "俯身系鞋带", "pick_self": "拾起随身物品", "chat": "同行交谈", "rest": "落座休息",
    "greet": "招手问候", "crossing": "通过斑马线", "photo": "停下拍照", "yield": "侧身让行",
    "inspect": "驻足端详", "rubberneck": "转头张望", "approach_aid": "前往查看",
    "kneel_check": "俯身查看", "beckon": "招手求助", "watch_circle": "围观", "form_circle": "聚集",
    "queue_wait": "排队等候", "seated": "坐下休息", "phone_wait": "低头看手机", "browse": "驻足观看",
}


@lru_cache(maxsize=20)
def _typeface(size, bold, numeric):
    from PIL import ImageFont

    if numeric:
        return ImageFont.truetype("DejaVuSansMono-Bold.ttf", size)
    return ImageFont.truetype("NotoSansCJK-Bold.ttc" if bold else "NotoSansCJK-Regular.ttc", size, index=2)


def _text(draw, xy, message, size, fill=SOLID, *, bold=False, right=False, numeric=False):
    draw.text(xy, message, font=_typeface(size, bold, numeric), anchor="rm" if right else "lm", fill=fill)


def laser_view(points, size=292):
    """原始 OS1 单圈点在惯导系水平投影，前方朝上，左侧朝左，保留运动畸变。"""
    import cv2

    half = size // 2
    scale = size / 24.
    board = np.full((size, size, 3), [16, 30, 43], dtype=np.uint8)
    for k in (1, 2, 3):
        cv2.circle(board, (half, half), round(k * 4 * scale), (50, 70, 84), 1, cv2.LINE_AA)
    cv2.line(board, (half, 0), (half, size), (45, 66, 81), 1)
    cv2.line(board, (0, half), (size, half), (45, 66, 81), 1)
    uv = np.rint(half - points[:, [1, 0]] * scale).astype(int)
    inside = ((uv >= 0) & (uv < size)).all(axis=1)
    z = np.clip((points[inside, 2] + .72) * 106., 1., 255.).astype(np.uint8)
    field = np.zeros((size, size), dtype=np.uint8)
    u, v = uv[inside].T
    np.maximum.at(field, (v, u), z)
    field = cv2.dilate(field, np.ones((2, 2), np.uint8))
    palette = cv2.applyColorMap(field, cv2.COLORMAP_VIRIDIS)[:, :, ::-1]
    board[field > 0] = palette[field > 0]
    cv2.fillConvexPoly(board, np.array([[half, half-8], [half+5, half+5], [half-5, half+5]]),
                       (255, 251, 230), lineType=cv2.LINE_AA)
    return board


class MapPanel:
    """在世界平面画已经走过的轨迹。刻度和底图由本次冻结布场确定。"""

    def __init__(self, layout, facts):
        from PIL import Image, ImageDraw

        area = np.asarray(layout["bounds"]).reshape(2, 2)
        self.center = area.mean(axis=0)
        self.scale = float((np.array([494, 196]) / (area[1] - area[0])).min())
        self.background = Image.new("RGB", (540, 222), CARD)
        draw = ImageDraw.Draw(self.background)
        for axis in range(2):
            for pos in np.arange(-40, 41, 5):
                points = np.array([[pos, -80], [pos, 80]])
                draw.line(self.xy(points if axis == 0 else points[:, ::-1]), fill="#203144")
        for box in facts["obstacles"]:
            endpoints = self.xy(np.asarray(box)[:, :2])
            (x1, y2), (x2, y1) = endpoints
            draw.rectangle((x1, y1, x2, y2), fill=RULE)
        draw.line([(12, 200), (12+round(3*self.scale), 200)], fill=DIM, width=3)
        _text(draw, (12, 181), "3 m", 15, DIM)

    def xy(self, points):
        out = np.rint((np.asarray(points) - self.center) * [self.scale, -self.scale] + [270, 111])
        return list(map(tuple, out.astype(int).tolist()))

    def draw(self, path, residents, active, yaw):
        from PIL import ImageDraw

        tile = self.background.copy()
        pen = ImageDraw.Draw(tile)
        positions = self.xy(path)
        pen.line(positions, fill=MINT, width=3)
        for j, (u, v) in enumerate(self.xy(residents)):
            color = GOLD if j == active else VIOLET
            r = 5 if j == active else 3
            if j == active:
                pen.ellipse((u-10, v-10, u+10, v+10), outline=color, width=2)
            pen.ellipse((u-r, v-r, u+r, v+r), fill=color)
        x, y = positions[-1]
        arrow = [(x + r * math.cos(yaw + a), y - r * math.sin(yaw + a))
                 for r, a in [(13., 0.), (9., 2.5), (9., -2.5)]]
        pen.polygon(arrow, fill=MINT, outline=INK)
        return tile


def _current(events, selected, frame_s):
    if selected >= 0:
        row = events[selected]
        if row["physical_onset_s"] <= frame_s + 1e-8:
            return row
    return None


def _notes(row, labels, seconds, revisits):
    if row is None:
        for visit in revisits:
            returned = visit["returned_s"]
            cleared = visit["first_verified_clear_s"]
            if cleared is not None and cleared <= seconds < cleared + 4.:
                detail = f"前视见包 {visit['first_bag_visible_s']:.2f} s     原位已空 {cleared:.2f} s"
                return "重访", "长椅包裹已移走", detail, GOLD
            occupied = visit.get("first_verified_occupied_s")
            if occupied is not None and occupied <= seconds < occupied + 4.:
                detail = f"前视见包 {visit['first_bag_visible_s']:.2f} s     原位再见 {occupied:.2f} s"
                return "重访", "长椅包裹仍在", detail, GOLD
            if returned is not None and returned <= seconds < returned + 3.:
                first = visit["first_bag_visible_s"]
                if first is None or first >= returned:
                    view = visit.get("independent_return_evidence")
                    detail = "首访未看清包裹，无法判断变化"
                    if view and view["sim_time_s"] <= seconds:
                        now = "座面为空" if view["basis"] == "clear_pixels" else "座面有包"
                        detail = f"本次{now}，首访证据不足，无法判断变化"
                else:
                    detail = "首访见过包裹，本次尚待核实座面"
                return "重访", "再次靠近长椅", detail, GOLD
        active = [k for k in ("kneel_check", "beckon", "watch_circle", "greet", "chat", "seated",
                              "shoe", "crossing", "yield", "block", "inspect", "phone_wait") if k in labels]
        title = "  ·  ".join(ACTIONS[k] for k in active[:3]) or "沿街活动"
        return "全场", title, "同步记录居民状态，前视画面仅来自原始相机", DIM
    name = row["kind"]
    tag, accent = TYPES[row["ground_truth_category"]]
    title = ACTIONS[name]
    if name in ("third_party_pickup", "own_pickup") and row.get("departure_s") and seconds >= row["departure_s"]:
        title += "  /  携包离开"
    if name == "block" and labels[row["index"]] == "inspect":
        title += "  /  驻足端详"
    if name == "person_fall":
        if seconds >= row["end_s"]:
            title += "  /  " + row["outcome"]
        elif "beckon" in labels:
            title += "  /  旁人招手"
        elif "kneel_check" in labels:
            title += "  /  旁人查看"
    seen = row.get("first_unoccluded_visible_s")
    partial = row.get("first_target_visible_s")
    if seen is not None and seen <= seconds + 1e-8:
        hint = f"前视首见 {seen:.2f} s"
    elif partial is not None and partial <= seconds + 1e-8:
        hint = f"局部可见 {partial:.2f} s  ·  诊断证据不足"
    else:
        hint = "前视尚无可见证据"
    detail = f"人物 {row['index']:02d}     生效 {row['physical_onset_s']:.2f} s     {hint}"
    return tag, title, detail, accent


def _peak(channel):
    offsets = channel["peak_offsets_ms"]
    if 1 <= len(offsets) <= 2:
        return "/".join(map(str, offsets)) + " ms"
    return "多峰" if offsets else "无证据"


class ReviewPanel:
    def __init__(self, frames, layout, facts, plan, events, sight, summary, startles):
        from PIL import Image, ImageDraw

        self.layout_map = MapPanel(layout, facts)
        self.frames, self.events, self.sight = frames, events, sight
        self.robot = frames["robot"]
        self.revisits = summary["revisit"]
        self.contact_times = np.sort([p["first_s"] for p in summary["contacts"]["episodes"]])
        self.startles = np.sort(startles)
        self.template = Image.new("RGB", SIZE, INK)
        draw = ImageDraw.Draw(self.template)
        draw.rectangle((24, 20, 30, 60), fill=MINT)
        _text(draw, (47, 38), "Go2  /  " + EPISODES[plan["episode"]], 32, bold=True)
        scene = "开放街区" if plan["stage"] == "urbanverse" else "医院大厅"
        _text(draw, (443, 39), f"{scene}    ·    {plan['population']} 名居民    ·    10 Hz    ·    私有复核", 20, DIM)
        phase = summary["phase"]
        _text(draw, (1272, 39), f"几何峰值    深度 {_peak(phase['depth'])}    雷达 {_peak(phase['lidar'])}",
              17, DIM, right=True)
        _text(draw, (1296, 40), "原生传感器", 24, MINT, bold=True)
        _text(draw, (1296, 716), "轴向深度", 21, bold=True)
        _text(draw, (1588, 716), "0.5 至 50 m", 17, DIM, right=True)
        _text(draw, (1604, 716), "OS1   /   32 线", 21, bold=True)
        _text(draw, (1896, 716), "每环 4 m", 17, DIM, right=True)
        _text(draw, (1296, 1053), "暖近冷远    暗色为无效深度", 17, DIM)
        _text(draw, (1604, 1053), "前方朝上    单圈 100 ms", 17, DIM)
        _text(draw, (24, 818), "实测轨迹", 20, bold=True)
        for x, title, color in [(204, "Go2", MINT), (304, "居民", VIOLET), (406, "镜头人物", GOLD)]:
            draw.ellipse((x, 812, x+11, 823), fill=color)
            _text(draw, (x+19, 817), title, 17, DIM)
        draw.line((590, 919, 1272, 919), fill=RULE, width=2)
        for x, title in [(590, "包络净空下界"), (779, "匀速 TTC"), (961, "非地面碰撞"), (1143, "受惊")]:
            _text(draw, (x, 955), title, 19, DIM)

    def compose(self, shot, spectator, rgb, meters, points):
        from PIL import Image, ImageDraw
        from .street_monitor import depth_colors

        image = self.template.copy()
        draw = ImageDraw.Draw(image)
        i, idx = shot["index"], shot["event"]
        sec = float(self.frames["times"][i])
        current = _current(self.events, idx, sec)
        label = "旁观镜头" if idx >= 0 else "跟拍镜头"
        image.paste(Image.fromarray(spectator), (24, 84))
        draw.rectangle((42, 102, 327, 146), fill=INK)
        _text(draw, (55, 123), label + "   /   实测姿态复播", 20, bold=True)
        image.paste(Image.fromarray(rgb).resize((600, 600), Image.Resampling.BILINEAR), (1296, 84))
        depth = depth_colors(meters, ~np.isfinite(meters))[:, :, ::-1]
        image.paste(Image.fromarray(depth).resize((292, 292), Image.Resampling.BILINEAR), (1296, 740))
        image.paste(Image.fromarray(laser_view(points)), (1604, 740))
        _text(draw, (1894, 39), f"T+ {sec:07.3f} s", 30, right=True, numeric=True)
        row = self.events[idx] if idx >= 0 else None
        actor = row["index"] if row else -1
        x, y, z, w = self.robot[i, 3:]
        yaw = math.atan2(2*(w*z+x*y), 1.-2*(y*y+z*z))
        image.paste(self.layout_map.draw(self.robot[:i+1, :2], self.frames["root"][i, :, :2], actor, yaw), (24, 838))
        tag, title, detail, color = _notes(current, self.frames["labels"][i], sec, self.revisits)
        draw.rounded_rectangle((590, 804, 664, 848), 8, fill=color)
        _text(draw, (605, 825), tag, 22, INK, bold=True)
        _text(draw, (684, 825), title, 28, bold=True)
        _text(draw, (590, 879), detail, 21, DIM)
        gap = self.sight["clearance_m"][i]
        ttc = self.sight["ttc_s"][i]
        count = int(np.searchsorted(self.contact_times, sec, side="right"))
        startles = int(np.searchsorted(self.startles, sec, side="right"))
        text = f"{ttc:.2f} s" if np.isfinite(ttc) else "—"
        if ttc > 999.99 and np.isfinite(ttc):
            text = ">999 s"
        _text(draw, (590, 1011), f"{gap:.2f} m", 30, RED if gap < .15 else SOLID, numeric=True)
        _text(draw, (779, 1011), text, 30, RED if ttc < 1.2 else SOLID, numeric=True)
        _text(draw, (961, 1011), str(count), 30, RED if count else SOLID, numeric=True)
        _text(draw, (1143, 1011), str(startles), 30, GOLD if startles else SOLID, numeric=True)
        return image


# 公开导出面板文案与峰值格式化入口，避免单测跨文件引用私有符号。
notes = _notes
peak = _peak
