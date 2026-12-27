"""街角采集的只读调试面板。俯视图和世界轨迹只供人工检查。"""

from collections import defaultdict, deque
from functools import lru_cache

import cv2
import numpy as np
from PIL import Image, ImageDraw, ImageFont

from embodied_navigation.common.geometry import PinholeCamera, transform_points
from embodied_navigation.simulation.street.recording import decode_bgra, decode_depth


# 图像和调色板均采用 OpenCV 的蓝、绿、红通道顺序。
_INK = (30, 23, 15)
_WHITE = (252, 248, 235)
_MINT = (181, 229, 93)
_GOLD = (78, 193, 255)
_ACTORS = {
    "rig": ("传感器", _MINT),
    "forward": ("行人甲", (255, 207, 72)),
    "opposing": ("行人乙", (255, 155, 246)),
    "car": ("临停车", _GOLD),
}
_WINDOW = "StreetMonitor"
_HEADER = 42


@lru_cache(maxsize=4)
def _font(size):
    """按文件名查找系统中文字库，优先使用简体字形。"""
    for name in ("NotoSansCJK-Medium.ttc", "NotoSansCJK-Regular.ttc"):
        try:
            return ImageFont.truetype(name, size, index=2)
        except OSError:
            continue
    return ImageFont.truetype("DroidSansFallbackFull.ttf", size)


@lru_cache(maxsize=128)
def _tag(text, color=_WHITE, size=18):
    """仅在文字小块上绘制，减少每帧大图的格式转换。"""
    font = _font(size)
    left, top, right, bottom = font.getbbox(text)
    tile = Image.new("RGB", (right - left + 16, bottom - top + 10), _INK[::-1])
    ImageDraw.Draw(tile).text((8 - left, 5 - top), text, fill=color[::-1], font=font)
    return cv2.cvtColor(np.asarray(tile), cv2.COLOR_RGB2BGR)


def _paste(image, tile, x, y):
    h, w = tile.shape[:2]
    image[y:y + h, x:x + w] = tile


def _header(panel, title, status, color=_MINT):
    panel[:_HEADER, 0:4] = color
    for tile, align_right in ((_tag(title, size=20), False), (_tag(status, color), True)):
        x = panel.shape[1] - tile.shape[1] - 10 if align_right else 12
        _paste(panel, tile, x, (_HEADER - tile.shape[0]) // 2)


def _fit(panel, image):
    """保持采集画幅比例，标题区不覆盖传感器像素。"""
    area = panel[_HEADER:]
    h, w = image.shape[:2]
    scale = min(area.shape[1] / w, area.shape[0] / h)
    width, height = round(w * scale), round(h * scale)
    x, y = (area.shape[1] - width) // 2, (area.shape[0] - height) // 2
    view = area[y:y + height, x:x + width]
    cv2.resize(image, (width, height), dst=view, interpolation=cv2.INTER_LINEAR)
    return view


def _bgr(image):
    return cv2.cvtColor(decode_bgra(image), cv2.COLOR_BGRA2BGR)


def _depth_colors(depth):
    """在近场保留更多色阶，远处无回波的天空单独置暗。"""
    meters = decode_depth(depth)
    return depth_colors(meters, meters >= 999.9)


def depth_colors(meters, missing):
    """彩深调试共用对数色标，仿真器各自提供量程外的无效像素。"""
    invalid = missing | ~np.isfinite(meters) | (meters <= 0)
    meters = np.where(invalid, 50.0, meters)
    values = np.log(np.clip(meters, 0.5, 50.0) / 0.5) / np.log(100.0)
    colors = cv2.applyColorMap(((1 - values) * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    colors[invalid] = _INK
    return colors


def _place_names(view, visible):
    """先保留所有实体中心位置，再依次尝试互不重叠的标注位置。"""
    height, width = view.shape[:2]
    occupied = [(x - 12, y - 12, x + 12, y + 12) for x, y in visible.values()]
    for key, (x, y) in visible.items():
        name, color = _ACTORS[key]
        tile = _tag(name, color, 16)
        h, w = tile.shape[:2]
        for gap in (18, 50, 82):
            candidates = ((x + gap, y - h - gap), (x - w - gap, y + gap),
                          (x + gap, y + gap), (x - w - gap, y - h - gap))
            for u, v in candidates:
                if u < 0 or v < 0 or u + w > width or v + h > height:
                    continue
                if any(u < r and u + w > l and v < b and v + h > t for l, t, r, b in occupied):
                    continue
                end = (u if u > x else u + w, v + h if v < y else v)
                cv2.line(view, (x, y), end, color, 1, cv2.LINE_AA)
                _paste(view, tile, u, v)
                occupied.append((u - 3, v - 3, u + w + 3, v + h + 3))
                break
            else:
                continue
            break
    for key, xy in visible.items():
        cv2.circle(view, xy, 7, _INK, -1, cv2.LINE_AA)
        cv2.circle(view, xy, 5, _ACTORS[key][1], -1, cv2.LINE_AA)


def _lidar_view(panel, lidar):
    """雷达自身坐标系前向朝上、右向朝右，颜色只表示相对高度。"""
    view = panel[_HEADER:]
    h, w = view.shape[:2]
    center = (w // 2, h // 2)
    pixels_per_m = 11
    for radius in range(5, 46, 5):
        cv2.circle(view, center, radius * pixels_per_m, (60, 49, 39), 1, cv2.LINE_AA)
    cv2.arrowedLine(view, center, (center[0], 12), (107, 91, 74), 1, tipLength=0.035)
    points = np.frombuffer(lidar.raw_data, np.float32).reshape(-1, 4)
    uv = np.rint(points[:, [1, 0]] * [pixels_per_m, -pixels_per_m] + center).astype(np.int32)
    mask = (uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)
    u, v = uv[mask].T
    field = np.zeros((h, w), dtype=np.uint8)
    field[v, u] = np.clip((points[mask, 2] + 1.5) * 63.75, 1, 255).astype(np.uint8)
    field = cv2.dilate(field, np.ones((2, 2), np.uint8))
    cv2.copyTo(cv2.applyColorMap(field, cv2.COLORMAP_VIRIDIS), field, view)
    cv2.circle(view, center, 4, _WHITE, -1, cv2.LINE_AA)
    _header(panel, "激光雷达   /   前方朝上 · 每环 5 米", f"相对高程 −1.5 至 2.5 米    窗内 {len(u):,} / {len(points):,} 点")


class StreetMonitor:
    """维护独立的轨迹缓存，返回供人查看或存档的四画面拼图。"""

    def __init__(self, show: bool):
        self.show = show
        self._window_open = False
        self._trails = defaultdict(lambda: deque(maxlen=600))

    def _overhead(self, panel, overhead, actors):
        view = _fit(panel, _bgr(overhead))
        h, w = view.shape[:2]
        f = w / (2 * np.tan(np.deg2rad(overhead.fov) / 2))
        camera = PinholeCamera(f, f, w / 2, h / 2)
        inverse = np.asarray(overhead.transform.get_inverse_matrix())
        visible = {}
        for key, xyz in actors.items():
            trail = self._trails[key]
            trail.append(tuple(xyz))
            # 每帧用当前相机重投影完整轨迹。虚幻引擎坐标前、右、上转到光学右、下、前。
            local = transform_points(inverse, np.asarray(trail))
            optical = local[:, [1, 2, 0]] * [1, -1, 1]
            ahead = optical[:, 2] > 0.01
            path = np.rint(camera.project(optical[ahead])).astype(np.int32)
            if not len(path):
                continue
            cv2.polylines(view, [path], False, _INK, 5, cv2.LINE_AA)
            cv2.polylines(view, [path], False, _ACTORS[key][1], 3, cv2.LINE_AA)
            x, y = path[-1]
            if ahead[-1] and 0 <= x < w and 0 <= y < h:
                visible[key] = (int(x), int(y))
        _place_names(view, visible)

    def update(self, rgb, overhead, depth, lidar, actors, elapsed_s, departure_s) -> np.ndarray:
        """合成 1920×1080 蓝绿红通道画面。事件提示表示脚本时刻，不代表已观测到车辆移动。"""
        canvas = np.full((1080, 1920, 3), _INK, dtype=np.uint8)
        front, top = canvas[:540, :960], canvas[:540, 960:]
        depth_panel, laser = canvas[540:, :960], canvas[540:, 960:]
        _fit(front, _bgr(rgb))
        _header(front, "街角采集   /   前视彩色", f"仿真 {elapsed_s:06.2f} 秒    帧 {rgb.frame}")
        self._overhead(top, overhead, actors)
        triggered = elapsed_s >= departure_s
        status = "起步指令已触发" if triggered else f"距起步指令 {departure_s - elapsed_s:.2f} 秒"
        _header(top, "俯视轨迹   /   真值仅供调试", status, _GOLD if triggered else _MINT)
        _fit(depth_panel, _depth_colors(depth))
        _header(depth_panel, "前视深度   /   近暖远冷", "对数色阶    0.5 至 50 米")
        _lidar_view(laser, lidar)
        if self.show:
            cv2.imshow(_WINDOW, canvas)
            self._window_open = True
            if cv2.waitKey(1) & 0xFF == ord("q"):
                raise KeyboardInterrupt
        return canvas

    def close(self):
        if self._window_open:
            cv2.destroyWindow(_WINDOW)
            self._window_open = False
