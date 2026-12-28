"""把前视原图和机身坐标系占据切片并排显示。渲染标记不写回栅格。"""

import numpy as np
from scipy.ndimage import zoom

from embodied_navigation.perception.street import GRID_SIDE, StreetMeasurement, local_slice


PANEL = 2 * GRID_SIDE
PALETTE = np.array([[32, 43, 57], [111, 200, 183], [255, 171, 76]], np.uint8)


def front_and_bev(rgb, cells, resolution_m):
    """保留整个前视视场，右图朝上为前、朝左为左，中心标记只表示朝向。"""
    if rgb.dtype != np.uint8 or rgb.ndim != 3 or rgb.shape[2] != 3 or min(rgb.shape[:2]) < 1:
        raise ValueError("前视图必须是三通道八位彩色图")
    panel = np.full((PANEL, 2 * PANEL, 3), [16, 22, 32], dtype=np.uint8)
    factor = PANEL / max(rgb.shape[:2])
    front = zoom(rgb, (factor, factor, 1), order=1)
    h, w = front.shape[:2]
    y, x = (PANEL - h) // 2, (PANEL - w) // 2
    panel[y:y+h, x:x+w] = front
    # 原始格值依次为未知、实测地面、实测障碍。
    right = panel[:, PANEL:]
    right[:] = PALETTE[cells + 1].repeat(2, axis=0).repeat(2, axis=1)
    dy, dx = np.ogrid[:PANEL, :PANEL]
    dx, dy = dx + 0.5 - PANEL / 2, dy + 0.5 - PANEL / 2
    radius_m = np.hypot(dx, dy) * resolution_m / 2
    ticks = ((radius_m + 0.02) % 2 < 0.04) & (radius_m < 9) & (right[:, :, 0] == PALETTE[0, 0])
    right[ticks] = [61, 77, 94]
    right[(dy <= 6) & (dy >= -10) & (np.abs(dx) < (dy + 11) * 0.46)] = [250, 251, 255]
    return panel


def near_field_view(cells, resolution_m):
    """人审用三倍近景。每米一圈，原格最近邻放大，刻度和朝向仅落在未知格。"""
    middle, half = GRID_SIDE // 2, GRID_SIDE // 6
    local = cells[middle-half:middle+half, middle-half:middle+half]
    enlarged = local.repeat(6, axis=0).repeat(6, axis=1)
    image = PALETTE[enlarged + 1]
    line = np.arange(PANEL) + .5 - PANEL/2
    x, y = line[None], line[:, None]
    radius = np.hypot(x, y) * resolution_m / 6
    tick = (np.abs(radius - np.rint(radius)) < resolution_m / 6) & (radius < 3.5)
    image[tick & (enlarged < 0)] = [76, 96, 110]
    arrow = (y <= 8) & (y >= -14) & (np.abs(x) < (y + 15)*.46)
    image[arrow & (enlarged < 0)] = [250, 251, 255]
    return image


def observation_packet(measurement: StreetMeasurement):
    """两个只读入口共用相同观测视图，不携带运动或世界引用。"""
    scale = 0.10
    cells = local_slice(measurement.xyz_m, measurement.up_body, scale)
    return dict(stamp_ns=int(measurement.stamp_ns), color_sensor=measurement.rgb8.copy(),
                local_occupancy=cells, resolution_m=scale,
                front_bev_rgb=front_and_bev(measurement.rgb8, cells, scale))
