"""把前视原图和机身坐标系占据切片并排显示。渲染标记不写回栅格。"""

import numpy as np
from scipy.ndimage import zoom


PANEL = 384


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
    palette = np.array([[32, 43, 57], [111, 200, 183], [255, 171, 76]], np.uint8)
    right = panel[:, PANEL:]
    right[:] = palette[cells + 1].repeat(2, axis=0).repeat(2, axis=1)
    dy, dx = np.ogrid[:PANEL, :PANEL]
    dx, dy = dx + 0.5 - PANEL / 2, dy + 0.5 - PANEL / 2
    radius_m = np.hypot(dx, dy) * resolution_m / 2
    ticks = ((radius_m + 0.02) % 2 < 0.04) & (radius_m < 9) & (right[:, :, 0] == palette[0, 0])
    right[ticks] = [61, 77, 94]
    right[(dy <= 6) & (dy >= -10) & (np.abs(dx) < (dy + 11) * 0.46)] = [250, 251, 255]
    return panel
