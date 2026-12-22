"""用独立灰阶卡测量重建场景在 Isaac 回放时的色调响应。原始 GLB 仍使用原 sRGB。"""

import argparse
from pathlib import Path
import shutil

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter1d

from embodied_navigation.common.runtime_io import load_json, sha256_file, atomic_write_json


def card(asset, camera):
    """同一材质显示灰阶和彩色块。合法相机视锥正好覆盖整张色卡。"""
    from export_scene import write_assets

    asset.mkdir(parents=True)
    camera.mkdir(parents=True)
    w, h = 960, 720
    values = np.round(np.linspace(0, 255, 18)).astype(np.uint8)
    colors = np.stack(np.meshgrid(values, values, values, indexing="ij"), -1).reshape(-1, 3)
    palette = np.zeros((72*96, 3), np.uint8)
    palette[:len(colors)] = colors
    palette[len(colors):len(colors)+256] = np.arange(256)[:, None]
    rest = palette[len(colors)+256:]
    rest[:] = np.random.default_rng(31).integers(0, 256, size=rest.shape)
    pixels = palette.reshape(72, 96, 3).repeat(10, 0).repeat(10, 1)
    if not cv2.imwrite(str(asset/"atlas.png"), pixels[:, :, ::-1]):
        raise IOError("写入色卡失败")
    v = np.array([[-480, -360, 0], [480, -360, 0], [480, 360, 0], [-480, 360, 0]], np.float32)/604.
    f = np.array([[0, 1, 2], [0, 2, 3]], np.int32)
    uv = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], np.float32)[f]
    write_assets(v, f, uv, np.ones(2, np.int32), ["", "card"], asset, sha256_file(asset/"atlas.png"))
    pose = np.diag([1., -1., -1., 1.])
    pose[2, 3] = 1.
    atomic_write_json(camera/"training.json", dict(calibration=[w, h, 604]))
    atomic_write_json(camera/"withheld.json", {"0000": pose.tolist(), "0001": pose.tolist()})


def estimate(original, replay):
    """只用灰阶块拟合逆响应，彩色块用于独立检查通道近似。"""
    source = original[::10, ::10].reshape(-1, 3)
    measured = replay.reshape(72, 10, 96, 10, 3)[:, 3:7, :, 3:7].mean((1, 3)).reshape(-1, 3)
    n = 18**3
    response = np.maximum.accumulate(gaussian_filter1d(measured[n:n+256].mean(1), 1.25, mode="nearest"))
    if response[-1]-response[0] < 150:
        raise ValueError("色卡未对准或亮度响应异常")
    inv = np.interp(np.arange(256), response, np.arange(256)).round().astype(np.uint8)
    error = np.abs(response[source[:n]]-measured[:n])
    return inv, dict(mae=float(error.mean()), p95=float(np.percentile(error, 95)), max_level=float(response[-1]),
                     source_levels=inv.tolist())


def adapt(src, dst, table, report):
    """保留原模型几何和可独立打开的 GLB，只对渲染器实际读取的 PNG 做校准。"""
    info = load_json(src/"scene.json")
    image = cv2.imread(str(src/"atlas.png"))
    dst.mkdir(parents=True)
    for f in ("scene.glb", "scene.usdc", "surface.npz", "contact.npz", "contact.json"):
        if (src/f).is_file():
            shutil.copyfile(src/f, dst/f)
    if not cv2.imwrite(str(dst/"atlas.png"), cv2.LUT(image, table), [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise IOError("校准纹理写入失败")
    info["original_atlas"] = info["atlas"]
    info["atlas"] = sha256_file(dst/"atlas.png")
    info["isaac_response"] = report
    atomic_write_json(dst/"scene.json", info, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("assets", nargs="*")
    args = parser.parse_args()
    base = args.run/"delivery"
    if args.assets:
        rendered = args.run/"replay/chart/0001.png"
        data = cv2.imread(str(base/"chart/atlas.png"))
        lut, info = estimate(data, cv2.imread(str(rendered)))
        info["card"] = sha256_file(rendered)
        print(info["mae"], info["p95"], info["max_level"])
        for name in args.assets:
            adapt(base/name, base/(name+"_calibrated"), lut, info)
    else:
        card(base/"chart", args.run/"captures/chart")
