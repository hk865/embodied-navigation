"""保持每个面内的采样不变，将相近颜色的图块排在一起降低多级纹理过滤的串色。"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file


def morton(values):
    """逐位交织各维，用同样的顺序遍历颜色空间和图像空间。"""
    result = np.zeros(len(values), np.uint64)
    for axis, val in enumerate(values.T):
        bits = val.astype(np.uint64)
        for shift in range(int(bits.max()).bit_length()):
            result |= ((bits >> shift) & 1) << (shift*values.shape[1]+axis)
    return result


def rearrange(image, uv):
    """重排相似颜色的图块并同步更新纹理坐标。"""
    dims = np.array(image.shape[1::-1])
    pixels = uv*dims
    start = (pixels[:, 0]-1.5).round().astype(int)
    size = (pixels[:, 1, 0]-pixels[:, 0, 0]).round().astype(int)+3
    output = np.zeros_like(image)
    new_uv = pixels.copy()
    for n in np.unique(size):
        ids = np.flatnonzero(size == n)
        origin = start[ids]
        v, u = np.indices((n, n))
        colors = np.empty((len(ids), 3), np.uint8)
        for first in range(0, len(ids), 4096):
            x, y = origin[first:first+4096].T
            block = image[y[:, None, None]+v, x[:, None, None]+u]
            colors[first:first+len(x)] = block.mean((1, 2)).round()
        src = np.argsort(morton(colors), kind="stable")
        dst = np.argsort(morton(origin//n), kind="stable")
        new_uv[ids[src]] += (origin[dst]-origin[src])[:, None]
        for first in range(0, len(ids), 4096):
            x, y = origin[src[first:first+4096]].T
            a, b = origin[dst[first:first+4096]].T
            output[b[:, None, None]+v, a[:, None, None]+u] = image[y[:, None, None]+v, x[:, None, None]+u]
    return output, (new_uv/dims).astype(np.float32)


def repack(src, dst):
    """重写图集与网格索引，保持面内采样位置不变。"""
    meta = load_json(src/"atlas.json")
    image = cv2.imread(str(src/"atlas.png"))
    uv = np.load(src/"uv.npy")
    out, new_uv = rearrange(image, uv)
    dst.mkdir(parents=True, exist_ok=False)
    if not cv2.imwrite(str(dst/"atlas.png"), out, [cv2.IMWRITE_PNG_COMPRESSION, 3]):
        raise IOError("写入纹理失败")
    np.save(dst/"uv.npy", new_uv)
    atomic_write_json(dst/"atlas.json", dict(**meta, ordering="rgb_morton", source=sha256_file(src/"atlas.png")),
                      indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    repack(args.source, args.out)
