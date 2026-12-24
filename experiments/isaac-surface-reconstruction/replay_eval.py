"""在曾经留出的机位核查重建 USD 经 Isaac 重新加载后的像素和几何。"""

import argparse
from pathlib import Path

import cv2
import numpy as np

from embodied_navigation.common.runtime_io import load_json, sha256_file, atomic_write_json
from appearance_eval import quality
from assessment import HeldOut


class Native:
    """按留出机位索引读取重载场景的渲染记录。"""
    def __init__(self, root, held):
        self.root = root
        self.index = {np.asarray(t).tobytes(): k for k, t in held.poses.items()}

    def image(self, pose):
        """获取指定位姿下的重载图像和深度结果。"""
        key = self.index[pose.tobytes()]
        color = cv2.imread(str(self.root/(key+".png")))[:, :, ::-1].astype(np.float32)/255.
        z = cv2.imread(str(self.root/(key+"_z.png")), -1).astype(np.float32)*.001
        return color, z, (z > 0).astype(np.float32)


def check(run, name, capture=None, asset=None):
    """核验重建场景重新加载后的像素、几何与独立物件。"""
    asset = asset or run/"delivery"/name
    replay = run/"replay"/name
    capture = capture or run/"captures"/name.split("_")[0]
    held = HeldOut(capture, 1)
    receipt = load_json(replay/"receipt.json")
    if (receipt["usd"] != sha256_file(asset/receipt.get("stage", "scene.usdc"))
            or receipt.get("geometry", receipt["usd"]) != sha256_file(asset/"scene.usdc")
            or receipt["atlas"] != sha256_file(asset/"atlas.png")):
        raise ValueError("回放记录与资产不匹配")
    frame = {d["key"]: d for d in receipt["frames"]}
    origin = load_json(asset/"scene.json")["origin"]
    for key, t in held.poses.items():
        pose = np.asarray(t)
        pose[:3, 3] -= origin
        if not np.allclose(np.asarray(frame[key]["camera"]).T, pose @ np.diag([1, -1, -1, 1]), atol=1.e-5, rtol=0.):
            raise ValueError(f"留出相机校验失败 {key}")
    result = quality(held, Native(replay, held), None)
    result["receipt"] = sha256_file(replay/"receipt.json")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("scenes", nargs="+")
    parser.add_argument("--capture", type=Path, help="复用同一资产，在另一次独立采集的机位评分")
    parser.add_argument("--asset", type=Path, help="与回放记录匹配的原始资产目录")
    args = parser.parse_args()
    cv2.setNumThreads(2)
    for name in args.scenes:
        result = check(args.run, name, args.capture, args.asset)
        print(name, result["groups"]["all"], flush=True)
        atomic_write_json(args.run/"replay"/name/"quality.json", result, indent=2)
