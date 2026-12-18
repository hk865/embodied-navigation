"""验证前轮真实点云快照并恢复每扫的激光原点。"""
import hashlib
import json
import struct
import sys
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation


def write(output, stamp, origin, world):
    output.write(struct.pack("<4dI", stamp, *origin, len(world)))
    output.write(np.asarray(world, dtype="<f8").tobytes())


def prepare(data, out):
    previous = data / "runs/livo-voxel-incremental/20261216-revisit"
    inputs = json.loads((previous / "inputs.json").read_text())
    for name, digest in inputs["files"].items():
        with (data / name).open("rb") as f:
            if hashlib.file_digest(f, "sha256").hexdigest() != digest:
                raise ValueError(f"source changed {name}")

    poses = np.loadtxt(data / next(k for k in inputs["files"] if k.endswith(".tum")))
    offset = np.array(inputs["extrinsics"]["extrinsic_T"])
    with (previous / "clouds.bin").open("rb") as src, out.open("xb") as output:
        for frame in inputs["frames"]:
            t = (frame["stamp_ns"] + frame["end_offset_ns"] * .5) * 1e-9
            p = poses[np.argmin(abs(poses[:, 0]-t))]
            origin = Rotation.from_quat(p[4:]).apply(offset) + p[1:4]
            count, = struct.unpack("<I", src.read(4))
            if count != frame["kept"] or abs(p[0]-t-frame["pose_dt_s"]) > 1e-6:
                raise ValueError("inconsistent scan")
            world = np.frombuffer(src.read(24 * count), dtype="<f8").reshape(count, 3)
            write(output, t, origin, world)
        if src.read(1):
            raise ValueError("extra scan")
    print(len(inputs["frames"]), hashlib.sha256(out.read_bytes()).hexdigest())


if __name__ == "__main__":
    prepare(*map(Path, sys.argv[1:]))
