"""在全新 Isaac 进程只打开重建 USD，验证留出相机和独立物件变换。"""

from __future__ import annotations

import argparse
from pathlib import Path
import sys
import numpy as np
from PIL import Image

from embodied_navigation.common.runtime_io import load_json, atomic_write_json, sha256_file
from capture_rig import attach_camera


def read_frame(app, optical, ann, key, camera, updates):
    """更新相机后读取同一曝光的渲染结果。"""
    optical.Set(camera)
    for _ in range(updates):
        app.update()
    # 冷启动时大场景的相机产品可能暂时返回零矩阵，等实际变换就绪再取图。
    for extra in range(120):
        view = np.asarray(ann["CameraParams"].get_data()["cameraViewTransform"]).reshape(4, 4)
        error = float(np.max(np.abs(view @ np.asarray(camera)-np.eye(4))))
        if error < 5.e-5:
            break
        app.update()
    else:
        raise ValueError(f"相机位姿不同步 {key} {error}")
    color = ann["rgb"].get_data()[:, :, :3]
    z = ann["distance_to_image_plane"].get_data().squeeze()
    valid = (z > 0) & (z < 60)
    depth = np.zeros(z.shape, dtype=np.uint16)
    depth[valid] = np.rint(z[valid]*1.e3).astype(np.uint16)
    return color, depth, dict(key=key, camera=np.asarray(camera).tolist(), error=error,
                              updates=updates+extra, pixels=int(valid.sum()),
                              mean=float(color[valid].mean()) if valid.any() else None)


def replay(app, args):
    """在独立进程重载重建场景并验证留出机位和物件变换。"""
    import carb
    import omni.usd
    import omni.timeline
    from pxr import UsdGeom, Gf, Usd

    ctx = omni.usd.get_context()
    info = load_json(args.asset/"scene.json")
    source = args.asset / args.stage
    before = sha256_file(source)
    ctx.open_stage(str(source))
    for _ in range(10):
        app.update()
    stage = ctx.get_stage()
    stage.SetEditTarget(stage.GetSessionLayer())
    paths = [str(x.GetPath()) for x in Usd.PrimRange(stage.GetDefaultPrim()) if x.IsA(UsdGeom.Mesh)]
    if len(paths) != len(info["nodes"]):
        raise ValueError("重建文件的网格节点与清单数量不匹配")
    calib = load_json(args.capture/"training.json")["calibration"]
    held = load_json(args.capture/"withheld.json")
    carb.settings.get_settings().set("/rtx/post/aa/op", 2)
    optical, product, ann = attach_camera(stage, calib, ("rgb", "distance_to_image_plane", "CameraParams"))
    timeline = omni.timeline.get_timeline_interface()
    timeline.play()
    args.out.mkdir(parents=True, exist_ok=False)
    rows = []

    def frame(key, camera, updates):
        color, depth, row = read_frame(app, optical, ann, key, camera, updates)
        Image.fromarray(color).save(args.out/(key+".png"), compress_level=2)
        Image.fromarray(depth).save(args.out/(key+"_z.png"), compress_level=2)
        rows.append(row)

    for i, (key, pose) in enumerate(held.items()):
        if i % args.stride:
            continue
        adjusted = np.array(pose)
        adjusted[:3, 3] -= info["origin"]
        camera = Gf.Matrix4d(*((adjusted @ np.diag([1., -1., -1., 1.])).T.ravel()))
        frame(key, camera, 62 if not i else 14)
        if i % 6 == 0:
            print("回读", key, rows[-1]["pixels"], rows[-1]["mean"], flush=True)
    moved = None
    if args.move:
        target = next(node for node in info["nodes"] if node["category"] == args.move)
        pos = np.array(target["pivot"])
        viewpoint = pos + np.array([.28, -.78, .53])
        focus = pos + np.array([-.095, 0., .12])
        camera = Gf.Matrix4d().SetLookAt(Gf.Vec3d(*viewpoint), Gf.Vec3d(*focus), Gf.Vec3d(0, 0, 1)).GetInverse()
        obj = UsdGeom.Xformable(stage.GetPrimAtPath("/Reconstruction/"+target["name"]))
        channel = obj.GetOrderedXformOps()[0]
        frame("before", camera, 20)
        for i in range(1, 19):
            a = i/18
            shift = np.array([-.285*a, 0., .115*(4*a*(1-a))])
            channel.Set(Gf.Vec3d(*(pos+shift)))
            frame(f"move_{i:02d}", camera, 8)
        moved = dict(object=target["name"], initial=pos.tolist(), final=list(channel.Get()), simulated_grasp=False)
    timeline.stop()
    for annotation in ann.values():
        annotation.detach(product)
    if sha256_file(source) != before:
        raise RuntimeError("会话修改意外改变了源文件")
    atomic_write_json(args.out/"receipt.json", dict(usd=before, stage=args.stage, nodes=len(paths), frames=rows,
                      geometry=sha256_file(args.asset/"scene.usdc"),
                      atlas=sha256_file(args.asset/"atlas.png"), moved=moved), indent=2)
    print("完成回读", len(rows), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for key in ("asset", "capture", "out"):
        parser.add_argument(key, type=Path)
    parser.add_argument("--stage", choices=("scene.usdc", "primary.usda"), default="scene.usdc")
    parser.add_argument("--stride", type=int, default=1)
    parser.add_argument("--move")
    args = parser.parse_args()
    sys.argv = sys.argv[:1]
    from office_capture import start
    app = start()
    try:
        replay(app, args)
    except BaseException:
        import traceback
        traceback.print_exc()
        sys.stderr.flush()
        raise
    finally:
        app.close()
