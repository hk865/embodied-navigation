"""分场采集室内 RGB-D，保留独立时钟，不拼接成跨引擎里程计。"""

from datetime import datetime, timezone
from pathlib import Path
import signal
import subprocess
import traceback

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root
from .indoor_render import render_habitat, render_hospital
from .launch import check_volume, freeze, interrupt


class RgbdRecording:
    """室内与街角共用的原始彩深帧、时间和静音预览写入器。"""
    def __init__(self, directory, config):
        self.root = directory
        self.cfg = config
        self.rows = []
        for name in ("rgb", "depth", "private"):
            (directory / name).mkdir(mode=0o700)

    def write(self, index, color, depth):
        from PIL import Image

        width, height = self.cfg["image_size"]
        if color.shape != (height, width, 3) or depth.shape != (height, width):
            raise ValueError("彩深分辨率不匹配")
        valid = np.isfinite(depth) & (depth > 0)
        if not valid.any() or color.std() < 1:
            raise ValueError(f"空图或无有效深度，帧 {index}")
        Image.fromarray(color).save(self.root / "rgb" / f"{index:05d}.png", compress_level=2)
        np.save(self.root / "depth" / f"{index:05d}.npy", depth, allow_pickle=False)
        self.rows.append(dict(index=index, seconds=index / self.cfg["fps"],
                              depth_valid=float(valid.mean()), median_m=float(np.median(depth[valid]))))

    def finish(self, poses, record):
        if len(poses) != len(self.rows):
            raise RuntimeError("轨迹和彩深记录长度不一致")
        np.save(self.root / "private/poses.npy", poses, allow_pickle=False)
        atomic_write_json(self.root / "frames.json", self.rows)
        preview = self.root / "route.mp4"
        subprocess.run(["ffmpeg", "-nostdin", "-loglevel", "error", "-framerate", str(self.cfg["fps"]),
                        "-i", str(self.root / "rgb/%05d.png"), "-an", "-c:v", "libx264", "-crf", "17",
                        "-threads", "4", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(preview)], check=True)
        record.update(status="rendered", frames=len(poses), preview_sha256=sha256_file(preview),
                      path_m=float(np.linalg.norm(np.diff(poses[:, :3], axis=0), axis=1).sum()),
                      level_change_m=float(poses[-1, 2] - poses[0, 2]),
                      min_valid_fraction=min(s["depth_valid"] for s in self.rows))


def run_indoor(name, dataset):
    """每次只开一个实景。电梯外等待或路径不通不能自动视作已交接。"""
    signal.signal(signal.SIGTERM, interrupt)
    root = data_root()
    check_volume(root)
    directory = root / "runs/street-game-simulation" / datetime.now(timezone.utc).strftime("indoor-%Y%m%dT%H%M%S.%fZ")
    directory.mkdir(parents=True)
    print(directory, flush=True)
    record = freeze(directory)
    manifest = directory / "manifest.json"
    record.update(room=name, clock="按标定轨迹帧号计秒，静态渲染无物理时钟",
                  sensors=["rgb/", "depth/"], ground_truth="private/poses.npy",
                  frames_convention="米，右手，Z 向上，坐标 x y z 和角度 yaw pitch，原点各自独立",
                  horizontal_fov_deg=90, mode="scripted_camera", payload_transferred=False,
                  report="experiments/street-game-simulation/DELIVERY.md")
    record.pop("frames")
    atomic_write_json(manifest, record)
    app = None
    try:
        cfg = load_json(directory / "config/indoor.json")
        room = cfg["rooms"][name]
        record.update(source=room["source"], fps=cfg["fps"], rig_height_m=cfg["rig_height_m"])
        writer = RgbdRecording(directory, cfg)
        if name == "hospital":
            from embodied_navigation.simulation.dynanav.capture.scene import start_simulation_app

            asset = root / "runtime_assets/street/indoor" / room["source"]
            if not asset.is_file():
                raise FileNotFoundError(asset)
            app = start_simulation_app(False, log_to_stdout=True)
            poses = render_hospital(app, asset, room, cfg, record, writer.write)
        else:
            poses = render_habitat(Path(dataset), room, cfg, record, writer.write)
        if poses is not None:
            writer.finish(poses, record)
        print(name, record["status"], record["frames"], flush=True)
    except BaseException:
        record.update(status="incomplete", error=traceback.format_exc())
        raise
    finally:
        atomic_write_json(manifest, record, ensure_ascii=False, indent=2, allow_nan=False)
        if app is not None:
            app.close(exit_code=int(record["status"] != "rendered"))
