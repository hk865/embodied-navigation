"""在冻结的可见点上产生两组证据，整段运行不读取激光分类和评分标签。"""

from dataclasses import asdict
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from embodied_navigation.common.geometry import PinholeCamera
from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.localization_mapping.midterm_map.visual_motion import FlowConfig, VisualMotionProbe
from baseline import NAMES, checked_file, frame_slices, load_sequence, read_gray, stats_ms


def run_evidence(source: Path, base: Path, target: Path) -> None:
    """固定匹配、质量门和时间轴，唯一差别是是否减掉静态点的预计位移。"""
    target.mkdir(parents=True, exist_ok=False)
    config = FlowConfig()
    digest = sha256_file(base / "manifest.json")
    results = {"raw": {}, "compensated": {}}
    for key in results:
        (target / key).mkdir()
    for name in NAMES:
        rec, path = load_sequence(base, name)
        with np.load(path, allow_pickle=False) as masks:
            visible = masks["visible"]
            xyz = masks["visible_xyz_odom"]
        probe = VisualMotionProbe(PinholeCamera(**rec["camera"]), config)
        checked = np.zeros_like(visible)
        predictions = {key: np.zeros_like(visible) for key in results}
        times = []
        for meta, raw, probes in frame_slices(rec["frames"]):
            image = source / "input" / name / meta["image_path"]
            gray = read_gray(checked_file(image, meta["image_sha256"]), tuple(rec["shape"]))
            pose = np.asarray(meta["T_cam_odom"])
            t0 = perf_counter()
            values = probe.observe(meta["image_ns"], gray, pose, xyz[probes])
            times.append(1000 * (perf_counter() - t0))
            keep = visible[raw]
            checked[raw][keep] = values.checked
            predictions["raw"][raw][keep] = values.raw_motion
            predictions["compensated"][raw][keep] = values.motion
        for key, motion in predictions.items():
            file = target / key / f"{name}.npz"
            np.savez_compressed(file, checked=checked, motion=motion)
            results[key][name] = dict(masks_sha256=sha256_file(file), visual_ms=stats_ms(times),
                                      checked=int(checked.sum()), motion=int(motion.sum()))
        print(name, stats_ms(times), flush=True)
    checked_file(base / "manifest.json", digest)
    for key, rows in results.items():
        atomic_write_json(target / key / "manifest.json", dict(
            variant=key, base_sha256=digest, config=asdict(config), sequences=rows,
            opencv=cv2.__version__, threads=cv2.getNumThreads(),
        ), indent=2, allow_nan=False)


def controlled(output: Path) -> None:
    """独立统计合成场景的可检验覆盖、漏判和误判，真值仅在观测后参与计数。"""
    from controlled_scene import iter_scene

    if output.exists():
        raise FileExistsError(output)
    scenes = {}
    for kind in ("static", "slow", "rotation", "occlusion", "blank"):
        row = dict(points=0, checked=0, raw_motion=0, tp=0, fp=0, fn=0)
        for i, frame in enumerate(iter_scene(kind)):
            if i == 0:
                probe = VisualMotionProbe(frame.camera)
            result = probe.observe(frame.stamp_ns, frame.gray, frame.T_cam_odom, frame.points_odom)
            row["points"] += len(frame.moving)
            row["checked"] += int(result.checked.sum())
            row["raw_motion"] += int(result.raw_motion.sum())
            row["tp"] += int((result.motion & frame.moving).sum())
            row["fp"] += int((result.motion & ~frame.moving).sum())
            row["fn"] += int((~result.motion & frame.moving).sum())
        scenes[kind] = row
    atomic_write_json(output, dict(scenes=scenes, config=asdict(FlowConfig()), opencv=cv2.__version__),
                      indent=2, allow_nan=False)
