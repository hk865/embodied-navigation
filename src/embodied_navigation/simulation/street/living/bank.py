"""用 Kit 的米制参考骨架重定向原始片段，保留局部关节曲线与蒙皮支撑采样。"""

from datetime import datetime, timezone
import os
from pathlib import Path
import subprocess
import sys
import traceback

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root, project_root
from ..launch import check_volume, freeze


def _model(kit, cfg, model, folder):
    import omni.usd
    from pxr import UsdGeom

    from ..body_collision import dominant_bones, surface_hull
    from ..rigging import Skin, begin_cast, bind, ground_contact

    context = omni.usd.get_context()
    context.new_stage()
    stage = context.get_stage()
    stage.SetTimeCodesPerSecond(30)
    stage.SetFramesPerSecond(30)
    UsdGeom.SetStageMetersPerUnit(stage, 1.0)
    UsdGeom.SetStageUpAxis(stage, UsdGeom.Tokens.z)
    assets = data_root() / "runtime_assets/street/people/Isaac/People"
    receipt = {}
    create = begin_cast(stage, assets, kit, receipt)
    sk, anims = create("Actor", model, [0., 0., 0., 0.], cfg["motions"])
    table = {}
    for name, anim in anims.items():
        bind(sk, anim)
        times = anim.GetTranslationsAttr().GetTimeSamples()
        if times[0] != 0 or len(times) < 2 or not np.allclose(np.diff(times), 1):
            raise ValueError(f"动作时间码不匹配 {name} {times[:3]}")
        info = receipt["Actor"]["clips"][name]
        info["output_frames"] = len(times)
        info["ground"] = ground_contact(sk, anim, len(times), airborne=name in ("fall", "left", "right", "back"))
        body = Skin(sk)
        if not table:
            table["joints"] = np.asarray(body.paths)
            table["world"] = np.asarray(body.world)
            table["skeleton"] = str(sk.GetPath()).removeprefix("/Players/Actor")
            table["scale"] = np.asarray(anim.GetScalesAttr().Get(0), dtype=np.float32)
            table["parents"] = np.asarray(body.skel.GetTopology().GetParentIndices())
            groups = dominant_bones(body)
            xyz = body.points(0) @ body.world[:3, :3] + body.world[3, :3]
            reference = body.matrices(0)
            for i in np.unique(groups):
                local = (xyz[groups == i] - reference[i, 3, :3]) @ reference[i, :3, :3].T
                tag = body.names[i]
                table["surface_" + tag] = local.astype(np.float32)
                table["vertices_" + tag], table["faces_" + tag], _ = surface_hull(local)
            table["bind_matrices"] = reference
        if not np.allclose(table["scale"], np.asarray(anim.GetScalesAttr().Get(times[-1]))):
            raise ValueError("不支持时间变化的骨骼缩放")
        table["t_" + name] = np.stack([np.asarray(anim.GetTranslationsAttr().Get(t)) for t in times])
        table["q_" + name] = np.stack([np.asarray(anim.GetRotationsAttr().Get(t)) for t in times])
    # 为可见性与运动学验算各保留三幅独立 USD 解算的关节矩阵。
    for name in ("walk", "fall", "grip"):
        bind(sk, anims[name])
        body = Skin(sk)
        table["check_" + name] = np.stack([body.matrices(i) for i in (0, 9, 18)])
    dst = folder / (model + ".npz")
    np.savez_compressed(dst, **table)
    receipt["sha256"] = sha256_file(dst)
    receipt["joints"] = len(body.names)
    receipt["segments"] = len(np.unique(groups))
    if receipt["joints"] != 101 or receipt["segments"] != 16:
        raise ValueError("角色骨架或蒙皮分组与已验证模型不符")
    return receipt


def compile_models():
    """Kit 模块仅在应用完成启动后导入。"""
    from embodied_navigation.simulation.dynanav.capture.scene import start_simulation_app

    folder = Path(sys.argv[1])
    kit = Path(os.environ["ISAAC_SIM_ROOT"])
    cfg = load_json(folder / "config/living_motion.json")
    app = start_simulation_app(False, log_to_stdout=True)
    done = False
    try:
        for name in cfg["models"]:
            print("重定向", name, flush=True)
            row = _model(kit, cfg, name, folder / "private")
            atomic_write_json(folder / "private" / (name + ".json"), row, indent=2)
            print("完成", name, row["sha256"], flush=True)
        done = True
    except BaseException:
        traceback.print_exc()
    finally:
        app.close(exit_code=int(not done))


def build_bank(kit):
    root = data_root()
    check_volume(root)
    directory = root / "runs/street-game-simulation" / datetime.now(timezone.utc).strftime(
        "living-bank-%Y%m%dT%H%M%S.%fZ")
    (directory / "private").mkdir(parents=True)
    print(directory, flush=True)
    receipt = freeze(directory)
    receipt.update(report="experiments/street-game-simulation/LIVING.md", sensors=None,
                   clock="重定向后每秒三十帧", frames="右手米制，四元数向量在前", calibration=None,
                   ground_truth="private/", models={}, source_bag=None)
    meta = directory / "manifest.json"
    atomic_write_json(meta, receipt, ensure_ascii=False)
    try:
        bundle, = kit.glob("extscache/isaacsim.replicator.agent.core-*/pip_prebundle")
        env = dict(os.environ, ISAAC_SIM_ROOT=str(kit), PYTHONPATH=os.pathsep.join(["src", str(bundle)]))
        entry = "from embodied_navigation.simulation.street.living.bank import compile_models;compile_models()"
        with (directory / "kit.log").open("w") as log:
            process = subprocess.run([str(kit / "python.sh"), "-Bu", "-c", entry, str(directory)],
                                     cwd=project_root(), env=env, stdout=log, stderr=subprocess.STDOUT)
        receipt["kit_exit"] = process.returncode
        process.check_returncode()
        for model in load_json(directory / "config/living_motion.json")["models"]:
            code = load_json(directory / "private" / (model + ".json"))["sha256"]
            if code != sha256_file(directory / "private" / (model + ".npz")):
                raise ValueError("动作表落盘后哈希不一致")
            receipt["models"][model] = code
        receipt["status"] = "verified"
    except BaseException:
        receipt.update(status="incomplete", error=traceback.format_exc())
        raise
    finally:
        atomic_write_json(meta, receipt, ensure_ascii=False, indent=2, allow_nan=False)
    return directory
