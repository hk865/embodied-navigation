"""封存后独立重演行人决策与动作图。回放不创建舞台、传感器、发布者或机器人。"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timezone
from hashlib import sha256
from importlib import import_module, util
import json
from pathlib import Path
import platform
import re
import shutil
import subprocess
import sys
import tarfile
import time
import traceback

import numpy as np
import scipy

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root, project_root
from ..launch import check_volume, git
from ..rtx_audit import IMU, source_rows


STREET = Path("src/embodied_navigation/simulation/street")
RIGID = Path("src/embodied_navigation/common/geometry/rigid.py")
# 版本只允许由本地调用方显式选定。录包里的字符串不能触发代码下载或加载。
REVISION = re.compile(r"[0-9a-f]{7,40}")


def _load_engine(folder, revision, recorded):
    """可选导出原采集提交。用独立包名隔离相对导入，不修改检出分支或当前包的搜索路径。"""
    if revision and (not REVISION.fullmatch(revision) or not recorded.startswith(revision)):
        raise ValueError("历史版本须显式指定封存提交的十六进制 SHA")
    selected = git("rev-parse", "--verify", (revision or "HEAD") + "^{commit}")
    snapshot = folder / "snapshot"
    if revision:
        if selected != recorded:
            raise ValueError("指定版本与采集提交不同")
        tar = folder / "snapshot.tar"
        subprocess.run(["git", "archive", "--format=tar", "-o", str(tar), selected, str(STREET), str(RIGID)],
                       cwd=project_root(), check=True)
        with tarfile.open(tar) as archive:
            for entry in archive:
                if entry.isfile() and entry.name.endswith(".py"):
                    archive.extract(entry, snapshot, filter="data")
        tar.unlink()
    else:
        # 候选实现可以包含尚未提交的收脚等新模块。冻结后再加载，防止长场重演中途切换代码。
        for path in [project_root() / RIGID, *(project_root() / STREET).rglob("*.py")]:
            target = snapshot / path.relative_to(project_root())
            target.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, target)
    # 相对导入走归档。绝对导入的几何函数需要与当时源码相同。
    if sha256_file(snapshot / RIGID) != sha256_file(project_root() / RIGID):
        raise ValueError("当前公共几何函数与归档不同，不能混用")
    prefix = "embodied_navigation.simulation._street_" + folder.name.replace("-", "_").replace(".", "_")
    spec = util.spec_from_file_location(prefix, snapshot / STREET / "__init__.py")
    package = util.module_from_spec(spec)
    sys.modules[prefix] = package
    spec.loader.exec_module(package)
    return import_module(".living.runtime", prefix), snapshot, selected


def _engine_sources(runtime, root):
    prefix = runtime.__package__.rsplit(".", 1)[0] + "."
    paths = {Path(module.__file__).relative_to(root) for name, module in tuple(sys.modules.items())
             if name.startswith(prefix) and getattr(module, "__file__", None)
             and Path(module.__file__).is_relative_to(root)}
    return {str(path): sha256_file(root / path) for path in sorted(paths | {RIGID})}


def _clock(source, archive, imu, count):
    """先核对整条物理网格和独立读回。驱动只取已完成的上一步位姿与速度。"""
    rows = [[r["time"], *r["position"], *r["quat_wxyz"], *r["velocity"]] for r in source_rows(source)]
    samples = np.asarray(rows, dtype=np.float64)
    if len(rows) != count or count != imu["received"] or not count or samples.shape != (count, 11):
        raise ValueError("物理轨迹与惯导步数或向量维度不符")
    ticks = np.rint(samples[:, 0] * 200).astype(np.int64)
    if (not np.isfinite(samples).all() or not np.all(np.diff(ticks) == 1)
            or not np.allclose(samples[:, 0], ticks / 200., atol=1e-12, rtol=0.)
            or ticks[0] != round(imu["first_ns"] / 5e6) or ticks[-1] != round(imu["last_ns"] / 5e6)):
        raise ValueError("封存物理步缺失、错序或偏离惯导网格")
    if not np.array_equal(samples[:, 0], archive["times"]):
        raise ValueError("物理采样时间与实测机身不符")
    robot = samples[:, [1, 2, 3, 5, 6, 7, 4]].astype(np.float32)
    if not np.array_equal(archive["robot"], robot):
        raise ValueError("机身位姿与物理读回不符")
    return ticks, samples


@dataclass
class Inputs:
    """回放输入中不含封存的动作标签、人物轨迹、关节、事件或目标。"""
    plan: dict
    config: dict
    layout: dict
    motion: dict
    bank: Path
    obstacles: list
    sight: list
    sizes: dict
    ticks: np.ndarray
    samples: np.ndarray
    box_xyz: np.ndarray | None


def _inputs(source, runs, record):
    private = source / "private"
    config = source / "config"
    plan = load_json(private / "plan.json")
    if not {"living.json", "living_motion.json", plan["layout"]}.issubset(plan["inputs"]):
        raise ValueError("缺少人群或场景的冻结输入摘要")
    for key, digest in plan["inputs"].items():
        path = (config / key).resolve()
        path.relative_to(config)
        if sha256_file(path) != digest:
            raise ValueError(f"冻结配置已变动 {key}")
    bank = (runs.parents[1] / plan["bank"]).resolve()
    bank.relative_to(runs)
    if sha256_file(bank / "config/living_motion.json") != plan["inputs"]["living_motion.json"]:
        raise ValueError("动作表与采集配置不同")
    director = load_json(private / "director.json")
    if director["geometry_sha256"] != sha256_file(private / "facts.json"):
        raise ValueError("场景几何与封存摘要不同")
    facts = load_json(private / "facts.json")
    props = director["props"]
    sizes = {item["name"]: item["size_xyz_m"] for item in props}
    truth = source / "native/capture/truth_scoring_stream.jsonl"
    imu = load_json(source / "audit.json")["stamps"][IMU]
    record.update(seed=plan["seed"], population=plan["population"], episode=plan["episode"],
                  bank=plan["bank"], bank_manifest_sha256=sha256_file(bank / "manifest.json"),
                  inputs={str(p.relative_to(source)): sha256_file(p) for p in (
                      source / "manifest.json", source / "audit.json", truth, private / "plan.json",
                      private / "director.json", private / "facts.json", private / "motion_samples.npz")},
                  frozen_configs=plan["inputs"])
    with np.load(private / "motion_samples.npz", allow_pickle=False) as archive:
        ticks, samples = _clock(truth, archive, imu, imu["expected"])
        # 只允许释放后的外部物理落点参与，严禁把录制的手持运动拿来决定何时脱手。
        box = None
        if "box" in sizes:
            box = archive["props"][:, list(sizes).index("box"), :3].copy()
            if box.shape != (len(samples), 3) or not np.isfinite(box).all():
                raise ValueError("箱体物理采样缺失")
    return Inputs(plan, load_json(config / "living.json"), load_json(config / plan["layout"]),
                  load_json(config / "living_motion.json"), bank, facts["obstacles"], facts["sight"],
                  sizes, ticks, samples, box)


def _decide(engine, world, graph, now, robot, prior, frame, vis):
    if hasattr(engine, "decide_drives"):
        return engine.decide_drives(world, graph, now, robot, prior, frame, vis)
    # 历史采集的决策直接内联在舞台驱动中。沿用其骨架、头部与髋部的原始采样相位。
    rig = graph.bank.rig
    matrices = frame.matrices
    vis.update(matrices[:, rig.part_ids])
    return world.decide(now, robot, matrices[:, rig.head, :3, 3], frame.gaze, matrices[:, rig.hip, :3, 3],
                        vis.clear, vis.adjacent)


def _stage(engine, data):
    plan = data.plan
    world = engine.LivingWorld(data.config, data.layout, data.motion, plan["episode"], plan["population"],
                               plan["seed"], data.obstacles)
    models = [p.model for p in world.people]
    bank = engine.MotionBank(data.bank, models)
    world.activities.reach = bank.reach
    graph = engine.MotionGraph(bank, models, [p.phase for p in world.people], data.config["blend_s"])
    drive = world.drives()
    frame = graph.evaluate(0., drive)
    limits = [[(v.min(axis=0), v.max(axis=0)) for v, _ in (bank.geometry[m][p] for p in bank.rig.parts)]
              for m in models]
    lo, hi = np.moveaxis(np.asarray(limits), 2, 0)
    vis = engine.Visibility(data.sight, (lo + hi) / 2, (hi - lo) / 2)
    for name, item in world.items.items():
        if item.kind == "bag":
            item.xyz[2] = world.net.height(item.xyz) + .35 + data.sizes[name][2] / 2
    # 历史版本没有握持回执。新版只用已冻结尺寸、动作库和重算掌心，绝不读录制的瓶体轨迹。
    if hasattr(world, "bind_bottle"):
        for person in world.people:
            if person.carries_bottle:
                height = data.sizes[f"bottle_{person.index:02d}"][2]
                world.bind_bottle(person, height, bank)
        world.bottle_targets(frame.palms)
    return world, graph, drive, frame, vis


def _window(times, interval):
    """只有显式请求的物理秒闭区间才另存关节与运动学目标，比较范围始终是全场。"""
    start, end = interval
    if not np.isfinite([start, end]).all() or start > end:
        raise ValueError("关节时间窗须为有序有限秒数")
    keep = (times >= start) & (times <= end)
    if not keep.any():
        raise ValueError("关节时间窗未覆盖任何曝光")
    return keep


def _run(engine, data, joint_window=None):
    """按物理步重建决策时钟。十赫兹曝光取当时的子样本，下轮感知使用本周期最终骨架。"""
    selected = None
    targets = []
    if joint_window is not None:
        selected = _window(data.samples[data.ticks % 20 == 0, 0], joint_window)
    world, graph, drive, frame, vis = _stage(engine, data)
    models = data.motion["models"]
    actors = [p.appearance(models) for p in world.people]
    stride = 200 // data.config["decision_hz"]
    lead = data.config["skin_queue_steps"]
    exposure = stride - lead
    steps = sorted({exposure, *range(5, stride + 1, 5)})
    if (data.ticks[0] - 1) % stride == lead:
        raise ValueError("首个决策缺少安装时刻的机身状态")
    frames = {key: [] for key in ("times", "root", "labels", "joints_t", "joints_q")}
    review = {key: [] for key in ("decision_s", "channels", "ttc_s", "actions", "velocity", "phases", "travel_m")}
    released_tick = None
    sample, pose = drive, frame
    bottle_targets = getattr(world, "bottle_targets", None)
    for i, (tick, row) in enumerate(zip(data.ticks, data.samples)):
        if i and (tick - 1) % stride == lead:
            base = data.samples[i - 1]
            now = float(base[0])
            dog = engine._robot(base[1:4], base[4:8], base[8:11])
            proposed = _decide(engine, world, graph, now, dog, drive, frame, vis)
            review["decision_s"].append(now)
            review["channels"].append([s.channel for s in world.observed])
            review["ttc_s"].append([s.ttc for s in world.observed])
            review["actions"].append([d.action for d in proposed])
            review["velocity"].append([p.velocity.copy() for p in world.people])
            review["phases"].append([p.phase_name for p in world.people])
            review["travel_m"].append(world.activities.travel)
            for end in steps:
                part = [engine._drive(a, b, end/stride, (stride-end)/200.) for a, b in zip(drive, proposed)]
                frame = graph.evaluate(now + end/200., part)
                if bottle_targets is not None:
                    bottle_targets(frame.palms, part, now + end/200.)
                if end == exposure:
                    sample, pose = part, frame
            drive = proposed
        if released_tick is None and "box" in world.items and world.items["box"].state == "released":
            released_tick = int(tick)
        if released_tick is not None:
            if data.box_xyz is None:
                raise ValueError("箱体已脱手，缺少独立物理落点")
            world.time = float(row[0])
            world.activities.landed(data.box_xyz[i], world.time)
        if tick % 20 == 0:
            if selected is not None and selected[len(frames["times"])]:
                targets.append(pose.hulls.copy())
            frames["times"].append(float(row[0]))
            frames["root"].append([d.position for d in sample])
            frames["labels"].append([p.label for p in world.people])
            frames["joints_t"].append(pose.t)
            frames["joints_q"].append(pose.q.astype(np.float32))
    sense = world.senses
    summary = dict(physical_steps=len(data.ticks), frames=len(frames["times"]), decision_steps=len(review["decision_s"]),
                   population=len(actors), physics_hz=200, decision_hz=data.config["decision_hz"], skin_queue_steps=lead,
                   in_cone=sense.cone_ticks.tolist(), occluded=sense.blocks.tolist(), acquisitions=sense.acquisitions.tolist(),
                   near=sense.near_ticks.tolist(), local_footing=sense.footing_ticks.tolist(),
                   gates=sorted(world.activities.gates), actions=world.counters, reroutes=world.reroutes,
                   travel_m=world.activities.travel, end_s=float(data.samples[-1, 0]))
    names = graph.bank.models
    arrays = {k: np.asarray(v) for k, v in frames.items()}
    window = None
    if selected is not None:
        window = {key: value[selected] for key, value in arrays.items()}
        window.update(hull_targets=np.asarray(targets), parts=np.asarray(graph.rig.parts))
    return dict(frames=arrays, review=review, events=world.log, window=window,
                summary=summary, actors=actors, models=names, first_box_physics_tick=released_tick)


def _canonical(value):
    return json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def _events(reference, replay):
    """保留事件顺序、所有字段和精确数值。长度变化不能通过截取公共段消失。"""
    different = []
    for i in range(max(len(reference), len(replay))):
        a = reference[i] if i < len(reference) else None
        b = replay[i] if i < len(replay) else None
        if i >= min(len(reference), len(replay)) or _canonical(a) != _canonical(b):
            different.append(i)
    first = different[0] if different else None

    def without_xyz(rows):
        return _canonical([{k: v for k, v in item.items() if k != "xyz_m"} for item in rows])

    return dict(exact=not different, expected=len(reference), actual=len(replay), different=len(different),
                excluding_xyz_equal=without_xyz(reference) == without_xyz(replay),
                first_index=first, first_expected=reference[first] if first is not None and first < len(reference) else None,
                first_actual=replay[first] if first is not None and first < len(replay) else None,
                recorded_counts=Counter(e["kind"] for e in reference), counts=Counter(e["kind"] for e in replay))


def _compare_array(expected, actual, times):
    """逐标量比较，四元数不翻号，根位置不对齐，数值不设容差。"""
    result = dict(expected_shape=list(expected.shape), actual_shape=list(actual.shape),
                  expected_dtype=str(expected.dtype), actual_dtype=str(actual.dtype), exact=False)
    if not expected.size or actual.shape != expected.shape:
        return result
    result.update(recorded_sha256=sha256(np.ascontiguousarray(expected).view(np.uint8)).hexdigest(),
                  replay_sha256=sha256(np.ascontiguousarray(actual).view(np.uint8)).hexdigest())
    numeric = expected.dtype.kind in "fi"
    if numeric and (actual.dtype.kind not in "fi" or not np.isfinite(expected).all() or not np.isfinite(actual).all()):
        raise ValueError("关节、位置或时戳包含非法数值")
    mask = expected != actual
    if expected.dtype.kind == actual.dtype.kind == "f":
        # 负零也要保留符号，避免数值相等而底层字节不同。
        mask |= np.signbit(expected) != np.signbit(actual)
    count = int(mask.sum())
    bitwise = result["recorded_sha256"] == result["replay_sha256"] and expected.dtype == actual.dtype
    result.update(exact=not count and bitwise, different=count, total=mask.size,
                  frames_different=int(np.count_nonzero(mask.reshape(len(mask), -1).any(axis=1))))
    if count:
        first = np.unravel_index(int(mask.argmax()), mask.shape)
        result.update(first_index=list(map(int, first)), first_time_s=float(times[first[0]]),
                      expected=expected[first].item(), actual=actual[first].item())
    if numeric:
        result["max_abs"] = float(np.max(np.abs(actual - expected))) if count else 0.
    return result


def _verify(source, private, result):
    """只在完整计算结束后打开封存输出。没有把参考标签或事件传给人群逻辑的路径。"""
    reference = source / "private"
    summary = load_json(reference / "episode.json")
    people = load_json(reference / "director.json")["actors"]
    events = list(source_rows(reference / "events.jsonl"))
    replay = result["frames"]
    with np.load(reference / "frames.npz", allow_pickle=False) as samples:
        checks = {k: _compare_array(samples[k], v, replay["times"]) for k, v in replay.items()}
    records = _events(events, result["events"])
    counters = {key: dict(recorded=summary.get(key), replay=value) for key, value in result["summary"].items()
                if key not in summary or _canonical(summary[key]) != _canonical(value)}
    same_people = _canonical(people) == _canonical(result["actors"])
    exact = records["exact"] and same_people and not counters and all(c["exact"] for c in checks.values())
    # 输出单独可浏览的重演表，避免再次保存数百兆关节表。原始关节和误差首项有各自的证据入口。
    np.savez_compressed(private / "decision.npz", **result["review"], times=replay["times"],
                        root=replay["root"], labels=replay["labels"])
    with (private / "events.jsonl").open("x", encoding="utf-8") as stream:
        for item in result["events"]:
            stream.write(_canonical(item) + "\n")
    report = dict(exact=exact, actor_profiles_exact=same_people, channels=checks, events=records,
                  counters_different=counters, replay_summary=result["summary"],
                  first_box_physics_tick=result["first_box_physics_tick"],
                  reference_sha256={f"private/{name}": sha256_file(reference / name) for name in
                                    ("frames.npz", "events.jsonl", "episode.json", "director.json")})
    atomic_write_json(private / "result.json", report, ensure_ascii=False, indent=2, allow_nan=False)
    return report


def _review(private, record, report):
    """给人审保留逐项证据和原始索引，分开列出数值、画像、事件与运行条件。"""
    summary = report["replay_summary"]
    events = report["events"]
    lines = [
        "# 封存人群离线复核", "",
        f"源场次 `{record['source']}`，提交 `{record['source_commit']}`。",
        f"重演版本 `{record['engine_commit']}`，归档加载 {record['archived']}，采集工作树干净 {record['source_clean']}。",
        f"解释器 {platform.python_version()}，NumPy {record['numpy']}，SciPy {record['scipy']}。",
        f"种子 {record['seed']}，{summary['population']} 人，{summary['physical_steps']} 个物理步，"
        f"{summary['decision_steps']} 次决策，{summary['frames']} 帧。严格匹配 {report['exact']}。",
        "", "| 比对项 | 全等 | 差异标量数 | 差异帧数 | 最早分歧秒 |",
        "|---|---|---:|---:|---:|",
    ]
    for key, item in report["channels"].items():
        lines.append(f"| {key} | {item['exact']} | {item.get('different', '维度不符')} | "
                     f"{item.get('frames_different', '—')} | {item.get('first_time_s', '—')} |")
    lines += [
        "", f"角色画像相同 {report['actor_profiles_exact']}。封存事件 {events['expected']} 条，"
        f"重演 {events['actual']} 条，逐项不同 {events['different']} 条。包含坐标的完整事件才计入全等。",
        f"计数与终态差异字段为 {', '.join(report['counters_different']) or '无'}。",
        "", "## 复核入口", "",
        "- [比较明细](result.json) 含各数组摘要、首项差异及事件顺序。索引从零开始。",
        "- [独立重演](decision.npz) 中 decision_s 对应感知、动作和速度，times 对应曝光时的标签与根坐标。",
        "- [重演事件表](events.jsonl) 仅由本轮决策产生。源文件与动作库摘要见 [收据](../manifest.json)。",
        "- 只有本轮自主决策脱手后，箱体实测位置才参与计算。未重跑物理求解、渲染、控制器或定位。",
    ]
    if record.get("joint_window_s") is not None:
        lines.append("- [人审关节窗](joint_window.npz) 仅含重算曝光姿态与分段碰撞体目标，非物理读回。")
    (private / "REPORT.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def audit_determinism(source: Path, *, source_commit=None, joint_window=None):
    """在独立目录保存 CPU 人群指令复核。未重跑 PhysX、RTX、策略或前端。"""
    runs = (data_root() / "runs/street-game-simulation").resolve()
    source = source.resolve()
    if source.parent != runs:
        raise ValueError("只接受街道数据批次的封存目录")
    meta = load_json(source / "manifest.json")
    audit = load_json(source / "audit.json")
    if (meta["status"] != "recorded" or not meta.get("native_os1") or not meta.get("bag_complete")
            or meta.get("director") != "private/plan.json" or not audit.get("complete")
            or len(audit["stamps"]) != 7 or not all(item["exact"] for item in audit["stamps"].values())):
        raise ValueError("需要七路完整封存的原生人群场次")
    check_volume(runs, 128 * 1024**2)
    folder = runs / datetime.now(timezone.utc).strftime("living-determinism-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(mode=0o700)
    private = folder / "private"
    private.mkdir(mode=0o700)
    manifest = folder / "manifest.json"
    record = dict(status="starting", branch=git("branch", "--show-current"), commit=git("rev-parse", "HEAD"),
                  changes=git("status", "--porcelain", "-uall"), source=source.name, source_commit=meta["commit"],
                  source_changes=meta["changes"], source_bag=None, recorded_bag=audit["files"],
                  config="源包 config/ 及 private/plan.json", calibration="原生基座位姿与动作库米制几何",
                  ground_truth="native/capture/truth_scoring_stream.jsonl、private/motion_samples.npz",
                  frames="右手米制世界，机身姿态 wxyz，动作图关节四元数 xyzw",
                  clock="原始物理秒，每秒 200 步；人物曝光每秒 10 帧",
                  report="private/result.json", backup=None, python=sys.version, numpy=np.__version__,
                  scipy=scipy.__version__, platform=platform.platform(), reproduce=[sys.executable, *sys.argv],
                  scope="固定实测机身输入，掉箱后才使用逐步物理落点。仅重算行人，未复现传感器或机器人闭环。")
    started = time.perf_counter()
    atomic_write_json(manifest, record, ensure_ascii=False, indent=2)
    try:
        if record["changes"]:
            (folder / "source.diff").write_text(git("diff", "--binary", "HEAD") + "\n")
        for path in (Path(__file__), project_root() / "scripts/audit_living_determinism.py"):
            shutil.copyfile(path, folder / path.name)
        engine, origin, revision = _load_engine(folder, source_commit, meta["commit"])
        files = _engine_sources(engine, origin)
        record.update(engine_commit=revision, archived=bool(source_commit), engine_sources=files,
                      same_commit=revision == meta["commit"], source_clean=not meta["changes"],
                      decision_interface="decide_drives" if hasattr(engine, "decide_drives") else "world.decide")
        data = _inputs(source, runs, record)
        result = _run(engine, data, joint_window)
        if result["window"] is not None:
            record["joint_window_s"] = joint_window
            np.savez_compressed(private / "joint_window.npz", **result["window"])
        if _engine_sources(engine, origin) != files:
            raise RuntimeError("人群实现于复核期间发生变化，不签发一致性结论")
        report = _verify(source, private, result)
        _review(private, record, report)
        record.update(status="completed", exact=report["exact"], coverage=result["summary"]["frames"],
                      models={name: sha256_file(data.bank / "private" / (name + ".npz")) for name in result["models"]},
                      evidence={str(path.relative_to(folder)): sha256_file(path)
                                for path in sorted(folder.rglob("*")) if path.is_file() and path != manifest})
    except BaseException:
        record.update(status="failed", error=traceback.format_exc())
        raise
    finally:
        record["wall_s"] = time.perf_counter() - started
        atomic_write_json(manifest, record, ensure_ascii=False, indent=2, allow_nan=False)
    return folder, report
