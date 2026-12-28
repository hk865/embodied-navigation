"""已封存原生场次的吞吐和资源复核。只读收据，不解码录包，不接入仿真、显卡或导航。"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
import math
from pathlib import Path
import platform
import sys

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, atomic_write_text, load_json, sha256_file
from embodied_navigation.common.time import float32_sensor_time_tolerance
from embodied_navigation.project import data_root, project_root
from ..launch import check_volume, git
from ..native_curation import camera_views, image_index
from ..rtx_audit import CLOCK, DEPTH, IMU, INFO, LIDAR, RGB, SCAN, compare_stamps, source_rows
from .anatomy import quantiles
from .evidence import verify_seal
from .mount_audit import verify_mount


PERIOD_NS = {IMU: 5_000_000, CLOCK: 5_000_000, RGB: 100_000_000, DEPTH: 100_000_000,
             INFO: 100_000_000, LIDAR: 100_000_000, SCAN: 100_000_000}
PUBLISHED = {IMU: "imu", RGB: "rgb", LIDAR: "rtx_lidar", SCAN: "rtx_complete_scan"}
BOARD = ("timestamp", "memory.used [MiB]", "memory.free [MiB]", "utilization.gpu [%]", "power.draw [W]")
PROCESS = ("UTC", "pid", "used_memory_mib")


def _csv(path, columns):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.reader(stream, skipinitialspace=True)
        if tuple(next(reader, ())) != columns:
            raise ValueError(f"{path.name} 的表头与采集契约不符")
        for row in reader:
            if len(row) != len(columns):
                raise ValueError(f"{path.name} 第 {reader.line_num} 行字段不全")
            yield row


def _number(text, unit):
    if text in ("N/A", "[Not Supported]", "[N/A]"):
        return None
    value = float(text.removesuffix(" " + unit))
    if not math.isfinite(value) or value < 0 or (unit == "%" and value > 100):
        raise ValueError("显卡读数超出有效范围")
    return value


def _sampling(times):
    gaps = [(b-a).total_seconds() for a, b in zip(times, times[1:])]
    if any(gap <= 0 for gap in gaps):
        raise ValueError("同一显卡或采集进程记录出现重复、逆序时间，无法按单卡归因")
    return dict(samples=len(times), first=times[0].isoformat(), last=times[-1].isoformat(),
                span_s=(times[-1]-times[0]).total_seconds(), max_gap_s=max(gaps, default=None))


def _card(path):
    """保留采样窗口原始时区语义。显存占用包含其他程序，不用首个读数相减推断采集成本。"""
    if not path.exists():
        return dict(status="missing_file", samples=0)
    if not path.stat().st_size:
        return dict(status="no_samples", samples=0)
    times, values = [], []
    for stamp, used, free, util, power in _csv(path, BOARD):
        times.append(datetime.strptime(stamp, "%Y/%m/%d %H:%M:%S.%f"))
        values.append((_number(used, "MiB"), _number(free, "MiB"), _number(util, "%"), _number(power, "W")))
    if not values:
        return dict(status="no_samples", samples=0)
    result = _sampling(times)
    for key, column in zip(("used_mib", "free_mib", "gpu_percent", "power_w"), zip(*values)):
        valid = [v for v in column if v is not None]
        result[key] = dict(quantiles(valid), minimum=min(valid, default=None))
    peak = result["used_mib"]["maximum"]
    result.update(status="observed" if peak is not None else "missing_memory",
                  peak_at=next((t.isoformat() for t, v in zip(times, values) if v[0] == peak), None)
                  if peak is not None else None)
    return result


def _process(path, pid):
    """只认物理进程自身的 PID，不能以显存最大进程或全部计算进程代替本次采集。"""
    if pid is None:
        return dict(status="missing_pid", pid=None, samples=0)
    if type(pid) is not int or pid <= 0:
        raise ValueError("采集进程号必须是正整数")
    if not path.exists():
        return dict(status="missing_file", pid=pid, samples=0)
    times, used = [], []
    other = 0
    for stamp, process, memory in _csv(path, PROCESS):
        if not process.isdecimal() or not memory.isdecimal() or int(process) <= 0:
            raise ValueError("进程显存收据需要整数进程号和非负 MiB 数")
        tick = datetime.fromisoformat(stamp.replace("Z", "+00:00"))
        if tick.utcoffset() != timezone.utc.utcoffset(None):
            raise ValueError("进程显存收据缺少明确的 UTC 时间")
        if int(process) != pid:
            other += 1
            continue
        times.append(tick)
        used.append(int(memory))
    if not used:
        return dict(status="pid_not_observed", pid=pid, samples=0, other_rows=other)
    return dict(_sampling(times), status="observed", pid=pid, other_rows=other, used_mib=quantiles(used),
                peak_at=times[used.index(max(used))].isoformat())


def _gpu(private, episode):
    """核采集进程标记与采样器总数，防止混入别场 PID 或将截断文件当作全程峰值。"""
    pid = episode.get("process_id")
    marker = private / "renderer.json"
    if marker.exists() and load_json(marker)["process_id"] != pid:
        raise ValueError("采集进程号与同场渲染标记不符")
    board = _card(private / "gpu.csv")
    process = _process(private / "gpu_process.csv", pid)
    monitor = private / "gpu_sampling.json"
    sampler = load_json(monitor) if monitor.exists() else None
    if sampler is not None and (sampler["samples"] != board["samples"]
                                or sampler["process_samples"] != process["samples"]):
        raise ValueError("显存采样行数与采样器收据不符")
    return dict(board=board, process=process, sampling=sampler)


def _elapsed(value, label, *, zero=False):
    if type(value) not in (int, float) or not math.isfinite(value) or value < 0 or (value == 0 and not zero):
        raise ValueError(f"{label} 的时间读数无效")
    return value


def _costs(episode):
    """旧计划器只有分位数。禁止用中位数乘次数推算总时间，也不能相减两个不同窗口。"""
    costs = episode.get("costs_ms")
    if costs is None:
        pair = episode.get("motion_ms_p50_p95")
        if pair is None:
            return {}
        costs = {"plan": dict(samples=episode["decision_steps"], p50=pair[0], p95=pair[1], sum=None)}
    elif not {"plan", "before_without_plan", "after"}.issubset(costs):
        raise ValueError("分段计时不完整")
    summary = {}
    for name, row in costs.items():
        count = episode["decision_steps" if name == "plan" else "physical_steps"]
        if type(row["samples"]) is not int or row["samples"] != count:
            raise ValueError(f"{name} 的样本数与运行收据不符")
        p50, p95 = [_elapsed(row[key], name, zero=True) for key in ("p50", "p95")]
        if p95 < p50:
            raise ValueError(f"{name} 的分位数逆序")
        item = dict(samples=count, p50=p50, p95=p95, sum=None, share_of_episode=None)
        if episode.get("costs_ms") is not None:
            total = _elapsed(row["sum"], name, zero=True)
            if total < p95:
                raise ValueError(f"{name} 总计比单次分位数小")
            item.update(sum=total, share_of_episode=total / (1_000 * episode["wall_s"]))
        summary[name] = item
    if sum(i["share_of_episode"] or 0. for i in summary.values()) > 1.:
        raise ValueError("分段计时超过人物墙钟，请检查是否重复计入计划时间")
    return summary


def clocks(episode, native, frame_times):
    """采集环路含排空，扣显式暂停。人物计时从挂接至停止，不含封盘，含运行中暂停。"""
    loop = _elapsed(native["loop_wall_seconds"], "采集墙钟")
    wall = _elapsed(episode["wall_s"], "人物墙钟")
    start, end = [round(episode[k] * 1e9) for k in ("start_s", "end_s")]
    n = episode["physical_steps"]
    if (type(n) is not int or n < 1 or n != native["executed_physics_steps"] or
            native["physics_dt"] != .005 or episode["physics_hz"] != 200 or end-start != n*PERIOD_NS[IMU] or
            round(native["last_clock_check"]["after_s"]*1e9) != end):
        raise ValueError("物理步数、末时刻与二百赫兹时钟不符")
    ticks = start + np.arange(1, n+1, dtype=np.int64) * PERIOD_NS[IMU]
    skin_ns = ticks[ticks % PERIOD_NS[RGB] == 0]
    if len(skin_ns) != episode["frames"] or not np.array_equal(skin_ns, np.rint(frame_times*1e9)):
        raise ValueError("骨架存档与物理步不符")
    decisions = episode["decision_steps"]
    stride = episode["physics_hz"] // episode["decision_hz"]
    expected = np.count_nonzero((ticks // PERIOD_NS[IMU] - 1) % stride == episode["skin_queue_steps"])
    if expected != decisions:
        raise ValueError("决策次数与仿真时钟不符")
    costs = _costs(episode)
    duration = (end-start) / 1e9
    if ("skin_frames_per_wall_s" in episode and
            not math.isclose(episode["skin_frames_per_wall_s"], len(skin_ns)/wall)):
        raise ValueError("人物墙钟和封存骨架帧率不符")
    close = episode.get("close_io_s")
    if close is not None:
        _elapsed(close, "封盘", zero=True)
    return dict(sim_s=duration, first_tick_ns=int(ticks[0]), last_tick_ns=end, physics_steps=n,
                loop_wall_s=loop, loop_rtf=duration/loop, loop_steps_per_s=n/loop,
                episode_wall_s=wall, episode_rtf=duration/wall, decision_steps=decisions,
                decision_per_wall_s=decisions/wall, skin_frames=len(skin_ns),
                skin_frames_per_wall_s=len(skin_ns)/wall, costs_ms=costs, close_io_s=close), ticks

def sensor_rates(audit, native, timing, ticks, stamps, rendered):
    """以同场审核收到的消息条数为分子，按完整采集环路时间归一化。"""
    rows = audit["stamps"]
    if (audit["complete"] is not True or not audit["files"] or audit["totals_match"] is not True
            or audit["unexpected_topics"] or audit["payload_errors"] or rows.keys() != PERIOD_NS.keys()):
        raise ValueError("缺少已封存的完整七路对账")
    streams = {}
    for name, period in PERIOD_NS.items():
        row = rows[name]
        count = row["received"]
        if (row["exact"] is not True or row["source_period_ns"] != period or type(count) is not int
                or count <= 0 or count != row["expected"]
                or any(row[k] for k in ("missing", "extra", "source_period_errors", "out_of_order"))):
            raise ValueError(f"{name} 计数、频率或精确性不符")
        interval = row["last_ns"] - row["first_ns"]
        if (interval <= 0 and count > 1) or (count == 1 and interval != 0):
            raise ValueError(f"{name} 首尾时间与帧数不符")
        streams[name] = dict(received=count, exact=True, first_ns=row["first_ns"], last_ns=row["last_ns"],
                             source_hz=(count-1)*1e9/interval if count > 1 else None,
                             per_loop_wall_s=count/timing["loop_wall_s"])
    tol_ns = float32_sensor_time_tolerance(timing["last_tick_ns"]/1e9) * 1e9
    if (abs(rows[IMU]["first_ns"] - int(ticks[0])) > tol_ns
            or abs(rows[IMU]["last_ns"] - int(ticks[-1])) > tol_ns):
        raise ValueError("惯导和物理步首尾不一致")
    if (rows[IMU]["received"] != len(ticks) or rows[IMU] != rows[CLOCK] or rows[SCAN] != rows[LIDAR]
            or any(rows[key]["received"] != native["published"][counter] for key, counter in PUBLISHED.items())):
        raise ValueError("惯导、完整扫描或发布计数与原生结果不符")
    # 同一曝光的生产时戳、渲染绑定和审计源必须严格相同。只有换算到物理网格时沿用一纳秒容差。
    expected = compare_stamps(stamps, stamps, PERIOD_NS[RGB])
    if (stamps != list(rendered) or any(expected != rows[k] for k in (RGB, INFO, DEPTH))):
        raise ValueError("前视图、深度、相机参数与原生曝光绑定不一致")
    seen = {int(ticks[image_index(stamp, ticks)]) for stamp in stamps}
    skin = {int(t) for t in ticks if t % PERIOD_NS[RGB] == 0}
    if len(seen) != len(stamps) or not seen <= skin:
        raise ValueError("原生曝光未唯一落在同场骨架时钟上")
    flush = native.get("final_sensor_flush")
    tail = None
    if flush is not None:
        if flush["physics_advanced"] is not False:
            raise ValueError("末帧排空期间物理时钟继续前进")
        tail = {}
        for name in PUBLISHED.values():
            total = flush["after"][name]
            if total != native["published"][name] or not 0 <= flush["before"][name] <= total:
                raise ValueError("排空前后计数与最终发布收据不符")
            tail[name] = total - flush["before"][name]
    camera = native.get("rgb_native_capture", {})
    return dict(topics=streams, exposures=len(stamps), unexposed_ticks=len(skin-seen),
                unexposed_first_ns=min(skin-seen, default=None), tail_published=tail,
                native_callbacks=camera.get("callbacks"), invalid_frames=camera.get("invalid_frame_count"),
                invalid_references=camera.get("invalid_reference_count"), mcap_redecoded=False)


def _sealed(run):
    if any((run / f).resolve() != run / f for f in ("private", "manifest.json", "private/plan.json")):
        raise ValueError("不允许重定向原生私有目录")
    meta = load_json(run / "manifest.json")
    if (meta["status"] != "recorded" or meta.get("director") != "private/plan.json"
            or meta.get("bag_complete") is not True or meta.get("native_os1") is not True):
        raise ValueError("只读已封存的原生在线人群场次")
    return meta


def mobility_summary(archive, episode):
    """分开核算演员的平面位移、动作变化和受限视线，避免把原地挥手计作巡游。"""
    if "root" not in archive:
        return None
    labels = archive["labels"]
    root = np.asarray(archive["root"], float)
    if root.shape != (*labels.shape, 3) or not np.isfinite(root).all():
        raise ValueError("居民根节点和动作记录不对应")
    xy = root[:, :, :2]
    distance = np.linalg.norm(np.diff(xy, axis=0), axis=2).sum(axis=0)
    extent = np.linalg.norm(xy - xy[:1], axis=2).max(axis=0)
    changes = (labels[1:] != labels[:-1]).sum(axis=0)
    result = dict(planar_m=distance.tolist(), max_from_first_m=extent.tolist(), label_transitions=changes.tolist(),
                  total_m=float(distance.sum()), moved_one_m=int((extent >= 1.).sum()),
                  stationary=int((distance == 0.).sum()), all_fixed=bool((distance == 0.).all()))
    if "acquisitions" in episode:
        visible = np.asarray(episode["acquisitions"])
        if visible.shape != distance.shape or np.any(visible < 0):
            raise ValueError("视线采集计数与在线演员表不符")
        result.update(saw_robot=int(np.count_nonzero(visible)), sight_entries=int(visible.sum()))
    return result


def _collect(run, meta):
    private, capture = run / "private", run / "native/capture"
    sealed = verify_seal(run, meta)
    paths = [run / "manifest.json", run / "audit.json",
             *(private / k for k in ("episode.json", "plan.json", "frames.npz")),
             *(capture / k for k in ("result.json", "camera_frames.jsonl", "camera_render_pose.jsonl"))]
    paths += [private / k for k in ("gpu.csv", "gpu_process.csv", "renderer.json", "gpu_sampling.json")
              if (private / k).exists()]
    plan = load_json(private / "plan.json")
    motion, lidar = private / "motion_samples.npz", capture / "rtx_lidar_frames.jsonl"
    if motion.exists():
        paths.extend((motion, lidar))
    for name in plan["inputs"]:
        if Path(name).name != name:
            raise ValueError("冻结配置须为本场文件名")
        paths.append(run / "config" / name)
    if any(p.resolve() != p for p in paths):
        raise ValueError("性能收据包含跨目录链接")
    hashes = {p.relative_to(run).as_posix(): sha256_file(p) for p in paths}
    if any(hashes["config/" + name] != digest for name, digest in plan["inputs"].items()):
        raise ValueError("冻结配置已变化")
    episode, native = load_json(private / "episode.json"), load_json(capture / "result.json")
    if episode["population"] != plan["population"]:
        raise ValueError("实测人数与冻结计划不一致")
    with np.load(private / "frames.npz", allow_pickle=False) as archive:
        timing, ticks = clocks(episode, native, archive["times"])
        if archive["labels"].shape != (timing["skin_frames"], episode["population"]):
            raise ValueError("封存的演员或骨架帧数量与运行收据不符")
        mobility = mobility_summary(archive, episode)
    audit = load_json(run / "audit.json")
    stamps = [round(row["published_time"]*1e9) for row in source_rows(capture / "camera_frames.jsonl")]
    views = camera_views(capture)
    sensors = sensor_rates(audit, native, timing, ticks, stamps, views)
    if motion in paths:
        sensors["mount"] = verify_mount(motion, ticks, native, views, lidar, audit["stamps"][SCAN])
    elif "camera_exposure" in native:
        raise ValueError("缺少锁存式曝光对应的物理基座档案")
    gpu = _gpu(private, episode)
    profile = dict(stage=plan["stage"], layout=plan["layout"], episode=plan["episode"], seed=plan["seed"],
                   scene=meta["scene_sha256"], source=plan["source_sha256"], bank=plan["bank"], inputs=plan["inputs"],
                   pose_source=meta["pose_source"], imu_profile=meta.get("imu_profile"),
                   operator_resolution_m=meta.get("operator_resolution_m"), observation_only=meta.get("observation_only"),
                   decision_hz=episode["decision_hz"], skin_queue_steps=episode["skin_queue_steps"])
    if "estimator_profile" in meta:
        profile["estimator_profile"] = meta["estimator_profile"]
    result = dict(run=run.name, source_commit=meta["commit"], source_clean=not meta["changes"],
                  capture_sealed=sealed,
                  population=episode["population"], travel_m=episode["travel_m"], profile=profile,
                  timing=timing, sensors=sensors, gpu=gpu, mobility=mobility)
    return result, hashes, audit["files"]


def _v(value, digits=3):
    return "缺证" if value is None else f"{value:.{digits}f}"


def _peak(gpu):
    return _v(gpu.get("used_mib", {}).get("maximum"), 0)


def comparison(measurements):
    """对照表不外推单个居民成本，代码版本、配置、移动与驻留差别保留给读者。"""
    items = sorted(measurements, key=lambda row: row["population"])
    differing = [k for k, v in items[0]["profile"].items() if any(r["profile"][k] != v for r in items[1:])]
    lines = ["## 同批封存场次对照", "",
             "| 场次 | 人数 | 采集提交 | 仿真秒 | 导演累计里程 m | 环路墙钟秒 | 环路 RTF | 彩深帧/秒 | 扫描/秒 | 计划 P95 ms | 整卡峰值 MiB | 采集进程峰值 MiB |",
             "|---|---:|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in items:
        w, g, topics = r["timing"], r["gpu"], r["sensors"]["topics"]
        plan = w["costs_ms"].get("plan", {})
        revision = r["source_commit"][:8] + ("" if r["source_clean"] else " 有改动")
        lines.append(f"| {r['run']} | {r['population']} | {revision} | {_v(w['sim_s'])} | {_v(r['travel_m'])} "
                     f"| {_v(w['loop_wall_s'])} | {_v(w['loop_rtf'], 4)} | {_v(topics[RGB]['per_loop_wall_s'])} "
                     f"| {_v(topics[SCAN]['per_loop_wall_s'])} | {_v(plan.get('p95'))} "
                     f"| {_peak(g['board'])} | {_peak(g['process'])} |")
    lines += ["", "里程沿用导演的位移累计规则，零值表示未积累巡查里程。整卡读数包含其他进程。"]
    if differing:
        lines.append("采集条件有差异，涉及 " + "、".join(differing) + "。")
    if len({r["source_commit"] for r in items}) > 1 or not all(r["source_clean"] for r in items):
        lines.append("采集提交不同或工作树有改动，应按各场源码收据复核。")
    if len(items) > 1:
        lines.append("本表是各场实测描述，不能单凭同批对照归因每新增一人的开销。")
    return lines

def _report(row, table):
    w, s, g = row["timing"], row["sensors"], row["gpu"]
    board, process = g["board"], g["process"]
    io = f"封盘写入 {_v(w['close_io_s'])} 秒。" if w["close_io_s"] is not None else "本场未单独记录封盘耗时。"
    lines = ["# 原生人群性能复核", "",
             f"本场 `{row['run']}`，{row['population']} 人，`{row['profile']['episode']}`，种子 {row['profile']['seed']}。",
             f"物理推进 {_v(w['sim_s'])} 秒，共 {w['physics_steps']} 步。采集环路 {_v(w['loop_wall_s'])} 墙钟秒，"
             f"实时因子 {_v(w['loop_rtf'], 4)}，平均每墙钟秒 {_v(w['loop_steps_per_s'])} 个物理步。",
             "", "## 七路吞吐和曝光", "",
             "| 话题 | 入包数 | 仿真时间频率 Hz | 每环路墙钟秒收到 | 原封对账 |",
             "|---|---:|---:|---:|---|"]
    for name, stream in s["topics"].items():
        lines.append(f"| `{name}` | {stream['received']} | {_v(stream['source_hz'])} "
                     f"| {_v(stream['per_loop_wall_s'])} | exact=true |")
    lines += ["", "各路分子取同场 audit.json 的 received，本次只核收据，未重读 MCAP。仿真频率用首尾消息头的间隔计算。",
              "环路分母取原生 loop_wall_seconds，含尾帧排空与视频关闭，扣除显式暂停，不含应用启动。"
              "每路分别统计，不能相加当作画面帧率。",
              f"彩深同源曝光 {s['exposures']}，骨架时刻 {w['skin_frames']}，无对应曝光时刻 {s['unexposed_ticks']}。"
              f"原生回调 {_v(s['native_callbacks'], 0)}，无效帧 {_v(s['invalid_frames'], 0)}，"
              f"无效引用 {_v(s['invalid_references'], 0)}。"]
    if s["tail_published"] is not None:
        tail = s["tail_published"]
        lines.append(f"末段排空补发 RGB {tail['rgb']} 帧、完整扫描 {tail['rtx_complete_scan']} 帧，已计入上表。")
    if "mount" in s:
        lines += ["", "## 安装复核", "",
                  "整拍曝光用原始视图矩阵，扫描用首末坐标帧自报时刻。各自对照同场同戳物理基座，不校正延迟。"
                  "结果只约束渲染元数据和坐标帧，不能证明逐像素、逐束的采样时刻或场景姿态。",
                  "", "| 设备 | 样本数 | 平移均方根 mm | 最大平移 mm | 转角均方根 ° | 最大转角 ° |",
                  "|---|---:|---:|---:|---:|---:|"]
        for name, item in s["mount"].items():
            pos, ang = item["position_m"], item["angle_deg"]
            lines.append(f"| {name} | {pos['n']} | {pos['rmse']*1000:.6f} | {pos['maximum']*1000:.6f} "
                         f"| {ang['rmse']:.6f} | {ang['maximum']:.6f} |")
    lines += ["", "## 人物循环成本", "",
              f"人物墙钟 {_v(w['episode_wall_s'])} 秒，实时因子 {_v(w['episode_rtf'], 4)}。"
              f"决策 {w['decision_steps']} 次，每墙钟秒 {_v(w['decision_per_wall_s'])} 次，"
              f"骨架每墙钟秒 {_v(w['skin_frames_per_wall_s'])} 帧。{io}",
              "人物计时从挂接至停止，包含运行中暂停，不计封盘。各阶段占比以该窗口为分母。"
              "旧版 sensor_fps_wall 为骨架帧率，未用作曝光吞吐。",
              "", "| 阶段 | 样本数 | P50 ms | P95 ms | 总计 ms | 人物墙钟占比 % |",
              "|---|---:|---:|---:|---:|---:|"]
    for k, label in (("plan", "决策、动作与骨架写入"), ("before_without_plan", "步前扣除计划"),
                     ("after", "步后回读与记录")):
        item = w["costs_ms"].get(k, {})
        share = item.get("share_of_episode")
        lines.append(f"| {label} | {_v(item.get('samples'), 0)} | {_v(item.get('p50'))} | {_v(item.get('p95'))} "
                     f"| {_v(item.get('sum'))} | {_v(None if share is None else 100 * share)} |")
    mob = row["mobility"]
    if mob is not None:
        lines += ["", "## 人群实动", "",
                  f"按曝光帧根节点统计，平面总里程 {_v(mob['total_m'])} 米。距首帧至少一米 "
                  f"{mob['moved_one_m']} 人，完全未平移 {mob['stationary']} 人。坐姿与原地挥手可有正常停留。"]
        if "saw_robot" in mob:
            lines.append(f"至少一次无遮挡照见机器狗 {mob['saw_robot']} 人，共 {mob['sight_entries']} 次进入视野。"
                         "这是延迟判定前的视线记录，不能等同于已经做出反应。")
        if mob["all_fixed"]:
            lines.append("**全场居民均无平移，不能据此宣称验证过动态通行。**")
    lines += ["", "## 显存采样", ""]
    reason = dict(missing_pid="旧场次未记录采集 PID", missing_file="未找到采样文件",
                  no_samples="没有可用采样", missing_memory="驱动未报告已用显存",
                  pid_not_observed="采样中没有该场次的进程号")
    for label, record in (("整卡", board), ("采集进程", process)):
        if record["status"] != "observed":
            lines.append(f"- {label}显存缺证，{reason[record['status']]}。")
            continue
        gap = record["max_gap_s"]
        window = f"最长间隔 {_v(gap)} 秒" if gap is not None else "仅一次采样"
        pid = "" if "pid" not in record else f" PID {record['pid']}"
        lines.append(f"- {label}{pid} 共 {record['samples']} 个样本，{window}。"
                     f"已用显存中位数 {_v(record['used_mib']['median'], 1)} MiB，"
                     f"采样峰值 {_peak(record)} MiB。")
    if g["sampling"] is not None:
        lines.append(f"- 采样器报告 {g['sampling']['errors']} 次查询错误。")
    lines += ["- 仅统计各自日志覆盖窗口内的采样最大值，可能含初始化或退出，采样间的瞬时峰值未知。"
              "整卡为监测端本地时间，进程为 UTC，未推测对应关系。只匹配采集 PID，不合并子进程、其他进程或图形分配。",
              "- 缺证项不补零，不用整卡读数推算进程显存，不用中位耗时估算总量。",
              "", *table, ""]
    return "\n".join(lines)


def read_capture(run):
    """复用场次封存、全帧时钟及安装位姿核对。仅返回本场数据，不生成报告。"""
    meta = _sealed(run)
    return meta, *_collect(run, meta)


def audit_performance(runs):
    """批量读取独立已封存场次，各自留下带 UTC 的新私卷，保留同批对照。"""
    root, repo = data_root(), project_root()
    check_volume(root, 1024**2)
    base = root / "runs/street-game-simulation"
    paths = [Path(p).resolve() for p in runs]
    if not paths or len(set(paths)) != len(paths) or any(p.parent != base for p in paths):
        raise ValueError("需要数据卷街区批次下互不重复的原生采集目录")
    sources = [(run, _sealed(run)) for run in paths]
    records = [_collect(run, meta) for run, meta in sources]
    table = comparison([item[0] for item in records])
    scripts = (repo / "scripts/audit_living_performance.py", Path(__file__).resolve(),
               Path(__file__).resolve().with_name("mount_audit.py"))
    code = {str(p.relative_to(repo)): sha256_file(p) for p in scripts}
    group = {row["run"]: hashes for row, hashes, _ in records}
    common = dict(branch=git("branch", "--show-current"), commit=git("rev-parse", "HEAD"),
                  changes=git("status", "--porcelain", "-uall"), code_sha256=code, group_inputs=group,
                  python=platform.python_version(), numpy=np.__version__, backup=None,
                  reproduce=[sys.executable, "-B", "scripts/audit_living_performance.py", *map(str, paths)])
    name = datetime.now(timezone.utc).strftime("performance-%Y%m%dT%H%M%S.%fZ")
    out = []
    for (run, meta), (row, hashes, files) in zip(sources, records):
        folder = run / "private" / name
        folder.mkdir(mode=0o700)
        manifest = dict(common, status="incomplete", source=run.name, source_commit=meta["commit"],
                        source_changes=meta["changes"], inputs=hashes, files=files, source_bag=run.name+"/sensors",
                        calibration=meta["calibration"], ground_truth="private/frames.npz#times",
                        frames=meta["frames"], config=row["profile"]["inputs"], report="REPORT.md",
                        clock="物理与消息为仿真时间，入包吞吐用原生环路墙钟，人物成本占比用人物墙钟。")
        receipt = folder / "manifest.json"
        atomic_write_json(receipt, manifest, ensure_ascii=False, indent=2)
        atomic_write_json(folder / "metrics.json", row, ensure_ascii=False, indent=2, allow_nan=False)
        atomic_write_text(folder / "REPORT.md", _report(row, table))
        manifest.update(status="reviewed", outputs={f: sha256_file(folder / f) for f in ("metrics.json", "REPORT.md")})
        atomic_write_json(receipt, manifest, ensure_ascii=False, indent=2, allow_nan=False)
        out.append(folder)
    return out
