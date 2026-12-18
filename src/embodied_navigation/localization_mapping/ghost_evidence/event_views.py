"""给退役前后都有独立支持票的实际事件绘制逐束分解与地图重现。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import load_json
from .events import risk_cases
from .figures import BLUE, FAINT, INK, MUTE, ORANGE, TEAL, TINT, heading, save, style
from .holdout import data_path, load_scoring
from .records import OFFSETS, Replay, nearest
from .study import write_csv
from .visibility import VOTES, classify, finite_surface


def beam_mix(laser, data, index):
    """保留每个时间点的光束组成，包括未交面窗口。"""
    p = data["planes"][index]
    frames = []
    beams = []
    for dt, stamp in zip(OFFSETS, data["times"][index]):
        row = dict(row=int(index), id=int(data["records"]["id"][index]), dt=float(dt))
        if not np.isfinite(stamp):
            frames.append(dict(**row, intersections=0, **dict.fromkeys(VOTES, 0)))
            continue
        scan = int(nearest(laser.time, stamp))
        keys, z, origins, rays = laser.targets(scan)
        valid, depth = finite_surface(np.broadcast_to(p, (len(z), len(p))), origins, rays)
        valid &= (depth >= .4) & (depth <= 6.)
        error = z[valid]-depth[valid]
        counts = np.bincount(classify(error), minlength=4)
        frames.append(dict(**row, intersections=len(error), **dict(zip(VOTES, counts))))
        for i, residual in zip(np.flatnonzero(valid), error):
            beams.append(dict(**row, scan=scan, ray=int(keys[i]), expected_m=float(depth[i]),
                              actual_m=float(z[i]), discrepancy_m=float(residual)))
    return frames, beams


def revisit(replay, target):
    """按原盒精确定位所有可见版本，只显示快照实际提交的值。"""
    history = []
    for frame, t in enumerate(replay.maps.time):
        leaves = replay.maps[frame]
        match = np.flatnonzero((leaves[:, 6:10] == target[6:10]).all(axis=1))
        if len(match):
            p = leaves[match[0]]
            history.append(dict(frame=frame, time=float(t), row=int(match[0]),
                                **dict(zip(("x", "y", "z", "nx", "ny", "nz"), p[:6]))))
    return history


def event_figure(event_root, source_tree, auxiliary, destination):
    """动态一号第二候选中的两条高风险事件，图形选样按事后诊断标注。"""
    plt = style()
    record = load_json(event_root/"summary.json")["input"]
    folder = Path(record["folder"])
    replay = Replay(folder)
    query, _ = load_scoring(source_tree)
    laser = query.Laser(data_path(auxiliary, "Dynamic01"))
    laser.bind(folder, np.loadtxt(folder/"post_vio_odometry.tum", ndmin=2))
    with np.load(event_root/"events.npz") as f:
        data = dict(f)
    cases = risk_cases(data["independent"])
    planes = data["planes"][cases]
    if len(cases) != 2 or not np.array_equal(planes[0, 6:10], planes[1, 6:10]):
        raise ValueError("示例对应的两条事件未复现")
    history = revisit(replay, planes[0])
    same = np.flatnonzero(np.all(data["planes"][:, 6:10] == planes[0, 6:10], axis=1))
    events = data["records"][cases]
    distance = np.linalg.norm(planes[0, :3]-planes[1, :3])
    times = events["time"]-replay.maps.time[0]
    destination.mkdir(parents=True, exist_ok=True)
    write_csv(destination/"revisit.csv", history)
    fig = plt.figure(figsize=(14, 8.8))
    fig.text(.046, .943, f"同一叶盒清退 {len(same)} 次，其中两次有独立支持", fontsize=21, weight="bold")
    fig.text(.956, .952, "Dynamic01    /    views    /    P 核", ha="right", fontsize=11, color=MUTE)
    fig.text(.046, .897, f"从全部 {len(data['records']):,} 次清退中，找到两次前后都获 Avia 持续支持的事件。"
             f"它们相隔 {times[1]-times[0]:.2f} 秒，面心只差 {distance*100:.2f} 厘米。", fontsize=12, color=MUTE)
    heading(fig, .837, "01", "同一半米叶盒内的面心位置")
    ax = fig.add_axes((.08, .598, .868, .181))
    ax.set_axisbelow(True)
    ax.set_ylabel("X 轴  /  米")
    ax.set_xlabel("自首张地图快照起  /  秒")
    ax.set_xlim(0, 175)
    ax.set_ylim(-1.99, -1.63)
    ax.grid(color=TINT)
    tt = np.array([d["time"] for d in history])-replay.maps.time[0]
    ax.scatter(tt, [d["x"] for d in history], s=14, c=BLUE, lw=0)
    other = np.setdiff1d(same, cases)
    ax.scatter(data["records"]["time"][other]-replay.maps.time[0], data["planes"][other, 0],
               color=MUTE, s=45, zorder=4, marker="D")
    for i, t in enumerate(times):
        ax.axvline(t, color=ORANGE, lw=1, ls="--")
        ax.text(t+1.2, -1.67, f"清退 {int(events[i]['id'])}", fontsize=10, color=ORANGE)
        ax.scatter([t], [planes[i, 0]], color=ORANGE, s=48, zorder=5, marker="D")
    fig.text(.956, .837, "蓝点来自快照。灰菱形为其他清退，橙色为存在前后支持的两次清退。", ha="right", va="center", color=MUTE)
    frames, beams = [], []
    colors = (FAINT, TEAL, BLUE, ORANGE)
    for j, i in enumerate(cases):
        fi, bi = beam_mix(laser, data, i)
        frames.extend(fi)
        beams.extend(bi)
        x = .046+.472*j
        heading(fig, .475, f"0{2+j}", f"清退 {int(events[j]['id'])}   ·   逐帧光束比例", x=x)
        ax = fig.add_axes((x+.032, .228, .405, .191))
        ax.set_ylim(0, 100)
        ax.set_yticks([0, 25, 50, 75, 100])
        ax.set_yticklabels(["0", "25", "50", "75", "100%"])
        ax.set_xticks([-3, -2, -1, 0, 1, 2, 3, 4, 5, 6])
        ax.set_xlim(-3.32, 6.32)
        ax.axvline(0, c=INK, lw=1)
        ax.axhline(50, c=MUTE, lw=.7, ls=":", zorder=0)
        total = np.array([r["intersections"] for r in fi])
        base = np.zeros(len(fi))
        for k in (2, 1, 3, 0):
            num = np.array([r[VOTES[k]] for r in fi])
            rate = num/np.maximum(total, 1)*100
            ax.bar(OFFSETS, rate, width=.42, bottom=base, color=colors[k], lw=0)
            base += rate
        after = OFFSETS > 0
        hits = sum(r["hit"] for r in fi if r["dt"] > 0)
        rays = total[after].sum()
        fig.text(x, .162, f"清退后同面命中 {hits:,} / {rays:,} 束（{100*hits/rays:.1f}%）", color=BLUE, size=11)
    write_csv(destination/"beam_mix.csv", frames)
    write_csv(destination/"support_rays.csv", beams)
    for x, name, color in ((.046, "同面支持", BLUE), (.141, "穿空", TEAL), (.207, "遮挡", ORANGE),
                           (.278, "阈值间隙", FAINT)):
        fig.text(x, .103, "■", color=color)
        fig.text(x+.014, .103, name, color=MUTE if color == FAINT else color)
    fig.text(.411, .103, "横轴为相对清退时刻的秒数，空白处无有效交点。每条柱表示同一帧内的全部相交光束。", color=MUTE)
    fig.text(.046, .048, "事后个例复核。主规则把同帧任一命中记为支持，但这两例清退后没有一个时间点的支持束占到一半。混合光束不能证明一定误删。", color=INK)
    save(fig, destination/"revisit")
    plt.close(fig)
