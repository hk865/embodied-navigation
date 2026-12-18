"""仅绘制冻结样本的真实面心、实际近邻光束和原始窗口票。"""

from __future__ import annotations

from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json
from .records import OFFSETS, Replay, nearest
from .study import write_csv
from .visibility import FREE, HIT, ScanIndex, consensus, directions, finite_surface

INK = "#192e40"
MUTE = "#51697d"
FAINT = "#d2dce0"
TEAL = "#007f79"
ORANGE = "#d86630"
BLUE = "#255e9b"
TINT = "#f1f5f6"


def choose(d):
    """最大簇中优先选有限面三窗通过且最近质心的面，再取首个二次支持反例。"""
    large = int(d["size"].argmax())
    f = d["frame"][large]
    mask = (d["frame"] == f) & (d["label"] == d["label"][large])
    confirmed = mask & np.all([consensus(w) == FREE for w in np.split(d["finite_votes"], 3, axis=1)], axis=0)
    centers = d["planes"][:, :3]
    distance = np.linalg.norm(centers-centers[mask].mean(axis=0), axis=1)
    good = np.flatnonzero(confirmed if confirmed.any() else mask)
    positive = int(good[distance[good].argmin()])
    counter = np.flatnonzero(d["selected"] & (d["later"] == HIT))
    if not len(counter):
        counter = np.flatnonzero(mask & ~d["finite"])
    return mask, confirmed, positive, int(counter[0])


def rays_for(d, i, index):
    """按原始近邻重取测量，保存方向、起点、终点、实际余量及有限面约束。"""
    p = d["planes"][i].astype(float)
    slot = np.flatnonzero(d["sample_frame"] == d["frame"][i])[0]
    result = []
    for j, stamp in enumerate(d["sample_times"][slot]):
        row = dict(frame=int(d["frame"][i]), row=int(d["row"][i]), offset_s=float(OFFSETS[j]),
                   stamp=float(stamp), nearest=int(d["votes"][i, j]), cone=int(d["cone_votes"][i, j]),
                   finite=int(d["finite_votes"][i, j]))
        tree, ranges, origin = index.cloud(int(nearest(index.replay.scans.time, stamp)), False)
        view, depth = directions((p[:3]-origin)[None, :])
        chord, ix = tree.query(view[0])
        ray = tree.data[ix]
        point = origin + ranges[ix]*ray
        valid, dist = finite_surface(p[None, :], origin, ray[None, :])
        row.update(angle_deg=float(np.rad2deg(2*np.arcsin(chord/2))),
                   incidence=float(abs(np.dot(p[3:6], ray))), within_face=bool(valid[0]),
                   center_m=float(depth[0]), measured_m=float(ranges[ix]),
                   diff_m=float(ranges[ix]-depth[0]), face_m=float(dist[0]) if valid[0] else None)
        for name, xyz in (("o", origin), ("c", p[:3]), ("q", point)):
            row.update({name+axis: float(value) for axis, value in zip("xyz", xyz)})
        result.append(row)
    return result


def style():
    """延迟导入绘图依赖，让机器评分和单元测试只依赖数值库。"""
    import matplotlib as mpl
    mpl.use("Agg")
    import matplotlib.pyplot as plt
    mpl.rcParams.update({"font.family": "sans-serif",
                         "font.sans-serif": ["Noto Sans CJK SC", "Noto Sans CJK JP", "DejaVu Sans"],
                         "axes.spines.top": False, "axes.spines.right": False, "axes.edgecolor": FAINT,
                         "axes.labelcolor": MUTE, "xtick.color": MUTE, "ytick.color": MUTE,
                         "text.color": INK, "font.size": 10, "figure.facecolor": "white",
                         "svg.fonttype": "path", "svg.hashsalt": "ghost_geometry"})
    return plt


def save(fig, path):
    fig.savefig(path.with_suffix(".svg"), metadata={"Date": None})
    fig.savefig(path.with_suffix(".png"), dpi=140)


def heading(fig, y, number, title, x=.045):
    fig.text(x, y, number, color=TEAL, fontsize=12, weight="bold", va="center")
    fig.text(x+.034, y, title, fontsize=13, weight="bold", va="center")


def votes_panel(fig, d, idx, x, width, y):
    """同一面在三种投票规则中的 18 次判别。"""
    from matplotlib.patches import Rectangle
    a = fig.add_axes((x, y, width, .125))
    a.set_xlim(-3.75, 18.2)
    a.set_ylim(-.15, 4.1)
    a.axis("off")
    for j, title in enumerate(("过去 3 秒", "未来 3 秒", "独立再验")):
        a.text(j*6+3, 3.45, title, ha="center", color=MUTE)
    for k, (method, label) in enumerate((("votes", "最近方向"), ("cone_votes", "全邻域"),
                                         ("finite_votes", "有限面"))):
        a.text(-.28, 2.5-k, label, ha="right", va="center")
        for j, v in enumerate(d[method][idx]):
            color = (TINT, TEAL, BLUE, ORANGE)[v]
            a.add_patch(Rectangle((j+.04, 2.10-k), .90, .8, color=color, lw=0))
            a.text(j+.49, 2.5-k, ("?", "穿", "中", "挡")[v],
                   ha="center", va="center", color="white" if v else MUTE, size=8.5)
    for j in (6, 12):
        a.axvline(j, ymax=.75, color="white", lw=3)


def overview(root: Path, output: Path):
    """绘制动态样本的最大簇和第一个重获支持的反例。"""
    plt = style()
    info = load_json(root/"input.json")
    replay = Replay(Path(info["folder"]))
    index = ScanIndex(replay)
    with np.load(root/"records.npz") as f:
        d = dict(f)
    cluster, confirmed, positive, negative = choose(d)
    frame = int(d["frame"][positive])
    label = int(d["label"][positive])
    n = int(cluster.sum())
    p = d["planes"][:, :3]
    near = d["frame"] == frame
    col = [rays_for(d, i, index) for i in (positive, negative)]
    output.mkdir(parents=True, exist_ok=True)
    write_csv(output/"examples.csv", col[0]+col[1])
    row = [int(d["row"][idx]) for idx in (positive, negative)]
    meta = dict(frame=frame, label=label, size=n, confirmed=int(confirmed.sum()),
                finite_two=int((cluster & d["finite"]).sum()), representative=row[0],
                counter_frame=int(d["frame"][negative]), counter_row=row[1])
    atomic_write_json(output/"selection.json", meta, indent=2)
    fig = plt.figure(figsize=(14, 9.3))
    fig.text(.045, .951, "历史平面还在，光束已穿过", fontsize=22, weight="bold")
    fig.text(.955, .958, "Dynamic01    /    00O    /    P 核", ha="right", fontsize=11, color=MUTE)
    fig.text(.045, .906, f"时间等距九帧中的最大簇有 {n} 个面元。用实际光束求交并检查第三个时间窗后，"
             f"{confirmed.sum()} 个仍满足持续穿空条件。", fontsize=12, color=MUTE)
    heading(fig, .846, "01", f"第 {frame} 帧   ·   俯视图")
    heading(fig, .846, "02", "同一簇的侧视图", x=.65)
    ax = fig.add_axes((.056, .426, .55, .368))
    ax.set_aspect("equal", adjustable="box")
    ax.set_xlim(-.5, 7.15)
    ax.set_ylim(-1.27, 2.05)
    ax.set_xticks(np.arange(8))
    ax.set_yticks([-1, 0, 1, 2])
    ax.grid(color=TINT, linewidth=.9)
    ax.set_axisbelow(True)
    ax.set_xlabel("里程计 X 轴  /  米")
    ax.set_ylabel("Y 轴  /  米")
    ax.scatter(*p[near & ~cluster, :2].T, color="#b8c4cc", alpha=.55, s=5, edgecolors="none")
    for i in (0, 6, 12, 17):
        r = col[0][i]
        if r["finite"] == FREE:
            ax.plot([r["ox"], r["qx"]], [r["oy"], r["qy"]], lw=1.2, ls="--",
                    color=BLUE, alpha=.65, zorder=2)
    org = d["sample_origins"][np.flatnonzero(d["sample_frame"] == frame)[0]]
    ax.plot(org[:, 0], org[:, 1], c=INK, lw=1.8, zorder=4)
    ax.scatter(*org[:, :2].T, s=21, color=INK, edgecolors="white", linewidths=.65, zorder=5)
    ax.text(.08, 1.70, "−3 秒", color=INK, fontsize=10)
    ax.text(3.20, -.51, "+6 秒", color=INK, fontsize=10,
            bbox=dict(facecolor="white", alpha=.92, edgecolor="none", pad=1.4))
    ax2 = fig.add_axes((.653, .608, .303, .18))
    ax2.set_aspect("equal", adjustable="box")
    ax2.grid(color=TINT)
    ax2.set_axisbelow(True)
    ax2.set_xlim(1.15, 6.85)
    ax2.set_ylim(-.64, 1.18)
    ax2.set_ylabel("Z 轴  /  米")
    ax2.set_xlabel("里程计 X 轴  /  米")
    for axis, dim in ((ax, 1), (ax2, 2)):
        for mask, c in ((cluster & ~confirmed, ORANGE), (confirmed, TEAL)):
            axis.scatter(p[mask, 0], p[mask, dim], s=17, color=c, lw=.32, edgecolors="white", zorder=3)
        axis.scatter([p[positive, 0]], [p[positive, dim]], s=125, facecolors="none", lw=1.7,
                     edgecolors=INK, zorder=6)
    fig.text(.648, .535, f"有限面复核通过前两窗的有 {meta['finite_two']} 个。", size=11, weight="bold")
    fig.text(.648, .493, "蓝色虚线为指向圈中面元的近邻测量。", color=MUTE)
    fig.text(.648, .458, "黑色折线为雷达原点，灰点为其他初筛面元。", color=MUTE)
    fig.text(.648, .419, "●  三窗均通过", color=TEAL)
    fig.text(.772, .419, "●  至少一窗未通过", color=ORANGE)
    heading(fig, .333, "03", f"簇中示例   ·   第 {frame} 帧第 {row[0]} 行")
    heading(fig, .333, "04", f"反例   ·   第 {meta['counter_frame']} 帧第 {row[1]} 行", x=.53)
    votes_panel(fig, d, positive, .035, .432, .164)
    votes_panel(fig, d, negative, .519, .432, .164)
    fig.text(.045, .127, "三窗均通过有限面检查的面中，取最接近簇质心者。", color=MUTE)
    fig.text(.53, .127, "按时间取首个重获持续支持的样本。有限面检查全为未知。", color=MUTE)
    fig.text(.045, .075, "每格为一帧，每 0.5 秒一票。穿 = 穿空，中 = 同面支持，挡 = 遮挡，? = 未知。帧和行从 0 开始。", color=INK)
    fig.text(.045, .037, "记录来自降采样激光更新。时间分窗核查依赖同一里程计。穿空说明几何冲突，不能确认物体身份。", color=MUTE)
    save(fig, output/"geometry")
    plt.close(fig)
