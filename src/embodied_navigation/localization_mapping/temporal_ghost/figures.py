"""用真实行和射线绘制几何反例，并展示覆盖与留出命中的权衡。"""

from __future__ import annotations

import numpy as np

from embodied_navigation.common.runtime_io import load_json
from .recording import Recording
from .visibility import FREE, free_endpoints


def _read(output, group, sequence):
    with np.load(output / group / (sequence + ".npz")) as data:
        return dict(data)


def _style(ax):
    ax.set_axisbelow(True)
    ax.grid(color="#e5ebec", linewidth=.7)
    ax.spines[["top", "right"]].set_visible(False)
    ax.spines[["bottom", "left"]].set_color("#bdcccf")
    ax.tick_params(length=0, colors="#415e63")
    ax.set_xlabel("世界系 x / m")
    ax.set_ylabel("世界系 y / m")


def _rays(ax, matrix, output):
    # 在同一版本连续矛盾且有独立背景见证的样本中，取多视点例子。
    sequence, frame, row = "Dynamic01", 128, 2045
    record = Recording(matrix / sequence / "00O")
    stamp, _, rows, _, points = record.snapshot(frame)
    d = _read(output, "decisions", sequence)
    history = _read(output, "history", sequence)
    future = _read(output, "scores", sequence)
    extra = _read(output, "additional", sequence)
    i, = np.flatnonzero((d["frame"] == frame) & (d["row"] == row))
    leaf = points[rows == row]
    x, y = leaf[0, :2]
    scans = record.window(stamp - 6)
    good = np.flatnonzero((history["votes"][i] == FREE) & (history["times"][i] > stamp - 3))
    chosen = good[np.rint(np.linspace(0, len(good) - 1, 6)).astype(int)]
    origins = np.array([scans[j].origin for j in chosen])
    returns = np.vstack([free_endpoints(scans[j], leaf, stamp - scans[j].stamp) for j in chosen])
    ax.scatter(*points[:, :2].T, s=12, color="#becbce", alpha=.7, label="历史面中心")
    for a, b in zip(origins, returns):
        ax.plot([a[0], b[0]], [a[1], b[1]], color="#159c91", linewidth=1.6, zorder=3)
    ax.scatter(*origins[:, :2].T, s=55, color="#173c59", marker="^", zorder=4, label="发射原点")
    ax.scatter(*returns[:, :2].T, s=43, color="#00786f", zorder=4, label="远回波")
    ax.scatter(x, y, s=110, color="#d75629", marker="D", edgecolor="white", zorder=5)
    ax.annotate(f"历史面 #{row}", xy=(x, y), xytext=(x+0.75, y+0.12),
                color="#a43f1e", arrowprops=dict(arrowstyle="->", color="#d75629"))
    ax.set(xlim=(-0.1, 3.95), ylim=(-1.60, 2.45), aspect="equal")
    ax.set_title("多视角穿空后，仍可见更远的表面", loc="left", pad=14)
    ax.legend(ncol=3, loc="upper center", bbox_to_anchor=(0.50, -0.14),
              frameon=False, handletextpad=.25, columnspacing=1.05, fontsize=10)
    return (f"Dynamic01  ·  快照 {frame}  ·  俯视投影\n"
            f"近 3 秒穿空 {len(good)}/12 票，最大视差 {extra['view_span'][i]:.1f}°。\n"
            f"6 秒未来窗有 {(future['votes'][i] == FREE).sum()}/24 票继续穿空，图中抽绘 6 束。")


def _gradient(ax, matrix, output):
    sequence, frame = "Dynamic03", 253
    record = Recording(matrix / sequence / "00O")
    stamp, _, _, _, points = record.snapshot(frame)
    data = _read(output, "decisions", sequence)
    future = _read(output, "scores", sequence)
    archive = _read(output, "long_history", sequence)
    selected = np.flatnonzero(data["frame"] == frame)
    item = next(v for v in load_json(output / (sequence + ".json"))["frames"] if v["frame"] == frame)
    fit = max(item["fits"], key=lambda row: row["bins"])
    ids = np.array(fit["indices"])
    global_ids = selected[ids]
    since_birth = data["last_hit"][global_ids] >= archive["version_start"][global_ids]
    present = int(since_birth.sum())
    path = np.asarray(fit["fitted"])
    centroids = np.asarray(fit["centers"])
    relative = np.asarray(fit["times"]) - stamp
    xy = points[ids, :2]
    ax.scatter(*points[:, :2].T, s=11, color="#d1dbdc", alpha=.6)
    ax.plot(*path[:, :2].T, color="#173c59", linewidth=2.2, label="分段拟合")
    ax.scatter(*centroids[:, :2].T, s=35, facecolors="white", edgecolor="#173c59",
               linewidths=1.4, zorder=4, label="时间箱质心")
    ax.scatter(*xy[~since_birth].T, s=32, color="#c45731", marker="x", label="版本前")
    ax.scatter(*xy[since_birth].T, s=26, color="#00857c", label="版本内")
    for j in (0, -1):
        a, b = centroids[j, :2]
        ax.annotate(f"{relative[j]:.2f} 秒", xy=(a, b), xytext=(a + 0.07, b + 0.15),
                    color="#173c59", fontsize=10)
    ax.set_title("时间梯度清晰，面元身份仍有歧义", loc="left", pad=14)
    ax.set(xlim=(-16.24, -13.56), ylim=(10.7, 13.38), aspect="equal")
    ax.legend(ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.14),
              frameon=False, columnspacing=.7, handletextpad=.18, handlelength=1.2, fontsize=10)
    confirmed = int(((future["votes"][global_ids] == FREE).sum(axis=1) >= 3).sum())
    return (f"Dynamic03  ·  快照 {frame}  ·  俯视投影\n"
            f"三维拟合速度 {fit['speed']:.2f} m/s，解释方差 {100*fit['r2']:.1f}%。\n"
            f"同版本内曾命中 {present}/{len(ids)} 个，未来获三票穿空 {confirmed}/{len(ids)} 个。")


def _geometry(plt, matrix, out):
    fig, axes = plt.subplots(1, 2, figsize=(13, 8.5))
    fig.subplots_adjust(left=.075, right=.965, top=.82, bottom=.30, wspace=.23)
    fig.text(.055, .935, "历史拖影的两种几何证据", fontsize=23, fontweight="bold")
    fig.text(.055, .892, "各序列固定激光轨迹回看    /    原始行索引从零开始    /    未来观测只用于复核",
             color="#446569", fontsize=11)
    for ax, draw in zip(axes, (_rays, _gradient)):
        _style(ax)
        caption = draw(ax, matrix, out)
        ax.text(0, -0.285, caption, va="top", transform=ax.transAxes, linespacing=1.55, fontsize=11)
    fig.savefig(out / "geometry.png", dpi=145)
    plt.close(fig)


def _tradeoff(plt, out):
    fig, axes = plt.subplots(2, 2, figsize=(12.2, 8.3))
    fig.subplots_adjust(left=.095, right=.97, top=.805, bottom=.135, wspace=.18, hspace=.48)
    fig.text(.052, .933, "留出预测的收益与覆盖代价", fontsize=22, fontweight="bold")
    fig.text(.052, .891, "各取 33 张快照，约 1 秒后复核。分母为全部有效测距，浅绿区表示覆盖损失低于 0.5 个百分点。",
             fontsize=11, color="#446569")
    style = [
        ("d", "单面 D", "#bf492b", "D"),
        ("e", "先聚类 E", "#6840a4", "v"),
        ("g", "时序 G", "#384762", "o"),
        ("diverse", "逐票相隔 3°", "#ca8e09", "s"),
        ("verified_wide", "背景叶三票 + 3°", "#2682b7", "^"),
        ("backed", "支撑探针 12/15", "#008077", "P"),
    ]
    for ax, (name, title) in zip(axes.ravel(), [
        ("Dynamic01-depth", "Dynamic01  ·  RGB-D"), ("Dynamic03-depth", "Dynamic03  ·  RGB-D"),
        ("Dynamic01-avia", "Dynamic01  ·  Avia"), ("Dynamic03-avia", "Dynamic03  ·  Avia"),
    ]):
        _style(ax)
        main = load_json(out / "heldout" / (name + ".json"))["1"]
        expanded = load_json(out / "additional_heldout" / (name + ".json"))["1"]
        arms = {**main["arms"], **expanded["arms"]}
        ref = arms["reference"]
        ax.axvspan(.04, .5, color="#e6f4ee", zorder=0)
        ax.axvline(.5, color="#517f73", ls="--", linewidth=1.0)
        for key, label, color, marker in style:
            dx = 100 * (ref["coverage"] - arms[key]["coverage"])
            dy = 100 * (arms[key]["hit"] - ref["hit"])
            ax.scatter(dx, dy, color=color, marker=marker, s=103, label=label,
                       zorder=4, edgecolors="white", linewidths=.8)
        ax.set_title(f"{title}   /   {main['rays']:,} 条", loc="left", pad=8)
        ax.set_xscale("log")
        ax.set_xlim(.04, 10)
        ax.set_xticks([.05, .1, .2, .5, 1, 2, 5, 10], ["0.05", "0.1", "0.2", "0.5", "1", "2", "5", "10"])
        ax.set_ylim(bottom=-.06*ax.get_ylim()[1], top=ax.get_ylim()[1]*1.07)
        ax.set_xlabel("覆盖率损失（百分点，对数轴）")
        ax.set_ylabel("10 cm 命中提升（百分点）")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="lower center",
               bbox_to_anchor=(.5, .005), ncol=6, frameon=False, columnspacing=1.15, handletextpad=.3)
    fig.savefig(out / "tradeoff.png", dpi=145)
    plt.close(fig)


def figures(matrix, output):
    """图注内的数量均取自对应行，图中样例不用于挑选阈值。"""
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 11,
                         "axes.titlesize": 14, "text.color": "#183840",
                         "axes.labelcolor": "#39595f", "axes.titleweight": "bold"})
    _geometry(plt, matrix, output)
    _tradeoff(plt, output)
