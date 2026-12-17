"""生成第一轮横穿的空间切片和全体配对射线的状态构成。"""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.patches import Patch
import numpy as np

from counterfactual import compare, RUN, STATES
from embodied_navigation.localization_mapping.probability_map import map_query as mq

plt.rcParams.update({"font.sans-serif": ["Noto Sans CJK JP", "DejaVu Sans"],
                     "axes.spines.top": False, "axes.spines.right": False,
                     "axes.labelcolor": "#41536B", "text.color": "#172941",
                     "axes.edgecolor": "#B3C1CD", "xtick.color": "#42546A",
                     "ytick.color": "#42546A", "axes.unicode_minus": False})
COLORS = ("#D85232", "#03867C", "#C7D4E3", "#7363AF")
LABELS = ("仍在旧前景深度", "命中被遮挡的原回波", "无交点", "其他深度")
ARMS = dict(S2="原树", D1="等五帧", D2="跨帧确认", B1="穿空清退", B2="加背景见证", C2="清退后回填")
SEQUENCES = ("Dynamic01", "Dynamic03")


def legend(fig):
    handles = [Patch(facecolor=c, label=t) for c, t in zip(COLORS, LABELS)]
    fig.legend(handles=handles, loc="upper left", bbox_to_anchor=(.043, .884),
               frameon=False, ncol=4, fontsize=11, handlelength=1.1)


def footprint(seq, coords, labels, out):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.1))
    fig.subplots_adjust(left=.06, right=.977, top=.77, bottom=.17, wspace=.18, hspace=.38)
    fig.text(.052,.93, seq+"   /   面板离开后，从原来被挡住的位置还能看到什么？",
             fontsize=19, weight="bold")
    legend(fig)
    for ax, (arm, title) in zip(axes.flat, ARMS.items()):
        values = labels[arm]
        steps = [np.linspace(-1.9, 1.9, 77), np.linspace(-.9, .9, 37)]
        n = np.stack([np.histogram2d(*coords[values == i].T, bins=steps)[0] for i in range(4)])
        win = np.argmax(n, axis=0)
        win[n.sum(axis=0) == 0] = 4
        ax.imshow(win.T, origin="lower", interpolation="nearest", extent=(-1.9, 1.9, -.9, .9),
                  cmap=ListedColormap([*COLORS, "#F1F4F6"]), vmin=0, vmax=4)
        ax.set_title(f"{arm}  {title}     背景 {(values==1).mean():.1%}", loc="left", fontsize=12)
        ax.set_xticks([-1.5, 0, 1.5])
        ax.set_yticks([-.75, 0, .75])
        ax.tick_params(labelsize=9, length=2)
    fig.text(.052,.085, f"首次横穿，原树无注入和仅遮挡时都能命中背景的 {len(coords):,} 条射线。横轴为横穿方向，纵轴为高度，单位为米。", fontsize=11)
    fig.text(.052,.04, "每 5 cm 格显示票数最多的复查结果，近白色为无样本。百分比按射线计。各算法读取真实八叉树快照，未向算法提供面板标签。", fontsize=10, color="#526784")
    fig.savefig(out/(seq+"-geometry.png"), dpi=155)
    plt.close(fig)


def overview(out):
    with (out/"DBC-panel.csv").open() as f:
        data = {(row["seq"],row["arm"]):row for row in csv.DictReader(f) if row["scope"] == "all"}
    fig, axes = plt.subplots(1, 2, figsize=(13, 6.4))
    fig.subplots_adjust(left=.15, right=.973, top=.74, bottom=.17, wspace=.39)
    fig.text(.052,.93,"同一批射线，横穿后 1.6 至 4.6 秒的地图查询", fontsize=19, weight="bold")
    legend(fig)
    for ax, seq in zip(axes, SEQUENCES):
        n = int(data[seq,"S2"]["n"])
        ax.set_title(f"{seq}    {n:,} 条射线", loc="left", fontsize=13, pad=13)
        for y, (arm, label) in enumerate(ARMS.items()):
            q = data[seq, arm]
            x = 0.
            for cat, color in zip(STATES, COLORS):
                f = int(q[cat])/n
                ax.barh(y, f, left=x, color=color, height=.62)
                if f >= .048:
                    ax.text(x+f/2, y, f"{f:.1%}", ha="center", va="center",
                            color="#162230" if cat=="unknown" else "white", fontsize=7 if f < .09 else 10)
                x += f
        ax.set(xlim=(0,1), ylim=(5.55,-.55), xticks=np.arange(0,1.01,.25), yticks=range(6))
        ax.set_xticklabels(["0", "25%", "50%", "75%", "100%"])
        ax.set_yticklabels([k+"  "+v for k,v in ARMS.items()], fontsize=10)
        ax.tick_params(length=0, pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.052,.047,"S2 为有受控横穿的原树。C2 的直接对照为只清退的 C1，已逐项核验 C1 与 B1 等价。按射线统计，不能换算成真实行人的动态识别率。", fontsize=10, color="#526784")
    fig.savefig(out/"outcomes.png", dpi=155)
    plt.close(fig)


if __name__ == "__main__":
    runs = Path(sys.argv[1])
    out = runs / "livo-ghost-maintenance" / RUN
    for seq in SEQUENCES:
        compare(runs, seq, "DBC", mq.renderer(out/"render.so"),
                lambda name, coords, labels: footprint(name, coords, labels, out))
    with (out/"DBC-checks.csv").open() as f:
        assert all(int(row["equal"]) for row in csv.DictReader(f))
    overview(out)
