"""绘制真实相机相对位移、独立短窗方向和同一射线留出评测。"""
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

from embodied_navigation.localization_mapping.livo_research.effects import table_rows
from embodied_navigation.localization_mapping.livo_research.metrics import camera_poses
from audit import reference

FAMILIES = {"full": "11W 加历史维护", "grid": "00G", "watch": "11W 正常对照"}
POLICIES = {"base": "原轨迹", "conflict": "速度冲突", "continuous": "连续替换",
            "direct": "直接位移", "opposed": "仅反向触发"}
COLORS = ["#596276", "#c27119", "#8268bf", "#068977", "#1565ba"]


def folders(root, cpu, family):
    seq, arm = "Corridor02", "00G" if family == "grid" else "11W"
    yield "base", reference(root.parents[1], cpu, family, seq, arm)
    for key in list(POLICIES)[1:]:
        d = root/f"{key}-{family}-{cpu}"/seq/arm
        if (d/"receipt.json").exists():
            yield key, d


def displacement(root, dest):
    fig, axes = plt.subplots(3, 2, figsize=(13, 9), sharex=True, sharey=True)
    for row, (family, label) in enumerate(FAMILIES.items()):
        for col, cpu in enumerate(("P", "E")):
            panel = axes[row, col]
            times = np.linspace(50., 117., 671)
            for key, d in folders(root, cpu, family):
                trace = np.loadtxt(d/"post_vio_odometry.tum")
                valid, p, r = camera_poses(d, {0: trace}, times+trace[0, 0])[2][0]
                if not valid.all():
                    raise ValueError("missing segment")
                color = COLORS[list(POLICIES).index(key)]
                panel.plot(times, (p-p[0]) @ r[0, :, 2], label=POLICIES[key], color=color,
                           linestyle="--" if key == "opposed" else "-", linewidth=1.85)
            panel.axhline(0., color="#a7adc0", lw=.75)
            panel.set_title(f"{label}    ·    {cpu} 核", loc="left", fontsize=12)
            panel.grid(color="#e4e7ee", lw=.8)
            panel.set_xlim(50, 117)
            if not col:
                panel.set_ylabel("净前移（米）")
            if row == 2:
                panel.set_xlabel("首发后时间（秒）")
    fig.suptitle("首段长廊    |    沿第 50 秒相机光轴投影的位移", fontsize=17, x=.075, ha="left")
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper center", bbox_to_anchor=(.51, .937),
               ncol=5, frameon=False)
    fig.text(.075, .021, "同一输入和核型。各曲线使用自身第 50 秒的相机位置与朝向。没有全程真值或事后轨迹配准。", color="#506077")
    fig.subplots_adjust(top=.858, bottom=.10, left=.075, right=.97, hspace=.36, wspace=.1)
    fig.savefig(dest/"displacement.png", dpi=155)
    plt.close(fig)


def paired(root, dest):
    rows = [r for r in table_rows(root/"scores/pairs.csv")
            if r["part"] == "all" and r["sequence"] == "Corridor02"]
    measures = {"cover_pp": "覆盖率变化", "hit_pp": "10 厘米命中率变化"}
    fig, axes = plt.subplots(2, 2, figsize=(13, 8.5), sharex="col", sharey=True)
    columns = [(group, key) for group in FAMILIES for key in list(POLICIES)[1:]]
    labels = [f"{FAMILIES[group]}    {POLICIES[key]}" for group, key in columns]
    for i, (sensor, label) in enumerate((("depth", "留出深度"), ("avia", "留出激光"))):
        for j, (metric, title) in enumerate(measures.items()):
            ax = axes[i, j]
            for k, cpu in enumerate(("P", "E")):
                lookup = {(r["parent"], r["policy"]): float(r[metric]) for r in rows
                          if r["channel"] == sensor and r["cpu"] == cpu}
                values = [lookup[pair] for pair in columns]
                ax.scatter(values, np.arange(len(values)) + (k-.5)*.32,
                           label=cpu+" 核", color=("#1565ba", "#d37111")[k], s=27,
                           marker=("o", "D")[k], zorder=3)
            ax.set_title(f"{label}    ·    {title}", loc="left", fontsize=12)
            ax.set_yticks(np.arange(len(labels)), labels, fontsize=9)
            ax.set_ylim(len(labels)-.5, -.5)
            ax.axvline(0, c="#687588", lw=.8)
            if not j:
                ax.axvline(-.5, c="#c34256", lw=.9, linestyle="--")
            for y in (3.5, 7.5):
                ax.axhline(y, color="#d7dfea", lw=.8)
            ax.grid(axis="x", color="#e0e5ea", lw=.8)
            if i:
                ax.set_xlabel("相对同核母臂（百分点）")
    fig.suptitle("后续视角地图预测    |    真实面元快照，约 1 秒后查询", x=.05, ha="left", fontsize=16)
    fig.legend(*axes[0, 0].get_legend_handles_labels(), loc="upper right", ncol=2, frameon=False)
    fig.text(.05, .018, "两项均以全部留出有效射线为分母。右移为改善，红色虚线标示覆盖损失 0.5 个百分点。", color="#506077")
    fig.subplots_adjust(top=.90, bottom=.11, left=.224, right=.97, hspace=.25, wspace=.09)
    fig.savefig(dest/"rays.png", dpi=155)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    a = parser.parse_args()
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 10,
                         "axes.spines.top": False, "axes.spines.right": False,
                         "axes.spines.left": False, "axes.spines.bottom": False,
                         "axes.unicode_minus": False, "text.color": "#1c2c3f",
                         "axes.labelcolor": "#42546a", "xtick.color": "#42546a",
                         "ytick.color": "#42546a"})
    target = a.root/"figures"
    target.mkdir(exist_ok=True)
    displacement(a.root, target)
    paired(a.root, target)


if __name__ == "__main__":
    main()
