"""展示真实投影、平面展开和未来留出射线，图片不参与判定。"""

from __future__ import annotations

import json

import matplotlib
matplotlib.use("Agg")
from matplotlib import pyplot as plt
from matplotlib.colors import ListedColormap
import numpy as np

from embodied_navigation.localization_mapping.ghost_texture.archive import Sequence
from embodied_navigation.localization_mapping.ghost_texture.scoring import frozen, future, unroll
from embodied_navigation.localization_mapping.ghost_texture.support import inside, plane_grid, sample


DARK = "#152B3D"
GREEN = "#007F78"
ORANGE = "#C34725"
MUTED = "#53697A"
COLORS = ["#E1E8EE", "#008B82", "#DC602D", "#7F6CBB"]
LABELS = ["未知", "命中", "穿空", "遮挡"]


def style():
    plt.rcParams.update({"font.family": "Noto Sans CJK JP", "font.size": 12,
                         "axes.labelcolor": DARK, "text.color": DARK, "axes.edgecolor": "#CEDAE3",
                         "xtick.color": MUTED, "ytick.color": MUTED, "axes.unicode_minus": False,
                         "axes.spines.top": False, "axes.spines.right": False})


def trace(axis, history, score):
    """时间线左侧为输入，右侧为冻结后才读取的评分。"""
    axis.imshow(np.r_[history, score][None], extent=(-6, 6, 0, 1),
                cmap=ListedColormap(COLORS), vmin=0, vmax=3, aspect="auto")
    axis.set_xticks(np.arange(-6, 7, 3))
    axis.set_xticklabels(["−6 秒", "−3 秒", "快照", "+3 秒", "+6 秒"])
    axis.set_yticks([])
    for x in np.arange(-6., 6., .25):
        axis.axvline(x, color="white", lw=.7)
    axis.axvline(0, color=DARK, lw=2)
    axis.set_ylim(0., 1.)
    axis.text(.25, 1.35, "已观测的激光票", ha="center", transform=axis.transAxes)
    axis.text(.75, 1.35, f"留出评分    {sum(score == 2)} 次穿空    {sum(score == 1)} 次命中",
              ha="center", transform=axis.transAxes)


def patches(axis, gray, mask, title):
    axis.imshow(np.where(mask, gray, np.nan).reshape(9, 9),
                cmap="gray", vmin=0, vmax=255, interpolation="nearest")
    axis.set_title(title, fontsize=11, pad=7)
    axis.set_xticks([])
    axis.set_yticks([])
    axis.set_facecolor("#F9EDCE")


def explain(joint, images, geometry, path, output, name, ambiguous=False):
    style()
    data, pairs, _ = frozen(path / name)
    seq = Sequence(joint / "matrix" / name / "00O", images / name)
    ids = pairs["index"]
    adverse = name == "Dynamic03"
    with np.load(path / name / "background.npz") as bg:
        if ambiguous:
            candidates = ((data["frame"][ids] == 98) & (data["row"][ids] == 3705)
                          & pairs["mismatch"] & pairs["far"])
            rank = -pairs["cur_stamp"]
        elif adverse:
            candidates = (data["frame"][ids] == 58) & (data["row"][ids] == 2758) & pairs["repeat"]
            rank = pairs["zncc"]
        else:
            candidates = bg["strict"] & bg["unique"]
            rank = bg["delta"]
        selected = np.flatnonzero(candidates)
        k = selected[np.argmax(rank[selected])]
        gradient = bg["quality"][k].min()
    i = ids[k]
    stamp = data["stamp"][i]
    plane = unroll(data)[i:i+1]
    grid = plane_grid(plane)
    score = future(geometry / "scores" / (name + ".npz"), data)[i]
    with np.load(geometry / "history" / (name + ".npz")) as history:
        past = history["votes"][i]
    fig = plt.figure(figsize=(12.6, 8.9), facecolor="white")
    spec = fig.add_gridspec(3, 6, height_ratios=[3.1, 1.65, .21], wspace=.52,
                            hspace=.44, left=.068, right=.93, top=.825, bottom=.10)
    title = ("路面边缘的高相似度与持续穿空同时出现" if adverse else "静态背景上的纹理可以区分投影位置")
    if ambiguous:
        title = "两次穿空和光度冲突后，留出射线仍同时出现命中与穿空"
    fig.text(.065, .94, title, fontsize=21, weight="bold", color=DARK)
    fig.text(.066, .898, f"{name}   ·   快照 {data['frame'][i]}   ·   原始行 {data['row'][i]}"
             f"   ·   两视角相差 {pairs['angle'][k]:.2f}°   ·   取自原始彩色相机的灰度图", color=MUTED)
    samples, masks = [], []
    for j, (key, text) in enumerate((("ref", "参考观测"), ("cur", "比较观测"))):
        obs = seq.observe(pairs[key][k], stamp)
        uv = obs.camera.project(obs.optical(grid))
        ax = fig.add_subplot(spec[0, j*3:(j+1)*3])
        ax.imshow(obs.image, cmap="gray", vmin=0, vmax=255)
        ax.set_title(f"{text}    {obs.stamp - stamp:+.2f} 秒", pad=7)
        u, v = uv[0, 40]
        ax.plot(u, v, marker="o", mfc="none", mec="#00F6CB", mew=1.6, ms=17)
        ax.set_xticks([])
        ax.set_yticks([])
        vals, ok = sample(obs.image, uv)
        samples.append(vals[0])
        masks.append(ok[0])
        if j:
            shifted, valid = sample(obs.image, uv + [12., 0.])
            samples.append(shifted[0])
            ax.plot(u+12, v, marker="+", mec="#FFB649", mew=1.9, ms=9)
    use = inside(grid, plane[:, None, :])[0] & masks[0] & masks[1]
    titles = ("参考面上的 9 × 9 采样", f"按平面重投影    ZNCC {pairs['zncc'][k]:.3f}",
              f"向右错开 12 像素    ZNCC {pairs['shift_zncc'][k]:.3f}")
    for j, (sampled, heading) in enumerate(zip(samples, titles)):
        patches(fig.add_subplot(spec[1, j*2:(j+1)*2]), sampled,
                use if j < 2 else use & valid[0], heading)
    trace(fig.add_subplot(spec[2, :]), past, score)
    for j, (tag, color) in enumerate(zip(LABELS, COLORS)):
        fig.text(.068+j*.065, .023, "■", color=color, fontsize=12)
        fig.text(.084+j*.065, .023, tag, fontsize=10)
    fig.text(.93, .023, f"两块纹理中较小的梯度特征值比为 {gradient:.3f}。留出射线只用于评分。",
             ha="right", fontsize=10, color=MUTED)
    fig.savefig(output / (name + ("-mixed" if ambiguous else "") + ".png"), dpi=160)
    plt.close(fig)


def coverage(path, output):
    style()
    fig, axes = plt.subplots(1, 2, figsize=(12.6, 5.8))
    fig.subplots_adjust(left=.159, right=.938, bottom=.18, top=.755, wspace=.18)
    fig.text(.052, .894, "有几何矛盾的面元，能被相机复核的很少", fontsize=21, weight="bold")
    fig.text(.053, .832, "每段 33 个地图快照。按原始行计，允许同一面元跨时重复。横轴为候选数的平方根，标注为实际条数。",
             color=MUTED)
    rows = [("g", "几何组判为疑似"), ("in_image", "近 6 秒曾进入画面"),
            ("geometric_hit", "两条视线上激光同面"), ("reference", "参考纹理足够"),
            ("pair", "形成多视角几何对"), ("after_free_usable", "穿空后光度可比"), ("defer", "因纹理重现而延期")]
    for i, name in enumerate(("Dynamic01", "Dynamic03")):
        report = json.loads((path / name / "scores.json").read_text())["groups"]["g"]
        ax = axes[i]
        labels = [text for _, text in rows]
        values = np.array([report["flags"][key] for key, _ in rows])
        y = np.arange(len(rows))
        ax.barh(y, np.sqrt(values), .52, color=[DARK, "#54748A", "#54748A", "#54748A", "#54748A", GREEN, ORANGE])
        ax.set_yticks(y)
        ax.set_yticklabels(labels if not i else [""]*len(y))
        ax.set_xticks([])
        ax.tick_params(axis="both", length=0, pad=10)
        ax.set_title(name, loc="left", fontsize=14, weight="bold", pad=8)
        for x, n in zip(y, values):
            ax.text(np.sqrt(n)+1., x, f"{n:,}", va="center", weight="bold", color=DARK)
        ax.invert_yaxis()
        ax.set_xlim(0, 49.)
        ax.spines["bottom"].set_visible(False)
    data, _, _ = frozen(path / "Dynamic03")
    held = data["g"] & data["defer"]
    shifted = data["g"] & data["shift_defer"]
    frames = np.unique(data["frame"][held])
    where = f"快照 {frames[0]}" if len(frames) == 1 else f"{len(frames)} 个快照"
    fig.text(.053, .075, f"Dynamic03 的 {held.sum()} 条延期来自{where}。向右移 12 像素后，"
             f"延期 {shifted.sum()} 条，重合 {sum(held & shifted)} 条。", color=ORANGE, fontsize=12)
    fig.savefig(output / "coverage.png", dpi=160)
    plt.close(fig)
