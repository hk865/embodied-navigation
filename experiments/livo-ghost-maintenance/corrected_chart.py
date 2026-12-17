"""只显示首次复查前没有被另一轮面板再次遮挡的旧束，原图另存。"""
import csv
import sys
from pathlib import Path

import numpy as np
from figures import ARMS, COLORS, SEQUENCES, STATES, legend, plt


def chart(path):
    with (path/"censored.csv").open() as file:
        rows = {(r["seq"], r["arm"]):r for r in csv.DictReader(file)
                if (r["scope"],r["query"],r["horizon"]) == ("clear","own","first")}
    fig, axes = plt.subplots(1, 2, figsize=(13.2, 6.7))
    fig.subplots_adjust(left=.15, right=.975, top=.738, bottom=.19, wspace=.405)
    fig.text(.05,.927,"排除再次占据后，旧前景能否恢复成正确背景？", fontsize=20, weight="bold")
    legend(fig)
    for ax, seq in zip(axes, SEQUENCES):
        n = int(rows[seq,"S2"]["n"])
        ax.set_title(f"{seq}   /   {n:,} 条连续腾空射线", loc="left", fontsize=13, pad=12)
        for y, name in enumerate(ARMS):
            r = rows[seq,name]
            x = 0
            for i, (cat, color) in enumerate(zip(STATES,COLORS)):
                f = int(r[cat])/n
                ax.barh(y,f,left=x,height=.61,color=color)
                if f >= .047:
                    ax.text(x+f/2,y,f"{f:.1%}",ha="center",va="center",
                            color="#162230" if cat=="unknown" else "white",fontsize=7 if f < .09 else 10)
                x += f
        ax.set(xlim=(0,1),ylim=(5.55,-.55),xticks=np.arange(0,1.01,.25),yticks=range(6))
        ax.set_xticklabels(["0","25%","50%","75%","100%"])
        ax.set_yticklabels([k+"  "+v for k,v in ARMS.items()],fontsize=10)
        ax.tick_params(length=0,pad=6)
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.text(.05,.088,"原始激光观测被模拟横穿面板遮挡后，间隔 1.6 至 4.6 秒查询真实树快照。再次占据即截尾。仅按模拟面板判断腾空。",fontsize=10.5)
    fig.text(.05,.045,"各臂采用自身的激光位姿。C2 的直接对照 C1 与 B1 等价。旧前景、背景的深度容差均为 10 cm。",fontsize=10,color="#526784")
    fig.savefig(path/"unoccluded.png",dpi=130)
    plt.close(fig)


if __name__=="__main__":
    chart(Path(sys.argv[1]))
