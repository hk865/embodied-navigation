"""同一时标拼排四个独立试次，显示画面到达时最近一整圈的真实实例回波数。"""
import argparse
import json
import subprocess
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont


ZONES = dict(stairs="楼梯平台", corridor="走廊", room="会议室", lobby="接待大厅")
SIZE = (1572, 996)
INK, PALE, AQUA = "#0d1822", "#b6cad4", "#70e0c4"


@lru_cache(maxsize=10)
def font(size, bold=False):
    name = "NotoSansCJK-" + ("Bold" if bold else "Regular") + ".ttc"
    return ImageFont.truetype(name, size, index=2)


def load(run, zone):
    root = run/zone
    path = run/"scans"/(zone+".npz")
    if path.exists():
        root = path.resolve().parent
    meta = json.loads((root/"timing.json").read_text())
    with np.load(root/(zone+".npz")) as f:
        counts = dict(zip(f["stamp_ns"].tolist(), (f["person"] == 1).sum(axis=1).tolist()))
    if meta["zone"] != zone or sum(counts.values()) != json.loads((root/"scan.json").read_text())["person"]:
        raise ValueError("画面与标签不一致")
    return root, meta["frames"], counts


def render(panels, k, n):
    canvas = Image.new("RGB", SIZE, INK)
    draw = ImageDraw.Draw(canvas)
    draw.text((18,34), "行人横穿与遮挡", font=font(30,True), anchor="lm", fill="white")
    draw.text((265,36), "Isaac Sim    /    Office    /    四个独立固定机位", font=font(20), anchor="lm", fill=PALE)
    draw.text((SIZE[0]-20,34), f"t = {k/20:05.2f} s", font=font(26,True), anchor="rm", fill=AQUA)
    for i, (zone, (root, frames, counts)) in enumerate(panels.items()):
        x, y = 12+(i%2)*780, 68+(i//2)*444
        rec = frames[k]
        if abs(rec["t"]-k/20)>1e-6:
            raise ValueError("图像时间中断")
        with Image.open(root/"frames"/rec["path"]) as img:
            canvas.paste(img,(x,y))
        hits = counts.get(rec["latest_scan"])
        draw.rounded_rectangle((x+12,y+12,x+176,y+54), 6, fill=INK)
        draw.text((x+25,y+32),f"0{i+1}",font=font(19,True),anchor="lm",fill=AQUA)
        draw.text((x+66,y+32),ZONES[zone],font=font(22,True),anchor="lm",fill="white")
        draw.rounded_rectangle((x+573,y+12,x+756,y+54), 6, fill=INK)
        draw.text((x+584,y+32),"行人回波",font=font(18),anchor="lm",fill=PALE)
        draw.text((x+742,y+32),str(hits) if hits is not None else "—",
                  font=font(23,True),anchor="rm",fill=AQUA if hits else "white")
    draw.text((18,969),"OS1  32 线   ·   10 Hz    /    回波数取最近完成的一圈，按仿真实例标注",
              font=font(19),anchor="lm",fill=PALE)
    draw.text((1554,969),"步行速度   1.08 m/s",font=font(19),anchor="rm",fill="white")
    draw.rectangle((0,990,round((k+1)/n*SIZE[0]),995), fill=AQUA)
    return canvas


def main(run):
    panels = {z:load(run,z) for z in ZONES}
    n = min(len(p[1]) for p in panels.values())
    width, height = SIZE
    cmd = ["ffmpeg","-loglevel","error","-n","-f","rawvideo","-pix_fmt","rgb24","-s",f"{width}x{height}",
           "-r","20","-i","pipe:0","-pix_fmt","yuv420p","-c:v","libx264","-threads","4","-preset","fast",
           "-crf","18","-movflags","+faststart",str(run/"walk.mp4")]
    with subprocess.Popen(cmd,stdin=subprocess.PIPE) as proc:
        for k in range(n):
            frame = render(panels,k,n)
            proc.stdin.write(frame.tobytes())
            if k==61:
                frame.save(run/"walk.jpg",quality=94)
    if proc.returncode:
        raise RuntimeError("视频编码失败")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    main(parser.parse_args().run)
