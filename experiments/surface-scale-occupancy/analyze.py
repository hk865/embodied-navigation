"""复核全部帧及点分母，按相同点索引计算两两交集误差，记录输入与运行收据。"""
from pathlib import Path
import hashlib
import json
import subprocess
import sys
import numpy as np


def read(run, name):
    frame = np.genfromtxt(run / f"{name}.csv", delimiter=",", names=True)
    counts = (frame["fg"] + frame["bg"]).astype(int)
    residual = np.fromfile(run / f"{name}.f32", dtype=np.float32)
    assert len(residual) == counts.sum() and np.all(frame["commit"] == 1)
    assert np.all(counts == counts[0])
    d = residual.reshape(len(frame), -1)
    assert np.array_equal((d >= 0).sum(axis=1), frame["matched"])
    groups = {}
    names = (run / f"{name}.csv").read_text().splitlines()[1:]
    for start in range(0, len(frame), 66):
        data = frame[start:start+66]
        assert np.array_equal(data["frame"], np.arange(66))
        assert len(set(row.split(",")[0] for row in names[start:start+66])) == 1
        arm = names[start].split(",")[0]
        groups[int(data["dynamic"][0]), arm] = (data[7:], d[start+7:start+66])
    samples = 1 if name.startswith("d") else 2
    assert len(groups) == (2*samples if name.endswith("slots") else (8 if samples==1 else 20))
    return groups


def stats(groups, scene, arm):
    def collect(label):
        return tuple(np.concatenate(rows) for rows in zip(*(g[scene, label] for g in groups)))

    f, d = collect(arm)
    base, b = collect("base")
    assert np.array_equal(base["fg"], f["fg"])
    common = (b >= 0) & (d >= 0)
    keep = (base["tracking"] > 0) & (f["tracking"] > 0)
    rms = lambda x: float(np.sqrt(np.mean(x**2))) if x.size else None
    errors = lambda x: float(np.mean(x[common])*1000) if common.any() else None
    # 拒绝时保留注入的先验，避免只比较能成功求解的容易帧。
    delta = np.sqrt(15**2 + 18**2 + 20**2)
    all_pos = np.where(f["tracking"], f["mm"], delta)
    records = dict(
        n=len(f), tracking=int(f["tracking"].sum()), mm=rms(all_pos),
        deg=rms(np.where(f["tracking"], f["deg"], .35)),
        common_frames=int(keep.sum()), pair_mm=rms(f["mm"][keep]), pair_base_mm=rms(base["mm"][keep]),
        common_pts=int(common.sum()), common_mae=errors(d), base_mae=errors(b),
        common_p90=float(1000*np.percentile(d[common],90)) if common.any() else None,
        base_p90=float(1000*np.percentile(b[common],90)) if common.any() else None,
        coverage=float(f["matched"].sum()/f["bg"].sum()*100),
        mean_angle_deg=float(f["angsum"].sum()/f["matched"].sum()) if f["matched"].sum() and f["angsum"].sum() else None,
        dynamic_points=int(f["fg"].sum()), associated=int(f["leaked"].sum()), selected=int(f["dyn_sel"].sum()),
        selected_static=int(f["bg_sel"].sum()), anchor=int(f["anchors"][58::59].sum()),
        remain=int(f["retained"][58::59].sum()), frozen=int(f["frozen"][58::59].sum()),
        peak=int((f["track_surfaces"]+f["pending"]).max()),
        return_frame_mm=rms(all_pos[f["frame"]>=56]))
    return records


def sha(p):
    with p.open("rb") as src:
        return hashlib.file_digest(src, "sha256").hexdigest()


def main():
    run, root = map(Path, sys.argv[1:])
    root = root/"embodied-navigation"
    seeds = [str(x) for x in range(101,106)]
    scene_maps = [read(run, name) for name in seeds]
    result = {}
    for scene, dataset, groups in [
        (0,"static",scene_maps), (1,"moving",scene_maps),
        (0,"d01",[read(run, "d01-full")]), (0,"d03",[read(run, "d03-full")]),
    ]:
        result[dataset] = {}
        for scene_id, arm in groups[0]:
            if scene_id != scene:
                continue
            item = stats(groups, scene, arm)
            result[dataset][arm] = item
            item["per_trial_mm"] = [stats([g], scene, arm)["mm"] for g in groups]
            print(dataset, arm, " ".join(f"{item[k]:.2f}" if item[k] is not None else "-"
                  for k in "tracking mm deg coverage common_mae base_mae selected remain anchor peak".split()))
    splits = {name: read(run, name+"-slots") for name in [*seeds,"d01","d03"]}
    for scene, dataset, names in ((0,"static",seeds),(1,"moving",seeds),(0,"d01",["d01"]),(0,"d03",["d03"])):
        groups = [splits[name] for name in names]
        for arm in ("base","one"):
            item = stats(groups, scene, arm)
            if arm in result[dataset]:
                for k in ("mm","common_mae","tracking","coverage","selected"):
                    assert np.allclose(item[k],result[dataset][arm][k])
            else:
                item["per_trial_mm"] = [item["mm"]]
                result[dataset][arm] = item
            f = np.concatenate([g[scene,arm][0] for g in groups])
            rate = float(f["ambiguous"].sum()/f["bg"].sum()*100)
            result[dataset][arm]["ambiguous_pct"] = rate
            print(dataset, arm, "歧义率", round(rate,2), "覆盖",round(item["coverage"],2),
                  "误差",round(item["mm"],2),"前景",item["dynamic_points"])
    (run/"summary.json").write_text(json.dumps(result, indent=2, allow_nan=False))
    source = Path(__file__).resolve().parent
    git = lambda *args: subprocess.check_output(["git", *args], text=True).strip()
    streams = [root/"runs"/p/"observations.umcobs" for p in
               ("unified-surface-observation/m3dgr_d01", "m3dgr-dynamic03-outdoor-ablation/arm2_stage1_hook1")]
    paths = [*streams, *[src for src in source.iterdir() if src.is_file()], run/"probe", run/"summary.json",
             run/"export_observations", run/"d01.xyz", run/"d03.xyz"]
    paths.extend(run/(key+ext) for key in [*seeds,"d01-full","d03-full"] for ext in (".f32",".csv"))
    paths.extend(run/(key+"-slots"+ext) for key in [*seeds,"d01","d03"] for ext in (".f32",".csv"))
    manifest = dict(branch=git("branch","--show-current"), head=git("rev-parse","HEAD"),
                    status=git("status","--short","-uall"), diff=git("diff","HEAD"),
                    input_reader=git("rev-parse","7e4bc58"), outcome="complete", backup=None,
                    output="summary.json", report="experiments/surface-scale-occupancy/REPORT.md",
                    command="bash experiments/surface-scale-occupancy/run.sh",
                    coordinate_system="合成真值机体系首回波与世界系解析平面；实包采用统一观测流的 IMU 系点、T_W_I 和校准时间戳。无新外参。",
                    source_bags=["M3DGR_Dynamic01","M3DGR_Dynamic03"], active_inputs="只读已导出的观测流及带标签的受控合成序列，不直接读取原包。",
                    coverage="5 个独立种子，静态和运动各 10 臂，实包 2×8 臂。独立诊断重跑单槽和多槽对照，并补出两条实包单槽。全部 66 帧，暖机 7 帧。真值与实包参考分表。",
                    sha256={str(p):sha(p) for p in paths})
    (run/"manifest.json").write_text(json.dumps(manifest,ensure_ascii=False,indent=2))


if __name__ == "__main__":
    main()
