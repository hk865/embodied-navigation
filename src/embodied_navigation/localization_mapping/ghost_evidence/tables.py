"""按固定分母整理各臂对照。原始稠密票与独立光束仍由逐面、逐束文件保存。"""

from __future__ import annotations

from collections import defaultdict
import importlib
from pathlib import Path

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from .holdout import load_scoring
from .records import DEVELOPMENT, Replay
from .study import write_csv


def panel_list(root):
    """每次基准只登记一份，录制探针另列，追加的候选只读取本次输出。"""
    for seq in DEVELOPMENT:
        cpu = "E" if seq == "Hilti_Exp18" else "P"
        yield "reference", root/"reference"/cpu/seq, None
        for cpu in ("E", "P"):
            yield "panels", root/"panels"/cpu/seq, root/"holdout"/cpu/seq
            yield "recorded", root/"recorded"/cpu/seq, root/"recorded-holdout"/cpu/seq
        for d in sorted((root/"candidates").iterdir()):
            if (d/"panels"/"P"/seq/"panel.json").is_file():
                yield d.name, d/"panels"/"P"/seq, d/"holdout"/"P"/seq


def add_counts(tables, key, summary):
    row = dict(**key, frames=summary["frames"], missing=summary["missing_scans"],
               max_alignment_s=summary["max_alignment_s"], **summary["alternatives"]["primary"])
    for stage in ("proposal", "selected", "clustered"):
        d = summary[stage+"_detail"]
        for metric in ("records", "versions", "boxes"):
            for name in ("count", "area_m2", "volume_m3"):
                row["_".join((stage, metric, name))] = d[metric][name]
        for category in ("versions", "records"):
            for window in ("past", "future", "later"):
                bins = d[category][window]
                votes = {"votes_"+k: n for k, n in bins["votes"].items()}
                tables["windows"].append(dict(**key, stage=stage, category=category, window=window,
                                              **{k: v for k, v in bins.items() if k != "votes"}, **votes))
        if "duration" in d:
            life = d["duration"]
            tables["duration"].append(dict(**key, stage=stage, versions=d["versions"]["count"],
                                            left=life["left"], right=life["right"],
                                            **{f"{k}_{q}": v for k in ("span_s", "retained_s")
                                               for q, v in zip(("min", "median", "p90", "max"), life[k])}))
    tables["matrix"].append(row)
    for mode, count in summary["alternatives"].items():
        tables["sensitivity"].append(dict(**key, mode=mode, **count))


def holdout_rows(tables, key, path, arm):
    report = load_json(path/"summary.json")
    stages = report["summary"][arm]
    if stages is None:
        raise ValueError(f"当前对照缺失该臂的全部留出测距 {path} {arm}")
    for mask, row in stages.items():
        for tag in ("now", "later"):
            result = row[tag]
            base = report["summary"]["00O"][mask][tag]
            change = (100*(result["covered"]-base["covered"])/result["n"] if result["n"] else None)
            summary = dict(**key, subset=mask, when=tag, frames=row["frames"],
                           gained=row["gained"], lost=row["lost"], coverage_change_pp=change,
                           **{k: v for k, v in result.items() if not k.endswith("_mm")})
            for metric in ("native_mm", "common_mm", "base_common_mm"):
                summary[metric+"_median"], summary[metric+"_p90"] = result[metric] or (None, None)
            tables["holdout"].append(summary)
    if arm == "00O":
        for label, counts in report["subset_votes"].items():
            tables["first_intersection"].append(dict(**key, subset=label, **counts))


def event_rows(tables, key, root):
    report, revisit = (load_json(root/name) for name in ("summary.json", "revisit.json"))
    scalar = {k: v for k, v in revisit.items() if isinstance(v, int)}
    for kind in ("independent", "core", "shared"):
        data = report[kind]
        tables["events"].append(dict(**key, source=kind, n=report["events"], checked=report["checked"],
                                     discordant=report["discordant"], missing_scans=report["missing_scans"],
                                     **{k: v for k, v in data.items() if isinstance(v, int)}))
    for mode in ("default", "tight", "wide", "cross_box"):
        results = {"linked_"+k: n for k, n in revisit[mode].items()}
        tables["revisit"].append(dict(**key, mode=mode, **scalar, **results))


def collect(results: Path, source_tree: Path, frontend: Path, destination: Path):
    """重复验证输入摘要和数据完整性，不重复运行几何评分。"""
    _, hashes = load_scoring(source_tree)
    trajectory = importlib.import_module("joint_livo_audit.trajectory")
    hashes[trajectory.__file__] = sha256_file(Path(trajectory.__file__))
    tables, checked = defaultdict(list), {}
    for experiment, panel, holdout in panel_list(results):
        meta = load_json(panel/"panel.json")
        if meta["missing"]:
            raise ValueError(f"原始臂仍不完整 {panel}")
        seq = meta["sequence"]
        identity = dict(sequence=seq, cpu=meta["cpu"], experiment=experiment)
        for arm, folder in meta["paths"].items():
            if arm == "00O" and experiment not in ("reference", "panels"):
                continue
            key = dict(**identity, arm=arm)
            if folder not in checked:
                record = Replay(Path(folder)).identity()
                trace = np.loadtxt(Path(folder)/"post_vio_odometry.tum", ndmin=2)
                checked[folder] = dict(sha256=record["sha256"], health=trajectory.health(trace),
                                       updates=record["update_count"], planes=record["map_count"],
                                       cfg=record["receipt"]["config"], extrinsic=record["transform"])
            info = checked[folder]
            tables["inputs"].append(dict(**key, folder=folder, **{"same_"+k: v for k, v in meta["checks"][arm].items()},
                                          update_frames=info["updates"], map_frames=info["planes"],
                                          max_jump1s_m=info["health"]["max_jump1s_m"],
                                          first_jump_at_s=info["health"]["first_jump_at_s"]))
            for sample in meta["targets"]:
                path = panel/arm/sample
                previous = load_json(path/"input.json")
                if any(info["sha256"][k] != v for k, v in previous["sha256"].items()):
                    raise ValueError(f"原始输入已更改 {folder}")
                data = load_json(path/"summary.json")
                if data["frames"] != len(meta["targets"][sample]):
                    raise ValueError(f"取样不全 {path}")
                sample_key = dict(**key, sample=sample)
                add_counts(tables, sample_key, data)
                if holdout and (experiment != "recorded" or sample == "all"):
                    holdout_rows(tables, sample_key, holdout/sample, arm)
            if arm == "J":
                event_rows(tables, key, results/"candidates"/experiment/"events"/meta["cpu"]/seq)
            if arm == "recorded":
                stock = meta["stock"]
                for trace, relation in stock["recorded_relation"].items():
                    tables["stock"].append(dict(**key, trace=trace, same_init=stock["same_init"],
                                                same_windows=stock["same_windows"], listed=stock["has_planes"],
                                                path=stock["path"], **relation))
    base = load_json(results/"panels"/"P"/"Dynamic01"/"00O"/"all"/"input.json")
    for label in ("dev-off-P", "dev2-off-P"):
        folder = frontend/label/"Dynamic01"/"00O"
        control = Replay(folder).identity()
        shared = ("planes.bin", "updates.bin", "aft_mapped_to_init.tum", "post_vio_odometry.tum",
                  "windows.csv")
        tables["controls"].append(dict(label=label, folder=str(folder),
                                       **{k: control["sha256"][k] == base["sha256"][k] for k in shared}))
        checked[str(folder)] = dict(sha256=control["sha256"], cfg=control["receipt"]["config"])
    destination.mkdir(parents=True, exist_ok=False)
    for name, rows in tables.items():
        write_csv(destination/(name+".csv"), rows)
    audit = dict(tables={k: len(v) for k, v in tables.items()}, inputs=checked, scoring=hashes)
    atomic_write_json(destination/"verified.json", audit, indent=2, ensure_ascii=False, allow_nan=False)
    print(destination, audit["tables"], "输入数", len(checked))
