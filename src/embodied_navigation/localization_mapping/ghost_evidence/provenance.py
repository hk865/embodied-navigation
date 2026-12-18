"""打包评分源码、配置快照、输入收据和本地复核结果。仅用于实验末尾。"""

from __future__ import annotations

import csv
from datetime import datetime, timezone
from importlib.metadata import version
from pathlib import Path
import platform
import shutil
import subprocess

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from .records import DEVELOPMENT
from .tables import panel_list


def save_file(source, destination, expected=None):
    """按摘要核验归档内容。配置文件可能来自多个同配置回放。"""
    destination.parent.mkdir(parents=True, exist_ok=True)
    digest = sha256_file(source)
    if expected is not None and digest != expected:
        raise ValueError(f"原始文件摘要变化 {source}")
    if not destination.exists():
        shutil.copyfile(source, destination)
    if sha256_file(destination) != digest:
        raise ValueError(f"归档校验不通过 {destination}")


def verify_panels(root):
    """不再运行评分，验证前后重复使用的基准记录和留出光束文件。"""
    counts = dict(panels=0, repeated_history=0, repeated_measurements=0, events=0)
    sources = {}
    for _, panel, holdout in panel_list(root):
        counts["panels"] += 1
        meta = load_json(panel/"panel.json")
        cpu, seq = meta["cpu"], meta["sequence"]
        if seq not in DEVELOPMENT:
            raise ValueError("实验包含未登记的验证序列")
        for name in meta["targets"]:
            p = panel/"00O"/name/"records.npz"
            q = root/"panels"/cpu/seq/"00O"/name/"records.npz"
            if p != q and q.is_file() and p.is_file():
                if sha256_file(p) != sha256_file(q):
                    raise ValueError(f"重复基准几何记录不一致 {p}")
                counts["repeated_history"] += 1
            if holdout and (holdout/name/"summary.json").exists():
                query = load_json(holdout/name/"summary.json")
                sources.update(query["sha256"])
                p, q = holdout/name/"00O.npz", root/"holdout"/cpu/seq/name/"00O.npz"
                if p != q and p.is_file():
                    if sha256_file(p) != sha256_file(q):
                        raise ValueError(f"重复基准测距不一致 {p}")
                    counts["repeated_measurements"] += 1
        if "J" in meta["paths"]:
            event = load_json(panel.parents[2]/"events"/cpu/seq/"summary.json")
            counts["events"] += event["events"]
            sources.update(event["sha256"])
    for path, digest in sources.items():
        if sha256_file(Path(path)) != digest:
            raise ValueError(f"外部输入变动 {path}")
    return counts


def snapshot(root, source_tree, verified):
    """只归档评分所需的联合源码。前端回放及原始包不复制。"""
    sources = {Path(p): h for p, h in verified["scoring"].items()}
    sources[next(p.parent for p in sources if p.name == "metrics.py")/"__init__.py"] = None
    for p, digest in sources.items():
        save_file(p, root/"material"/"joint"/p.relative_to(source_tree), digest)
    bags = set()
    for d, record in verified["inputs"].items():
        bags.add(record["cfg"]["mcap"])
        for name in ("frontend.yaml", "camera.yaml", "receipt.json"):
            digest = record["sha256"][name]
            save_file(Path(d)/name, root/"material"/"config"/digest/name, digest)
    with (root/"summary"/"stock.csv").open() as stream:
        stocks = {Path(r["path"]) for r in csv.DictReader(stream)}
    for stock in stocks:
        receipt = load_json(stock/"receipt.json")
        for key in ("aft_mapped_to_init", "post_vio_odometry"):
            if sha256_file(stock/(key+".tum")) != receipt[key]["sha256"]:
                raise ValueError(f"原版轨迹收据不一致 {stock}")
        save_file(stock/"receipt.json", root/"material"/"stock"/stock.parts[-3]/stock.parts[-2]/"receipt.json")
    return {d: {"metadata": sha256_file(Path(d)/"metadata.yaml"),
                "files": {f.name: f.stat().st_size for f in Path(d).glob("*.mcap")}} for d in sorted(bags)}


def seal(root: Path, source_tree: Path):
    """记录差分和源输入。清单自校验值另附，不让摘要自引用。"""
    verified = load_json(root/"summary"/"verified.json")
    checks = verify_panels(root)
    bags = snapshot(root, source_tree, verified)
    hashes = {}
    for p in sorted(root.rglob("*")):
        if (p.relative_to(root).parts[0] not in {"index", "cache", "manifest.json", "manifest.sha256"}
                and p.is_file()):
            hashes[str(p.relative_to(root))] = sha256_file(p)
    info = dict(
        branch=subprocess.check_output(["git", "branch", "--show-current"], text=True).strip(),
        commit=subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip(),
        patch="worktree.patch", patch_sha256=hashes["worktree.patch"], status="complete",
        finished=datetime.now(timezone.utc).isoformat(), root=str(root), checks=checks,
        development=DEVELOPMENT, inputs="summary/verified.json", bags=bags,
        entry="experiments/livo-ghost-evidence/reproduce.sh",
        reproduce='bash experiments/livo-ghost-evidence/reproduce.sh "$OUT/material/joint" "$NEW_RUN_NAME"',
        tables=verified["tables"], outputs=["summary", "paired", "figures", "candidates", "reference", "panels",
                                            "recorded", "holdout", "recorded-holdout"],
        ground_truth="未读动态逐点真值或定位真值，独立测距仅作事后评价",
        source="本次只读已有回放及实际事件记录。源包登记元数据和体积，回放输入见逐目录收据和摘要",
        frames="世界系为每次回放初始里程计系。位姿 T_WI，激光外参 T_IL。秒制采样及逐束实际时戳",
        backup="本地唯一运行目录。配置和联合评分源码副本在 material。外部回放与传感器原件依赖原路径，无异盘备份",
        protocol="protocol", report="REPORT.md", source_tree=str(source_tree),
        python=platform.python_version(), system=platform.platform(), blas_threads=1,
        dependencies={k: version(k) for k in ("numpy", "scipy", "PyYAML", "matplotlib")},
        files_sha256=hashes)
    path = root/"manifest.json"
    atomic_write_json(path, info, indent=2, ensure_ascii=False, allow_nan=False)
    (root/"manifest.sha256").write_text(f"{sha256_file(path)}  manifest.json\n")
    print(path, checks, len(hashes))
