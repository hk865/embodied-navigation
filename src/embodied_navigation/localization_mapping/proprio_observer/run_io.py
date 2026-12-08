"""采集与训练共用的数据卷定位、配置及运行收据。"""

import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

from embodied_navigation.project import project_root

from .contract import PolicyMixSpec, TerrainMixSpec


def read_config(path):
    config = json.loads(Path(path).read_text(encoding="utf-8"))
    for key, spec in (("terrain_mixture", TerrainMixSpec), ("policy_mixture", PolicyMixSpec)):
        config[key] = dict(spec(config[key]).weights)
    return config


def run_root():
    env_file = project_root() / ".env.local"
    value = os.getenv("PROJECT_DATA_ROOT")
    if env_file.is_file():
        for line in env_file.read_text().splitlines():
            key, sep, val = line.removeprefix("export ").partition("=")
            if sep and key.strip() == "PROJECT_DATA_ROOT":
                value = val.strip().strip("\"'")
                break
    if not value:
        raise ValueError("请在当前检出的 .env.local 中配置 PROJECT_DATA_ROOT")
    project = Path(value).expanduser().resolve() / "embodied-navigation"
    if not project.is_dir() or project.is_relative_to(project_root()):
        raise ValueError("工程数据卷未挂载或位于源码目录")
    return project / "runs" / "proprio-observer"


def new_run(path):
    base = run_root().resolve()
    dest = (base / path).resolve()
    if dest == base or not dest.is_relative_to(base) or dest.is_relative_to(project_root()):
        raise ValueError("输出必须位于本体观测器数据卷的独立运行目录")
    dest.mkdir(parents=True, exist_ok=False)
    return dest


def write_manifest(directory, config, **extra):
    root = project_root()

    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()

    changed = git("diff", "--name-only", "HEAD").splitlines()
    changed += git("ls-files", "--others", "--exclude-standard").splitlines()
    # 收据记录相对路径和实际内容摘要，便于把未提交实现对应到后续提交。
    hashes = {}
    for name in changed:
        file = root / name
        if file.is_file() and not file.is_symlink():
            with file.open("rb") as stream:
                hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    receipt = {"branch": git("branch", "--show-current"), "commit": git("rev-parse", "HEAD"),
               "worktree": git("status", "--porcelain"), "worktree_files_sha256": hashes, "config": config,
               "command": sys.argv, **extra}
    path = Path(directory) / "manifest.json"
    staging = path.with_suffix(".tmp")
    staging.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, default=str) + "\n")
    staging.replace(path)
