"""在独立构建目录暂存原生规划器源码并按顺序应用补丁。"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import shutil
import subprocess

from embodied_navigation.project import project_root


def _file_hashes(root):
    return {
        path.relative_to(root).as_posix(): hashlib.sha256(path.read_bytes()).hexdigest()
        for path in sorted(root.rglob("*"))
        if path.is_file()
    }


def stage_scan_source(vendor_root, build_root):
    """暂存 SCAN，原始检出与已有构建均保持只读。"""
    return _stage_source("scan", vendor_root, build_root)


def stage_pct_source(vendor_root, build_root):
    """以同一补丁与哈希清单协议暂存 PCT。"""
    return _stage_source("pct", vendor_root, build_root)


def _stage_source(package, vendor_root, build_root):
    vendor_root = Path(vendor_root).resolve()
    build_root = Path(build_root).resolve()
    if build_root.is_relative_to(project_root()) or build_root.is_relative_to(vendor_root):
        raise ValueError("staging directory must be outside the checkout and vendor tree")
    build_root.mkdir(parents=True)
    workspace = build_root / "source"
    staged = workspace / "third_party" / package
    shutil.copytree(vendor_root, staged)
    source_files = _file_hashes(staged)
    patches = sorted((staged / "patches").glob("*.patch"))
    manifest = {
        "vendor_root": str(vendor_root),
        "staged_root": str(staged),
        "source_files_sha256": source_files,
        "patch_order": "filename",
        "patches": [],
        "status": "applying",
    }
    receipt = build_root / "source_stage.json"
    receipt.write_text(json.dumps(manifest, indent=2) + "\n")
    with (build_root / "patches.log").open("x") as log:
        for patch in patches:
            relative = patch.relative_to(workspace).as_posix()
            command = ["git", "apply", "--ignore-space-change", "--whitespace=nowarn", relative]
            applied = subprocess.run(command, cwd=workspace, stdout=log, stderr=log)
            manifest["patches"].append({
                "path": relative,
                "sha256": source_files[patch.relative_to(staged).as_posix()],
                "command": command,
                "returncode": applied.returncode,
            })
            manifest["status"] = "applying" if applied.returncode == 0 else "failed"
            receipt.write_text(json.dumps(manifest, indent=2) + "\n")
            applied.check_returncode()
    manifest.update(status="complete", staged_files_sha256=_file_hashes(staged))
    receipt.write_text(json.dumps(manifest, indent=2) + "\n")
    return staged
