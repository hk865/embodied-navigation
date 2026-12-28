"""准备原生街景、人物和医院资产。所有下载在项目数据卷按固定清单核对。"""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile
from tempfile import NamedTemporaryFile
import threading
import time
from urllib.parse import quote
import xml.etree.ElementTree as ET

from embodied_navigation.common.runtime_io import atomic_write_json, sha256_file
from embodied_navigation.project import data_root, project_root
from .launch import check_volume, git


SERVER = "https://omniverse-content-production.s3-us-west-2.amazonaws.com"
PREFIX = "Assets/Isaac/6.0/"
PEOPLE = "Isaac/People/"
HOSPITAL = "Isaac/Environments/Hospital/"
FURNITURE = "Isaac/Environments/Outdoor/Rivermark/dsready_content/"
SKY = "NVIDIA/Assets/Skies/Cloudy/abandoned_parking_4k.hdr"
ISTANBUL = "Asia_Turkey_Istanbul_walk_04_Cousin_12"
REVISION = "0a818e0711a49c71f25a6fd58c5822003ebaf785"
URBANVERSE = "https://huggingface.co/datasets/UCLA-VAIL/UrbanVerse-Training-Scenes-Sim-Ready"
ARCHIVE_SHA = "8f4604126e051a8eda3df85a41a6ec83da6059723dc3761fe8910c671d5bf631"
INDEX_SHA = {
    "people": "7d0f4d8849804c9da2c74fc267a54bddb6b6edc7e49baff4e7ed4c72fa212b0b",
    "hospital": "3ea88ff5231bcd2ba2469a719409f6099d6de57c3c7a62ee28bc1ece1800eb63",
}
_clients = threading.local()


def _get(path, params=None):
    import requests

    if not hasattr(_clients, "session"):
        _clients.session = requests.Session()
    for attempt in range(4):
        try:
            result = _clients.session.get(SERVER + path, params=params, timeout=(12, 60))
            result.raise_for_status()
            return result.content
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(1 + attempt)


def _inventory(kind):
    base = PEOPLE if kind == "people" else HOSPITAL
    params = {"list-type": 2, "prefix": PREFIX + base}
    entries = {}
    while True:
        page = ET.fromstring(_get("", params))
        for obj in page.findall("{*}Contents"):
            path = obj.findtext("{*}Key")[len(PREFIX):]
            group = path[len(base):].split("/")[0]
            if ".thumbs" in path or (kind == "people" and group not in ("Characters", "Animations", "MotionLibrary")):
                continue
            entries[path] = [int(obj.findtext("{*}Size")), obj.findtext("{*}ETag").strip('"')]
        token = page.findtext("{*}NextContinuationToken")
        if not token:
            break
        params["continuation-token"] = token
    if kind == "hospital":
        entries[SKY] = [25661358, "51d2c85acfa4083d5209bee5ed3a18ff-4"]
    manifest_hash = hashlib.sha256(json.dumps(entries, sort_keys=True).encode()).hexdigest()
    if manifest_hash != INDEX_SHA[kind]:
        raise RuntimeError(f"官方清单发生变化，须复核清单及许可，实得 {manifest_hash}")
    return entries


def _etag(data, multipart):
    """按公开对象的分段格式复核传输完整性，另存独立 SHA-256。"""
    if not multipart:
        return hashlib.md5(data, usedforsecurity=False).hexdigest()
    step = 8 * 1024**2
    chunks = [hashlib.md5(data[i:i + step], usedforsecurity=False).digest() for i in range(0, len(data), step)]
    return hashlib.md5(b"".join(chunks), usedforsecurity=False).hexdigest() + f"-{len(chunks)}"


def _asset(root, name, size, tag, prefix=""):
    path = root / name
    path.resolve().relative_to(root.resolve())
    cached = path.is_file()
    data = path.read_bytes() if cached else _get("/" + PREFIX + prefix + quote(name))
    fingerprint = hashlib.sha256(data).hexdigest()
    measured = fingerprint if prefix == FURNITURE else _etag(data, "-" in tag)
    if len(data) != size or measured != tag:
        raise ValueError(f"对象校验不符，保留现场 {name}")
    if not cached:
        path.parent.mkdir(parents=True, exist_ok=True)
        with NamedTemporaryFile(dir=path.parent) as out:
            out.write(data)
            out.flush()
            os.link(out.name, path)
    return dict(path=name, bytes=size, reused=cached, sha256=fingerprint)


def _archive(assets):
    folder = assets / "urbanverse" / ISTANBUL
    folder.mkdir(parents=True, exist_ok=True)
    package = folder / "scene.tar"
    url = f"{URBANVERSE}/resolve/{REVISION}/{ISTANBUL}/scene.tar"
    if not package.exists():
        partial = folder / "scene.tar.part"
        subprocess.run(["curl", "--retry", "4", "--connect-timeout", "15", "-fLC", "-",
                        url, "-o", str(partial)], check=True)
        if sha256_file(partial) != ARCHIVE_SHA:
            raise ValueError("下载归档校验不符")
        partial.rename(package)
    if sha256_file(package) != ARCHIVE_SHA:
        raise ValueError("本地归档已变更，保留现场")
    with tarfile.open(package) as archive:
        files = []
        for member in archive.getmembers():
            dst = folder / member.name
            dst.resolve().relative_to(folder.resolve())
            if member.isdir():
                continue
            if not member.isfile():
                raise ValueError("归档含非常规条目")
            if not dst.exists():
                archive.extract(member, folder, filter="data")
            with archive.extractfile(member) as source:
                if sha256_file(dst) != hashlib.file_digest(source, "sha256").hexdigest():
                    raise ValueError(f"已有文件与归档不符，原样保留 {member.name}")
            files.append(member.name)
    return dict(url=url, sha256=ARCHIVE_SHA, bytes=package.stat().st_size, files=len(files))


def prepare_assets(kind):
    root = data_root()
    check_volume(root, 2 * 1024**3)
    assets = root / "runtime_assets/street"
    folder = root / "runs/street-game-simulation" / datetime.now(timezone.utc).strftime("assets-%Y%m%dT%H%M%S.%fZ")
    folder.mkdir(parents=True)
    print(folder, flush=True)
    meta = dict(branch=git("branch", "--show-current"), commit=git("rev-parse", "HEAD"),
                changes=git("status", "--porcelain", "-uall"), backup=None, source_bag=None,
                reproduce=[sys.executable, *sys.argv], kind=kind, status="incomplete",
                report="experiments/street-game-simulation/ARCHITECTURE.md")
    try:
        if kind == "urbanverse":
            meta.update(_archive(assets))
        else:
            target = assets / ("indoor" if kind == "hospital" else kind)
            prefix = ""
            if kind == "furniture":
                index = project_root() / "configs/simulation/street/furniture.json"
                prefix, items, digest = FURNITURE, json.loads(index.read_text()), sha256_file(index)
            else:
                items, digest = _inventory(kind), INDEX_SHA[kind]
            meta.update(origin=SERVER + "/" + PREFIX + prefix, index_sha256=digest,
                        root=str(target.relative_to(root)), files=len(items), bytes=sum(x[0] for x in items.values()))
            atomic_write_json(folder / "objects.json", items)
            with ThreadPoolExecutor(8) as pool:
                jobs = [pool.submit(_asset, target, k, *items[k], prefix) for k in sorted(items)]
                checks = [job.result() for job in jobs]
            atomic_write_json(folder / "checked.json", checks)
            meta["reused"] = sum(x["reused"] for x in checks)
        meta["status"] = "verified"
        print(meta["files"], meta["bytes"], flush=True)
    finally:
        atomic_write_json(folder / "manifest.json", meta, ensure_ascii=False, indent=2)
