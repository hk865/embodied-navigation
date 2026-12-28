"""复播私卷的三路视图索引。记录原包序列化载荷，不含图像、点坐标或位姿值。"""

import hashlib
import json
import re

from embodied_navigation.common.runtime_io import sha256_file
from .recording import matched_rows
from .rtx_audit import RGB, LIO_CLOUD, LIO_ODOMETRY


VIEW_INDEX = "private/view-input/index.jsonl"
VIEW_TOPICS = (RGB, LIO_CLOUD, LIO_ODOMETRY)


def fingerprint(stamp, payloads):
    """摘要直接取自 ROS 读出的原始 CDR，重序列化可能改变对齐填充字节。"""
    return dict(stamp_ns=stamp, cdr={
        name: dict(bytes=len(payloads[name]), sha256=hashlib.sha256(payloads[name]).hexdigest())
        for name in VIEW_TOPICS
    })


def write_index(folder, samples):
    """上游完整耗尽并通过尾段核验后，才把临时索引发布到私卷。"""
    path = folder / VIEW_INDEX
    (folder / "private").mkdir(mode=0o700)
    path.parent.mkdir(mode=0o700)
    partial = path.with_suffix(".partial")
    applied = 0
    with partial.open("x", encoding="utf-8") as stream:
        for stamp, payloads, _, updated in samples:
            stream.write(json.dumps(fingerprint(stamp, payloads), separators=(",", ":")) + "\n")
            applied += updated
    partial.rename(path)
    return applied


def verified_index(folder, comparison, ticks):
    """离线验收不依赖 ROS。核对封存字节、完整同步尾段和三路摘要的准确结构。"""
    path = folder / VIEW_INDEX
    files = {k: v for k, v in comparison["files"].items() if not k.startswith("estimates/")}
    if (not path.is_file() or path.resolve() != path or set(path.parent.iterdir()) != {path}
            or (folder / "view-input").exists() or (folder / "view-input").is_symlink()
            or "view-input" in comparison["metadata_sha256"]
            or files != {VIEW_INDEX: sha256_file(path)}):
        raise ValueError("视图索引与封存清单不符或混入旧包")
    count = comparison["paired"]
    if (type(count) is not int or not 0 < count <= len(ticks) or len(ticks) != comparison["sync_samples"]
            or count + comparison["camera_before_estimates"] != len(ticks) + 1
            or count != comparison["visual_updates"] + comparison["without_visual_update"]
            or ticks[-count] != comparison["first_ns"] or ticks[-1] != comparison["last_ns"]
            or any(a >= b for a, b in zip(ticks, ticks[1:]))):
        raise ValueError("视图索引与同步记录的覆盖范围不符")
    with path.open(encoding="utf-8") as stream:
        for stamp, line in matched_rows(ticks[-count:], stream):
            row = json.loads(line)
            if (not isinstance(row, dict) or set(row) != {"stamp_ns", "cdr"}
                    or type(row["stamp_ns"]) is not int or row["stamp_ns"] != stamp
                    or not isinstance(row["cdr"], dict) or set(row["cdr"]) != set(VIEW_TOPICS)
                    or line != json.dumps(row, separators=(",", ":")) + "\n"):
                raise ValueError("视图索引话题或时戳不符")
            for entry in row["cdr"].values():
                if (not isinstance(entry, dict) or set(entry) != {"bytes", "sha256"}
                        or type(entry["bytes"]) is not int or entry["bytes"] <= 0
                        or not isinstance(entry["sha256"], str) or not re.fullmatch("[0-9a-f]{64}", entry["sha256"])):
                    raise ValueError("视图索引载荷长度或摘要无效")
    return path


def checked_payloads(index, samples):
    """需要恢复画面时逐条核对两份原包中的载荷，拒绝多帧、缺帧和同戳异内容。"""
    with index.open(encoding="utf-8") as stream:
        for (stamp, wire, group, _), line in matched_rows(samples, stream):
            if json.loads(line) != fingerprint(stamp, wire):
                raise ValueError(f"原包与视图索引的三路 CDR 不一致 {stamp}")
            yield stamp, wire, group
