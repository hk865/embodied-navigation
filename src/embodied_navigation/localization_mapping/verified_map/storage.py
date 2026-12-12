"""持久化局部事实、提交顺序与回执；清单替换是唯一的落盘提交点。"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
from tempfile import NamedTemporaryFile

from embodied_navigation.common.runtime_io import load_json
from ..semantic_mapping.memory_ir.codec import decode_event, encode_event


def json_bytes(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(value):
    return hashlib.sha256(json_bytes(value)).hexdigest()


def durable_replace(path, content):
    """先同步完整文件，再同步包含替换目录项的目录。"""
    with NamedTemporaryFile(dir=path.parent, prefix=".pending-", delete=False) as stream:
        temporary = Path(stream.name)
        try:
            stream.write(content)
            stream.flush()
            os.fsync(stream.fileno())
            os.replace(temporary, path)
            directory_fd = os.open(path.parent, os.O_DIRECTORY)
            try:
                os.fsync(directory_fd)
            finally:
                os.close(directory_fd)
        finally:
            temporary.unlink(missing_ok=True)


class MapStorage:
    """清单记录显式会话及父版本，过期进程无法覆盖更新的提交。"""

    def __init__(self, directory, identity):
        self.directory = Path(directory)
        self.blocks = self.directory / "blocks"
        self.blocks.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "manifest.json"
        self.identity = identity
        self.commits = self.read_commits()
        self.pending_publication = None

    def read_commits(self):
        if not self.path.exists():
            return []
        manifest = load_json(self.path)
        if manifest["identity"] != self.identity:
            raise ValueError("map session or frozen projection configuration mismatch")
        return manifest["commits"]

    def put_block(self, value):
        content = json_bytes(value)
        key = hashlib.sha256(content).hexdigest()
        path = self.blocks / key
        if not path.exists():
            durable_replace(path, content)
        return key

    def get_block(self, key):
        if len(key) != 64 or any(char not in "0123456789abcdef" for char in key):
            raise ValueError("invalid map block digest")
        content = (self.blocks / key).read_bytes()
        if hashlib.sha256(content).hexdigest() != key:
            raise ValueError(f"map block checksum mismatch: {key}")
        return json.loads(content)

    def put_event(self, event):
        row = encode_event(event)
        # 大块几何与逐帧身份分开寻址，使多个观测可共享同一份局部成员。
        for field in ("members", "rays"):
            if field in row["fields"]:
                row["fields"][field] = {"block": self.put_block(row["fields"][field])}
        return self.put_block(row)

    def load_event(self, key):
        row = self.get_block(key)
        for field in ("members", "rays"):
            if field in row["fields"]:
                row["fields"][field] = self.get_block(row["fields"][field]["block"])
        return decode_event(row)

    def recover(self):
        for entry in self.commits:
            rows = self.get_block(entry["events"])
            yield entry, tuple(self.load_event(key) for key in rows)

    def commit(self, batch_id, fingerprint, end_offset, revision, events, boundaries, publication_parent):
        rows = [self.put_event(event) for event in events]
        entry = dict(batch_id=batch_id, fingerprint=fingerprint, end_offset=end_offset,
                     pose_revision=revision, events=self.put_block(rows),
                     boundaries=list(boundaries), publication_parent=publication_parent)
        commits = [*self.commits, entry]
        with (self.directory / "writer.lock").open("ab") as stream:
            fcntl.flock(stream, fcntl.LOCK_EX)
            published = self.read_commits()
            retry = self.pending_publication == commits and published == commits
            if published != self.commits and not retry:
                raise RuntimeError("stale map writer; reopen the published manifest")
            self.pending_publication = commits
            durable_replace(self.path, json_bytes(dict(identity=self.identity, commits=commits)))
            self.commits = commits
            self.pending_publication = None
