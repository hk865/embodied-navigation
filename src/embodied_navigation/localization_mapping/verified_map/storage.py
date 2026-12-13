"""持久化局部事实、提交顺序与回执；支持散文件兼容模式及连续打包归档模式。"""

from __future__ import annotations

import fcntl
import hashlib
import json
import os
from pathlib import Path
import queue
import struct
from tempfile import NamedTemporaryFile
import threading

from embodied_navigation.common.runtime_io import load_json
from ..semantic_mapping.memory_ir.codec import decode_event, encode_event

_PACK_HEADER = struct.Struct("<64sI")
_VALID_MODES = ("loose", "pack", "async_pack")


def json_bytes(value):
    """生成规范紧凑 UTF-8 JSON 字节串。"""
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def digest(value):
    """计算规范 JSON 数据的 SHA-256 摘要。"""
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
    """清单记录显式会话及父版本，支持散文件（loose）、同步打包（pack）与异步打包（async_pack）。"""

    def __init__(self, directory, identity, *, storage_mode: str = "loose"):
        if storage_mode not in _VALID_MODES:
            raise ValueError(f"unsupported storage_mode: {storage_mode!r}")
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.storage_mode = storage_mode
        self.blocks = self.directory / "blocks"
        self.pack_path = self.directory / "blocks.pack"
        if storage_mode == "loose":
            self.blocks.mkdir(parents=True, exist_ok=True)
        self.path = self.directory / "manifest.json"
        self.identity = identity
        self.commits = self.read_commits()
        self.pending_publication = None

        self._mem_blocks: dict[str, bytes] = {}
        self._pack_index: dict[str, tuple[int, int]] = {}
        self._staged_blocks: list[tuple[str, bytes]] = []
        self._staged_keys: set[str] = set()
        self._index_lock = threading.Lock()
        self._disk_commits = list(self.commits)
        self._async_error: BaseException | None = None
        self._write_queue: queue.Queue | None = None
        self._worker: threading.Thread | None = None
        self._closed = False

        if storage_mode in ("pack", "async_pack") and self.pack_path.is_file():
            self._load_pack_index()
        if storage_mode == "async_pack":
            self._write_queue = queue.Queue()

    def _load_pack_index(self):
        """扫描已有 blocks.pack，构建摘要到文件偏移的只读索引。"""
        with self.pack_path.open("rb") as stream:
            file_size = os.fstat(stream.fileno()).st_size
            pos = 0
            while pos + _PACK_HEADER.size <= file_size:
                header = stream.read(_PACK_HEADER.size)
                if len(header) < _PACK_HEADER.size:
                    break
                key_bytes, size = _PACK_HEADER.unpack(header)
                data_offset = pos + _PACK_HEADER.size
                if data_offset + size > file_size:
                    break
                key = key_bytes.decode("ascii")
                self._pack_index[key] = (data_offset, size)
                pos = data_offset + size
                stream.seek(pos)

    def read_commits(self):
        """读取并校验持久化清单中的提交链。"""
        if not self.path.exists():
            return []
        manifest = load_json(self.path)
        if manifest["identity"] != self.identity:
            raise ValueError("map session or frozen projection configuration mismatch")
        return manifest["commits"]

    def put_block(self, value):
        """写入内容寻址数据块；打包模式下仅缓存在内存，提交时批量追加。"""
        content = json_bytes(value)
        key = hashlib.sha256(content).hexdigest()
        if self.storage_mode == "loose":
            path = self.blocks / key
            if not path.exists():
                durable_replace(path, content)
            return key
        with self._index_lock:
            if key not in self._mem_blocks and key not in self._pack_index and key not in self._staged_keys:
                self._mem_blocks[key] = content
                self._staged_keys.add(key)
                self._staged_blocks.append((key, content))
        return key

    def get_block(self, key):
        """按 64 位 SHA-256 摘要读取并校验块内容。"""
        if len(key) != 64 or any(char not in "0123456789abcdef" for char in key):
            raise ValueError("invalid map block digest")
        if self.storage_mode == "loose":
            content = (self.blocks / key).read_bytes()
            if hashlib.sha256(content).hexdigest() != key:
                raise ValueError(f"map block checksum mismatch: {key}")
            return json.loads(content)
        with self._index_lock:
            content = self._mem_blocks.get(key)
            loc = self._pack_index.get(key) if content is None else None
        if content is None:
            if loc is None:
                raise FileNotFoundError(f"map block missing in pack: {key}")
            offset, size = loc
            with self.pack_path.open("rb") as stream:
                stream.seek(offset)
                content = stream.read(size)
            if len(content) != size:
                raise ValueError(f"map block checksum mismatch: {key}")
        if hashlib.sha256(content).hexdigest() != key:
            raise ValueError(f"map block checksum mismatch: {key}")
        if self.storage_mode in ("pack", "async_pack"):
            with self._index_lock:
                self._mem_blocks.setdefault(key, content)
        return json.loads(content)

    def put_event(self, event):
        """编码事件并将大数据字段分离存块。"""
        row = encode_event(event)
        # 大块几何与逐帧身份分开寻址，使多个观测可共享同一份局部成员。
        for field in ("members", "rays"):
            if field in row["fields"]:
                row["fields"][field] = {"block": self.put_block(row["fields"][field])}
        return self.put_block(row)

    def load_event(self, key):
        """解码事件及其关联数据块。"""
        row = self.get_block(key)
        for field in ("members", "rays"):
            if field in row["fields"]:
                row["fields"][field] = self.get_block(row["fields"][field]["block"])
        return decode_event(row)

    def recover(self):
        """按提交顺序流式恢复所有持久化事件。"""
        for entry in self.commits:
            rows = self.get_block(entry["events"])
            yield entry, tuple(self.load_event(key) for key in rows)

    def _flush_pack_batch(self, staged_blocks, commits, manifest_bytes):
        """持锁追加本批次所有新块到 blocks.pack，并原子替换 manifest.json。"""
        with (self.directory / "writer.lock").open("ab") as lock_stream:
            fcntl.flock(lock_stream, fcntl.LOCK_EX)
            published = self.read_commits()
            expected = self._disk_commits if self.storage_mode == "async_pack" else self.commits
            retry = self.pending_publication == commits and published == commits
            if published != expected and not retry:
                raise RuntimeError("stale map writer; reopen the published manifest")
            self.pending_publication = commits
            if staged_blocks:
                new_offsets = []
                buf_parts = []
                is_new_pack = not self.pack_path.exists()
                with self.pack_path.open("ab") as pack_stream:
                    base_offset = pack_stream.tell()
                    cursor = base_offset
                    for blk_key, blk_content in staged_blocks:
                        hdr = _PACK_HEADER.pack(blk_key.encode("ascii"), len(blk_content))
                        buf_parts.append(hdr)
                        buf_parts.append(blk_content)
                        data_offset = cursor + _PACK_HEADER.size
                        new_offsets.append((blk_key, data_offset, len(blk_content)))
                        cursor = data_offset + len(blk_content)
                    pack_stream.write(b"".join(buf_parts))
                    pack_stream.flush()
                    os.fsync(pack_stream.fileno())
                if is_new_pack:
                    dir_fd = os.open(self.directory, os.O_DIRECTORY)
                    try:
                        os.fsync(dir_fd)
                    finally:
                        os.close(dir_fd)
                with self._index_lock:
                    for blk_key, off, sz in new_offsets:
                        self._pack_index[blk_key] = (off, sz)
            durable_replace(self.path, manifest_bytes)
            self._disk_commits = commits
            self.pending_publication = None

    def _async_writer_loop(self):
        """后台归档线程：合并排队批次，在单一 writer.lock 下顺序写盘与 fsync。"""
        while True:
            item = self._write_queue.get()
            if item is None:
                self._write_queue.task_done()
                break
            done_count = 1
            stop_after = False
            try:
                staged_all = list(item[0])
                latest_commits, latest_manifest = item[1], item[2]
                # 合并当前排队中的连续小提交，减少不必要的 fsync 与清单重写。
                while True:
                    try:
                        nxt = self._write_queue.get_nowait()
                    except queue.Empty:
                        break
                    done_count += 1
                    if nxt is None:
                        stop_after = True
                        break
                    staged_all.extend(nxt[0])
                    latest_commits, latest_manifest = nxt[1], nxt[2]
                # 一旦某个前缀写入失败，后续清单也会引用缺块，必须只排空而不发布。
                if self._async_error is None:
                    self._flush_pack_batch(staged_all, latest_commits, latest_manifest)
            except BaseException as exc:  # noqa: BLE001 - 将异步落盘错误传回主线程
                self._async_error = exc
            finally:
                for _ in range(done_count):
                    self._write_queue.task_done()
            # 关闭标记可能和失败的写入在同一批次，不能再次等待队列。
            if stop_after:
                break

    def commit(self, batch_id, fingerprint, end_offset, revision, events, boundaries, publication_parent):
        """提交一批地图事件并持久化/异步排队更新清单。"""
        if self._async_error is not None:
            raise self._async_error
        rows = [self.put_event(event) for event in events]
        entry = dict(batch_id=batch_id, fingerprint=fingerprint, end_offset=end_offset,
                     pose_revision=revision, events=self.put_block(rows),
                     boundaries=list(boundaries), publication_parent=publication_parent)
        commits = [*self.commits, entry]
        if self.storage_mode == "loose":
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
            return
        with self._index_lock:
            staged = self._staged_blocks[:]
            self._staged_blocks.clear()
            self._staged_keys.clear()
        manifest_bytes = json_bytes(dict(identity=self.identity, commits=commits))
        if self.storage_mode == "pack":
            try:
                self._flush_pack_batch(staged, commits, manifest_bytes)
                self.commits = commits
            except BaseException:
                # 重试仍需相同内容块，内存索引命中不能证明它们已经落盘。
                with self._index_lock:
                    self._staged_blocks[:0] = staged
                    self._staged_keys.update(key for key, _ in staged)
                raise
            return
        with self._index_lock:
            if self._closed:
                raise RuntimeError("cannot commit to closed async_pack storage")
            # 只读先验以及恢复中途失败的会话都不应持有等待队列的常驻线程。
            if self._worker is None:
                worker = threading.Thread(target=self._async_writer_loop, daemon=True)
                worker.start()
                self._worker = worker
            self.commits = commits
            self._write_queue.put((staged, commits, manifest_bytes))

    def flush(self):
        """等待异步打包队列落盘完成并检查是否有后台写入异常。"""
        if self._write_queue is not None:
            self._write_queue.join()
        if self._async_error is not None:
            raise self._async_error

    def close(self):
        """刷盘并优雅停止后台归档线程。"""
        with self._index_lock:
            if self._closed:
                return
            self._closed = True
            if self._worker is not None:
                self._write_queue.put(None)
        if self._worker is not None:
            self._worker.join()
        if self._async_error is not None:
            raise self._async_error
