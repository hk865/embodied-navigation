"""Per-request SCAN reference handoff, scoped to the owned child and sent odometry."""
from collections import OrderedDict, deque
import hashlib
import json
import os
from pathlib import Path
from threading import RLock

import numpy as np

CONSUMPTION_ACK_SCHEMA = "r85_scan_child_odometry_consumed/v1"
SCHEMA = CONSUMPTION_ACK_SCHEMA
ODOMETRY_ACK_SCHEMA = CONSUMPTION_ACK_SCHEMA


def reference_waypoints(route, consumed_position):
    """PCT point zero is its old planning origin, not a waypoint to revisit."""
    previous = np.asarray(consumed_position, dtype=float)
    result = []
    for value in route[1:]:
        point = np.asarray(value, dtype=float)
        if point.shape != (3,) or not np.isfinite(point).all():
            raise ValueError('pct_nonfinite_reference')
        if np.linalg.norm(point - previous) <= 1e-6:
            continue
        result.append(point)
        previous = point
    return result


def map_token(key):
    """散列全部七个冻结字段，供原生进程回执关联实际读取的块。"""
    return hashlib.sha256(json.dumps(key, sort_keys=True, separators=(',', ':'),
                                     allow_nan=False).encode()).hexdigest()


def _valid_key(key):
    return (isinstance(key, dict) and len(key) == 7
            and all(isinstance(key.get(k), str) and key[k] for k in ("map_id", "session_id", "config_digest"))
            and all(type(key.get(k)) is int and key[k] >= 0
                    for k in ("pose_revision", "end_offset", "as_of_ns", "epoch")))


def compatible_slice_keys(old, new):
    """执行中不能跨地图、会话、配置或历元，也不能回退任何时间水印。"""
    scope = ("map_id", "session_id", "config_digest", "epoch")
    marks = ("pose_revision", "end_offset", "as_of_ns")
    return (_valid_key(old) and _valid_key(new)
            and all(old[field] == new[field] for field in scope)
            and all(old[field] <= new[field] for field in marks))


class MapSliceCursor:
    """在最终发令点核对原子发布的切片，文件消失或损坏时撤销已经绑定的命令。"""

    def __init__(self, mailbox):
        self.path = Path(mailbox) / 'planner_map_slice.json'
        self._identity = None
        self._key = None
        self._bound = False
        self._retired = set()
        self._lock = RLock()
        self._payload = None

    def accepts(self, key):
        """拒绝同会话乱序及已退出的会话，允许新会话从首个日志前缀开始。"""
        if not _valid_key(key):
            raise ValueError('invalid_snapshot_key')
        scope = (key["map_id"], key["session_id"])
        old = self._key
        if scope in self._retired:
            return False
        if not old or scope != (old["map_id"], old["session_id"]):
            return True
        return key["epoch"] > old["epoch"] or (key["epoch"] == old["epoch"] and
            all(key[k] >= old[k] for k in ("pose_revision", "end_offset", "as_of_ns")))

    def retired_for(self, key):
        retired = self._retired.copy()
        if self._key:
            previous = self._key['map_id'], self._key['session_id']
            if previous != (key['map_id'], key['session_id']):
                retired.add(previous)
        return sorted(retired)

    def read(self):
        """一次读取固定文件内容；键和几何取自同一原子替换。"""
        with self._lock:
            try:
                stat = self.path.stat()
                identity = (stat.st_dev, stat.st_ino, stat.st_mtime_ns, stat.st_size)
                if self._identity != identity:
                    self._bound = True
                    # 只缓存实际打开的文件。并发原子替换时不能把新内容挂在旧文件标识上。
                    with self.path.open("rb") as stream:
                        opened = os.fstat(stream.fileno())
                        payload = json.load(stream)
                    if not os.path.samestat(opened, stat) or not os.path.samestat(opened, self.path.stat()):
                        return False, None
                    if payload.get("run_id", self.path.parent.parent.name) != self.path.parent.parent.name:
                        return False, None
                    key = payload['key']
                    if not self.accepts(key):
                        return False, None
                    retired = set(self.retired_for(key))
                    retired.update(tuple(scope) for scope in payload.get("retired_sessions", ()))
                    if (key['map_id'], key['session_id']) in retired:
                        return False, None
                    self._retired = retired
                    self._identity, self._key, self._payload = identity, key, payload
                return self._key, self._payload
            except FileNotFoundError:
                return (False if self._bound else None), None
            except (OSError, KeyError, ValueError, TypeError, AttributeError):
                return False, None

    def key(self):
        return self.read()[0]

    def matches(self, key):
        current = self.key()
        return current is not False and current == key


class ReferenceHandoff:
    """A failed handoff cannot revive; only a new request creates a new instance.

    The deadline covers child startup and the reference response, never route
    execution. Records on ROS topics are external inputs, so every receipt is
    matched to the request, child PID, frame and actual outgoing source stamp.
    """
    def __init__(self, request, pid, nonce, now, timeout_s):
        self.request = request
        self.snapshot_key = request.get("snapshot_key")
        self.pose_revision = self.snapshot_key["pose_revision"] if self.snapshot_key else 0
        self.pid = pid
        self.nonce = nonce
        self.timeout_s = timeout_s
        self.deadline = now + timeout_s
        self.sent_odometry = OrderedDict()
        self.consumed = None
        self.consumed_position = None
        self.reference_stamp = None
        self.reference_odometry_ack = None
        self.commit = None
        self._pending_maps = deque(maxlen=256)
        self.failure = None
        self.failure_event = None

    def advance_map(self, key):
        """保留同一子进程已发送的参考，旧代只允许结清在途的参考回执。"""
        if self.reference_stamp is not None:
            self._pending_maps.append((map_token(self.snapshot_key), self.pose_revision))
        self.snapshot_key = key
        self.pose_revision = key["pose_revision"]
        self.consumed = self.consumed_position = None

    def sent_body_pose(self, stamp_ns, position):
        self.sent_odometry[stamp_ns] = tuple(position)
        while len(self.sent_odometry) > 256:
            self.sent_odometry.popitem(last=False)

    def consume_ack(self, info):
        expected = dict(schema=ODOMETRY_ACK_SCHEMA, run_id=self.request['run_id'],
                        planner_epoch=self.request['seq'], planner_pid=self.pid,
                        localization_generation=self.pose_revision, startup_nonce=self.nonce,
                        source_frame_id=self.request['frame_id'], have_odom=True)
        if self.snapshot_key is not None:
            expected["consumed_map_token"] = map_token(self.snapshot_key)
        if self.failure or not isinstance(info, dict):
            return False
        if any(type(info.get(k)) is not type(v) or info[k] != v for k, v in expected.items()):
            return False
        stamp = info.get('source_stamp_ns')
        if type(stamp) is not int or stamp not in self.sent_odometry:
            return False
        if self.consumed is not None and stamp < self.consumed['source_stamp_ns']:
            return False
        self.consumed = dict(info)
        self.consumed_position = self.sent_odometry[stamp]
        return True

    def sent_reference(self, stamp, now):
        self.reference_stamp = list(stamp)
        self.reference_odometry_ack = dict(self.consumed)
        self.deadline = now + self.timeout_s

    def matches_reference(self, info, *, pending=False):
        if self.failure or self.reference_stamp is None or not isinstance(info, dict):
            return False
        if self.snapshot_key is not None:
            token, revision = info.get("consumed_map_token"), info.get("localization_generation")
            if not isinstance(token, str) or type(revision) is not int:
                return False
            if ((token, revision) != (map_token(self.snapshot_key), self.pose_revision)
                    and not (pending and (token, revision) in self._pending_maps)):
                return False
        return (info.get('run_id') == self.request['run_id']
                and type(info.get('reference_epoch')) is int
                and info['reference_epoch'] == self.request['seq']
                and type(info.get('planner_process_id')) is int
                and info['planner_process_id'] == self.pid
                and isinstance(info.get('reference_stamp'), list)
                and all(type(part) is int for part in info['reference_stamp'])
                and info['reference_stamp'] == self.reference_stamp)

    def accept_commit(self, info):
        if (self.commit is not None or not self.matches_reference(info, pending=True) or
                info.get('schema') != 'scan_route_definition/v1'
                or not isinstance(info.get('reference_content'), dict)
                or info['reference_content'].get('frame_id') != self.request['frame_id']
                or type(info.get('committed_reference_revision')) is not int
                or info['committed_reference_revision'] <= 0):
            return False
        self.commit = dict(info)
        return True

    def receive_status(self, info):
        if (not self.matches_reference(info, pending=True) or info.get('schema') != 'scan_reference_status/v1'
                or info.get('frame_id') != self.request['frame_id']):
            return False
        event, reason = info.get('event'), info.get('reason')
        if event not in ('reference_rejected', 'target_abandoned') or not isinstance(reason, str):
            return False
        # SCAN 清除目标后才发布放弃回执，跨话题传输时可能先于定义到达，也可能跨代晚到。
        self.fail('native_scan_' + event + ':' + reason, info)
        return True

    def fail(self, reason, event=None):
        if self.failure is None:
            self.failure = reason
            self.failure_event = event

    def check_timeout(self, now):
        if not self.failure and self.commit is None and now >= self.deadline:
            stage = 'reference_response'
            if self.reference_stamp is None:
                stage = 'odometry_ack' if self.consumed is None else 'reference_reader'
            self.fail('native_scan_' + stage + '_timeout')
        return self.failure

    def accepts_candidate(self, info):
        return (self.commit is not None and self.matches_reference(info)
                and info.get('committed_reference_revision') ==
                self.commit['committed_reference_revision'])
