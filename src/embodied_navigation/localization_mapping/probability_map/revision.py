"""对固定来源的局部地图做版本化发布。保留历史因子，只给出需重算的相关组。"""
from dataclasses import dataclass
from threading import Lock

import numpy as np

from ...common.geometry.rigid import as_transform, validate_rotation
from .store import Edit, ProbabilityMap, Snapshot


def audit_event(sequence, stage, frame, source, before, after, **metrics):
    """为外部回放生成可追溯记录。版本是本序列本实验中实际可见的提交序号。"""
    return dict(sequence=sequence, stage=stage, frame=frame, source=source,
                read_epoch=before, published_epoch=after, metrics=metrics)


@dataclass(frozen=True)
class Publication:
    serial: int
    world_odom: tuple
    local: Snapshot
    changed: tuple = ()
    lost_patches: tuple = ()
    invalidated_evidence: tuple = ()
    review: tuple = ()


def _affected(view, changed, revised):
    """不独立扣除同面行。用修订前身份和实际采用回执找整组依赖。"""
    factors = {use.factor for use in view.uses.values()
               if use.factor is not None and use.factor.status == "used"}

    def group(f):
        return f.update, f.prior, f.linearization, f.correlation_group

    def touches(f):
        return (any(r.key in changed for r in f.supports) or
                any(src.frame in revised for src in f.sources))

    hit = {group(f) for f in factors if touches(f)}
    return tuple(sorted((f for f in factors if group(f) in hit),
                        key=lambda f: (group(f), f.rows, f.sources)))


class RevisionStore:
    """局部坐标固定为 O。耗时重建在锁外，锁内只核对读版本并切换视图。"""

    def __init__(self, local=None):
        self._lock = Lock()
        self._head = Publication(0, tuple(np.eye(4).ravel()),
                                 ProbabilityMap().view if local is None else local)

    def read(self):
        with self._lock:
            return self._head

    def _publish(self, previous, result):
        with self._lock:
            if previous is not self._head:
                raise ValueError("修订基于过期快照")
            self._head = result
        return result

    def align(self, previous, world_odom):
        """全局刚体修正只替换 T_WO，局部缓存不失效。"""
        transform = as_transform(world_odom)
        validate_rotation(transform[:3, :3], "world_odom")
        return self._publish(previous, Publication(previous.serial+1, tuple(transform.ravel()),
                                                   previous.local))

    def revise(self, previous, apply):
        """回调仅编辑私有副本。保留原存储对遮挡证据和图块的保守失效策略。"""
        edit = Edit(previous.local)
        apply(edit)
        change = edit.freeze()
        lost = set(change.lost_patches)
        for key in change.changed:
            old = previous.local.supports.get(key)
            if old is None:
                continue
            new = change.view.supports.get(key)
            if any(p.valid and (new is None or p not in new.patches) for p in old.patches):
                lost.add(key)
        result = Publication(previous.serial+1, previous.world_odom, change.view, change.changed,
                             tuple(sorted(lost)), change.invalidated,
                             _affected(previous.local, set(change.changed), edit.revised))
        return self._publish(previous, result)
