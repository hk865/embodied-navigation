"""合成反例。固定当前主体关联和过去的匀速预测，单独检验附属回波归属。"""

from __future__ import annotations

import argparse
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json
from embodied_navigation.localization_mapping.midterm_map import (
    SphericalCandidateEvidence, extract_continuation_candidates, extract_shadow_candidates,
)
from fragment_claims import claim_fragments, cluster_mask


def _evidence(xyz, primary, barrier, age, support, frame):
    """从给定的逐点历史状态开始，不模拟传感器成像、球面投票或姿态估计。"""
    n = len(xyz)
    free, hits = primary.astype(np.int16) * 3, barrier.astype(np.int16) * 2
    return SphericalCandidateEvidence(
        frame_id=frame, stamp_ns=3_000_000_000 + frame * 100_000_000, submap_id="scene",
        history_len=8, points_submap=xyz, cur_valid=np.ones(n, bool), in_range=np.ones(n, bool),
        true_ground=np.zeros(n, bool), support_mask=support, seed_mask=primary,
        barrier_mask=barrier, unknown_mask=~(primary | barrier), valid_votes=free + hits,
        free_votes=free, hit_votes=hits, llr=(2.83 * free - 1.85 * hits).astype(np.float32),
        oldest_hit_age_s=age,
    )


def _assign(evidence, initial_ids, predictions, *, split=False):
    """用给定主体编号模拟已经结束的一对一匹配，不将碎片真值交给归属函数。"""
    xyz = evidence.points_submap
    if split:
        # 人为隔离冷墙与主体，作为条件反例。实际提取可能已在常规簇内并入墙面。
        early = [SimpleNamespace(point_indices=np.flatnonzero(evidence.seed_mask))]
    else:
        early = extract_shadow_candidates(xyz, evidence)
    continuation = extract_continuation_candidates(xyz, evidence, predictions, early)
    assigned = np.full(len(xyz), -1, np.int32)
    for cluster in early:
        tags = initial_ids[cluster.point_indices]
        unique = np.unique(tags[tags > 0])
        if len(unique) > 1:
            raise ValueError("两个主体已经并簇，无法单独评估近邻竞争")
        if len(unique):
            assigned[cluster.point_indices] = unique[0]
    tracking = SimpleNamespace(point_track_ids=assigned)
    claims = claim_fragments(evidence, early, continuation, predictions, tracking)
    return claims, cluster_mask(early, len(xyz)), cluster_mask(continuation, len(xyz))


def _score(claims, regular, extra, truth):
    """只计主体之外的新增点。宽松策略没有身份输出，保守策略的唯一投票沿用竞争身份。"""
    pos, neg = truth > 0, truth == 0
    rows = dict(fragments=int(pos.sum()), wall=int(neg.sum()),
                wall_in_primary=int((neg & regular).sum()), wall_in_continuation=int((neg & extra).sum()),
                dual_votes=int((pos & (claims.count > 1)).sum()),
                finite_runner_up=int((pos & np.isfinite(claims.runner_up)).sum()))
    for key in ("broad", "conservative", "competitive"):
        mask = getattr(claims, key)
        active = pos & mask
        correct = wrong = None
        if key != "broad":
            if np.any(claims.owner[active] < 1):
                raise ValueError("通过唯一归属的点缺少实例号")
            correct = int((active & (claims.owner == truth)).sum())
            wrong = int((active & (claims.owner != truth)).sum())
        rows[key] = dict(recovered=int(active.sum()), rejected=int((pos & ~mask).sum()),
                         wall_fp=int((neg & mask).sum()), correct_id=correct, wrong_id=wrong)
    return rows


def wall_case(gap_cm, history, *, split=False):
    """主体与墙各为五列六行。背墙侧另有普通、长期屏障、支撑面三列真实碎片。"""
    y, z = np.meshgrid(np.linspace(-0.10, 0.10, 5), np.linspace(0.80, 1.10, 6))
    body = np.column_stack((np.full(y.size, 4.19), y.ravel(), z.ravel()))
    wall = body + [gap_cm / 100.0, 0, 0]
    pieces = body.reshape(6, 5, 3)[:, [0, 2, 4], :].transpose(1, 0, 2).reshape(-1, 3) - [0.12, 0, 0]
    xyz = np.vstack((body, wall, pieces))
    index = np.arange(len(xyz))
    primary = index < len(body)
    wall_ids = (index >= len(body)) & (index < 2 * len(body))
    piece = index >= 2 * len(body)
    age = np.zeros(len(xyz), np.float32)
    age[wall_ids] = {"cold": 0.0, "recent": 0.5, "long_static": 2.0}[history]
    age[piece] = np.repeat([0.5, 2.0, 0.5], 6)
    support = index >= len(xyz) - 6
    ev = _evidence(xyz, primary, age > 0, age, support, 0)
    prediction = [(17, body.mean(axis=0), np.array([0., 1., 0.]), np.array([0.3, 0.4, 0.8]))]
    claims, regular, extra = _assign(ev, np.where(primary, 17, -1), prediction, split=split)
    truth = np.where(piece, 17, np.where(wall_ids, 0, -1))
    rows = _score(claims, regular, extra, truth)
    for key in ("broad", "conservative", "competitive"):
        parts = getattr(claims, key)[piece].reshape(3, 6).sum(axis=1)
        rows[key].update(dict(zip(("ordinary", "locked", "support"), parts.tolist())))
    return rows


def crossing_case(offset_cm, frame, *, reverse=False, missing=False):
    """两个相距 26 厘米的主体反向交会。偏移为正表示碎片越过中线靠近另一主体。"""
    z = np.linspace(0.70, 1.25, 12)
    bodies, pieces, predictions = [], [], []
    for order, (tid, side) in enumerate(((17, -1), (23, 1))):
        velocity = np.array([0., -side * 1.2, 0.])
        previous = np.array([4.30 + side * 0.13, 0., z.mean()]) + velocity * (frame - 1) * 0.1
        center = previous + velocity * 0.1
        # 仅交会帧缺配第二主体。下一帧不再给它 MOVING 预测，即使主体当帧重新匹配。
        if not (missing and frame == 1 and tid == 23):
            predictions.append((tid, center, velocity, np.array([0.30, 0.40, 0.80])))
        body = np.column_stack((np.full(len(z), center[0]), np.full(len(z), center[1]), z))
        sample = body[order::2].copy()
        sample[:, 0] = 4.30 - side * offset_cm / 100
        bodies.append(body)
        pieces.append(sample)
    xyz = np.vstack(bodies + pieces)
    initial = np.repeat([17, -1 if missing and frame == 0 else 23, -1], len(z))
    primary = np.arange(len(xyz)) < 2 * len(z)
    ev = _evidence(xyz, primary, ~primary, (~primary).astype(np.float32) * 0.5,
                   np.zeros(len(xyz), bool), frame + 1)
    claims, regular, extra = _assign(ev, initial, predictions[::-1] if reverse else predictions)
    truth = np.full(len(xyz), -1)
    truth[~primary] = np.repeat([17, 23], len(z)//2)
    rows = _score(claims, regular, extra, truth)
    rows["prediction_ids"] = sorted(p[0] for p in predictions)
    rows["owners"] = claims.owner[~primary].tolist()
    return rows


def run_controls():
    """预测顺序逆转只检查不变性，不重复计入任何分母。"""
    walls = {
        stage: {history: {str(gap): wall_case(gap, history, split=split) for gap in (5, 10, 15, 25)}
                for history in ("cold", "recent", "long_static")}
        for stage, split in (("extracted", False), ("separated", True))
    }
    encounters = {}
    for kind, offset, missing in (("same_side", -5.5, False), ("symmetric", 0., False),
                                  ("ambiguous", 1.5, False), ("other_side", 5.5, False),
                                  ("missing_match", 0., True)):
        frames = {}
        for frame in (-1, 0, 1):
            result = crossing_case(offset, frame, missing=missing)
            if result != crossing_case(offset, frame, missing=missing, reverse=True):
                raise ValueError("逆序预测改变了当前帧归属")
            frames[str(frame)] = result
        encounters[kind] = dict(offset_cm=offset, missing_second_match=missing, frames=frames)
    return dict(wall=walls, crossings=encounters, reverse_checks=15, dt_s=0.1,
                wall_history_s=dict(cold=0., recent=0.5, long_static=2.0), written_back=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    atomic_write_json(args.output, run_controls(), indent=2, allow_nan=False)
