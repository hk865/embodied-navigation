"""固定几何对照。主体的一对一匹配已经结束，附属点不参与跟踪更新。"""

from dataclasses import dataclass

import numpy as np
from scipy.spatial import cKDTree

from embodied_navigation.localization_mapping.midterm_map.shadow_tracker import (
    ShadowTrackConfig, moving_prediction_radius,
)


@dataclass(frozen=True)
class FragmentClaims:
    """所有数组对应当前扫描原始点序。未通过竞争的点不分配实例。"""

    broad: np.ndarray
    conservative: np.ndarray
    competitive: np.ndarray
    owner: np.ndarray
    near: np.ndarray
    count: np.ndarray
    primary_distance: np.ndarray
    runner_up: np.ndarray
    long_static: np.ndarray


def cluster_mask(clusters, n):
    """按原始点序构造已入簇点的布尔掩码。"""
    mask = np.zeros(n, bool)
    for cluster in clusters:
        mask[cluster.point_indices] = True
    return mask


def _distance(xyz, source, query):
    if not len(source):
        return np.full(len(query), np.inf)
    return cKDTree(xyz[source]).query(xyz[query])[0]


def claim_fragments(evidence, early, continuation, predictions, tracking, *,
                    config=ShadowTrackConfig(), padding_m=0.20, proximity_m=0.20):
    """比较宽松邻接、单轨保护和近邻竞争三组归属假设，不接收任何真值。"""
    xyz = evidence.points_submap
    n = len(xyz)
    regular = cluster_mask(early, n)
    extra = cluster_mask(continuation, n)
    locked = evidence.barrier_mask & (evidence.free_votes == 0) & (evidence.oldest_hit_age_s >= 1.5)
    near = np.zeros(n, bool)
    votes = np.zeros(n, np.int16)
    best = np.full(n, np.inf)
    second = np.full(n, np.inf)
    owner = np.full(n, -1, np.int32)
    valid = np.flatnonzero(evidence.in_range)
    if predictions and len(valid):
        index = cKDTree(xyz[valid])
        for tid, center, velocity, extent in predictions:
            radius = moving_prediction_radius(velocity, extent, config)
            region = valid[index.query_ball_point(center, radius)]
            near[region] = True
            subjects = region[regular[region]]
            query = region[~(regular[region] | evidence.true_ground[region])]
            inside = (np.abs(xyz[query] - center) <= 0.5 * extent + padding_m).all(axis=1)
            query = query[inside]
            if not len(query):
                continue
            close = _distance(xyz, subjects, query) <= proximity_m
            claimed = query[extra[query] | close]
            votes[claimed] += 1
            own = subjects[tracking.point_track_ids[subjects] == tid]
            distance = _distance(xyz, own, claimed)
            improve = distance < best[claimed]
            second[claimed] = np.minimum(second[claimed], np.maximum(distance, best[claimed]))
            chosen = claimed[improve]
            best[chosen] = distance[improve]
            owner[chosen] = tid
    safe = ~locked & ~evidence.support_mask & (best <= proximity_m)
    conservative = safe & (votes == 1)
    # 两个主体距离接近时拒判。间距取两倍测距和位姿的组合标准差，仅作消融。
    margin = 2 * np.hypot(config.sigma_r_m, config.sigma_pose_m)
    competitive = safe & (second > best + margin)
    owner[~competitive] = -1
    return FragmentClaims(votes > 0, conservative, competitive, owner, near, votes, best, second, locked)
