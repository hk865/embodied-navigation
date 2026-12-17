"""逐束反证归并与停止策略。命中为正，穿空为负，遮挡和缺测无票。"""
import numpy as np
from scipy.spatial import cKDTree


def classify(x, origin, end):
    """先按近似方向找邻居，再按该束自己的原点检查光路及实际横向距离。"""
    mid = origin.mean(axis=0)
    u = end-origin
    depth = np.linalg.norm(u, axis=1)
    u /= depth[:, None]
    v = x-mid
    v /= np.maximum(1.e-8, np.linalg.norm(v, axis=1)[:, None])
    _, idx = cKDTree(u).query(v, k=3)
    delta = x[:, None]-origin[idx]
    t = (delta*u[idx]).sum(axis=2)
    cross = np.linalg.norm(delta-t[:, :, None]*u[idx], axis=2)
    ok = (t > .5) & (cross < np.minimum(.06, .012*t))
    gap = depth[idx]-t
    same = np.any(ok & (abs(gap) <= .10), axis=1)
    free = np.any(ok, axis=1) & np.all(~ok | (gap > .30), axis=1)
    return same.astype(np.int8)-free.astype(np.int8)


def policy(steps=10, wait=.035):
    """对称两假设下做有限步贝尔曼递推，另允许以固定损失暂不决策。"""
    k = np.arange(-steps, steps+1)
    p = 1/(1+np.power(4., -k))
    cost = np.minimum(np.minimum(p, 1-p), .25)
    next_hit = .8*p+.2*(1-p)
    value = cost
    stops = []
    for _ in range(steps):
        future = wait+next_hit*value[np.minimum(k+1+steps, 2*steps)]
        future += (1-next_hit)*value[np.maximum(0, k-1+steps)]
        stops.append(cost <= future)
        value = np.minimum(cost, future)
    return np.asarray(stops[::-1])


def decide(votes, dt, arm):
    """按机会计数，未观察到有效证据时保持未知，永不访问评分段。"""
    votes = np.asarray(votes)
    n = len(votes)
    if arm == "fixed":
        return np.sign(votes[:, :5].sum(axis=1)), np.full(n, dt[4]), (votes[:, :5] != 0).sum(axis=1)
    used = np.zeros(n, int)
    net = np.zeros(n, int)
    stop = np.zeros(n, np.int8)
    latency = np.full(n, 3.)
    last = np.full(n, -1.)
    table = policy()
    for j, sec in enumerate(dt):
        valid = (votes[:, j] != 0) & (sec-last >= .29) & (stop == 0) & (used < 10)
        ids = np.flatnonzero(valid)
        last[ids] = sec
        used[ids] += 1
        net[ids] += votes[ids, j]
        if arm == "groups":
            ok = used[ids] == 3
        elif arm == "sprt":
            ok = abs(net[ids]) >= 3
        elif arm == "risk":
            ok = (used[ids] >= 10) | table[np.minimum(used[ids], 9), np.clip(net[ids]+10, 0, 20)]
        else:
            raise ValueError(arm)
        select = ids[ok & (net[ids] != 0)]
        latency[select] = sec
        stop[select] = np.sign(net[select])
    return stop, latency, used
