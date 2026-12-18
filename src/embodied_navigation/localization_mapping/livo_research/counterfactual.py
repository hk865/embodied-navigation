"""在相同视觉候选和激光先验上分析弱方向选块的边缘方差与留出预测。"""
from collections import Counter

import numpy as np

from .rollup import digest
from .trajectory import csv, health, identity

SCALE = np.array([.25]*3+[1.]*3)
CHECK = ("windows.csv", "aft_mapped_to_init.tum", "post_vio_odometry.tum",
         "updates.bin", "planes.bin")


def read_frames(path):
    """按记录器的双精度布局顺序读取，防止截断文件混入评测。"""
    with path.open("rb") as handle:
        while True:
            data = handle.read(91*8)
            if not data:
                break
            if len(data) != 91*8:
                raise ValueError("incomplete header")
            head = np.frombuffer(data, dtype="<f8")
            n = int(head[1])
            if n <= 0 or n != head[1] or n > (path.stat().st_size-handle.tell())//480:
                raise ValueError("invalid block count")
            points = np.fromfile(handle, dtype="<f8", count=n*60).reshape(n, 60)
            yield head, points


def select(scores, valid=True):
    """复原原前端等距和稳定排序，零信息时两者一致。"""
    n = len(scores)
    k = n if n < 16 else int(np.ceil(.65*n))
    even = ((np.arange(k)+.5)*n/k).astype(int)
    ranks = np.argsort(-scores, kind="stable")[:k]
    return even, np.sort(ranks) if valid and np.any(scores > 0) else even


def basis(info):
    """用旋转位移等效米尺度求特征向量，再变回边缘方差坐标。"""
    lam, u = np.linalg.eigh(SCALE[:, None]*((info+info.T)*.5)*SCALE)
    d = max(1, np.count_nonzero(lam <= .01*lam[-1]))
    return lam, np.pad(u[:, :d]/SCALE[:, None], ((0, 1), (0, 0)))


def evaluate(prior, target, train, test):
    """同一线性化的后验相对方差和未归一的留出残差平方和。"""
    held = test.sum(0)
    prior_info = np.linalg.inv(prior)
    base = np.trace(target.T@prior@target)
    even, ranked = select(train[:, 0])
    result = dict(points=len(train), keep=len(even), held=len(test), variance=base,
                  zero=held[-1], overlap=len(np.intersect1d(even, ranked))/len(even))
    for tag, rows in (("G", train[even]), ("W", train[ranked]), ("O", train)):
        stats = rows.sum(0)
        cov = np.linalg.inv(prior_info+stats[3:52].reshape(7, 7))
        step = -cov@stats[52:59]
        loss = held[-1]+step@(2*held[52:59]+held[3:52].reshape(7, 7)@step)
        result[tag+"_variance"] = np.trace(target.T@cov@target)/base
        result[tag+"_loss"] = loss
    return result


def compare(folder, baseline):
    if identity(folder) != identity(baseline):
        raise ValueError("input mismatch")
    exact = {k: digest(folder/k) == digest(baseline/k) for k in CHECK}
    if not all(exact.values()):
        raise ValueError(f"non-equivalent trace {folder} {exact}")
    visual = csv(folder, "visual")
    track = health(np.loadtxt(folder/"post_vio_odometry.tum"))
    stop = track["start"]+(track["first_jump_at_s"] or np.inf)
    counts = Counter()
    records = []
    times = set()
    max_skew = 0.
    for head, points in read_frames(folder/"patches.bin"):
        t, n, k, fallback = head[:4]
        counts["traced"] += 1
        idx = np.abs(visual["time"]-t).argmin()
        if (idx in times or abs(visual[idx]["time"]-t) > 2e-6 or
                visual[idx]["candidates"] != n or visual[idx]["selected"] != k):
            raise ValueError(f"inconsistent candidates {t}")
        times.add(idx)
        if not np.isfinite(head).all() or not np.isfinite(points).all():
            counts["nonfinite"] += 1
            continue
        prior = head[6:55].reshape(7, 7)
        lam, target = basis(head[55:].reshape(6, 6))
        actual = np.flatnonzero(points[:, 1])
        _, ranked = select(points[:, 0], lam[-1] > 0)
        expected = np.arange(len(points)) if fallback == 5 else ranked
        if len(actual) != k or not np.array_equal(actual, expected):
            raise ValueError(f"membership mismatch {t}")
        counts["selection_verified"] += 1
        if t >= stop:
            counts["after_jump"] += 1
            continue
        if lam[-1] <= 0:
            counts["unmeasured"] += 1
            continue
        skew = np.linalg.norm(prior-prior.T)/np.linalg.norm(prior)
        max_skew = max(skew, max_skew)
        prior = .5*(prior+prior.T)
        if np.linalg.eigvalsh(prior)[0] <= 0:
            counts["not_positive"] += 1
            continue
        # 无方向归属或完全零雅可比的点对独立留出无贡献。
        valid = (points[:, 2] >= 0) & (np.trace(points[:, 3:52].reshape(-1, 7, 7),
                                                 axis1=1, axis2=2) > 0)
        counts["invalid_points"] += int((~valid).sum())
        used = 0
        for fold in range(5):
            train = points[valid & (points[:, 2] != fold)]
            test = points[valid & (points[:, 2] == fold)]
            if len(train) < 16 or test[:, -1].sum() <= 0:
                continue
            row = evaluate(prior, target, train, test)
            records.append(dict(time=t, fold=fold, weak=int(lam[0] <= .01*lam[-1]),
                                ratio=lam[0]/lam[-1], skew=skew, **row))
            used += 1
        counts["with_folds" if used else "without_folds"] += 1
    return dict(**exact, **counts, jump=track["first_jump_at_s"], active=len(visual),
                max_skew=max_skew), records


def summarize(rows):
    """同一帧各折先合并，报告等帧中位数和按初始残差能量加权的总比值。"""
    for weak in (0, 1):
        entries = [r for r in rows if r["weak"] == weak]
        if not entries:
            continue
        _, keys = np.unique([r["time"] for r in entries], return_inverse=True)
        folds = np.bincount(keys)

        def totals(name):
            return np.bincount(keys, weights=[r[name] for r in entries])

        result = dict(weak=weak, frames=len(folds), folds=len(entries),
                      patches=int(totals("held").sum()),
                      overlap=np.mean(totals("overlap")/folds))
        energy = totals("zero")
        for tag in "GWO":
            loss = totals(tag+"_loss")
            result[tag+"_ratio"] = loss.sum()/energy.sum()
            result[tag+"_median"] = np.median(loss/energy)
            result[tag+"_variance"] = np.median(totals(tag+"_variance")/folds)
        delta = totals("W_loss")-totals("G_loss")
        yield dict(**result, wins=int((delta < 0).sum()), tied=int((delta == 0).sum()),
                   med_delta=np.median(delta/energy),
                   var_wins=int((totals("W_variance") < totals("G_variance")).sum()))
