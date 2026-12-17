"""固定关联的位姿修订与活跃法方程退回，不覆盖已发布快照。"""
import numpy as np
from .batch import refit


def isolate(edit, key, rebuild):
    """单区单面重建。暂存失效面及原贡献，重建时最多隔离一个最大正交残差。"""
    view = edit.before
    surface = view.supports[key]
    rows = [view.contributions[src, key] for src in sorted(view.by_support[key])]
    if rebuild and len(rows) > surface.geometry.fit_config[1]:
        points = []
        for row in rows:
            t = np.reshape(edit.data["frames"][row.source.frame].world_body, (4, 4))
            points.append(t[:3, :3] @ view.observations[row.source].endpoint + t[:3, 3])
        z = points-np.mean(points, axis=0)
        _, basis = np.linalg.eigh(z.T @ z)
        outlier = rows[int(np.argmax(abs(z @ basis[:, 0])))]
        try:
            rest = [r for r in rows if r != outlier]
            fitted = refit(surface, rest, edit.data["frames"], view.observations)
        except ValueError as exc:
            if "平面不再成立" not in str(exc):
                raise
        else:
            del edit.data["contributions"][outlier.source, key]
            # 唯一来自修订帧的贡献若被隔离，普通发布不会再由帧依赖触发拟合。
            if not any(r.source.frame in edit.revised for r in rest):
                edit.replace_support(view.read(key), fitted)
            return (surface, (outlier,))
    edit.retire(view.read(key))
    return (surface, tuple(rows))


def prepare(edit, rebuild=True, full=False):
    """按反向索引找受影响支撑。全量对照强制重拟合全部固定组。"""
    view = edit.before
    if full:
        for k, frame in view.frames.items():
            if k not in edit.revised:
                edit.revise(k, frame.world_body)
    keys = set().union(*(view.by_frame.get(k, ()) for k in edit.revised))
    held = {}
    for key in sorted(keys):
        rows = [view.contributions[src, key] for src in view.by_support[key]]
        try:
            refit(view.supports[key], rows, edit.data["frames"], view.observations)
        except ValueError as exc:
            if "平面不再成立" not in str(exc):
                raise
            held[key] = isolate(edit, key, rebuild)
    return held


def system(rows, shift=0.):
    j = rows[:, 6:12]
    jt = j.T*rows[:, 4]
    return jt @ j, jt @ (rows[:, 5]+shift)


def withdraw(rows, bad, shift):
    """六维局部增量，模拟错关联污染及后续整面撤销。"""
    h, g = system(rows)
    hb, gb = system(rows[bad], shift)
    g += shift*(rows[bad, 6:12].T @ rows[bad, 4])
    h += np.diag([1.e4]*3+[400.]*3)
    hc, gc = system(rows[~bad])
    hc += np.diag([1.e4]*3+[400.]*3)
    return np.linalg.solve(h, g), np.linalg.solve(h-hb, g-gb), np.linalg.solve(hc, gc)
