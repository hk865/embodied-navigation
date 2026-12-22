"""已冻结逐束预测的独立评分，只使用原始索引、评分标注和交付时间。"""

from __future__ import annotations

import numpy as np


def _ratio(a, b):
    """分母为空时保留缺测，不把零样本当成零召回。"""
    return a / b if b else None


def _metrics(tp, fp, fn, tn):
    return dict(
        tp=tp, fp=fp, fn=fn, tn=tn,
        precision=_ratio(tp, tp + fp), recall=_ratio(tp, tp + fn),
        f1=_ratio(2 * tp, 2 * tp + fp + fn) if tp + fn else None,
        fp_ppm=_ratio(fp * 1e6, fp + tn),
    )


def _confusion(person, static, prediction, spans):
    tp = int(np.count_nonzero(person & prediction))
    errors = static & prediction
    fp = int(np.count_nonzero(errors))
    result = _metrics(tp, fp, int(person.sum()) - tp, int(static.sum()) - fp)
    # 历史对照以同扫至少四个静态误报计一次误报帧。
    result["valid_frames"] = sum(bool(static[s].any() or person[s].any()) for s in spans)
    result["static_frames"] = sum(bool(static[s].any()) for s in spans)
    result["false_frames"] = sum(np.count_nonzero(errors[s]) >= 4 for s in spans)
    return result


def _comparison(lidar, union, checked):
    total = sum(lidar[key] for key in ("tp", "fp", "tn", "fn"))
    recovered = union["tp"] - lidar["tp"]
    added_fp = union["fp"] - lidar["fp"]
    return dict(
        total=total, lidar=lidar, union=union, checked=checked, coverage=_ratio(checked, total),
        recovered=recovered, added_fp=added_fp, recovery_rate=_ratio(recovered, lidar["fn"]),
        added_precision=_ratio(recovered, recovered + added_fp),
    )


def _events(frames, person, predictions, point_offsets_ns):
    """用模拟交付时间计算延迟。两次横穿在 7.32 至 8.20 秒之间没有有效阳性束。"""
    events = {}
    cursor = 0
    for frame in frames:
        sl = slice(cursor, cursor + frame["count"])
        cursor = sl.stop
        positive = person[sl]
        count = int(positive.sum())
        if not count:
            continue
        release = int(frame["release_ns"])
        start = int(frame["start_ns"])
        # 若只保留了帧时间，延迟只能相对首个阳性帧的交付时刻计算。
        first = release
        if point_offsets_ns is not None:
            first = start + int(point_offsets_ns[sl][positive].min())
        key = "first" if start < 7_500_000_000 else "second"
        if key not in events:
            events[key] = dict(first_ns=first, positive_frames=0)
            for arm in predictions:
                events[key][arm] = dict(detected_frames=0, first_frame=None, delay_ms=None)
        event = events[key]
        event["positive_frames"] += 1
        for arm, prediction in predictions.items():
            hits = int(np.count_nonzero(positive & prediction[sl]))
            if hits >= 4 and hits * 10 >= count:
                result = event[arm]
                result["detected_frames"] += 1
                if result["first_frame"] is None:
                    result["first_frame"] = int(frame["frame_id"])
                    result["delay_ms"] = (release - event["first_ns"]) / 1e6
    return events


def score_sequence(labels, uncertain, frames, masks, *, point_offsets_ns=None):
    """逐段离线评分。标签和疑点使用完整点流索引，预测与可选束时仅含选中扫描。"""
    labels = np.asarray(labels)
    uncertain = np.asarray(uncertain, dtype=np.int64)
    if labels.ndim != 1 or uncertain.ndim != 1 or np.any((uncertain < 0) | (uncertain >= len(labels))):
        raise ValueError("疑点索引与完整标签流不匹配")
    n = sum(f["count"] for f in frames)
    groups = ("early", "continuation", "assigned") if "continuation" in masks else ()
    for key in ("valid", "visible", "lidar", "checked", "motion", *groups):
        if masks[key].shape != (n,) or masks[key].dtype != np.bool_:
            raise ValueError(f"{key} 掩码与选中点流不匹配")
    if np.any(masks["checked"] & ~masks["visible"]) or np.any(masks["motion"] & ~masks["checked"]):
        raise ValueError("运动证据超出了光流复核或相机可见范围")
    if point_offsets_ns is not None and point_offsets_ns.shape != (n,):
        raise ValueError("束时与选中点流不匹配")

    # 先在原始点流上定位时序疑点，再依各帧的真实偏移切片，防止跳过预热帧后错位。
    doubtful = np.zeros(labels.size, dtype=bool)
    doubtful[uncertain] = True
    target = np.empty(n, dtype=labels.dtype)
    excluded = np.empty(n, dtype=bool)
    previous_end, cursor = 0, 0
    spans = []
    for frame in frames:
        offset, count = frame["offset"], frame["count"]
        if offset < previous_end or offset + count > len(labels) or count < 0:
            raise ValueError("扫描索引重叠、乱序或超出标签流")
        source = slice(offset, offset + count)
        previous_end = source.stop
        dest = slice(cursor, cursor + count)
        spans.append(dest)
        target[dest] = labels[source]
        excluded[dest] = doubtful[source]
        cursor += count

    lidar = masks["lidar"]
    predictions = {"lidar": lidar, "union": lidar | masks["motion"]}
    raw = masks["valid"] & ((target == 0) | (target == 1))
    valid = raw & ~excluded
    result = dict(
        frames=len(frames), selected=n, uncertain=int(np.count_nonzero(raw & excluded)),
        raw_lidar=_confusion(raw & (target == 1), raw & (target == 0), lidar, spans),
        delay_origin="first_ray" if point_offsets_ns is not None else "first_frame_release",
        events=_events(frames, valid & (target == 1), predictions, point_offsets_ns),
    )
    for name, domain in (("all", valid), ("visible", valid & masks["visible"])):
        person, static = domain & (target == 1), domain & (target == 0)
        result[name] = _comparison(
            **{arm: _confusion(person, static, pred, spans) for arm, pred in predictions.items()},
            checked=int(np.count_nonzero(domain & masks["checked"])),
        )
    if groups:
        candidates = masks["early"] | masks["continuation"]
        if (np.any(masks["early"] & masks["continuation"])
                or np.any((masks["checked"] | masks["assigned"]) & ~candidates)):
            raise ValueError("候选重叠或逐点证据超出候选范围")
        result["candidates"] = {}
        for group in groups:
            visible = masks[group] & valid & masks["visible"]
            missed = visible & (target == 1) & ~lidar
            background = visible & (target == 0) & ~lidar
            result["candidates"][group] = dict(
                visible=int(visible.sum()), missed=int(missed.sum()), background=int(background.sum()),
                checked_missed=int(np.count_nonzero(missed & masks["checked"])),
                checked_background=int(np.count_nonzero(background & masks["checked"])),
                motion_missed=int(np.count_nonzero(missed & masks["motion"])),
                motion_background=int(np.count_nonzero(background & masks["motion"])),
            )
    result["visible_coverage"] = _ratio(result["visible"]["total"], result["all"]["total"])
    return result


def summarize_scores(results: dict[str, dict]) -> dict:
    """按点数汇总独立序列，各率从累计计数重算，不能平均不同分母的比值。"""
    rows = list(results.values())

    def pooled(values):
        metrics = _metrics(*(sum(v[k] for v in values) for k in ("tp", "fp", "fn", "tn")))
        for k in ("valid_frames", "static_frames", "false_frames"):
            metrics[k] = sum(v[k] for v in values)
        return metrics

    summary = {k: sum(row[k] for row in rows) for k in ("frames", "selected", "uncertain")}
    summary["raw_lidar"] = pooled([row["raw_lidar"] for row in rows])
    for domain in ("all", "visible"):
        summary[domain] = _comparison(
            **{arm: pooled([row[domain][arm] for row in rows]) for arm in ("lidar", "union")},
            checked=sum(row[domain]["checked"] for row in rows),
        )
    if "candidates" in rows[0]:
        summary["candidates"] = {
            key: {k: sum(row["candidates"][key][k] for row in rows) for k in counts}
            for key, counts in rows[0]["candidates"].items()
        }
    summary["visible_coverage"] = _ratio(summary["visible"]["total"], summary["all"]["total"])
    events = [event for row in rows for event in row["events"].values()]
    origins = {row["delay_origin"] for row in rows if row["events"]}
    if len(origins) > 1:
        raise ValueError("不能混合首束与首帧两种检出延迟")
    summary["delay_origin"] = next(iter(origins), None)
    summary["events"] = {"total": len(events)}
    for arm in ("lidar", "union"):
        delays = [e[arm]["delay_ms"] for e in events if e[arm]["delay_ms"] is not None]
        summary["events"][arm] = dict(
            detected=len(delays), recall=_ratio(len(delays), len(events)),
            mean_delay_ms=_ratio(sum(delays), len(delays)),
        )
    return summary
