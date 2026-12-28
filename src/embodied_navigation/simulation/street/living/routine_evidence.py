"""仅供封存私卷复核。按动作逐曝光核对头部、身体与对应道具，不改答题或报警分数。"""

from collections import Counter

import numpy as np

from .qa import event_window, non_head_pixels, observed_groups
from .questionnaire import KINDS, UNATTRIBUTED
from .visibility import MIN_PIXELS


LOW_POSES = ("shoe", "pick_self", "rest")
PROPS = {"photo": "phone", "pick_self": "bottle", "bench_bag": "bag",
         "own_place": "bag", "own_pickup": "bag", "third_party_pickup": "bag"}


def floor_height(layout, y):
    lo, hi = layout["road"]["y"]
    return np.where((lo < y) & (y < hi), layout["road"]["floor_m"], layout["floor_m"])


def low_pose(kind, height, labels):
    """与私有事件首次可见判据一致。不能借用站直或切换动作后的曝光。"""
    return height < 1.2 if kind == "rest" else (height < 1.2) & (labels == kind)


def _object(event, props, kind):
    """包和水瓶按原事件指定的物件。拍照手机须与本人唯一配对，旧场缺少道具时单列。"""
    owner = event["subject"] if event["kind"] == "third_party_pickup" else event["index"]
    candidates = [i for i, prop in enumerate(props) if prop["kind"] == kind and prop["owner"] == owner]
    specified = event["prop_index"]
    if specified is not None:
        if specified not in candidates:
            raise ValueError("日常事件的道具类别或物主与封存记录冲突")
        return specified
    return candidates[0] if kind == "phone" and len(candidates) == 1 else None


def _support(stamps, pixels):
    """每项独立列峰值和原始曝光头。联合支持的峰值取同一曝光各项最小值的最大值。"""
    selected = np.flatnonzero(pixels >= MIN_PIXELS)
    peak = int(pixels.max(initial=0))
    return dict(peak_pixels=peak, peak_stamp_ns=int(stamps[pixels.argmax()]) if peak else None,
                frames=int(selected.size), first_stamp_ns=int(stamps[selected[0]]) if selected.size else None)


def _evidence(event, name, sight, director, frames, layout):
    actor, kind = event["index"], event["kind"]
    if not 0 <= actor < sight["actor_pixels"].shape[1]:
        raise ValueError("日常事件引用了无对应像素列的角色")
    active = event_window(sight, event)
    source = event["visible_source_stamp_ns"]
    if (type(source) is not int or abs(source-round(event["first_unoccluded_visible_s"]*1e9)) > 1
            or not np.any(active & (sight["stamp_ns"] == source))):
        raise ValueError("日常动作原始诊断曝光不在本次动作窗内")
    labels = frames["labels"][:, actor]
    if kind in LOW_POSES:
        parts = director["parts"]
        bodies = frames["bodies"][:, actor]
        floor = floor_height(layout, bodies[:, parts.index("Hip"), 1])
        active &= low_pose(kind, bodies[:, parts.index("Head"), 2] - floor, labels)
    elif kind in ("own_pickup", "third_party_pickup"):
        # 看见离座后携包，不能回填为目击原位拿取。
        if event["departure_s"] is not None:
            active &= np.rint(sight["times"] * 1e9) < round(event["departure_s"] * 1e9)
    elif kind not in ("bench_bag", "own_place"):
        active &= labels == kind

    stamps = sight["stamp_ns"][active]
    body = non_head_pixels(sight, actor)[active]
    head = sight["head_pixels"][active, actor]
    joint = np.minimum(body, head)
    required = PROPS.get(kind)
    item = _object(event, director["props"], required) if required else None
    obj = sight["prop_pixels"][active, item] if item is not None else None
    if obj is not None:
        joint = np.minimum(joint, obj)
    combined = None if required and obj is None else _support(stamps, joint)
    first = None
    if combined and combined["frames"]:
        i = int(np.argmax(joint >= MIN_PIXELS))
        first = dict(stamp_ns=int(stamps[i]), physical_step_ns=round(float(sight["times"][active][i])*1e9),
                     non_head_pixels=int(body[i]), head_pixels=int(head[i]),
                     prop_pixels=int(obj[i]) if obj is not None else None)
    return dict(event_id=event["event_id"], label=name, index=actor, visible_source_stamp_ns=source,
                prop_kind=required, prop_index=item, exposures=len(stamps), first_joint=first,
                actor=_support(stamps, sight["actor_pixels"][active, actor]),
                non_head=_support(stamps, body), head=_support(stamps, head),
                body_and_head=_support(stamps, np.minimum(body, head)),
                prop=_support(stamps, obj) if obj is not None else None, joint=combined)


def _totals(rows):
    missing = sum(r["joint"] is None for r in rows)
    supported = sum(bool(r["joint"] and r["joint"]["frames"]) for r in rows)
    return dict(events=len(rows), body_and_head=sum(r["body_and_head"]["frames"] > 0 for r in rows),
                prop_required=sum(r["prop_kind"] is not None for r in rows),
                prop_supported=sum(bool(r["prop"] and r["prop"]["frames"]) for r in rows),
                missing_prop=missing, joint_supported=supported, insufficient=len(rows)-missing-supported)


def routine_evidence(sheet, events, sight, director, frames, layout):
    """日常动作的明细按原卷第三和第十一题的事件顺序生成。未达联合门槛不推断图像不可读。"""
    _, _, routine, _, unresolved = observed_groups(events)
    ids = [e["event_id"] for e in routine]
    names = [UNATTRIBUTED if e["event_id"] in unresolved else KINDS[e["kind"]] for e in routine]
    q = {row["id"]: row for row in sheet["questions"]}
    if (len(set(ids)) != len(ids) or any(q[key]["evidence_refs"] != ids for key in ("q003", "q011"))
            or q["q003"]["answer"] != len(ids) or q["q011"]["answer"] != dict(Counter(names))):
        raise ValueError("终局日常动作的事件编号、分类或人次不一致")
    stamps = sight["stamp_ns"]
    if stamps.dtype.kind != "i" or stamps.shape != sight["times"].shape:
        raise ValueError("日常动作曝光须逐帧保留整数消息头")
    valid = stamps >= 0
    physical = np.rint(sight["times"][valid] * 1e9).astype("i8")
    if (not np.array_equal(frames["times"], sight["times"]) or np.any(np.diff(stamps[valid]) <= 0)
            or np.any(np.abs(stamps[valid] - physical) > 1)):
        raise ValueError("日常动作的实测姿态、物理步和原始曝光没有逐帧对齐")
    rows = [_evidence(e, name, sight, director, frames, layout) for e, name in zip(routine, names)]
    return dict(question_ids=["q003", "q011"], min_pixels=MIN_PIXELS, totals=_totals(rows), events=rows,
                by_label={k: _totals([r for r in rows if r["label"] == k]) for k in sorted(set(names))},
                definition="分母沿用原卷可见日常人次。按物理步切窗，以原始消息头纳秒查证。"
                           "同帧非头身体像素下界、头部及指定道具分别达标才计联合支持。"
                           "非头下界为整人减头部，峰值和首次达标时刻均按各项独立记录。"
                           "拍照核对本人手机，捡拾核对本人水瓶，取放包核对原包，拿取排除离座后的携带。"
                           "仅说明同帧几何支持，不证明动作语义、物主、动机或智能体识别。"
                           "缺道具与像素不足分列，均不代表彩色图不可辨认，不改变原问卷或报警评分。")
