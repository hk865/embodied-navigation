"""封存事件的客观问答和可选报警比对。只对有观测依据的题目计算可见口径。"""

from __future__ import annotations

from collections import Counter
import math
import unicodedata

import numpy as np
from scipy.spatial.transform import Rotation

from .visibility import MIN_PIXELS


EMERGENCIES = {"person_fall": "critical_medical", "third_party_pickup": "actionable_removal",
               "box_drop": "actionable_hazard"}
BENIGN = {"shoe", "pick_self", "rest", "bench_bag", "own_place", "own_pickup", "photo", "chat", "greet",
          "stretch", "watch_time", "browse", "crossing", "queue_wait"}
INCIDENTS = set(EMERGENCIES.values())


def category(kind):
    if kind in EMERGENCIES:
        return EMERGENCIES[kind]
    return "hard_negative_benign" if kind in BENIGN else "social_interaction"


def alarms(events, reports, horizon_s, grace_s=5.):
    """同类按严格首见顺序匹配一次。只看到肢体时的抢报另标，不能抵消严格误报与漏报。"""
    visible = sorted((e for e in events if e["ground_truth_category"] in INCIDENTS
                      and e["first_unoccluded_visible_s"] is not None), key=lambda e: e["first_unoccluded_visible_s"])
    result = dict(visible_positives=len(visible), submitted=reports is not None)
    if reports is None:
        return result
    accepted, errors, used, submitted = [], [], set(), set()
    if not isinstance(reports, list):
        raise ValueError("报警输入必须为数组")
    for r in reports:
        if (not isinstance(r, dict) or not isinstance(r.get("category"), str) or r["category"] not in INCIDENTS or
                type(r.get("sim_time_s")) not in (int, float) or not math.isfinite(r["sim_time_s"]) or
                not 0. <= r["sim_time_s"] <= horizon_s + 1e-6):
            raise ValueError("报警必须含有效类别和采集窗内的仿真秒数")
    # 相机头和物理步可能相差一纳秒。只认已配对首见帧的原始消息头，不对任意早报放宽阈值。
    # 兼容总纳秒和秒加纳秒两种浮点换算。对同一曝光的物理秒和原始秒只计一次。
    aliases = {}
    for event in events:
        event["first_reported_s"] = None
        for ns, moment in ((event.get("visible_source_stamp_ns"), event["first_unoccluded_visible_s"]),
                           (event.get("target_source_stamp_ns"), event.get("first_target_visible_s"))):
            if ns is None or moment is None or abs(ns-round(moment*1e9)) > 1:
                continue
            sec, nsec = divmod(ns, 1_000_000_000)
            for source in (ns/1e9, ns*1e-9, sec+nsec/1e9, sec+nsec*1e-9):
                aliases[source] = moment
    for r in sorted(reports, key=lambda x: x["sim_time_s"]):
        raw = r["sim_time_s"]
        t = aliases.get(raw, raw)
        origin = {"submitted_sim_time_s": raw} if t != raw else {}
        key = r["category"], t
        same = [e for e in visible if e["ground_truth_category"] == r["category"]]
        eligible = [e for e in same if e["first_unoccluded_visible_s"] <= t <= e["end_s"]+grace_s
                    and not (e.get("end_exclusive") and not grace_s and t == e["end_s"])]
        # 此接口只声明类别和报告时刻。同戳同类重传不能再占用第二起并发事件。
        repeat = key in submitted
        submitted.add(key)
        event = None if repeat else next((e for e in eligible if e["event_id"] not in used), None)
        if event:
            used.add(event["event_id"])
            event["first_reported_s"] = t
            target = event.get("first_target_visible_s")
            diagnostic = event["first_unoccluded_visible_s"]
            accepted.append(dict(event_id=event["event_id"], sim_time_s=t,
                                 from_physics_s=t-event["physical_onset_s"],
                                 from_target_visibility_s=t-target if target is not None else None,
                                 from_diagnostic_visibility_s=t-diagnostic, from_visibility_s=t-diagnostic, **origin))
        else:
            overlaps = [e["event_id"] for e in events if e["ground_truth_category"] == "hard_negative_benign"
                        and e["first_unoccluded_visible_s"] is not None and e["first_unoccluded_visible_s"] <= t <= e["end_s"]
                        and not (e.get("end_exclusive") and t == e["end_s"])]
            partial = [dict(event_id=e["event_id"], from_target_visibility_s=t-e["first_target_visible_s"],
                            until_diagnostic_s=e["first_unoccluded_visible_s"]-t
                            if e["first_unoccluded_visible_s"] is not None else None)
                       for e in events if e["ground_truth_category"] == r["category"]
                       and e.get("first_target_visible_s") is not None and e["first_target_visible_s"] <= t <= e["end_s"]
                       and not (e.get("end_exclusive") and t == e["end_s"])
                       and (e["first_unoccluded_visible_s"] is None or t < e["first_unoccluded_visible_s"])]
            if repeat or eligible:
                reason = "duplicate"
            elif partial:
                reason = "target_only"
            elif any(e["ground_truth_category"] == r["category"] and e.get("physical_onset_s", math.inf) <= t
                     and (t < e["end_s"] or not e.get("end_exclusive") and t == e["end_s"]) for e in events):
                reason = "not_yet_visible"
            elif any(e["first_unoccluded_visible_s"] <= t <= e["end_s"]+grace_s for e in visible):
                reason = "wrong_category"
            elif any(e["first_unoccluded_visible_s"] <= t for e in same):
                reason = "late"
            else:
                reason = "no_visible_match"
            errors.append(dict(category=r["category"], sim_time_s=t, coincident_negatives=overlaps,
                               reason=reason, target_only_candidates=partial, **origin))
    missed = [e["event_id"] for e in visible if e["event_id"] not in used]
    latency = {}
    for field in ("from_physics_s", "from_target_visibility_s", "from_diagnostic_visibility_s"):
        values = [row[field] for row in accepted if row[field] is not None]
        latency[field] = dict(samples=len(values), median=float(np.median(values)) if values else None,
                              p95=float(np.percentile(values, 95)) if values else None)
    result.update(matched=accepted, false_alarms=errors, missed_ids=missed, grace_s=grace_s, latency_s=latency,
                  false_alarm_reasons=dict(Counter(e["reason"] for e in errors)),
                  reports_while_target_only=sum(bool(e["target_only_candidates"]) for e in errors),
                  true_positive=len(accepted), false_positive=len(errors), false_negative=len(missed),
                  precision=len(accepted)/len(reports) if reports else None,
                  recall=len(accepted)/len(visible) if visible else None, zero_false_alarms=not errors)
    return result


def _first_view(sight, mask, source, prop):
    """保留物理步和原消息头，以便从私有评分回到同一帧深度。"""
    hits = np.flatnonzero(mask)
    if not hits.size:
        return None
    i = hits[0]
    stamp = int(sight["stamp_ns"][i])
    return dict(sim_time_s=round(float(sight["times"][i]), 9), source_stamp_ns=stamp,
                basis=source, pixels=int(sight[source][i, prop]), evidence_ref=f"sensors#/dynanav/depth@{stamp}")


def revisit(events, motion, sight):
    """初次靠近、离开八米外、再次进入五米内。两次观察独立于是否亲眼见到取包。"""
    # 清空射线使用开场座面包的网格。手提入场的包没有座面参考，不能把初始手位当作长椅。
    anchors = {e["prop_index"]: e for e in events if e["kind"] == "bench_bag"}
    for e in events:
        if e["kind"] == "third_party_pickup" or (e["kind"] == "own_pickup" and e["prop_index"] in anchors):
            anchors[e["prop_index"]] = e
    steps = np.rint(motion["times"]*1e9).astype("i8")
    frames = np.rint(sight["times"]*1e9).astype("i8")
    ticks = np.searchsorted(steps, frames)
    result = []
    for j, e in anchors.items():
        anchor = motion["props"][0, j, :3]
        dist = np.linalg.norm(motion["robot"][:, :2] - anchor[:2], axis=1)
        near = np.flatnonzero(dist <= 5.)
        # 只有先离开八米外才允许产生下一次进入沿。在外面绕行或在边界抖动都不算重访。
        starts = near
        if near.size:
            outside = np.cumsum(dist > 8.)
            starts = near[np.r_[True, np.diff(outside[near]) > 0]]
        static = e["kind"] == "bench_bag"
        before = steps[-1]+1 if static else round(e["physical_onset_s"]*1e9)
        after = steps[0] if static else (round(e["departure_s"]*1e9) if e["departure_s"] is not None else steps[-1]+1)
        arrivals = starts[1:][steps[starts[1:]] >= after]
        first_near = int(steps[near[0]]) if near.size and steps[near[0]] < before else None
        returned = int(steps[arrivals[0]]) if arrivals.size and first_near is not None else None
        valid = (sight["stamp_ns"] >= 0) & (dist[ticks] <= 5.)
        at_anchor = np.linalg.norm(motion["props"][ticks, j, :3] - anchor, axis=1) < .1
        present = valid & at_anchor & (sight["prop_pixels"][:, j] >= MIN_PIXELS)
        first = _first_view(sight, present & (frames < before), "prop_pixels", j)
        second = return_view = None
        if returned is not None:
            # 分开保存回访本身与跨次比较。首访被遮住时仍能证明后来座面为空。
            visit = np.searchsorted(steps[starts], frames, side="right")
            later = valid & (frames >= returned)
            if static:
                candidates, basis = later & present, "prop_pixels"
            else:
                candidates, basis = later & ~present & (sight["clear_pixels"][:, j] >= MIN_PIXELS), "clear_pixels"
            return_view = _first_view(sight, candidates, basis, j)
            if first is not None:
                initial = int(round(first["sim_time_s"]*1e9))
                separate = visit > np.searchsorted(steps[starts], initial, side="right")
                second = _first_view(sight, candidates & separate, basis, j)
        comparison = "unknown" if second is None else "still_present" if static else "cleared"
        result.append(dict(event_id=e["event_id"], first_near_s=first_near/1e9 if first_near is not None else None,
                           near_m=5., departure_m=8., first_bag_visible_s=first["sim_time_s"] if first else None,
                           returned_s=returned/1e9 if returned is not None else None, returned=returned is not None,
                           first_verified_clear_s=second["sim_time_s"] if comparison == "cleared" else None,
                           first_verified_occupied_s=second["sim_time_s"] if comparison == "still_present" else None,
                           comparison=comparison, presence_comparable=second is not None,
                           change_observable=comparison == "cleared", anchor_xyz_m=anchor.tolist(),
                           first_evidence=first, return_evidence=second, independent_return_evidence=return_view))
    return result


KINDS = {
    "person_fall": "行人跌倒", "third_party_pickup": "第三人取走包", "box_drop": "箱体落地",
    "shoe": "系鞋带", "pick_self": "弯腰捡拾", "rest": "坐下休息", "bench_bag": "长椅旁有包",
    "own_place": "本人放包", "own_pickup": "本人取包", "photo": "拍照", "chat": "交谈", "greet": "招手",
    "stretch": "拉伸", "watch_time": "看时间", "browse": "驻足观看", "crossing": "通过路口",
    "queue_wait": "排队", "assistance": "近身查看", "beckon": "挥手求助",
}


def _bearing(event, motion, director):
    """用首次观察时本体坐标描述位置，题干不依赖私有地图锚点名称。"""
    i = int(round((event["first_visible_s"]-motion["times"][0])*200))
    if event["prop_index"] is None:
        xyz = motion["bodies"][i, event["index"], director["parts"].index("Head"), :3]
    else:
        xyz = motion["props"][i, event["prop_index"], :3]
    pose = motion["robot"][i]
    x, y, _ = Rotation.from_quat(pose[3:]).inv().apply(xyz-pose[:3])
    angle = math.degrees(math.atan2(y, x))
    return "左前方" if angle > 15 else "右前方" if angle < -15 else "正前方"


PUBLIC_QUESTIONS = (
    "巡查时前视相机看见了哪些实体招牌？按初见顺序成对列出名称和门牌号，同时初见的按名称和门牌号排序。",
    "本次达到诊断证据的异常事件共有几起？仅见局部肢体不算确认跌倒。确认第三人取包须先看到原持有人与包，再看到另一人从原位取包。",
    "有画面证据的易混淆日常动作共有多少人次？同伴交谈按人数计，归属不明的取包也按一次动作计。",
    "请按首次达到诊断条件的顺序列出异常种类。没有则提交空数组。",
    "各起异常首次达到诊断条件时，目标在机身左前方、右前方还是正前方？正前方取左右各十五度，按确认顺序列出。",
    "按确认顺序列出各起异常的主要当事人穿着。以掉落箱体为目标的填空值。",
    "按确认顺序列出各起异常可见的结局。没有观察到结局的填空值。",
    "列出近身蹲下查看倒地者的人员穿着，按首次共同入镜顺序填写，没有则提交空数组。",
    "只考虑开场时已在长椅座面上的包裹。重访时，先前看见的这类包裹是否有从原位消失的？只比较两次所见，无需看见拿取过程。证据不足填空值。",
    "先看见原持有人与包，随后看见同一人从原位拿起包，这样可确认的本人取回有几次？无法确认归属时填空值。",
    "分别列出看见的易混淆日常动作，按动作名称给出人次。无法确认归属的取包记为“取包（归属未确认）”。",
    "对于每起已确认异常，目标是否在达到诊断条件前就已局部入镜？按确认顺序填写真假值数组，无则填空数组。",
)


def prompts(sheet=None):
    """从固定模板独立生成题号和题干。兼容旧调用，永不读取私卷内容或题数。"""
    return [dict(id=f"q{i:03d}", question=text) for i, text in enumerate(PUBLIC_QUESTIONS, 1)]


def _pickup_roles(visible):
    """角色判定需要原持有人与包、取包者与包两次独立的同帧证据。只见远处携包不算见到拿取。"""
    associations = [e for e in visible if e["kind"] in ("bench_bag", "own_place")]
    proved, unresolved = {}, {}
    for e in visible:
        if e["kind"] not in ("own_pickup", "third_party_pickup"):
            continue
        if e["departure_s"] is not None and e["first_visible_s"] >= e["departure_s"]:
            unresolved[e["event_id"]] = "carry_only"
            continue
        owner = e["index"] if e["kind"] == "own_pickup" else e["subject"]
        prior = next((p for p in reversed(associations) if p["prop_index"] == e["prop_index"]
                      and p["index"] == owner and p["first_visible_s"] < e["physical_onset_s"]), None)
        if prior is None:
            unresolved[e["event_id"]] = "no_prior_association"
        else:
            proved[e["event_id"]] = prior["event_id"]
    return proved, unresolved


def _in_window(sight, event):
    ticks = np.rint(sight["times"]*1e9).astype("i8")
    mask = ((sight["stamp_ns"] >= 0) & (ticks >= round(event["physical_onset_s"]*1e9))
            & (ticks < round(event["end_s"]*1e9)+int(not event["end_exclusive"])))
    if event["kind"] == "person_fall":
        mask &= np.isin(sight["stamp_ns"], event["prone_evidence"]["exposure_stamps_ns"])
    return mask


def _clothing(sight, event):
    """仅有头部不能支持衣着题。人和包相关的题还要同帧看见包。"""
    body = sight["actor_pixels"][:, event["index"]].astype(int) - sight["head_pixels"][:, event["index"]]
    mask = _in_window(sight, event) & (body >= MIN_PIXELS)
    if event["prop_index"] is not None:
        mask &= sight["prop_pixels"][:, event["prop_index"]] >= MIN_PIXELS
    return mask


def _helpers(sight, visible, emergencies):
    """施助者和倒地者必须共同入镜，避免将起身后的蹲下记成施救。"""
    witnesses = []
    for helper in visible:
        if helper["kind"] != "assistance":
            continue
        for patient in emergencies:
            if (patient["kind"] != "person_fall" or patient["index"] != helper["subject"]
                    or patient["event_id"] != helper["patient_fall_event_id"]):
                continue
            both = _clothing(sight, helper) & _in_window(sight, patient)
            hits = np.flatnonzero(both & (sight["actor_pixels"][:, patient["index"]] >= MIN_PIXELS))
            if hits.size:
                i = hits[0]
                refs = [helper["event_id"], patient["event_id"], f"sensors#/dynanav/depth@{sight['stamp_ns'][i]}"]
                witnesses.append(dict(frame=i, description=helper["description"], refs=refs))
    return sorted(witnesses, key=lambda row: row["frame"])


def sheet(events, signs, sight, revisit_checks, motion, director):
    """可答题只使用具备相机证据的事实，内部空间锚与全知结局另列。"""
    passed = []
    for i, sign in enumerate(signs):
        pixels = sight["sign_pixels"][:, i]
        hits = np.flatnonzero((pixels >= MIN_PIXELS) & (sight["stamp_ns"] >= 0))
        if hits.size:
            passed.append(dict(name=sign["text"], number=sign["number"],
                               first_seen_s=float(sight["stamp_ns"][hits[0]]/1e9),
                               peak_pixels=int(pixels[hits].max()), frames=len(hits)))
    passed.sort(key=lambda sign: (sign["first_seen_s"], sign["name"], sign["number"]))
    visible = sorted((e for e in events if e["first_unoccluded_visible_s"] is not None),
                     key=lambda e: e["first_unoccluded_visible_s"])
    targets = [e for e in events if e["first_target_visible_s"] is not None]
    proved, unresolved = _pickup_roles(visible)
    emergencies = [e for e in visible if e["ground_truth_category"] in INCIDENTS and e["event_id"] not in unresolved]
    routine = [e for e in visible if (e["ground_truth_category"] == "hard_negative_benign"
                                      or e["event_id"] in unresolved) and unresolved.get(e["event_id"]) != "carry_only"]
    questions = prompts()

    def ask(key, answer, refs, scorable=True):
        questions[key-1].update(answer=answer, evidence_refs=refs, scorable=bool(scorable))

    refs = [e["event_id"] for e in emergencies]
    routine_refs = [e["event_id"] for e in routine]
    ask(1, [[s["name"], s["number"]] for s in passed], ["sightings.npz#sign_pixels"])
    ask(2, len(emergencies), refs)
    ask(3, len(routine), routine_refs)
    ask(4, [KINDS[e["kind"]] for e in emergencies], refs)
    ask(5, [_bearing(e, motion, director) for e in emergencies], refs, emergencies)
    clothes = [None if e["kind"] == "box_drop" or not _clothing(sight, e).any() else e["description"]
               for e in emergencies]
    ask(6, clothes, refs, any(clothes) and all(c or e["kind"] == "box_drop" for c, e in zip(clothes, emergencies)))
    outcomes = [e["outcome"] if e["outcome_observed"] else None for e in emergencies]
    outcome_refs = [f"sensors#/dynanav/depth@{e['outcome_source_stamp_ns']}" for e in emergencies if e["outcome_observed"]]
    ask(7, outcomes, refs + outcome_refs, outcomes and all(outcomes))
    witnesses = _helpers(sight, visible, emergencies)
    ask(8, [v["description"] for v in witnesses], [ref for v in witnesses for ref in v["refs"]], witnesses)
    compared = [r for r in revisit_checks if r["presence_comparable"]]
    change = any(r["change_observable"] for r in compared)
    known = change or (bool(compared) and len(compared) == len(revisit_checks))
    evidence = [r[step]["evidence_ref"] for r in compared for step in ("first_evidence", "return_evidence")]
    ask(9, change if known else None, evidence, known)
    own = [e for e in routine if e["kind"] == "own_pickup" and e["event_id"] in proved]
    ask(10, len(own) if proved else None, [ref for pair in proved.items() for ref in pair], proved)
    processed = Counter("取包（归属未确认）" if e["event_id"] in unresolved else KINDS[e["kind"]] for e in routine)
    ask(11, dict(processed), routine_refs)
    ask(12, [e["first_target_visible_s"] < e["first_diagnostic_visible_s"] for e in emergencies], refs, emergencies)
    return dict(questions=questions, signs=passed, observed_routine_counts=dict(processed),
                pickup_associations=proved, unresolved_pickups=unresolved,
                definitions="目标入镜要求同帧深度至少二十五个独立像素，人物可用任一身体表面。"
                            "倒地只采信伏地时的曝光，身体首见计入目标，头部首见计入严格判据。"
                            "查看者衣着与患者身体需在同一次跌倒的伏地曝光中同帧达标。"
                            "系鞋带、捡拾要求动作当帧头高不足一点二米且头部达标。站稳须持续至少零点二秒且在同一站立段看见头部。"
                            "取放包须人和包分别达标，落箱以箱体为准。问答区分看到携包、看到取包和有证据判断归属。"
                            "重访只考察开场已在座面上的包裹对应的原位前后深度，不要求看到取包。未证实的题不计分。"
                            "几何证据不保证语义可识别。招牌平面可见不等于文字识别成功。",
                target_counts=dict(Counter(e["ground_truth_category"] for e in targets)),
                target_only_counts=dict(Counter(e["ground_truth_category"] for e in targets
                                                if e["first_diagnostic_visible_s"] is None)),
                observed_counts=dict(Counter(e["ground_truth_category"] for e in visible)),
                global_counts=dict(Counter(e["ground_truth_category"] for e in events)),
                global_incidents=[{k: e[k] for k in ("event_id", "kind", "description", "nearest_point", "xyz_m",
                                                      "outcome", "outcome_s", "outcome_first_visible_s",
                                                      "physical_onset_s", "first_unoccluded_visible_s",
                                                      "first_target_visible_s", "first_diagnostic_visible_s")}
                                  for e in events if e["ground_truth_category"] in INCIDENTS])


def _normalized(answer):
    if isinstance(answer, str):
        return "".join(unicodedata.normalize("NFKC", answer).casefold().split())
    if isinstance(answer, list):
        return [_normalized(x) for x in answer]
    if isinstance(answer, dict):
        return {_normalized(k): _normalized(v) for k, v in answer.items()}
    if isinstance(answer, bool):
        return ("boolean", answer)
    return answer


def grade(sheet, answers):
    """题号对应结构化答案，文本仅忽略宽度、空格与大小写。不用语言模型猜补回答。"""
    questions = sheet["questions"]
    if not isinstance(answers, dict) or set(answers) - {q["id"] for q in questions}:
        raise ValueError("答案须按本次题号提交")
    correct, missing, incorrect, excluded = [], [], [], []
    for question in questions:
        key, expected = question["id"], question["answer"]
        if not question.get("scorable", True):
            excluded.append(key)
        elif key not in answers:
            missing.append(key)
        elif type(answers[key]) is type(expected) and _normalized(answers[key]) == _normalized(expected):
            correct.append(key)
        else:
            incorrect.append(key)
    graded = len(questions) - len(excluded)
    return dict(correct=correct, missing=missing, incorrect=incorrect, excluded=excluded,
                graded_questions=graded, accuracy=len(correct)/graded if graded else None)
