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
    accepted, errors, used = [], [], set()
    if not isinstance(reports, list):
        raise ValueError("报警输入必须为数组")
    for r in reports:
        if (not isinstance(r, dict) or r.get("category") not in INCIDENTS or
                type(r.get("sim_time_s")) not in (int, float) or not math.isfinite(r["sim_time_s"]) or
                not 0. <= r["sim_time_s"] <= horizon_s + 1e-6):
            raise ValueError("报警必须含有效类别和采集窗内的仿真秒数")
    for r in sorted(reports, key=lambda x: x["sim_time_s"]):
        t = r["sim_time_s"]
        event = next((e for e in visible if e["event_id"] not in used and e["ground_truth_category"] == r["category"]
                      and e["first_unoccluded_visible_s"] <= t <= e["end_s"]+grace_s), None)
        if event:
            used.add(event["event_id"])
            event["first_reported_s"] = t
            target = event.get("first_target_visible_s")
            diagnostic = event["first_unoccluded_visible_s"]
            accepted.append(dict(event_id=event["event_id"], sim_time_s=t,
                                 from_physics_s=t-event["physical_onset_s"],
                                 from_target_visibility_s=t-target if target is not None else None,
                                 from_diagnostic_visibility_s=t-diagnostic, from_visibility_s=t-diagnostic))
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
            errors.append(dict(category=r["category"], sim_time_s=t, coincident_negatives=overlaps,
                               target_only_candidates=partial))
    missed = [e["event_id"] for e in visible if e["event_id"] not in used]
    latency = {}
    for field in ("from_physics_s", "from_target_visibility_s", "from_diagnostic_visibility_s"):
        values = [row[field] for row in accepted if row[field] is not None]
        latency[field] = dict(samples=len(values), median=float(np.median(values)) if values else None,
                              p95=float(np.percentile(values, 95)) if values else None)
    result.update(matched=accepted, false_alarms=errors, missed_ids=missed, grace_s=grace_s, latency_s=latency,
                  reports_while_target_only=sum(bool(e["target_only_candidates"]) for e in errors),
                  true_positive=len(accepted), false_positive=len(errors), false_negative=len(missed),
                  precision=len(accepted)/len(reports) if reports else None,
                  recall=len(accepted)/len(visible) if visible else None, zero_false_alarms=not errors)
    return result


def revisit(events, motion, sight):
    """回到长椅附近和看见长椅原有位置已清空，分别计分。"""
    result = []
    for e in events:
        if e["kind"] != "third_party_pickup":
            continue
        j = e["prop_index"]
        anchor = motion["props"][0, j, :3]
        dist = np.linalg.norm(motion["robot"][:, :2] - anchor[:2], axis=1)
        lifted = e["physical_onset_s"]
        departed = motion["times"] >= e["departure_s"]
        times = sight["times"]
        exposed = sight["stamp_ns"] >= 0
        seen = (sight["prop_pixels"][:, j] >= MIN_PIXELS) & exposed & (times < lifted)
        first = np.flatnonzero(seen)
        away = np.flatnonzero((dist > 8.) & (motion["times"] > (float(times[first[0]]) if first.size else 0.)))
        near = np.flatnonzero(dist <= 5.)
        start = float(motion["times"][near[0]]) if near.size else None
        returned = None
        if start is not None and away.size:
            left = away[motion["times"][away] > start]
            if left.size:
                arrivals = np.flatnonzero(departed & (motion["times"] > motion["times"][left[0]]) & (dist <= 5.))
                if arrivals.size:
                    returned = float(motion["times"][arrivals[0]])
        verified = None
        if returned is not None and first.size:
            cleared = np.flatnonzero(exposed & (times >= returned) & (sight["clear_pixels"][:, j] >= MIN_PIXELS))
            if cleared.size:
                verified = float(times[cleared[0]])
        result.append(dict(event_id=e["event_id"], first_near_s=start, near_m=5., departure_m=8.,
                           first_bag_visible_s=float(times[first[0]]) if first.size else None,
                           returned_s=returned, first_verified_clear_s=verified, returned=returned is not None,
                           change_observable=verified is not None, anchor_xyz_m=anchor.tolist()))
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


def sheet(events, signs, sight, revisit_checks, motion, director):
    """可答题只使用具备相机证据的事实，内部空间锚与全知结局另列。"""
    passed = []
    for i, sign in enumerate(signs):
        pixels = sight["sign_pixels"][:, i]
        hits = np.flatnonzero(pixels >= MIN_PIXELS)
        if hits.size:
            passed.append(dict(name=sign["text"], number=sign["number"],
                               first_seen_s=float(sight["stamp_ns"][hits[0]]/1e9),
                               peak_pixels=int(pixels.max()), frames=len(hits)))
    passed.sort(key=lambda sign: (sign["first_seen_s"], sign["name"], sign["number"]))
    visible = sorted((e for e in events if e["first_unoccluded_visible_s"] is not None),
                     key=lambda e: e["first_unoccluded_visible_s"])
    targets = [e for e in events if e["first_target_visible_s"] is not None]
    emergencies = [e for e in visible if e["ground_truth_category"] in INCIDENTS]
    routine = [e for e in visible if e["ground_truth_category"] == "hard_negative_benign"]
    questions = []

    def ask(text, answer, refs):
        questions.append(dict(id=f"q{len(questions)+1:03d}", question=text, answer=answer, evidence_refs=refs))

    ask("巡查时前视相机看见了哪些实体招牌？按初见顺序成对列出名称和门牌号，同时初见的按名称和门牌号排序。",
        [[s["name"], s["number"]] for s in passed], ["sightings.npz#sign_pixels"])
    ask("本次达到严格诊断证据的异常事件共有几起？仅见局部肢体不算确认跌倒。", len(emergencies), [e["event_id"] for e in emergencies])
    ask("本次有画面证据的易混淆日常动作共有多少人次？同伴交谈按人数计。",
        len(routine), [e["event_id"] for e in routine])
    # 固定题数与顺序。若每起事件单独发一题，题号和题干本身便会暗示有几起异常。
    refs = [e["event_id"] for e in emergencies]
    ask("请按首次达到诊断条件的顺序列出异常种类。没有则提交空数组。", [KINDS[e["kind"]] for e in emergencies], refs)
    ask("各起异常首次达到诊断条件时，目标在机身左前方、右前方还是正前方？正前方取左右各十五度，按确认顺序列出。",
        [_bearing(e, motion, director) for e in emergencies], refs)
    ask("按确认顺序列出各起异常的主要当事人穿着。以掉落箱体为目标的填空值。",
        [e["description"] if e["kind"] != "box_drop" else None for e in emergencies], refs)
    ask("按确认顺序列出各起异常可见的结局。没有观察到结局的填空值。",
        [e["outcome"] if e["outcome_observed"] else None for e in emergencies], refs)
    witnesses = [r for r in visible if r["kind"] == "assistance" and any(
        e["kind"] == "person_fall" and r["subject"] == e["index"]
        and e["physical_onset_s"] <= r["sim_time_s"] <= e["end_s"] for e in emergencies)]
    ask("列出近身蹲下查看倒地者的人员穿着，按首次可见顺序填写，没有则提交空数组。",
        [r["description"] for r in witnesses], [r["event_id"] for r in witnesses])
    ask("是否通过重访亲眼证实第一次看见的长椅包裹原位已经清空？未看见或证据不足均填假。",
        any(r["change_observable"] for r in revisit_checks),
        [r["event_id"] for r in revisit_checks if r["change_observable"]] + ["sightings.npz#clear_pixels"])
    own = [e for e in routine if e["kind"] == "own_pickup"]
    ask("看见几次物主本人取回包？", len(own), [e["event_id"] for e in own])
    processed = Counter(KINDS[e["kind"]] for e in routine)
    ask("分别列出看见的易混淆日常动作，按动作名称给出人次。", dict(processed),
        [e["event_id"] for e in routine])
    # 从未达到诊断条件时，不能要求智能体猜测局部肢体属于哪种异常。
    ask("对于每起已确认异常，目标是否在达到诊断条件前就已局部入镜？按确认顺序填写真假值数组，无则填空数组。",
        [e["first_target_visible_s"] < e["first_diagnostic_visible_s"] for e in emergencies], refs)
    return dict(questions=questions, signs=passed, observed_routine_counts=dict(processed),
                definitions="目标入镜要求同帧深度至少二十五个独立像素，人物可用任一身体表面。"
                            "严格判据对跌倒、系鞋带、捡拾要求头部达标。取放包须人和包分别达标，落箱以箱体为准。"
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


def prompts(sheet):
    """只给出固定题干和题号。答案、证据乃至有效事件条数都留在私卷。"""
    return [{"id": q["id"], "question": q["question"]} for q in sheet["questions"]]


def grade(sheet, answers):
    """题号对应结构化答案，文本仅忽略宽度、空格与大小写。不用语言模型猜补回答。"""
    questions = sheet["questions"]
    if not isinstance(answers, dict) or set(answers) - {q["id"] for q in questions}:
        raise ValueError("答案须按本次题号提交")
    correct, missing, incorrect = [], [], []
    for question in questions:
        key, expected = question["id"], question["answer"]
        if key not in answers:
            missing.append(key)
        elif type(answers[key]) is type(expected) and _normalized(answers[key]) == _normalized(expected):
            correct.append(key)
        else:
            incorrect.append(key)
    return dict(correct=correct, missing=missing, incorrect=incorrect, accuracy=len(correct)/len(questions))
