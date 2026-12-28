"""封存后将招牌私卷、行走轨迹和整帧识字对账。所有输出只进本次私有识字目录。"""

from __future__ import annotations

from collections import Counter
import json

import numpy as np

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from ..native_curation import image_index
from ..rtx_audit import source_rows
from .visibility import MIN_PIXELS
from .reading_boxes import confirmed_boxes, match_boxes


RESULTS = ("strict_pair", "misread", "merged", "no_text", "unsampled", "not_visible")


def frontage(sign, xy, times, road):
    """经过要求基座连续横穿牌宽。只算牌面正侧、道路中心线同侧，室内无道路分隔。"""
    x, y, _ = sign["xyz_m"]
    half = sign["size_m"][0] / 2
    facing = sign.get("normal_y", 1)
    along = xy[:, 0] - x
    depth = (xy[:, 1] - y) * facing
    front = depth > 0
    if road[0] < road[1]:
        front &= (np.mean(road) - xy[:, 1]) * facing >= 0
    inside = front & (np.abs(along) < half)
    starts, ends = np.flatnonzero(np.diff(np.r_[False, inside, False])).reshape(-1, 2).T
    passes = []
    for start, end in zip(starts, ends):
        if (not start or end == len(front) or not front[start-1] or not front[end]
                or along[start-1] * along[end] >= 0):
            continue
        passes.append(dict(first_inside_s=float(times[start]), passed_s=float(times[end]),
                           direction="positive_x" if along[start-1] < 0 else "negative_x",
                           closest_front_m=float(depth[start:end].min())))
    return passes


def recognition(row, assigned):
    """每个有深度支持的采样只进一类。局部读对、重框和宽松匹配均不能升格为严格识别。"""
    strict = row["strict"]
    if strict["pair"]:
        return "strict_pair", None
    if row["merged_boxes"]:
        return "merged", None
    if not any(text.strip() for text in assigned):
        return "no_text", None
    if strict["name"] and strict["number"]:
        reason = "overlapping_boxes"
    elif row["folded"]["pair"]:
        reason = "folded_only"
    elif strict["name"] or strict["number"]:
        reason = "name_only" if strict["name"] else "number_only"
    else:
        reason = "other_text"
    return "misread", reason


def _exposures(out, signs, stamps, pixels, physical, ticks):
    """对照逐帧送入的原图字节、返回的框、归属、牌面深度和物理步，不按秒取最近邻。"""
    frames = source_rows(out / "frames.jsonl")
    readings = source_rows(out / "ocr.jsonl")
    matches = source_rows(out / "matches.jsonl")
    next(readings)  # 识别器收据独占首行。
    sampled = 0
    for i in np.flatnonzero(stamps >= 0):
        frame = next(frames, None)
        stamp = int(stamps[i])
        if (frame is None or frame["stamp_ns"] != stamp
                or ticks[image_index(stamp, ticks)] != physical[i]):
            raise ValueError("招牌私卷与原始曝光或物理步错位")
        index = frame["index"]
        if index is not None:
            words = next(readings, None)
            if (words is None or index != sampled or words["index"] != index
                    or words["rgb_sha256"] != frame["rgb_sha256"]):
                raise ValueError("私卷补录的整帧识字结果与送入像素不一致")
            sampled += 1
        for j, sign in enumerate(signs):
            support = int(pixels[i, j])
            visible = support >= MIN_PIXELS
            result, detail, assigned, extra = "not_visible", None, [], {}
            if index is not None:
                match = next(matches, None)
                if (match is None or match["index"] != index or match["stamp_ns"] != stamp
                        or match["sign"] != j or match["sign_pixels"] != support or match["eligible"] != visible):
                    raise ValueError("招牌判卷归属、时戳或深度像素数不一致")
                indices = match["boxes"]
                if (any(type(k) is not int or not 0 <= k < len(words["boxes"]) for k in indices)
                        or sorted(set(indices)) != indices):
                    raise ValueError("招牌文字框索引越界、重复或错序")
                assigned = [words["boxes"][k]["text"] for k in indices]
                if visible:
                    calculated = match_boxes(words["boxes"], indices, sign)
                    if any(match[k] != value for k, value in calculated.items()):
                        raise ValueError("文字框与原始识别结果不能复现同帧判卷")
                    if "depth_support" in match:
                        proof = match["depth_support"]
                        checks = proof["evidence"]
                        if ([c["index"] for c in checks] != indices
                                or confirmed_boxes(words["boxes"], checks, sign) != proof):
                            raise ValueError("文字框深度支持与配对复算不一致")
                        extra["depth_strict_pair"] = proof["strict"]["pair"]
                    result, detail = recognition(match, assigned)
            elif visible:
                result = "unsampled"
            yield dict(sign=j, name=sign["text"], number=str(sign["number"]), stamp_ns=stamp,
                       physical_step_ns=int(physical[i]), sign_pixels=support, visible=visible,
                       rgb_sha256=frame["rgb_sha256"], index=index, assigned_text=assigned,
                       result=result, misread_reason=detail, **extra)
    if any(next(stream, None) is not None for stream in (frames, readings, matches)):
        raise ValueError("补录出现无对应曝光的图像、识字结果或判卷行")


def _reconcile(qa, signs, summary, counts, first_seen, first_read, routes):
    """复算第一题的几何证据，回答顺序沿用几何初见，不用晚到的识别时刻重排。"""
    questions = [q for q in qa["questions"] if q["id"] == "q001"]
    ordered = sorted(first_seen, key=lambda j: (first_seen[j], signs[j]["text"], signs[j]["number"]))
    expected = [[signs[j]["text"], signs[j]["number"]] for j in ordered]
    if (len(questions) != 1 or questions[0]["answer"] != expected or len(qa["signs"]) != len(ordered)
            or len(summary["signs"]) != len(signs) or summary["min_pixels"] != MIN_PIXELS):
        raise ValueError("几何可见招牌与已封存问卷的题号、答案或阈值不一致")
    for j, entry in zip(ordered, qa["signs"]):
        info = summary["signs"][j]
        if ([entry["name"], entry["number"]] != [signs[j]["text"], signs[j]["number"]]
                or entry["first_seen_s"] != first_seen[j] / 1e9
                or entry["peak_pixels"] != info["peak_pixels_full"] or entry["frames"] != info["supported_full"]):
            raise ValueError("私卷的招牌初见、峰值或曝光数量与原始深度不符")
    targets = []
    for j, (sign, info, values) in enumerate(zip(signs, summary["signs"], counts)):
        visible = sum(values.values()) - values["not_visible"]
        tested = visible - values["unsampled"]
        if (info["sign"] != j or info["text"] != sign["text"] or info["number"] != str(sign["number"])
                or sum(values.values()) != summary["exposures"] or visible != info["supported_full"]
                or tested != info["eligible"] or values["strict_pair"] != info["strict"]["pair"]
                or first_read.get(j) != info["strict"]["first_pair_stamp_ns"]):
            raise ValueError("补录与原始识字汇总不一致")
        targets.append(dict(sign=j, name=sign["text"], number=str(sign["number"]),
                            passed=bool(routes[j]), passages=routes[j],
                            visible=bool(visible), first_visible_stamp_ns=first_seen.get(j),
                            sampled_visible=tested, strict_pair_observed=j in first_read if tested else None,
                            first_pair_stamp_ns=first_read.get(j),
                            counts={key: values[key] for key in RESULTS}))
    sampled_signs = sum(t["sampled_visible"] > 0 for t in targets)
    return dict(status="reviewed", question_id="q001", targets=targets, geometry_answer=expected,
                strict_pairs_in_question_order=[answer for j, answer in zip(ordered, expected) if j in first_read],
                passed_signs=sum(t["passed"] for t in targets), visible_signs=len(ordered),
                sampled_visible_signs=sampled_signs, strict_signs=len(first_read),
                visible_without_sample=[j for j in ordered if not targets[j]["sampled_visible"]],
                sampled_without_strict_pair=[j for j in ordered if targets[j]["strict_pair_observed"] is False],
                all_visible_confirmed=(len(first_read) == len(ordered)
                                       if ordered and sampled_signs == len(ordered) else None),
                strict_sign_rate=len(first_read) / sampled_signs if sampled_signs else None,
                semantics="路过按基座轨迹连续横穿正面牌宽，室外限道路中心线同侧。"
                          "可见按前视同曝光至少二十五个独立牌面深度像素。"
                          "严格识别要求同原始帧同一牌面的两个独立文本框逐字命中店名和门牌。"
                          "比例分母只含至少一次可见且被抽样的招牌。无抽样或不可见均不判错。"
                          "存在只见牌面而没有识字抽样的目标时，整题是否有完整文字证据记为空。"
                          "这份补录只核验机器识字证据，不改私卷答案，不表示智能体看到、记住或作答。")


def _appendix(run, score, out, receipt, summary):
    """核对本次私卷与识字流的封存散列，追加私有证据，绝不回写原问卷和识字汇总。"""
    private = run / "private"
    source = load_json(score / "manifest.json")
    if (source["status"] != "reviewed" or source["source_bag"] != receipt["source_bag"]
            or source["source_bag"] != run.name + "/sensors" or source["files"] != receipt["files"]
            or source["source_commit"] != receipt["source_commit"] or source["calibration"] != receipt["calibration"]):
        raise ValueError("私卷与识字判卷的录包、标定或采集来源不一致")
    if "qa.json" not in source["outputs"] and not (score / "qa.json").exists():
        return dict(status="unavailable", reason="历史评分未封存招牌私卷")
    refs = dict(receipt["inputs"])
    refs["manifest.json"] = receipt["source_manifest"]
    refs["audit.json"] = receipt["audit_sha256"]
    layout = load_json(private / "plan.json")["layout"]
    for path, digest in ((score / "qa.json", source["outputs"].get("qa.json")),
                         (private / "motion_samples.npz", source["inputs"]["motion_samples.npz"]),
                         (run / "config" / layout, source["config"][layout])):
        refs[str(path.relative_to(run))] = digest
    for name, digest in refs.items():
        path = run / name
        if path.resolve() != path or sha256_file(path) != digest:
            raise ValueError("题卷、轨迹、标定或评分证据已偏离封存散列")
    receipt["inputs"].update(refs)
    signs = load_json(private / "director.json")["signs"]
    road = load_json(run / "config" / layout)["road"]["y"]
    with np.load(private / "motion_samples.npz", allow_pickle=False) as data:
        times, xy = data["times"], data["robot"][:, :2]
    ticks = np.rint(times * 1e9).astype("i8")
    routes = [frontage(sign, xy, times, road) for sign in signs]
    with np.load(score / "sightings.npz", allow_pickle=False) as data:
        stamps, pixels = data["stamp_ns"], data["sign_pixels"]
        physical = np.rint(data["times"] * 1e9).astype("i8")
    labels = [Counter() for _ in signs]
    first_seen, first_read = {}, {}
    depth_tested, depth_hits = Counter(), [[] for _ in signs]
    ledger = out / "qa_sign_frames.jsonl"
    with ledger.open("x", encoding="utf-8") as stream:
        for row in _exposures(out, signs, stamps, pixels, physical, ticks):
            j = row["sign"]
            labels[j][row["result"]] += 1
            if row["visible"]:
                first_seen.setdefault(j, row["stamp_ns"])
            if row["result"] == "strict_pair":
                first_read.setdefault(j, row["stamp_ns"])
            if "depth_strict_pair" in row:
                depth_tested[j] += 1
                if row["depth_strict_pair"]:
                    depth_hits[j].append(row["stamp_ns"])
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
    result = _reconcile(load_json(score / "qa.json"), signs, summary, labels, first_seen, first_read, routes)
    for j, info in enumerate(summary["signs"]):
        if "depth_strict" in info or depth_tested[j]:
            value = info["depth_strict"]
            first = depth_hits[j][0] if depth_hits[j] else None
            if (depth_tested[j] != info["eligible"] or value["pair"] != len(depth_hits[j])
                    or value["first_pair_stamp_ns"] != first):
                raise ValueError("逐框深度复核缺少有效曝光或与原始配对汇总不一致")
            result["targets"][j]["depth_strict"] = value
    evidence = {key: receipt["outputs"][key] for key in ("frames.jsonl", "ocr.jsonl", "matches.jsonl", "summary.json")}
    if any(sha256_file(out / k) != digest for k, digest in evidence.items()):
        raise ValueError("招牌补录期间原始识字或判卷文件发生变化")
    evidence[ledger.name] = sha256_file(ledger)
    result.update(score=receipt["ground_truth"], source_bag=receipt["source_bag"], files=receipt["files"],
                  source_manifest_sha256=receipt["source_manifest"], audit_sha256=receipt["audit_sha256"],
                  input_sha256=refs, reading_sha256=evidence)
    return result


def append_reading_evidence(run, score, out, receipt, summary):
    """只在同场新建的私有识字目录追加，保留原本的问卷、识字输出和分数。"""
    private = run / "private"
    if (out.parent != private or out.resolve() != out or score.resolve() != score
            or not score.is_relative_to(private) or score == out or str(score.relative_to(run)) != receipt["ground_truth"]
            or not out.name.startswith("reading-") or (out / "qa_signs.json").exists()):
        raise ValueError("私卷与补录必须位于本场次两个独立的私有目录")
    if (receipt.get("recognition_complete") is not True or
            any(receipt["recognition_sha256"][key] != receipt["outputs"][key]
                for key in ("ocr.jsonl", "frames.jsonl"))):
        raise ValueError("只能补录已封存的识字结果")
    appendix = _appendix(run, score, out, receipt, summary)
    atomic_write_json(out / "qa_signs.json", appendix, ensure_ascii=False, allow_nan=False, indent=2)
    receipt["outputs"]["qa_signs.json"] = sha256_file(out / "qa_signs.json")
    if appendix["status"] == "reviewed":
        receipt["outputs"]["qa_sign_frames.jsonl"] = appendix["reading_sha256"]["qa_sign_frames.jsonl"]
