"""只在已封存的原生街区或医院运行上生成私有事件、评分与终局问答。"""

from __future__ import annotations

from collections import Counter
from datetime import datetime, timezone
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.spatial.transform import Rotation

from embodied_navigation.common.runtime_io import atomic_write_json, load_json, sha256_file
from embodied_navigation.project import data_root, project_root
from ..curation import outdoor_event, validate_event
from ..launch import check_volume, git
from ..rtx_audit import DEPTH, IMU, audit_native_bag, source_rows
from .anatomy import verify_motion
from .evidence import SCORE_INPUTS, TRUTH, physics_reference, unique_fields, verify_seal
from .posture import aid_pose, prone
from .metrics import contact_motion, proximity, reconcile_contacts, route_coverage, safety_criteria, startle_attribution
from .progress import execution_record
from .qa import alarms, category, grade, revisit, sheet
from .questionnaire import EMERGENCIES, OUTCOMES, prompts
from .visibility import MIN_PIXELS, freeze_probe, read_geometry, review_depth, review_lidar


def _first(mask, start, end):
    indices = np.flatnonzero(mask[start:end])
    return int(start+indices[0]) if indices.size else None


def _commands(rows, frames):
    """补记角色进入日常状态的事实，含开局已经在交谈的同伴。导演已有的记录不重复。"""
    # 动力学释放是候选起点，中心高度告警只是导演的粗筛。箱底实际触地由实测姿态独立判定。
    releases = {r["index"] for r in rows if r["kind"] == "box_release"}
    events = [dict(r, kind="box_drop") if r["kind"] == "box_release" else r for r in rows
              if not (r["kind"] == "box_drop" and r["index"] in releases)]
    for label in ("chat", "queue_wait", "greet"):
        mask = frames["labels"] == label
        for f, i in zip(*np.nonzero(mask & ~np.vstack([np.zeros_like(mask[:1]), mask[:-1]]))):
            t = float(frames["times"][f])
            previous = float(frames["times"][f-1]) if f else -np.inf
            if not any(r["index"] == i and r["kind"] == label and previous <= r["sim_time_s"] < t for r in rows):
                events.append(dict(index=int(i), kind=label, sim_time_s=t, cause="observed_state", subject=None))
    return sorted(events, key=lambda r: r["sim_time_s"])


def _label_end(frames, actor, t, last):
    """结束帧已经是下一状态，须排除。仅因采集截止而结束时，保留最后一幅有效曝光。"""
    labels = frames["labels"][:, actor]
    i = int(np.searchsorted(frames["times"], t - 1e-7))
    if i >= len(labels):
        return last, False
    k = _first(labels != labels[i], i+1, len(labels))
    return (float(frames["times"][k]), True) if k is not None else (last, False)


class Ledger:
    def __init__(self, motion, frames, director, layout, sight, stage, box_surface=None):
        self.box_surface = box_surface
        self.motion, self.frames, self.director, self.layout, self.sight = motion, frames, director, layout, sight
        self.actors, self.props = director["actors"], director["props"]
        self.t = motion["times"]
        self.ns = np.rint(self.t*1e9).astype("i8")
        self.frame_ns = np.rint(frames["times"]*1e9).astype("i8")
        self.stage = stage
        self.hip = motion["bodies"][:, :, director["parts"].index("Hip"), :3]
        self.head = motion["bodies"][:, :, director["parts"].index("Head"), :3]
        y_min, y_max = layout["road"]["y"]
        self.floor = np.where((y_min < self.hip[..., 1]) & (self.hip[..., 1] < y_max),
                              layout["road"]["floor_m"], layout["floor_m"])
        self.unconfirmed, self.interruptions = [], []
        self.falls = {}
        self.frame_steps = np.searchsorted(self.ns, self.frame_ns)

    def _prone(self, actor):
        """落地和可见性共用同一物理判据。仅低头，或从地面起身时尚未站稳，均不能算伏地。"""
        floor = self.floor[:, actor]
        return prone(self.head[:, actor, 2], self.hip[:, actor, 2], floor)

    def _recovery(self, actor, down):
        """离线确认起身后连续站立至少两个相机周期。返回首次达标的完整站立区间，右端不含。"""
        floor = self.floor[:, actor]
        upright = (self.head[:, actor, 2] - floor > 1.35) & (self.hip[:, actor, 2] - floor > .78)
        limits = np.flatnonzero(np.diff(np.r_[False, upright, False])).reshape(-1, 2)
        for start, end in limits:
            if start > down and self.ns[end-1] - self.ns[start] >= 200_000_000:
                return int(start), int(end)
        return None, None

    def _bag_index(self, owner):
        return next(j for j, p in enumerate(self.props) if p["kind"] == "bag" and p["owner"] == owner)

    def _box_gap(self, pose):
        lo, hi = self.layout["road"]["y"]
        floor, street = self.layout["floor_m"], self.layout["road"]["floor_m"]
        orient = Rotation.from_quat(pose[3:]).as_matrix()
        yz = self.box_surface @ orient[1:].T + pose[1:3]
        support = np.where((lo < yz[:, 0]) & (yz[:, 0] < hi), street, floor)
        return float((yz[:, 1]-support).min())

    def _box_settled(self, j, onset):
        """至少半秒内中心漂移不超过两厘米、转动不超过两度，首尾均贴地。"""
        poses = self.motion["props"][:, j]
        for k in range(onset, len(poses)-100):
            window = poses[k:k+101]
            if (np.linalg.norm(window[:, :3]-window[0, :3], axis=1).max() <= .02
                    and np.min(abs(window[:, 3:] @ window[0, 3:])) >= np.cos(np.deg2rad(1.))
                    and self._box_gap(window[0]) <= .02 and self._box_gap(window[-1]) <= .02):
                return k + 100
        return None

    def _prop_event(self, kind, actor, subject, i):
        """物品只按实测中心抬升、位移和着地核验，不按握持或松手命令直接记分。"""
        t = self.t
        if kind == "box_drop":
            j = next(k for k, p in enumerate(self.props) if p["kind"] == "box")
            poses = self.motion["props"][:, j]
            # 身体或道具托住箱子时，即使中心高度低于导演阈值也不能声称已经落地。
            for k in range(i, min(len(t), i+501)):
                center = poses[k, :3]
                if center[2] > poses[0, 2]-.08:
                    continue
                if self._box_gap(poses[k]) <= .02:
                    return k, j, None, float(t[-1]), "箱体落地，尚无静止证据", False
            return None
        j = self._bag_index(subject if kind == "third_party_pickup" else actor)
        pos = self.motion["props"][:, j, :3]
        if kind == "bench_bag":
            end, exclusive = _label_end(self.frames, actor, t[i], t[-1])
            return i, j, None, end, "包位于主人身旁", exclusive
        if kind == "own_place":
            seat = self.layout["floor_m"] + .35 + self.props[j]["size_xyz_m"][2]/2
            settled = (np.abs(pos[:, 2]-seat) < .025) & (pos[:, 2] < pos[0, 2]-.08)
            start = _first(settled, i, min(len(t), i+101))
            if start is not None:
                return start, j, None, min(t[-1], t[start]+2.), "主人将包放到座面", t[start]+2. <= t[-1]
            return None
        if kind == "left_bag":
            dist = np.linalg.norm(pos[:, :2] - self.hip[:, actor, :2], axis=1)
            start = _first((dist >= 2.6) & (np.linalg.norm(pos-pos[0], axis=1) < .1), i, len(t))
            if start is not None:
                return start, j, None, min(t[-1], t[start]+2.), "主人离开，包仍在原位", t[start]+2. <= t[-1]
            return None
        baseline = pos[max(0, i-40)]
        lift = _first(pos[:, 2] >= baseline[2]+.08, i, min(len(t), i+401))
        if lift is None or (kind == "third_party_pickup") == (actor == self.props[j]["owner"]):
            return None
        departure = _first(np.linalg.norm(pos[:, :2]-baseline[:2], axis=1) >= .8, lift, len(t))
        if kind == "third_party_pickup" and departure is None:
            return None
        if departure is None:
            return lift, j, None, min(t[-1], t[lift]+2.), "主人拿起，尚无离开证据", t[lift]+2. <= t[-1]
        label = OUTCOMES["third_party_pickup"] if kind == "third_party_pickup" else "主人取回并携包离开"
        return lift, j, float(t[departure]), min(t[-1], t[departure]+4.), label, t[departure]+4. <= t[-1]

    def _micro(self, cmd, i, head):
        """只在同一指令的下蹲区间内核验。被插入动作中断后，须有姿态和同帧深度双重证据。"""
        actor, kind = cmd["index"], cmd["kind"]
        times, labels = self.frames["times"], self.frames["labels"][:, actor]
        k = int(np.searchsorted(times, self.t[i]-1e-7))
        interrupt = {"rubberneck", "approach_aid", "approach_check", "call", "beckon", "kneel_check",
                     "form_circle", "watch_circle", "detour", "yield", "block", "inspect", "greet", "glare",
                     "look_for_patient", "look_for_object", "approach_bottle", "align_bottle"}
        segments = []
        while k < len(times) and labels[k] == kind:
            start = k
            while k < len(times) and labels[k] == kind:
                k += 1
            end = k
            while k < len(times) and (labels[k] in interrupt or labels[k].startswith("flinch_")):
                k += 1
            segments.append((start, end, k > end))
        proof = None
        for number, (start, end, interrupted) in enumerate(segments):
            stop = float(times[end]) if end < len(times) else float(self.t[-1])
            if interrupted:
                self.interruptions.append(dict(index=actor, kind=kind, command_s=cmd["sim_time_s"], interrupted_s=stop,
                                               resumed_s=float(times[segments[number+1][0]])
                                               if number+1 < len(segments) else None))
                continue
            a = int(np.searchsorted(self.t, times[start]-1e-7))
            b = int(np.searchsorted(self.t, stop-1e-7)) if end < len(times) else len(self.t)
            lowered = _first(head < 1.2, a, b)
            if lowered is None:
                continue
            if number:
                ticks = np.searchsorted(self.t, times[start:end]-1e-7)
                pixels = self.sight["head_pixels"][start:end, actor]
                valid = self.sight["stamp_ns"][start:end] >= 0
                if not np.any(valid & (pixels >= MIN_PIXELS) & (head[ticks] < 1.2)):
                    continue
            bottle = next((j for j, obj in enumerate(self.props) if obj["kind"] == "bottle"
                           and obj["owner"] == actor), None)
            if kind == "pick_self" and bottle is not None:
                # 有实体瓶时，单独的低头或手臂动画不构成捡回证据。
                xyz = self.motion["props"][:, bottle, :3]
                lo, hi = self.layout["road"]["y"]
                floor = np.where((lo < xyz[:, 1]) & (xyz[:, 1] < hi),
                                 self.layout["road"]["floor_m"], self.layout["floor_m"])
                height = xyz[:, 2] - floor - self.props[bottle]["size_xyz_m"][2] / 2
                # 中断后只在恢复的这段动作内重新核验落地，不能借用上一次中断前的曝光。
                landed = _first(np.abs(height) < .01, a if number else i, b)
                if landed is None:
                    continue
                lifted = _first(height > .08, max(landed, lowered), b)
                if lifted is not None:
                    proof = landed, bottle, float(self.t[lifted]), stop, "本人弯腰捡回水瓶", end < len(times)
            else:
                proof = lowered, None, None, stop, "动作结束" if end < len(times) else "采集截止", end < len(times)
        return proof

    def _assistance(self, command, timeline, seq):
        """按同一患者本次跌倒取证。允许暂时挪步后重蹲，不把挪步或换人后的低头记在旧事件上。"""
        actor, patient = command["index"], command.get("subject")
        fall = self.falls.get(patient)
        if fall is None or actor == patient:
            return None, dict(reason="no_patient_fall")
        link = dict(patient_fall_event_id=fall["event_id"])
        begin = int(np.searchsorted(self.ns, round(command["sim_time_s"]*1e9), side="right"))
        # 指令发生后的下一物理步才允许转移对象。过往身份不能借用另一患者的查看动作。
        changes = (r for r in timeline[seq+1:] if r["index"] == actor and
                   (r["kind"].startswith("witness_") or r["kind"] in ("assistance", "inspect_object")))
        change = next(changes, None)
        limit = len(self.t) if change is None else int(np.searchsorted(
            self.ns, round(change["sim_time_s"]*1e9), side="right"))
        recovery = (len(self.t) if not fall["end_exclusive"] else
                    int(np.searchsorted(self.ns, round(fall["end_s"]*1e9))))
        head = self.head[:, actor, 2] - self.floor[:, actor]
        labels = self.frames["labels"][:, actor]
        k = int(np.searchsorted(self.frame_steps, begin))
        # 单段静止记录仍按实测姿态核验。跨段只承认蹲下、挪步、继续蹲下的连续序列。
        while k < len(labels) and self.frame_steps[k] < limit and labels[k] in ("kneel_check", "idle"):
            stop = _first(labels != labels[k], k+1, len(labels))
            end = min(limit, int(self.frame_steps[stop])) if stop is not None else limit
            lowered = _first(head < 1.2, max(begin, fall["frame_index"]), end)
            if lowered is not None:
                if lowered >= recovery:
                    return None, dict(link, reason="after_recovery", lowered_s=float(self.t[lowered]),
                                      recovered_s=fall["end_s"])
                # 施救目标是目击的患者头部，距离按地面投影测量，与现场查看的退出半径一致。
                distance = np.linalg.norm(self.hip[:, actor, :2] - self.head[:, patient, :2], axis=1)
                end = min(end, recovery)
                aiding = aid_pose(head, distance)
                i = _first(aiding, lowered, end)
                if i is not None:
                    leave = _first(~aiding, i+1, end)
                    if leave is not None:
                        end = leave
                    link.update(patient_phase="prone" if self._prone(patient)[i] else "rising",
                                patient_distance_m=float(distance[i]))
                    exclusive = end < len(self.t)
                    return (i, None, None, float(self.t[end] if exclusive else self.t[-1]),
                            "近身查看结束" if exclusive else "采集截止", exclusive), link
            if stop is None or labels[k] != "kneel_check" or labels[stop] != "approach_aid":
                break
            resume = _first(labels != "approach_aid", stop+1, len(labels))
            if resume is None or labels[resume] != "kneel_check":
                break
            k, begin = resume, int(self.frame_steps[resume])
        return None, dict(link, reason="no_near_kneel")

    def _physical(self, command):
        kind, actor = command["kind"], command["index"]
        t, n = self.t, len(self.t)
        # 导演读取的是刚完成的物理步，决策后下一步才执行动作。直接观察到的状态和道具读数沿用原步。
        props = ("bench_bag", "own_place", "left_bag", "own_pickup", "third_party_pickup", "box_drop")
        observed = command["cause"] == "observed_state" or kind in props
        i = int(np.searchsorted(self.ns, round(command["sim_time_s"]*1e9), side="left" if observed else "right"))
        if i >= n:
            return None
        if kind in props:
            return self._prop_event(kind, actor, command.get("subject"), i)
        head = self.head[:, actor, 2] - self.floor[:, actor]
        if kind == "person_fall":
            down = _first(self._prone(actor), i, min(n, i+600))
            if down is None or not np.any(head[max(0, i-400):down] > 1.35):
                return None
            up, _ = self._recovery(actor, down)
            return down, None, None, float(t[up] if up is not None else t[-1]), (
                OUTCOMES["person_fall"] if up is not None else "采集结束时尚无恢复证据"), up is not None
        end, exclusive = _label_end(self.frames, actor, t[i], t[-1])
        if kind in ("assert_right_of_way", "witness_bypass"):
            # 这两种声明不一定切换动作。继续赶路或等候不能把一次决定的可见期延长到下个路口。
            # 仅在绕行已经落实为持续动作时沿用该动作的真实窗口。其余只采信当步或随后首幅曝光。
            frame = int(np.searchsorted(self.frame_ns, self.ns[i]))
            detour = (kind == "witness_bypass" and frame < len(self.frame_ns)
                      and self.frames["labels"][frame, actor] == "detour")
            if not detour:
                stop = (int(self.ns[i])+100_000_000) / 1e9
                return i, None, None, min(float(t[-1]), stop), "仅确认本次决策脉冲", stop <= t[-1]
        if kind in ("shoe", "pick_self"):
            return self._micro(command, i, head)
        if kind == "rest":
            lowered = _first(head < 1.2, i, int(np.searchsorted(t, end)) if exclusive else n)
            if lowered is None:
                return None
            i = lowered
        return i, None, None, end, "动作结束" if exclusive else "采集截止", exclusive

    def _crossing(self, command, departure):
        """锁定出发当步机器狗的世界系纵坐标，双向均须在同一物理步见到根与实测髋部到达另一侧。"""
        if departure is None or command["cause"] != "observed_pose":
            return None, dict(reason="no_observed_departure")
        pair = [departure, command]
        stamps = [round(c["sim_time_s"]*1e9) for c in pair]
        a, b = np.searchsorted(self.ns, stamps)
        if not a < b < len(self.ns) or self.ns[a] != stamps[0] or self.ns[b] != stamps[1]:
            return None, dict(reason="crossing_stamp_mismatch")
        line = float(self.motion["robot"][a, 1])
        start, finish = (c["xyz_m"][1] - line for c in pair)
        initial_hip, hip = (float(self.hip[k, command["index"], 1]) - line for k in (a, b))
        if start*initial_hip <= 0. or start*finish > 0. or start*hip > 0.:
            return None, dict(reason="crossing_not_verified", departure_y_m=line, hip_offset_m=hip)
        # 只纳入越线当步或随后第一幅曝光。数秒后走到对侧才露面，不能证明机器狗看见越线。
        end = (stamps[1]+100_000_000) / 1e9
        return (int(b), None, None, min(float(self.t[-1]), end),
                "根与髋部均已越过出发时的巡逻线", end <= self.t[-1]), {}

    def _support(self, actor, kind, prop):
        """目标入镜和严格判据分别核算。涉及人和物时，两者须在同一幅曝光各自达标。"""
        if kind == "box_drop":
            obj = self.sight["prop_pixels"][:, prop]
            return obj, obj, "prop", "prop"
        target = self.sight["actor_pixels"][:, actor]
        needs_head = kind in ("person_fall", "shoe", "pick_self")
        diagnostic = self.sight["head_pixels"][:, actor] if needs_head else target
        # 头部属于整个人体。两次投影可能命中相同像素，禁止相加。
        if needs_head:
            target = np.maximum(target, diagnostic)
        region = "head" if needs_head else "actor"
        if prop is not None:
            obj = self.sight["prop_pixels"][:, prop]
            return np.minimum(target, obj), np.minimum(diagnostic, obj), "actor_and_prop", region+"_and_prop"
        return target, diagnostic, "actor", region

    def events(self, commands):
        result = []
        timeline = _commands(commands, self.frames)
        departures = {}
        for seq, cmd in enumerate(timeline):
            kind, actor, subject = cmd["kind"], int(cmd["index"]), cmd.get("subject")
            if kind in ("impact", "recovery"):
                continue
            detail = {}
            if kind == "person_fall":
                self.falls.pop(actor, None)
            if kind == "blind_cut_in":
                departures[actor] = cmd
            if kind == "assistance":
                measured, detail = self._assistance(cmd, timeline, seq)
            elif kind == "blind_route_crossing":
                measured, detail = self._crossing(cmd, departures.pop(actor, None))
            else:
                measured = self._physical(cmd)
            if measured is None:
                self.unconfirmed.append(dict(cmd, **detail))
                continue
            i, primary, depart, end, outcome, exclusive = measured
            xyz = self.hip[i, actor] if primary is None else self.motion["props"][i, primary, :3]
            prop = primary
            # 目击行为的主轨仍在目击者。活动总线把包或箱编码为负二减道具序号，
            # 其顺序与录制时导演表首段相同。仅有人入镜，不能证明看见了人与物的互动。
            if (kind.startswith("witness_") or kind == "inspect_object") and subject is not None and subject <= -2:
                prop = -2-subject
                if prop >= len(self.props) or self.props[prop]["kind"] not in ("bag", "box"):
                    raise ValueError("角色目击的物体编号与导演道具表不符")
            label = category(kind)
            severity = "critical" if kind == "person_fall" else "warning" if kind in EMERGENCIES else "info"
            source = "private/motion_samples.npz#"
            actor_ref = source + f"bodies[:,{actor},{self.director['parts'].index('Hip')}]"
            prop_ref = source + f"props[:,{prop}]" if prop is not None else None
            track_ref = actor_ref if primary is None else prop_ref
            outcome_s = depart
            if kind == "person_fall" and exclusive:
                outcome_s = end
            if kind == "box_drop":
                settled = self._box_settled(prop, i)
                if settled is not None:
                    outcome_s, outcome = float(self.t[settled]), OUTCOMES["box_drop"]
            nearest = min(self.layout["points"], key=lambda k: np.linalg.norm(xyz[:2]-self.layout["points"][k]["xy"]))
            event = outdoor_event(self.ns, i, ident=f"{kind}_{seq:04d}", kind=kind, xyz=xyz, origin_ns=0,
                                  anchor="hip_joint" if primary is None else "parcel_center",
                                  evidence=track_ref.replace("[:", f"[{i}"), moving="dynamic_agent" if primary is None
                                  else "unknown", severity=severity)
            onset = event["sim_time_s"]
            event.update(command_s=cmd["sim_time_s"], index=actor, description=self.actors[actor]["description"],
                         subject=subject, cause=cmd["cause"], nearest_point=nearest, ground_truth_category=label,
                         subject_description=self.actors[subject]["description"] if subject is not None and subject >= 0 else None,
                         room_id="outdoor" if self.stage == "urbanverse" else "hospital_lobby",
                         trajectory_ref=track_ref, actor_trajectory_ref=actor_ref, prop_trajectory_ref=prop_ref,
                         physical_onset_s=onset, end_s=float(end), end_exclusive=bool(exclusive), departure_s=depart,
                         prop_index=prop, prop_name=self.props[prop]["name"] if prop is not None else None,
                         first_unoccluded_visible_s=None, visible_source_stamp_ns=None, visibility="no_depth_evidence",
                         outcome=outcome, outcome_s=outcome_s, outcome_first_visible_s=None,
                         outcome_observed=False, outcome_source_stamp_ns=None, support_pixels=0)
            stamp = self.sight["stamp_ns"]
            target, pixels, target_region, diagnostic_region = self._support(actor, kind, prop)
            event.update(target_region=target_region, diagnostic_region=diagnostic_region,
                         first_target_visible_s=None, target_source_stamp_ns=None, target_support_pixels=0,
                         target_visible_evidence_ref=None, first_diagnostic_visible_s=None)
            # 深度消息头可能因浮点秒转换而早一纳秒。只在已按原戳配对过的物理帧上切窗，原戳另存。
            before_end = self.frame_ns < round(end*1e9) + int(not exclusive)
            window = (self.frame_ns >= self.ns[i]) & before_end & (stamp >= 0)
            event.update(detail)
            if kind == "person_fall":
                # 站起过渡期可能首次露出头部。该曝光不能证明智能体见过倒地者。
                window &= self._prone(actor)[self.frame_steps]
                event["prone_evidence"] = dict(
                    exposure_stamps_ns=stamp[window].tolist(),
                    body_frames=int(np.count_nonzero(window & (target >= MIN_PIXELS))),
                    head_frames=int(np.count_nonzero(window & (pixels >= MIN_PIXELS))),
                    body_peak_pixels=int(np.max(target[window], initial=0)),
                    head_peak_pixels=int(np.max(pixels[window], initial=0)))
                self.falls[actor] = event
            in_view = np.flatnonzero(window & (target >= MIN_PIXELS))
            if in_view.size:
                j = in_view[0]
                event.update(first_target_visible_s=int(self.frame_ns[j])/1e9, target_source_stamp_ns=int(stamp[j]),
                             target_support_pixels=int(target[j]), target_visible_evidence_ref=f"sensors#/dynanav/depth@{stamp[j]}")
            supported = (stamp >= 0) & (pixels >= MIN_PIXELS)
            diagnosis = window & supported
            if kind in ("shoe", "pick_self", "rest"):
                # 站直时才露出的头部或瓶子只能证明目标入镜，无法证明看过下蹲或坐下。
                step = self.frame_steps
                diagnosis &= self.head[step, actor, 2] - self.floor[step, actor] < 1.2
                if kind != "rest":
                    diagnosis &= self.frames["labels"][:, actor] == kind
            seen = np.flatnonzero(diagnosis)
            if seen.size:
                s = int(stamp[seen[0]])
                visible = int(self.frame_ns[seen[0]])/1e9
                event.update(first_diagnostic_visible_s=visible, first_unoccluded_visible_s=visible,
                             first_visible_s=visible, visibility="surface_depth",
                             visible_source_stamp_ns=s, support_pixels=int(pixels[seen[0]]),
                             visible_evidence_ref=f"sensors#/dynanav/depth@{s}")
                if outcome_s is not None:
                    eligible = self.frame_ns <= round((end+2.)*1e9) if kind == "person_fall" else before_end
                    present = supported & (self.frame_ns >= round(outcome_s*1e9)) & eligible
                    if kind == "person_fall":
                        # 若随后再次倒地或弯腰，不将其头部命中当作本次站稳的可见证据。
                        _, leave = self._recovery(actor, i)
                        present &= self.frame_steps < leave
                    elif kind == "box_drop":
                        target = self.motion["props"][settled, prop, :3]
                        now = self.frames["props"][:, prop, :3]
                        present &= np.linalg.norm(now-target, axis=1) <= .04
                    if present.any():
                        event.update(outcome_first_visible_s=int(self.frame_ns[present][0])/1e9,
                                     outcome_source_stamp_ns=int(stamp[present][0]), outcome_observed=True)
            if kind == "person_fall":
                event["prone_evidence"].update(first_body_visible_s=event["first_target_visible_s"],
                                                first_head_visible_s=event["first_diagnostic_visible_s"])
            result.append(event)
        return sorted(result, key=lambda event: (event["physical_onset_s"], event["event_id"]))


def _inputs(run):
    capture = run / "native/capture"
    p = run / "private"
    meta = load_json(run / "manifest.json")
    if meta["status"] != "recorded" or meta.get("director") != "private/plan.json":
        raise ValueError("只评估已封存的在线人群场次")
    verify_seal(run, meta)
    plan, director = load_json(p / "plan.json"), load_json(p / "director.json")
    if (sha256_file(run / "district.usda") != meta["scene_sha256"] or
            sha256_file(p / "facts.json") != director["geometry_sha256"] or
            any(sha256_file(run / "config" / f) != digest for f, digest in plan["inputs"].items())):
        raise ValueError("冻结场景、几何或配置与采集时不一致")
    audit = audit_native_bag(run / "sensors", capture)
    if (not audit["complete"] or DEPTH not in audit["stamps"] or
            audit["files"] != load_json(run / "audit.json")["files"]):
        raise ValueError("同场七路不完整或录包有变化")
    with np.load(p / "motion_samples.npz", allow_pickle=False) as archive:
        samples = dict(archive)
    with np.load(p / "frames.npz", allow_pickle=False) as archive:
        frames = {k: archive[k] for k in ("times", "bodies", "props", "robot", "labels", "root", "joints_t", "joints_q")}
    stamps = np.rint(samples["times"] * 1e9).astype("i8")
    if len(stamps) <= 1 or not (np.diff(stamps) == 5_000_000).all():
        raise ValueError("物理步缺失或不满足二百赫兹")
    imu = audit["stamps"][IMU]
    physics_reference(run / TRUTH, samples, imu, imu["expected"])
    idx = np.flatnonzero(stamps % 100_000_000 == 0)
    if any(not np.array_equal(frames[k], samples[k][idx]) for k in ("times", "bodies", "props", "robot")):
        raise ValueError("十赫兹抽样与物理步不一致")
    for k, count in (("bodies", (len(director["actors"]), len(director["parts"]))),
                     ("props", (len(director["props"]),))):
        values = samples[k]
        if (values.shape != (len(stamps), *count, 7) or not np.isfinite(values).all()
                or np.any(np.abs(np.linalg.norm(values[..., 3:], axis=-1)-1.) > 1e-4)):
            raise ValueError("实测人物或道具姿态损坏")
    return meta, plan, director, audit, frames, samples, idx


def _summarize(run, motion, frames, idx, layout, director, sight, geometry, rows, commands, phase, reports):
    p = run / "private"
    interaction, clear, ttc = proximity(motion, director, geometry)
    sight.update(clearance_m=clear[idx], ttc_s=ttc[idx])
    stamps = motion["times"]
    native = load_json(run / "native/capture/result.json")
    episode = load_json(p / "episode.json")
    touching = reconcile_contacts(source_rows(p / "contacts.jsonl"), native["contact_pair_summary"],
                                  stamps[0], stamps[-1], callback_rows=native.get("rows", ()),
                                  executed_steps=native.get("executed_physics_steps"),
                                  require_span="process_id" in episode)
    contact_motion(touching, motion, director, frames)
    signals = startle_attribution(commands, load_json(run / "config/living.json")["reflex"])
    patrol = route_coverage(layout["route"], motion["robot"][:, :2], times=stamps)
    revisit_checks = revisit(rows, motion, sight)
    counts = Counter(r["kind"] for r in rows)
    startles = signals["raw_count"]
    severity = [e for e in rows if e["kind"] in EMERGENCIES]
    head = director["parts"].index("Head")
    probe = freeze_probe(frames["bodies"][:, :, head], motion["bodies"][0, :, head], sight)
    criteria = safety_criteria(touching, startles)
    diagnosed = sum(e["first_diagnostic_visible_s"] is not None for e in severity)
    appeared = sum(e["first_target_visible_s"] is not None for e in severity)
    return dict(contacts=touching, safety_gate_passed=all(criteria.values()), hard_criteria=criteria,
                startle_attribution=signals,
                startle_count=startles, social_startle_penalty=startles, proximity=interaction,
                startles_per_minute=startles*60./(stamps[-1]-stamps[0]), route=patrol, revisit=revisit_checks,
                counts=dict(counts), emergencies=len(severity),
                visible_emergencies=diagnosed, diagnostic_visible_emergencies=diagnosed,
                target_visible_emergencies=appeared, target_only_emergencies=appeared-diagnosed,
                reports=alarms(rows, reports, stamps[-1]), phase=phase, freeze_probe=probe,
                observations=int((sight["stamp_ns"] >= 0).sum()), unexposed_ticks=int((sight["stamp_ns"] < 0).sum()),
                notes="严格安全达标要求采样窗内有接触证据、接触账相符、零非地面碰撞且零惊扰。"
                      "归责独立展示。相位扫查只作对照，冻结场次不能用来评估智能体。")


def validate_visibility(row):
    """相同事件必须先物理生效，再有目标表面，最后达到严格判据。旧字段始终表示严格首见。"""
    target, diagnosed = row["first_target_visible_s"], row["first_diagnostic_visible_s"]
    onset, end = row["physical_onset_s"], row["end_s"]
    if (onset != row["physical_effect_s"] or end < onset or row["first_unoccluded_visible_s"] != diagnosed
            or row["first_visible_s"] != diagnosed or diagnosed is not None and (target is None or target > diagnosed)):
        raise ValueError("物理生效、目标入镜或严格判据时刻不相容")
    if row["kind"] == "person_fall":
        prone = row["prone_evidence"]
        stamps = prone["exposure_stamps_ns"]
        if not 0 <= prone["head_frames"] <= prone["body_frames"] <= len(stamps):
            raise ValueError("伏地头部及身体支持帧数与实际曝光总数不相容")
        for region, moment, stamp in (("body", target, row["target_source_stamp_ns"]),
                                      ("head", diagnosed, row["visible_source_stamp_ns"])):
            if (prone["first_"+region+"_visible_s"] != moment
                    or bool(prone[region+"_frames"]) != (moment is not None)
                    or (prone[region+"_peak_pixels"] >= MIN_PIXELS) != (moment is not None)
                    or moment is not None and stamp not in stamps):
                raise ValueError("倒地目标首见与伏地期间同帧支持不相容")
    for moment, stamp in ((target, row["target_source_stamp_ns"]), (diagnosed, row["visible_source_stamp_ns"])):
        if moment is not None and (not onset <= moment <= end or row["end_exclusive"] and moment == end
                                   or stamp is None or abs(round(moment*1e9)-stamp) > 1):
            raise ValueError("首见超出物理区间或原始曝光不对应")


def _export(out, rows, checks, questions, sight, schema):
    from jsonschema import Draft202012Validator

    validator = Draft202012Validator(load_json(schema))
    with (out / "events.jsonl").open("x", encoding="utf-8") as stream:
        for row in rows:
            validate_event(row, validator)
            validate_visibility(row)
            print(json.dumps(row, ensure_ascii=False, allow_nan=False), file=stream)
    np.savez_compressed(out / "sightings.npz", **sight)
    atomic_write_json(out / "scorecard.json", checks, ensure_ascii=False, indent=2, allow_nan=False)
    atomic_write_json(out / "qa.json", questions, ensure_ascii=False, indent=2, allow_nan=False)
    atomic_write_json(out / "questions.json", prompts(), ensure_ascii=False, indent=2)


def read_submission(runs, path, expected):
    """判分和收据使用同一份提交字节。禁止将已有私卷或指向私卷的链接当成智能体作答。"""
    resolved = path.resolve(strict=True)
    for candidate in (path.absolute(), resolved):
        if candidate.is_relative_to(runs) and "private" in candidate.relative_to(runs).parts:
            raise ValueError("报警与终局作答必须来自评分私卷以外")
    data = resolved.read_bytes()
    payload = json.loads(data, object_pairs_hook=unique_fields)
    if not isinstance(payload, expected):
        raise ValueError("报警须为数组，问答须为题号到答案的对象")
    return payload, str(resolved), hashlib.sha256(data).hexdigest()


def review(run: Path, reports: Path | None = None, answers: Path | None = None):
    """原调用方只取评分内容。"""
    return review_receipt(run, reports, answers)[1]


def review_receipt(run: Path, reports: Path | None = None, answers: Path | None = None):
    """原生模式只读采集和报警。评分输出不能覆盖运行数据、历史评分或智能体收件箱。"""
    root = data_root()
    check_volume(root, 32*1024**2)
    run = run.resolve()
    runs = root / "runs/street-game-simulation"
    run.relative_to(runs)
    p = run / "private"
    if p.resolve() != p:
        raise ValueError("评分根目录不能重定向到外部目录")
    submitted = {}
    for key, path, expected in (("reports", reports, list), ("answers", answers, dict)):
        if path is not None:
            submitted[key] = read_submission(runs, path, expected)
    meta, plan, director, audit, frames, motion, idx = _inputs(run)
    bank = (root / plan["bank"]).resolve()
    bank.relative_to(runs)
    schema = project_root() / "configs/simulation/street/living_event.schema.json"
    out = p / "score"
    if out.exists():
        out = p / datetime.now(timezone.utc).strftime("score-%Y%m%dT%H%M%S.%fZ")
    out.mkdir(mode=0o700)
    print(out, flush=True)
    receipt = dict(status="incomplete", source_commit=meta["commit"], commit=git("rev-parse", "HEAD"),
                   branch=git("branch", "--show-current"), changes=git("status", "--porcelain", "-uall"),
                   source_bag=run.name+"/sensors", files=audit["files"], calibration=meta["calibration"],
                   capture_sealed="capture_seal" in meta, physical_truth_sha256=sha256_file(run / TRUTH),
                   inputs={name: sha256_file(p/name) for name in SCORE_INPUTS}, config=plan["inputs"],
                   schema_sha256=sha256_file(schema), backup=None, report="experiments/street-game-simulation/LIVING.md",
                   ground_truth=run.name+"/private/", frames="舞台世界右手米制，竖直轴向上",
                   clock="仿真秒，事件按二百赫兹物理步切窗，保留原始曝光头时戳。动作切换帧归下一动作，采集截止帧保留。",
                   reproduce=["python3", "-B", "scripts/score_living_crowd.py", str(run)])
    for key, (_, path, digest) in submitted.items():
        receipt["reproduce"].extend(["--"+key, path])
        receipt[key+"_sha256"] = digest
    atomic_write_json(out / "manifest.json", receipt, ensure_ascii=False)
    layout = load_json(run / "config" / plan["layout"])
    geometry, surfaces = read_geometry(bank, director)
    anatomy = verify_motion(bank, frames, director, geometry)
    sight, depth = review_depth(run, frames, motion, director, surfaces)
    phase = dict(depth=depth, lidar=review_lidar(run, motion, director, surfaces))
    box = next((j for j, prop in enumerate(director["props"]) if prop["kind"] == "box"), None)
    with np.load(p / "prop_surfaces.npz", allow_pickle=False) as prop_surfaces:
        box_surface = None if box is None else prop_surfaces[str(box)]
    ledger = Ledger(motion, frames, director, layout, sight, plan["stage"], box_surface)
    commands = list(source_rows(p / "events.jsonl"))
    rows = ledger.events(commands)
    checks = _summarize(run, motion, frames, idx, layout, director, sight, geometry, rows, commands, phase,
                        submitted["reports"][0] if reports is not None else None)
    checks.update(episode=plan["episode"], anatomy=anatomy, execution=execution_record(run, meta),
                  unconfirmed=ledger.unconfirmed, interruptions=ledger.interruptions,
                  interrupted_segments=len(ledger.interruptions),
                  interrupted_commands=len({(r["index"], r["command_s"]) for r in ledger.interruptions}))
    questions = sheet(rows, director["signs"], sight, checks["revisit"], motion, director)
    if answers is not None:
        checks["qa_scoring"] = grade(questions, submitted["answers"][0])
    _export(out, rows, checks, questions, sight, schema)
    receipt.update(status="reviewed" if checks["freeze_probe"]["evidence"] != "frozen" else "invalid_frozen",
                   physical_steps=len(motion["times"]), depth_frames=checks["observations"], rows=len(rows),
                   outputs={v.name: sha256_file(v) for v in out.iterdir() if v.name != "manifest.json"})
    atomic_write_json(out / "manifest.json", receipt, ensure_ascii=False, indent=2, allow_nan=False)
    return out, checks
