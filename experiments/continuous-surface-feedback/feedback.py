"""帧边界只发布地图到里程计的修正。输出单调前行，已发布历史与原生滤波状态不变。"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import numpy as np

from embodied_navigation.common.geometry.lie import se3_exp
from embodied_navigation.common.geometry.rigid import inverse_transform
from observable_map import ORDER, choose, linearize, split_guard
from descriptor_recovery import proposal as descriptor_proposal
from visual_recovery import proposal as visual_proposal
from plane_window import Node, recent, solve


@dataclass(frozen=True)
class Policy:
    """固定一个对照臂使用的约束选择、运动模型和接纳规则。"""
    guarded: bool = True
    bundle: bool = True
    photo: str = "weak"
    acceptance: bool = True
    split: bool = False
    motion: bool = False
    current: bool = False
    compete: bool = False
    edges: str = "relative"


ARMS = {
    "independent": Policy(False, False, "none", False),
    "mesh": Policy(False, False, "none"),
    "continuous": Policy(False, False, "none"),
    "guard": Policy(True, False, "none"),
    "bundle": Policy(photo="none"),
    "unclean": Policy(photo="unclean"),
    "always": Policy(photo="always"),
    "selective": Policy(),
    "limited": Policy(bundle=False, photo="none", split=True),
    "joint": Policy(photo="none", split=True),
    "raw_weak": Policy(photo="raw_weak", split=True),
    "guided": Policy(photo="weak", split=True),
    "direct": Policy(bundle=False, photo="weak", split=True),
    "timed": Policy(guarded=False, bundle=False, photo="none", motion=True),
    "sweep": Policy(bundle=False, photo="none", split=True, motion=True),
    "coupled": Policy(photo="none", split=True, motion=True),
    "tracked": Policy(photo="weak", split=True, motion=True),
    "single_host": Policy(photo="single_host", split=True, current=True),
    "many_hosts": Policy(photo="many_hosts", split=True, current=True),
    "physical_hosts": Policy(photo="physical_hosts", split=True, current=True),
    "regions": Policy(photo="regions", split=True, current=True),
    "regions_screened": Policy(photo="regions_screened", split=True, current=True),
    "sequence": Policy(photo="sequence", split=True, current=True),
    "sequence_screened": Policy(photo="sequence_screened", split=True, current=True),
    "projected": Policy(photo="none", split=True, current=True),
    "targeted": Policy(photo="weak", split=True, current=True),
    "unfiltered": Policy(photo="raw_weak", split=True, current=True),
    "recover": Policy(photo="recover", split=True, current=True),
    "ordinary_recovery": Policy(photo="ordinary_recovery", split=True, current=True),
    "layer_recovery": Policy(photo="layer_recovery", split=True, current=True),
    "reserved": Policy(bundle=False, photo="none", split=True, current=True, motion=True, compete=True),
    "validated": Policy(photo="none", split=True, current=True, motion=True, compete=True),
    "adjacent": Policy(photo="none", split=True, motion=True, current=True, edges="adjacent"),
    "stitched": Policy(photo="none", split=True, motion=True, current=True, edges="continuous"),
    "fixed_map": Policy(photo="none", split=True, motion=True, current=True, edges="fixed"),
    "responsive": Policy(photo="none", split=True, current=True, motion=True),
    "responsive_visual": Policy(photo="weak", split=True, current=True, motion=True),
}


@dataclass
class Decision:
    """单次表面求解的接纳状态、观测数量和独立复核代价。"""
    state: str
    applied: bool = False
    count: int = 0
    usable: int = 0
    degenerate: bool = False
    early: bool = False
    minimum: float = 0.
    weak: int = 0
    cut: int = 0
    images: int = 0
    unverified: int = 0
    window: int = 0
    shared: int = 0
    window_selected: bool = False
    bias_rms: float = 0.
    check_count: int = 0
    before: float = 0.
    after: float = 0.
    move_m: float = 0.
    sweep_m: float = 0.
    turn_rad: float = 0.


def verify(old, new, beams, minimum, visual):
    """独立复核同一批线号，拒绝支撑不足或固定分母下代价上升的提议。"""
    before, good = old
    after, kept = new
    if good.sum() < minimum or kept.sum() < max(minimum, int(.93*good.sum())):
        return "support"
    # 弱方向的纯切向改进未必改变点面距离，允许视觉通过小于单束量化噪声的差。
    slack = .0005 if visual >= 6 else 0.
    if (after-before).sum() > slack*len(beams.distances):
        return "worse"
    return "accepted"


def present_step(step, protection, image_info):
    """当前不可观轴上的历史约束不能重新变成测量。只按独立图块支持的方向逐渐放行。"""
    weak = protection.weak_basis_Uw
    if not weak.shape[1]:
        return step
    d = np.asarray([1./protection.scale_l0_m]*3+[1.]*3)
    whitened = step.reshape(-1, 6)/d
    component = whitened @ weak
    projected = whitened-component @ weak.T
    if image_info is not None:
        # 视觉只观测曝光时刻，不能解除一次扫描内的速度零空间。
        jac = d[:, None]*weak
        visual = jac.T @ image_info @ jac
        regularized = visual + np.eye(len(visual))/.004**2
        projected[0] += weak @ np.linalg.solve(regularized, visual @ component[0])
    return (projected*d).ravel()


def perturb(native, sign, lateral, yaw):
    """在触发帧机体坐标内横移并偏航，符号由试验设置。"""
    drift = se3_exp(sign*np.array([0., lateral, 0., 0., 0., np.deg2rad(yaw)]))
    return native @ drift @ inverse_transform(native)


def single_step(term):
    """使用相同的位姿先验求解单帧。扫描内速度项的先验已在构建量测时加入。"""
    h = term.H.copy()
    h[:6, :6] += np.diag(1./np.square([.012]*3+[.025]*3))
    return -np.linalg.solve(h, term.g)


def partition_check(beams):
    """每四条线中已有一条留出，按交错高度再分配成选解和最终验收两组。"""
    rank = (beams.ring//4) % 2 == 0
    return beams.select(rank), beams.select(~rank)


def bounded(step):
    """检查更新量是否有限且处于单步旋转和平移限幅内。"""
    return np.isfinite(step).all() and np.linalg.norm(step[:3]) <= .02 and np.linalg.norm(step[3:6]) <= .06


def prefer_window(surface, prediction, test, normal_mode, current, window):
    """单帧和多帧都不能改动选择用线束。候选位姿和候选束时修正必须同时评估。"""
    if not bounded(window) or len(test.x) < 24:
        return False
    if not bounded(current):
        return True

    def score(step):
        pose = prediction @ se3_exp(step[ORDER])
        return surface.check(pose, test.warp(step[6:]), normal_mode)

    base, support = score(current)
    proposed, kept = score(window)
    return bool(kept.sum() >= max(24, .93*support.sum()) and proposed.sum() < base.sum())


class CausalFeedback:
    """只在当前帧接纳地图校正，保持原生状态与历史输出不变。"""
    def __init__(self, surface, guard, policy, library=None, initial=None):
        self.surface = surface
        self.guard = guard
        self.policy = policy
        self.library = library
        self.config = guard.DegeneracyGuardConfig()
        self.weak = False
        self.correction = np.eye(4) if initial is None else initial.copy()
        self.history = deque(maxlen=16)
        self.archive = deque(maxlen=3)
        self.last = -1

    def update(self, obs, normal_mode="all"):
        """用已到达观测计算候选位姿，返回本帧位姿与复核决定。"""
        if obs.stamp_ns <= self.last or obs.max_event > obs.event:
            raise ValueError("不能重播已发布状态或消费晚到消息")
        self.last = obs.stamp_ns
        prediction = self.correction @ obs.native
        result = Decision(obs.reason)
        if obs.train is None:
            return prediction, result
        surf, cfg = self.surface, self.config
        matches = surf.match(prediction, obs.train, normal_mode)
        result.usable = len(matches.tile)
        if result.usable < 48:
            result.state = "insufficient"
            return prediction, result
        analysis = protection = None
        if self.policy.guarded:
            selected, analysis = choose(matches, self.guard, cfg, self.weak)
            self.weak = bool(analysis.is_degenerate)
            if self.policy.split:
                analysis, protection = split_guard(analysis)
            else:
                protection = analysis
            result.degenerate = bool(analysis.is_degenerate)
            result.cut = protection.weak_basis_Uw.shape[1]
            result.early = bool(analysis.early_stopped)
            result.weak = analysis.weak_basis_Uw.shape[1]
            result.minimum = float(analysis.eigenvalues[0])
        else:
            selected = np.ones(len(matches.tile), bool)
        result.count = int(selected.sum())
        c = linearize(matches, selected, protection, self.policy.motion)
        laser = c
        mode = self.policy.photo
        recover = {"recover": "confirmed", "ordinary_recovery": "all", "layer_recovery": "screened"}.get(mode)
        match = {"single_host": "single", "many_hosts": "many", "physical_hosts": "screened"}.get(mode)
        if mode.startswith(("regions", "sequence")):
            match = mode
        if not match and not recover and mode != "none" and (result.degenerate or mode in ("always", "unclean")):
            c, result.images, result.unverified = self.library.add(
                c, obs, prediction, self.guard, cfg, analysis, mode not in ("unclean", "raw_weak"),
                mode in ("weak", "raw_weak"))
        node = Node(surf.revision, obs.stamp_ns, obs.native, prediction, c)
        if self.policy.bundle:
            mode_edge = self.policy.edges
            nodes = recent(self.history, node, adjacent=mode_edge != "relative")
            result.window = len(nodes)
            step, result.shared, result.bias_rms = solve(nodes, continuous=mode_edge in ("continuous", "fixed"),
                                                        fixed=mode_edge == "fixed")
        else:
            result.window = 1
            step = single_step(c)
        if self.policy.current:
            visual = (c.H-laser.H)[:6, :6] if result.images >= 6 else None
            step = present_step(step, protection, visual)
        check = obs.check
        if self.policy.compete:
            choose_beams, check = partition_check(check)
            if self.policy.bundle:
                single = present_step(single_step(c), protection, None)
                result.window_selected = prefer_window(surf, prediction, choose_beams, normal_mode, single, step)
                if not result.window_selected:
                    step = single
        if match and result.cut:
            step, result.images = descriptor_proposal(self.library, obs, prediction, step, protection, match,
                                                       self.archive)
        if recover and result.cut:
            step, result.images = visual_proposal(self.library, obs, prediction, step, protection,
                                                  clean=recover)
        result.turn_rad = float(np.linalg.norm(step[:3]))
        result.move_m = float(np.linalg.norm(step[3:6]))
        result.sweep_m = float(np.linalg.norm(step[9:]))
        if not bounded(step):
            result.state = "jump"
            return prediction, result
        proposal = prediction @ se3_exp(step[ORDER])
        before = surf.check(prediction, check, normal_mode)
        test = check.warp(step[6:]) if self.policy.motion else check
        after = surf.check(proposal, test, normal_mode)
        result.check_count = int(before[1].sum())
        result.before = float(np.mean(before[0]))
        result.after = float(np.mean(after[0]))
        result.state = verify(before, after, check, max(24, len(check.x)//8), result.images)
        if self.policy.acceptance and result.state != "accepted":
            return prediction, result
        result.applied = True
        if self.policy.bundle:
            self.history.append(node)
        self.correction = proposal @ inverse_transform(obs.native)
        return proposal, result
