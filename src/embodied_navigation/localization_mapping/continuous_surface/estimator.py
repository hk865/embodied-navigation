"""以当前整扫的独立留出束复核地图校正，只更新外部换系。"""

from dataclasses import dataclass

import numpy as np

from embodied_navigation.common.geometry.lie import se3_exp
from embodied_navigation.common.geometry.rigid import inverse_transform
from .constraints import ORDER, choose, linearize, split_guard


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


def single_step(term):
    """使用相同的位姿先验求解单帧。扫描内速度项的先验已在构建量测时加入。"""
    h = term.H.copy()
    h[:6, :6] += np.diag(1./np.square([.012]*3+[.025]*3))
    return -np.linalg.solve(h, term.g)


def bounded(step):
    """检查更新量是否有限且处于单步旋转和平移限幅内。"""
    return np.isfinite(step).all() and np.linalg.norm(step[:3]) <= .02 and np.linalg.norm(step[3:6]) <= .06


@dataclass(frozen=True)
class _SingleScan:
    """已验证的单扫策略，离线消融可通过子类替换策略与提议。"""

    guarded: bool = True
    split: bool = True
    motion: bool = True
    acceptance: bool = True


class CausalFeedback:
    """在当前帧复核整扫校正，原生滤波状态与已发布的历史保持不变。

    surface 提供逐束匹配与独立复核，guard 提供退化配置与增量选择。
    initial 是地图到原生坐标关系的初值，左乘原生机体位姿得到地图系机体位姿。
    """

    policy = _SingleScan()

    def __init__(self, surface, guard, initial=None):
        self.surface = surface
        self.guard = guard
        self.config = guard.DegeneracyGuardConfig()
        self.weak = False
        self.correction = np.eye(4) if initial is None else initial.copy()
        self.last = -1

    def _propose(self, c, obs, prediction, analysis, protection, result, normal_mode):
        result.window = 1
        return single_step(c), obs.check, None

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
        step, check, on_accept = self._propose(c, obs, prediction, analysis, protection, result, normal_mode)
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
        if on_accept is not None:
            on_accept()
        self.correction = proposal @ inverse_transform(obs.native)
        return proposal, result
