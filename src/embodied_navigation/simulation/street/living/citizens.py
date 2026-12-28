"""每人独立随机流、日程偏好和短时感官记忆。种子与身份只留在仿真内。"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from enum import Enum
import math

import numpy as np

from .steering import bearing


class NpcArchetype(str, Enum):
    COMMUTER = "commuter_hurried"
    PHONE = "phone_distracted"
    TOURIST = "stroller_tourist"
    GUARD = "shopkeeper_guard"
    COURIER = "courier_porter"
    ELDER = "elderly_tired"
    GROUP = "social_pair_group"
    CURIOUS = "curious_prankster"
    OPPORTUNIST = "opportunist"


@dataclass(frozen=True)
class Personality:
    curiosity: float
    caution: float
    altruism: float
    distraction: float
    compliance: float
    stamina: float

    @property
    def bubble(self):
        return .6 + 1.4 * self.caution


@dataclass(frozen=True)
class Intent:
    label: str
    goal: np.ndarray | None = None
    pace: float = 0.
    pose: str = "move"
    duration: float = 0.
    face: float | None = None
    overlay: str = ""
    focus: float | None = None
    layer: str = "schedule"


@dataclass
class Citizen:
    index: int
    role: NpcArchetype
    traits: Personality
    model: str
    assignment: str
    group: str
    home: str
    rng: np.random.Generator
    xy: np.ndarray
    yaw: float
    speed: float
    reaction_s: float
    preferred: list
    phase: float
    velocity: np.ndarray = field(default_factory=lambda: np.zeros(2))
    heading_rate: float = 0.
    look: float = 0.
    down: float = 0.
    covered: float = 0.
    energy: float = 1.
    anchored: bool = False
    label: str = ""
    label_since: float = 0.
    phase_name: str = "new"
    phase_since: float = 0.
    due: float = 0.
    next_point: str = ""
    target: np.ndarray | None = None
    route: list = field(default_factory=list)
    last_progress: float = 0.
    last_dist: float = math.inf
    blocked: float = 0.
    saw_dog: float = -math.inf
    interest_until: float = -math.inf
    cooldown: float = -math.inf
    step_aside: np.ndarray | None = None
    startled_until: float = -math.inf
    startled_clear: bool = True
    flinch: str = "back"
    encounter: str = ""
    inspect_at: np.ndarray | None = None
    inspect_yaw: float = 0.
    yield_until: float = -math.inf
    yield_after: float = -math.inf
    yield_seen: float = -math.inf
    witness: str = ""
    witness_key: tuple = ()
    incident_deadlines: dict = field(default_factory=dict)
    inspected_incidents: set = field(default_factory=set)
    respond_until: float = -math.inf
    glance_target: np.ndarray | None = None
    glance_until: float = -math.inf
    glance_after: float = -math.inf
    last_witness: float = -math.inf
    incident: np.ndarray | None = None
    victim: int | None = None
    helped: bool = False
    last_bag: float = -math.inf
    first_unattended: float = math.inf
    bag_seen: np.ndarray | None = None
    watched_person: int | None = None
    watched_bag: int | None = None
    search_until: float = -math.inf
    inspection_m: float = 1.5
    committed_s: float = 0.
    impacted: bool = False
    routine_after: float = 0.
    routine_distance: float = 0.
    photo_distance: float = 0.
    laces_done: bool = False
    hold_origin: np.ndarray | None = None
    fall_heading: float = 0.
    assisted_at: float = math.inf
    checked_at: float = math.inf
    reservation: str = ""
    detour_until: float = -math.inf
    detour: np.ndarray | None = None
    departed: bool = False
    last_focus: float | None = None
    left_item: bool = False
    occupied_hands: bool = False
    fabric: dict | None = None
    bottle_stance: np.ndarray | None = None
    bottle_yaw: float = 0.
    bottle_held: bool | None = None
    bottle_reach: tuple[float, float] = (.34, .13)

    @property
    def saw_owner(self):
        """本人曾见到包旁的看管者，未必就是物品的所有者。"""
        return self.watched_person is not None

    @property
    def phone_active(self):
        return self.role == NpcArchetype.PHONE and not self.label.startswith("flinch")

    @property
    def has_device(self):
        return self.role in (NpcArchetype.PHONE, NpcArchetype.CURIOUS) or self.assignment == "photo"

    @property
    def carries_bottle(self):
        return (self.assignment in ("pick_self", "rest", "line") or
                (self.assignment == "ambient" and self.role in (NpcArchetype.TOURIST, NpcArchetype.ELDER)))

    def appearance(self, descriptions):
        description = descriptions[self.model]
        if self.fabric:
            # 只替换在舞台上实际染色的上衣。其余面料、帽子与皮肤均保留源资产。
            fields = description.split("、")
            slot = 1 if self.model in ("male_adult_construction_03", "male_adult_police_04") else 0
            fields[slot] = self.fabric["name"] + "色" + self.fabric["cut"]
            description = "、".join(fields)
        return dict(index=self.index, role=self.role.value, model=self.model, description=description, fabric=self.fabric,
                    task=self.assignment, group=self.group, traits=asdict(self.traits), bubble_m=self.traits.bubble,
                    pace_mps=self.speed, reaction_s=self.reaction_s, stride_phase=self.phase,
                    inspection_m=self.inspection_m, interest_s=self.committed_s)

    def start(self, name, now, duration=0.):
        self.phase_name, self.phase_since, self.due = name, now, now + duration
        self.route.clear()
        self.target = None
        self.detour, self.detour_until = None, -math.inf
        self.last_dist = math.inf
        self.last_progress = now
        self.blocked = 0.


def seat_point(point, side):
    """以放包侧为正。镜像时同时交换坐位、道具、起身和握持的接近点。"""
    if point.bag_side == "right":
        side = -side
    return point.xy + .10 * bearing(point.yaw) + side * bearing(point.yaw + math.pi / 2)


def spawn(config, district, motion, count, seed, network):
    """增加密度时已声明的角色不换种子。新增人物只在无静态障碍的行走区域出现。"""
    models = motion["walkers"]
    assignment_models = motion["assignment_models"]
    counts = dict.fromkeys(motion["models"], 0)
    cuts = {"shirt": "长袖", "policeshirt": "短袖", "scrubsshirt": "短袖", "labcoat": "长外套", "vest": "马甲"}
    # 服装用独立随机流，换装不会改变步速、反应时或已抽好的日程。
    fabrics = {name: np.random.default_rng([seed, j, 0]).permutation(len(motion["palette"]) + 1)
               for j, name in enumerate(motion["fabrics"])}
    spec = config["archetypes"]
    cast = district["cast"]
    actors = []
    kinds = [NpcArchetype.COMMUTER, NpcArchetype.PHONE, NpcArchetype.TOURIST, NpcArchetype.ELDER]
    for i in range(count):
        rng = np.random.default_rng(np.random.SeedSequence([seed, i]))
        if i < len(cast):
            role, x, y, angle, home, assignment, *tag = cast[i]
            role = NpcArchetype(role)
            group = tag[0] if tag else ""
            position = np.array([x, y], float)
            if assignment == "owner":
                position = seat_point(network.points[home], -.30)
        else:
            role = kinds[rng.integers(len(kinds))]
            group, assignment, angle = "", "ambient", rng.uniform(-180, 180)
            home = str(rng.choice(list(network.points)))
            # 额外客流先落在人行岸上，再由路口放行。找空位的次数不应改变性格与日程抽样。
            locations = np.random.default_rng([seed, i, 1])
            for _ in range(1000):
                position = network.nodes[locations.integers(len(network.nodes))] + locations.uniform(-1.85, 1.85, 2)
                bank = network.bank(position, -network.radius)
                if network.opposite and not bank:
                    continue
                if (network.free(position, .39) and all(math.dist(position, p.xy) > .88 for p in actors)
                        and math.dist(position, district["route"][0]) > 2.
                        and network.connects(position, network.graphs[bank][0]).any()):
                    break
            else:
                raise ValueError("密度超出步道可放置范围")
        raw = spec[role.value]
        traits = Personality(**{k: float(np.clip(v + rng.uniform(-.09, .09), 0., 1.))
                                for k, v in raw["traits"].items()})
        model = assignment_models.get(assignment, models[(i + seed) % len(models)])
        p = Citizen(i, role, traits, model, assignment, group, home, rng, position,
                    math.radians(angle), rng.uniform(*raw["speed_mps"]), rng.uniform(*raw["reaction_s"]),
                    raw["goals"], rng.random(), energy=.55 + .45 * traits.stamina,
                    inspection_m=rng.uniform(1.2, 1.8), committed_s=rng.uniform(5., 10.))
        if model in fabrics:
            sequence = fabrics[model]
            index = int(sequence[counts[model] % len(sequence)])
            if index:
                key = motion["fabrics"][model]
                p.fabric = dict(motion["palette"][index-1], key=key, cut=cuts[key])
        counts[model] += 1
        actors.append(p)
    return actors
