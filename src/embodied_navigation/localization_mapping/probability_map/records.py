"""概率地图的不可变来源、几何与读写记录。长度为米，时间为所属时钟域的纳秒。"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

Vec = Tuple[float, float, float]
Matrix = Tuple[float, ...]
FrameId = Tuple[str, int]


@dataclass(frozen=True, order=True)
class ObsKey:
    frame: FrameId
    sensor: str
    sample: int


@dataclass(frozen=True, order=True)
class SupportKey:
    submap: str
    surface: int
    generation: int
    part: int = 0


@dataclass(frozen=True)
class KeyframeState:
    key: FrameId
    stamp_ns: int
    clock: str
    submap: str
    odom_body: Matrix
    world_body: Matrix
    calibration: str
    payload: str
    revision: int = 0
    velocity: Optional[Vec] = None
    bias: Optional[Matrix] = None
    imu_ref: Optional[str] = None
    uncertainty_ref: Optional[str] = None
    descriptor_ref: Optional[str] = None


@dataclass(frozen=True)
class Observation:
    """逐束去畸变后保留在采集帧机体系，可在相对位姿修订后再投影。"""
    key: ObsKey
    time_ns: int
    origin: Vec
    endpoint: Vec
    model: str
    parents: Tuple[ObsKey, ...] = ()
    range_kind: str = "slant"


@dataclass(frozen=True)
class PatchRef:
    frame: FrameId
    image: str
    mask: str
    camera: str
    direction: Vec
    depth_sources: Tuple[ObsKey, ...]
    exposure: Optional[float] = None
    valid: bool = True


@dataclass(frozen=True)
class Plane:
    """几何在子图局部系表示，本参考实现固定子图变换为单位阵。"""
    center: Vec
    normal: Vec
    u: Vec
    v: Vec
    scatter: Matrix
    parameter_cov: Optional[Matrix] = None
    fit_config: tuple = (0.5, 8, 0.035)


@dataclass(frozen=True)
class Eligibility:
    use_for_pose: bool = True
    admit_to_map: bool = True
    visible_for_render: bool = True
    retain_as_occluder: bool = True


@dataclass(frozen=True)
class Belief:
    existence: Optional[float] = None
    stability: Optional[float] = None
    horizon_ns: Optional[int] = None
    model: str = "unavailable"
    calibrated: bool = False


@dataclass(frozen=True)
class Support:
    key: SupportKey
    geometry: Plane
    half: Tuple[float, float]
    prior: Belief = Belief()
    revision: int = 0
    offset: Tuple[float, float] = (0., 0.)
    eligibility: Eligibility = Eligibility()
    patches: Tuple[PatchRef, ...] = ()


@dataclass(frozen=True)
class Contribution:
    source: ObsKey
    key: SupportKey
    weight: float = 1.
    rule: str = "fixed"
    unit: str = "beam"


@dataclass(frozen=True)
class ReadStamp:
    epoch: int
    key: SupportKey
    revision: int
    model: str


@dataclass(frozen=True)
class Evidence:
    """每组仅一份条件证据，似然为对数比，缺失与零分开。"""
    read: ReadStamp
    group: str
    sources: Tuple[ObsKey, ...]
    opportunity: bool
    outcome: str
    uv: Tuple[float, float]
    existence_llr: Optional[float] = None
    stability_llr: Optional[float] = None


@dataclass(frozen=True)
class FactorRef:
    update: str
    prior: str
    sources: Tuple[ObsKey, ...]
    supports: Tuple[ReadStamp, ...]
    status: str
    linearization: str
    correlation_group: str
    rows: Tuple[int, ...] = ()


@dataclass(frozen=True)
class ObservationUse:
    """观测前分布、事后归属和实际融合的回执分开；空键分别指无返回与未知来源。"""
    source: ObsKey
    prediction: Tuple[Tuple[Optional[SupportKey], float], ...]
    association: Tuple[Tuple[Optional[SupportKey], float], ...]
    factor: Optional[FactorRef] = None
