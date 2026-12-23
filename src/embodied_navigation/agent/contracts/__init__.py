"""具身推理内核与平台和基准之间的公共契约。"""

from .world import (
    CameraPerceptionPort,
    EpisodeHostPort,
    LocomotionActuatorPort,
    LandmarkFrame,
    LandmarkLedgerPort,
    MissingLandmarkFrame,
    MemoryWorldPort,
    SensorPerceptionPort,
    SpatialMemoryPort,
    VisionBackend,
    VisionProvider,
    WaypointActuator,
)
from .tools import RegisteredTool, ToolPlugin, ToolRegistry
from .benchmark import BenchmarkSpec, ExperimentHarness
from .fast_harness import (
    DEFAULT_TACTICAL_PLAYBOOKS,
    DynamicTrackTagRecord,
    DynamicVlnEvalMetrics,
    ExternalQueryPort,
    FastProbeSignal,
    FastSelectorVerdict,
    MemoryAnchorRecord,
    OcrBackend,
    OcrDetection,
    TacticalPlaybook,
    ThreeSegmentContextBundle,
    VALID_ANCHOR_KINDS,
    VALID_PROBE_LEVELS,
)
