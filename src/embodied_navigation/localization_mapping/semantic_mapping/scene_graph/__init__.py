"""Keyframe-anchored hierarchical 3D scene graph.

Pure CPU (stdlib + numpy + scipy.spatial.cKDTree) representation linking SLAM
keyframes to floors, stairs, rooms, doorways, and objects so loop-closure pose
updates reproject all semantic entities deterministically without duplicating
geometry.
"""

from __future__ import annotations

from .graph import KeyframeSceneGraph
from .models import (
    SCHEMA,
    DoorwayEdge,
    FloorNode,
    ObjectNode,
    RoomNode,
    StairEdge,
)

__all__ = [
    "SCHEMA",
    "DoorwayEdge",
    "FloorNode",
    "KeyframeSceneGraph",
    "ObjectNode",
    "RoomNode",
    "StairEdge",
]
