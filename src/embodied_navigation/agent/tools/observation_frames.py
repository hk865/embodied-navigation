"""Episode-local RGB-D attachment anchors, retained on the same volume as RGB."""
from __future__ import annotations

from dataclasses import dataclass
from functools import partial
from pathlib import Path
from typing import Any, Callable, Mapping, Sequence

import numpy as np

from embodied_navigation.agent.runtime import ImageAttachment


@dataclass(frozen=True)
class FrameTile:
    view: str
    rect: tuple[int, int, int, int]
    depth_path: Path | None
    sensor_pose: tuple | None


@dataclass(frozen=True)
class CameraFrame:
    frame_id: str
    batch: int
    source_size: tuple[int, int]
    tiles: tuple[FrameTile, ...]
    robot_xyz: tuple[float, ...]
    yaw: float
    keyframe_id: str | None
    capture_monotonic_ns: int


class ObservationFrameStore:
    """Rendered frames become queryable when the runtime encodes their attachment."""
    def __init__(self) -> None:
        self._batch = 0
        self._cleared_through = 0
        self._sent: dict[str, tuple[CameraFrame, int, int]] = {}
        self._latest: list[str] = []
        self._latest_batch = -1

    def clear_history(self) -> None:
        """Drop access to prior-subtask frames while retaining unique capture numbers."""
        self._cleared_through = self._batch
        self._latest.clear()
        self._sent.clear()
        self._latest_batch = -1

    def next_batch(self) -> int:
        self._batch += 1
        return self._batch

    def bind(self, attachment: ImageAttachment, *, batch: int, source_size: tuple[int, int],
             layout: Mapping[str, tuple[int, int, int, int]], depths: Mapping[str, Any],
             poses: Mapping[str, tuple], robot_pose: tuple, keyframe_id: str | None,
             frames_dir: Path, capture_monotonic_ns: int) -> ImageAttachment:
        tiles = []
        for view, rect in layout.items():
            depth = depths.get(view)
            path = None
            if isinstance(depth, np.ndarray):
                path = frames_dir / f"capture_{batch:06d}_{view}_depth.npy"
                np.save(path, depth, allow_pickle=False)
            pose = poses.get(view)
            tiles.append(FrameTile(view, rect, path, tuple(tuple(a) for a in pose) if pose else None))
        name = next(iter(layout)) if len(layout) == 1 else "mosaic"
        frame_id = f"rgb-{batch}-{name}"
        xyz, yaw = robot_pose
        frame = CameraFrame(frame_id, batch, source_size, tuple(tiles), tuple(map(float, xyz)),
                            float(yaw), keyframe_id, capture_monotonic_ns)
        return ImageAttachment(attachment.path, attachment.label, frame_id, partial(self._encoded, frame))

    def _encoded(self, frame: CameraFrame, width: int, height: int) -> tuple[str, Callable[[], None]]:
        frame_id = frame.frame_id
        if frame.source_size != (width, height):
            frame_id = f"{frame_id}-{width}x{height}"
        source_w, source_h = frame.source_size
        rectangles = []
        for tile in frame.tiles:
            left, top, right, bottom = tile.rect
            corners = (left * width / source_w, top * height / source_h,
                       right * width / source_w, bottom * height / source_h)
            rectangles.append(tile.view + "[" + ",".join(f"{v:g}" for v in corners) + "]")
        label = f"frame_id={frame_id} pixels={width}x{height} tiles=" + " ".join(rectangles)
        return label, partial(self._delivered, frame_id, frame, width, height)

    def _delivered(self, frame_id: str, frame: CameraFrame, width: int, height: int) -> None:
        if frame.batch <= self._cleared_through:
            return
        self._sent[frame_id] = frame, width, height
        if frame.batch != self._latest_batch:
            self._latest.clear()
            self._latest_batch = frame.batch
        self._latest.append(frame_id)

    def resolve(self, frame_id: str | None, pixel: Sequence[float], view: str,
                normalized: bool) -> tuple[str, CameraFrame, FrameTile, float, float]:
        if frame_id is None:
            for candidate in self._latest:
                frame = self._sent[candidate][0]
                if ((view == "auto" and (len(frame.tiles) > 1 or frame.tiles[0].view == "front"))
                        or (view == "mosaic" and len(frame.tiles) > 1)
                        or any(t.view == view for t in frame.tiles)):
                    frame_id = candidate
                    break
        if not isinstance(frame_id, str) or frame_id not in self._sent:
            raise ValueError("unknown_or_unsent_frame_id")
        frame, sw, sh = self._sent[frame_id]
        if not isinstance(pixel, (list, tuple)) or len(pixel) != 2:
            raise ValueError("pixel_xy must be a pair")
        x, y = map(float, pixel)
        if normalized:
            if not (0 <= x <= 1 and 0 <= y <= 1):
                raise ValueError("normalized pixel outside attachment")
            x, y = x * (sw - 1), y * (sh - 1)
        if not (0 <= x < sw and 0 <= y < sh):
            raise ValueError("pixel outside attachment")
        w, h = frame.source_size
        x, y = (x + 0.5) * w / sw, (y + 0.5) * h / sh
        for tile in frame.tiles:
            l, t, r, b = tile.rect
            if l <= x < r and t <= y < b:
                if view not in ("auto", "mosaic", tile.view):
                    raise ValueError("pixel disagrees with requested view")
                if tile.depth_path is None:
                    raise ValueError("view_depth_unavailable")
                return frame_id, frame, tile, (x-l)/(r-l), (y-t)/(b-t)
        raise ValueError("no RGB content at pixel")
