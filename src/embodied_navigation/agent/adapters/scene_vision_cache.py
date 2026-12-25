"""静态场景中跨会话共享纯视觉推理结果，深度投影和记忆写入由各臂独立执行。"""

from __future__ import annotations

from collections import OrderedDict
from concurrent.futures import Future
from copy import deepcopy
from dataclasses import dataclass
import hashlib
import json
import math
import threading
from typing import Any, Callable, Sequence

import numpy as np


@dataclass(frozen=True)
class ViewBucket:
    scene_id: str
    xyz: tuple[int, ...]
    yaw: int
    prompts_hash: bytes


class SceneVisionCache:
    """每个场景维护有界缓存，相同请求的并发未命中只执行一次。"""

    def __init__(self, capacity: int = 32) -> None:
        if capacity < 1:
            raise ValueError("capacity must be positive")
        self.capacity = capacity
        self._values: OrderedDict[tuple, Any] = OrderedDict()
        self._pending: dict[tuple, Future] = {}
        self._lock = threading.Lock()

    def read(self, key: tuple, infer: Callable[[], Any], successful: Callable[[Any], bool]) -> Any:
        with self._lock:
            if key in self._values:
                value = self._values[key]
                self._values.move_to_end(key)
                return deepcopy(value)
            pending = self._pending.get(key)
            if pending is None:
                pending = self._pending[key] = Future()
                owner = True
            else:
                owner = False
        if owner:
            try:
                result = infer()
                ok = bool(successful(result))
                snapshot = deepcopy(result)
                if ok:
                    with self._lock:
                        self._values[key] = snapshot
                        if len(self._values) > self.capacity:
                            self._values.popitem(last=False)
                # 同一并发批次共享本轮成败结果，避免失败时唤醒的等待者按 N× 串行重试放大延时；
                # 失败结果不写入持久缓存，后续新批次仍会重新发起推理。
                with self._lock:
                    self._pending.pop(key, None)
                    pending.set_result((ok, snapshot))
                return result
            except BaseException as exc:
                with self._lock:
                    self._pending.pop(key, None)
                    if not pending.done():
                        pending.set_exception(exc)
                raise
        _ok, payload = pending.result()
        return deepcopy(payload)


class SceneVisionProvider:
    """绑定会话原有视觉客户端，未提供观测位姿的调用继续直接推理。"""

    def __init__(self, provider: Any, cache: SceneVisionCache, scene_id: str, endpoint: str) -> None:
        self.provider = provider
        self.cache = cache
        self.scene_id = scene_id
        self.session_client = bool(endpoint)
        self.provider_id = (type(provider), endpoint or id(provider))
        self.health_signature = ""

    def health(self) -> dict:
        status = self.provider.health()
        self.health_signature = json.dumps(status, sort_keys=True, default=str)
        return status

    def __getattr__(self, name: str) -> Any:
        return getattr(self.provider, name)


@dataclass(frozen=True)
class LocatedVision:
    client: SceneVisionProvider
    xyz: tuple[int, ...]
    yaw: int

    def _infer(self, operation: str, rgb: np.ndarray, prompts: Sequence[str], options: dict) -> Any:
        client = self.client
        call = getattr(client.provider, operation)
        args = (rgb, prompts) if operation == "segment_text" else (rgb,)
        descriptor = json.dumps([operation, list(prompts), options], sort_keys=True).encode()
        bucket = ViewBucket(client.scene_id, self.xyz, self.yaw, hashlib.sha256(descriptor).digest())
        # 同一量化格内可能有不同视角或遮挡，按真实像素及模型身份验证后才能复用。
        pixels = np.ascontiguousarray(rgb)
        key = (bucket, client.provider_id, client.health_signature, pixels.shape, pixels.dtype.str,
               hashlib.sha256(memoryview(pixels).cast("B")).digest())
        def successful(value: Any) -> bool:
            if value is None or getattr(client.provider, "last_error", None):
                return False
            # 外部共享客户端的错误字段可能被别臂覆盖。此时空检测无法区分无目标与故障。
            return operation != "segment_text" or bool(value) or client.session_client or not hasattr(
                client.provider, "last_error",
            )

        return client.cache.read(key, lambda: call(*args, **options), successful)

    def embed_image(self, rgb: np.ndarray) -> Any:
        return self._infer("embed_image", rgb, (), {})

    def segment_text(self, rgb: np.ndarray, prompts: Sequence[str], **options: Any) -> Any:
        return self._infer("segment_text", rgb, prompts, options)


def vision_at_pose(client: Any, xyz: Sequence[float], yaw_rad: float) -> Any:
    """用观测位姿选取四分之一米、三十度的空间桶。"""
    if isinstance(client, SceneVisionProvider):
        return LocatedVision(client, tuple(round(v * 4) for v in xyz), round(yaw_rad / (math.pi / 6)) % 12)
    return client
