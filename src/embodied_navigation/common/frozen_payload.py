"""跨层共享的不可变观测载荷。"""

from collections.abc import Mapping
from types import MappingProxyType
from typing import Any

import numpy as np


_PRIMITIVE_TYPES = (int, float, str, bool, bytes, type(None))


def freeze(value):
    """递归冻结传感器载荷，脱离可复用的字典、列表与数组缓冲区。"""
    t = type(value)
    if t in _PRIMITIVE_TYPES:
        return value
    if t is dict:
        if not all(type(key) is str or isinstance(key, str) for key in value):
            raise ValueError("payload keys must be strings")
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if t is list or t is tuple:
        return tuple(freeze(item) for item in value)
    if isinstance(value, Mapping):
        if not all(isinstance(key, str) for key in value):
            raise ValueError("payload keys must be strings")
        return MappingProxyType({key: freeze(item) for key, item in value.items()})
    if isinstance(value, (list, tuple)):
        return tuple(freeze(item) for item in value)
    if isinstance(value, np.ndarray):
        return freeze(value.tolist())
    if isinstance(value, np.generic):
        return freeze(value.item())
    if isinstance(value, (str, bool, int, float, bytes)) or value is None:
        return value
    raise TypeError(f"unsupported payload type: {type(value).__name__}")


def as_payload(value: Any) -> Any:
    """为工具回执生成独立的可序列化副本。"""
    if isinstance(value, Mapping):
        return {key: as_payload(item) for key, item in value.items()}
    if isinstance(value, tuple):
        return [as_payload(item) for item in value]
    return value
