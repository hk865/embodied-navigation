"""事件共享的局部几何与标识符校验。"""

import sys
from math import isfinite

import numpy as np

from ..core import validate_rigid_pose


DATACLASS_SLOTS = {"slots": True} if sys.version_info >= (3, 10) else {}


class RigidTransform(tuple):
    """按值比较的刚体矩阵，可直接参与矩阵乘法。"""

    __slots__ = ()

    def __new__(cls, matrix):
        return super().__new__(cls, map(tuple, validate_rigid_pose(matrix).tolist()))

    def __matmul__(self, other):
        return np.asarray(self) @ other


def nonnegative(value):
    if type(value) is not int or value < 0:
        raise ValueError("expected nonnegative integer")
    return value


def require_names(*values):
    if not all(isinstance(value, str) and value.strip() for value in values):
        raise ValueError("expected nonempty identifier")


def vector(values):
    xyz = tuple(float(x) for x in values)
    if len(xyz) != 3 or not all(map(isfinite, xyz)):
        raise ValueError("expected finite xyz")
    return xyz
