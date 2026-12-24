"""保留历史命令与测试入口，运行时实现由定位建图包提供。"""

from pathlib import Path
import sys
from time import monotonic_ns

from embodied_navigation.localization_mapping.continuous_surface.publisher import (
    OUTPUTS, Listener as SurfaceListener, odometry, run,
)
from embodied_navigation.localization_mapping.continuous_surface.stream import LiveSurface, message_stamp_ns


class Listener(SurfaceListener):
    """保留旧入口的可注入单调时钟。"""

    def __init__(self, system, node):
        super().__init__(system, node, clock=lambda: monotonic_ns())


def pose_matrix(pose):
    """按原生后端的位姿约定转换消息。"""
    from embodied_navigation.localization_mapping.backend.node import pose_matrix as convert

    return convert(pose)


__all__ = ("Listener", "LiveSurface", "OUTPUTS", "message_stamp_ns", "odometry", "pose_matrix", "run")


if __name__ == "__main__":
    run(Path(sys.argv[1]))
