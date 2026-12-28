"""随身水瓶在手指、抛物线、地面和手指之间切换。近距离实测对准后才允许重新握持。"""

from __future__ import annotations

import math
import numpy as np

from .kinematics import rotate_xy
from .motion import RETRIEVE_S


class PersonalBottle:
    """运动学道具。以测得的手指位置落地，位置连续，不依赖动作必定完成的假设。"""

    def __init__(self, height, reach, ground):
        self.half = height / 2
        self.reach = reach
        self.ground = ground
        self.held = True
        self.started = False
        self.xyz = None

    def _release(self, drive, seconds):
        self.start = seconds
        self.origin = self.xyz
        xy = drive.position[:2] + rotate_xy(self.reach[:2], drive.yaw)
        self.landing = np.r_[xy, self.ground(xy) + self.half]
        self.duration = math.sqrt(2. * max(.001, self.origin[2] - self.landing[2]) / 9.81)
        self.held = False

    def target(self, palm, drive, seconds):
        wanted = palm.copy()
        wanted[2] = max(self.ground(palm) + self.half, palm[2] + self.half - self.reach[2])
        retrieving = drive is not None and drive.action == "retrieve"
        if retrieving and not self.started and self.held:
            self._release(drive, seconds)
        self.started = retrieving
        if not self.held:
            f = min(1., (seconds - self.start) / self.duration)
            self.xyz = self.origin + (self.landing - self.origin) * [f, f, f*f]
            if (retrieving and f == 1. and drive.elapsed >= RETRIEVE_S - 1e-7
                    and math.dist(self.xyz, wanted) < .035):
                self.held = True
        if self.held:
            self.xyz = wanted
        return [*self.xyz, 0., 0., 0., 1.]
