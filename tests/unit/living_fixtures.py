"""固定种子的小规模人群与合成位姿，用于验证决策因果和视觉边界。"""

import json
from pathlib import Path

import numpy as np

from embodied_navigation.simulation.street.living.perception import Robot
from embodied_navigation.simulation.street.living.world import LivingWorld

DIRECTORY = Path(__file__).resolve().parents[2] / "configs/simulation/street"


def read(name):
    return json.loads((DIRECTORY / (name + ".json")).read_text())


def world(episode=0, n=18, layout="boulevard", seed=41):
    spec = read("living")
    return LivingWorld(spec, read(layout), read("living_motion"), list(spec["episodes"])[episode], n, seed, [])


def dog(xy, velocity=(0, 0)):
    return Robot(np.r_[xy, .64], np.r_[velocity, 0.], 0.)
