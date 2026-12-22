"""构造独立复访定位查询。只读本次估计的渲染关键点和曝光时刻，不读参考坐标。"""

import argparse
from pathlib import Path

import numpy as np

from embodied_navigation.common.geometry.rigid import inverse_transform
from observations import Training, read_beams
from robot_stream import write_beams


def prepare(source, output, *, query=True):
    """在同一刚体内将已补偿的起终点共同变换到曝光的相机光学系。"""
    train = Training.open(source)
    cameras = train.poses(source/"camera.json")
    images = train.poses(source/"exposure.json")
    output.mkdir(parents=True)
    for name in (("rgb", "training.json", "exposure.json") if query else ("rgb",)):
        (output/name).symlink_to((source/name).resolve(strict=True))
    (output/"laser").mkdir()
    for key, cam, image in zip(train.keys, cameras, images):
        T = inverse_transform(image) @ cam
        points, origins = read_beams(source, key)
        write_beams(output/"laser"/(key+".npz"), T, points, origins)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("output", type=Path)
    prepare(**vars(cli.parse_args()))
