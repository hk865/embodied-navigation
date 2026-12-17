"""移动传感器数据集读取器。默认接口不读取真值或任何人物标签。"""
import csv
from pathlib import Path
import struct

import numpy as np

POINT = np.dtype([("xyz","<f4",3),("ns","<u4"),("ch","<u2")])
HEADER = struct.Struct("<qI")


def scans(root):
    """逐圈返回起始时间（纳秒）和原生雷达局部坐标、束时偏移、线号。"""
    with (Path(root)/"cloud.bin").open("rb") as stream:
        while header := stream.read(HEADER.size):
            stamp, n = HEADER.unpack(header)
            if not 0 < n <= 32*1024:
                raise ValueError(f"原生 OS1 点数越界 {n}")
            points = np.fromfile(stream, dtype=POINT, count=n)
            if len(points)!=n:
                raise EOFError(f"扫描不完整 {stamp}")
            yield stamp, points


def images(root):
    """返回实际相机时间戳和相对路径组成的文件位置，文件名保留名义时刻。"""
    root = Path(root)
    with (root/"images.csv").open(newline="") as stream:
        for row in csv.DictReader(stream):
            yield int(row["stamp_ns"]), root/row["path"]


def imu(root):
    """按时间顺序提供 ns、角速度和三轴比力，无世界系位置。"""
    with (Path(root)/"imu.csv").open(newline="") as stream:
        rows=csv.reader(stream)
        next(rows)
        for row in rows:
            yield int(row[0]), np.array(row[1:4],dtype=float), np.array(row[4:],dtype=float)


def with_labels(root):
    """仅供离线检查。返回原始实例身份，离场时序异常见核验记录。"""
    with (Path(root)/"person.i8").open("rb") as labels:
        for stamp,points in scans(root):
            mark=np.fromfile(labels,dtype="i1",count=len(points))
            if len(mark)!=len(points) or not np.isin(mark,[-1,0,1]).all():
                raise ValueError("实例身份文件损坏")
            yield stamp,points,mark
        if labels.read(1):
            raise ValueError("多余的实例身份记录")
