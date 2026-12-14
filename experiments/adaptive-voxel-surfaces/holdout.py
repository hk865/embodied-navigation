"""从父版已确认云中抽取互不重叠的七帧窗口，评价下一个窗口的点面绝对距离。"""

import argparse
import csv
import json
from pathlib import Path
import struct
import subprocess

import numpy as np
from sensor_msgs.msg import PointCloud2
from sensor_msgs_py.point_cloud2 import read_points_numpy

from embodied_navigation.localization_mapping.backend.visibility_replay import read_messages


def evaluate(capture, executable, output):
    output.mkdir(parents=True, exist_ok=False)
    frames = 0
    stream = output/'pairs.bin'
    with stream.open('wb') as data:
        for _, stamp, msg in read_messages(capture/'output', {'/dynanav/slam/confirmed_cloud': PointCloud2}):
            if msg.header.frame_id != 'camera_init':
                raise ValueError("只比较同一世界系中的点")
            # 每 14 个中心取第一个和第八个。尾部不足两个完整窗口时不取。
            if frames % 7 == 0 and frames < 14*124:
                xyz = read_points_numpy(msg, field_names=['x', 'y', 'z'])
                if not np.isfinite(xyz).all():
                    raise ValueError("确认云含非有限数值")
                data.write(struct.pack('<qI', stamp, len(xyz)))
                data.write(np.ascontiguousarray(xyz, dtype='<f4').tobytes())
            frames += 1
        if frames != 1741:
            raise ValueError("父版 Dynamic01 窗口不完整")

    rows = output/'pairs.csv'
    with stream.open('rb') as data, rows.open('wb') as out:
        subprocess.run([executable], stdin=data, stdout=out, check=True)
    with rows.open() as file:
        pairs = list(csv.DictReader(file))
    results = {s: summarize([r for r in pairs if r['subset']==s]) for s in ('all','split_only')}
    (output/'summary.json').write_text(json.dumps(results,indent=2)+'\n')
    print(results)


def summarize(pairs):
    assert len(pairs) == 124
    gaps = np.array([int(r['b_ns'])-int(r['a_ns']) for r in pairs])
    assert np.all((gaps>600000000) & (gaps<800000000))
    counts = {name:sum(int(row[name]) for row in pairs)
              for name in ('eligible','split','revisited','fine_planes','points','closer','worse','fallback')}
    result = dict(pairs=len(pairs), **counts, median_gap_s=float(np.median(gaps)*1e-9))
    for name in ('single','multi','fine'):
        result[name+'_mae_mm'] = 1000*sum(float(r[name]) for r in pairs)/counts['points']
        result[name+'_rmse_mm'] = 1000*(sum(float(r['sq_'+name]) for r in pairs)/counts['points'])**0.5
    result['nonempty'] = sum(int(r['points'])>0 for r in pairs)
    result['pairs_better'] = sum(float(r['single'])>float(r['multi']) for r in pairs)
    result['pairs_better_than_fine'] = sum(float(r['fine'])>float(r['multi']) for r in pairs)
    return result


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('capture', type=Path)
    parser.add_argument('executable', type=Path)
    parser.add_argument('output', type=Path)
    evaluate(**vars(parser.parse_args()))
