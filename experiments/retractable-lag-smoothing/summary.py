"""核对时间前缀、重解等价性与退化对照，汇总成绩与输入摘要。"""

from pathlib import Path
import hashlib
import json
import subprocess
import sys

import numpy as np


def check_prefix(trace, imu, count=100):
    """截取前一百次观测，未抵达的掩码不能影响实时位姿或已交付的中心帧。"""
    import struct
    prefix = Path('prefix')
    prefix.mkdir()
    with trace.open('rb') as source, (prefix/'lag.bin').open('wb') as out:
        source.seek(8)
        for _ in range(count):
            header = source.read(216)
            n, = struct.unpack_from('<I', header, 212)
            source.seek(n*68, 1)
            patches, = struct.unpack('<I', source.read(4))
            if patches:
                source.seek(96+536*patches, 1)
            center, = struct.unpack('<q', source.read(8))
            if center:
                mask, = struct.unpack('<I', source.read(4))
                source.seek(28*mask, 1)
        length = source.tell()
        source.seek(0)
        out.write(source.read(length))
    subprocess.run(['../solve', 'lag.bin', imu], cwd=prefix, check=True)
    for path in Path().glob('*.tum'):
        short = (prefix/path).read_bytes().splitlines()
        expected = count-6 if path.stem.endswith('_delayed') else count
        assert len(short)==expected and short==path.read_bytes().splitlines()[:expected]


def digest(p):
    with p.open("rb") as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def translation_information():
    """计算固定姿态下激光平移信息的变化。弱向取撤销前最小特征值对应的方向。"""
    rows = np.loadtxt("translation.csv", dtype=str, delimiter=",")
    centers = np.loadtxt("timing.csv", dtype=str, delimiter=",", skiprows=1, usecols=1)
    np.testing.assert_array_equal(rows[:, 0], centers)
    before, after = (rows[:, i:i+9].astype(float).reshape(-1, 3, 3) for i in (1, 10))
    spectrum, basis = np.linalg.eigh(before)
    delta = before - after
    weak = basis[:, :, 0]
    lost = np.einsum("ni,nij,nj->n", weak, delta, weak)
    # 在有正信息的子空间中白化，避免给完全不可观的方向虚构比例。
    valid = spectrum > 1e-12 * spectrum[:, -1:]
    inv = np.zeros_like(spectrum)
    inv[valid] = 1. / np.sqrt(spectrum[valid])
    U = basis * inv[:, None, :]
    largest = np.linalg.eigvalsh(U.transpose(0, 2, 1) @ delta @ U)[:, -1]
    valid_weak = valid[:, 0]
    ratios = lost[valid_weak] / spectrum[valid_weak, 0]
    def table(values):
        return dict(zip(("p50", "p95", "max"), np.percentile(100.*values, [50, 95, 100]).tolist()))
    return dict(full_rank=int(valid_weak.sum()),
                trace_percent=100.*np.trace(delta.sum(0))/np.trace(before.sum(0)),
                weakest_percent=table(ratios) if len(ratios) else None,
                worst_direction_percent=table(largest))


def summarize(trace, imu, truth, calibration):
    x = np.genfromtxt('timing.csv', names=True, delimiter=',')
    scores = json.loads(Path('scores.json').read_text())
    assert len(x) == scores['coverage']['delayed']['poses']
    assert np.all(x['blocks']==4) and np.all(x['removed']<=x['flagged'])
    assert np.all(x['max_state_diff']<1e-7) and np.all(x['gram_relative']<1e-9)
    corridor = np.loadtxt('corridor.csv', skiprows=1, delimiter=',')
    for group in (corridor[:4], corridor[4:]):
        assert np.allclose(group[0, 3:], group[-1, 3:])
        assert group[1, -1] > group[2, -1] > group[3, -1]
    check_prefix(trace, imu)
    def read(file):
        return Path(file+'.txt').read_text().strip()
    record = dict(commit=read('commit'), branch=read('branch'), changes=read('changes'),
                  inputs={str(p):digest(p) for p in (trace,imu,truth,calibration)},
                  sources={str(p):digest(p) for p in Path('source').rglob('*') if p.is_file()},
                  time='消息头纳秒，七帧窗口中心等待三帧，前 100 帧前缀复算逐字节一致',
                  frame='camera_init，角速度及比力在 IMU 系，线性化参考与原始关联来自同一前端',
                  truth='Dynamic01 真值和 Dynamic02 独立标定只供轨迹评测。无逐点真值。',
                  counts={k:int(x[k].sum()) for k in x.dtype.names[2:7]},
                  quantiles={k:dict(zip(('p50','p95','max'), np.percentile(x[k],[50,95,100]).tolist()))
                             for k in x.dtype.names[7:]},
                  translation=translation_information(), coverage=scores['coverage'],
                  results=['scores.json','timing.csv','corridor.csv','translation.csv'],
                  report='experiments/retractable-lag-smoothing/REPORT.md',
                  reproduce='bash experiments/retractable-lag-smoothing/benchmark.sh TRACE IMU GT CALIB',
                  backup='冻结源在 source，原始传感器、配置和残差输入保留在数据卷',status='completed')
    Path('manifest.json').write_text(json.dumps(record,indent=2,ensure_ascii=False)+'\n')
    print(json.dumps(record['counts']))


if __name__ == '__main__':
    summarize(*(Path(arg) for arg in sys.argv[1:]))
