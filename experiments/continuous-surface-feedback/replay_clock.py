"""按记录端时钟或给定的 IMU 周期释放消息，保持消息顺序。落后时累积等待，不跳帧。"""

import time
import numpy as np
from inertial_support import IMU_PERIOD_NS

from embodied_navigation.common.runtime_io import sha256_file


class ReplayClock:
    """在不改变事件顺序的前提下控制传感器回放节拍。"""
    def __init__(self, rate):
        self.rate = rate
        self.start = None

    def release(self, instant):
        """等待指定事件的计划释放时刻并返回该时刻。"""
        now = time.perf_counter_ns()
        if self.start is None:
            self.origin, self.start = instant, now
        due = self.start+int((instant-self.origin)/self.rate) if self.rate else now
        if due > now:
            time.sleep((due-now)/1.e9)
        return due


class ArrivalTrace:
    """逐消息保存计划时刻、实际发送与双方已确认处理完成的时刻。"""

    def __init__(self, scheme):
        self.scheme = scheme
        self.clock = ReplayClock(1.)
        self.elapsed = 0
        self.rows = []

    def send(self, received, inertial):
        """按记录或惯性节拍标记当前消息的计划和实际发送时刻。"""
        if inertial:
            self.elapsed += IMU_PERIOD_NS
        instant = self.elapsed if self.scheme == "imu" else received
        self.due = self.clock.release(instant)
        self.begin = time.perf_counter_ns()

    def confirm(self):
        """记录当前事件的确认时间并结束本次计时。"""
        self.rows.append((self.due, self.begin, time.perf_counter_ns()))

    def summarize(self, path, triggers):
        """写出逐事件时序及其摘要，报告启动和传输时延。"""
        ns = np.asarray(self.rows, dtype=np.int64)-self.clock.start
        np.savez_compressed(path, events=ns)
        return dict(file=sha256_file(path), scheme=self.scheme, **timings(ns, triggers))


def timings(ns, triggers):
    """统计发送间隔、排队滞后及触发事件的响应时间。"""
    ids = np.asarray(triggers, dtype=np.int64)-1
    due, begin, done = ns[ids].T
    elapsed = (done-due)/1.e6

    def summary(values):
        return np.percentile(values, [50, 95, 99, 100]).tolist()

    return dict(events=len(ns), outputs=len(ids), span_s=ns[-1, 0]/1.e9,
                startup_ms=float(ns[0, -1]/1.e6), interval_ms=summary(np.diff(due)/1.e6) if len(due)>1 else [],
                wait_ms=summary((begin-due)/1.e6), work_ms=summary((done-begin)/1.e6),
                latency_ms=summary(elapsed), over_period=int((elapsed > 100.).sum()),
                unfinished_next=int((done[:-1] > due[1:]).sum()), last_ms=float(elapsed[-1]))
