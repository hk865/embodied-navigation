"""在原生视觉更新结束后交接历史图坐标。新坐标只影响后续点面关联，原生状态保持里程计系。"""

import argparse
from pathlib import Path
import socket
import struct

import cv2
import numpy as np
from rclpy.serialization import deserialize_message

from embodied_navigation.common.runtime_io import load_json
from feedback import ARMS, CausalFeedback
from live_surface import LiveSurface, TYPES
from native_stream import run_trial
from observable_map import FrozenSurface, MapActivation, read_guard
from replay_clock import ArrivalTrace
from replay_feedback import write_trace
from visits import VISITS

PACKET = struct.Struct("<qq12d")
EVENT = struct.Struct("<Q")
TRIALS = {
    "output": ("local", "sweep", "fixed"),
    "fixed": ("map", "sweep", "fixed"),
    "follow": ("map", "sweep", "each"),
    "revisit": ("map", "sweep", "persistent"),
    "limited": ("budget", "sweep", "persistent"),
    "window": ("map", "stitched", "persistent"),
    "local_window": ("local", "stitched", "fixed"),
    "fixed_window": ("map", "stitched", "fixed"),
    "rigid_window": ("map", "fixed_map", "fixed"),
    "budget_fixed": ("budget", "sweep", "fixed"),
}


class Coordinator:
    """管理原生更新结束后向历史图坐标系交接的时序。"""
    def __init__(self, live, visit, key, revision, pace):
        self.pacing = ArrivalTrace(pace) if pace else None
        self.live = live
        self.visit = visit
        self.key = key
        self.revision = revision
        self.activation = MapActivation(TRIALS[key][-1])
        self.server, self.client = socket.socketpair(type=socket.SOCK_SEQPACKET)
        self.rows, self.states, self.views, self.raw = [], [], [], []

    def advance(self, topic, data):
        """交付一条已接收事件，并在视觉更新边界处理换系。"""
        self.live.push(topic, deserialize_message(data, TYPES[topic]))
        while True:
            block = self.server.recv(PACKET.size+1)
            if len(block) == EVENT.size:
                if EVENT.unpack(block)[0] != self.live.event:
                    raise ValueError("原生回放游标与中端收到的最后事件不符")
                return
            if len(block) != PACKET.size:
                raise ValueError("原生状态包截断，检查该臂控制台")
            stamp, _, *pose = PACKET.unpack(block)
            native = np.eye(4)
            native[:3] = np.reshape(pose, (3, 4), order="F")
            world, camera, row = self.live.estimate_at(stamp, native)
            correction = self.live.estimator.correction
            commit = self.activation.approved(native, correction, row["applied"])
            if commit:
                self.activation.active = correction.copy()
            self.server.sendall(PACKET.pack(stamp, commit, *self.activation.active[:3].ravel(order="F")))
            self.rows.append(dict(**row, revision_sent=commit))
            self.states.append(world)
            self.views.append(camera)
            self.raw.append(native)

    def finish(self, out, table):
        """封存交接轨迹与原生输出的对照记录。"""
        np.testing.assert_array_equal([r["stamp"] for r in self.rows], table[:, 0])
        np.testing.assert_array_equal([r["trigger"] for r in self.rows], table[:, 1])
        np.testing.assert_array_equal(np.stack(self.raw)[:, :3, 3], table[:, 9:12])
        summary = dict(visit=self.visit, revision=self.revision, arm=self.key, transport="native",
                       strategy=TRIALS[self.key], changes=sum(r["revision_sent"] for r in self.rows))
        if self.pacing is not None:
            summary["pacing"] = self.pacing.summarize(out/"arrival.npz", table[:, 1])
        write_trace(out/"world", self.visit, self.rows, self.states, self.views, summary)
        return load_json(out/"world"/(self.visit+".json"))


def replay(source, run, guard, build, visit, key, out, domain, limit, pace, coordinator=Coordinator):
    """按指定节奏回放三路实测消息并同步原生交接事件。"""
    cv2.setNumThreads(1)
    name = "ABC" if visit == "D" else "A"
    prior = run/"frozen"/(name+".txt")
    surface = FrozenSurface(source, run, name)
    if load_json(prior.with_suffix(".json"))["layers"]["revision"] != surface.revision:
        raise ValueError("前端切平面与中端连续面版本不一致")
    native, method, _ = TRIALS[key]
    system = CausalFeedback(surface, read_guard(guard), ARMS[method])
    mount = load_json(source/VISITS[visit]/"sensors"/"mount.json")
    live = LiveSurface(system, mount, 2304)
    handoff = coordinator(live, visit, key, surface.revision, pace)
    with handoff.server, handoff.client:
        run_trial(source, build, prior, visit, native, out, domain, limit, handoff)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for k in ("source", "run", "guard", "build"):
        cli.add_argument(k, type=Path)
    cli.add_argument("visit", choices="BCD")
    cli.add_argument("key", choices=TRIALS)
    cli.add_argument("out", type=Path)
    cli.add_argument("--domain", type=int, required=True)
    cli.add_argument("--pace", choices=("imu", "recorded"))
    cli.add_argument("--limit", type=int, default=0)
    replay(**vars(cli.parse_args()))
