"""采集与当前观测帧对齐的各深度相机世界坐标外参。"""

from __future__ import annotations

from typing import Any


def capture_sensor_poses(sim: Any) -> dict:
    def read(raw_sim: Any) -> dict:
        state = raw_sim.agents[0].get_state()
        poses = {}
        for name, camera in state.sensor_states.items():
            if name.startswith("depth"):
                q = camera.rotation
                poses[name] = (tuple(map(float, camera.position)),
                               (float(q.w), float(q.x), float(q.y), float(q.z)))
        return poses

    return sim.run_atomic(read) if hasattr(sim, "run_atomic") else read(sim)
