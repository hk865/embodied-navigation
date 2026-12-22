"""只给事后评分保存深度，独立核验渲染产品和曝光事件，失败不改变 RGB 接纳。"""

from __future__ import annotations

from embodied_navigation.localization_mapping.semantic_mapping.causal_memory import save_depth_16bit_png


class ReferenceDepth:
    """相机完成绑定之后只读一次，同一仿真时刻的深度不传给里程计和规划。"""

    def __init__(self, render, output, limit, result):
        self.output = output
        self.output.mkdir()
        self.remaining = limit
        self.status = result["reference_depth"] = {
            "limit": limit, "written": 0, "failed": 0, "type": "distance_to_image_plane_mm",
        }
        self.read = render.auxiliary_reader("distance_to_image_plane")

    def __call__(self, *, source_s, reference_time, time_evidence, **kwargs):
        if not self.remaining:
            return
        self.remaining -= 1
        stamp = round(source_s * 1e9)
        try:
            depth = self.read(reference_time, time_evidence)
            if depth.shape[:2] != (512, 512):
                raise ValueError(f"unexpected depth size {depth.shape}")
            save_depth_16bit_png(self.output / f"{stamp}.png", depth, compress_level=1)
            self.status["written"] += 1
        except Exception as error:
            self.status["failed"] += 1
            self.status["last_failure"] = {"stamp_ns": stamp, "reason": repr(error)}
