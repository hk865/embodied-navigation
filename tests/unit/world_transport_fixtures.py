"""只用内存的世界、视觉和空间记忆端口替身。"""

from collections import Counter

from agent_tool_contracts_fixtures import InMemoryWorld
from embodied_navigation.agent.tools.observation_views import measure_detection_foreground_surface


class InMemoryFake(InMemoryWorld):
    def __init__(self, output_dir=None):
        super().__init__(output_dir)
        self.vision_client = self
        self.vision_has_embed = True
        self.calls = Counter()
        self.goals = []
        self.closed = False

    def run_contrastive_vision(self, prompts, *, active_target, mode):
        rgb = self.read_observation()["color_sensor"]
        return self.segment_text(rgb, prompts), None

    def submit_goto(self, goal_xyz):
        self.goals.append(tuple(goal_xyz))
        return {"status": "completed", "goal_xyz_m": list(goal_xyz)}

    def close(self):
        self.closed = True

    def health(self):
        return {"ok": True, "backend": "sam3", "embed_model": "fake"}

    def segment_text(self, rgb, prompts, **options):
        self.calls["segment_text"] += 1
        return []

    def embed_image(self, rgb):
        self.calls["embed_image"] += 1
        return (1.0, 0.0)

    def embed_text(self, text):
        self.calls["embed_text"] += 1
        return (1.0, 0.0)

    def measure_surface(self, depth_m, detection, **camera):
        self.calls["measure_surface"] += 1
        return measure_detection_foreground_surface(depth_m, detection, **camera)
