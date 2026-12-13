"""并发首次发布和快速修订时，同一回执的全局图、局部图和图摘须共用输入。"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Barrier

from embodied_navigation.agent.runtime import ToolCall
from embodied_navigation.agent.tools.observation_views import (
    build_compact_map_digest, render_layout_map, render_map_attachments,
)
from embodied_navigation.localization_mapping.semantic_mapping.layout.models import (
    Floor, MeasuredFace, Room, SnapshotKey, Wall,
)
from embodied_navigation.localization_mapping.semantic_mapping.layout.view import Layout25DView
from tests.unit.agent_tool_contracts_fixtures import AgentToolContractsBase, InMemoryWorld


def version(offset):
    key = SnapshotKey("map", "session", 0, offset, offset * 100, 1, "config")
    floor = Floor("floor", 0.)
    room = Room("R1", "floor", ((-2., -2.), (2., -2.), (2., 2.), (-2., 2.)))
    return Layout25DView(key, "world", (floor,), rooms=(room,))


class ChangingWorld(InMemoryWorld):
    """每次读取现版都推进偏移，并记录实际发布图片的版本。"""

    def __init__(self, root):
        super().__init__(root)
        self.layout_port = self
        self.offset = 0
        self.published = []

    def latest(self):
        self.offset += 1
        return version(self.offset)

    def render_floorplan_if_needed(self, label, *, force=False, layout=None, robot_pose=None):
        self.published.append((layout.snapshot_key.end_offset, robot_pose))
        return render_layout_map(self.frames_dir / "map.png", layout, *robot_pose)


class LayoutMapReceiptTests(AgentToolContractsBase):
    def test_memory_query_and_navigation_hold_their_own_snapshot(self):
        with TemporaryDirectory() as tmp:
            world = ChangingWorld(Path(tmp))
            handlers = self._build_tools(world)["handlers"]
            for name, args in (("query_world", {"query": "bed", "include_floorplan": True,
                                                "include_local_map": True}),
                               ("navigate_to", {"xyz": [1., 0., 0.]})):
                result = handlers[name](ToolCall("q", name, args))
                self.assertTrue(result.images)
                digest = result.payload["map_digest"]
                self.assertEqual(world.published[-1][0], digest["slice"]["end_offset"])
                self.assertEqual(world.published[-1][1][0][2], digest["robot_z_m"])
            self.assertEqual(world.offset, 2)

    def test_old_initial_two_call_contract_is_one_shot_and_thread_local(self):
        with TemporaryDirectory() as tmp:
            world = ChangingWorld(Path(tmp))
            sync = Barrier(2)
            def initial(_):
                image = render_map_attachments(world, "bed", frames_dir=world.frames_dir, seq=1,
                                               include_floorplan=True, prefix="init")[0]
                sync.wait()
                digest = build_compact_map_digest(world, "bed")
                offset = digest["slice"]["end_offset"]
                expected = render_layout_map(world.frames_dir / "map.png", version(offset), (0., 0., 0.), 0.)
                return offset, Path(image.path) == expected
            with ThreadPoolExecutor(max_workers=2) as executor:
                results = list(executor.map(initial, range(2)))
            self.assertEqual(sorted(results), [(1, True), (2, True)])
            self.assertEqual(build_compact_map_digest(world, "bed")["slice"]["end_offset"], 3)

    def test_composite_wall_anchor_uses_total_evidence_and_availability(self):
        layout = version(7)
        base = MeasuredFace("a", (), (), (0., 1., 0.), "kf1", ("one",), first_ns=4)
        later = replace(base, surface_id="b", evidence_refs=("two",), first_ns=9)
        wall = Wall("w", "floor", (-1., 2.), (1., 2.), (0.,1.), 0., 2., face=base,
                    patches=(base,later), evidence_refs=("one","two"))
        anchor = replace(layout, walls=(wall,)).anchor_constellation("R1").anchors[0]
        self.assertEqual(anchor.evidence_refs, ("one","two"))
        self.assertEqual(anchor.valid_from_ns, 9)
        proxy = replace(base,boundary_source="bounds_only")
        self.assertFalse(replace(layout, walls=(replace(wall, patches=(proxy,)),)).anchor_constellation("R1").anchors)
