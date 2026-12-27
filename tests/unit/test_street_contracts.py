"""检查街道剧本的跨表引用、事件次序、样板边界与评测覆盖。"""

import json
from pathlib import Path
import unittest


STREET = Path(__file__).resolve().parents[2] / "configs" / "simulation" / "street"


class StreetScenarioContracts(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.sample = json.loads((STREET / "corner.json").read_text(encoding="utf-8"))
        cls.target = json.loads((STREET / "district.json").read_text(encoding="utf-8"))
        cls.community = json.loads((STREET / "community.json").read_text(encoding="utf-8"))
        cls.schema = json.loads((STREET / "scenario.schema.json").read_text(encoding="utf-8"))

    def test_unbound_assets_are_planning_only(self):
        self.assertEqual(self.sample["stage"], "sample")
        self.assertEqual(self.target["stage"], "target")
        for asset in self.sample["scene"]["assets"].values():
            self.assertNotEqual(asset["binding"], "unbound")
        self.assertEqual(self.sample["tasks"]["capture"]["events"], ["departure"])
        self.assertEqual(self.sample["events"]["departure"]["kind"], "vehicle_pullout")

    def test_sensor_list_excludes_privileged_inputs(self):
        expected = {"rgb", "depth", "lidar", "imu"}
        sensor_schema = self.schema["$defs"]["scene"]["properties"]["sensors"]
        self.assertEqual(set(sensor_schema["items"]["enum"]), expected)
        for scenario in (self.sample, self.target):
            self.assertCountEqual(scenario["scene"]["sensors"], expected)

    def test_pedestrian_and_traffic_bindings(self):
        for scenario in (self.sample, self.target):
            scene = scenario["scene"]
            assets = scene["assets"]
            if "traffic" in scene:
                self.assertEqual(assets[scene["traffic"]["vehicle"]]["kind"], "vehicle")
            times = [item["at_s"] for item in scene["conditions"]]
            self.assertEqual(times[0], 0)
            self.assertEqual(times, sorted(set(times)))
            for group in scenario["pedestrians"].values():
                self.assertEqual(group["rig"], "skeleton")
                self.assertEqual(group["count"] % group.get("group_size", 1), 0)
                for step in group["route"]:
                    self.assertIn(step["anchor"], assets)
                    if step["action"] == "wait_green":
                        self.assertEqual(assets[step["signal"]]["kind"], "traffic_light")

    def test_event_roles_and_task_order(self):
        valid_targets = {
            "vehicle_stop": {"vehicle"}, "vehicle_pullout": {"vehicle"},
            "glare": {"glass_wall", "mirror_wall"}, "closure": {"barrier"},
            "pickup": {"parcel", "box"}, "tip_over": {"warning_barrel", "box", "parcel"},
            "spill": {"warning_barrel", "box", "parcel"},
        }
        for scenario in (self.sample, self.target):
            groups = scenario["pedestrians"]
            assets = scenario["scene"]["assets"]
            events = scenario["events"]
            for event in events.values():
                kind, target = event["kind"], event["target"]
                if kind == "pedestrian_fall":
                    self.assertEqual(groups[target]["count"], 1)
                else:
                    self.assertIn(assets[target]["kind"], valid_targets[kind])
                if kind == "pickup":
                    self.assertEqual(groups[event["actor"]]["count"], 1)
                    self.assertIn(event["from"], assets)
            used = set()
            for task in scenario["tasks"].values():
                times = [events[key]["at_s"] for key in task["events"]]
                self.assertEqual(times, sorted(times))
                used.update(task["events"])
                if "goal" in task:
                    self.assertIn(task["goal"], assets)
                if task["kind"] == "ocr":
                    self.assertNotIn(assets[task["goal"]]["ocr_text"], task["instruction"])
            self.assertEqual(used, set(events))

    def test_district_task_coverage(self):
        tasks = self.target["tasks"].values()
        self.assertEqual({task["kind"] for task in tasks}, {"crowd", "ocr", "detour", "patrol", "reconstruction"})
        metrics = {metric for task in tasks for metric in task["metrics"]}
        self.assertLessEqual({
            "trajectory", "collision_count", "ttc_distribution_s", "success_rate", "event_latency_s",
            "event_recall", "existence_accuracy", "qa_accuracy", "ocr_exact_match", "psnr_db", "depth_rmse_m",
        }, metrics)

    def test_community_is_a_distinct_variant_of_the_scenario(self):
        variant = self.schema["$defs"]["community"]
        self.assertIn({"$ref": "#/$defs/community"}, self.schema["oneOf"])
        self.assertEqual(self.community["stage"], variant["properties"]["stage"]["const"])
        self.assertEqual(set(self.community), set(variant["required"]))
        self.assertEqual(set(self.community), set(variant["properties"]))
        self.assertFalse(variant["additionalProperties"])
        self.assertEqual(variant["properties"]["events"]["type"], "array")
        self.assertEqual([event["id"] for event in self.community["events"]],
                         ["departure", "impact", "absence", "showers"])
        self.assertEqual(self.community["events"][1]["cause"], self.community["events"][0]["id"])
        self.assertEqual(self.community["sidewalk"], variant["properties"]["sidewalk"]["const"])
        path = json.loads((STREET / self.community["sidewalk"]).read_text(encoding="utf-8"))
        self.assertEqual(path[0], path[-1])
        self.assertTrue(all(len(p) == 2 for p in path))
        stops = self.community["stops"]
        self.assertEqual((stops[0]["at"], stops[-1]["at"]), (0, len(path) - 1))
        self.assertEqual(len(set(stop["id"] for stop in stops)), len(stops))

    def test_community_footfall_and_density_have_separate_units(self):
        area = self.community["corridors"]
        self.assertEqual(set(area), {"north", "south"})
        for profile in self.community["profiles"].values():
            self.assertEqual(len(set(profile) & {"peak_per_m2", "both_sides_per_hour"}), 1)
            self.assertLessEqual(sum(profile[k] for k in area), profile["people"])

    def test_inconsistent_community_is_rejected_before_start(self):
        from copy import deepcopy
        from tempfile import TemporaryDirectory
        from embodied_navigation.simulation.street.patrol import compile_patrol

        for path, value in [(("stage",), "sample"), (("events", 1, "cause"), "showers"),
                            (("bounds_m", 0), -99), (("profiles", "sg_office", "north"), 200),
                            (("events", 3, "duration_s"), 1000), (("corridors", "south", 3), 200),
                            (("stops", 2, "id"), "square"), (("sidewalk",), "../other.json")]:
            with self.subTest(path=path), TemporaryDirectory() as root:
                cfg = deepcopy(self.community)
                part = cfg
                for key in path[:-1]:
                    part = part[key]
                part[path[-1]] = value
                (Path(root) / "community.json").write_text(json.dumps(cfg), encoding="utf-8")
                (Path(root) / "sidewalk.json").write_bytes((STREET / "sidewalk.json").read_bytes())
                with self.assertRaises(ValueError):
                    compile_patrol(Path(root), "sg_office", None)
