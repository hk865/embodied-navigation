"""使用采集环境的 Draft 2020-12 校验器测试真实剧本与反例。"""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from jsonschema import Draft202012Validator, ValidationError

from embodied_navigation.common.runtime_io import load_json
from embodied_navigation.simulation.street.launch import validate_scenario


CONFIG = Path(__file__).resolve().parents[2] / "configs" / "simulation" / "street"


class ScenarioSchemaTests(unittest.TestCase):
    def test_bag_side_only_belongs_to_benches(self):
        schema = load_json(CONFIG / "scenario.schema.json")
        validator = Draft202012Validator({"$defs": schema["$defs"], "$ref": "#/$defs/district_layout"})
        for layout in ("boulevard", "ward"):
            validator.validate(load_json(CONFIG / (layout + ".json")))
        for point, side in (("market", "left"), ("near_bench", "front")):
            layout = load_json(CONFIG / "boulevard.json")
            layout["points"][point]["bag_side"] = side
            with self.subTest(point=point), self.assertRaises(ValidationError):
                validator.validate(layout)

    def test_real_cases(self):
        schema = load_json(CONFIG / "scenario.schema.json")
        Draft202012Validator.check_schema(schema)
        for name in ("community", "corner", "district", "errands", "storefront"):
            with self.subTest(name=name):
                validate_scenario(CONFIG, load_json(CONFIG / (name + ".json")))

    def test_invalid_community_and_mixed_contracts(self):
        cfg = load_json(CONFIG / "community.json")
        for path, value in [
            (("stops", 0, "look", 1), [0, 0]), (("stops", 1, "look", 0), [0, 91, 1]),
            (("profiles", "sg_office", "both_sides_per_hour"), 50),
            (("corridors", "north"), [0, 0, 1]), (("profiles", "sg_office", "south"), -2),
            (("events", 1, "after_s"), 0), (("events", 0, "duration_s"), 1),
            (("events", 3, "kind"), "impact"), (("events",), {}), (("stage",), "target"),
            (("sidewalk",), "../sidewalk.json"), (("tasks",), {}), (("seed",), False),
        ]:
            case = deepcopy(cfg)
            node = case
            for part in path[:-1]:
                node = node[part]
            node[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValidationError):
                validate_scenario(CONFIG, case)
        for name in ("sidewalk", "stops", "profiles", "events", "corridors"):
            with self.subTest(missing=name), self.assertRaises(ValidationError):
                validate_scenario(CONFIG, {k: v for k, v in cfg.items() if k != name})

    def test_forbid_empty_or_three_dimensional_polyline(self):
        with TemporaryDirectory() as root:
            folder = Path(root)
            schema = "scenario.schema.json"
            (folder / schema).write_bytes((CONFIG / schema).read_bytes())
            for raw in ("[]", "[[0,0],[1,0,0],[1,2],[0,0]]"):
                (folder / "sidewalk.json").write_text(raw, encoding="utf-8")
                with self.assertRaises(ValidationError):
                    validate_scenario(folder, load_json(CONFIG / "community.json"))

    def test_unbound_sample_remains_invalid(self):
        case = load_json(CONFIG / "district.json")
        case["stage"] = "sample"
        with self.assertRaises(ValidationError):
            validate_scenario(CONFIG, case)

    def test_private_event_shape_vocabulary_and_visibility(self):
        from embodied_navigation.simulation.street.curation import validate_event

        schema = load_json(CONFIG / "curation.schema.json")
        Draft202012Validator.check_schema(schema)
        validator = Draft202012Validator(schema)
        row = dict(event_id="absence", kind="remove_out_of_view", frame_index=8, source_stamp_ns=3000,
                   anchor="last_object_origin", floor_id=0, room_id="outdoor", xyz_m=[0, 1, -2],
                   movability="unknown", optical_trust="solid", ghost_kind=None, severity="warning",
                   sim_time_s=0.8, physical_effect_s=0.8, first_visible_s=None, first_reported_s=None,
                   visibility="unverified", evidence_ref="private/event", visible_evidence_ref=None)
        validate_event(row, validator)
        for problem in [dict(xyz_m=[0, 1]), dict(xyz_m=[0, True, 1]), dict(xyz_m=[0, float("inf"), 1]),
                        dict(xyz_m=[0, 1, 2, 3]), dict(movability="box"), dict(optical_trust="glass"),
                        dict(ghost_kind="missing"), dict(physical_effect_s=0), dict(first_visible_s=3),
                        dict(visibility="clearing_rays", visible_evidence_ref="bag", first_visible_s=0.2)]:
            with self.subTest(problem=problem), self.assertRaises((ValidationError, ValueError)):
                validate_event({**row, **problem}, validator)

    def test_scheduled_and_observed_errands_do_not_substitute_missing_receipts(self):
        import json
        from embodied_navigation.simulation.street.errands import review_errands

        plans = load_json(CONFIG / "errands.json")
        result = review_errands(CONFIG)
        self.assertFalse(result["physical_execution"])
        self.assertEqual(len(result["cases"]), len(plans["cases"]))
        case = plans["cases"]["pharmacy_counter"]
        case["handoff"] = "locker"
        with self.assertRaises(ValidationError):
            validate_scenario(CONFIG, plans)
        with TemporaryDirectory() as root:
            log = Path(root) / "handoff.jsonl"
            first = dict(order_ref="pharmacy_counter", signal="nav.arrived", sim_time_s=5,
                         checkpoint="indoor.hospital.window", evidence_ref="nav/1")
            log.write_text(json.dumps(first))
            seen = review_errands(CONFIG, name="pharmacy_counter", log=log)
            self.assertEqual(seen["mode"], "observed_receipts")
            self.assertEqual(seen["result"]["state"], "awaiting_authorization")
            self.assertFalse(seen["result"]["delivered"])
            log.write_text(json.dumps({**first, "recipient_name": "禁止身份字段"}))
            with self.assertRaises(ValidationError):
                review_errands(CONFIG, name="pharmacy_counter", log=log)
