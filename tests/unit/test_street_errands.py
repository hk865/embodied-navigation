"""配送回执、室内外任务及负例契约。业务回放不代表物理交付。"""

from copy import deepcopy
from pathlib import Path
import unittest

from embodied_navigation.common.runtime_io import load_json
from embodied_navigation.simulation.street.errands import Custody, evaluate, timeline, validate_route


CONFIG = Path(__file__).resolve().parents[2] / "configs/simulation/street"


class ErrandTests(unittest.TestCase):
    def setUp(self):
        self.cases = load_json(CONFIG / "errands.json")["cases"]
        self.rooms = load_json(CONFIG / "indoor.json")["rooms"]
        self.stops = {s["id"] for s in load_json(CONFIG / "community.json")["stops"]}
        self.name = "pharmacy_counter"
        self.case = self.cases[self.name]
        self.items = list(timeline(self.name, self.case))

    def test_all_receipts_and_mapped_zones(self):
        states = set()
        zones = set()
        for name, case in self.cases.items():
            with self.subTest(name=name):
                validate_route(case, self.stops, self.rooms)
                result = evaluate(name, case, timeline(name, case), self.rooms)
                self.assertEqual(result["state"], case["expected"])
                self.assertEqual(result["delivered"], result["state"] == "delivered")
                states.add(result["state"])
                zones.update(p.split(".")[1] for p in case["route"] if p.startswith("indoor."))
        self.assertEqual(zones, set(self.rooms))
        self.assertEqual(states, {"delivered", "returned", "quarantined", "refused", "awaiting_recipient", "returning"})

    def test_arrival_and_authorization_alone_never_confirm_receipt(self):
        for n in range(len(self.items)):
            result = evaluate(self.name, self.case, self.items[:n], self.rooms)
            self.assertFalse(result["delivered"])
        self.assertEqual(evaluate(self.name, self.case, self.items[:-2], self.rooms)["state"], "awaiting_recipient")
        self.assertEqual(evaluate(self.name, self.case, self.items[:-1], self.rooms)["state"], "verified")

    def test_require_each_piece_of_evidence(self):
        for i in range(len(self.items) - 1):
            with self.subTest(index=i), self.assertRaises(ValueError):
                evaluate(self.name, self.case, self.items[:i] + self.items[i+1:], self.rooms)

    def test_no_cross_order_replay_backdating_or_late_delivery(self):
        for index, change in [
                (1, {"order_ref": "other"}), (2, {"signal": "kitchen.released"}),
                (4, {"evidence_ref": self.items[0]["evidence_ref"]}), (6, {"checkpoint": "street.hotel"}),
                (7, {"sim_time_s": 2}), (7, {"sim_time_s": float("nan")}), (8, {"signal": "locker.closed"}),
                (8, {"sim_time_s": self.case["budget_s"]}), (5, {"signal": "timer.expired"})]:
            items = deepcopy(self.items)
            items[index].update(change)
            with self.subTest(change=change), self.assertRaises(ValueError):
                evaluate(self.name, self.case, items, self.rooms)
        with self.assertRaises(ValueError):
            evaluate(self.name, self.case, self.items + [dict(self.items[-1], evidence_ref="extra")], self.rooms)

    def test_unsafe_handoff_and_unmapped_room(self):
        for change in (dict(handoff="reception"), dict(handoff="locker"), dict(route=["street.not_a_stop"]),
                       dict(route=["indoor.flat.not_a_point"]), dict(route=["indoor.invalid.kitchen"])):
            with self.assertRaises(ValueError):
                validate_route({**self.case, **change}, self.stops, self.rooms)

    def test_no_teleport_and_no_arrival_during_blockage(self):
        name = "stairs_disconnected"
        case = self.cases[name]
        items = list(timeline(name, case))
        shortcut = dict(items[-2], checkpoint=case["route"][-1])
        with self.assertRaisesRegex(ValueError, "不连通"):
            evaluate(name, case, items[:6] + [shortcut], self.rooms)
        with self.assertRaisesRegex(ValueError, "阻塞"):
            evaluate(name, case, items[:8] + items[9:], self.rooms)

    def test_seal_breach_invalidates_even_a_verified_recipient(self):
        chain = Custody(self.name, self.case, self.rooms)
        for item in self.items[:-1]:
            chain.apply(item)
        broken = dict(self.items[-1], signal="seal.broken", evidence_ref="seal")
        self.assertEqual(chain.apply(broken), "isolated")
        for signal in ("recipient.received", "kitchen.secured", "order.cancelled"):
            with self.assertRaises(ValueError):
                chain.apply(dict(self.items[-1], signal=signal))
        self.assertEqual(chain.apply(dict(self.items[-1], signal="pharmacist.secured")), "quarantined")
