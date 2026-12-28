"""私卷动作终态和局部观测增量的独立验收。"""

from pathlib import Path
import json
from tempfile import TemporaryDirectory
from unittest import TestCase

from embodied_navigation.simulation.street.living.progress import execution_record, measured_area
from embodied_navigation.simulation.street.rtx_audit import LIO_CLOUD, LIO_ODOMETRY


class PatrolProgressTests(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name).resolve()

    def write(self, name, data):
        p = self.root / name
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(data))

    def chart(self, subdir, stamp, counts, *, size=.1, gt=False, offset=0):
        pair = dict(stage="LIO", cloud_stamp_ns=stamp, pose_stamp_ns=stamp+offset, reference_stamp_ns=stamp,
                    map_frame="dynanav_lio_map")
        levels = {}
        for i, count in enumerate(counts):
            grid = dict(counts=dict(total=count, free=count-1, occupied=1), sha256="hash", resolution_m=size,
                        manifest=str(self.root / "native/operator_grid" / f"{i}.json"))
            levels[str(i)] = dict(actionable=False, reasons=["ambiguous_level"], grid_export=grid)
        self.write(subdir, dict(ground_truth_used=gt, pose_source="lio_estimate",
                                cloud_topic=LIO_CLOUD, odometry_topic=LIO_ODOMETRY,
                                last_frame=dict(pair_contract=pair, accepted=False, reasons=["ambiguous_level"]),
                                levels=levels, accepted_frames=37, rejected_frames=3, event="operator_map_partial"))

    def test_partial_overlapping_charts_do_not_add_up_to_physical_floor(self):
        self.chart("measured/first/map.json", 50, [100, 50])
        self.chart("measured/other/map.json", 55, [9999], gt=True)
        self.chart("measured/stale/map.json", 60, [9999], offset=1)
        self.chart("native/capture/operator_map/latest.json", 350, [200, 120])
        summary = measured_area(self.root)
        self.assertEqual(summary["excluded"], 2)
        self.assertAlmostEqual(summary["new_projected_lower_bound_m2"], .5)
        self.assertEqual(summary["last"]["last_reasons"], ["ambiguous_level"])
        self.assertFalse(summary["last"]["last_accepted"])
        self.assertEqual(summary["last"]["rejected_frames"], 3)

    def test_missing_or_unmatched_snapshot_cannot_prove_growth(self):
        self.chart("measured/single/map.json", 5, [40])
        self.assertIsNone(measured_area(self.root)["new_projected_lower_bound_m2"])
        self.chart("measured/resized/map.json", 100, [500], size=.05)
        self.assertIsNone(measured_area(self.root)["new_projected_lower_bound_m2"])

    def test_terminal_cancellation_is_distinct_from_reaching_or_failure(self):
        self.write("private/motion.json", dict(accepted=[1, 2, 3, 4], reached=[2], failed={"1": "blocked"},
                                                physics={}, estimated_xy_displacement_m=2.1, stop_ack=True))
        self.write("native/capture/interactive/receipts.jsonl",
                   dict(event="action_cancelled", seq=4, reason="operator_stop", action="goto"))
        audit = execution_record(self.root, dict(speed_ceiling_mps=.8, parking_confirmed=True))
        self.assertEqual(audit["cancelled"], {4: "operator_stop"})
        self.assertEqual(audit["unresolved"], [3])
        self.assertEqual(audit["reached_fraction"], .25)
        self.assertTrue(audit["stop_ack"])
