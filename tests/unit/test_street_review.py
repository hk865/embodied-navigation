"""核查复查页的精确时戳和跨场次隔离，不启动浏览器或原生仿真。"""

from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np

from embodied_navigation.common.runtime_io import sha256_file
from embodied_navigation.simulation.street.livo_review import verified_output
from embodied_navigation.visualization.street_review import _actor, _find, _timeline, visual_updates


class StreetReviewTests(unittest.TestCase):
    def test_visual_update_evidence_requires_every_stamp(self):
        states = [dict(image_stamp_ns=i, visual_update_applied=bool(i % 2)) for i in range(3)]
        rows = [[0], [1], [2]]
        self.assertEqual(visual_updates(rows, states, 1), [False, True, False])
        for incomplete in (states[:2], states[1:], states + states, states[::-1]):
            with self.assertRaises(ValueError):
                visual_updates(rows, incomplete, 1)
        with self.assertRaises(ValueError):
            visual_updates(rows, states, 2)

    def test_estimate_and_picture_bags_are_independent(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            dest = root / "estimates"
            dest.mkdir()
            test_file = dest / "pose.mcap"
            test_file.write_bytes(b"pose")
            pair = dict(files={"estimates/pose.mcap": sha256_file(test_file), "view-input/img.mcap": "other"})
            self.assertEqual(verified_output(root, "estimates", pair), dest)
            with self.assertRaises(ValueError):
                verified_output(root, "view-input", pair)
            (dest / "extra.mcap").touch()
            with self.assertRaises(ValueError):
                verified_output(root, "estimates", pair)

    def test_exact_ticks_survive_text_trajectory_rounding(self):
        with TemporaryDirectory() as temp:
            root = Path(temp)
            data = root / "replay"
            data.mkdir()
            truth = data / "truth.tum"
            truth.write_text("4.100000 1 2 3 0 0 0 1\n4.200000 2 4 0 0 0 0 1\n")
            ticks = np.array([4099999999, 4200000000])
            for name in ("lio", "post_vio"):
                np.savez(data / (name + ".npz"), stamp_ns=ticks, err_3d_m=[0.02, 0.1],
                         aligned_base=np.stack([np.eye(4)] * 2))
            meta = dict(paired=2, files={"replay/" + p.name: sha256_file(p) for p in data.iterdir()})
            rows = _timeline(root, meta)
            self.assertEqual(rows[0], [4099999999, 1, 2, 0, 0, 20, 20])
            self.assertEqual(rows[1][6], 100)
            truth.write_text(truth.read_text().replace("4.100000", "4.101000"))
            with self.assertRaisesRegex(ValueError, "收据"):
                _timeline(root, meta)
            meta["files"]["replay/truth.tum"] = sha256_file(truth)
            with self.assertRaisesRegex(ValueError, "轨迹"):
                _timeline(root, meta)

    def test_same_branch_and_seed_are_not_episode_identity(self):
        with TemporaryDirectory() as temp:
            root = Path(temp).resolve()
            a = dict(source_commit="test", source_bag="street/sensors", files={"bag": "same"})
            for other in (dict(source_bag="other/sensors"), dict(files={"bag": "new"}), dict(source_commit="other")):
                with self.assertRaisesRegex(ValueError, "同一原始场次"):
                    _actor((root, dict(a, **other)), a, [])
            with self.assertRaisesRegex(ValueError, "运行目录"):
                _find(root, root / "source/private", "replayed")
