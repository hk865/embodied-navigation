"""在一次原生 SCAN 查询对象的生命周期内验收共享内存热更新和文件回退。"""

from pathlib import Path
import struct
import subprocess
import tempfile
import unittest

import numpy as np

from embodied_navigation.localization_mapping.verified_map.live_shm import LivePlannerShm
from embodied_navigation.planning.scan_source import stage_scan_source
from embodied_navigation.project import project_root


class ScanLiveFusionTests(unittest.TestCase):
    def test_staged_reader_reloads_without_restart_and_respects_reprojection(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            staged = stage_scan_source(project_root() / "third_party/scan", root / "build")
            self.assertEqual((root / "build/patches.log").read_text(), "")
            query = root / "query"
            flags = subprocess.check_output(["pkg-config", "--cflags", "eigen3"], text=True).split()
            subprocess.run(["c++", "-std=c++17", "-I", str(staged / "plan_env/include"),
                            *flags, str(Path(__file__).with_suffix(".cpp")), "-o", str(query)], check=True)

            path = root / "live_planner_local.shm"
            block = root / "scan_planner_voxels.bin"
            block.write_bytes(struct.pack("<4s64s4d3Ibb", b"PLVX", b"f" * 64,
                                          0., 0., 0., 1., 1, 1, 1, 0, 1))
            token = "0123456789abcdef" * 4
            shm = LivePlannerShm(path, max_cells=2048, max_tracks=2)
            self.addCleanup(shm.close)
            raw = np.zeros((20, 8, 8), dtype=np.int8)
            inflated = raw.copy()
            raw[0, 0, 0], inflated[0, 0, 0] = -1, 1
            shm.write_slot(
                pose_revision=7, as_of_ns=2_000_000_000, origin_xyz=(-2., 1., -1.), voxel_m=.25,
                raw=raw, inflated=inflated, esdf=np.indices(raw.shape, dtype=np.float32)[0] * .25,
                map_token=token,
                tracks=[dict(pos_xyz=(-1., 1.75, .125), half_axes=(.1, .1, .1),
                             forecast_xyz=[(x, 1.75, .125) for x in (0., 1., 1.5, 2., 2.5)],
                             valid_until_ns=5_000_000_000)],
            )
            subprocess.run([str(query), str(path), str(block), token], check=True)
            self.assertEqual(shm.read_latest()["generation"], 3)
