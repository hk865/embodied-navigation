"""编译独立的双向窗口、平面纹理重投影和统一地图回写测试。"""

from pathlib import Path
import subprocess
import tempfile
import unittest

from embodied_navigation.localization_mapping.backend.visibility_replay import window_centers
from embodied_navigation.project import project_root


class TemporalMappingTests(unittest.TestCase):
    """覆盖冷启动、遮挡、时间中断、纹理和表面生命周期。"""

    def test_only_complete_intervals(self):
        run = [100_000_000 * i for i in range(8)]
        self.assertEqual(window_centers(run[:6]), [])
        self.assertEqual(window_centers(run), run[3:5])
        later = [t + 2_000_000_000 for t in run]
        self.assertEqual(window_centers(run + later), run[3:5] + later[3:5])

    def test_compiled_components(self):
        core = project_root() / "src/embodied_navigation/localization_mapping/unified_map_core"
        flags = subprocess.check_output(["pkg-config", "--cflags", "eigen3"], text=True).split()
        compiler = ["c++", "-std=c++17", "-O1", *flags, "-I", str(core / "include")]
        cases = ("temporal_visibility", "temporal_texture", "visibility_commit", "adaptive_surface")
        with tempfile.TemporaryDirectory() as build:
            objects = []
            for name in (*cases, "reversible_voxel_map"):
                obj = Path(build) / f"{name}.o"
                subprocess.run([*compiler, "-c", core / "src" / f"{name}.cpp", "-o", obj], check=True)
                objects.append(obj)
            for case in cases:
                with self.subTest(case=case):
                    exe = Path(build) / case
                    test = Path(__file__).with_name(f"test_{case}.cpp")
                    subprocess.run([*compiler, test, *objects, "-o", exe], check=True)
                    subprocess.run([exe], check=True)
