"""编译并检查可撤销点面信息、双端预积分因子和七帧增量消元。"""

from pathlib import Path
import subprocess
import tempfile
import unittest

from embodied_navigation.project import project_root


class LagChecks(unittest.TestCase):
    def run_component(self, name):
        core = project_root() / "src/embodied_navigation/localization_mapping/unified_map_core"
        flags = subprocess.check_output(["pkg-config", "--cflags", "eigen3"], text=True).split()
        with tempfile.TemporaryDirectory() as folder:
            output = Path(folder) / name
            source = Path(__file__).with_name(f"test_{name}.cpp")
            subprocess.run(["c++", "-std=c++17", "-O1", *flags, "-I", core / "include",
                            "-I", core.parent / "live_frontend/live_frontend_core/include",
                            source, core / "src" / f"{name}.cpp", "-o", output], check=True)
            subprocess.run([output], check=True)

    def test_inertial_interval(self):
        self.run_component("inertial_interval")

    def test_retractable_lag(self):
        self.run_component("retractable_lag")
