"""编译并运行统一静态表面反馈与同面视觉配额测试。"""

from pathlib import Path
import subprocess
import tempfile
import unittest

from embodied_navigation.project import project_root


class StaticFeedbackTests(unittest.TestCase):
    def test_feedback_and_surface_budget(self):
        core = project_root() / "src/embodied_navigation/localization_mapping/unified_map_core"
        flags = subprocess.check_output(["pkg-config", "--cflags", "eigen3"], text=True).split()
        with tempfile.TemporaryDirectory() as build:
            path = Path(build) / "check_feedback"
            subprocess.run(["c++", "-std=c++17", "-O1", *flags, "-I", core / "include",
                            Path(__file__).with_suffix(".cpp"), core / "src/selection_and_zupt.cpp",
                            "-o", path], check=True)
            subprocess.run([path], check=True)
