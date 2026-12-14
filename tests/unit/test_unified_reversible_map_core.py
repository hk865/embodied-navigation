"""编译并运行统一可逆体素与估计内核的 C++17 核心验证（覆盖 7 大高风险场景）。"""

from pathlib import Path
import subprocess
import tempfile
import unittest

from embodied_navigation.project import project_root


class UnifiedReversibleMapCoreTests(unittest.TestCase):
    """核验可逆 10 标量簇、多视角法向精化、6-DoF 视觉选点、防匀速 ZUPT 与 4D 阶段账本。"""

    def test_cpp17_unified_map_core_scenarios(self):
        core_dir = project_root() / "src/embodied_navigation/localization_mapping/unified_map_core"
        eigen_flags = subprocess.check_output(["pkg-config", "--cflags", "eigen3"], text=True).split()
        # 统一地图核心已按职责拆成多个翻译单元，直接纳入 src 下全部实现，
        # 避免后续新增 .cpp 时漏编导致 undefined reference。
        core_sources = sorted((core_dir / "src").glob("*.cpp"))
        with tempfile.TemporaryDirectory() as td:
            exe = Path(td) / "test_unified_reversible_map_core"
            subprocess.run(
                [
                    "c++",
                    "-std=c++17",
                    "-O2",
                    *eigen_flags,
                    "-I",
                    str(core_dir / "include"),
                    *(str(path) for path in core_sources),
                    str(Path(__file__).with_suffix(".cpp")),
                    "-o",
                    str(exe),
                ],
                check=True,
            )
            res = subprocess.run([str(exe)], check=True, capture_output=True, text=True)
            self.assertIn("[PASS] Case 1", res.stdout)
            self.assertIn("[PASS] Case 2", res.stdout)
            self.assertIn("[PASS] Case 3", res.stdout)
            self.assertIn("[PASS] Cases 4-6", res.stdout)
