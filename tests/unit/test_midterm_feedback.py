"""有界窗、重锚滞回、联合平面优化与复见筛选的独立检查。"""

from pathlib import Path
import shlex
import subprocess
import tempfile
import unittest



ROOT = Path(__file__).resolve().parents[2]
NATIVE = ROOT / "src/embodied_navigation/localization_mapping/midterm_map/native"


class WindowTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        scratch = tempfile.TemporaryDirectory()
        cls.addClassCleanup(scratch.cleanup)
        cls.binary = Path(scratch.name) / "window"
        flags = shlex.split(subprocess.check_output(["pkg-config", "--cflags", "eigen3"], text=True))
        subprocess.run(["g++", "-std=c++17", "-O1", *flags, "-I", NATIVE,
                        Path(__file__).with_suffix(".cpp"), NATIVE / "bundle.cpp",
                        NATIVE.parents[1] / "backend/_cpp/slam_backend_accel.cpp",
                        "-o", cls.binary], check=True)

    def check(self, scenario):
        subprocess.run([self.binary, scenario], check=True)

    def test_fifo_and_long_corridor(self):
        self.check("budget")

    def test_covisibility_parallax_and_reactivation(self):
        self.check("parallax")

    def test_gate_requires_consecutive_agreement_and_cooldown(self):
        self.check("gate")

    def test_gate_rejects_weak_and_unsupported_directions(self):
        self.check("weak")

    def test_joint_solve_pins_interior_anchor_and_rejects_low_overlap(self):
        self.check("planes")

    def test_map_requires_distinct_frames_and_transforms_covariance(self):
        self.check("votes")

    def test_repeated_frame_change_remains_rigid(self):
        self.check("rotation")

    def test_projection_requires_full_rank_before_adding_odometry(self):
        """核验绝对下限、条件数、先验强度与回访线性化中心。"""
        self.check("projection")

    def test_publication_is_bounded_and_freezes_weak_frames(self):
        """纯地图不修订，正则修订不重复积分，弱帧不受事后污染。"""
        self.check("publication")
