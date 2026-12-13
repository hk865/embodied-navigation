"""使用 Python 发布 LVFT，调用实际前端 C++ 代码核对同帧约束与动态掩码。"""

from pathlib import Path
import subprocess
import tempfile
import unittest

from embodied_navigation.localization_mapping.verified_map.live_shm import (
    HEALTH_COVARIANCE_VALID,
    LiveFrontendFeaturesShm,
)
from embodied_navigation.project import project_root


class LiveSurfaceFusionTests(unittest.TestCase):
    def test_odom_factors_and_moving_world_boxes(self):
        mapping = project_root() / "src/embodied_navigation/localization_mapping"
        core = mapping / "live_frontend/live_frontend_core"
        eigen = subprocess.check_output(["pkg-config", "--cflags", "eigen3"], text=True).split()
        with tempfile.TemporaryDirectory() as work:
            exe = Path(work) / "lvft_fusion"
            shm = Path(work) / "live_frontend_features.shm"
            subprocess.run([
                "c++", "-std=c++17", "-O2", *eigen, "-I", mapping / "live_map_shm",
                "-I", core / "include/fast_livo2_core/core", core / "src/live_surface_frame.cpp",
                Path(__file__).with_suffix(".cpp"), "-o", exe,
            ], check=True)
            writer = LiveFrontendFeaturesShm(shm)
            try:
                writer.write_slot(
                    pose_revision=7, as_of_ns=1_000_000_000,
                    T_world_odom=((0, -1, 0, 10), (1, 0, 0, 20), (0, 0, 1, 1), (0, 0, 0, 1)),
                    center_xyz=(10, 20, 1), radius_m=10, health_flags=HEALTH_COVARIANCE_VALID,
                    surfaces=[dict(
                        physical_group_id="wall", center_W=(8, 21, 1.5), normal_W=(2, 0, 0),
                        offset_W=-16, static_prior=.8, support_bounds_W=((8, 20, 1), (8, 22, 2)),
                        plane_cov=[0, 0, 0, 0, 0, 0, 0, 0, .002],
                    )],
                    dynamic_boxes=[dict(
                        bounds_min=(7.8, 20.9, 1), bounds_max=(8.2, 21.1, 2),
                        vel_xyz=(0, 1.5, 0), valid_until_ns=1_500_000_000,
                    )],
                )
                subprocess.run([exe, shm], check=True)
            finally:
                writer.close()
