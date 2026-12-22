"""编译实际补丁链，验证两路候选、动态实例及配准点号之间的对应关系。"""

from pathlib import Path
import subprocess
import tempfile
import unittest

from embodied_navigation.localization_mapping.fast_livo2_source import stage_fast_livo2_source

ROOT = Path(__file__).resolve().parents[2]


class NativeCandidateFlowTest(unittest.TestCase):
    def test_candidates_before_association_and_indices_after_filtering(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            source = stage_fast_livo2_source(ROOT / "third_party/fast_livo2", root / "stage")
            backend = source / "fast_livo2_core/include/fast_livo2_core/backend"
            cpp = ROOT / "src/embodied_navigation/localization_mapping/midterm_map/_cpp"
            for name in ("shadow_tracker_core.hpp", "spherical_occupancy_core.hpp"):
                self.assertEqual((backend / name).read_bytes(), (cpp / name).read_bytes(), name)
            driver = root / "candidates.cpp"
            binary = root / "candidates"
            driver.write_text(DRIVER, encoding="utf-8")
            compiled = subprocess.run(
                ["g++", "-std=c++17", "-I", str(backend), str(driver), "-o", str(binary)],
                capture_output=True, text=True,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            ran = subprocess.run([str(binary)], cwd=root, capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stderr)


DRIVER = r"""
#include "shadow_tracker_core.hpp"
#include <cassert>

using namespace midterm_occ;
using namespace midterm_shadow;

int main() {
    const double R[] = {1,0,0,0,1,0,0,0,1}, origin[] = {0,0,0};
    Config cfg;
    cfg.enable_shadow_candidates = true;
    cfg.profile = make_profile_os1_32();
    SphericalOccupancyCore core(cfg);
    ShadowMidtermTrackerCore tracker;
    CandidateFrame frame;

    // 运动平面只占输入奇数行。候选实例先于确认实例出现。
    for (int k = 0; k < 6; ++k) {
        frame.clear();
        frame.begin(k, k * 100000000LL, 50, k * 100000000ULL + 1);
        assert(frame.image_stamp_ns == k * 100000000ULL + 1);
        ShadowClusterCandidateC candidate;
        candidate.center[0] = 5.0 + 0.3*k;
        candidate.void_ratio = 0.2;
        for (int y = -2; y <= 2; ++y) {
            for (int z = -2; z <= 2; ++z) {
                candidate.point_indices.push_back(2*candidate.point_count++ + 1);
                candidate.icp_pts.insert(candidate.icp_pts.end(), {candidate.center[0], y*0.05, z*0.05});
            }
        }
        frame.candidates.push_back(candidate);
        tracker.update(frame.candidates, frame.stamp_ns, origin, frame.dynamic_mask.data(), 50,
                       frame.point_track_ids.data(), frame.candidate_track_ids.data());
        frame.index_lio_points(false);
        for (unsigned i = 0; i < 50; ++i) {
            const bool confirmed = (i % 2 && k >= 2);
            assert(frame.candidate_track_ids[i] == (i % 2 ? 1 : -1));
            assert(frame.point_track_ids[i] == (confirmed ? 1 : -1));
            assert(frame.dynamic_mask[i] == confirmed);
            assert(frame.lio_to_input[i] == i);
        }
    }
    frame.index_lio_points(true);
    assert(frame.lio_to_input.size() == 25);
    for (unsigned i = 0; i < 25; ++i)
        assert(frame.lio_to_input[i] == 2*i);
    frame.clear();
    assert(!frame.image_stamp_ns);
    assert(frame.frame_id == -1 && frame.stamp_ns == 0 && frame.candidates.empty());
    assert(frame.dynamic_mask.empty() && frame.points_lidar.empty() && frame.points_odom.empty());
    assert(frame.lio_to_input.empty() && frame.point_track_ids.empty() && frame.candidate_track_ids.empty());

    // 没有历史与种子时仍应剔除支撑面点，不能让地面延长运动轨迹。
    uint8_t support[14];
    frame.begin(6, 600000000LL, 14);
    for (unsigned i = 0; i < 14; ++i) {
        frame.points_lidar[3*i] = 6.8f;
        frame.points_lidar[3*i+1] = 0.01f * i;
        support[i] = i % 2;
    }
    core.process_frame(6, frame.stamp_ns, R, origin, frame.points_lidar.data(), 14,
                       support, nullptr, 0, frame.dynamic_mask.data());
    assert(core.last_shadow_candidates().empty());
    frame.candidates = tracker.collect_candidates(core, frame.stamp_ns);
    assert(frame.candidates.size() == 1 && frame.candidates[0].continuation_only);
    assert(frame.candidates[0].point_indices.size() == 7);
    for (unsigned i = 0; i < 7; ++i)
        assert(frame.candidates[0].point_indices[i] == 2*i);
    core.reset();
    assert(tracker.collect_candidates(core, frame.stamp_ns).empty());

    // 远墙前出现近处弱候选，另有不投向远墙的续跟簇。两路点号应互斥且完整。
    for (int k = 0; k < 3; ++k) {
        const float x = k == 2 ? 5.f : 12.f;
        std::vector<float> xyz;
        for (int z = -6; z <= 6; ++z)
            for (int y = 0; y < 9; ++y)
                xyz.insert(xyz.end(), {x, 0.006f*x*y, 0.021f*x*z});
        if (k == 2)
            for (int i = 0; i < 14; ++i)
                xyz.insert(xyz.end(), {6.8f, -0.5f+0.01f*i, 0.f});
        frame.clear();
        frame.begin(k, k * 300000000LL, xyz.size()/3);
        frame.points_lidar = xyz;
        core.process_frame(k, frame.stamp_ns, R, origin, xyz.data(), xyz.size()/3,
                           nullptr, nullptr, 0, frame.dynamic_mask.data());
    }
    frame.candidates = tracker.collect_candidates(core, frame.stamp_ns);
    assert(frame.candidates.size() == 2);
    const auto &weak = frame.candidates[0];
    const auto &continuation = frame.candidates[1];
    assert(!weak.continuation_only && weak.weak_free_count > 0);
    assert(weak.point_indices.size() == 117 && weak.icp_pts.size() == 96*3);
    assert(continuation.continuation_only && continuation.point_indices.size() == 14);
    for (unsigned i = 0; i < 117; ++i)
        assert(weak.point_indices[i] == i);
    for (unsigned i = 0; i < 14; ++i)
        assert(continuation.point_indices[i] == 117+i);
}
"""
