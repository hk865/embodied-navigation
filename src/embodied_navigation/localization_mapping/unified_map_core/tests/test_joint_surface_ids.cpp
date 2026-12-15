// 从观测流写入、读回、建图、配对到七帧滑窗撤销，验证每个环节都保留原始编号。
#include "embodied_navigation/unified_map_core/joint_surface_benchmark.hpp"
#include "test_joint_surface_estimation_support.hpp"
#include "test_surface_observation_test_support.hpp"

#include <filesystem>
#include <fstream>
#include <iostream>

using namespace embodied_navigation::unified_map;
using namespace joint_surface_test;

namespace {
void test_stream_surface_ids() {
    BenchmarkPaths paths;
    paths.stream_path = umc_test::temp_path("joint_ids", "observations.umcobs");
    paths.ref_tum_path = umc_test::temp_path("joint_ids", "reference.tum");
    // 同一体素的两层平面仅槽位不同，投影到同一图块。第八帧开始第一层被判动态。
    const uint64_t first = encode_surface_id_from_point(V3(0.2, 2.125, 0.2), 0.5, 1);
    const uint64_t second = encode_surface_id_from_point(V3(0.2, 2.25, 0.2), 0.5, 2);
    const GrayImageView image = smooth_image(64, 64, 3.0, 0.7);
    const JointFrameCamera camera = side_camera(&image, 64.0, 32.0, 32.0);
    {
        std::ofstream reference(paths.ref_tum_path);
        ObservationStreamWriter writer(paths.stream_path);
        for (int k = 0; k < 9; ++k) {
            reference << "1." << k << " 0 0 0 0 0 0 1\n";
            ObservationFrameRecord frame;
            frame.scan_seq = frame.keyframe_id = k + 1;
            frame.stamp_ns = 1000000000LL + k * 100000000LL;
            frame.has_camera = true;
            frame.heldout_gray_image = image;
            frame.T_C_W.linear() = camera.R_CI;
            frame.fx = frame.fy = camera.fx;
            frame.cx = frame.cy = camera.cx;
            for (int x = 1; x <= 4; ++x) {
                for (int z = 1; z <= 4; ++z) {
                    const V3 a(0.1 * x, 2.125, 0.1 * z), b(0.1 * x, 2.25, 0.1 * z);
                    frame.lidar_points.push_back({first, a, a, k < 7});
                    frame.lidar_points.push_back({second, b, b, true});
                }
            }
            // 同一视觉点切换到第二层后，必须先采新参考块，不能复用第一层的历史图块。
            const auto obs = make_patch(image, camera, {}, k < 7 ? 2.125 : 2.25,
                                        38.0, 26.0, k < 7 ? first : second, 4.0);
            VisualPatchObservation patch;
            patch.surface_id = obs.surface_id;
            patch.visual_point_id = obs.visual_point_id;
            patch.keyframe_id = frame.keyframe_id;
            patch.stamp_ns = frame.stamp_ns;
            patch.point_W = obs.center_W;
            patch.normal_W = V3::UnitY();
            patch.uv_px = obs.observed_uv;
            patch.grad_uv = obs.observed_grad_uv;
            patch.fx = patch.fy = frame.fx;
            patch.cx = patch.cy = frame.cx;
            patch.T_C_W = frame.T_C_W;
            patch.ref_patch.assign(obs.reference_intensity.begin(), obs.reference_intensity.end());
            frame.visual_patches.push_back(patch);
            if (k == 0) {
                // 同一面另一个仅高位不同的视觉点，不能与已有点共用路标。
                patch.visual_point_id |= 1ULL << 63;
                frame.visual_patches.push_back(patch);
            }
            writer.write_frame(frame);
        }
        writer.finish();
    }
    BenchmarkConfig config;
    config.write_trajectories = false;
    const auto report = run_joint_surface_benchmarks(paths, config);
    std::filesystem::remove(paths.stream_path);
    std::filesystem::remove(paths.ref_tum_path);
    require(report.dynamic_stream.map_planes == 2, "同体素的两个槽位必须分别拟合平面");
    require(report.dynamic_stream.visual_landmarks == 3, "表面编号和视觉点编号都须保留高位");
    for (const auto *lag : {&report.dynamic_stream.lag, &report.ablation.lag}) {
        require(lag->selected_lidar_total == (7 + 9) * 16, "动态图层不得压制另一槽位的静态因子");
        require(lag->selected_visual_total == 6 + 1, "重绑定后第一帧仅用于建立新路标");
        require(lag->retraction_events == 1 && lag->retracted_lidar_factors == 7 * 16 &&
                    lag->retracted_visual_factors == 6,
                "滑出前应仅撤销动态槽位的全部历史激光和视觉因子");
    }
}
} // 匿名命名空间

int main() {
    try {
        test_stream_surface_ids();
    } catch (const std::exception &error) {
        std::cerr << "test_joint_surface_ids: " << error.what() << '\n';
        return 1;
    }
    return 0;
}
