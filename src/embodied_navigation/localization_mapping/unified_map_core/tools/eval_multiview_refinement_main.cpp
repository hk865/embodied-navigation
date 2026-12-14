// 多视角表面优化离线评测工具入口：真实观测流 A/B/C/D 四组因果留出指标与合成基准。
// 命令行：eval_multiview_refinement --stream PATH [--ref-tum PATH] [--mode all|A|B|C|D]
//         [--pose-source both|online|ref] [--warmup N] [--stride N] [--refresh-stride N]
//         [--synthetic] [--synthetic-only]。

#include "eval_multiview_refinement_stream.hpp"
#include "eval_multiview_refinement_synthetic.hpp"

#include <iostream>
#include <optional>
#include <sstream>

int main(int argc, char **argv) {
    using namespace embodied_navigation::unified_map::eval_tool;
    try {
        const Options options = parse_options(argc, argv);
        const std::vector<MultiviewRefinementMode> modes = selected_modes(options.mode);
        std::vector<TumPose> tum;
        if (options.has_ref_tum) tum = load_tum(options.ref_tum_path);
        bool want_online = false, want_ref = false;
        if (!options.synthetic_only) {
            if (options.pose_source == "online") want_online = true;
            else if (options.pose_source == "ref") want_ref = true;
            else { want_online = true; want_ref = options.has_ref_tum; }
        }
        std::string online_json = "null", ref_json = "null";
        std::optional<size_t> expected_frames;
        if (want_online) {
            const Prescan prescan = prescan_reference_normals(options.stream_path, false, tum);
            if (prescan.frames == 0) throw std::runtime_error("观测流为空");
            if (prescan.frames < options.warmup) throw std::runtime_error("--warmup 超过观测流帧数");
            expected_frames = prescan.frames;
            online_json = run_pose_source(options, false, tum, modes, prescan.frames, prescan.normals);
        }
        if (want_ref) {
            const Prescan prescan = prescan_reference_normals(options.stream_path, true, tum);
            if (prescan.frames == 0) throw std::runtime_error("观测流为空");
            if (prescan.frames < options.warmup) throw std::runtime_error("--warmup 超过观测流帧数");
            if (expected_frames.has_value() && *expected_frames != prescan.frames) {
                throw std::runtime_error("参考位姿模式观测流帧数与在线模式不一致");
            }
            ref_json = run_pose_source(options, true, tum, modes, prescan.frames, prescan.normals);
        }
        std::ostringstream out;
        out << std::setprecision(10);
        out << "{\"schema\":\"multiview-surface-refinement/v1\""
            << ",\"mode\":\"" << options.mode << "\""
            << ",\"pose_source\":\"" << options.pose_source << "\""
            << ",\"warmup\":" << options.warmup
            << ",\"stride\":" << options.stride
            << ",\"refresh_stride\":" << options.refresh_stride
            << ",\"synthetic\":" << embodied_navigation::unified_map::eval_synthetic::benchmark_json()
            << ",\"results\":{\"online_pose\":" << online_json
            << ",\"ref_pose\":" << ref_json << "}}";
        std::cout << out.str() << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "评测失败：" << error.what() << '\n';
        return 1;
    }
}
