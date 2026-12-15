#include "embodied_navigation/unified_map_core/multimodal_surface_motion.hpp"
#include "multimodal_motion_data_io.hpp"
#include "multimodal_motion_real_eval.hpp"
#include "multimodal_motion_scene_benchmark.hpp"

#include <algorithm>
#include <cstddef>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

using embodied_navigation::unified_map::SurfaceMotionArm;
using embodied_navigation::unified_map::surface_motion_arm_name;
using embodied_navigation::unified_map::surface_motion_state_name;
namespace motion_eval = embodied_navigation::unified_map::motion_eval;

struct Options {
    std::string stream_path;
    std::string reference_tum_path;
    std::string npz_dir;
    std::string out_path;
    std::string scenes = "all";
    size_t warmup_frames = 5;
    size_t visual_probes = 256;
    bool help = false;
};

size_t parse_size(const std::string &text, const std::string &name) {
    if (text.empty() ||
        !std::all_of(text.begin(), text.end(),
                     [](unsigned char c) { return c >= '0' && c <= '9'; })) {
        throw std::runtime_error(name + " 参数必须为纯十进制非负整数");
    }
    try {
        size_t consumed = 0;
        const unsigned long long value = std::stoull(text, &consumed, 10);
        if (consumed != text.size() || value > std::numeric_limits<size_t>::max()) {
            throw std::runtime_error(name + " 参数不是完整整数或超出范围");
        }
        return static_cast<size_t>(value);
    } catch (const std::invalid_argument &) {
        throw std::runtime_error(name + " 参数必须为纯十进制非负整数");
    } catch (const std::out_of_range &) {
        throw std::runtime_error(name + " 参数超出整数范围");
    }
}

Options parse_options(int argc, char **argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        const auto require_value = [&](const std::string &name) -> std::string {
            if (i + 1 >= argc) {
                throw std::runtime_error(name + " 缺少参数值");
            }
            return argv[++i];
        };
        if (flag == "--stream") {
            options.stream_path = require_value(flag);
        } else if (flag == "--ref-tum") {
            options.reference_tum_path = require_value(flag);
        } else if (flag == "--npz-dir") {
            options.npz_dir = require_value(flag);
        } else if (flag == "--out") {
            options.out_path = require_value(flag);
        } else if (flag == "--scenes") {
            options.scenes = require_value(flag);
            if (options.scenes != "all" && options.scenes != "none") {
                throw std::runtime_error("--scenes 只允许 all 或 none");
            }
        } else if (flag == "--warmup") {
            options.warmup_frames = parse_size(require_value(flag), flag);
        } else if (flag == "--visual-probes") {
            options.visual_probes = parse_size(require_value(flag), flag);
        } else if (flag == "--help" || flag == "-h") {
            options.help = true;
        } else {
            throw std::runtime_error("未知命令行参数: " + flag);
        }
    }
    if (!options.help && options.stream_path.empty() && options.npz_dir.empty() &&
        options.scenes == "none") {
        throw std::runtime_error("至少需要 --stream、--npz-dir 或 --scenes all 之一");
    }
    if (!options.reference_tum_path.empty() && options.stream_path.empty()) {
        throw std::runtime_error("--ref-tum 必须与 --stream 同时提供");
    }
    return options;
}

void print_usage() {
    std::cout << "用法: eval_multimodal_surface_motion --stream FILE [--ref-tum FILE]\n"
                 "       [--npz-dir DIR] [--scenes all|none] [--warmup N]\n"
                 "       [--visual-probes N] [--out FILE]\n"
                 "说明: --npz-dir 需包含 Python 侧转换后的 M3DGR_Dynamic03.umcscan。\n";
}

void write_output(const std::string &path, const std::string &payload) {
    const std::filesystem::path target(path);
    if (target.has_parent_path()) {
        std::filesystem::create_directories(target.parent_path());
    }
    const std::filesystem::path temporary = target.string() + ".tmp";
    {
        std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
        if (!output) {
            throw std::runtime_error("无法打开输出文件: " + temporary.string());
        }
        output << payload << "\n";
        if (!output) {
            throw std::runtime_error("写出输出文件失败: " + temporary.string());
        }
    }
    std::error_code error;
    std::filesystem::rename(temporary, target, error);
    if (error) {
        std::filesystem::remove(temporary, error);
        throw std::runtime_error("发布输出文件失败: " + target.string());
    }
}

} // 命名空间

int main(int argc, char **argv) {
    try {
        const Options options = parse_options(argc, argv);
        if (options.help) {
            print_usage();
            return 0;
        }
        std::string benchmark_json = "null";
        if (options.scenes == "all") {
            benchmark_json = motion_eval::run_controlled_benchmark(options.warmup_frames,
                                                                   options.visual_probes);
        }
        std::string dynamic01_json = "null";
        if (!options.stream_path.empty()) {
            dynamic01_json = motion_eval::run_dynamic01_eval(
                options.stream_path, options.reference_tum_path, options.warmup_frames,
                options.visual_probes);
        }
        std::string dynamic03_json = "null";
        if (!options.npz_dir.empty()) {
            dynamic03_json = motion_eval::run_dynamic03_eval(options.npz_dir, options.warmup_frames,
                                                             options.visual_probes);
        }
        std::ostringstream out;
        out << "{\"schema\":\"embodied_navigation.multimodal_surface_motion_core.v1\"";
        out << ",\"config\":{";
        out << "\"warmup_frames\":" << options.warmup_frames;
        out << ",\"visual_probe_cap\":" << options.visual_probes;
        const embodied_navigation::unified_map::SurfaceMotionConfig defaults;
        out << ",\"motion_patch_cap\":" << defaults.max_motion_patches_per_frame;
        out << ",\"pose_rotation_sigma_rad\":" << defaults.pose_rotation_sigma_rad;
        out << ",\"pose_translation_sigma_m\":" << defaults.pose_translation_sigma_m;
        out << ",\"independent_view_distance_m\":" << defaults.independent_view_distance_m;
        out << ",\"independent_view_angle_rad\":" << defaults.independent_view_angle_rad;
        out << ",\"arms\":[\"" << surface_motion_arm_name(SurfaceMotionArm::LidarVoxelVisibilityOnly)
            << "\",\"" << surface_motion_arm_name(SurfaceMotionArm::LidarSubvoxelGeometryAndVisibility)
            << "\",\"" << surface_motion_arm_name(SurfaceMotionArm::FullMultimodalSurfaceMotion)
            << "\"]";
        out << ",\"state_names\":[";
        for (int state = 0; state <= 5; ++state) {
            if (state > 0) {
                out << ",";
            }
            out << "\""
                << surface_motion_state_name(static_cast<embodied_navigation::unified_map::SurfaceMotionState>(state))
                << "\"";
        }
        out << "]}";
        out << ",\"controlled_benchmark\":" << benchmark_json;
        out << ",\"dynamic01\":" << dynamic01_json;
        out << ",\"dynamic03\":" << dynamic03_json;
        out << "}";
        const std::string payload = out.str();
        if (!options.out_path.empty()) {
            write_output(options.out_path, payload);
        } else {
            std::cout << payload << "\n";
        }
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "多模态表面运动评测失败：" << error.what() << "\n";
        return 1;
    }
}
