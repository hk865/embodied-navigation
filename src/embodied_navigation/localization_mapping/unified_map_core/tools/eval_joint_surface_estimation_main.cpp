#include "embodied_navigation/unified_map_core/joint_surface_benchmark.hpp"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

namespace {

using namespace embodied_navigation::unified_map;

// 命令行选项；所有路径均由调用方传入，不写死本机目录。
struct Options {
    std::string corridor_npz, stream_path, ref_tum_path, traj_dir, out_path;
    size_t max_stream_frames = 0, ablation_frames = 0;
    double mask_threshold = 0.7, forward_bias_mps2 = 0.05, corridor_velocity_offset = 0.005;
    bool skip_dynamic = false, skip_corridor = false, jacobian_only = false;
    bool has_traj_dir = false, has_out = false;
};

const char *const kUsage = R"(用法：eval_joint_surface_estimation [选项]

统一观测下联合表面估计、退化补偿与可撤销滑窗离线评测命令行工具。

选项：
  --corridor-npz PATH          走廊序列输入（M3DGR_Corridor02 无损 STORED npz）；省略则不跑走廊段
  --stream PATH                动态流观测文件 observations.umcobs；省略则不跑 Dynamic 全流与消融
  --ref-tum PATH               参考轨迹 reference_imu_in_slam_world.tum；非跳过模式下给出 --stream 时必填
  --traj-dir DIR               轨迹 TUM 输出目录，不存在时创建；需写轨迹且省略时默认 <out 父目录>/trajectories
  --out JSON                   必填；BenchmarkReport JSON 输出路径（先写同目录 .tmp 再原子替换）
  --max-stream-frames N        动态流最大处理帧数，0 表示全流（默认 0）
  --ablation-frames N          走廊消融帧数，0 表示全部可用帧（默认 0）
  --mask-threshold X           走廊消融法向屏蔽阈值（默认 0.7）
  --forward-bias-mps2 X        走廊消融注入前向加速度偏差（默认 0.05）
  --corridor-velocity-offset X 走廊序列初始前向速度偏差（默认 0.005）
  --skip-dynamic               跳过 Dynamic 全流与走廊消融
  --skip-corridor              跳过 Corridor02 与走廊消融
  --jacobian-only              仅运行 FD 雅可比与 ZUPT 自检，不读真实序列
  --help                       打印本帮助并退出
)";

// 严格解析非负十进制整数参数：拒绝空串、符号、空白、非数字与溢出。
size_t parse_size(const std::string &text, const std::string &name) {
    const bool digits = !text.empty() && std::all_of(text.begin(), text.end(), [](unsigned char c) {
        return c >= '0' && c <= '9';
    });
    if (!digits) throw std::runtime_error(name + " 参数必须为纯十进制非负整数");
    try {
        size_t consumed = 0;
        const unsigned long long value = std::stoull(text, &consumed, 10);
        if (consumed != text.size() ||
            value > static_cast<unsigned long long>(std::numeric_limits<size_t>::max())) {
            throw std::runtime_error(name + " 参数不是完整整数或超出范围");
        }
        return static_cast<size_t>(value);
    } catch (const std::invalid_argument &) {
        throw std::runtime_error(name + " 参数必须为纯十进制非负整数");
    } catch (const std::out_of_range &) {
        throw std::runtime_error(name + " 参数超出整数范围");
    }
}

// 严格解析有限浮点参数：拒绝空串、空白、NaN/Inf、十六进制浮点与尾随字符。
double parse_finite_double(const std::string &text, const std::string &name) {
    if (text.empty()) throw std::runtime_error(name + " 参数必须为有限浮点数");
    for (const unsigned char c : text) {
        if (std::isspace(c)) throw std::runtime_error(name + " 参数不能包含空白字符");
    }
    // from_chars 不接受前导正号，这里允许单个正号以兼容常见写法。
    std::string_view body(text);
    if (!body.empty() && body.front() == '+') body.remove_prefix(1);
    const char *const begin = body.data();
    const char *const end = begin + body.size();
    double value = 0.0;
    const auto result = std::from_chars(begin, end, value, std::chars_format::general);
    if (result.ec == std::errc::result_out_of_range) {
        throw std::runtime_error(name + " 参数超出有限浮点数范围");
    }
    if (body.empty() || result.ec != std::errc() || result.ptr != end || !std::isfinite(value)) {
        throw std::runtime_error(name + " 参数必须为有限浮点数");
    }
    return value;
}

Options parse_options(int argc, char **argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        const auto require_value = [&](const std::string &name) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(name + " 缺少参数值");
            return argv[++i];
        };
        const auto require_path = [&](const std::string &name) -> std::string {
            std::string value = require_value(name);
            if (value.empty()) throw std::runtime_error(name + " 不能为空字符串");
            return value;
        };
        if (flag == "--corridor-npz") options.corridor_npz = require_path(flag);
        else if (flag == "--stream") options.stream_path = require_path(flag);
        else if (flag == "--ref-tum") options.ref_tum_path = require_path(flag);
        else if (flag == "--traj-dir") { options.traj_dir = require_path(flag); options.has_traj_dir = true; }
        else if (flag == "--out") { options.out_path = require_path(flag); options.has_out = true; }
        else if (flag == "--max-stream-frames") options.max_stream_frames = parse_size(require_value(flag), flag);
        else if (flag == "--ablation-frames") options.ablation_frames = parse_size(require_value(flag), flag);
        else if (flag == "--mask-threshold") options.mask_threshold = parse_finite_double(require_value(flag), flag);
        else if (flag == "--forward-bias-mps2") options.forward_bias_mps2 = parse_finite_double(require_value(flag), flag);
        else if (flag == "--corridor-velocity-offset") {
            options.corridor_velocity_offset = parse_finite_double(require_value(flag), flag);
        } else if (flag == "--skip-dynamic") options.skip_dynamic = true;
        else if (flag == "--skip-corridor") options.skip_corridor = true;
        else if (flag == "--jacobian-only") options.jacobian_only = true;
        else throw std::runtime_error("未知命令行参数: " + flag);
    }
    if (!options.has_out) throw std::runtime_error("缺少必填参数 --out");
    // 非跳过模式下真实流段需要参考轨迹；跳过动态或仅自检时允许省略。
    const bool need_ref = !options.jacobian_only && !options.skip_dynamic && !options.stream_path.empty();
    if (need_ref && options.ref_tum_path.empty()) {
        throw std::runtime_error("使用 --stream 时必须同时提供 --ref-tum");
    }
    return options;
}

// 有限浮点按最短往返精度输出；非有限值写成 null，避免生成非法 JSON。
void append_double(std::string &out, double value) {
    if (!std::isfinite(value)) {
        out += "null";
        return;
    }
    char buffer[64];
    const auto result = std::to_chars(buffer, buffer + sizeof(buffer), value, std::chars_format::general);
    if (result.ec != std::errc()) throw std::runtime_error("浮点数转 JSON 文本失败");
    out.append(buffer, result.ptr);
}

void append_size(std::string &out, size_t value) { out += std::to_string(value); }

// 按 JSON 字符串规则转义引号、反斜杠与控制字符；UTF-8 多字节原样保留。
void append_string(std::string &out, std::string_view text) {
    out.push_back('"');
    for (const unsigned char c : text) {
        if (c == '"' || c == '\\') {
            out.push_back('\\');
            out.push_back(static_cast<char>(c));
        } else if (c == '\b') out += "\\b";
        else if (c == '\f') out += "\\f";
        else if (c == '\n') out += "\\n";
        else if (c == '\r') out += "\\r";
        else if (c == '\t') out += "\\t";
        else if (c < 0x20) {
            char escape[7];
            std::snprintf(escape, sizeof(escape), "\\u%04x", static_cast<unsigned>(c));
            out += escape;
        } else out.push_back(static_cast<char>(c));
    }
    out.push_back('"');
}

// 轻量 JSON 写入器：构造时写开括号、析构时写闭括号，字段间自动补逗号。
struct JsonWriter {
    std::string &out;
    bool first = true;
    char closer;

    JsonWriter(std::string &target, char opener) : out(target), closer(opener == '{' ? '}' : ']') {
        out.push_back(opener);
    }
    ~JsonWriter() { out.push_back(closer); }
    JsonWriter(const JsonWriter &) = delete;
    JsonWriter &operator=(const JsonWriter &) = delete;

    void key(const char *name) {
        if (!first) out.push_back(',');
        first = false;
        append_string(out, name);
        out.push_back(':');
    }
    void item() {
        if (!first) out.push_back(',');
        first = false;
    }
    void size_field(const char *name, size_t value) { key(name); append_size(out, value); }
    void double_field(const char *name, double value) { key(name); append_double(out, value); }
    void bool_field(const char *name, bool value) { key(name); out += value ? "true" : "false"; }
    void string_field(const char *name, const std::string &value) { key(name); append_string(out, value); }
};

// 百分位集合按 p0/p5/.../p100 顺序写出。
void write_percentiles(std::string &out, const EigenPercentiles &p) {
    JsonWriter w(out, '{');
    w.double_field("p0", p.p0); w.double_field("p5", p.p5); w.double_field("p25", p.p25); w.double_field("p50", p.p50);
    w.double_field("p75", p.p75); w.double_field("p95", p.p95); w.double_field("p100", p.p100);
}

void write_observability(std::string &out, const ObservabilitySummary &o) {
    JsonWriter w(out, '{');
    w.size_field("frames", o.frames);
    w.key("candidate_min_eigen"); write_percentiles(out, o.candidate_min_eigen);
    w.key("selected_min_eigen"); write_percentiles(out, o.selected_min_eigen);
    w.size_field("well_conditioned", o.well_conditioned); w.size_field("selection_coverage_deficit", o.selection_coverage_deficit);
    w.size_field("true_geometric_degeneracy", o.true_geometric_degeneracy); w.size_field("joint_observability_deficit", o.joint_observability_deficit);
    w.double_field("selection_coverage_deficit_rate", o.selection_coverage_deficit_rate); w.double_field("true_geometric_degeneracy_rate", o.true_geometric_degeneracy_rate);
}

void write_budget_recovery(std::string &out, const BudgetRecoverySummary &b) {
    JsonWriter w(out, '{');
    w.size_field("compressed_budget", b.compressed_budget); w.size_field("expanded_budget", b.expanded_budget);
    w.size_field("compressed_coverage_deficit", b.compressed_coverage_deficit); w.size_field("recovered_frames", b.recovered_frames);
    w.size_field("compressed_true_degeneracy", b.compressed_true_degeneracy); w.double_field("median_candidate_min_eigen", b.median_candidate_min_eigen);
    w.double_field("median_selected_min_eigen_compressed", b.median_selected_min_eigen_compressed); w.double_field("median_selected_min_eigen_expanded", b.median_selected_min_eigen_expanded);
}

// 分组轨迹摘要：字段名与头文件 GroupTrajectorySummary 完全一致。
void write_summary(std::string &out, const GroupTrajectorySummary &s) {
    JsonWriter w(out, '{');
    w.size_field("frames_processed", s.frames_processed); w.size_field("matched_reference", s.matched_reference);
    w.size_field("lag_frames_processed", s.lag_frames_processed);
    w.size_field("map_commits", s.map_commits); w.size_field("map_shared_points", s.map_shared_points);
    w.size_field("iteration_limit_frames", s.iteration_limit_frames);
    w.size_field("line_search_stalled_frames", s.line_search_stalled_frames);
    w.size_field("selected_lidar_total", s.selected_lidar_total); w.size_field("selected_visual_total", s.selected_visual_total);
    w.size_field("lidar_budget_expanded_frames", s.lidar_budget_expanded_frames); w.size_field("visual_reinforced_frames", s.visual_reinforced_frames);
    w.size_field("zupt_frames", s.zupt_frames); w.double_field("elapsed_ms", s.elapsed_ms);
    w.double_field("per_frame_ms", s.per_frame_ms); w.double_field("raw_ate_3d_rmse_mm", s.raw_ate_3d_rmse_mm);
    w.double_field("map_split_mm", s.map_split_mm); w.double_field("map_split_3d_mm", s.map_split_3d_mm); w.double_field("map_distortion_vs_reference_mm", s.map_distortion_vs_reference_mm);
    w.double_field("weak_visual_information", s.weak_visual_information);
    w.size_field("retracted_lidar_factors", s.retracted_lidar_factors); w.size_field("retracted_visual_factors", s.retracted_visual_factors);
    w.size_field("retraction_events", s.retraction_events); w.size_field("invalid_surface_id_rejections", s.invalid_surface_id_rejections);
    w.string_field("trajectory_file", s.trajectory_file); w.string_field("lag_trajectory_file", s.lag_trajectory_file);
}

void write_corridor(std::string &out, const CorridorBenchmarkResult &c) {
    JsonWriter w(out, '{');
    w.string_field("sequence", c.sequence); w.size_field("frames", c.frames); w.size_field("map_planes", c.map_planes);
    w.size_field("max_points_per_frame", c.max_points_per_frame);
    w.double_field("frame_interval_s", c.frame_interval_s); w.double_field("initial_forward_velocity_offset_mps", c.initial_forward_velocity_offset_mps);
    w.key("observability"); write_observability(out, c.observability);
    w.key("budget_recovery"); write_budget_recovery(out, c.budget_recovery);
    w.key("serial"); write_summary(out, c.serial);
    w.key("joint"); write_summary(out, c.joint);
    w.key("lag"); write_summary(out, c.lag);
}

void write_dynamic(std::string &out, const DynamicStreamBenchmarkResult &d) {
    JsonWriter w(out, '{');
    w.string_field("sequence", d.sequence); w.size_field("frames", d.frames); w.size_field("map_planes", d.map_planes); w.size_field("visual_landmarks", d.visual_landmarks);
    w.key("serial"); write_summary(out, d.serial);
    w.key("joint"); write_summary(out, d.joint);
    w.key("lag"); write_summary(out, d.lag);
}

void write_visual_arm(std::string &out, const VisualSelectionArmSummary &arm) {
    JsonWriter w(out, '{');
    w.string_field("name", arm.name); w.size_field("selected_visual_total", arm.selected_visual_total);
    w.double_field("weak_visual_information", arm.weak_visual_information); w.double_field("raw_ate_3d_rmse_mm", arm.raw_ate_3d_rmse_mm);
    w.string_field("trajectory_file", arm.trajectory_file);
}

void write_ablation(std::string &out, const CorridorAblationResult &a) {
    JsonWriter w(out, '{');
    w.double_field("mask_threshold", a.mask_threshold); w.double_field("forward_accel_bias_mps2", a.forward_accel_bias_mps2); w.size_field("frames", a.frames);
    w.size_field("masked_lidar_total", a.masked_lidar_total); w.size_field("unmasked_lidar_total", a.unmasked_lidar_total); w.double_field("masked_lidar_fraction", a.masked_lidar_fraction);
    w.key("serial"); write_summary(out, a.serial);
    w.key("joint"); write_summary(out, a.joint);
    w.key("lag"); write_summary(out, a.lag);
    w.key("visual_arms");
    {
        JsonWriter array(out, '[');
        for (const VisualSelectionArmSummary &arm : a.visual_arms) {
            array.item(); write_visual_arm(out, arm);
        }
    }
}

void write_config(std::string &out, const BenchmarkConfig &c) {
    JsonWriter w(out, '{');
    w.size_field("max_stream_frames", c.max_stream_frames); w.double_field("mask_threshold", c.mask_threshold); w.double_field("ablation_forward_bias_mps2", c.ablation_forward_bias_mps2);
    w.double_field("corridor_forward_velocity_offset_mps", c.corridor_forward_velocity_offset_mps); w.double_field("corridor_compressed_budget_ratio", c.corridor_compressed_budget_ratio);
    w.size_field("dynamic_max_iterations", c.dynamic_max_iterations);
    w.bool_field("skip_ablation", c.skip_ablation); w.size_field("corridor_candidate_budget", c.corridor_candidate_budget);
    w.size_field("dynamic_candidate_budget", c.dynamic_candidate_budget); w.size_field("ablation_frames", c.ablation_frames); w.bool_field("write_trajectories", c.write_trajectories);
}

void write_jacobian(std::string &out, const JacobianCheckResult &j) {
    JsonWriter w(out, '{');
    w.double_field("lidar_max_abs_error", j.lidar_max_abs_error); w.double_field("visual_max_abs_error", j.visual_max_abs_error); w.double_field("prior_max_abs_error", j.prior_max_abs_error);
    w.double_field("tolerance", j.tolerance); w.bool_field("passed", j.passed);
}

void write_zupt(std::string &out, const ZuptCheckResult &z) {
    JsonWriter w(out, '{');
    w.size_field("constant_velocity_frames", z.constant_velocity_frames); w.size_field("constant_velocity_false_triggers", z.constant_velocity_false_triggers);
    w.double_field("constant_velocity_false_trigger_rate", z.constant_velocity_false_trigger_rate); w.size_field("stationary_frames", z.stationary_frames); w.bool_field("stationary_triggered", z.stationary_triggered);
    w.double_field("drift_without_zupt_mm", z.drift_without_zupt_mm); w.double_field("drift_with_zupt_mm", z.drift_with_zupt_mm);
    w.double_field("zupt_velocity_norm_mps", z.zupt_velocity_norm_mps); w.double_field("velocity_covariance_trace", z.velocity_covariance_trace);
}

std::string report_to_json(const BenchmarkReport &report) {
    std::string out;
    out.reserve(16384);
    {
        JsonWriter w(out, '{');
        w.key("config"); write_config(out, report.config);
        w.key("jacobian"); write_jacobian(out, report.jacobian);
        w.key("zupt"); write_zupt(out, report.zupt);
        w.key("corridor"); write_corridor(out, report.corridor);
        w.key("dynamic_stream"); write_dynamic(out, report.dynamic_stream);
        w.key("ablation"); write_ablation(out, report.ablation);
    }
    return out;
}

void ensure_directory(const std::filesystem::path &dir, const std::string &label) {
    if (dir.empty()) return;
    std::error_code error;
    std::filesystem::create_directories(dir, error);
    if (error) throw std::runtime_error(label + "创建失败: " + dir.string() + " (" + error.message() + ")");
}

void require_regular_file(const std::string &path, const std::string &label) {
    std::error_code error;
    if (!std::filesystem::is_regular_file(path, error))
        throw std::runtime_error(label + "不存在或不是普通文件: " + path);
}

// 先写同目录临时文件再原子重命名替换目标，避免中断留下半截 JSON。
void write_json_atomic(const std::string &path, const std::string &content) {
    const std::filesystem::path target(path);
    const std::filesystem::path temporary(path + ".tmp");
    std::ofstream output(temporary, std::ios::binary | std::ios::trunc);
    if (!output) throw std::runtime_error("无法打开临时 JSON 输出文件: " + temporary.string());
    output << content << '\n';
    output.close();
    if (!output) throw std::runtime_error("写入 JSON 临时文件失败: " + temporary.string());
    std::error_code error;
    std::filesystem::rename(temporary, target, error);
    if (error) {
        std::error_code ignored;
        std::filesystem::remove(temporary, ignored);
        throw std::runtime_error("无法原子替换 JSON 输出文件: " + path + " (" + error.message() + ")");
    }
}

} // 命名空间

int main(int argc, char **argv) {
    for (int i = 1; i < argc; ++i) {
        if (std::string_view(argv[i]) == "--help") {
            std::cout << kUsage;
            return 0;
        }
    }
    try {
        const Options options = parse_options(argc, argv);
        // 跳过或仅自检时置空对应路径；两者均为空时直接走 FD/ZUPT 自检快速路径。
        const bool run_corridor = !options.jacobian_only && !options.skip_corridor && !options.corridor_npz.empty();
        const bool run_stream = !options.jacobian_only && !options.skip_dynamic && !options.stream_path.empty();
        const bool run_real = run_corridor || run_stream;
        BenchmarkPaths paths;
        if (run_corridor) paths.corridor_npz = options.corridor_npz;
        if (run_stream) paths.stream_path = options.stream_path;
        paths.ref_tum_path = options.ref_tum_path;
        BenchmarkConfig config;
        config.skip_ablation = options.skip_corridor;
        config.max_stream_frames = options.max_stream_frames; config.ablation_frames = options.ablation_frames;
        config.mask_threshold = options.mask_threshold; config.ablation_forward_bias_mps2 = options.forward_bias_mps2;
        config.corridor_forward_velocity_offset_mps = options.corridor_velocity_offset; config.write_trajectories = run_real;
        // 输入缺失时立即失败，避免进入长时间基准计算后才报错。
        if (run_corridor) require_regular_file(paths.corridor_npz, "走廊 npz 文件");
        if (run_stream) {
            require_regular_file(paths.stream_path, "观测流文件");
            require_regular_file(paths.ref_tum_path, "参考轨迹 TUM 文件");
        }
        const std::filesystem::path out_path(options.out_path);
        ensure_directory(out_path.parent_path(), "输出目录");
        std::error_code error;
        if (std::filesystem::is_directory(out_path, error)) {
            throw std::runtime_error("--out 指向目录而不是文件: " + options.out_path);
        }
        std::string traj_dir;
        if (options.has_traj_dir) traj_dir = options.traj_dir;
        else if (run_real) {
            const auto parent = out_path.parent_path().empty() ? std::filesystem::path(".") : out_path.parent_path();
            traj_dir = (parent / "trajectories").string();
        }
        if (!traj_dir.empty()) {
            ensure_directory(traj_dir, "轨迹输出目录");
            paths.trajectory_dir = traj_dir;
        }
        BenchmarkReport report;
        if (run_real) {
            report = run_joint_surface_benchmarks(paths, config);
        } else {
            // 无真实序列时直接调用 FD/ZUPT 自检，与基准驱动内部行为等价。
            report.jacobian = run_jacobian_self_check();
            report.zupt = run_zupt_check();
        }
        report.config = config;
        write_json_atomic(options.out_path, report_to_json(report));
        std::cout << "评测完成：输出 " << options.out_path
                  << "；jacobian.passed=" << (report.jacobian.passed ? "true" : "false")
                  << "；corridor.frames=" << report.corridor.frames
                  << "；dynamic_stream.frames=" << report.dynamic_stream.frames << '\n';
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "评测失败：" << error.what() << '\n';
        return 1;
    }
}
