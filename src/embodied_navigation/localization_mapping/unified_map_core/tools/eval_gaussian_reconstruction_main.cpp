#include "embodied_navigation/unified_map_core/gaussian_surface_map.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"

#include "surface_eval_support.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

// 高斯表面重建六档对照评测入口：真实窗口（online/ref 位姿分支）与合成语义基准。
namespace {
using namespace embodied_navigation::unified_map;
using embodied_navigation::unified_map::evaluation::TumPose;
using embodied_navigation::unified_map::evaluation::interpolate_pose;
using embodied_navigation::unified_map::evaluation::load_tum;
using embodied_navigation::unified_map::evaluation::parse_finite_double;
using embodied_navigation::unified_map::evaluation::parse_size;

constexpr const char *kSchema = "gaussian-surface-reconstruction.v1";
constexpr const char *kMaskPolicy = "common_final_intersection";
constexpr size_t kSyntheticSemanticClasses = 3;
constexpr double kMaxReferenceGapS = 0.5;
constexpr double kExactTimeToleranceS = 1e-9;
enum class PoseMode { Online, Ref, Both };
const char *pose_mode_name(PoseMode mode) noexcept { return mode == PoseMode::Ref ? "ref" : mode == PoseMode::Both ? "both" : "online"; }

struct Options {
    std::string stream_path, ref_tum_path, out_path;
    bool has_stream = false, has_ref_tum = false, synthetic = false, has_out = false;
    PoseMode pose_mode = PoseMode::Online;
    size_t start_frame = 0, max_frames = 180, base_frames = 120, heldout_views = 8, revisit_frames = 8;
    double voxel_size_m = 0.5;
};

Options parse_options(int argc, char **argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        const auto require_value = [&](bool nonempty = false) -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(flag + " 缺少参数值");
            const std::string value = argv[++i];
            if (nonempty && value.empty()) throw std::runtime_error(flag + " 路径不能为空");
            return value;
        };
        if (flag == "--stream") { options.stream_path = require_value(true); options.has_stream = true; }
        else if (flag == "--ref-tum") { options.ref_tum_path = require_value(true); options.has_ref_tum = true; }
        else if (flag == "--out") { options.out_path = require_value(true); options.has_out = true; }
        else if (flag == "--pose-mode") {
            const std::string mode = require_value();
            if (mode == "online" || mode == "ref" || mode == "both") options.pose_mode = mode == "online" ? PoseMode::Online : mode == "ref" ? PoseMode::Ref : PoseMode::Both;
            else throw std::runtime_error("未知的位姿模式: " + mode);
        } else if (flag == "--start-frame") options.start_frame = parse_size(require_value(), flag);
        else if (flag == "--max-frames") options.max_frames = parse_size(require_value(), flag);
        else if (flag == "--base-frames") options.base_frames = parse_size(require_value(), flag);
        else if (flag == "--heldout-views") options.heldout_views = parse_size(require_value(), flag);
        else if (flag == "--revisit-frames") options.revisit_frames = parse_size(require_value(), flag);
        else if (flag == "--voxel-size") options.voxel_size_m = parse_finite_double(require_value(), flag);
        else if (flag == "--synthetic") options.synthetic = true;
        else throw std::runtime_error("未知命令行参数: " + flag);
    }
    if (options.max_frames == 0) throw std::runtime_error("--max-frames 必须为正整数");
    if (!(options.voxel_size_m > 0.0)) throw std::runtime_error("--voxel-size 必须为正有限数");
    if (!options.has_stream && !options.synthetic) throw std::runtime_error("至少需要提供 --stream 或 --synthetic 之一");
    if ((options.pose_mode == PoseMode::Ref || options.pose_mode == PoseMode::Both) && !options.has_ref_tum) throw std::runtime_error("--pose-mode ref/both 需要同时提供 --ref-tum");
    return options;
}

// 校验参考轨迹覆盖窗口时间范围，且窗口范围内的相邻采样间隔不超过 0.5 s。
void validate_reference_window(const std::vector<TumPose> &poses, const std::vector<ObservationFrameRecord> &frames) {
    const auto extremes = std::minmax_element(frames.begin(), frames.end(),
        [](const ObservationFrameRecord &a, const ObservationFrameRecord &b) { return a.stamp_ns < b.stamp_ns; });
    const double t_min = static_cast<double>(extremes.first->stamp_ns) * 1e-9, t_max = static_cast<double>(extremes.second->stamp_ns) * 1e-9;
    if (poses.front().time_s > t_min || poses.back().time_s < t_max) throw std::runtime_error("参考轨迹未覆盖观测窗口时间范围");
    for (size_t i = 0; i + 1 < poses.size(); ++i) {
        if (poses[i + 1].time_s < t_min || poses[i].time_s > t_max) continue;
        if (!(poses[i + 1].time_s - poses[i].time_s <= kMaxReferenceGapS))
            throw std::runtime_error("参考轨迹相邻采样间隔超过 0.5 s（采样 " + std::to_string(i) + " 与 " + std::to_string(i + 1) + "）");
    }
}

// 顺序读取观测流 [start_frame, start_frame + max_frames) 窗口帧；流提前结束时收集至 EOF。
std::vector<ObservationFrameRecord> read_window_frames(const std::string &path, size_t start_frame, size_t max_frames) {
    ObservationStreamReader reader(path);
    std::vector<ObservationFrameRecord> window;
    ObservationFrameRecord frame;
    size_t index = 0;
    while (window.size() < max_frames && reader.read_next(frame)) {
        if (index >= start_frame) window.push_back(std::move(frame));
        ++index;
    }
    if (window.empty())
        throw std::runtime_error("观测流窗口为空：start_frame=" + std::to_string(start_frame) + "，已读取帧数=" + std::to_string(index));
    return window;
}

// ref 分支：按参考 TUM 插值得到 T_W_I_ref 并逐帧重基；rebase_frame_pose 内部按固定 T_C_I 写回新位姿与证据。
std::vector<ObservationFrameRecord> rebase_window_frames(const std::vector<ObservationFrameRecord> &window_frames,
                                                         const std::vector<TumPose> &tum_poses, double voxel_size_m) {
    validate_reference_window(tum_poses, window_frames);
    std::vector<ObservationFrameRecord> frames;
    frames.reserve(window_frames.size());
    for (const ObservationFrameRecord &frame : window_frames) {
        const double time_s = static_cast<double>(frame.stamp_ns) * 1e-9;
        frames.push_back(rebase_frame_pose(frame, interpolate_pose(tum_poses, time_s, kExactTimeToleranceS), voxel_size_m));
    }
    return frames;
}

GaussianBenchmarkOutput evaluate_real_branch(const std::vector<ObservationFrameRecord> &frames, const Options &options,
                                             const char *name, const GaussianBenchmarkConfig &config) {
    const GaussianBenchmarkInput input = build_real_benchmark_input(
        frames, options.base_frames, options.heldout_views, options.revisit_frames, options.voxel_size_m, name);
    GaussianBenchmarkOutput output = run_gaussian_benchmark(input, config);
    output.frames_read = frames.size();
    return output;
}

void append_json_string(std::ostringstream &out, const std::string &value) {
    out << '"';
    for (const unsigned char c : value) {
        if (c == '"' || c == '\\') out << '\\' << static_cast<char>(c);
        else if (c == '\n' || c == '\r' || c == '\t') out << '\\' << (c == '\n' ? 'n' : c == '\r' ? 'r' : 't');
        else if (c < 0x20) out << "\\u00" << std::hex << std::setw(2) << std::setfill('0') << static_cast<int>(c) << std::dec << std::setfill(' ');
        else out << static_cast<char>(c);
    }
    out << '"';
}

// 输出 JSON 浮点数：任何非有限值都直接报错，避免 stdout/文件写出 nan/inf。
void write_finite(std::ostringstream &out, double value, const char *field) {
    if (!std::isfinite(value))
        throw std::runtime_error(std::string("输出指标包含非有限数值: ") + (field != nullptr ? field : "<value>"));
    out << value;
}

// 轻量 JSON 写入器：统一管理对象/数组逗号、键转义与 9 位有效数字输出。
class JsonWriter {
  public:
    explicit JsonWriter(std::ostringstream &out) : out_(out) { out_ << std::setprecision(9) << '{'; first_.push_back(true); }
    JsonWriter &object(const char *key = nullptr) { prefix(key); out_ << '{'; first_.push_back(true); return *this; }
    JsonWriter &array(const char *key = nullptr) { prefix(key); out_ << '['; first_.push_back(true); return *this; }
    JsonWriter &end_object() { out_ << '}'; first_.pop_back(); return *this; }
    JsonWriter &end_array() { out_ << ']'; first_.pop_back(); return *this; }
    JsonWriter &str(const char *key, const std::string &value) { prefix(key); append_json_string(out_, value); return *this; }
    JsonWriter &optional_str(const char *key, bool present, const std::string &value) { return present ? str(key, value) : null_value(key); }
    JsonWriter &num(const char *key, double value) { prefix(key); write_finite(out_, value, key); return *this; }
    JsonWriter &integer(const char *key, uint64_t value) { prefix(key); out_ << value; return *this; }
    JsonWriter &timestamp(const char *key, int64_t value) { prefix(key); out_ << value; return *this; }
    JsonWriter &boolean(const char *key, bool value) { prefix(key); out_ << (value ? "true" : "false"); return *this; }
    JsonWriter &null_value(const char *key) { prefix(key); out_ << "null"; return *this; }
    std::string finish() { out_ << '}'; return out_.str(); }
  private:
    void prefix(const char *key) {
        if (!first_.back()) out_ << ',';
        first_.back() = false;
        if (key != nullptr) { append_json_string(out_, key); out_ << ':'; }
    }
    std::ostringstream &out_;
    std::vector<bool> first_;
};

void write_semantic(JsonWriter &json, const char *key, const SemanticMetrics &s) {
    json.object(key).boolean("available", s.available).str("reason", s.reason);
    if (s.available) json.integer("surfaces_with_evidence", s.surfaces_with_evidence).integer("surfaces_evaluated", s.surfaces_evaluated)
        .num("surface_top1_agreement_pct", s.surface_top1_agreement_pct).num("surface_cross_entropy", s.surface_cross_entropy)
        .integer("pixel_count", s.pixel_count).num("pixel_top1_agreement_pct", s.pixel_top1_agreement_pct).num("pixel_cross_entropy", s.pixel_cross_entropy);
    json.end_object();
}

void write_method(JsonWriter &json, const char *key, const MethodMetrics &m) {
    json.object(key).str("method", recon_method_name(m.method)).integer("opt_steps", m.opt_steps);
    json.object("geometry").integer("evaluated_points", m.geometry.evaluated_points).integer("covered_points", m.geometry.covered_points)
        .num("coverage_pct", m.geometry.coverage_pct).num("surface_mae_mm", m.geometry.surface_mae_mm).num("surface_rmse_mm", m.geometry.surface_rmse_mm)
        .integer("depth_pixels", m.geometry.depth_pixels).integer("depth_covered_pixels", m.geometry.depth_covered_pixels)
        .num("depth_coverage_pct", m.geometry.depth_coverage_pct).num("depth_mae_mm", m.geometry.depth_mae_mm).num("depth_rmse_mm", m.geometry.depth_rmse_mm).end_object();
    json.object("heldout").integer("views", m.heldout.views).integer("eval_pixels", m.heldout.eval_pixels).num("coverage_pct", m.heldout.coverage_pct)
        .num("psnr_db", m.heldout.psnr_db).num("ssim", m.heldout.ssim).num("psnr_raw_db", m.heldout.psnr_raw_db)
        .str("mask_policy", m.heldout.mask_policy.empty() ? kMaskPolicy : m.heldout.mask_policy).end_object();
    json.object("revisit").integer("views", m.revisit.views).integer("eval_pixels", m.revisit.eval_pixels).num("before_psnr_db", m.revisit.before_psnr_db)
        .num("before_ssim", m.revisit.before_ssim).num("ingest_only_psnr_db", m.revisit.ingest_only_psnr_db).num("ingest_only_ssim", m.revisit.ingest_only_ssim)
        .num("after_psnr_db", m.revisit.after_psnr_db).num("after_ssim", m.revisit.after_ssim).num("delta_psnr_db", m.revisit.delta_psnr_db)
        .num("delta_ssim", m.revisit.delta_ssim).end_object();
    json.object("timing").num("init_ms", m.timing.init_ms).num("revisit_ingest_ms", m.timing.revisit_ingest_ms).num("opt_ms_total", m.timing.opt_ms_total)
        .num("opt_ms_per_step", m.timing.opt_ms_per_step).num("revisit_update_ms_per_frame", m.timing.revisit_update_ms_per_frame)
        .integer("opt_steps", m.timing.opt_steps).integer("revisit_frames", m.timing.revisit_frames).boolean("offline_batch", m.timing.offline_batch).end_object();
    json.object("memory").integer("gaussian_count", m.memory.gaussian_count).integer("bytes_per_gaussian", m.memory.bytes_per_gaussian)
        .integer("gaussian_table_bytes", m.memory.gaussian_table_bytes).num("gaussian_table_mb", m.memory.gaussian_table_mb).end_object();
    write_semantic(json, "semantic", m.semantic); json.end_object();
}

void write_methods(JsonWriter &json, const char *key, const std::vector<MethodMetrics> &methods) {
    json.object(key);
    for (const MethodMetrics &m : methods) write_method(json, recon_method_name(m.method), m);
    json.end_object();
}

void write_semantic_observations(JsonWriter &json, const char *key, const std::vector<GaussianSemanticObservation> &observations) {
    json.array(key); for (const GaussianSemanticObservation &obs : observations) {
        json.object().integer("surface_id", obs.surface_id).integer("gt_class", obs.gt_class);
        json.array("cpp_posterior");
        for (double probability : obs.cpp_posterior) json.num(nullptr, probability);
        json.end_array().array("views");
        for (const GaussianSemanticObservation::ViewObs &view : obs.views) {
            json.array().integer(nullptr, view.capture).object();
            for (const auto &prob : view.probabilities) json.num(std::to_string(prob.first).c_str(), prob.second);
            json.end_object().num(nullptr, view.beta).end_array();
        }
        json.end_array().end_object();
    }
    json.end_array();
}

// 保留原始扫描序号和纳秒时间戳，便于逐分支核验训练与留出之间的因果边界。
void write_split(JsonWriter &json, const GaussianBenchmarkOutput &branch) {
    json.integer("training_max_scan_seq", branch.training_max_scan_seq)
        .integer("heldout_min_scan_seq", branch.heldout_min_scan_seq)
        .timestamp("training_max_stamp_ns", branch.training_max_stamp_ns)
        .timestamp("heldout_min_stamp_ns", branch.heldout_min_stamp_ns);
    json.array("heldout_frame_indices"); for (uint64_t index : branch.heldout_frame_indices) json.integer(nullptr, index); json.end_array();
    json.array("revisit_frame_indices"); for (uint64_t index : branch.revisit_frame_indices) json.integer(nullptr, index); json.end_array();
}

void write_branch(JsonWriter &json, const char *key, const GaussianBenchmarkOutput &branch) {
    json.object(key).str("name", branch.name).boolean("synthetic", branch.synthetic)
        .integer("frames_read", branch.frames_read).integer("base_frames", branch.base_frames)
        .integer("revisit_frames", branch.revisit_frames).integer("heldout_views", branch.heldout_views);
    write_split(json, branch);
    json.integer("gaussian_count", branch.gaussian_count).integer("keyframes", branch.keyframes);
    json.object("lifecycle").integer("keyframes", branch.lifecycle.keyframes).integer("candidate", branch.lifecycle.candidate)
        .integer("active", branch.lifecycle.active).integer("verified", branch.lifecycle.verified).integer("disputed", branch.lifecycle.disputed)
        .integer("archived", branch.lifecycle.archived).end_object();
    write_methods(json, "methods", branch.methods);
    json.end_object();
}

void write_config(JsonWriter &json, const Options &o) {
    json.object("config").optional_str("stream", o.has_stream, o.stream_path).optional_str("ref_tum", o.has_ref_tum, o.ref_tum_path)
        .str("pose_mode", pose_mode_name(o.pose_mode)).integer("start_frame", o.start_frame).integer("max_frames", o.max_frames)
        .integer("base_frames", o.base_frames).integer("heldout_views", o.heldout_views).integer("revisit_frames", o.revisit_frames)
        .num("voxel_size_m", o.voxel_size_m);
    json.array("methods"); for (const ReconMethod method : all_recon_methods()) json.str(nullptr, recon_method_name(method));
    json.end_array().end_object();
}

void write_synthetic(JsonWriter &json, bool available, const GaussianBenchmarkOutput &synth) {
    json.object("synthetic");
    if (!available) {
        json.boolean("available", false).integer("gaussian_count", 0).integer("base_frames", 0)
            .integer("revisit_frames", 0).integer("heldout_views", 0).integer("semantic_classes", 0)
            .object("methods").end_object().array("semantic_observations").end_array()
            .object("semantic_cpp").boolean("available", false).str("reason", "synthetic_not_requested").end_object().end_object();
        return;
    }
    json.boolean("available", true).integer("gaussian_count", synth.gaussian_count).integer("base_frames", synth.base_frames)
        .integer("revisit_frames", synth.revisit_frames).integer("heldout_views", synth.heldout_views).integer("semantic_classes", synth.semantic_classes);
    write_split(json, synth);
    write_methods(json, "methods", synth.methods);
    write_semantic_observations(json, "semantic_observations", synth.semantic_observations);
    const auto found = std::find_if(synth.methods.begin(), synth.methods.end(),
        [](const MethodMetrics &m) { return m.method == ReconMethod::GaussianInit0; });
    if (found == synth.methods.end()) throw std::runtime_error("合成基准输出缺少 GaussianInit0 方法");
    write_semantic(json, "semantic_cpp", found->semantic);
    json.end_object();
}

std::string build_json(const Options &options, const std::vector<std::pair<std::string, GaussianBenchmarkOutput>> &branches,
                       bool synthetic_available, const GaussianBenchmarkOutput &synthetic_output) {
    std::ostringstream out; JsonWriter json(out);
    json.str("schema", kSchema); write_config(json, options);
    json.object("real").boolean("available", options.has_stream).object("pose_branches");
    for (const auto &entry : branches) write_branch(json, entry.first.c_str(), entry.second);
    json.end_object().end_object();
    write_synthetic(json, synthetic_available, synthetic_output);
    return json.finish();
}

// 先写同目录临时文件再原子重命名，避免中断时留下半截 JSON；stdout 与文件使用同一份内容。
void write_atomic(const std::string &path, const std::string &content) {
    const std::filesystem::path target(path), temp = target.string() + ".tmp";
    std::ofstream output(temp, std::ios::binary | std::ios::trunc);
    output << content;
    output.close();
    std::error_code error;
    if (!output) error = std::make_error_code(std::errc::io_error);
    if (!error) std::filesystem::rename(temp, target, error);
    if (error) {
        std::error_code ignored; std::filesystem::remove(temp, ignored);
        throw std::runtime_error("写出输出文件失败: " + path);
    }
}

} // 命名空间

int main(int argc, char **argv) {
    try {
        const Options options = parse_options(argc, argv);
        GaussianBenchmarkConfig real_config;
        real_config.voxel_size_m = options.voxel_size_m;
        std::vector<std::pair<std::string, GaussianBenchmarkOutput>> real_branches;
        if (options.has_stream) {
            const std::vector<ObservationFrameRecord> window_frames = read_window_frames(options.stream_path, options.start_frame, options.max_frames);
            if (options.pose_mode == PoseMode::Online || options.pose_mode == PoseMode::Both)
                real_branches.emplace_back("online_pose", evaluate_real_branch(window_frames, options, "online_pose", real_config));
            if (options.pose_mode == PoseMode::Ref || options.pose_mode == PoseMode::Both) {
                const std::vector<TumPose> tum_poses = load_tum(options.ref_tum_path);
                const std::vector<ObservationFrameRecord> ref_frames = rebase_window_frames(window_frames, tum_poses, options.voxel_size_m);
                real_branches.emplace_back("ref_pose", evaluate_real_branch(ref_frames, options, "ref_pose", real_config));
            }
        }
        const GaussianBenchmarkConfig synthetic_config{}; GaussianBenchmarkOutput synthetic_output;
        if (options.synthetic) {
            const GaussianBenchmarkInput synthetic_input = make_synthetic_semantic_benchmark(kSyntheticSemanticClasses);
            synthetic_output = run_gaussian_benchmark(synthetic_input, synthetic_config);
        }
        const std::string payload = build_json(options, real_branches, options.synthetic, synthetic_output) + "\n";
        if (options.has_out) write_atomic(options.out_path, payload);
        std::cout << payload;
        return 0;
    } catch (const std::exception &error) {
        std::cerr << "高斯表面重建评测失败：" << error.what() << '\n';
        return 1;
    }
}
