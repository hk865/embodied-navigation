#pragma once

// 多视角表面优化评测工具公共部分：参数解析、TUM 插值、统计结构、指标推导与 JSON 数值写出。

#include "embodied_navigation/unified_map_core/multiview_surface_refiner.hpp"
#include "surface_eval_inputs.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <array>
#include <cmath>
#include <iomanip>
#include <optional>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>

namespace embodied_navigation::unified_map::eval_tool {

using namespace embodied_navigation::unified_map;

inline constexpr double kPi = 3.14159265358979323846;
inline constexpr double kLidarMatchGateM = 0.5;
inline constexpr double kLidarSigmaM = 0.03;
inline constexpr double kUnmatchedPenalty = 25.0;
inline constexpr std::array<const char *, 5> kBucketLabels = {"1", "2", "3", "5", "10+"};

struct Options {
    std::string stream_path;
    std::string ref_tum_path;
    std::string mode = "all";
    std::string pose_source = "both";
    bool has_ref_tum = false;
    bool synthetic_only = false;
    size_t warmup = 5;
    size_t stride = 1;
    size_t refresh_stride = 1;
};

inline Options parse_options(int argc, char **argv) {
    Options options;
    for (int i = 1; i < argc; ++i) {
        const std::string flag = argv[i];
        const auto value = [&]() -> std::string {
            if (i + 1 >= argc) throw std::runtime_error(flag + " 缺少参数值");
            return argv[++i];
        };
        if (flag == "--stream") options.stream_path = value();
        else if (flag == "--ref-tum") { options.ref_tum_path = value(); options.has_ref_tum = true; }
        else if (flag == "--mode") options.mode = value();
        else if (flag == "--pose-source") options.pose_source = value();
        else if (flag == "--warmup") options.warmup = parse_size(value(), flag);
        else if (flag == "--stride") options.stride = parse_size(value(), flag);
        else if (flag == "--refresh-stride") options.refresh_stride = parse_size(value(), flag);
        else if (flag == "--synthetic") continue;
        else if (flag == "--synthetic-only") options.synthetic_only = true;
        else throw std::runtime_error("未知命令行参数: " + flag);
    }
    if (options.stride == 0) throw std::runtime_error("--stride 必须为正整数");
    if (options.refresh_stride == 0) throw std::runtime_error("--refresh-stride 必须为正整数");
    if (options.mode != "all" && options.mode != "A" && options.mode != "B" && options.mode != "C" && options.mode != "D")
        throw std::runtime_error("--mode 仅支持 all|A|B|C|D");
    if (options.pose_source != "both" && options.pose_source != "online" && options.pose_source != "ref")
        throw std::runtime_error("--pose-source 仅支持 both|online|ref");
    if (!options.synthetic_only && options.stream_path.empty()) throw std::runtime_error("缺少必填参数 --stream");
    if (options.pose_source == "ref" && !options.has_ref_tum) throw std::runtime_error("--pose-source ref 需要 --ref-tum");
    return options;
}

inline std::vector<MultiviewRefinementMode> selected_modes(const std::string &mode) {
    if (mode == "all") {
        return {MultiviewRefinementMode::LidarGeometryOnly, MultiviewRefinementMode::LidarPlusTextureAverage,
                MultiviewRefinementMode::JointLidarVisualFixedPose, MultiviewRefinementMode::JointLidarVisualLocalPose};
    }
    if (mode == "A") return {MultiviewRefinementMode::LidarGeometryOnly};
    if (mode == "B") return {MultiviewRefinementMode::LidarPlusTextureAverage};
    if (mode == "C") return {MultiviewRefinementMode::JointLidarVisualFixedPose};
    return {MultiviewRefinementMode::JointLidarVisualLocalPose};
}

struct EvalPose {
    Eigen::Isometry3d T_W_I = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d T_C_W = Eigen::Isometry3d::Identity();
};

// 按位姿源计算评测位姿：online 直接取帧位姿；ref 由 TUM 插值 T_W_I_ref 并反推 T_C_W_ref。
inline EvalPose eval_pose_for(const ObservationFrameRecord &frame, bool use_ref, const std::vector<TumPose> &tum) {
    if (!use_ref) return {frame.T_W_I, frame.T_C_W};
    const Eigen::Isometry3d T_W_I_ref = interpolate_pose(tum, static_cast<double>(frame.stamp_ns) * 1e-9);
    const Eigen::Isometry3d T_C_I = frame.T_C_W * frame.T_W_I;
    return {T_W_I_ref, T_C_I * T_W_I_ref.inverse()};
}

// 按评测前表面观测计数分桶：<=1、2、3~4、5~9、>=10。
inline int bucket_index(uint64_t count) {
    if (count <= 1) return 0;
    if (count == 2) return 1;
    if (count <= 4) return 2;
    if (count <= 9) return 3;
    return 4;
}

struct ProbeStats {
    uint64_t lidar_total = 0, lidar_matched = 0, visual_total = 0, visual_matched = 0;
    double lidar_abs = 0.0, lidar_sq = 0.0, lidar_nis = 0.0, lidar_capped = 0.0;
    double visual_rmse = 0.0, visual_zncc = 0.0, visual_nis = 0.0, visual_capped = 0.0;
    double pixel_sq = 0.0;
    uint64_t pixel_count = 0;
    uint64_t events = 0, valid_events = 0, normal_samples = 0;
    double normal_deg = 0.0;
    ProbeStats &operator+=(const ProbeStats &other) {
        lidar_total += other.lidar_total; lidar_matched += other.lidar_matched;
        visual_total += other.visual_total; visual_matched += other.visual_matched;
        lidar_abs += other.lidar_abs; lidar_sq += other.lidar_sq;
        lidar_nis += other.lidar_nis; lidar_capped += other.lidar_capped;
        visual_rmse += other.visual_rmse; visual_zncc += other.visual_zncc;
        visual_nis += other.visual_nis; visual_capped += other.visual_capped;
        pixel_sq += other.pixel_sq; pixel_count += other.pixel_count;
        events += other.events; valid_events += other.valid_events;
        normal_samples += other.normal_samples; normal_deg += other.normal_deg;
        return *this;
    }
};

struct Derived {
    double lidar_coverage_pct = 0.0, lidar_mae_mm = 0.0, lidar_rmse_mm = 0.0, lidar_nis_mean = 0.0;
    double visual_coverage_pct = 0.0, visual_photometric_rmse = 0.0, visual_pixel_rmse = 0.0;
    double visual_mean_zncc = 0.0, visual_nis_mean = 0.0, valid_completeness_pct = 0.0;
    double e_prediction_joint = 0.0, normal_convergence_deg = 0.0;
};

// 由原始累计量推导覆盖率、MAE/RMSE、NIS、有效完整率与联合留出损失 E。
inline Derived derive(const ProbeStats &s) {
    Derived d;
    if (s.lidar_total > 0) d.lidar_coverage_pct = 100.0 * static_cast<double>(s.lidar_matched) / static_cast<double>(s.lidar_total);
    if (s.lidar_matched > 0) {
        const double count = static_cast<double>(s.lidar_matched);
        d.lidar_mae_mm = 1000.0 * s.lidar_abs / count;
        d.lidar_rmse_mm = 1000.0 * std::sqrt(s.lidar_sq / count);
        d.lidar_nis_mean = s.lidar_nis / count;
    }
    if (s.visual_total > 0) d.visual_coverage_pct = 100.0 * static_cast<double>(s.visual_matched) / static_cast<double>(s.visual_total);
    if (s.visual_matched > 0) {
        const double count = static_cast<double>(s.visual_matched);
        d.visual_photometric_rmse = s.visual_rmse / count;
        d.visual_mean_zncc = s.visual_zncc / count;
        d.visual_nis_mean = s.visual_nis / count;
    }
    if (s.pixel_count > 0) d.visual_pixel_rmse = std::sqrt(s.pixel_sq / static_cast<double>(s.pixel_count));
    if (s.events > 0) d.valid_completeness_pct = 100.0 * static_cast<double>(s.valid_events) / static_cast<double>(s.events);
    const uint64_t total = s.lidar_total + s.visual_total;
    if (total > 0) {
        const uint64_t unmatched = (s.lidar_total - s.lidar_matched) + (s.visual_total - s.visual_matched);
        d.e_prediction_joint = (s.lidar_capped + s.visual_capped + kUnmatchedPenalty * static_cast<double>(unmatched)) /
                               static_cast<double>(total);
    }
    if (s.normal_samples > 0) d.normal_convergence_deg = s.normal_deg / static_cast<double>(s.normal_samples);
    return d;
}

// 空桶由计数和零占位共同表示，非有限值则说明计算失败，不能作为零误差发布。
inline double finite_metric(double value) {
    if (!std::isfinite(value)) throw std::runtime_error("评测指标出现非有限值");
    return value;
}

inline void write_number(std::ostream &out, double value) {
    if (finite_metric(value) == 0.0) out << "0.0";
    else out << value;
}

// 写出单个重访桶对象；计数键与数值键与 Python 契约保持一致。
inline void write_bucket(std::ostream &out, const ProbeStats &stats) {
    const Derived d = derive(stats);
    out << "{\"lidar_total\":" << stats.lidar_total
        << ",\"lidar_matched\":" << stats.lidar_matched
        << ",\"visual_total\":" << stats.visual_total
        << ",\"visual_matched\":" << stats.visual_matched;
    out << ",\"lidar_mae_mm\":"; write_number(out, d.lidar_mae_mm);
    out << ",\"lidar_rmse_mm\":"; write_number(out, d.lidar_rmse_mm);
    out << ",\"visual_photometric_rmse\":"; write_number(out, d.visual_photometric_rmse);
    out << ",\"visual_mean_zncc\":"; write_number(out, d.visual_mean_zncc);
    out << ",\"valid_completeness_pct\":"; write_number(out, d.valid_completeness_pct);
    out << ",\"e_prediction_joint\":"; write_number(out, d.e_prediction_joint);
    out << ",\"normal_convergence_deg\":"; write_number(out, d.normal_convergence_deg);
    out << ",\"normal_samples\":" << stats.normal_samples
        << ",\"observation_events\":" << stats.events << "}";
}

} // 命名空间 embodied_navigation::unified_map::eval_tool
