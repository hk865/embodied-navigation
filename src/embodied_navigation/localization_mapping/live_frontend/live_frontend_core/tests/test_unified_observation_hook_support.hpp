#pragma once
// 统一表面观测 Hook 单测公共支撑头：公共断言、临时目录、摘要 JSON 读取与 schema 校验、
// 等待工具、在线可逆地图表面夹具、去畸变参考下采样与 VIO 视觉夹具。
// 全部在头文件中以 inline 实现，仅由 test_unified_observation_hook.cpp 包含，不改变 CMake 目标。
#include "unified_observation_hook.hpp"

#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"
#include "embodied_navigation/unified_map_core/surface_observation.hpp"
#include "vikit/pinhole_camera.h"
#include "vio.h"
#include "visual_point.h"
#include "voxel_map.h"

#include <nlohmann/json.hpp>
#include <opencv2/core.hpp>

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <sstream>
#include <stdexcept>
#include <string>
#include <system_error>
#include <thread>
#include <unistd.h>
#include <utility>
#include <vector>

namespace hook_test {

// 与前端体素图/持久表面编码一致的体素边长（米）。
inline constexpr double kSurfaceVoxelSizeM = 0.5;
// 临时目录前缀：仅用于隔离并行测试进程产生的目录。
inline constexpr const char *kTempDirPrefix = "unified_obs_hook_test_";

using embodied_navigation::live_frontend::UnifiedObservationHookOptions;
using embodied_navigation::live_frontend::UnifiedObservationPipelineHook;
using embodied_navigation::unified_map::FusedSurfaceEstimate;
using embodied_navigation::unified_map::KeyframeObservationBatch;
using embodied_navigation::unified_map::LifecycleState;
using embodied_navigation::unified_map::ObservationFrameRecord;
using embodied_navigation::unified_map::ObservationStreamReader;
using embodied_navigation::unified_map::RawRayEvidence;
using embodied_navigation::unified_map::UnifiedReversibleMap;

// 断言为真；失败抛出异常，由 main 统一收集并转为非零退出码。
inline void require(bool condition, const std::string &message) {
    if (!condition) throw std::runtime_error(message);
}

// 断言无符号计数精确相等，失败信息同时打印期望值与实际值。
inline void require_eq_u64(uint64_t actual, uint64_t expected, const std::string &message) {
    if (actual != expected) {
        throw std::runtime_error(message + "：期望 " + std::to_string(expected) + "，实际 " +
                                 std::to_string(actual));
    }
}

// 断言浮点值在绝对误差容差内。
inline void require_near(double actual, double expected, double tolerance,
                         const std::string &message) {
    if (!(std::abs(actual - expected) <= tolerance)) {
        throw std::runtime_error(message + "：期望 " + std::to_string(expected) + "，实际 " +
                                 std::to_string(actual));
    }
}

// 断言调用抛出指定异常基类的子类。
template <typename Exception, typename Function>
inline void require_throws(Function &&function, const std::string &message) {
    bool caught = false;
    try {
        function();
    } catch (const Exception &) {
        caught = true;
    }
    require(caught, message);
}

// 断言文本中包含指定片段，用于核对磁盘摘要原始 JSON 的真实布尔取值。
inline void require_contains(const std::string &text, const std::string &needle,
                             const std::string &message) {
    if (text.find(needle) == std::string::npos) {
        throw std::runtime_error(message + "：未找到片段 " + needle);
    }
}

// 测试专用临时目录：按进程号与稳态时钟唯一命名，析构时递归清理。
class TempDir {
  public:
    TempDir() {
        const auto stamp = std::chrono::steady_clock::now().time_since_epoch().count();
        path_ = std::filesystem::temp_directory_path() /
                (std::string(kTempDirPrefix) +
                 std::to_string(static_cast<long long>(::getpid())) + "_" +
                 std::to_string(stamp));
        std::filesystem::create_directories(path_);
    }
    ~TempDir() {
        std::error_code ignored;
        std::filesystem::remove_all(path_, ignored);
    }
    TempDir(const TempDir &) = delete;
    TempDir &operator=(const TempDir &) = delete;
    const std::filesystem::path &path() const { return path_; }

  private:
    std::filesystem::path path_;
};

// 读取文件全部字节（二进制模式），供摘要 JSON 解析与观测流字节检查复用。
inline std::string read_file_bytes(const std::filesystem::path &path) {
    std::ifstream input(path, std::ios::binary);
    require(input.is_open(), "无法打开文件用于读取: " + path.string());
    std::ostringstream buffer;
    buffer << input.rdbuf();
    return buffer.str();
}

// 以截断方式写入文本文件。
inline void write_text_file(const std::filesystem::path &path, const std::string &content) {
    std::ofstream output(path, std::ios::binary | std::ios::trunc);
    require(output.is_open(), "无法打开文件用于写入: " + path.string());
    output << content;
    output.flush();
    require(output.good(), "写入文件失败: " + path.string());
}

// 读取并解析 JSON 摘要文件，解析失败时补充文件路径便于定位。
inline nlohmann::json read_summary_json(const std::filesystem::path &path) {
    const std::string text = read_file_bytes(path);
    try {
        return nlohmann::json::parse(text);
    } catch (const std::exception &error) {
        throw std::runtime_error("摘要 JSON 解析失败(" + path.string() + "): " + error.what());
    }
}

// 断言摘要对象包含指定字段。
inline void require_field(const nlohmann::json &summary, const char *key) {
    require(summary.is_object(), "摘要根节点应为 JSON 对象");
    require(summary.contains(key), std::string("摘要缺少契约字段: ") + key);
}

// 读取布尔字段并校验类型。
inline bool json_bool(const nlohmann::json &summary, const char *key) {
    require_field(summary, key);
    require(summary[key].is_boolean(), std::string("摘要字段应为布尔值: ") + key);
    return summary[key].get<bool>();
}

// 读取字符串字段并校验类型。
inline std::string json_str(const nlohmann::json &summary, const char *key) {
    require_field(summary, key);
    require(summary[key].is_string(), std::string("摘要字段应为字符串: ") + key);
    return summary[key].get<std::string>();
}

// 读取非负整数字段并校验类型。
inline uint64_t json_u64(const nlohmann::json &summary, const char *key) {
    require_field(summary, key);
    require(summary[key].is_number_integer() && !summary[key].is_number_float(),
            std::string("摘要字段应为整数: ") + key);
    const int64_t signed_value = summary[key].get<int64_t>();
    require(signed_value >= 0, std::string("摘要计数字段不应为负: ") + key);
    return static_cast<uint64_t>(signed_value);
}

// 断言摘要布尔字段等于期望值，统一输出出错键名与场景上下文。
inline void require_summary_bool(const nlohmann::json &summary, const char *key, bool expected,
                                 const std::string &context) {
    const bool actual = json_bool(summary, key);
    if (actual != expected) {
        throw std::runtime_error(context + "：摘要字段 " + key +
                                 (expected ? " 应为 true" : " 应为 false"));
    }
}

// 断言摘要无符号整数字段等于期望值。
inline void require_summary_u64(const nlohmann::json &summary, const char *key, uint64_t expected,
                                const std::string &context) {
    require_eq_u64(json_u64(summary, key), expected, context + "：" + key);
}

// 校验最终摘要包含契约要求的最小字段集合、嵌套结构与基本类型。
inline void require_final_summary_schema(const nlohmann::json &summary) {
    static const char *const kStringFields[] = {"stream_path", "worker_error"};
    static const char *const kBoolFields[] = {"in_progress", "summary_ok", "flush_ok",
                                              "worker_failed",
                                              "retired_unique_tracking_capped"};
    static const char *const kCountFields[] = {
        "calibration_revision",
        "frames_observed",
        "frames_enqueued",
        "frames_committed",
        "frames_aborted",
        "frames_rejected_or_failed",
        "frames_rejected",
        "frames_worker_failed",
        "frames_unconsumed",
        "stream_frames_written",
        "foreground_retired_notifications_total",
        "foreground_retired_delivered_total",
        "foreground_retired_pending_at_exit",
        "foreground_retired_unique_surfaces",
        "retired_surface_ids_total",
        "ledger_retired_events_total",
        "ledger_retired_unique_surfaces",
        "retired_events_total",
        "unique_retired_surface_ids",
        "frames_with_camera",
        "lidar_points_total",
        "dynamic_points_total",
        "visual_patches_total",
        "visual_patches_bound_total",
        "rays_total",
        "free_rays_total",
        "bound_visual_points_total",
        "retired_visual_points_total",
    };
    require(summary.is_object(), "最终摘要根节点应为 JSON 对象");
    for (const char *key : kStringFields) {
        require_field(summary, key);
        require(summary[key].is_string(), std::string("摘要字段应为字符串: ") + key);
    }
    for (const char *key : kBoolFields) {
        (void)json_bool(summary, key);
    }
    for (const char *key : kCountFields) {
        (void)json_u64(summary, key);
    }
    require_field(summary, "persistent_surface_id_pct");
    require(summary["persistent_surface_id_pct"].is_number(),
            "persistent_surface_id_pct 应为数值");
    require_field(summary, "ledger_lifecycle");
    require(summary["ledger_lifecycle"].is_object(), "ledger_lifecycle 应为对象");
    for (const char *key :
         {"keyframes", "candidate", "active", "verified", "disputed", "archived"}) {
        require(summary["ledger_lifecycle"].contains(key),
                std::string("ledger_lifecycle 缺少字段: ") + key);
        require(summary["ledger_lifecycle"][key].is_number_integer() &&
                    !summary["ledger_lifecycle"][key].is_number_float(),
                std::string("ledger_lifecycle 字段应为整数: ") + key);
    }
}

// 断言进行中占位摘要的四个核心状态字段：绝不残留旧的 summary_ok:true 或 flush_ok:true。
inline void require_in_progress_summary(const nlohmann::json &summary,
                                        const std::string &context) {
    require_final_summary_schema(summary);
    require_summary_bool(summary, "in_progress", true, context);
    require_summary_bool(summary, "summary_ok", false, context);
    require_summary_bool(summary, "flush_ok", false, context);
    require_summary_bool(summary, "worker_failed", false, context);
}

// 断言观测流收尾失败后的最终摘要真实记录失败，绝不出现假成功。
inline void require_stream_failure_summary(const std::filesystem::path &summary_path,
                                           const std::string &context) {
    const auto summary = read_summary_json(summary_path);
    require_final_summary_schema(summary);
    require_summary_bool(summary, "in_progress", false, context);
    require_summary_bool(summary, "summary_ok", true, context);
    require_summary_bool(summary, "flush_ok", false, context);
    require_summary_bool(summary, "worker_failed", true, context);
    require(!json_str(summary, "worker_error").empty(),
            context + "：失败摘要 worker_error 必须非空");
    const std::string raw = read_file_bytes(summary_path);
    require_contains(raw, "\"in_progress\": false",
                     context + "：摘要原文 in_progress 必须为 false");
    require_contains(raw, "\"summary_ok\": true",
                     context + "：摘要原文 summary_ok 必须为 true");
    require_contains(raw, "\"flush_ok\": false",
                     context + "：摘要原文 flush_ok 必须为 false");
    require_contains(raw, "\"worker_failed\": true",
                     context + "：摘要原文 worker_failed 必须为 true");
}

// 校验最终摘要中的帧守恒关系：observed == aborted + rejected_or_failed + written。
inline void require_summary_frame_conservation(const nlohmann::json &summary,
                                               const std::string &context) {
    const uint64_t observed = json_u64(summary, "frames_observed");
    const uint64_t written = json_u64(summary, "stream_frames_written");
    const uint64_t aborted = json_u64(summary, "frames_aborted");
    const uint64_t rejected_or_failed = json_u64(summary, "frames_rejected_or_failed");
    require(observed == aborted + rejected_or_failed + written,
            context + "：帧数必须守恒 observed == aborted + rejected_or_failed + written");
    require_eq_u64(rejected_or_failed,
                   json_u64(summary, "frames_rejected") +
                       json_u64(summary, "frames_worker_failed") +
                       json_u64(summary, "frames_unconsumed"),
                   context + "：rejected_or_failed 应等于 rejected + worker_failed + unconsumed");
    require_eq_u64(json_u64(summary, "frames_committed"), written,
                   context + "：frames_committed 应等于 stream_frames_written");
}

// 轮询等待条件成立，以 1 ms 间隔避免忙等；超时后返回条件的最终真假值。
template <typename Predicate, typename Duration>
inline bool wait_until(Predicate &&predicate, Duration timeout) {
    const auto deadline = std::chrono::steady_clock::now() + timeout;
    while (std::chrono::steady_clock::now() < deadline) {
        if (predicate()) return true;
        std::this_thread::sleep_for(std::chrono::milliseconds(1));
    }
    return predicate();
}

// 单个在线平面表面规格：surface_id、世界系中心与 Identity 位姿下的共面输入点。
struct OnlinePlaneSurface {
    uint64_t surface_id = 0;
    Eigen::Vector3d center_W = Eigen::Vector3d::Zero();
    std::vector<Eigen::Vector3d> points_I;
};

// 在给定中心绕 z 轴生成 8 个半径 0.1 m 的对称共面点，保证法向为 ±Z 且特征谱非退化。
inline std::vector<Eigen::Vector3d> make_coplanar_plane_points(const Eigen::Vector3d &center,
                                                               double radius = 0.1) {
    const double diag = radius / std::sqrt(2.0);
    std::vector<Eigen::Vector3d> points;
    points.reserve(8);
    points.emplace_back(center.x() + radius, center.y(), center.z());
    points.emplace_back(center.x() - radius, center.y(), center.z());
    points.emplace_back(center.x(), center.y() + radius, center.z());
    points.emplace_back(center.x(), center.y() - radius, center.z());
    points.emplace_back(center.x() + diag, center.y() + diag, center.z());
    points.emplace_back(center.x() - diag, center.y() - diag, center.z());
    points.emplace_back(center.x() + diag, center.y() - diag, center.z());
    points.emplace_back(center.x() - diag, center.y() + diag, center.z());
    return points;
}

// 按中心构造在线平面表面规格：SurfaceId 与 hook 一致地按 0.5 m 体素步长编码。
inline OnlinePlaneSurface make_online_plane_surface(const Eigen::Vector3d &center,
                                                    double radius = 0.1) {
    OnlinePlaneSurface surface;
    surface.center_W = center;
    surface.points_I = make_coplanar_plane_points(center, radius);
    surface.surface_id = UnifiedReversibleMap::pack_grid_surface_id(center, kSurfaceVoxelSizeM);
    return surface;
}

// 批量构造在线平面表面规格。
inline std::vector<OnlinePlaneSurface>
make_online_plane_surfaces(const std::vector<Eigen::Vector3d> &centers, double radius = 0.1) {
    std::vector<OnlinePlaneSurface> surfaces;
    surfaces.reserve(centers.size());
    for (const auto &center : centers) surfaces.push_back(make_online_plane_surface(center, radius));
    return surfaces;
}

// 生成 200 个互不重叠体素的平面中心：c_i=(i+0.75, 0.75, 0.75)。
inline std::vector<Eigen::Vector3d> make_retired_surface_centers(size_t count) {
    std::vector<Eigen::Vector3d> centers;
    centers.reserve(count);
    for (size_t i = 0; i < count; ++i) {
        centers.emplace_back(static_cast<double>(i) + 0.75, 0.75, 0.75);
    }
    return centers;
}

// 构造世界系为 Identity 位姿、标定版本为 1 的在线地图观测批次骨架。
inline KeyframeObservationBatch make_identity_batch(uint64_t keyframe_id, int64_t stamp_ns) {
    KeyframeObservationBatch batch;
    batch.keyframe_id = keyframe_id;
    batch.stamp_ns = stamp_ns;
    batch.T_W_I = Eigen::Isometry3d::Identity();
    batch.pose_valid = true;
    batch.extrinsic_valid = true;
    batch.calibration_revision = 1;
    return batch;
}

// 为每个平面对应生成一条竖直穿空射线：从 (cx, cy, 0) 射向 (cx, cy, 3)。
inline std::vector<RawRayEvidence>
make_free_rays_for_surfaces(const std::vector<OnlinePlaneSurface> &surfaces,
                            uint64_t keyframe_id, int64_t stamp_ns) {
    std::vector<RawRayEvidence> rays;
    rays.reserve(surfaces.size());
    for (const auto &surface : surfaces) {
        RawRayEvidence ray;
        ray.keyframe_id = keyframe_id;
        ray.surface_id = surface.surface_id;
        ray.stamp_ns = stamp_ns;
        ray.origin_I = Eigen::Vector3d(surface.center_W.x(), surface.center_W.y(), 0.0);
        ray.hit_point_I = Eigen::Vector3d(surface.center_W.x(), surface.center_W.y(), 3.0);
        ray.is_hit = false;
        ray.pose_valid = true;
        ray.extrinsic_valid = true;
        ray.in_fov = true;
        ray.calibration_revision = 1;
        rays.push_back(ray);
    }
    return rays;
}

// 把一组平面命中簇作为一次关键帧写入在线地图。
inline void append_hit_batch(UnifiedReversibleMap &online_map, uint64_t keyframe_id,
                             int64_t stamp_ns,
                             const std::vector<OnlinePlaneSurface> &surfaces) {
    KeyframeObservationBatch batch = make_identity_batch(keyframe_id, stamp_ns);
    batch.lidar_clusters.reserve(surfaces.size());
    for (const auto &surface : surfaces) {
        KeyframeObservationBatch::SurfacePointsI cluster;
        cluster.surface_id = surface.surface_id;
        cluster.static_prior = 1.0;
        cluster.points_I = surface.points_I;
        batch.lidar_clusters.push_back(std::move(cluster));
    }
    require(online_map.ingest_keyframe(batch), "在线地图命中批次入库应成功");
}

// 把一组自由穿空射线作为一次关键帧写入在线地图。
inline void append_free_ray_batch(UnifiedReversibleMap &online_map, uint64_t keyframe_id,
                                  int64_t stamp_ns,
                                  const std::vector<OnlinePlaneSurface> &surfaces) {
    KeyframeObservationBatch batch = make_identity_batch(keyframe_id, stamp_ns);
    batch.rays = make_free_rays_for_surfaces(surfaces, keyframe_id, stamp_ns);
    require(online_map.ingest_keyframe(batch), "在线地图自由射线批次入库应成功");
}

// 三次命中并使时间跨度达到 0.5 s 门限，把一组在线表面推进到 Verified。
inline void advance_online_surfaces_to_verified(UnifiedReversibleMap &online_map,
                                                const std::vector<OnlinePlaneSurface> &surfaces,
                                                uint64_t first_keyframe_id,
                                                int64_t first_stamp_ns,
                                                int64_t hit_step_ns = 1'000'000'000) {
    for (int hit = 0; hit < 3; ++hit) {
        append_hit_batch(online_map, first_keyframe_id + static_cast<uint64_t>(hit),
                         first_stamp_ns + static_cast<int64_t>(hit) * hit_step_ns, surfaces);
    }
    for (const auto &surface : surfaces) {
        const auto estimate = online_map.get_surface(surface.surface_id);
        require(estimate.has_value() && estimate->state == LifecycleState::Verified,
                "三次命中且时间跨度达标后在线表面应进入 Verified");
    }
}

// 先三次命中进入 Verified，再追加一条自由穿空射线把一组表面推进到 Disputed。
inline void advance_online_surfaces_to_disputed(UnifiedReversibleMap &online_map,
                                                const std::vector<OnlinePlaneSurface> &surfaces,
                                                uint64_t first_keyframe_id,
                                                int64_t first_stamp_ns,
                                                int64_t hit_step_ns = 1'000'000'000) {
    advance_online_surfaces_to_verified(online_map, surfaces, first_keyframe_id, first_stamp_ns,
                                        hit_step_ns);
    append_free_ray_batch(online_map, first_keyframe_id + 3,
                          first_stamp_ns + 3 * hit_step_ns, surfaces);
    for (const auto &surface : surfaces) {
        const auto estimate = online_map.get_surface(surface.surface_id);
        require(estimate.has_value() && estimate->state == LifecycleState::Disputed,
                "自由穿空射线采纳后在线表面应进入 Disputed");
    }
}

// 用每个表面的全部共面输入点生成 VoxelMapManager.static_pv_list_（Identity 位姿下点即世界系点）。
// 每帧每面必须提供 >=5 个点，否则台账侧 Cluster10d::eigen_geometry(5) 判平面无效，
// 自由穿空射线不会触发 Disputed 退役事件。
inline std::vector<pointWithVar>
make_static_pv_list(const std::vector<OnlinePlaneSurface> &surfaces) {
    std::vector<pointWithVar> pv_list;
    size_t total_points = 0;
    for (const auto &surface : surfaces) total_points += surface.points_I.size();
    pv_list.reserve(total_points);
    for (const auto &surface : surfaces) {
        for (const auto &point_I : surface.points_I) {
            pointWithVar pv;
            pv.point_w = point_I;
            pv_list.push_back(pv);
        }
    }
    return pv_list;
}

// 去畸变用例的 VIO 夹具：持有单个 VisualPoint 与 VIOManager，并绑定可控相机参数。
// 成员声明顺序保证 VIOManager 先于 VisualPoint 析构；调用方须在夹具之后销毁 Hook。
struct VioVisualFixture {
    VisualPoint point;
    VIOManager vio;

    VioVisualFixture(vk::AbstractCamera &camera, const cv::Mat &gray, double fx, double fy,
                     double cx, double cy)
        : point(Eigen::Vector3d(0.0, 0.0, 2.0)) {
        point.surface_id_ = embodied_navigation::unified_map::encode_surface_id_from_point(point.pos_);
        point.normal_ = Eigen::Vector3d::UnitZ();
        vio.exposure_estimate_en = false;
        vio.fx = fx;
        vio.fy = fy;
        vio.cx = cx;
        vio.cy = cy;
        vio.cam = &camera;
        vio.pinhole_cam = dynamic_cast<vk::PinholeCamera *>(&camera);
        vio.Rci = Eigen::Matrix3d::Identity();
        vio.Pci = Eigen::Vector3d::Zero();
        vio.img_point_cov = 1.0;
        vio.bound_visual_points_total_ = 0;
        vio.visual_submap = new SubSparseMap;
        vio.visual_submap->voxel_points.push_back(&point);
        vio.img_cp = gray.clone();
        vio.new_frame_.reset();
    }
};

// 构造 64x64 高对比 2x2 棋盘叠加确定性微扰灰度图，放大去畸变与直通差异。
inline cv::Mat make_distortion_test_image() {
    constexpr int kSide = 64;
    cv::Mat gray(kSide, kSide, CV_8UC1);
    for (int y = 0; y < kSide; ++y) {
        for (int x = 0; x < kSide; ++x) {
            const int base = (((x / 2) + (y / 2)) % 2 == 0) ? 235 : 20;
            const int jitter = ((x * 37 + y * 73 + x * y * 11) % 21) - 10;
            gray.at<uchar>(y, x) = static_cast<uchar>(std::clamp(base + jitter, 0, 255));
        }
    }
    return gray;
}

// 与 hook 一致的 2x2 盒均值下采样参考实现（输出 float，每像素为原图 2x2 和乘以 0.25）。
inline std::vector<float> reference_downsample_2x(const cv::Mat &gray) {
    require(!gray.empty() && gray.type() == CV_8UC1, "参考下采样输入必须为 8 位单通道灰度图");
    const int width = gray.cols / 2;
    const int height = gray.rows / 2;
    require(width >= 4 && height >= 4, "参考下采样输入尺寸过小");
    std::vector<float> out(static_cast<size_t>(width) * static_cast<size_t>(height));
    for (int y = 0; y < height; ++y) {
        const uchar *row0 = gray.ptr<uchar>(2 * y);
        const uchar *row1 = gray.ptr<uchar>(2 * y + 1);
        for (int x = 0; x < width; ++x) {
            const double sum = static_cast<double>(row0[2 * x]) + row0[2 * x + 1] +
                               row1[2 * x] + row1[2 * x + 1];
            out[static_cast<size_t>(y) * width + x] = static_cast<float>(0.25 * sum);
        }
    }
    return out;
}

// 两幅浮点灰度图的逐像素差异统计：超过容差的像素数与最大绝对差。
struct ImageDiffStats {
    size_t differing_pixels = 0;
    double max_abs_diff = 0.0;
};

// 逐像素比较 actual 与 expected，统计绝对差超过 tolerance 的像素数与最大绝对差。
inline ImageDiffStats diff_images(const std::vector<float> &actual,
                                  const std::vector<float> &expected, double tolerance) {
    require(actual.size() == expected.size(), "逐像素图像比较要求像素总数一致");
    ImageDiffStats stats;
    for (size_t i = 0; i < actual.size(); ++i) {
        const double diff =
            std::abs(static_cast<double>(actual[i]) - static_cast<double>(expected[i]));
        if (diff > tolerance) ++stats.differing_pixels;
        stats.max_abs_diff = std::max(stats.max_abs_diff, diff);
    }
    return stats;
}

// 场景 6 通用流程：构造带流尾/关闭故障注入选项的 Hook，提交并等待 1 帧写出后显式 finalize，
// 断言失败传播、摘要真实反映失败、二次 finalize 幂等，以及析构后摘要与观测流保持不变。
inline void run_stream_failure_finalize_case(const std::string &context,
                                             const std::string &stream_file_name,
                                             UnifiedObservationHookOptions options) {
    TempDir temp_dir;
    const std::filesystem::path stream_path = temp_dir.path() / stream_file_name;
    const std::filesystem::path summary_path(stream_path.string() + ".summary.json");
    std::string summary_after_finalize;
    std::string stream_after_finalize;
    {
        auto hook = std::make_unique<UnifiedObservationPipelineHook>(stream_path.string(), 1,
                                                                     std::move(options));
        VoxelMapManager voxel_map;
        StatesGroup state;
        state.inv_expo_time = 1.0;
        hook->on_post_lio_surfaces(1, 0, 1000000, state, voxel_map, PointCloudXYZI::Ptr());
        hook->on_keyframe_committed(1, 0, 1000000, false, state, voxel_map, nullptr);
        require(wait_until([&] { return hook->frames_committed() == 1; }, std::chrono::seconds(5)),
                context + "：观测帧应在 5 秒内写出");
        std::string err;
        require(!hook->finalize(&err), context + "：显式 finalize 必须返回 false");
        require(!err.empty(), context + "：finalize 必须返回非空错误原因");
        require(!hook->flush_ok(), context + "：flush_ok() 必须为 false");
        require(hook->worker_failed(), context + "：worker_failed() 必须为 true");
        require(hook->summary_ok(),
                context + "：最终摘要原子发布成功时 summary_ok() 必须为 true");
        require_eq_u64(hook->frames_committed(), 1, context + "：已写帧数");
        require_eq_u64(hook->frames_rejected_or_failed(), 0, context + "：帧拒绝/失败数");
        require_stream_failure_summary(summary_path, context);
        summary_after_finalize = read_file_bytes(summary_path);
        stream_after_finalize = read_file_bytes(stream_path);
        const auto summary = read_summary_json(summary_path);
        require_summary_u64(summary, "frames_observed", 1, context);
        require_summary_u64(summary, "frames_committed", 1, context);
        require_summary_u64(summary, "stream_frames_written", 1, context);
        require_summary_u64(summary, "frames_rejected_or_failed", 0, context);
        require_summary_frame_conservation(summary, context);
        // 二次 finalize 幂等：不重复触发故障钩子，也不改写摘要或观测流。
        std::string err2;
        require(!hook->finalize(&err2), context + "：二次 finalize 必须幂等返回 false");
        require(!err2.empty(), context + "：二次 finalize 必须返回非空错误原因");
        require(read_file_bytes(summary_path) == summary_after_finalize,
                context + "：二次 finalize 不得改写摘要");
        require(read_file_bytes(stream_path) == stream_after_finalize,
                context + "：二次 finalize 不得改写观测流");
    }
    require(read_file_bytes(summary_path) == summary_after_finalize,
            context + "：析构后摘要必须保持不变");
    require(read_file_bytes(stream_path) == stream_after_finalize,
            context + "：析构后观测流必须保持不变");
}

// 断言正常收尾最终摘要成功并满足帧守恒，返回解析后的 JSON 供场景追加字段校验。
inline nlohmann::json require_success_summary(const std::filesystem::path &summary_path,
                                              uint64_t expected_frames,
                                              const std::string &context) {
    const auto summary = read_summary_json(summary_path);
    require_final_summary_schema(summary);
    require_summary_bool(summary, "in_progress", false, context);
    require_summary_bool(summary, "summary_ok", true, context);
    require_summary_bool(summary, "flush_ok", true, context);
    require_summary_bool(summary, "worker_failed", false, context);
    require_summary_u64(summary, "frames_observed", expected_frames, context);
    require_summary_u64(summary, "frames_committed", expected_frames, context);
    require_summary_u64(summary, "stream_frames_written", expected_frames, context);
    require_summary_u64(summary, "frames_aborted", 0, context);
    require_summary_u64(summary, "frames_rejected_or_failed", 0, context);
    require_summary_frame_conservation(summary, context);
    return summary;
}

// 有界退役与跨代重置场景的最终摘要与观测流契约断言：201 下发 + 1 挂起、两侧集合 <=16、帧数守恒。
inline void require_bounded_retired_summary(const std::filesystem::path &summary_path,
                                            const std::filesystem::path &stream_path) {
    const std::string context = "有界退役场景";
    const auto summary = read_summary_json(summary_path);
    require_final_summary_schema(summary);
    require_summary_bool(summary, "in_progress", false, context);
    require_summary_bool(summary, "summary_ok", true, context);
    require_summary_bool(summary, "flush_ok", true, context);
    require_summary_bool(summary, "worker_failed", false, context);
    require_summary_u64(summary, "frames_observed", 6, context);
    require_summary_u64(summary, "frames_enqueued", 3, context);
    require_summary_u64(summary, "frames_committed", 3, context);
    require_summary_u64(summary, "stream_frames_written", 3, context);
    require_summary_u64(summary, "frames_aborted", 3, context);
    require_summary_u64(summary, "frames_rejected_or_failed", 0, context);
    require_summary_u64(summary, "frames_rejected", 0, context);
    require_summary_u64(summary, "frames_worker_failed", 0, context);
    require_summary_u64(summary, "frames_unconsumed", 0, context);
    require_summary_frame_conservation(summary, context);
    require_summary_u64(summary, "foreground_retired_delivered_total", 201, context);
    require_summary_u64(summary, "foreground_retired_pending_at_exit", 1, context);
    require_summary_bool(summary, "retired_unique_tracking_capped", true, context);
    const uint64_t delivered_total = json_u64(summary, "foreground_retired_delivered_total");
    const uint64_t pending_at_exit = json_u64(summary, "foreground_retired_pending_at_exit");
    require_summary_u64(summary, "foreground_retired_notifications_total",
                        delivered_total + pending_at_exit, context);
    require_summary_u64(summary, "retired_surface_ids_total", delivered_total + pending_at_exit,
                        context);
    require(json_u64(summary, "foreground_retired_unique_surfaces") <= 16,
            "foreground_retired_unique_surfaces 必须不超过 16");
    require(json_u64(summary, "ledger_retired_unique_surfaces") <= 16,
            "ledger_retired_unique_surfaces 必须不超过 16");
    require_eq_u64(json_u64(summary, "ledger_retired_unique_surfaces"), 16,
                   "200 个台账退役事件应把台账去重集合裁剪并填满到 16");
    require_eq_u64(json_u64(summary, "ledger_retired_events_total"), 200,
                   "台账退役事件总数应等于 200");
    const uint64_t unique_retired = json_u64(summary, "unique_retired_surface_ids");
    require(unique_retired >= 16 && unique_retired <= 32,
            "两个容量 16 的有界集合并集规模应在 16..32 之间");
    require_eq_u64(static_cast<uint64_t>(summary["ledger_lifecycle"]["keyframes"].get<int64_t>()), 3,
                   "台账应记录 3 个关键帧");
    require_eq_u64(static_cast<uint64_t>(summary["ledger_lifecycle"]["disputed"].get<int64_t>()), 200,
                   "台账应有 200 个 Disputed 表面");
    // 观测流应完整可读且保留第 3 帧的 200 条自由穿空射线。
    const auto frames = ObservationStreamReader::load_all(stream_path.string());
    require_eq_u64(frames.size(), 3, "有界退役场景观测流应包含 3 帧");
    require_eq_u64(frames[0].scan_seq, 1, "第 1 帧 scan_seq");
    require_eq_u64(frames[1].scan_seq, 2, "第 2 帧 scan_seq");
    require_eq_u64(frames[2].scan_seq, 3, "第 3 帧 scan_seq");
    // 每帧每面 8 个共面点，200 个表面共 1600 条静态激光点。
    require_eq_u64(frames[2].lidar_points.size(), 200 * 8, "第 3 帧应保留 1600 条静态激光点");
    require_eq_u64(frames[2].rays.size(), 200, "第 3 帧应保留 200 条自由穿空射线");
    for (const auto &ray : frames[2].rays) {
        require(!ray.is_hit, "第 3 帧保留的射线应全为自由穿空射线");
    }
}

// 标定版本拒收后台故障场景的最终摘要与观测流契约断言：帧守恒、未写帧、绝不补写 UEOF。
inline void require_calibration_rejection_summary(const std::filesystem::path &summary_path,
                                                  const std::filesystem::path &stream_path,
                                                  const std::string &context) {
    const auto summary = read_summary_json(summary_path);
    require_final_summary_schema(summary);
    require_summary_bool(summary, "in_progress", false, context);
    require_summary_bool(summary, "summary_ok", true, context);
    require_summary_bool(summary, "flush_ok", false, context);
    require_summary_bool(summary, "worker_failed", true, context);
    require_summary_u64(summary, "frames_observed", 1, context);
    require_summary_u64(summary, "frames_enqueued", 1, context);
    require_summary_u64(summary, "frames_committed", 0, context);
    require_summary_u64(summary, "stream_frames_written", 0, context);
    require_summary_u64(summary, "frames_worker_failed", 1, context);
    require_summary_u64(summary, "frames_unconsumed", 0, context);
    require_summary_u64(summary, "frames_rejected_or_failed", 1, context);
    require_summary_u64(summary, "frames_rejected", 0, context);
    require_summary_u64(summary, "frames_aborted", 0, context);
    require_summary_frame_conservation(summary, context);
    // 后台故障禁止补写尾收据：观测流文件虽已创建（含文件头），但绝不包含 "UEOF"。
    require(std::filesystem::exists(stream_path), "构造期成功打开观测流后文件应存在");
    const std::string stream_bytes = read_file_bytes(stream_path);
    require(stream_bytes.find("UEOF") == std::string::npos,
            "后台账本拒收故障后不得补写 UEOF 流尾收据");
    require_throws<std::exception>(
        [&]() { (void)ObservationStreamReader::load_all(stream_path.string()); },
        "缺少 UEOF 尾收据的观测流必须被严格读取器拒绝");
}

} // 命名空间 hook_test
