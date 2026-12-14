#pragma once

#include "embodied_navigation/unified_map_core/reversible_voxel_map.hpp"
#include "embodied_navigation/unified_map_core/surface_id.hpp"

#include <Eigen/Core>
#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <ostream>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace embodied_navigation::unified_map {

// 单个视觉图像块对物理表面的观测证据，保留参考灰度块与投影几何。
struct VisualPatchObservation {
    uint64_t surface_id = 0;
    uint64_t visual_point_id = 0;
    uint64_t keyframe_id = 0;
    int64_t stamp_ns = 0;
    Eigen::Vector3d point_W = Eigen::Vector3d::Zero();
    Eigen::Vector3d normal_W = Eigen::Vector3d::UnitZ();
    Eigen::Vector2d uv_px = Eigen::Vector2d::Zero();
    Eigen::Vector2d grad_uv = Eigen::Vector2d::Zero();
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    Eigen::Isometry3d T_C_W = Eigen::Isometry3d::Identity();
    double exposure_a = 1.0;
    double exposure_b = 0.0;
    double intensity_sigma = 4.0;
    double zncc_score = 0.0;
    uint8_t patch_side = 8;
    std::vector<float> ref_patch; // 行优先 patch_side * patch_side 灰度块
};

// 单个语义类别证据条目，供能量有界地累积每表面 top-K 语义分布。
struct SemanticEvidence {
    uint16_t class_id = 0;
    float log_prob = 0.0f;
    uint32_t hits = 0;
};

// 表面重访记录：首次/最近观测时间与跨关键帧观测轮次。
struct SurfaceRevisitRecord {
    int64_t first_seen_ns = 0;
    int64_t last_seen_ns = 0;
    uint32_t observation_epochs = 0;
    uint64_t last_keyframe_id = 0;
    uint32_t free_pass_epochs = 0;
};

// 单帧多传感器观测记录，可独立流式落盘并离线因果回放。
struct ObservationFrameRecord {
    uint64_t scan_seq = 0;
    uint64_t keyframe_id = 0;
    int64_t stamp_ns = 0;
    Eigen::Isometry3d T_W_I = Eigen::Isometry3d::Identity();
    Eigen::Isometry3d T_C_W = Eigen::Isometry3d::Identity();
    double fx = 0.0;
    double fy = 0.0;
    double cx = 0.0;
    double cy = 0.0;
    bool has_camera = false;
    bool map_lidar_admitted = true; // 仅正几何建图关键帧允许把静态激光点写入地图正证据
    uint64_t calibration_revision = 1;
    double exposure_a = 1.0;
    double exposure_b = 0.0;

    struct LidarPointObs {
        uint64_t surface_id = 0;
        Eigen::Vector3d point_I = Eigen::Vector3d::Zero();
        Eigen::Vector3d point_W = Eigen::Vector3d::Zero();
        bool is_static = true;
    };
    std::vector<LidarPointObs> lidar_points;
    std::vector<RawRayEvidence> rays;
    std::vector<VisualPatchObservation> visual_patches;
    std::vector<std::pair<uint64_t, SemanticEvidence>> semantic_updates;
    std::vector<uint64_t> retired_surface_ids;
    GrayImageView heldout_gray_image; // 下采样评估灰度图（例如 1/2 分辨率，fx/fy/cx/cy 已同步缩放）
};

// 每次因果回放独立检查流顺序，避免把同一扫描或未来帧的证据用于留出预测。
class ObservationFrameOrder {
  public:
    void validate_and_advance(const ObservationFrameRecord &frame) {
        // 未触发关键帧的扫描允许编号为零，不改变上一个真实关键帧编号。
        if (frame.keyframe_id != 0 && frame.keyframe_id <= last_keyframe_id_) {
            throw std::invalid_argument("观测流非零关键帧编号必须严格递增（禁止重复或倒序）");
        }
        if (has_previous_ && frame.stamp_ns <= last_stamp_ns_) {
            throw std::invalid_argument("观测流时间戳必须严格递增（禁止重复或倒序）");
        }
        if (has_previous_ && frame.scan_seq <= last_scan_seq_) {
            throw std::invalid_argument("观测流 scan_seq 必须严格递增（禁止重复、倒退或归零）");
        }
        if (frame.keyframe_id != 0) last_keyframe_id_ = frame.keyframe_id;
        last_stamp_ns_ = frame.stamp_ns;
        last_scan_seq_ = frame.scan_seq;
        has_previous_ = true;
    }

  private:
    uint64_t last_keyframe_id_ = 0;
    int64_t last_stamp_ns_ = 0;
    uint64_t last_scan_seq_ = 0;
    bool has_previous_ = false;
};

namespace detail {

// 默认以投影像素为中心裁剪 48x48 区域供多视角光度采样。
inline constexpr int kVisualPatchRoiExtent = 48;

// 围绕视觉块投影中心从整幅灰度图裁剪有界 ROI；图像无效或中心越界时返回空视图并把原点归零。
inline GrayImageView crop_visual_patch_roi(const GrayImageView &image,
                                          const Eigen::Vector2d &uv_px, int &x0, int &y0,
                                          int extent = kVisualPatchRoiExtent) {
    x0 = 0;
    y0 = 0;
    GrayImageView roi;
    if (!image.valid() || !uv_px.allFinite()) return roi;
    const double u = uv_px.x();
    const double v = uv_px.y();
    if (u < 0.0 || u > static_cast<double>(image.width - 1) || v < 0.0 ||
        v > static_cast<double>(image.height - 1)) {
        return roi;
    }
    const int max_x0 = std::max(0, image.width - extent);
    const int max_y0 = std::max(0, image.height - extent);
    x0 = std::clamp(static_cast<int>(std::floor(u)) - extent / 2, 0, max_x0);
    y0 = std::clamp(static_cast<int>(std::floor(v)) - extent / 2, 0, max_y0);
    const int x1 = std::min(image.width, x0 + extent);
    const int y1 = std::min(image.height, y0 + extent);
    roi.width = x1 - x0;
    roi.height = y1 - y0;
    roi.intensities.reserve(static_cast<size_t>(roi.width) * static_cast<size_t>(roi.height));
    for (int y = y0; y < y1; ++y) {
        const auto row = image.intensities.begin() + static_cast<std::ptrdiff_t>(y) * image.width;
        roi.intensities.insert(roi.intensities.end(), row + x0, row + x1);
    }
    return roi;
}

} // 命名空间 detail

// 把观测帧按表面分组转换为底层地图可接收的关键帧批次；视觉块附带 patch_side 采样网格与有界 48x48 灰度 ROI。
[[nodiscard]] inline KeyframeObservationBatch
build_keyframe_batch(const ObservationFrameRecord &frame) {
    KeyframeObservationBatch batch;
    batch.keyframe_id = frame.keyframe_id;
    batch.stamp_ns = frame.stamp_ns;
    batch.T_W_I = frame.T_W_I;
    batch.pose_valid = true;
    batch.extrinsic_valid = true;
    // 标定版本只原样透传，缺失零值交由台账与底层地图显式拒收，绝不隐式回退为 1。
    batch.calibration_revision = frame.calibration_revision;
    std::unordered_map<uint64_t, size_t> cluster_index;
    // 只有触发正几何建图且标记准入的关键帧，才把静态激光点作为正几何证据写入地图。
    if (frame.map_lidar_admitted) {
        for (const auto &point : frame.lidar_points) {
            if (!point.is_static || point.surface_id == 0) continue;
            auto found = cluster_index.find(point.surface_id);
            if (found == cluster_index.end()) {
                const size_t index = batch.lidar_clusters.size();
                cluster_index.emplace(point.surface_id, index);
                KeyframeObservationBatch::SurfacePointsI cluster;
                cluster.surface_id = point.surface_id;
                cluster.static_prior = 1.0;
                batch.lidar_clusters.push_back(std::move(cluster));
                found = cluster_index.find(point.surface_id);
            }
            batch.lidar_clusters[found->second].points_I.push_back(point.point_I);
        }
    }
    batch.rays = frame.rays;
    for (const auto &patch : frame.visual_patches) {
        if (patch.surface_id == 0) continue;
        VisualPatchEvidence evidence;
        evidence.keyframe_id = patch.keyframe_id != 0 ? patch.keyframe_id : frame.keyframe_id;
        evidence.stamp_ns = patch.stamp_ns != 0 ? patch.stamp_ns : frame.stamp_ns;
        evidence.T_C_W = patch.T_C_W;
        evidence.fx = patch.fx;
        evidence.fy = patch.fy;
        int roi_x0 = 0;
        int roi_y0 = 0;
        evidence.image = detail::crop_visual_patch_roi(frame.heldout_gray_image, patch.uv_px, roi_x0, roi_y0);
        evidence.cx = patch.cx - static_cast<double>(roi_x0);
        evidence.cy = patch.cy - static_cast<double>(roi_y0);
        evidence.exposure_a = patch.exposure_a;
        evidence.exposure_b = patch.exposure_b;
        evidence.intensity_sigma = patch.intensity_sigma;
        evidence.sample_intensities.assign(patch.ref_patch.begin(), patch.ref_patch.end());
        const size_t side = patch.patch_side;
        if (side > 0) {
            evidence.sample_uv.reserve(side * side);
            const double half = 0.5 * static_cast<double>(side - 1);
            for (size_t py = 0; py < side; ++py) {
                const double dy = static_cast<double>(py) - half;
                for (size_t px = 0; px < side; ++px) {
                    const double dx = static_cast<double>(px) - half;
                    evidence.sample_uv.emplace_back(patch.uv_px.x() + dx - static_cast<double>(roi_x0),
                                                    patch.uv_px.y() + dy - static_cast<double>(roi_y0));
                }
            }
        }
        batch.visual_patches.emplace_back(patch.surface_id, std::move(evidence));
    }
    return batch;
}

// 统一表面台账配置：底层地图配置与视觉/语义证据有界容量。
struct SurfaceLedgerConfig {
    UnifiedMapConfig map_config{};
    size_t max_visual_obs_per_surface = 32;
    size_t max_semantic_classes = 4;
    size_t max_retired_queue = 4096; // 离线未消费退役通知队列时保留的最近唯一编号上限；0 表示不裁剪
};

// 统一表面台账：把多传感器观测写入可逆地图，并累积视觉块、语义证据与重访记录。
class UnifiedSurfaceLedger {
  public:
    explicit UnifiedSurfaceLedger(SurfaceLedgerConfig config = {});

    // 若 frame.keyframe_id == 0（前端静态帧未触发 RevKF），可内部合成只读观测入账或仅处理视觉/退役更新；
    // 若 frame.keyframe_id > 0，则同步写入 UnifiedReversibleMap 并追踪进入 Disputed/Archived 的表面。
    // 帧或任一射线标定版本缺失/不匹配，或底层地图拒收关键帧时返回 false 且不修改任何派生态。
    [[nodiscard]] bool ingest_observation_frame(const ObservationFrameRecord &frame);
    [[nodiscard]] std::vector<uint64_t> drain_retired_surface_ids();
    [[nodiscard]] bool lookup_surface(uint64_t surface_id, FusedSurfaceEstimate &out_surface,
                                      SurfaceRevisitRecord *out_revisit = nullptr) const;
    [[nodiscard]] std::vector<VisualPatchObservation>
    visual_observations_for_surface(uint64_t surface_id) const;
    [[nodiscard]] std::vector<SemanticEvidence>
    semantic_evidence_for_surface(uint64_t surface_id) const;
    // 查询指定体素内出现过的全部槽位（0..7）表面编号，按升序返回。
    [[nodiscard]] std::vector<uint64_t> surfaces_in_voxel(const VoxelKey &voxel_key) const;
    [[nodiscard]] UnifiedReversibleMap::LifecycleSummary lifecycle_summary() const;
    [[nodiscard]] const UnifiedReversibleMap &map() const noexcept;
    [[nodiscard]] UnifiedReversibleMap &mutable_map() noexcept;

  private:
    SurfaceLedgerConfig config_;
    UnifiedReversibleMap map_;
    std::unordered_map<uint64_t, std::vector<VisualPatchObservation>> visual_observations_;
    std::unordered_map<uint64_t, std::vector<SemanticEvidence>> semantic_evidence_;
    std::unordered_map<uint64_t, SurfaceRevisitRecord> revisit_records_;
    std::unordered_set<uint64_t> seen_surfaces_;
    std::unordered_map<VoxelKey, std::unordered_set<uint64_t>, VoxelKeyHash> voxel_surfaces_;
    std::unordered_set<uint64_t> explicitly_retired_;
    std::vector<uint64_t> retired_queue_;
    std::unordered_set<uint64_t> retired_queued_;
    uint64_t last_reset_generation_ = 0;

    // 底层地图 reset_generation 变化时清空全部派生态并同步代次，返回是否发生跨代复位。
    bool sync_reset_generation(const SnapshotMetadata &metadata);
};

// 写入器可选故障注入配置：after_footer_hook 可在流尾刷新后向流注入故障；before_close_hook 在关闭流前调用，
// 返回 false 即注入关闭前失败。
struct ObservationStreamWriterOptions {
    std::function<void(std::ostream &)> after_footer_hook;
    std::function<bool()> before_close_hook;
};

// 二进制观测流："UMCOBS01" (8B magic) + uint32 version(2) + UFRM 帧流 + UEOF 尾收据，严格边界校验防损坏越界。
class ObservationStreamWriter {
  public:
    explicit ObservationStreamWriter(const std::string &path);
    explicit ObservationStreamWriter(const std::string &path,
                                     ObservationStreamWriterOptions options);
    ~ObservationStreamWriter();
    void write_frame(const ObservationFrameRecord &frame);
    void flush();
    // 写出 "UEOF" 流尾收据、刷新并关闭流；关闭失败同样抛出异常，未成功调用 finish() 的流不会被标记完成。
    void finish();
    [[nodiscard]] bool is_finished() const noexcept;
    [[nodiscard]] size_t frames_written() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class ObservationStreamReader {
  public:
    // 默认仅接受 v2 完整流；allow_legacy_v1 仅供显式诊断/兼容读取缺少几何准入与标定字段的 v1 流。
    explicit ObservationStreamReader(const std::string &path, bool allow_legacy_v1 = false);
    ~ObservationStreamReader();
    bool read_next(ObservationFrameRecord &out_frame);
    [[nodiscard]] static std::vector<ObservationFrameRecord>
    load_all(const std::string &path, bool allow_legacy_v1 = false);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // 命名空间 embodied_navigation::unified_map
