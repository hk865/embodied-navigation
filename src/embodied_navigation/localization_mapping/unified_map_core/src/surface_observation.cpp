#include "embodied_navigation/unified_map_core/surface_observation.hpp"
#include "embodied_navigation/unified_map_core/ray_traversal.hpp"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fstream>
#include <optional>
#include <stdexcept>
#include <type_traits>
namespace embodied_navigation::unified_map {
namespace {
constexpr uint32_t kStreamVersion = 2;
constexpr uint32_t kStreamVersionLegacy = 1;
constexpr char kStreamMagic[8] = {'U', 'M', 'C', 'O', 'B', 'S', '0', '1'};
constexpr char kFrameMarker[4] = {'U', 'F', 'R', 'M'};
constexpr char kEndMarker[4] = {'U', 'E', 'O', 'F'};
constexpr size_t kMaxLidarPoints = 1000000;
constexpr size_t kMaxRays = 1000000;
constexpr size_t kMaxVisualPatches = 100000;
constexpr size_t kMaxSemanticUpdates = 100000;
constexpr size_t kMaxRetiredIds = 100000;
constexpr size_t kMaxPatchSide = 64;
constexpr size_t kMaxPatchPixels = kMaxPatchSide * kMaxPatchSide;
constexpr int32_t kMaxImageDim = 8192;
constexpr size_t kMaxImagePixels = 16777216;
constexpr size_t kImageReadBlockPixels = 65536;
void write_exact(std::ostream &out, const void *data, size_t size) {
    if (size == 0) return;
    if (!out.write(static_cast<const char *>(data), static_cast<std::streamsize>(size))) throw std::runtime_error("观测流写入失败");
}
void read_exact(std::istream &in, void *data, size_t size) {
    if (size == 0) return;
    if (!in.read(static_cast<char *>(data), static_cast<std::streamsize>(size))) throw std::runtime_error("观测流读取失败或文件意外截断");
}
void append_exact(std::vector<char> &out, const void *data, size_t size) {
    if (size == 0) return;
    const auto *bytes = static_cast<const char *>(data);
    out.insert(out.end(), bytes, bytes + size);
}
template <typename U> void append_le(std::vector<char> &out, U value) {
    static_assert(std::is_unsigned<U>::value, "仅支持无符号整数小端写入");
    unsigned char bytes[sizeof(U)] = {};
    for (size_t i = 0; i < sizeof(U); ++i) {
        bytes[i] = static_cast<unsigned char>((value >> (8 * i)) & 0xFFU);
    }
    append_exact(out, bytes, sizeof(U));
}
template <typename U> U read_le(std::istream &in) {
    static_assert(std::is_unsigned<U>::value, "仅支持无符号整数小端读取");
    unsigned char bytes[sizeof(U)] = {};
    read_exact(in, bytes, sizeof(U));
    U value = 0;
    for (size_t i = 0; i < sizeof(U); ++i) {
        value |= static_cast<U>(static_cast<U>(bytes[i]) << (8 * i));
    }
    return value;
}
void append_finite_double(std::vector<char> &out, double value) {
    if (!std::isfinite(value)) throw std::runtime_error("拒绝写入非有限浮点观测值");
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    append_le(out, bits);
}
double read_finite_double(std::istream &in) {
    const uint64_t bits = read_le<uint64_t>(in);
    double value = 0.0;
    std::memcpy(&value, &bits, sizeof(value));
    if (!std::isfinite(value)) throw std::runtime_error("观测流包含非有限浮点值");
    return value;
}
void append_finite_float(std::vector<char> &out, float value) {
    if (!std::isfinite(value)) throw std::runtime_error("拒绝写入非有限单精度观测值");
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    append_le(out, bits);
}
float read_finite_float(std::istream &in) {
    const uint32_t bits = read_le<uint32_t>(in);
    float value = 0.0F;
    std::memcpy(&value, &bits, sizeof(value));
    if (!std::isfinite(value)) throw std::runtime_error("观测流包含非有限单精度值");
    return value;
}
void append_i64(std::vector<char> &out, int64_t value) {
    append_le<uint64_t>(out, static_cast<uint64_t>(value));
}
int64_t read_i64(std::istream &in) {
    const uint64_t bits = read_le<uint64_t>(in);
    int64_t value = 0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}
void append_i32(std::vector<char> &out, int32_t value) {
    append_le<uint32_t>(out, static_cast<uint32_t>(value));
}
int32_t read_i32(std::istream &in) {
    const uint32_t bits = read_le<uint32_t>(in);
    int32_t value = 0;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}
void append_bool(std::vector<char> &out, bool value) {
    append_le<uint8_t>(out, value ? uint8_t{1} : uint8_t{0});
}
bool read_bool(std::istream &in) {
    const uint8_t value = read_le<uint8_t>(in);
    if (value > 1) throw std::runtime_error("观测流布尔标志损坏");
    return value != 0;
}
void append_vec3(std::vector<char> &out, const Eigen::Vector3d &value) {
    for (int i = 0; i < 3; ++i) {
        append_finite_double(out, value[i]);
    }
}
Eigen::Vector3d read_vec3(std::istream &in) {
    Eigen::Vector3d value;
    for (int i = 0; i < 3; ++i) {
        value[i] = read_finite_double(in);
    }
    return value;
}
void append_vec2(std::vector<char> &out, const Eigen::Vector2d &value) {
    for (int i = 0; i < 2; ++i) {
        append_finite_double(out, value[i]);
    }
}
Eigen::Vector2d read_vec2(std::istream &in) {
    Eigen::Vector2d value;
    for (int i = 0; i < 2; ++i) {
        value[i] = read_finite_double(in);
    }
    return value;
}
void append_isometry(std::vector<char> &out, const Eigen::Isometry3d &T) {
    if (!T.matrix().allFinite()) throw std::runtime_error("拒绝写入非有限位姿");
    Eigen::Quaterniond q(T.linear());
    if (!(q.norm() > 1e-12)) throw std::runtime_error("位姿旋转矩阵奇异");
    q.normalize();
    append_vec3(out, T.translation());
    append_finite_double(out, q.w());
    append_finite_double(out, q.x());
    append_finite_double(out, q.y());
    append_finite_double(out, q.z());
}
Eigen::Isometry3d read_isometry(std::istream &in) {
    const Eigen::Vector3d translation = read_vec3(in);
    const double qw = read_finite_double(in);
    const double qx = read_finite_double(in);
    const double qy = read_finite_double(in);
    const double qz = read_finite_double(in);
    const double norm = std::sqrt(qw * qw + qx * qx + qy * qy + qz * qz);
    if (!(norm > 1e-9) || !std::isfinite(norm)) throw std::runtime_error("观测流旋转四元数非法");
    const Eigen::Quaterniond q(qw / norm, qx / norm, qy / norm, qz / norm);
    Eigen::Isometry3d T = Eigen::Isometry3d::Identity();
    T.linear() = q.toRotationMatrix();
    T.translation() = translation;
    return T;
}
void append_lidar_point(std::vector<char> &out,
                        const ObservationFrameRecord::LidarPointObs &point) {
    append_le<uint64_t>(out, point.surface_id);
    append_vec3(out, point.point_I);
    append_vec3(out, point.point_W);
    append_bool(out, point.is_static);
}
ObservationFrameRecord::LidarPointObs read_lidar_point(std::istream &in) {
    ObservationFrameRecord::LidarPointObs point;
    point.surface_id = read_le<uint64_t>(in);
    point.point_I = read_vec3(in);
    point.point_W = read_vec3(in);
    point.is_static = read_bool(in);
    return point;
}
void append_ray(std::vector<char> &out, const RawRayEvidence &ray) {
    append_le<uint64_t>(out, ray.keyframe_id);
    append_le<uint64_t>(out, ray.surface_id);
    append_i64(out, ray.stamp_ns);
    append_vec3(out, ray.origin_I);
    append_vec3(out, ray.hit_point_I);
    append_bool(out, ray.is_hit);
    append_bool(out, ray.pose_valid);
    append_bool(out, ray.extrinsic_valid);
    append_bool(out, ray.in_fov);
    append_le<uint64_t>(out, ray.calibration_revision);
}
RawRayEvidence read_ray(std::istream &in) {
    RawRayEvidence ray;
    ray.keyframe_id = read_le<uint64_t>(in);
    ray.surface_id = read_le<uint64_t>(in);
    ray.stamp_ns = read_i64(in);
    ray.origin_I = read_vec3(in);
    ray.hit_point_I = read_vec3(in);
    ray.is_hit = read_bool(in);
    ray.pose_valid = read_bool(in);
    ray.extrinsic_valid = read_bool(in);
    ray.in_fov = read_bool(in);
    ray.calibration_revision = read_le<uint64_t>(in);
    return ray;
}
void append_visual_patch(std::vector<char> &out, const VisualPatchObservation &patch) {
    append_le<uint64_t>(out, patch.surface_id);
    append_le<uint64_t>(out, patch.visual_point_id);
    append_le<uint64_t>(out, patch.keyframe_id);
    append_i64(out, patch.stamp_ns);
    append_vec3(out, patch.point_W);
    append_vec3(out, patch.normal_W);
    append_vec2(out, patch.uv_px);
    append_vec2(out, patch.grad_uv);
    append_finite_double(out, patch.fx);
    append_finite_double(out, patch.fy);
    append_finite_double(out, patch.cx);
    append_finite_double(out, patch.cy);
    append_isometry(out, patch.T_C_W);
    append_finite_double(out, patch.exposure_a);
    append_finite_double(out, patch.exposure_b);
    append_finite_double(out, patch.intensity_sigma);
    append_finite_double(out, patch.zncc_score);
    if (patch.patch_side == 0 || patch.patch_side > kMaxPatchSide) throw std::runtime_error("图像块边长非法");
    if (patch.ref_patch.size() > kMaxPatchPixels) throw std::runtime_error("图像块像素数超过上限");
    if (!patch.ref_patch.empty() &&
        patch.ref_patch.size() != static_cast<size_t>(patch.patch_side) * patch.patch_side) {
        throw std::runtime_error("图像块尺寸与边长不一致");
    }
    append_le<uint8_t>(out, patch.patch_side);
    append_le<uint32_t>(out, static_cast<uint32_t>(patch.ref_patch.size()));
    for (float value : patch.ref_patch) {
        append_finite_float(out, value);
    }
}
VisualPatchObservation read_visual_patch(std::istream &in) {
    VisualPatchObservation patch;
    patch.surface_id = read_le<uint64_t>(in);
    patch.visual_point_id = read_le<uint64_t>(in);
    patch.keyframe_id = read_le<uint64_t>(in);
    patch.stamp_ns = read_i64(in);
    patch.point_W = read_vec3(in);
    patch.normal_W = read_vec3(in);
    patch.uv_px = read_vec2(in);
    patch.grad_uv = read_vec2(in);
    patch.fx = read_finite_double(in);
    patch.fy = read_finite_double(in);
    patch.cx = read_finite_double(in);
    patch.cy = read_finite_double(in);
    patch.T_C_W = read_isometry(in);
    patch.exposure_a = read_finite_double(in);
    patch.exposure_b = read_finite_double(in);
    patch.intensity_sigma = read_finite_double(in);
    patch.zncc_score = read_finite_double(in);
    const uint8_t side = read_le<uint8_t>(in);
    if (side == 0 || side > kMaxPatchSide) throw std::runtime_error("观测流图像块边长非法");
    patch.patch_side = side;
    const uint32_t count = read_le<uint32_t>(in);
    if (count > kMaxPatchPixels) throw std::runtime_error("观测流图像块像素数超过上限");
    if (count != 0 && count != static_cast<uint32_t>(side) * side) throw std::runtime_error("观测流图像块尺寸与边长不一致");
    patch.ref_patch.resize(count);
    for (uint32_t i = 0; i < count; ++i) {
        patch.ref_patch[i] = read_finite_float(in);
    }
    return patch;
}
size_t checked_image_pixels(int32_t width, int32_t height) {
    if (width < 0 || height < 0 || width > kMaxImageDim || height > kMaxImageDim) throw std::runtime_error("观测流灰度图尺寸非法");
    const uint64_t expected = static_cast<uint64_t>(width) * static_cast<uint64_t>(height);
    if (expected > kMaxImagePixels) throw std::runtime_error("观测流灰度图像素数量超过上限");
    return static_cast<size_t>(expected);
}
void append_image(std::vector<char> &out, const GrayImageView &image) {
    const size_t expected = checked_image_pixels(image.width, image.height);
    if (image.intensities.size() != expected) throw std::runtime_error("观测流灰度图像素数量与尺寸不一致");
    append_i32(out, image.width);
    append_i32(out, image.height);
    for (float value : image.intensities) {
        append_finite_float(out, value);
    }
}
GrayImageView read_image(std::istream &in) {
    const int32_t width = read_i32(in);
    const int32_t height = read_i32(in);
    const size_t count = checked_image_pixels(width, height);
    GrayImageView image;
    image.width = width;
    image.height = height;
    image.intensities.reserve(std::min<size_t>(count, 16384));
    const size_t block_pixels_limit = std::min<size_t>(count, kImageReadBlockPixels);
    std::vector<char> block(block_pixels_limit * sizeof(float));
    size_t remaining = count;
    while (remaining > 0) {
        const size_t block_pixels = std::min<size_t>(remaining, kImageReadBlockPixels);
        read_exact(in, block.data(), block_pixels * sizeof(float));
        for (size_t i = 0; i < block_pixels; ++i) {
            const auto *bytes = reinterpret_cast<const unsigned char *>(
                block.data() + i * sizeof(float));
            const uint32_t bits = static_cast<uint32_t>(bytes[0]) |
                                  (static_cast<uint32_t>(bytes[1]) << 8) |
                                  (static_cast<uint32_t>(bytes[2]) << 16) |
                                  (static_cast<uint32_t>(bytes[3]) << 24);
            float value = 0.0F;
            std::memcpy(&value, &bits, sizeof(value));
            if (!std::isfinite(value)) throw std::runtime_error("观测流包含非有限单精度值");
            image.intensities.push_back(value);
        }
        remaining -= block_pixels;
    }
    return image;
}
void append_frame_record(const ObservationFrameRecord &frame, std::vector<char> &out) {
    if (frame.lidar_points.size() > kMaxLidarPoints || frame.rays.size() > kMaxRays ||
        frame.visual_patches.size() > kMaxVisualPatches ||
        frame.semantic_updates.size() > kMaxSemanticUpdates ||
        frame.retired_surface_ids.size() > kMaxRetiredIds) {
        throw std::runtime_error("观测帧数组长度超过序列化上限");
    }
    append_le<uint64_t>(out, frame.scan_seq);
    append_le<uint64_t>(out, frame.keyframe_id);
    append_i64(out, frame.stamp_ns);
    append_isometry(out, frame.T_W_I);
    append_isometry(out, frame.T_C_W);
    append_finite_double(out, frame.fx);
    append_finite_double(out, frame.fy);
    append_finite_double(out, frame.cx);
    append_finite_double(out, frame.cy);
    append_bool(out, frame.has_camera);
    append_bool(out, frame.map_lidar_admitted);
    append_le<uint64_t>(out, frame.calibration_revision);
    append_finite_double(out, frame.exposure_a);
    append_finite_double(out, frame.exposure_b);
    append_le<uint32_t>(out, static_cast<uint32_t>(frame.lidar_points.size()));
    for (const auto &point : frame.lidar_points) {
        append_lidar_point(out, point);
    }
    append_le<uint32_t>(out, static_cast<uint32_t>(frame.rays.size()));
    for (const auto &ray : frame.rays) {
        append_ray(out, ray);
    }
    append_le<uint32_t>(out, static_cast<uint32_t>(frame.visual_patches.size()));
    for (const auto &patch : frame.visual_patches) {
        append_visual_patch(out, patch);
    }
    append_le<uint32_t>(out, static_cast<uint32_t>(frame.semantic_updates.size()));
    for (const auto &[surface_id, evidence] : frame.semantic_updates) {
        append_le<uint64_t>(out, surface_id);
        append_le<uint16_t>(out, evidence.class_id);
        append_finite_float(out, evidence.log_prob);
        append_le<uint32_t>(out, evidence.hits);
    }
    append_le<uint32_t>(out, static_cast<uint32_t>(frame.retired_surface_ids.size()));
    for (uint64_t surface_id : frame.retired_surface_ids) {
        append_le<uint64_t>(out, surface_id);
    }
    append_image(out, frame.heldout_gray_image);
}
ObservationFrameRecord read_frame_record(std::istream &in, uint32_t version) {
    ObservationFrameRecord frame;
    frame.scan_seq = read_le<uint64_t>(in);
    frame.keyframe_id = read_le<uint64_t>(in);
    frame.stamp_ns = read_i64(in);
    frame.T_W_I = read_isometry(in);
    frame.T_C_W = read_isometry(in);
    frame.fx = read_finite_double(in);
    frame.fy = read_finite_double(in);
    frame.cx = read_finite_double(in);
    frame.cy = read_finite_double(in);
    frame.has_camera = read_bool(in);
    if (version >= kStreamVersion) {
        frame.map_lidar_admitted = read_bool(in);
        frame.calibration_revision = read_le<uint64_t>(in);
        frame.exposure_a = read_finite_double(in);
        frame.exposure_b = read_finite_double(in);
    }
    uint32_t count = read_le<uint32_t>(in);
    if (count > kMaxLidarPoints) throw std::runtime_error("观测流激光点数量超过上限");
    frame.lidar_points.reserve(std::min<size_t>(count, 16384));
    for (uint32_t i = 0; i < count; ++i) {
        frame.lidar_points.push_back(read_lidar_point(in));
    }
    count = read_le<uint32_t>(in);
    if (count > kMaxRays) throw std::runtime_error("观测流射线数量超过上限");
    if (count <= 1024) frame.rays.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        frame.rays.push_back(read_ray(in));
    }
    count = read_le<uint32_t>(in);
    if (count > kMaxVisualPatches) throw std::runtime_error("观测流视觉块数量超过上限");
    if (count <= 1024) frame.visual_patches.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        frame.visual_patches.push_back(read_visual_patch(in));
    }
    count = read_le<uint32_t>(in);
    if (count > kMaxSemanticUpdates) throw std::runtime_error("观测流语义更新数量超过上限");
    if (count <= 1024) frame.semantic_updates.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        const uint64_t surface_id = read_le<uint64_t>(in);
        SemanticEvidence evidence;
        evidence.class_id = read_le<uint16_t>(in);
        evidence.log_prob = read_finite_float(in);
        evidence.hits = read_le<uint32_t>(in);
        frame.semantic_updates.emplace_back(surface_id, evidence);
    }
    count = read_le<uint32_t>(in);
    if (count > kMaxRetiredIds) throw std::runtime_error("观测流退役编号数量超过上限");
    if (count <= 1024) frame.retired_surface_ids.reserve(count);
    for (uint32_t i = 0; i < count; ++i) {
        frame.retired_surface_ids.push_back(read_le<uint64_t>(in));
    }
    frame.heldout_gray_image = read_image(in);
    return frame;
}
// 清理底层地图已驱逐表面的外层视觉证据条目，避免台账内存随历史表面无限增长。
template <typename T>
void prune_surface_map(std::unordered_map<uint64_t, T> &outer, const UnifiedReversibleMap &map) {
    for (auto it = outer.begin(); it != outer.end();) {
        if (map.get_surface(it->first)) ++it; else {
            it = outer.erase(it);
        }
    }
}
void prune_surface_set(std::unordered_set<uint64_t> &outer, const UnifiedReversibleMap &map) {
    for (auto it = outer.begin(); it != outer.end();) {
        if (map.get_surface(*it)) ++it; else {
            it = outer.erase(it);
        }
    }
}
void prune_voxel_surfaces(
    std::unordered_map<VoxelKey, std::unordered_set<uint64_t>, VoxelKeyHash> &table,
    const UnifiedReversibleMap &map) {
    for (auto it = table.begin(); it != table.end();) {
        auto &ids = it->second;
        for (auto id_it = ids.begin(); id_it != ids.end();) {
            if (map.get_surface(*id_it)) ++id_it; else id_it = ids.erase(id_it);
        }
        if (ids.empty()) it = table.erase(it); else ++it;
    }
}
} // 命名空间
UnifiedSurfaceLedger::UnifiedSurfaceLedger(SurfaceLedgerConfig config)
    : config_(config), map_(config.map_config) {
    last_reset_generation_ = map_.current_metadata().reset_generation;
}
bool UnifiedSurfaceLedger::sync_reset_generation(const SnapshotMetadata &metadata) {
    if (metadata.reset_generation == last_reset_generation_) return false;
    // 底层地图发生过重置时，外层全部派生态必须同步清空，防止跨代陈旧证据回灌。
    visual_observations_.clear();
    semantic_evidence_.clear();
    revisit_records_.clear();
    seen_surfaces_.clear();
    voxel_surfaces_.clear();
    explicitly_retired_.clear();
    retired_queue_.clear();
    retired_queued_.clear();
    last_reset_generation_ = metadata.reset_generation;
    return true;
}
bool UnifiedSurfaceLedger::ingest_observation_frame(const ObservationFrameRecord &frame) {
    const SnapshotMetadata metadata = map_.current_metadata();
    // 标定版本缺失或与当前地图不一致时整帧拒收，绝不在拒收帧上更新任何派生态。
    if (!metadata.matches_calibration(frame.calibration_revision, frame.rays)) {
        return false;
    }
    (void)sync_reset_generation(metadata);
    std::vector<uint64_t> observed_ids, free_ids, admitted_ids, affected_ids;
    std::unordered_set<uint64_t> observed_seen, free_seen, admitted_seen, affected_seen;
    const auto note = [](std::vector<uint64_t> &ids, std::unordered_set<uint64_t> &seen,
                         uint64_t id) {
        if (id != 0 && seen.insert(id).second) ids.push_back(id);
    };
    for (const auto &point : frame.lidar_points) {
        if (point.is_static) {
            note(observed_ids, observed_seen, point.surface_id);
            if (frame.map_lidar_admitted) note(admitted_ids, admitted_seen, point.surface_id);
        }
        note(affected_ids, affected_seen, point.surface_id);
    }
    for (const auto &ray : frame.rays) {
        if (!ray.is_hit) note(free_ids, free_seen, ray.surface_id);
        note(affected_ids, affected_seen, ray.surface_id);
    }
    for (const auto &patch : frame.visual_patches) {
        note(observed_ids, observed_seen, patch.surface_id);
        note(affected_ids, affected_seen, patch.surface_id);
    }
    for (const auto &[surface_id, evidence] : frame.semantic_updates) {
        (void)evidence;
        note(observed_ids, observed_seen, surface_id);
        note(affected_ids, affected_seen, surface_id);
    }
    for (uint64_t surface_id : frame.retired_surface_ids) {
        note(affected_ids, affected_seen, surface_id);
    }
    // 记录入库前生命周期，以识别本次入库引发的 Disputed/Archived 迁移。
    std::unordered_map<uint64_t, std::optional<LifecycleState>> before_states;
    std::unordered_map<uint64_t, uint32_t> before_free_passes;
    for (uint64_t surface_id : affected_ids) {
        const auto existing = map_.get_surface(surface_id);
        before_states.emplace(surface_id,
                              existing ? std::optional<LifecycleState>(existing->state) : std::nullopt);
        before_free_passes.emplace(surface_id,
                                   existing ? existing->unoccluded_free_passes : 0U);
    }
    // 关键帧必须先经底层地图严格准入；底层拒收时整帧隔离，不写任何重访、视觉、语义或退役派生态。
    if (frame.keyframe_id > 0) {
        auto batch = build_keyframe_batch(frame);
        // 观测流的穿空目标必须是编码体素，不能借用底图原始点簇的跨格稳定编号。
        batch.rays.erase(std::remove_if(batch.rays.begin(), batch.rays.end(), [](const auto &ray) {
            return !ray.is_hit && !is_valid_surface_id(ray.surface_id);
        }), batch.rays.end());
        const bool admitted_kf = map_.ingest_keyframe(batch);
        if (!admitted_kf) {
            return false;
        }
        // 只有真实准入的静态正命中使底层表面恢复 Active/Verified 后，才解除显式退役压制。
        if (frame.map_lidar_admitted) {
            for (uint64_t surface_id : admitted_ids) {
                const auto after = map_.get_surface(surface_id);
                if (after && (after->state == LifecycleState::Active ||
                              after->state == LifecycleState::Verified)) {
                    explicitly_retired_.erase(surface_id);
                }
            }
        }
    }
    // 更新重访记录：首次出现建档，同一关键帧内不重复累计观测轮次。
    for (uint64_t surface_id : observed_ids) {
        SurfaceRevisitRecord &record = revisit_records_[surface_id];
        const bool first_seen = seen_surfaces_.insert(surface_id).second;
        if (first_seen) {
            record.first_seen_ns = frame.stamp_ns;
            record.last_seen_ns = frame.stamp_ns;
            record.observation_epochs = 1;
            record.last_keyframe_id = frame.keyframe_id;
            continue;
        }
        record.first_seen_ns = std::min(record.first_seen_ns, frame.stamp_ns);
        record.last_seen_ns = std::max(record.last_seen_ns, frame.stamp_ns);
        if (frame.keyframe_id != record.last_keyframe_id) {
            ++record.observation_epochs;
            record.last_keyframe_id = frame.keyframe_id;
        }
    }
    // 负穿空射线只累计穿空轮次，不计入正观测时间与正观测轮次；只有被底层地图或静态帧几何核验
    // 实际采纳的负射线才允许增加计数，避免被拒的格外交点等证据虚增台账穿空轮次。
    if (frame.keyframe_id > 0) {
        for (uint64_t surface_id : free_ids) {
            const auto after = map_.get_surface(surface_id);
            const auto before = before_free_passes.find(surface_id);
            const uint32_t before_count =
                before != before_free_passes.end() ? before->second : 0U;
            if (after && after->unoccluded_free_passes > before_count) {
                ++revisit_records_[surface_id].free_pass_epochs;
            }
        }
    } else {
        // 静态帧不写底图，直接负射线同样须通过有限体素与有效平面求交校验后才计入台账。
        std::unordered_set<uint64_t> cleared_surface_ids;
        for (const auto &ray : frame.rays) {
            if (ray.is_hit || ray.surface_id == 0 ||
                cleared_surface_ids.count(ray.surface_id) != 0 ||
                !ray.pose_valid || !ray.extrinsic_valid || !ray.in_fov) {
                continue;
            }
            const auto surface = map_.get_surface(ray.surface_id);
            if (!surface) {
                continue;
            }
            const Eigen::Vector3d origin_W = frame.T_W_I * ray.origin_I;
            const Eigen::Vector3d hit_W = frame.T_W_I * ray.hit_point_I;
            if (!free_ray_clears_surface_in_encoded_voxel(*surface, origin_W, hit_W,
                                                          config_.map_config)) {
                continue;
            }
            cleared_surface_ids.insert(ray.surface_id);
            ++revisit_records_[ray.surface_id].free_pass_epochs;
        }
    }
    // 有界累积每个表面的视觉块证据，超出容量时丢弃最旧记录。
    for (const auto &patch : frame.visual_patches) {
        if (patch.surface_id == 0) continue;
        auto &pool = visual_observations_[patch.surface_id];
        if (config_.max_visual_obs_per_surface == 0) {
            pool.clear();
            continue;
        }
        pool.push_back(patch);
        while (pool.size() > config_.max_visual_obs_per_surface) {
            pool.erase(pool.begin());
        }
    }
    // 合并并裁剪每个表面的语义 top-K 证据，按对数概率降序保留。
    for (const auto &[surface_id, evidence] : frame.semantic_updates) {
        if (surface_id == 0) continue;
        auto &entries = semantic_evidence_[surface_id];
        if (config_.max_semantic_classes == 0) {
            entries.clear();
            continue;
        }
        bool merged = false;
        for (auto &entry : entries) {
            if (entry.class_id == evidence.class_id) {
                entry.hits += evidence.hits;
                entry.log_prob = std::max(entry.log_prob, evidence.log_prob);
                merged = true;
                break;
            }
        }
        if (!merged) entries.push_back(evidence);
        std::sort(entries.begin(), entries.end(),
                  [](const SemanticEvidence &left, const SemanticEvidence &right) {
                      if (left.log_prob != right.log_prob) return left.log_prob > right.log_prob;
                      return left.class_id < right.class_id;
                  });
        if (entries.size() > config_.max_semantic_classes) entries.resize(config_.max_semantic_classes);
    }
    const auto enqueue_retired = [&](uint64_t surface_id) {
        if (surface_id == 0) return;
        if (!retired_queued_.insert(surface_id).second) return;
        retired_queue_.push_back(surface_id);
        const size_t cap = config_.max_retired_queue;
        if (cap > 0) {
            while (retired_queue_.size() > cap) {
                // 未消费退役通知超出上限时丢弃最旧项并释放其唯一性占位，允许后续重新入队。
                retired_queued_.erase(retired_queue_.front());
                retired_queue_.erase(retired_queue_.begin());
            }
        }
    };
    if (frame.keyframe_id > 0) {
        for (uint64_t surface_id : affected_ids) {
            const auto after = map_.get_surface(surface_id);
            if (!after) continue;
            const auto before = before_states.find(surface_id);
            const bool had_before = before != before_states.end() && before->second.has_value();
            const LifecycleState previous =
                had_before ? *before->second : LifecycleState::Candidate;
            if ((after->state == LifecycleState::Disputed &&
                 (!had_before || previous != LifecycleState::Disputed)) ||
                (after->state == LifecycleState::Archived &&
                 (!had_before || previous != LifecycleState::Archived))) {
                enqueue_retired(surface_id);
            }
        }
    }
    for (uint64_t surface_id : frame.retired_surface_ids) {
        if (surface_id == 0) continue;
        explicitly_retired_.insert(surface_id);
        enqueue_retired(surface_id);
    }
    // 帧被接受后登记当前帧全部非零有效表面编号到体素槽位台账，拒收帧不登记。
    const auto register_voxel_surface = [&](uint64_t surface_id) {
        VoxelKey key{};
        uint8_t slot = 0;
        if (decode_surface_id(surface_id, key, slot)) voxel_surfaces_[key].insert(surface_id);
    };
    for (const auto &point : frame.lidar_points) register_voxel_surface(point.surface_id);
    for (const auto &ray : frame.rays) register_voxel_surface(ray.surface_id);
    for (const auto &patch : frame.visual_patches) register_voxel_surface(patch.surface_id);
    for (const auto &[surface_id, evidence] : frame.semantic_updates) {
        (void)evidence;
        register_voxel_surface(surface_id);
    }
    for (uint64_t surface_id : frame.retired_surface_ids) register_voxel_surface(surface_id);
    if (config_.map_config.max_surfaces > 0) {
        prune_surface_map(visual_observations_, map_);
        prune_surface_map(semantic_evidence_, map_);
        prune_surface_map(revisit_records_, map_);
        prune_surface_set(seen_surfaces_, map_);
        prune_surface_set(explicitly_retired_, map_);
        prune_voxel_surfaces(voxel_surfaces_, map_);
        // 先剪枝显式退役集合，再只保留仍在底图或在显式退役集合中的通知编号。
        for (auto it = retired_queue_.begin(); it != retired_queue_.end();) {
            if (map_.get_surface(*it) || explicitly_retired_.count(*it) != 0) {
                ++it;
            } else {
                retired_queued_.erase(*it);
                it = retired_queue_.erase(it);
            }
        }
    }
    return true;
}
std::vector<uint64_t> UnifiedSurfaceLedger::drain_retired_surface_ids() {
    if (sync_reset_generation(map_.current_metadata())) return {};
    std::vector<uint64_t> out = std::move(retired_queue_);
    retired_queue_.clear();
    retired_queued_.clear();
    return out;
}
bool UnifiedSurfaceLedger::lookup_surface(uint64_t surface_id, FusedSurfaceEstimate &out_surface,
                                          SurfaceRevisitRecord *out_revisit) const {
    const bool generation_changed =
        map_.current_metadata().reset_generation != last_reset_generation_;
    const auto surface = map_.get_surface(surface_id);
    if (!surface) {
        if (out_revisit != nullptr) {
            *out_revisit = SurfaceRevisitRecord{};
        }
        return false;
    }
    out_surface = *surface;
    if (!generation_changed && explicitly_retired_.count(surface_id) != 0) {
        // 显式退役必须即时生效，即使底层表面内部状态仍为 Verified/Active。
        out_surface.state = LifecycleState::Archived;
    }
    if (out_revisit != nullptr) {
        if (generation_changed) {
            *out_revisit = SurfaceRevisitRecord{};
            return true;
        }
        const auto found = revisit_records_.find(surface_id);
        *out_revisit = found != revisit_records_.end() ? found->second : SurfaceRevisitRecord{};
    }
    return true;
}
std::vector<VisualPatchObservation>
UnifiedSurfaceLedger::visual_observations_for_surface(uint64_t surface_id) const {
    if (map_.current_metadata().reset_generation != last_reset_generation_) return {};
    const auto found = visual_observations_.find(surface_id);
    return found != visual_observations_.end() ? found->second : std::vector<VisualPatchObservation>{};
}
std::vector<SemanticEvidence>
UnifiedSurfaceLedger::semantic_evidence_for_surface(uint64_t surface_id) const {
    if (map_.current_metadata().reset_generation != last_reset_generation_) return {};
    const auto found = semantic_evidence_.find(surface_id);
    return found != semantic_evidence_.end() ? found->second : std::vector<SemanticEvidence>{};
}
std::vector<uint64_t> UnifiedSurfaceLedger::surfaces_in_voxel(const VoxelKey &voxel_key) const {
    if (map_.current_metadata().reset_generation != last_reset_generation_) return {};
    const auto found = voxel_surfaces_.find(voxel_key);
    if (found == voxel_surfaces_.end()) return {};
    std::vector<uint64_t> out(found->second.begin(), found->second.end());
    std::sort(out.begin(), out.end());
    return out;
}
UnifiedReversibleMap::LifecycleSummary UnifiedSurfaceLedger::lifecycle_summary() const {
    return map_.lifecycle_summary();
}
const UnifiedReversibleMap &UnifiedSurfaceLedger::map() const noexcept {
    return map_;
}
UnifiedReversibleMap &UnifiedSurfaceLedger::mutable_map() noexcept {
    return map_;
}
struct ObservationStreamWriter::Impl {
    ObservationStreamWriterOptions options;
    std::vector<char> io_buffer;
    std::vector<char> frame_buffer;
    std::ofstream stream;
    size_t frames = 0;
    bool finished = false;
    bool footer_written = false;
    explicit Impl(const std::string &path, ObservationStreamWriterOptions options_in)
        : options(std::move(options_in)), io_buffer(1ULL << 20), frame_buffer() {
        // 先挂载 1 MiB 用户缓冲区再打开文件，避免每帧零散写入直接落到数据卷。
        stream.rdbuf()->pubsetbuf(io_buffer.data(), static_cast<std::streamsize>(io_buffer.size()));
        stream.open(path, std::ios::binary | std::ios::trunc);
        if (!stream) throw std::runtime_error("无法打开观测流文件用于写入");
        frame_buffer.reserve(1ULL << 20);
        frame_buffer.clear();
        append_exact(frame_buffer, kStreamMagic, sizeof(kStreamMagic));
        append_le<uint32_t>(frame_buffer, kStreamVersion);
        write_exact(stream, frame_buffer.data(), frame_buffer.size());
    }
    void finish_checked() {
        if (finished) return;
        if (!stream.is_open()) throw std::runtime_error("观测流已关闭，无法写入流尾");
        if (!footer_written) {
            frame_buffer.clear();
            append_exact(frame_buffer, kEndMarker, sizeof(kEndMarker));
            append_le<uint64_t>(frame_buffer, static_cast<uint64_t>(frames));
            write_exact(stream, frame_buffer.data(), frame_buffer.size());
            stream.flush();
            if (!stream) throw std::runtime_error("观测流尾收据写入失败");
            footer_written = true;
        }
        if (options.after_footer_hook) options.after_footer_hook(stream);
        if (options.before_close_hook && !options.before_close_hook()) {
            throw std::runtime_error("观测流关闭前注入失败");
        }
        stream.close();
        if (stream.fail()) throw std::runtime_error("观测流关闭失败");
        // 仅当流尾、刷新、关闭与故障注入钩子均确认成功后才置完成标志，避免失败收尾被误判为完整流。
        finished = true;
    }
    ~Impl() {
        // 析构只关闭尚未收尾的流而不补写 UEOF，让缺失流尾的观测流在读取端被严格拒绝。
        if (stream.is_open()) stream.close();
    }
};
ObservationStreamWriter::ObservationStreamWriter(const std::string &path)
    : ObservationStreamWriter(path, ObservationStreamWriterOptions{}) {}
ObservationStreamWriter::ObservationStreamWriter(const std::string &path,
                                                 ObservationStreamWriterOptions options)
    : impl_(new Impl(path, std::move(options))) {}
ObservationStreamWriter::~ObservationStreamWriter() = default;
void ObservationStreamWriter::write_frame(const ObservationFrameRecord &frame) {
    if (!impl_) throw std::runtime_error("观测流写入器未初始化");
    if (impl_->finished || impl_->footer_written) {
        throw std::runtime_error("观测流已完成收尾或已写出流尾，禁止继续写入");
    }
    impl_->frame_buffer.clear();
    append_exact(impl_->frame_buffer, kFrameMarker, sizeof(kFrameMarker));
    append_frame_record(frame, impl_->frame_buffer);
    write_exact(impl_->stream, impl_->frame_buffer.data(), impl_->frame_buffer.size());
    if (!impl_->stream) throw std::runtime_error("观测流写入失败");
    ++impl_->frames;
}
void ObservationStreamWriter::flush() {
    if (!impl_) throw std::runtime_error("观测流写入器未初始化");
    // finish() 已成功完成刷新与关闭，既有收尾顺序中的后续 flush() 保持空操作以兼容调用方。
    if (impl_->finished) return;
    impl_->stream.flush();
    if (!impl_->stream) throw std::runtime_error("观测流刷新失败");
}
void ObservationStreamWriter::finish() {
    if (!impl_) throw std::runtime_error("观测流写入器未初始化");
    impl_->finish_checked();
}
bool ObservationStreamWriter::is_finished() const noexcept {
    return impl_ && impl_->finished;
}
size_t ObservationStreamWriter::frames_written() const noexcept {
    return impl_ ? impl_->frames : 0;
}
struct ObservationStreamReader::Impl {
    std::vector<char> io_buffer;
    std::ifstream stream;
    uint32_t version = 0;
    uint64_t frames_read = 0;
    bool finished = false;
    explicit Impl(const std::string &path, bool allow_legacy_v1) : io_buffer(1ULL << 20) {
        // 读取端同样先挂载 1 MiB 缓冲区再打开文件，配合分块灰度图解包降低系统调用次数。
        stream.rdbuf()->pubsetbuf(io_buffer.data(), static_cast<std::streamsize>(io_buffer.size()));
        stream.open(path, std::ios::binary);
        if (!stream) throw std::runtime_error("无法打开观测流文件用于读取");
        char magic[8] = {};
        read_exact(stream, magic, sizeof(magic));
        if (std::memcmp(magic, kStreamMagic, sizeof(kStreamMagic)) != 0) throw std::runtime_error("观测流魔数不匹配");
        const uint32_t stream_version = read_le<uint32_t>(stream);
        if (stream_version == kStreamVersionLegacy) {
            // v1 流缺少几何准入与标定字段，仅允许显式兼容读取，默认严格拒绝。
            if (!allow_legacy_v1) throw std::runtime_error("默认拒绝读取旧版 v1 观测流，需显式启用 allow_legacy_v1");
            version = kStreamVersionLegacy;
            return;
        }
        if (stream_version != kStreamVersion) throw std::runtime_error("不支持的观测流版本");
        version = kStreamVersion;
    }
};
ObservationStreamReader::ObservationStreamReader(const std::string &path, bool allow_legacy_v1)
    : impl_(new Impl(path, allow_legacy_v1)) {}
ObservationStreamReader::~ObservationStreamReader() = default;
bool ObservationStreamReader::read_next(ObservationFrameRecord &out_frame) {
    if (!impl_) throw std::runtime_error("观测流读取器未初始化");
    if (impl_->finished) return false;
    if (impl_->version == kStreamVersionLegacy) {
        const int next = impl_->stream.peek();
        if (next == std::char_traits<char>::eof()) {
            if (impl_->stream.bad()) throw std::runtime_error("观测流读取状态损坏");
            return false;
        }
        out_frame = read_frame_record(impl_->stream, kStreamVersionLegacy);
        return true;
    }
    char marker[4] = {};
    read_exact(impl_->stream, marker, sizeof(marker));
    if (std::memcmp(marker, kFrameMarker, sizeof(kFrameMarker)) == 0) {
        out_frame = read_frame_record(impl_->stream, kStreamVersion);
        ++impl_->frames_read;
        return true;
    }
    if (std::memcmp(marker, kEndMarker, sizeof(kEndMarker)) == 0) {
        const uint64_t frame_count = read_le<uint64_t>(impl_->stream);
        if (frame_count != impl_->frames_read) throw std::runtime_error("观测流尾收据帧数不匹配");
        if (impl_->stream.peek() != std::char_traits<char>::eof()) throw std::runtime_error("观测流尾收据后存在多余数据");
        if (impl_->stream.bad()) throw std::runtime_error("观测流读取状态损坏");
        impl_->finished = true;
        return false;
    }
    throw std::runtime_error("观测流帧标记损坏或流尾截断");
}
std::vector<ObservationFrameRecord>
ObservationStreamReader::load_all(const std::string &path, bool allow_legacy_v1) {
    ObservationStreamReader reader(path, allow_legacy_v1);
    std::vector<ObservationFrameRecord> frames;
    ObservationFrameRecord frame;
    while (reader.read_next(frame)) {
        frames.push_back(std::move(frame));
        frame = ObservationFrameRecord{};
    }
    return frames;
}
} // 命名空间 embodied_navigation::unified_map
