#include "embodied_navigation/unified_map_core/visibility_commit.hpp"
#include "embodied_navigation/unified_map_core/temporal_texture.hpp"

#include <algorithm>
#include <cmath>
#include <stdexcept>

namespace embodied_navigation::unified_map {

bool PendingScan::attach_camera(VisualPatchEvidence image) {
    if (image.stamp_ns != scan.stamp_ns) return false;
    camera = std::move(image);
    return true;
}

std::optional<CommittedScan> VisibilityCommitQueue::push(PendingScan frame, UnifiedReversibleMap &map) {
    if (frame.rejected.size() != frame.scan.points_W.size())
        throw std::invalid_argument("visibility_mask_size");
    const auto meta = map.current_metadata();
    if (meta.reset_generation != reset_generation_ || meta.pose_revision != pose_revision_ ||
        frame.calibration_revision != meta.calibration_revision) {
        reset_generation_ = meta.reset_generation;
        pose_revision_ = meta.pose_revision;
        frames_.clear();
        visibility_.reset();
        last_pose_.reset();
    }
    if (frame.calibration_revision != meta.calibration_revision) return std::nullopt;
    auto decision = visibility_.push(frame.scan);
    frames_.push_back(std::move(frame));
    if (frames_.size() > 7) frames_.pop_front();
    if (!decision) {
        last_pose_.reset();
        return std::nullopt;
    }
    const auto &center = frames_[3];
    CommittedScan output;
    output.stamp_ns = center.scan.stamp_ns;
    if (output.stamp_ns != decision->stamp_ns) throw std::logic_error("visibility_window_alignment");
    const auto &points = center.scan.points_W;
    std::vector<size_t> kept;
    for (size_t i = 0; i < points.size(); ++i) {
        if (center.rejected[i] || decision->labels[i] == VisibilityLabel::Dynamic) {
            output.dynamic_W.push_back(points[i]);
            output.dynamic_indices.push_back(static_cast<uint32_t>(i));
        } else if (decision->labels[i] == VisibilityLabel::Static) {
            output.confirmed_W.push_back(points[i]);
            kept.push_back(i);
        } else {
            ++output.unknown;
        }
    }

    // 静止起步也能积累跨时刻观测；位移与转角仍采用原先的关键帧阈值。
    const auto &pose = center.T_W_I;
    const bool due = !last_pose_ || output.stamp_ns - last_commit_ns_ >= 500'000'000 ||
        (pose.translation() - last_pose_->translation()).norm() >= 0.5 ||
        Eigen::AngleAxisd(last_pose_->linear().transpose() * pose.linear()).angle() >= 0.2;
    output.keyframe = due && kept.size() >= 20;
    if (!output.keyframe && center.cleared.empty()) return output;

    KeyframeObservationBatch batch;
    batch.keyframe_id = next_id_++;
    batch.stamp_ns = output.stamp_ns;
    batch.T_W_I = pose;
    batch.calibration_revision = center.calibration_revision;
    const Eigen::Isometry3d inverse = pose.inverse();
    if (output.keyframe) {
        last_pose_ = pose;
        last_commit_ns_ = output.stamp_ns;
        std::array<const VisualPatchEvidence *, 7> views{};
        for (size_t i = 0; i < frames_.size(); ++i) {
            if (frames_[i].camera) views[i] = &*frames_[i].camera;
        }
        std::map<uint64_t, std::vector<size_t>> groups;
        for (size_t i : kept) groups[UnifiedReversibleMap::pack_grid_surface_id(points[i])].push_back(i);
        const size_t stride = std::max<size_t>(1, (groups.size() + 511) / 512);
        size_t group_index = 0;
        for (const auto &[id, indices] : groups) {
            auto &surface = batch.lidar_clusters.emplace_back();
            surface.surface_id = id;
            Cluster10d stats;
            for (size_t i : indices) {
                surface.points_I.emplace_back(inverse * points[i]);
                stats.add_point(points[i]);
            }
            // 沿用有界正射线历史，保留位姿修订的原始重放依据。
            if (group_index++ % stride == 0) {
                auto &hit = batch.rays.emplace_back();
                hit.keyframe_id = batch.keyframe_id;
                hit.stamp_ns = batch.stamp_ns;
                hit.surface_id = id;
                hit.origin_I = inverse * center.scan.origin_W;
                hit.hit_point_I = surface.points_I.front();
                hit.calibration_revision = batch.calibration_revision;
            }
            // 纹理只作同面证据，不重复增加占据权重。
            if (!views[3] || indices.size() < 5) continue;
            const auto plane = stats.eigen_geometry();
            if (!plane.valid || plane.spectral_gap < 1e-4 || plane.eigenvalues_asc[0] > 0.08 * 0.08)
                continue;
            const auto dist = [&](size_t i) { return (points[i] - plane.centroid).squaredNorm(); };
            const auto best = *std::min_element(indices.begin(), indices.end(),
                [&](size_t a, size_t b) { return dist(a) < dist(b); });
            ++output.patch_trials;
            auto checked = verify_texture(views, decision->hit_masks[best], points[best], plane.normal);
            if (checked) {
                checked->keyframe_id = batch.keyframe_id;
                batch.visual_patches.emplace_back(id, std::move(*checked));
                ++output.patches;
            }
        }
    }

    for (const auto &cr : center.cleared) {
        auto &ray = batch.rays.emplace_back();
        ray.keyframe_id = batch.keyframe_id;
        ray.surface_id = UnifiedReversibleMap::pack_grid_surface_id(cr.voxel_center_W);
        ray.stamp_ns = cr.stamp_ns;
        ray.origin_I = inverse * cr.origin_W;
        ray.hit_point_I = inverse * cr.ray_hit_W;
        ray.is_hit = false;
        ray.pose_valid = cr.pose_valid;
        ray.extrinsic_valid = cr.extrinsic_valid;
        ray.in_fov = true;
        ray.calibration_revision = cr.calibration_revision;
    }
    map.ingest_keyframe(batch);
    return output;
}

}
