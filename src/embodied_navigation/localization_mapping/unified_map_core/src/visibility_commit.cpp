#include "embodied_navigation/unified_map_core/visibility_commit.hpp"
#include "embodied_navigation/unified_map_core/adaptive_surface.hpp"

#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace embodied_navigation::unified_map {

namespace {

using Vec = Eigen::Vector3d;
using Plane = UnifiedReversibleMap::AssociationPlane;
using Planes = std::vector<Plane>;

// 每个提交只读一次现存面，按修订后的中心重建临时索引。格号是查找键，编号跟随面。
struct FrameIndex {
    std::unordered_map<uint64_t,Planes> bins;
    std::unordered_set<uint64_t> occupied;

    explicit FrameIndex(const UnifiedReversibleMap &map) {
        const auto prior = map.association_planes();
        bins.reserve(prior.size());
        occupied.reserve(prior.size());
        for (const auto &p : prior) {
            bins[UnifiedReversibleMap::pack_grid_surface_id(p.center)].push_back(p);
            occupied.insert(p.id);
        }
    }

    // 旧格号使用最高位。新子面仅从低半区单调分配，避让其他来源显式写入的编号。
    uint64_t allocate(uint64_t grid, uint64_t &next) {
        if (occupied.insert(grid).second) return grid;
        while (!occupied.insert(next).second) ++next;
        return next++;
    }
};

double cost(const SurfacePart &part, const Plane &plane, const std::vector<Vec> &points) {
    const auto &g = part.geometry;
    const Vec center = g.valid ? g.centroid : points[part.indices.front()];
    if (!plane.reliable) return (center-plane.center).norm();
    double total = 0.;
    for (size_t i : part.indices) total += std::abs(plane.normal.dot(points[i]-plane.center));
    const double angle = g.valid && g.spectral_gap >= 1e-4 ?
        1.-std::abs(g.normal.dot(plane.normal)) : 0.;
    return total / part.indices.size() + 0.10*angle;
}

// 对两组与两个历史面比较两种一一指派的总代价，禁止一帧给同一个面两次命中。
std::vector<uint64_t> assign(const std::vector<SurfacePart> &parts, const std::vector<Vec> &points,
                             uint64_t grid, FrameIndex &index, uint64_t &next) {
    std::vector<uint64_t> ids(parts.size(),0);
    auto &old = index.bins[grid];
    if (old.empty()) {
        for (auto &id : ids) id = index.allocate(grid,next);
    } else if (old.size()==1) {
        const double a = cost(parts[0],old[0],points);
        if (parts.size()==2) {
            const double b = cost(parts[1],old[0],points);
            if (std::abs(a-b)<0.01 || (old[0].reliable && std::min(a,b)>0.04)) return ids;
            const size_t best = a<=b ? 0 : 1;
            ids[best] = old[0].id;
            ids[1-best] = index.allocate(grid,next);
        } else if (!old[0].reliable || a<=0.04) {
            ids[0] = old[0].id;
        } else {
            // 前景和背墙可能从不同时出现。只有可靠、明显偏离历史的面才能另建身份。
            const auto &g = parts[0].geometry;
            if (g.valid && g.spectral_gap >= 0.025*0.025 && g.eigenvalues_asc[0] <= 0.020*0.020 &&
                std::abs(old[0].normal.dot(g.centroid-old[0].center)) >= 0.08)
                ids[0] = index.allocate(grid,next);
        }
    } else {
        // 后端修订可把多个原格的面移进同一个格。只有两面均能区分时才更新。
        double best = std::numeric_limits<double>::infinity(), second = best;
        for (const auto &a : old) {
            const double left = cost(parts[0],a,points);
            for (const auto &b : old) {
                if (parts.size()==1 ? a.id!=b.id : a.id==b.id) continue;
                const double right = parts.size()==2 ? cost(parts[1],b,points) : 0.;
                if (left>0.04 || right>0.04) continue;
                const double sum = left + right;
                if (sum<best) {
                    second = best;
                    best = sum;
                    ids[0] = a.id;
                    if (parts.size()==2) ids[1] = b.id;
                } else second = std::min(second,sum);
            }
        }
        if (second-best < 0.01)
            std::fill(ids.begin(),ids.end(),0);
    }
    return ids;
}

// 清退事件来自较小的动态体素。只接受该体素内唯一受支撑的光束交点。
// 更远测距和遮挡余量仍由统一图逐面检查，模棱两可的射线不扣任何面。
uint64_t clear_target(const ClearedRayEvidence &ray, const Planes &old) {
    uint64_t result = 0;
    const Vec segment = ray.ray_hit_W-ray.origin_W;
    for (const auto &p : old) {
        if (!p.reliable) continue;
        const double den = p.normal.dot(segment);
        if (std::abs(den)<1e-6) continue;
        const double t = p.normal.dot(p.center-ray.origin_W) / den;
        if (t<=0. || t>=1.) continue;
        const Vec hit = ray.origin_W + t*segment;
        if ((hit-ray.voxel_center_W).cwiseAbs().maxCoeff() > 0.125 ||
            (hit-p.center).norm() > p.radius) continue;
        if (result) return 0;
        result = p.id;
    }
    return result;
}

} // namespace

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
    batch.association_snapshot = meta.snapshot_id;
    FrameIndex index(map);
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

        PartitionCounts counts;
        for (const auto &[grid, indices] : groups) {
            auto parts = partition_surfaces(points,indices,views,decision->hit_masks,&counts);
            const auto ids = assign(parts,points,grid,index,next_surface_id_);
            for (size_t j=0;j<parts.size();++j) {
                auto &part = parts[j];
                const uint64_t id = ids[j];
                if (!id) {
                    output.deferred_points += part.indices.size();
                    continue;
                }
                auto &surface = batch.lidar_clusters.emplace_back();
                surface.surface_id = id;
                for (size_t i : part.indices) surface.points_I.emplace_back(inverse * points[i]);
                // 每个已提交子面保留独立命中，入库时与同帧点簇合并计票。
                auto &hit = batch.rays.emplace_back();
                hit.keyframe_id = batch.keyframe_id;
                hit.stamp_ns = batch.stamp_ns;
                hit.surface_id = id;
                hit.origin_I = inverse * center.scan.origin_W;
                hit.hit_point_I = surface.points_I.front();
                hit.calibration_revision = batch.calibration_revision;
                if (part.patch) {
                    part.patch->keyframe_id = batch.keyframe_id;
                    batch.visual_patches.emplace_back(id,std::move(*part.patch));
                    ++output.patches;
                }
            }
        }
        output.geometry_splits = counts.geometry_splits;
        output.texture_splits = counts.texture_splits;
        output.patch_trials = counts.trials;
    }

    for (const auto &cr : center.cleared) {
        const auto grid = UnifiedReversibleMap::pack_grid_surface_id(cr.voxel_center_W);
        const uint64_t id = clear_target(cr,index.bins[grid]);
        if (!id) continue;
        auto &ray = batch.rays.emplace_back();
        ray.keyframe_id = batch.keyframe_id;
        ray.surface_id = id;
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
