// UnifiedFrontendMap 后端修订重放、滚动 checkpoint 与流式重置实现。
// 核心负责校验基版/参考帧/正交位姿与快照元数据；运行时负责可重放账本、锚定里程计映射与 COW 视图。
#include "unified_frontend_map_internal.hpp"
#include "unified_frontend_estimator_internal.hpp"

#include <Eigen/Geometry>
#include <algorithm>
#include <cmath>
#include <map>
#include <memory>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace embodied_navigation::live_frontend {
namespace detail {
namespace {

bool pose_equals(const Eigen::Isometry3d &a, const Eigen::Isometry3d &b) noexcept {
    if (!a.matrix().allFinite() || !b.matrix().allFinite()) return false;
    return (a.translation() - b.translation()).norm() <= 1e-12 &&
           (a.linear() - b.linear()).cwiseAbs().maxCoeff() <= 1e-12;
}

// 重放中间位姿的宽容正交检查（输入更新位姿已由严格门槛 <=1e-4 校验，乘积误差上界约 1e-3）。
bool acceptable_replay_pose(const Eigen::Isometry3d &T) noexcept {
    if (!T.matrix().allFinite()) return false;
    const Eigen::Matrix3d R = T.linear();
    return (R.transpose() * R - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff() <= 1e-3 &&
           R.determinant() > 0.4;
}

struct DeltaValidation {
    bool ok = false;
    std::string rejection_reason;
    Eigen::Isometry3d T_map_odom_new = Eigen::Isometry3d::Identity();
    // 全部关键帧与重放记录的有效地图位姿（用于 shadow 重放与参考图重定向）。
    std::map<uint64_t, Eigen::Isometry3d> effective_poses;
};

// 在触碰核心与运行时任何状态前完成全部原子校验；拒绝原因与核心侧保持同名。
DeltaValidation validate_delta_locked(const RuntimeState &st, const unified_map::SnapshotMetadata &meta_now,
                                      const unified_map::BackendDeltaProposal &delta) {
    DeltaValidation out;
    if (delta.reset_generation != meta_now.reset_generation) {
        out.rejection_reason = "stale_reset_generation";
        return out;
    }
    if (delta.calibration_revision != meta_now.calibration_revision) {
        out.rejection_reason = "calibration_revision_mismatch";
        return out;
    }
    if (delta.base_snapshot_id == 0) {
        out.rejection_reason = "invalid_base_snapshot_id";
        return out;
    }
    // 运行时快照史核验基版元数据水位（防伪造 999999 等旧版/未来版水位）。
    const unified_map::SnapshotMetadata *base_meta = nullptr;
    for (auto it = st.snapshot_history.rbegin(); it != st.snapshot_history.rend(); ++it) {
        if (it->snapshot_id == delta.base_snapshot_id) {
            base_meta = &(*it);
            break;
        }
    }
    if (base_meta == nullptr || delta.base_snapshot_id != meta_now.snapshot_id) {
        out.rejection_reason = "base_snapshot_not_found";
        return out;
    }
    if (base_meta->geometry_dependencies_hash != meta_now.geometry_dependencies_hash ||
        (delta.geometry_dependencies_hash && *delta.geometry_dependencies_hash != meta_now.geometry_dependencies_hash)) {
        out.rejection_reason = "geometry_dependencies_mismatch";
        return out;
    }
    if (delta.base_observation_watermark != base_meta->observation_watermark) {
        out.rejection_reason = "base_observation_watermark_mismatch";
        return out;
    }
    // 参考帧与修订位姿必须在当前关键帧位姿表中存在且满足旋转正交/有限性门槛。
    if (delta.correction_reference_keyframe_id == 0 ||
        st.keyframe_poses.find(delta.correction_reference_keyframe_id) == st.keyframe_poses.end()) {
        out.rejection_reason = "unknown_correction_reference_keyframe";
        return out;
    }
    for (const auto &[kf_id, pose] : delta.updated_keyframe_poses) {
        if (kf_id < st.earliest_replayable_kf_id) {
            out.rejection_reason = "keyframe_evicted";
            return out;
        }
        if (st.keyframe_poses.find(kf_id) == st.keyframe_poses.end()) {
            out.rejection_reason = "unknown_keyframe_id";
            return out;
        }
        if (!pose.matrix().allFinite()) {
            out.rejection_reason = "non_finite_pose";
            return out;
        }
        const Eigen::Matrix3d R = pose.linear();
        const double ortho_err = (R.transpose() * R - Eigen::Matrix3d::Identity()).cwiseAbs().maxCoeff();
        if (!(ortho_err <= 1e-4) || !(R.determinant() > 0.5)) {
            out.rejection_reason = "invalid_rotation";
            return out;
        }
    }
    // 越过补丁留存水位的修订不能把失去归属的历史纹素重新挂到新补丁上。
    for (const auto &record : st.replay_ledger) {
        if (!delta.updated_keyframe_poses.count(record.keyframe_id)) continue;
        for (const auto &sample : record.batch.observed_texels) {
            const auto it = st.surfaces.find(sample.surface_id);
            if (it == st.surfaces.end() || record.keyframe_id > it->second.patch_eviction_watermark) continue;
            const auto &patches = it->second.patches;
            if (sample.patch_id != 0 && std::none_of(patches.begin(), patches.end(), [&](const auto &p) {
                    return p->patch_id == sample.patch_id;
                })) {
                out.rejection_reason = "patch_history_evicted";
                return out;
            }
        }
    }
    // 锚定变换：ref 未修订时锚移恒等；ref 被修订时 T_map_odom_new = new_ref * old_ref^{-1} * T_map_odom_old。
    const Eigen::Isometry3d old_ref = st.keyframe_poses.at(delta.correction_reference_keyframe_id);
    Eigen::Isometry3d T_map_odom_new = st.T_map_odom;
    const auto ref_new_it = delta.updated_keyframe_poses.find(delta.correction_reference_keyframe_id);
    if (ref_new_it != delta.updated_keyframe_poses.end()) {
        T_map_odom_new = ref_new_it->second * old_ref.inverse() * st.T_map_odom;
    }
    if (!acceptable_replay_pose(T_map_odom_new)) {
        out.rejection_reason = "non_finite_anchor_transform";
        return out;
    }
    out.T_map_odom_new = T_map_odom_new;
    // 仅接受当前基版，未修订帧保持原位姿。
    out.effective_poses = st.keyframe_poses;
    for (const auto &[kf, pose] : delta.updated_keyframe_poses) out.effective_poses[kf] = pose;
    for (const CommittedFrameRecord &rec : st.replay_ledger) {
        Eigen::Isometry3d resolved = rec.T_W_I;
        const auto upd_it = delta.updated_keyframe_poses.find(rec.keyframe_id);
        if (upd_it != delta.updated_keyframe_poses.end()) {
            resolved = upd_it->second;
        }
        if (!acceptable_replay_pose(resolved)) {
            out.rejection_reason = "non_finite_resolved_pose";
            return out;
        }
        out.effective_poses[rec.keyframe_id] = resolved;
    }
    out.ok = true;
    return out;
}

bool image_pose_changed(const ReferenceImage &img, const std::map<uint64_t, Eigen::Isometry3d> &effective_poses) {
    const auto pose_it = effective_poses.find(img.evidence.keyframe_id);
    if (pose_it == effective_poses.end()) return false;
    // 由旧证据反推其对应地图位姿：T_C_W = T_C_I * T_W_I^{-1} => T_W_I = T_C_W^{-1} * T_C_I。
    const Eigen::Isometry3d old_implied = img.evidence.T_C_W.inverse() * img.T_C_I;
    return (old_implied.translation() - pose_it->second.translation()).norm() > 1e-12 ||
           (old_implied.linear() - pose_it->second.linear()).cwiseAbs().maxCoeff() > 1e-12;
}

bool batch_needs_rewrite(const FrameMapCommitBatch &batch, const Eigen::Isometry3d &effective_pose,
                         const std::map<uint64_t, Eigen::Isometry3d> &effective_poses) {
    if (!pose_equals(batch.T_W_I, effective_pose)) return true;
    if (batch.reference_image && image_pose_changed(*batch.reference_image, effective_poses)) return true;
    for (const auto &sample : batch.observed_texels) {
        if (sample.observation.source && image_pose_changed(*sample.observation.source, effective_poses)) return true;
    }
    return false;
}

// 写时复制重定向参考图像：按当前有效位姿克隆 ReferenceImage 并更新 evidence.T_C_W；
// 绝不原地修改旧 ReferenceImage 或旧纹理补丁，保证旧视图与旧 texel 来源跨 delta/reset 保持不变。
void retarget_reference_images(FrameMapCommitBatch &batch,
                               const std::map<uint64_t, Eigen::Isometry3d> &effective_poses) {
    std::unordered_map<const ReferenceImage *, std::shared_ptr<const ReferenceImage>> remap;
    const auto retarget = [&](std::shared_ptr<const ReferenceImage> &img) {
        if (!img) return;
        const auto cached = remap.find(img.get());
        if (cached != remap.end()) {
            img = cached->second;
            return;
        }
        const auto pose_it = effective_poses.find(img->evidence.keyframe_id);
        if (pose_it == effective_poses.end()) return; // 历史来源不在本帧重放范围时原样保留
        const Eigen::Isometry3d &T_W_I_new = pose_it->second;
        const Eigen::Isometry3d old_implied = img->evidence.T_C_W.inverse() * img->T_C_I;
        if ((old_implied.translation() - T_W_I_new.translation()).norm() <= 1e-12 &&
            (old_implied.linear() - T_W_I_new.linear()).cwiseAbs().maxCoeff() <= 1e-12) {
            return;
        }
        auto clone = std::make_shared<ReferenceImage>(*img);
        clone->evidence.T_C_W = img->T_C_I * T_W_I_new.inverse();
        remap.emplace(img.get(), clone);
        img = clone;
    };
    if (batch.reference_image) retarget(batch.reference_image);
    for (auto &sample : batch.observed_texels) {
        if (sample.observation.source) retarget(sample.observation.source);
    }
}

} // namespace
} // namespace detail

unified_map::UnifiedReversibleMap::CommitResult
UnifiedFrontendMap::apply_backend_delta(const unified_map::BackendDeltaProposal &delta) {
    using namespace detail;
    std::lock_guard<std::mutex> lock(runtime_->mutex);
    RuntimeState &st = *runtime_;
    const unified_map::SnapshotMetadata meta_now = reversible_core_->current_metadata();
    const DeltaValidation validation = validate_delta_locked(st, meta_now, delta);
    if (!validation.ok) {
        unified_map::UnifiedReversibleMap::CommitResult res;
        res.committed = false;
        res.rejection_reason = validation.rejection_reason;
        return res;
    }

    // ---------- 1. 构建 shadow：从滚动 checkpoint（或空态）复制并按有效位姿重放整个 ledger ----------
    // 重放从 0 重算几何、占据/穿空/生命周期、视角与纹素 Welford/精度，避免截断减法与旧关联残留。
    RuntimeState shadow;
    static_cast<RuntimeMapState &>(shadow) = st.checkpoint;
    shadow.earliest_replayable_kf_id = st.earliest_replayable_kf_id;
    std::map<size_t, FrameMapCommitBatch> rewritten_batches;
    for (size_t i = 0; i < st.replay_ledger.size(); ++i) {
        const CommittedFrameRecord &rec = st.replay_ledger[i];
        const auto pose_it = validation.effective_poses.find(rec.keyframe_id);
        const Eigen::Isometry3d effective = pose_it != validation.effective_poses.end() ? pose_it->second : rec.T_W_I;
        // 即使本帧未改姿，之前修订的墙面也会改变最近交点、表面编号与命中分类。
        const bool redo_rays = !rec.batch.measured_returns.empty() || !rec.batch.rays.empty();
        if (!redo_rays && !batch_needs_rewrite(rec.batch, effective, validation.effective_poses)) {
            apply_commit_batch_to_state(shadow, config_, rec.batch, effective);
            continue;
        }
        FrameMapCommitBatch rewrite = rec.batch;
        rewrite.T_W_I = effective;
        retarget_reference_images(rewrite, validation.effective_poses);
        if (redo_rays) {
            rebuild_published_view(shadow, config_, meta_now);
            rewrite.rays = estimator_internal::build_rays(*shadow.published_view, rewrite.measured_returns,
                                                          effective, rewrite.pose_cov);
        }
        apply_commit_batch_to_state(shadow, config_, rewrite, effective);
        rewritten_batches.emplace(i, std::move(rewrite));
    }

    // ---------- 2. 核心原子提交：核心自身先完成全部校验再变更，失败即返回且运行时未被触碰 ----------
    unified_map::UnifiedReversibleMap::CommitResult res = reversible_core_->commit_backend_delta(
        delta, unified_map::GeometryDigest::surfaces(shadow.surfaces));
    if (!res.committed) return res;
    const unified_map::SnapshotMetadata meta_after = reversible_core_->current_metadata();

    // ---------- 3. 统计重分桶面数并更新账本有效位姿/重写批次（切换前准备） ----------
    uint32_t rebucketed = 0;
    for (const auto &[sid, old_s] : st.surfaces) {
        const auto it = shadow.surfaces.find(sid);
        if (it != shadow.surfaces.end() && !(it->second.center_voxel == old_s.center_voxel)) ++rebucketed;
    }
    res.rebucketed_surfaces = rebucketed;
    for (size_t i = 0; i < st.replay_ledger.size(); ++i) {
        CommittedFrameRecord &rec = st.replay_ledger[i];
        const auto pose_it = validation.effective_poses.find(rec.keyframe_id);
        const Eigen::Isometry3d effective = pose_it != validation.effective_poses.end() ? pose_it->second : rec.T_W_I;
        rec.T_W_I = effective;
        rec.batch.T_W_I = effective;
        const auto rewrite_it = rewritten_batches.find(i);
        if (rewrite_it != rewritten_batches.end()) rec.batch = std::move(rewrite_it->second);
    }

    // ---------- 4. 发布与核心 meta 完全一致的新视图，并一次性切换运行时状态 ----------
    rebuild_published_view(shadow, config_, meta_after);
    static_cast<RuntimeMapState &>(st) = std::move(static_cast<RuntimeMapState &>(shadow));
    st.T_map_odom = validation.T_map_odom_new;
    st.snapshot_history.push_back(meta_after);
    while (st.snapshot_history.size() > kMaxSnapshotHistory) st.snapshot_history.pop_front();
    return res;
}

void UnifiedFrontendMap::trigger_reset() {
    using namespace detail;
    std::lock_guard<std::mutex> lock(runtime_->mutex);
    reversible_core_->trigger_reset();
    const unified_map::SnapshotMetadata meta = reversible_core_->current_metadata();
    RuntimeState &st = *runtime_;
    // 旧一代 patch id 保持全局单调不回退，避免跨代复用编号。
    const uint64_t keep_next_patch_id = st.next_patch_id;
    static_cast<RuntimeMapState &>(st) = RuntimeMapState{};
    st.next_patch_id = keep_next_patch_id;
    st.replay_ledger.clear();
    st.checkpoint = RuntimeMapState{};
    st.checkpoint.next_patch_id = keep_next_patch_id;
    st.T_map_odom = Eigen::Isometry3d::Identity();
    st.snapshot_history.clear();
    st.snapshot_history.push_back(meta);
    // RuntimeMapState 默认即：空表面/空索引/空关键帧/空参考池/next_surface_id=1/
    // bootstrap_allowed=true/earliest_replayable_kf_id=0；旧视图对象与旧 patch 保持不变。
    rebuild_published_view(st, config_, meta);
}

} // namespace embodied_navigation::live_frontend
