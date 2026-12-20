// 薄 C ABI 封装：供 Python ctypes 零依赖验证、对齐单测与基准测速使用。
#include "dynamic_tracker_core.hpp"
#include "shadow_tracker_core.hpp"
#include "spherical_occupancy_core.hpp"

#include <algorithm>
#include <cstring>
#include <vector>

namespace {
inline midterm_occ::ProjectionProfile profile_from_id(int preset_id) {
    if (preset_id == 0) return midterm_occ::make_profile_kitti64();
    if (preset_id == 1) return midterm_occ::make_profile_os1_32();
    if (preset_id == 2) return midterm_occ::make_profile_mid360();
    return midterm_occ::make_profile_avia();
}
} // namespace

extern "C" {

void *midterm_occ_create(int preset_id) {
    midterm_occ::Config cfg;
    cfg.profile = profile_from_id(preset_id);
    return new midterm_occ::SphericalOccupancyCore(cfg);
}

void *midterm_occ_create_ex(int preset_id, int auto_calibrate,
                            double voxel_downsample_m, double sigma_r_m,
                            double sigma_beam_rad, int enable_cluster_voting) {
    midterm_occ::Config cfg;
    cfg.profile = profile_from_id(preset_id);
    cfg.auto_calibrate_sensor = (auto_calibrate != 0);
    if (voxel_downsample_m > 0.0) cfg.voxel_downsample_m = voxel_downsample_m;
    if (sigma_r_m > 0.0) cfg.sigma_r_m = sigma_r_m;
    if (sigma_beam_rad > 0.0) cfg.sigma_beam_rad = sigma_beam_rad;
    cfg.enable_cluster_voting = (enable_cluster_voting != 0);
    return new midterm_occ::SphericalOccupancyCore(cfg);
}

void midterm_occ_destroy(void *handle) {
    delete static_cast<midterm_occ::SphericalOccupancyCore *>(handle);
}

int midterm_occ_get_profile(void *handle, int *az_bins, int *el_bins,
                            double *el_min, double *el_max,
                            double *max_range, double *support_cell,
                            int *full_360) {
    if (!handle) return -1;
    const auto &p = static_cast<midterm_occ::SphericalOccupancyCore *>(handle)->config().profile;
    if (az_bins) *az_bins = p.az_bins;
    if (el_bins) *el_bins = p.el_bins;
    if (el_min) *el_min = p.el_min_deg;
    if (el_max) *el_max = p.el_max_deg;
    if (max_range) *max_range = p.max_range;
    if (support_cell) *support_cell = p.support_cell_size;
    if (full_360) *full_360 = p.full_360 ? 1 : 0;
    return 0;
}

void midterm_occ_estimate_support(const double *pts_w, size_t n_pts,
                                  double cell_size, double max_tilt_deg, double plane_tol_m,
                                  uint8_t *out_mask) {
    midterm_occ::estimate_support_mask(pts_w, n_pts, cell_size, max_tilt_deg, plane_tol_m, out_mask);
}

void midterm_occ_estimate_support_with_height(const double *pts_w, size_t n_pts,
                                              double cell_size, double max_tilt_deg, double plane_tol_m,
                                              uint8_t *out_mask, double *out_height_opt) {
    midterm_occ::estimate_support_mask(pts_w, n_pts, cell_size, max_tilt_deg, plane_tol_m, out_mask, out_height_opt);
}

void midterm_occ_estimate_support_stats(const double *pts_w, size_t n_pts,
                                        double cell_size, double max_tilt_deg, double plane_tol_m,
                                        double sigma_r_m, int adaptive_tol,
                                        uint8_t *out_mask, double *out_height, double *out_min_obj_h) {
    midterm_occ::estimate_support_mask(pts_w, n_pts, cell_size, max_tilt_deg, plane_tol_m,
                                       out_mask, out_height, sigma_r_m, adaptive_tol != 0, out_min_obj_h);
}

int midterm_occ_process_frame_full(
    void *handle, void *tracker_handle,
    int64_t frame_id, int64_t stamp_ns,
    const double *R_w_l, const double *t_w_l,
    const float *pts_lidar, size_t n_pts,
    const uint8_t *support_mask_opt,
    const double *support_height_opt,
    const double *support_min_obj_h_opt,
    const midterm_occ::SurfaceInput *surfaces, size_t n_surfaces,
    uint8_t *out_dynamic_mask,
    int64_t *out_evicted_ids, size_t max_evicted,
    size_t *out_evicted_count,
    size_t *out_split_count,
    size_t *out_cluster_count,
    midterm_track::DynamicTrackSnapshotC *out_tracks, size_t max_tracks,
    size_t *out_track_count) {
    if (!handle)
        return -1;
    auto *core = static_cast<midterm_occ::SphericalOccupancyCore *>(handle);
    midterm_occ::BackwardResult bw;
    core->process_frame(frame_id, stamp_ns, R_w_l, t_w_l, pts_lidar, n_pts,
                        support_mask_opt, surfaces, n_surfaces, out_dynamic_mask,
                        surfaces && n_surfaces > 0 ? &bw : nullptr,
                        support_height_opt, support_min_obj_h_opt);
    if (out_evicted_count) *out_evicted_count = bw.evicted_ids.size();
    if (out_split_count) *out_split_count = bw.split_ids.size();
    if (out_evicted_ids && max_evicted > 0) {
        const size_t n_copy = std::min(max_evicted, bw.evicted_ids.size());
        std::memcpy(out_evicted_ids, bw.evicted_ids.data(), n_copy * sizeof(int64_t));
    }
    const auto &clusters = core->last_dynamic_clusters();
    if (out_cluster_count) *out_cluster_count = clusters.size();
    if (tracker_handle) {
        auto *trk = static_cast<midterm_track::MidtermDynamicTrackerCore *>(tracker_handle);
        auto snaps = trk->update_from_clusters(clusters, stamp_ns);
        if (out_track_count) *out_track_count = snaps.size();
        if (out_tracks && max_tracks > 0) {
            const size_t n_copy = std::min(max_tracks, snaps.size());
            std::memcpy(out_tracks, snaps.data(), n_copy * sizeof(midterm_track::DynamicTrackSnapshotC));
        }
    } else if (out_track_count) {
        *out_track_count = 0;
    }
    return 0;
}

int midterm_occ_process_frame_with_height(
    void *handle, int64_t frame_id, int64_t stamp_ns,
    const double *R_w_l, const double *t_w_l,
    const float *pts_lidar, size_t n_pts,
    const uint8_t *support_mask_opt,
    const double *support_height_opt,
    const midterm_occ::SurfaceInput *surfaces, size_t n_surfaces,
    uint8_t *out_dynamic_mask,
    int64_t *out_evicted_ids, size_t max_evicted,
    size_t *out_evicted_count,
    size_t *out_split_count) {
    return midterm_occ_process_frame_full(
        handle, nullptr, frame_id, stamp_ns, R_w_l, t_w_l, pts_lidar, n_pts,
        support_mask_opt, support_height_opt, nullptr, surfaces, n_surfaces,
        out_dynamic_mask, out_evicted_ids, max_evicted, out_evicted_count, out_split_count,
        nullptr, nullptr, 0, nullptr);
}

int midterm_occ_process_frame(
    void *handle, int64_t frame_id, int64_t stamp_ns,
    const double *R_w_l, const double *t_w_l,
    const float *pts_lidar, size_t n_pts,
    const uint8_t *support_mask_opt,
    const midterm_occ::SurfaceInput *surfaces, size_t n_surfaces,
    uint8_t *out_dynamic_mask,
    int64_t *out_evicted_ids, size_t max_evicted,
    size_t *out_evicted_count,
    size_t *out_split_count) {
    return midterm_occ_process_frame_full(
        handle, nullptr, frame_id, stamp_ns, R_w_l, t_w_l, pts_lidar, n_pts,
        support_mask_opt, nullptr, nullptr, surfaces, n_surfaces,
        out_dynamic_mask, out_evicted_ids, max_evicted, out_evicted_count, out_split_count,
        nullptr, nullptr, 0, nullptr);
}

void *midterm_tracker_create() {
    return new midterm_track::MidtermDynamicTrackerCore();
}

void midterm_tracker_destroy(void *handle) {
    delete static_cast<midterm_track::MidtermDynamicTrackerCore *>(handle);
}

int midterm_tracker_update_clusters(
    void *handle, int64_t stamp_ns,
    const double *R_curr_prev, const double *t_curr_prev,
    size_t n_clusters,
    const double *centers, const double *extents,
    const int *seed_counts, const int *point_counts,
    const double *pts_flat, const size_t *pts_offsets,
    midterm_track::DynamicTrackSnapshotC *out_tracks, size_t max_tracks,
    size_t *out_track_count) {
    if (!handle) return -1;
    auto *trk = static_cast<midterm_track::MidtermDynamicTrackerCore *>(handle);
    std::vector<midterm_occ::DynamicClusterC> cls;
    cls.reserve(n_clusters);
    for (size_t i = 0; i < n_clusters; ++i) {
        midterm_occ::DynamicClusterC c;
        std::memcpy(c.center, centers + 3 * i, 3 * sizeof(double));
        std::memcpy(c.extent_xyz, extents + 3 * i, 3 * sizeof(double));
        c.seed_count = seed_counts[i];
        c.point_count = point_counts[i];
        if (pts_flat && pts_offsets) {
            const size_t s = pts_offsets[i];
            const size_t e = pts_offsets[i + 1];
            if (e > s) c.icp_pts.assign(pts_flat + 3 * s, pts_flat + 3 * e);
        }
        cls.push_back(std::move(c));
    }
    auto snaps = trk->update_from_clusters(cls, stamp_ns, R_curr_prev, t_curr_prev);
    if (out_track_count) *out_track_count = snaps.size();
    if (out_tracks && max_tracks > 0) {
        const size_t n_copy = std::min(max_tracks, snaps.size());
        std::memcpy(out_tracks, snaps.data(), n_copy * sizeof(midterm_track::DynamicTrackSnapshotC));
    }
    return 0;
}

void midterm_occ_set_policy(void *handle, int kf_retention_policy, int enable_shadow_candidates) {
    if (!handle) return;
    auto *core = static_cast<midterm_occ::SphericalOccupancyCore *>(handle);
    core->set_kf_retention_policy(kf_retention_policy);
    core->set_enable_shadow_candidates(enable_shadow_candidates != 0);
}

void *midterm_shadow_tracker_create(int enable_moving_continuation) {
    midterm_shadow::ShadowConfig cfg;
    cfg.enable_moving_continuation = (enable_moving_continuation != 0);
    return new midterm_shadow::ShadowMidtermTrackerCore(cfg);
}

void midterm_shadow_tracker_destroy(void *handle) {
    delete static_cast<midterm_shadow::ShadowMidtermTrackerCore *>(handle);
}

int midterm_occ_process_frame_adaptive_with_ids(
    void *occ_handle, void *shadow_handle,
    int64_t frame_id, int64_t stamp_ns,
    const double *R_w_l, const double *t_w_l,
    const float *pts_lidar, size_t n_pts,
    const uint8_t *support_mask_opt,
    const double *support_height_opt,
    const double *support_min_obj_h_opt,
    const midterm_occ::SurfaceInput *surfaces, size_t n_surfaces,
    uint8_t *out_dynamic_mask,
    int32_t *out_point_track_ids,
    int32_t *out_candidate_track_ids,
    int64_t *out_evicted_ids, size_t max_evicted,
    size_t *out_evicted_count,
    size_t *out_split_count,
    midterm_track::DynamicTrackSnapshotC *out_tracks, size_t max_tracks,
    size_t *out_track_count) {
    if (!occ_handle) return -1;
    auto *core = static_cast<midterm_occ::SphericalOccupancyCore *>(occ_handle);
    midterm_occ::BackwardResult bw;
    core->process_frame(frame_id, stamp_ns, R_w_l, t_w_l, pts_lidar, n_pts,
                        support_mask_opt, surfaces, n_surfaces, out_dynamic_mask,
                        surfaces && n_surfaces > 0 ? &bw : nullptr,
                        support_height_opt, support_min_obj_h_opt);
    if (out_evicted_count) *out_evicted_count = bw.evicted_ids.size();
    if (out_split_count) *out_split_count = bw.split_ids.size();
    if (out_evicted_ids && max_evicted > 0) {
        const size_t n_copy = std::min(max_evicted, bw.evicted_ids.size());
        std::memcpy(out_evicted_ids, bw.evicted_ids.data(), n_copy * sizeof(int64_t));
    }
    if (shadow_handle) {
        auto *sh = static_cast<midterm_shadow::ShadowMidtermTrackerCore *>(shadow_handle);
        std::vector<midterm_occ::ShadowClusterCandidateC> cands = core->last_shadow_candidates();
        if (sh->config().enable_moving_continuation) {
            auto mpreds = sh->moving_predictions(stamp_ns);
            if (!mpreds.empty()) {
                core->extract_continuation_candidates(mpreds, sh->config().assoc_max_dist_m, cands);
            }
        }
        auto snaps = sh->update(cands, stamp_ns, t_w_l, out_dynamic_mask, n_pts,
                                out_point_track_ids, out_candidate_track_ids);
        if (out_track_count) *out_track_count = snaps.size();
        if (out_tracks && max_tracks > 0) {
            const size_t n_copy = std::min(max_tracks, snaps.size());
            std::memcpy(out_tracks, snaps.data(), n_copy * sizeof(midterm_track::DynamicTrackSnapshotC));
        }
    } else {
        if (out_point_track_ids) std::fill(out_point_track_ids, out_point_track_ids + n_pts, -1);
        if (out_candidate_track_ids) std::fill(out_candidate_track_ids, out_candidate_track_ids + n_pts, -1);
        if (out_track_count) *out_track_count = 0;
    }
    return 0;
}

int midterm_occ_process_frame_adaptive(
    void *occ_handle, void *shadow_handle,
    int64_t frame_id, int64_t stamp_ns,
    const double *R_w_l, const double *t_w_l,
    const float *pts_lidar, size_t n_pts,
    const uint8_t *support_mask_opt,
    const double *support_height_opt,
    const double *support_min_obj_h_opt,
    const midterm_occ::SurfaceInput *surfaces, size_t n_surfaces,
    uint8_t *out_dynamic_mask,
    int64_t *out_evicted_ids, size_t max_evicted,
    size_t *out_evicted_count,
    size_t *out_split_count,
    midterm_track::DynamicTrackSnapshotC *out_tracks, size_t max_tracks,
    size_t *out_track_count) {
    return midterm_occ_process_frame_adaptive_with_ids(
        occ_handle, shadow_handle, frame_id, stamp_ns, R_w_l, t_w_l, pts_lidar, n_pts,
        support_mask_opt, support_height_opt, support_min_obj_h_opt, surfaces, n_surfaces,
        out_dynamic_mask, nullptr, nullptr, out_evicted_ids, max_evicted,
        out_evicted_count, out_split_count, out_tracks, max_tracks, out_track_count);
}

} // extern "C"
