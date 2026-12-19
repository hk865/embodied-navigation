// 薄 C ABI 封装：供 Python ctypes 零依赖验证与基准测速使用。
#include "spherical_occupancy_core.hpp"

#include <cstring>
#include <vector>

extern "C" {

void *midterm_occ_create(int preset_id) {
    midterm_occ::Config cfg;
    if (preset_id == 0)
        cfg.profile = midterm_occ::make_profile_kitti64();
    else if (preset_id == 1)
        cfg.profile = midterm_occ::make_profile_os1_32();
    else if (preset_id == 2)
        cfg.profile = midterm_occ::make_profile_mid360();
    else
        cfg.profile = midterm_occ::make_profile_avia();
    return new midterm_occ::SphericalOccupancyCore(cfg);
}

void midterm_occ_destroy(void *handle) {
    delete static_cast<midterm_occ::SphericalOccupancyCore *>(handle);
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
    if (!handle)
        return -1;
    auto *core = static_cast<midterm_occ::SphericalOccupancyCore *>(handle);
    midterm_occ::BackwardResult bw;
    core->process_frame(frame_id, stamp_ns, R_w_l, t_w_l, pts_lidar, n_pts,
                        support_mask_opt, surfaces, n_surfaces, out_dynamic_mask,
                        surfaces && n_surfaces > 0 ? &bw : nullptr,
                        support_height_opt);
    if (out_evicted_count)
        *out_evicted_count = bw.evicted_ids.size();
    if (out_split_count)
        *out_split_count = bw.split_ids.size();
    if (out_evicted_ids && max_evicted > 0) {
        const size_t n_copy = std::min(max_evicted, bw.evicted_ids.size());
        std::memcpy(out_evicted_ids, bw.evicted_ids.data(), n_copy * sizeof(int64_t));
    }
    return 0;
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
    if (!handle)
        return -1;
    auto *core = static_cast<midterm_occ::SphericalOccupancyCore *>(handle);
    midterm_occ::BackwardResult bw;
    core->process_frame(frame_id, stamp_ns, R_w_l, t_w_l, pts_lidar, n_pts,
                        support_mask_opt, surfaces, n_surfaces, out_dynamic_mask,
                        surfaces && n_surfaces > 0 ? &bw : nullptr);
    if (out_evicted_count)
        *out_evicted_count = bw.evicted_ids.size();
    if (out_split_count)
        *out_split_count = bw.split_ids.size();
    if (out_evicted_ids && max_evicted > 0) {
        const size_t n_copy = std::min(max_evicted, bw.evicted_ids.size());
        std::memcpy(out_evicted_ids, bw.evicted_ids.data(), n_copy * sizeof(int64_t));
    }
    return 0;
}

} // extern "C"
