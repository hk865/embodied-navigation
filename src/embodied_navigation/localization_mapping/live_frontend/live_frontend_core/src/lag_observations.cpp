#include "LIVMapper.h"

// 回放只读记录原前端使用的关联，窗口按到达顺序离线重解，真值不进入观测文件。
void LIVMapper::recordLagObservations(int64_t stamp_ns) {
    if (!lag_stream_.is_open()) return;
    auto put = [&](const auto &v) {
        lag_stream_.write(reinterpret_cast<const char *>(&v), sizeof(v));
    };
    auto matrix = [&](const auto &m) {
        for (Eigen::Index j = 0; j < m.cols(); ++j)
            for (Eigen::Index i = 0; i < m.rows(); ++i) put(double(m(i,j)));
    };
    put(stamp_ns);
    matrix(_state.rot_end);
    matrix(_state.pos_end);
    matrix(_state.vel_end);
    matrix(_state.bias_g);
    matrix(_state.bias_a);
    matrix(_state.gravity);
    put(double(G_m_s2 / p_imu->IMU_mean_acc_norm));
    auto &manager = *voxelmap_manager;
    put(uint32_t(manager.pv_list_.size()));
    put(uint32_t(manager.ptpl_list_.size()));
    for (const auto &row : manager.ptpl_list_) {
        put(uint32_t(row.diag_source_index_));
        matrix(extR * row.point_b_ + extT);
        matrix(row.normal_);
        put(row.d_);
        put(row.lag_precision_);
    }
    auto &v = *vio_manager;
    put(uint32_t(v.lag_patches.size()));
    if (!v.lag_patches.empty()) {
        matrix(v.lag_rotation);
        matrix(v.lag_position);
        for (const auto &patch : v.lag_patches) {
            matrix(patch.first);
            matrix(patch.second);
        }
        v.lag_patches.clear();
    }
}
