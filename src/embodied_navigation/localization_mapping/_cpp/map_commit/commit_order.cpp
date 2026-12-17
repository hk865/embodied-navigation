// 仅用于串行 MCAP 回放。每个激光时刻恰有一次正式更新，激光初图构造保持原样。
#include "LIVMapper.h"
#include "commit_order.hpp"
#include <iomanip>
#include <memory>

namespace commit_order {
namespace {
struct Trial {
    std::string mode;
    std::ofstream rows;
    bool pending = false;
    double stamp = 0.;
    M3D rotation;
    V3D translation;
    size_t lookups = 0, temporary_hits = 0, writes = 0;
    VoxelMapManager overlay;

    void clear_overlay() {
        for (auto &kv : overlay.voxel_map_) delete kv.second;
        overlay.voxel_map_.clear();
    }
    ~Trial() { clear_overlay(); }
};
thread_local Trial trial;

// 与原写图核一致，包含其负整格边界和 float 转换。用于诊断和临时树寻址。
VOXEL_LOCATION address(const V3D &point, float edge) {
    const auto index = [edge](double x) {
        float v = x / edge;
        return static_cast<int64_t>(v < 0 ? v - 1.f : v);
    };
    return {index(point.x()), index(point.y()), index(point.z())};
}

// 原树拥有裸指针，复制时立即断开指针所有权，再递归复制被触及的根。
VoxelOctoTree *clone_root(const VoxelOctoTree &src) {
    std::unique_ptr<VoxelOctoTree> root(new VoxelOctoTree(src));
    root->plane_ptr_ = nullptr;
    for (auto &child : root->leaves_) child = nullptr;
    root->plane_ptr_ = new VoxelPlane(*src.plane_ptr_);
    for (int i = 0; i < 8; ++i)
        if (src.leaves_[i]) root->leaves_[i] = clone_root(*src.leaves_[i]);
    return root.release();
}

void preview(VoxelMapManager &map) {
    auto &tmp = trial.overlay;
    tmp.config_setting_ = map.config_setting_;
    for (const auto &pv : map.pv_list_) {
        const auto key = address(pv.point_w, map.config_setting_.max_voxel_size_);
        if (tmp.voxel_map_.find(key) != tmp.voxel_map_.end()) continue;
        auto old = map.voxel_map_.find(key);
        if (old != map.voxel_map_.end()) tmp.voxel_map_[key] = clone_root(*old->second);
    }
    // 临时拟合产生的面编号不应消耗主地图的编号。
    const int id = plane_counter();
    tmp.UpdateVoxelMap(map.pv_list_);
    plane_counter() = id;
}

void commit(VoxelMapManager &map) {
    map.UpdateVoxelMap(map.pv_list_);
    ++trial.writes;
    // 保持激光时刻的裁剪中心，只改变所提交点的位置和协方差。
    if (map.config_setting_.map_sliding_en) map.mapSliding();
}
}  // namespace

void configure(const std::string &mode) {
    if (mode != "early" && mode != "late" && mode != "preview")
        throw std::invalid_argument("unknown commit order");
    trial.mode = mode;
    trial.rows.exceptions(std::ios::badbit | std::ios::failbit);
    trial.rows.open("commit.csv");
    trial.rows << std::setprecision(17)
               << "stamp,paired,applied,writes,n,normal_n,delta2,normal2,crossed,translation,angle,"
                  "roots,lookups,temporary_hits,matched\n";
}

void project(LIVMapper &m) {
    // 沿用原激光点的坐标变换与协方差传播公式。两次投影调用同一函数。
    auto &map = *m.voxelmap_manager;
    const auto &state = m._state;
    PointCloudXYZI::Ptr world(new PointCloudXYZI());
    m.transformLidar(state.rot_end, state.pos_end, m.feats_down_body, world);
    for (size_t i = 0; i < world->points.size(); ++i) {
        const auto &point = world->points[i];
        map.pv_list_[i].point_w << point.x, point.y, point.z;
        M3D cross = map.cross_mat_list_[i];
        M3D var = map.body_cov_list_[i];
        var = (state.rot_end * m.extR) * var * (state.rot_end * m.extR).transpose() +
              (-cross) * state.cov.block<3, 3>(0, 0) * (-cross).transpose() +
              state.cov.block<3, 3>(3, 3);
        map.pv_list_[i].var = var;
    }
}

void stage(LIVMapper &m) {
    auto &map = *m.voxelmap_manager;
    trial.pending = true;
    trial.stamp = m.LidarMeasures.last_lio_update_time;
    trial.rotation = m._state.rot_end;
    trial.translation = m._state.pos_end;
    trial.lookups = trial.temporary_hits = trial.writes = 0;
    if (trial.mode == "early") commit(map);
    if (trial.mode == "preview") preview(map);
}

VoxelOctoTree *lookup(const Tree &history, const VOXEL_LOCATION &key) {
    ++trial.lookups;
    const auto &overlay = trial.overlay.voxel_map_;
    auto it = overlay.find(key);
    if (it != overlay.end()) {
        ++trial.temporary_hits;
        return it->second;
    }
    auto original = history.find(key);
    return original == history.end() ? nullptr : original->second;
}

void finish(LIVMapper &m, bool paired) {
    if (!trial.pending) return;
    auto &map = *m.voxelmap_manager;
    if (paired && m.LidarMeasures.measures.back().vio_time != trial.stamp)
        throw std::logic_error("LIO/VIO stamp mismatch");
    const bool applied = paired && m.vio_manager->last_frame_ekf_updated;
    if (applied) project(m);
    // _pv_list 是激光时刻供同对图像读取的副本。仅持久写入使用视觉后投影。
    const float edge = map.config_setting_.max_voxel_size_;
    size_t normals = 0, crossed = 0;
    double delta2 = 0., normal2 = 0.;
    if (map.pv_list_.size() != m._pv_list.size())
        throw std::logic_error("geometry input size mismatch");
    for (size_t i = 0; i < map.pv_list_.size(); ++i) {
        const auto &pre = m._pv_list[i];
        const V3D &post = map.pv_list_[i].point_w;
        const V3D diff = post - pre.point_w;
        delta2 += diff.squaredNorm();
        crossed += !(address(post, edge) == address(pre.point_w, edge));
        if (pre.normal.squaredNorm() > 0.) {
            ++normals;
            const double d = pre.normal.dot(diff);
            normal2 += d*d;
        }
    }
    if (trial.mode != "early") commit(map);
    if (trial.writes != 1) throw std::logic_error("unexpected commit count");
    const auto r = Eigen::AngleAxisd(trial.rotation.transpose() * m._state.rot_end);
    trial.rows << trial.stamp << ',' << paired << ',' << applied << ',' << trial.writes << ','
               << map.pv_list_.size() << ',' << normals << ',' << delta2 << ',' << normal2 << ','
               << crossed << ',' << (m._state.pos_end - trial.translation).norm() << ',' << r.angle()
               << ',' << trial.overlay.voxel_map_.size() << ',' << trial.lookups << ','
               << trial.temporary_hits << ',' << map.ptpl_list_.size() << '\n';
    trial.clear_overlay();
    trial.pending = false;
}
}  // namespace commit_order
