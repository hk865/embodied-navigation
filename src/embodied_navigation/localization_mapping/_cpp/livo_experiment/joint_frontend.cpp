#include "LIVMapper.h"
#include "joint_frontend.hpp"
#include <Eigen/Eigenvalues>
#include <algorithm>
#include <array>
#include <cmath>
#include <limits>
#include <omp.h>

namespace joint_frontend {
namespace {
using Vec = Eigen::Vector3d;
using Points = std::vector<Vec>;

Points world(const VoxelMapManager& map, const PointCloudXYZI& scan) {
    const auto& state = map.state_;
    const M3D r = state.rot_end * map.extR_;
    const Vec o = state.rot_end * map.extT_ + state.pos_end;
    Points pts;
    pts.reserve(scan.size());
    for (const auto& q : scan)
        pts.push_back(r * Vec(q.x,q.y,q.z) + o);
    return pts;
}

Vec origin(const VoxelMapManager& map) {
    return map.state_.rot_end * map.extT_ + map.state_.pos_end;
}

template <typename Record>
void emit(std::ofstream& stream, double t, const std::vector<Record>& records) {
    const uint32_t size = records.size();
    stream.write(reinterpret_cast<const char*>(&t),sizeof(t));
    stream.write(reinterpret_cast<const char*>(&size),sizeof(size));
    if (size)
        stream.write(reinterpret_cast<const char*>(records.data()),records.size()*sizeof(Record));
}

using Plane = std::array<float,12>;
void collect(const VoxelOctoTree& node, std::vector<Plane>& leaves, int limit) {
    const auto& p = *node.plane_ptr_;
    if (p.is_plane_) {
        Plane item{};
        for (int j = 0; j < 3; ++j) {
            item[j] = p.center_(j);
            item[j+3] = p.normal_(j);
            item[j+6] = node.voxel_center_[j];
        }
        item[9] = 2 * node.quater_length_;
        item[10] = p.radius_;
        item[11] = p.points_size_;
        leaves.push_back(item);
    } else if (node.layer_ < limit) {
        for (const auto* child : node.leaves_)
            if (child) collect(*child, leaves, limit);
    }
}
} // namespace

void Session::setup(LIVMapper& m) {
    auto& node = *m.node;
    support_ = node.declare_parameter<bool>("experiment.support", false);
    dynamic_ = node.declare_parameter<int>("experiment.dynamic", 0);
    visual_ = node.declare_parameter<int>("experiment.visual", 0);
    fraction_ = node.declare_parameter<double>("experiment.fraction", .65);
    uncertain_ = node.declare_parameter<double>("experiment.uncertain", .25);
    stride_ = node.declare_parameter<int>("experiment.map_stride", 1);
    if (visual_ < 0 || visual_ > 2 || dynamic_ < 0 || dynamic_ > 3 ||
        !(fraction_ > 0 && fraction_ <= 1) || !(uncertain_ >= 0 && uncertain_ <= 1) ||
        stride_ < 0)
        throw std::invalid_argument("invalid experiment parameters");
    if (!m.recorder.active()) return;
    auto csv = [](std::ofstream& s, const char* name) {
        s.exceptions(std::ios::badbit | std::ios::failbit);
        s.open(name);
        s << std::setprecision(17);
    };
    csv(lidar_, "laser.csv");
    csv(image_, "visual.csv");
    lidar_ << "time,points,stable,foreground,hidden,candidates,matched,supported,removed,weighted,"
              "used_support,inserted,trial_rows,trial_m,trial_rad,gate_ms,proposal_ms,ev0,ev1,ev2,ev3,ev4,ev5\n";
    image_ << "time,candidates,selected,rows,rejected,rejected_new,unsafe,fallback,lambda_min,"
              "lambda_max,initial_info,selected_info,updated\n";
    if (stride_) {
        inserts_.exceptions(std::ios::badbit | std::ios::failbit);
        planes_.exceptions(std::ios::badbit | std::ios::failbit);
        inserts_.open("updates.bin",std::ios::binary);
        planes_.open("planes.bin",std::ios::binary);
    }
}

void Session::query(VoxelMapManager& map) {
    const double begin = omp_get_wtime();
    votes_ = history_.classify(origin(map),world(map,*map.feats_down_body_));
    for (size_t i = 0; i < votes_.size(); ++i)
        map.history_flags_[i] = unsigned(votes_[i].stable) | (unsigned(votes_[i].dynamic) << 1);
    gate_ms_ += 1000 * (omp_get_wtime()-begin);
}

void Session::estimate(LIVMapper& m) {
    auto& map = *m.voxelmap_manager;
    stamp_ = m.LidarMeasures.last_lio_update_time;
    map.history_flags_.assign(map.feats_down_body_->size(),0);
    map.use_support_ = support_;
    map.uncertain_weight_ = uncertain_;
    map.block_front_ = false;
    gate_ms_ = trial_m_ = trial_rad_ = proposal_ms_ = 0;
    trial_rows_ = 0;
    if (support_) query(map);
    if (dynamic_) {
        // 试配的唯一消费者是射线验证，不将试配协方差当作下一次更新的先验。
        const double start = omp_get_wtime();
        map.StateEstimation(m.state_propagat);
        proposal_ms_ = 1000 * (omp_get_wtime()-start);
        trial_rows_ = map.ptpl_list_.size();
        trial_m_ = (map.state_.pos_end - m.state_propagat.pos_end).norm();
        trial_rad_ = Eigen::AngleAxisd(m.state_propagat.rot_end.transpose()*map.state_.rot_end).angle();
        query(map);
        map.state_ = m.state_propagat;
        map.block_front_ = dynamic_ != 3;
    }
    map.StateEstimation(m.state_propagat);
}

void Session::project_mask(const LIVMapper& m) {
    auto& v = *m.vio_manager;
    v.reject_world = {};
    if (!dynamic_ || dynamic_ == 3) return;
    const auto& map = *m.voxelmap_manager;
    const M3D rcw = v.Rci * m._state.rot_end.transpose();
    const Vec tcw = v.Pci - rcw * m._state.pos_end;
    occlusion_.assign(v.width*v.height,std::numeric_limits<float>::infinity());
    bool any = false;
    for (size_t i = 0; i < map.pv_list_.size(); ++i) {
        if (!(map.history_flags_[i] & 2)) continue;
        const Vec pc = rcw * map.pv_list_[i].point_w + tcw;
        if (pc.z() < .25) continue;
        const V2D u = v.cam->world2cam(pc);
        if (!(u.x() >= 0 && u.x() < v.width && u.y() >= 0 && u.y() < v.height)) continue;
        const int r = std::clamp(int(std::ceil(v.fx*.055/pc.z())),3,12);
        const int x = int(u.x()), y = int(u.y());
        for (int j = std::max(0,y-r); j <= std::min(v.height-1,y+r); ++j)
            for (int k = std::max(0,x-r); k <= std::min(v.width-1,x+r); ++k) {
                if ((k-x)*(k-x)+(j-y)*(j-y) > r*r) continue;
                auto& z = occlusion_[j*v.width+k];
                z = std::min(z,float(pc.z()));
            }
        any = true;
    }
    if (any)
        v.reject_world = [this, &v, rcw, tcw](const Vec& p) {
            const Vec q = rcw*p + tcw;
            if (q.z() < .25) return false;
            const V2D u = v.cam->world2cam(q);
            if (!(u.x() >= 0 && u.x() < v.width && u.y() >= 0 && u.y() < v.height)) return false;
            // 历史背景被较近的变化区域挡住时只暂停本次匹配，不删除背景。
            return occlusion_[int(u.y())*v.width + int(u.x())] <= q.z()+.08;
        };
}

void Session::commit(LIVMapper& m) {
    auto& map = *m.voxelmap_manager;
    // 几何写入和提供给单目建图的来源共享最终资格。原数组保留，便于按下标核验。
    m._pv_list.clear();
    for (size_t i = 0; i < map.pv_list_.size(); ++i) {
        auto& flags = map.history_flags_[i];
        if ((dynamic_ == 1 || dynamic_ == 3) && (flags & 2)) continue;
        flags |= 8;
        m._pv_list.push_back(map.pv_list_[i]);
    }
    map.UpdateVoxelMap(m._pv_list);
    if (support_ || dynamic_) {
        const double start = omp_get_wtime();
        history_.commit(stamp_,origin(map),world(map,*m.feats_undistort));
        gate_ms_ += 1000 * (omp_get_wtime()-start);
    }
    if (m.img_en) {
        m.vio_manager->weak_policy = visual_;
        m.vio_manager->weak_fraction = fraction_;
        m.vio_manager->lidar_information = map.measurement_info_;
        project_mask(m);
    }
    if (lidar_.is_open()) archive(m);
    ++scans_;
}

void Session::archive(const LIVMapper& m) {
    const auto& map = *m.voxelmap_manager;
    size_t stable = 0, moving = 0, hidden = 0;
    for (const auto& v : votes_) {
        stable += v.stable;
        moving += v.dynamic;
        hidden += v.occluded >= 2;
    }
    auto info = map.measurement_info_;
    info.topRows<3>() /= 4;
    info.leftCols<3>() /= 4;
    const auto ev = Eigen::SelfAdjointEigenSolver<decltype(info)>(info,Eigen::EigenvaluesOnly).eigenvalues();
    lidar_ << stamp_ << ',' << map.pv_list_.size() << ',' << stable << ',' << moving << ','
           << hidden << ',' << map.proposed_rows_ << ',' << map.ptpl_list_.size() << ','
           << map.supported_rows_ << ',' << (map.proposed_rows_ - map.ptpl_list_.size()) << ','
           << (map.support_used_ ? map.ptpl_list_.size()-map.supported_rows_ : 0) << ','
           << map.support_used_ << ',' << m._pv_list.size() << ',' << trial_rows_ << ','
           << trial_m_ << ',' << trial_rad_ << ',' << gate_ms_ << ',' << proposal_ms_;
    for (int k=0;k<6;k++) lidar_ << ',' << ev[k];
    lidar_ << '\n';
    if (!stride_ || scans_%stride_) return;
    struct Sample {float x, y, z; uint32_t flags;};
    static_assert(sizeof(Sample) == 16);
    std::vector<Sample> points;
    points.reserve(map.pv_list_.size());
    for (size_t i=0;i<map.pv_list_.size();++i) {
        const auto& p = map.pv_list_[i].point_w;
        points.push_back({float(p.x()), float(p.y()), float(p.z()), map.history_flags_[i]});
    }
    emit(inserts_,stamp_,points);
    if (scans_ % 10 == 0) snapshot(m);
}

void Session::snapshot(const LIVMapper& m) {
    // 只读提取真实八叉树内与近场有关的可用平面，不再拟合或以累计显示云替代。
    const auto& map = *m.voxelmap_manager;
    const auto& cfg = map.config_setting_;
    const double h = cfg.max_voxel_size_;
    const Vec o = origin(map);
    const auto cell = (o/h).array().floor().cast<int>().eval();
    const int n = int(std::ceil(9./h));
    std::vector<Plane> leaves;
    for (int x=cell[0]-n; x<=cell[0]+n; ++x)
        for (int y=cell[1]-n; y<=cell[1]+n; ++y)
            for (int z=cell[2]-n; z<=cell[2]+n; ++z) {
                auto it = map.voxel_map_.find(VOXEL_LOCATION(x,y,z));
                if (it != map.voxel_map_.end()) collect(*it->second, leaves, cfg.max_layer_);
            }
    emit(planes_,stamp_,leaves);
}

void Session::observe_image(const LIVMapper& m) {
    if (!image_.is_open()) return;
    const auto& v = *m.vio_manager;
    image_ << stamp_ << ',' << v.weak_candidates << ',' << v.weak_selected << ','
           << v.weak_rows << ',' << v.weak_rejected << ',' << v.weak_rejected_new << ','
           << v.weak_unsafe << ',' << v.weak_fallback << ',' << v.weak_lambda_min << ','
           << v.weak_lambda_max << ',' << v.weak_info_all << ',' << v.weak_info_used << ','
           << v.last_frame_ekf_updated << '\n';
}
} // namespace joint_frontend
