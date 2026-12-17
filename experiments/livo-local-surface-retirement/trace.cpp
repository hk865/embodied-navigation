// 终态审计只读树，原生测距、全体代表方向共用原渲染器。
#include "../livo-isaac-walk/map_driver.hpp"
#include "local_retirement.hpp"

namespace {
class Trace : public local_retirement::Maintenance {
public:
    void inspect(const VoxelMapManager& map, const std::vector<double>& origins,
                 const std::vector<double>& directions, const std::vector<Plane>& planes,
                 const std::vector<float>& depth) const {
        const V& o = map.state_.pos_end;
        const double edge = map.config_setting_.max_voxel_size_;
        std::vector<double> rays = directions;
        std::vector<float> observed(depth.size());
        for (size_t i = 0; i < depth.size(); ++i) {
            if (last_[i]) Eigen::Map<V>(rays.data() + 3*i) = recent_[i].normalized();
        }
        if (render_leaves(planes.empty() ? nullptr : planes[0].data(), planes.size(), edge,
                          origins.data(), rays.data(), depth.size(), .4, 8., observed.data()))
            throw std::runtime_error("trace extent");
        std::ofstream trace;
        trace.exceptions(std::ios::badbit | std::ios::failbit);
        trace.open("missing.csv");
        trace << "slot,frame,range,actual_ray,id,layer,fit,t,box_excess,radius_excess,gate\n"
              << std::setprecision(12);
        for (size_t i = 0; i < depth.size(); ++i) {
            if (std::isfinite(depth[i]) || !last_[i]) continue;
            const V x = o + recent_[i];
            const auto* node = map.voxel_map_.at(local_retirement::key(x, edge))->find_correspond(x);
            const auto& p = *node->plane_ptr_;
            const char* gate = "sparse";
            double t = NAN, box = NAN, radius = NAN;
            if (p.is_plane_) {
                // 使用与快照相同的单精度表示，报告局部交点超出有限支撑的距离。
                const V d = Eigen::Map<const V>(directions.data() + 3*i);
                const V n = p.normal_.cast<float>().cast<double>();
                const V c = p.center_.cast<float>().cast<double>();
                const V b = Eigen::Map<const V>(node->voxel_center_).cast<float>().cast<double>();
                if (std::abs(n.dot(d)) < 1e-10) gate = "parallel";
                else {
                    t = n.dot(c - o) / n.dot(d);
                    V hit = o + t * d;
                    box = (hit - b).cwiseAbs().maxCoeff() - 2. * node->quater_length_;
                    radius = (hit - c).norm() - 3. * float(p.radius_);
                    if (t < .4 || t > 8.) gate = "range";
                    else if (box > 1e-6) gate = radius > 0 ? "box_radius" : "box";
                    else gate = radius > 0 ? "radius" : "index";
                }
            } else if (node->init_octo_) {
                gate = node->layer_ < node->max_layer_ ? "branch" : "nonplanar";
            }
            trace << i << ',' << last_[i] << ',' << recent_[i].norm() << ',' << observed[i] << ','
                  << (p.is_plane_ ? p.id_ : -1) << ',' << node->layer_ << ','
                  << (node->init_octo_ ? p.points_size_ : int(node->temp_points_.size())) << ','
                  << t << ',' << box << ',' << radius << ',' << gate << '\n';
        }
    }
};
}

int main(int argc, char** argv) {
    return map_driver<Trace>(argc, argv);
}
