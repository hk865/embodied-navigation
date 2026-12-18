#include "ghost_memory.hpp"
#include "voxel_map.h"
#include "retirement.hpp"
#include "revisit_gate.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <omp.h>
#include <stdexcept>

// 仅从旧图读取已知面，不含本次待处置的种子。后台评分也调用相同求交核。
extern "C" int render_leaves(const float*,int,double,const double*,const double*,int,double,double,float*);
namespace joint_frontend {
std::vector<std::array<float,12>> gather(const VoxelMapManager&, const std::unordered_set<int>*);
}

namespace livo_ghost {
namespace {
using Beam = livo_revisit::Beam;
using Nodes = std::vector<VoxelOctoTree*>;
using M6 = Eigen::Matrix<double,6,6>;

struct Readout {
    Vote vote = Vote::unknown;
    double margin = 0, back_range = 0;
    int witness = -1;
};

// 区分已有背景和只有远测距而尚无支持的空洞。验证旧面的中心投向背景平面盒内。
int background(const VoxelMapManager& map, const Vec& o, const Vec& u, double expected, double range) {
    const Vec observed = o+range*u;
    const double h = map.config_setting_.max_voxel_size_;
    const Eigen::Vector3i key = (observed/h).array().floor().cast<int>();
    const auto it = map.voxel_map_.find(VOXEL_LOCATION(key.x(),key.y(),key.z()));
    if (it==map.voxel_map_.end()) return -1;
    const auto& node = *it->second->find_correspond(observed);
    const auto& p = *node.plane_ptr_;
    if (!p.is_plane_ || std::abs(p.normal_.dot(u)) < .25) return -1;
    const double t = p.normal_.dot(p.center_-o)/p.normal_.dot(u);
    if (t <= expected || t > 6. || std::abs(t-range) > .10) return -1;
    const Vec projected = o+t*u;
    for (int k=0; k<3; ++k)
        if (std::abs(projected[k]-node.voxel_center_[k]) > 2*node.quater_length_) return -1;
    if ((projected-p.center_).norm() > 3*p.radius_) return -1;
    return p.id_;
}

Readout measure(const VoxelMapManager& map, const Vec& o, const VoxelOctoTree& node,
                const livo_revisit::Gate& scan, const M6& covariance) {
    const auto& p = *node.plane_ptr_;
    const Vec d = p.center_-o;
    const double r = d.norm();
    const Vec u = d/r;
    const double incidence = std::abs(u.dot(p.normal_));
    Eigen::Matrix<double,6,1> j;
    const auto& state = map.state_;
    j << state.rot_end.transpose()*((p.center_-state.pos_end).cross(p.normal_)),p.normal_;
    const double plane = p.normal_.dot(p.plane_var_.bottomRightCorner<3,3>()*p.normal_);
    const double beam = .00436*r;
    const double variance = (j.dot(covariance*j)+plane+beam*beam*(1-incidence*incidence))/
                            (incidence*incidence)+.02*.02;
    Readout out;
    if (!std::isfinite(variance) || variance<0) return out;
    out.margin = std::max(.30,3.*std::sqrt(variance));
    double extent = p.radius_;
    for (int k=0; k<3; ++k) {
        const double room = 2*node.quater_length_ - std::abs(p.center_[k]-node.voxel_center_[k]);
        if (std::abs(p.x_normal_[k]) > 1e-8)
            extent = std::min(extent,std::max(0.,room)/std::abs(p.x_normal_[k]));
    }
    bool through = true, nearer = true;
    double range = 0;
    for (int k: {0,1,-1}) {
        const Vec q = p.center_ + (.85*k*extent)*p.x_normal_;
        const Beam beamset = scan.probe(q);
        const double distance = (q-o).norm();
        if (!k) range = beamset.distance[0];
        bool all_far = beamset.count == 3, all_near = all_far;
        for (int b=0; b<beamset.count; ++b) {
            const double gap = beamset.distance[b]-distance;
            if (std::abs(gap) <= .10) {
                out.vote = Vote::supported;
                return out;
            }
            all_far &= gap>out.margin;
            all_near &= gap < -out.margin;
        }
        through &= all_far;
        nearer &= all_near;
    }
    if (through) {
        out.vote = Vote::free;
        out.back_range = range;
        out.witness = background(map,o,u,r+out.margin,range);
        if (out.witness == p.id_) out.witness = -1;
    } else if (nearer) out.vote = Vote::occluded;
    return out;
}

// 从首、中、末观测位置在原叶表面取十字形采样。在未知区域不推测背景。
std::vector<unsigned char> seen_behind(const VoxelMapManager& map,
                                       const std::vector<VoxelOctoTree*>& nodes,
                                       const std::vector<std::size_t>& indices,
                                       const std::unordered_set<int>& exclude,
                                       const std::unordered_map<int,std::vector<Vec>>& origins,
                                       const std::unordered_map<int,Track>& tracks, double time,
                                       Sweep& report) {
    std::vector<unsigned char> allowed(indices.size(),0);
    std::vector<std::size_t> retained;
    std::vector<double> optical, directions, depths;
    for (std::size_t j=0; j<indices.size(); ++j) {
        const auto& node = *nodes[indices[j]];
        const auto& p = *node.plane_ptr_;
        const auto& a = tracks.at(p.id_);
        if (!a.mature(time) || a.view_change<.05236) continue;
        const auto& views = origins.at(p.id_);
        if (views.size()<3) continue;
        std::array<Vec,5> probes;
        probes[0] = p.center_;
        for (int axis=0; axis<2; ++axis) {
            const Vec& tangent = axis ? p.y_normal_ : p.x_normal_;
            double scale = .7*p.radius_;
            for (int k=0; k<3; ++k) {
                const double room = 2*node.quater_length_-std::abs(p.center_[k]-node.voxel_center_[k]);
                if (std::abs(tangent[k])>1.e-8)
                    scale = std::min(scale,.98*std::max(0.,room)/std::abs(tangent[k]));
            }
            probes[2*axis+1] = p.center_ + scale*tangent;
            probes[2*axis+2] = p.center_ - scale*tangent;
        }
        retained.push_back(j);
        for (std::size_t i: {std::size_t(0),views.size()/2,views.size()-1}) {
            const auto& o = views[i];
            for (const Vec& q: probes) {
                const Vec v = q-o;
                const double r = v.norm();
                const Vec u = v/r;
                optical.insert(optical.end(),o.data(),o.data()+3);
                directions.insert(directions.end(),u.data(),u.data()+3);
                depths.push_back(r);
            }
        }
    }
    report.visible = int(retained.size());
    if (retained.empty()) return allowed;
    const auto cells = joint_frontend::gather(map,&exclude);
    if (cells.empty()) return allowed;
    std::vector<float> range(depths.size());
    const int err = render_leaves(cells.front().data(),int(cells.size()),map.config_setting_.max_voxel_size_,
                                   optical.data(),directions.data(),int(depths.size()),.4,6.,range.data());
    if (err) throw std::runtime_error("unexpected map bounds");
    for (std::size_t i=0; i<retained.size(); ++i) {
        int total=0, minimum=5;
        for (int k=0; k<3; ++k) {
            int count=0;
            for (int r=0; r<5; ++r) {
                const auto index=i*15+k*5+r;
                count += range[index] > depths[index]+.30;
            }
            total += count;
            minimum = std::min(minimum,count);
        }
        if (total>=12 && minimum>=3) {
            ++report.validated;
            allowed[retained[i]] = 1;
        }
    }
    return allowed;
}

AnchorFit guard(const VoxelMapManager& map, const Vec& o) {
    // 只选上次查询健康、没有前景标记的同面约束。每个面仅取一行，按米级空间片留出。
    std::unordered_set<int> used;
    std::vector<Anchor> sample;
    for (const auto& row: map.ptpl_list_) {
        const auto& pt = map.pv_list_[row.scan_index_];
        if (row.ghost_suspect_ || (map.history_flags_[row.scan_index_]&2) ||
            !used.insert(row.history_id_).second) continue;
        const double error = row.normal_.dot(pt.point_w-row.center_);
        if (std::abs(error)>.15) continue;
        const Eigen::Vector3i k = row.center_.array().floor().cast<int>();
        const int bin = (k.x()+3*k.y()+5*k.z())&3;
        sample.push_back({pt.point_w-o,row.normal_,error,bin});
    }
    return common_pose(sample);
}
}  // namespace

void Memory::configure(const std::string& mode, int workers, bool traces) {
    const std::map<std::string,Policy> choices{
        {"off",Policy::off},{"observe",Policy::observe},{"weight",Policy::weight},
        {"backed",Policy::backed},{"linked",Policy::linked},{"guarded",Policy::guarded},
        {"temporal",Policy::temporal},{"views",Policy::views},{"groups",Policy::groups},
        {"retire",Policy::retire}};
    policy_ = choices.at(mode);
    if (workers<1) throw std::invalid_argument("invalid ghost workers");
    workers_ = workers;
    if (!active() || !traces) return;
    log_.exceptions(std::ios::badbit|std::ios::failbit);
    events_.exceptions(std::ios::badbit|std::ios::failbit);
    log_.open("ghost.csv");
    events_.open("ghost_events.csv");
    log_ << std::setprecision(17)
         << "time,probed,supported,free,occluded,backed,seeds,largest,moving,paused,recovered,"
            "retired,rebuilt,same,frozen,veto,anchors,held,ratio,translation,angle,reduction,"
            "weak,common,query_ms,graph_ms,active,held_ids,bit_bytes,softened,visual_old,visual_new,view_candidates,view_confirmed\n";
    events_ << std::setprecision(17)
            << "time,id,version,x,y,z,nx,ny,nz,half,radius,hits,last_hit,first_free,votes,"
               "view_change,margin,back_id,back_range,back_votes,count,moving,frozen\n";
}

bool Memory::blocked(int id) const {
    return id>=0 && (held_.count(id) || (std::size_t(id/64)<removed_.size() &&
                         (removed_[id/64] & (std::uint64_t(1)<<(id%64)))));
}

void Memory::invalidate(int id) {
    if (std::size_t(id/64)>=removed_.size()) removed_.resize(id/64+1);
    removed_[id/64] |= (std::uint64_t(1)<<(id%64));
}

void Memory::examine(VoxelMapManager& map, const Vec& o, double t, const std::vector<Vec>& returns) {
    const double start = omp_get_wtime();
    auto& report = cycle_;
    report = {};
    report.fit = guard(map,o);
    const bool views = policy_==Policy::views || policy_==Policy::groups || policy_==Policy::retire;
    const bool guarded = views || policy_==Policy::guarded || policy_==Policy::temporal;
    const bool veto = guarded && (report.fit.weak || report.fit.common);
    report.veto = veto;
    const Nodes nodes = joint_frontend::near_planes(map,o);
    report.tested = int(nodes.size());
    const M6 covariance = map.state_.cov.topLeftCorner<6,6>();
    livo_revisit::Gate scan;
    scan.commit(t,o,returns);
    std::vector<Readout> votes(nodes.size());
    // 射线和树均为只读，写入的结果逐叶互不重叠。跨体素归并固定按遍历顺序。
#ifdef _OPENMP
#pragma omp parallel for schedule(static) num_threads(workers_) if(nodes.size() >= 300)
#endif
    for (std::size_t i=0; i<nodes.size(); ++i)
        votes[i] = measure(map,o,*nodes[i],scan,covariance);
    const double now = omp_get_wtime();
    report.query_ms = 1000*(now-start);
    std::unordered_set<int> next;
    std::vector<Seed> seeds;
    std::vector<std::size_t> indices;
    for (std::size_t i=0; i<nodes.size(); ++i) {
        const auto& node = *nodes[i];
        const auto& p = *node.plane_ptr_;
        const auto* q = node.voxel_center_;
        if (!places_.empty()) {
            auto pos = places_.find({q[0],q[1],q[2]});
            if (pos!=places_.end()) {
                ++report.rebuilt;
                report.same += std::abs((pos->second.center-p.center_).dot(p.normal_))<.10 &&
                               std::abs(pos->second.normal.dot(p.normal_))>.90;
                places_.erase(pos);
            }
        }
        auto& a = tracks_[p.id_];
        const auto& raw = votes[i];
        const bool behind = raw.witness>=0 && !blocked(raw.witness);
        report.supported += raw.vote == Vote::supported;
        report.free += raw.vote == Vote::free;
        report.occluded += raw.vote == Vote::occluded;
        report.backed += behind;
        // 位姿有共同偏差时不消费本次穿空票，已知支持仍能恢复原面。
        auto vote = raw.vote;
        if (veto && vote==Vote::free) vote = Vote::unknown;
        a.observe(t,p.center_,p.normal_,(p.center_-o).normalized(),vote,behind && !veto);
        if (views && vote==Vote::free) {
            auto& history = origins_[p.id_];
            if (a.votes==1) history.clear();
            history.push_back(o);
        }
        if (vote==Vote::supported && held_.count(p.id_)) ++report.recovered;
        if (!a.suspect(t) || veto) continue;
        if (policy_!=Policy::observe) next.insert(p.id_);
        if (a.last_free!=t) continue;
        seeds.push_back({p.center_,p.normal_,2*node.quater_length_,p.radius_,a.last_hit,a.first_free});
        indices.push_back(i);
    }
    link(seeds);
    report.seeds = int(seeds.size());
    std::vector<unsigned char> covered;
    if (views) covered = seen_behind(map,nodes,indices,next,origins_,tracks_,t,report);
    for (std::size_t j=0; j<seeds.size(); ++j) {
        const auto& seed = seeds[j];
        report.largest = std::max(report.largest,seed.count);
        report.moving += seed.moving;
        if (policy_==Policy::weight || policy_==Policy::observe) continue;
        const auto i = indices[j];
        auto& node = *nodes[i];
        const auto& p = *node.plane_ptr_;
        const int id = p.id_;
        const auto& a = tracks_.at(id);
        const auto& obs = votes[i];
        if (views) {
            if (!covered[j] || (policy_==Policy::groups && seed.count<5)) continue;
        } else {
            if (!a.mature(t) || a.backgrounds<2 || obs.witness<0 ||
                next.count(obs.witness) || blocked(obs.witness)) continue;
            if (policy_!=Policy::backed && seed.count<5 &&
                !(policy_==Policy::temporal && seed.count>=3 && seed.moving)) continue;
        }
        // 高置信模式还要求独立视角，或有足够真实命中支撑的扫掠结构。
        if (guarded && a.view_change<.05236 && !(policy_==Policy::temporal && seed.moving)) continue;
        ++report.retired;
        report.frozen += !node.update_enable_;
        if (events_.is_open()) {
            const auto& c = p.center_;
            const auto& n = p.normal_;
            events_ << t << ',' << id << ',' << a.version << ',' << c.x() << ',' << c.y() << ','
                    << c.z() << ',' << n.x() << ',' << n.y() << ',' << n.z() << ',' << seed.half
                    << ',' << p.radius_ << ',' << a.hits << ',' << a.last_hit << ',' << a.first_free
                    << ',' << a.votes << ',' << a.view_change << ',' << obs.margin << ','
                    << obs.witness << ',' << obs.back_range << ',' << a.backgrounds << ','
                    << seed.count << ',' << seed.moving << ',' << !node.update_enable_ << '\n';
        }
        const auto* k = node.voxel_center_;
        places_[{k[0],k[1],k[2]}] = {t,p.center_,p.normal_};
        invalidate(id);
        next.erase(id);
        tracks_.erase(id);
        origins_.erase(id);
        joint_frontend::clear_leaf(node);
    }
    if (policy_==Policy::retire) next.clear();
    held_.swap(next);
    report.paused = int(held_.size());
    for (auto it=tracks_.begin(); it!=tracks_.end();) {
        if (t-it->second.seen>3.) {
            origins_.erase(it->first);
            it = tracks_.erase(it);
        }
        else ++it;
    }
    for (auto it=places_.begin(); it!=places_.end();) {
        if (t-it->second.time>12.) it=places_.erase(it);
        else ++it;
    }
    report.graph_ms = 1000*(omp_get_wtime()-now);
}

void Memory::record(double t, int softened, int old_points, int new_points) {
    if (!log_.is_open()) return;
    const auto& a = cycle_;
    const auto& f = a.fit;
    log_ << t << ',' << a.tested << ',' << a.supported << ',' << a.free << ',' << a.occluded << ','
         << a.backed << ',' << a.seeds << ',' << a.largest << ',' << a.moving << ',' << a.paused
         << ',' << a.recovered << ',' << a.retired << ',' << a.rebuilt << ',' << a.same << ','
         << a.frozen << ',' << a.veto << ',' << f.support << ',' << f.held << ',' << f.ratio << ','
         << f.translation << ',' << f.angle << ',' << f.reduction << ',' << f.weak << ',' << f.common
         << ',' << a.query_ms << ',' << a.graph_ms << ',' << tracks_.size() << ',' << held_.size()
         << ',' << removed_.size()*sizeof(std::uint64_t) << ',' << softened << ',' << old_points << ','
         << new_points << ',' << a.visible << ',' << a.validated << '\n';
    cycle_ = {};
}
}  // namespace livo_ghost
