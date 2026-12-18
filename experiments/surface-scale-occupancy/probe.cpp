// 用已知位姿生成室内首回波，观测携带的真值标签只供评分。
// 在线原算子只读历史面。评分后统一按相同轨迹提交，避免前一帧求解误差改变地图输入。
#include "unified_frontend_estimator_internal.hpp"
#include <algorithm>
#include <cmath>
#include <iomanip>
#include <iostream>
#include <fstream>
#include <random>
#include <set>
#include <stdexcept>
using namespace embodied_navigation::live_frontend;
using Vec = Eigen::Vector3d;
using Pose = Eigen::Isometry3d;
using Life = embodied_navigation::unified_map::LifecycleState;
namespace {
constexpr double rad = 3.141592653589793 / 180.;
struct Label {
    Vec truth;
    int axis;
    bool moving;
};
struct Scan {
    Pose pose = Pose::Identity();
    LidarFrameInput frame;
    std::vector<Label> labels;
};

void inject_prior(Scan &s) {
    auto &f=s.frame;
    f.prior.pos_end = s.pose.translation() + Vec(.015,-.018,.020);
    f.prior.rot_end = s.pose.linear() * Eigen::AngleAxisd(.35 * rad, Vec::UnitX()).toRotationMatrix();
    f.prior.cov.topLeftCorner<3,3>() *= .01;
    f.prior.cov.block<3,3>(3,3) *= .16;
    f.prior.gravity = Vec(0.,0.,-9.81);
}
Scan from_stream(int k) {
    Scan s;
    auto &f=s.frame;
    size_t count=0;
    std::cin>>f.stamp_ns>>count;
    f.keyframe_id=k+1;
    for (int r=0;r<3;++r) for (int h=0;h<4;++h) std::cin>>s.pose.matrix()(r,h);
    inject_prior(s);
    for (size_t i=0;i<count;++i) {
        pointWithVar pt;
        std::cin>>pt.point_i.x()>>pt.point_i.y()>>pt.point_i.z();
        pt.point_b=pt.point_i;
        pt.cov_I=Eigen::Matrix3d::Identity()*.0004;
        pt.point_w=f.prior.rot_end*pt.point_i+f.prior.pos_end;
        f.points_body.push_back(pt);
        // 实包只看同一上游位姿下的误差，未假设已知静态标签或法向。
        s.labels.push_back({s.pose*pt.point_i,-1,false});
    }
    if (!std::cin || !count) throw std::runtime_error("incomplete observation prefix");
    return s;
}

Scan render(int k, bool moving, int seed) {
    Scan s;
    auto &f = s.frame;
    f.stamp_ns = 1000000000LL + k * 100000000LL;
    f.keyframe_id = k + 1;
    const double yaw = std::clamp(std::min(k - 23, 56 - k) / 8., 0., 1.) * 180. * rad;
    s.pose.linear() = Eigen::AngleAxisd(yaw, Vec::UnitZ()).toRotationMatrix();
    s.pose.translation() = Vec(0.32 * std::sin(k * .15), 0.08 * std::cos(k * .1), 1.34);
    inject_prior(s);
    std::mt19937 rng(seed * 1000 + k);
    std::normal_distribution<double> noise(0., .008);
    std::uniform_real_distribution<double> jitter(-.45, .45);
    const Vec low(-2.76,-2.61,.16), high(2.76,2.76,2.84);
    const Vec o = s.pose.translation();
    // 10 Hz，每帧重新发射，斜入射与点间距随视距变化。第一交点天然屏蔽后面背景。
    for (int j=0; j<30; ++j) for (int i=0; i<60; ++i) {
        const double a = (-54. + 1.8 * (i + .5 + jitter(rng))) * rad;
        const double b = (-33. + 2.2 * (j + .5 + jitter(rng))) * rad;
        const Vec local(std::sin(a)*std::cos(b),std::cos(a)*std::cos(b),std::sin(b));
        const Vec d = s.pose.linear()*local;
        double t = 40.;
        int axis = -1;
        for (int h=0; h<3; ++h) {
            const double distance = ((d[h]>0 ? high[h] : low[h])-o[h])/d[h];
            if (distance<t) { t=distance; axis=h; }
        }
        bool foreground = false;
        if (moving && k>=7 && k<24 && d.y()>0.) {
            const double r = (2.57 - o.y())/d.y();
            const Vec p = o + r*d;
            if (r<t && std::abs(p.x() - .04*(k-15))<.36 && p.z()>=.16 && p.z()<1.99) {
                t=r;
                axis=1;
                foreground=true;
            }
        }
        pointWithVar pt;
        pt.point_i=local*(t+noise(rng));
        pt.point_b=pt.point_i;
        pt.cov_I=Eigen::Matrix3d::Identity()*.000064;
        pt.point_w=f.prior.rot_end*pt.point_i + f.prior.pos_end;
        f.points_body.push_back(pt);
        DeskewedReturn beam;
        beam.stamp_ns=f.stamp_ns;
        beam.scan_stamp_ns=f.stamp_ns;
        beam.hit_I=pt.point_i;
        beam.valid=true;
        beam.range_sigma_m=.008;
        f.measured_returns.push_back(beam);
        s.labels.push_back({o+t*d,axis,foreground});
    }
    return s;
}

struct Arm { const char *name; double grid; unsigned slots, freeze, capacity; };
constexpr Arm arms[] = {
    {"base",.5,8,50,8000}, {"late",.5,8,200,8000}, {"open",.5,8,1000000,8000},
    {"small",.5,8,50,128}, {"medium",.5,8,50,256}, {"fine",.25,8,50,8000},
    {"one",.5,1,50,8000}, {"one25",.25,1,50,8000}, {"one10",.10,1,50,8000},
    {"one05",.05,1,50,8000}
};
void replay(const Arm &arm, bool moving, int seed, std::vector<Scan> &scans, std::ofstream &distances) {
    UnifiedFrontendMapConfig cfg;
    cfg.voxel_size_m = arm.grid;
    cfg.max_slots_per_voxel = arm.slots;
    cfg.freeze_min_points = arm.freeze;
    cfg.max_active_surfaces = arm.capacity;
    cfg.ray_max_range_m=40.;
    cfg.ray_angular_resolution_rad=.005;
    UnifiedFrontendMap map(cfg);
    UnifiedFrontendEstimatorConfig settings;
    settings.chi2_gate=16.;
    UnifiedFrontendEstimator est(settings);
    LiveSurfaceFrame live;
    std::set<uint64_t> anchors;
    for (int k=0; k<66; ++k) {
        auto &s=scans[k];
        std::vector<float> residual(s.labels.size(),-1.f);
        auto &f = s.frame;
        const auto view = map.acquire_read_view();
        f.reset_generation=view.meta.reset_generation;
        f.calibration_revision=view.meta.calibration_revision;
        // 直接调用前端求解与位姿先验处的候选筛选。筛选诊断不回流到估计器或地图。
        const auto solution = est.estimate_frame(view, f, nullptr, live);
        const bool ok = solution.commit_batch.mode == CommitMode::Tracking;
        const double pos = ok ? (solution.final_state.pos_end-s.pose.translation()).norm() : 0.;
        const double rot = ok ? Eigen::AngleAxisd(solution.final_state.rot_end.transpose()*s.pose.linear()).angle() : 0.;
        FrameEstimationResult diag;
        const auto groups=est.verify_and_associate_geometry(view,f,f.prior,live,diag);
        const auto sel=est.compress_moments_and_select_lidar(view,f,groups,f.prior);
        int dyn_sel=0, bg_sel=0;
        for (auto g : sel.selected_group_indices)
            for (auto i : groups.at(g).point_indices)
                (s.labels.at(i).moving ? dyn_sel : bg_sel)++;

        int ambiguous=0;
        int dyn=0, bg=0, matched=0, leaked=0, frozen=0, verified=0, retained=0;
        double error=0., angle=0.;
        for (const auto &surface : view.tracking_surfaces) {
            frozen+=surface.is_converged;
            if (surface.state == Life::Verified) {
                ++verified;
                if(k==7) anchors.insert(surface.surface_id);
            }
            retained+=anchors.count(surface.surface_id);
        }
        FrameMapCommitBatch batch;
        batch.base = view.meta;
        batch.keyframe_id=f.keyframe_id;
        batch.stamp_ns=f.stamp_ns;
        batch.T_W_I=s.pose;
        batch.pose_valid=batch.extrinsic_valid=batch.lidar_admitted=true;
        batch.mode = view.tracking_surfaces.empty() ? CommitMode::Bootstrap : CommitMode::Tracking;
        batch.measured_returns=f.measured_returns;
        batch.pose_cov.setIdentity();
        batch.pose_cov *= 1e-8;
        // 各组用同一无偏位姿与带噪首回波建立关联，无真值表面编号或运动掩码。
        for (size_t i=0;i<f.points_body.size();++i) {
            const auto &pt=f.points_body[i];
            const auto &lab=s.labels[i];
            const auto hit=map.query_surface_correspondence(view,s.pose*pt.point_i,pt.cov_I);
            const bool associated=hit.found && !hit.ambiguous;
            const auto id=associated ? hit.surface_id : 0;
            FrameMapCommitBatch::PointSampleI row;
            row.point_index=i;
            row.point_I=pt.point_i;
            row.cov_I=pt.cov_I;
            row.scan_stamp_ns=f.stamp_ns;
            row.surface_id=id;
            (associated ? batch.static_lidar_points : batch.candidate_lidar_points).push_back(row);
            if (lab.moving) {
                ++dyn;
                leaked+=associated;
            } else {
                ++bg;
                ambiguous+=hit.ambiguous;
                if (associated) {
                    ++matched;
                    const auto &plane=view.tracking_surfaces[hit.surface_index];
                    residual[i]=std::abs(plane.normal_W.dot(lab.truth-plane.center_W));
                    error+=residual[i];
                    if (lab.axis>=0) angle+=std::acos(std::min(1.,std::abs(plane.normal_W[lab.axis])));
                }
            }
        }
        batch.rays=estimator_internal::build_rays(view,batch.measured_returns,s.pose,batch.pose_cov);
        const bool committed=map.commit_frame_observations(batch);
        std::cout<<arm.name<<','<<moving<<','<<seed<<','<<k<<','<<committed<<','<<ok<<','<<pos*1000<<','<<rot/rad
                 <<','<<bg<<','<<matched<<','<<error*1000<<','<<angle/rad<<','<<dyn<<','<<leaked
                 <<','<<bg_sel<<','<<dyn_sel<<','<<verified<<','<<frozen<<','<<anchors.size()<<','<<retained
                 <<','<<view.tracking_surfaces.size()<<','<<view.pending_surfaces.size()<<','<<ambiguous<<'\n';
        distances.write(reinterpret_cast<const char *>(residual.data()),sizeof(float)*residual.size());
        if (!committed) throw std::runtime_error("rejected teacher batch");
    }
}
} // 命名空间
int main(int argc,char **argv) {
    const bool compare_slots=argc==4 && std::string(argv[3])=="--compare-slots";
    if (argc!=3 && !compare_slots) return 2;
    std::ofstream distances(argv[2],std::ios::binary);
    distances.exceptions(std::ios::badbit|std::ios::failbit);
    const int seed=std::stoi(argv[1]);
    std::cout<<std::setprecision(11);
    std::cout<<"arm,dynamic,seed,frame,commit,tracking,mm,deg,bg,matched,errsum,angsum,fg,leaked,bg_sel,dyn_sel,verified,frozen,anchors,retained,track_surfaces,pending,ambiguous\n";
    for (bool moving : {false,true}) {
        if (seed==0 && moving) break;
        std::vector<Scan> scans;
        for(int k=0;k<66;++k) scans.push_back(seed ? render(k,moving,seed) : from_stream(k));
        for (const Arm &arm : arms) {
            if (compare_slots) {
                if (std::string(arm.name)!="base" && std::string(arm.name)!="one") continue;
            } else if (!seed && std::string(arm.name).rfind("one",0)==0) continue;
            // 小房间用缩尺容量施压，真实前缀另增两档上限验证是否缺少存储。
            replay(arm,moving,seed,scans,distances);
            std::cout.flush();
        }
        if (!seed && !compare_slots) {
            replay({"cap16",.5,8,50,16000},false,seed,scans,distances);
            replay({"cap32",.5,8,50,32000},false,seed,scans,distances);
        }
    }
}
