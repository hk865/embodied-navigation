#pragma once
#include "visual.hpp"
#include <iomanip>

namespace feedback {
inline std::ofstream csv(const char* file, const char* header) {
    std::ofstream f(file);
    f.exceptions(std::ios::failbit | std::ios::badbit);
    f << header << '\n' << std::setprecision(17);
    return f;
}

struct Session {
    History history;
    References visual;
    std::string arm;
    int event, epoch = 0;
    double shift, global;
    std::ofstream trace = csv("trace.csv","ds,stage,epoch,prior,prior_cov,state,cov,used,count,rows,vx,vy,vz,bgx,bgy,bgz,bax,bay,baz");
    std::ofstream output = csv("world.csv","ds,stage,x,y,z");

    Session() {
        std::ifstream f("../"+std::filesystem::current_path().filename().string()+".txt");
        if (!(f >> arm >> event >> shift >> global) ||
             (arm != "ref" && arm != "world" && arm != "map" && arm != "sync"))
            throw std::invalid_argument("event");
    }

    void commit(LIVMapper& m) {
        const bool active = arm == "map" || arm == "sync";
        auto& manager = *m.voxelmap_manager;
        auto& live = manager.voxel_map_;
        double start = omp_get_wtime();
        Tree original;
        history.rebuild(original,manager,0.);
        if (!differences(live,original.voxel_map_).empty())
            throw std::runtime_error("unmodified full rebuild mismatch");
        double checked = omp_get_wtime();
        Tree corrected;
        history.rebuild(corrected, manager, shift);
        auto& target = corrected.voxel_map_;
        auto changed = differences(live,target);
        double prepared = omp_get_wtime();
        const auto roots = live.size(), next = target.size();
        if (active) publish(live,target,changed);
        double swapped = omp_get_wtime();
        if (arm == "sync") visual.synchronize(*m.vio_manager, V3D(0,shift,0));
        double finish = omp_get_wtime();
        if (arm != "ref") ++epoch;
        save_map(m);
        auto log = csv("event.csv","ds,epoch,batches,roots,corrected,different,published,landmarks,unknown,moved,transformed,invalid,held,reprojection_m,check_ms,build_ms,swap_ms,sync_ms");
        log << event << ',' << epoch << ',' << history.batches.size() << ',' << roots << ',' << next
            << ',' << changed.size() << ',' << (active ? changed.size() : 0) << ',' << visual.birth.size()
            << ',' << visual.unseen << ',' << visual.moved << ',' << visual.transformed << ','
            << visual.invalid << ',' << visual.held.size() << ',' << visual.reprojection << ','
            << (checked-start)*1000 << ',' << (prepared-checked)*1000 << ',' << (swapped-prepared)*1000
            << ',' << (finish-swapped)*1000 << '\n';
        history = History{};
    }

    // 只取实际求解的末轮点面关联。按机体系坐标配对，禁用逐帧大文件诊断。
    void laser(const VoxelMapManager& map, bool next, Digest& digest) {
        std::ofstream rows;
        if (next) rows = csv("matches.csv","px,py,pz,cx,cy,cz,nx,ny,nz,d,level,distance");
        for (const auto& row : map.ptpl_list_) {
            digest.matrix(row.point_b_); digest.matrix(row.center_); digest.matrix(row.normal_);
            digest.matrix(row.plane_var_); digest.add(row.d_); digest.add(row.dis_to_plane_);
            digest.add(row.layer_);
            if (next) {
                for (const auto& p : {row.point_b_,row.center_,row.normal_})
                    rows << p.x() << ',' << p.y() << ',' << p.z() << ',';
                rows << row.d_ << ',' << row.layer_ << ',' << row.dis_to_plane_ << '\n';
            }
        }
    }

    void image(VIOManager& v, bool next, Digest& digest) {
        std::ofstream rows;
        if (next) rows = csv("candidates.csv","frame,index,x,y,z");
        for (auto* p : v.visual_submap->voxel_points) {
            digest.matrix(p->pos_);
            if (next) {
                auto id = visual.birth.at(p);
                rows << id.frame << ',' << id.index << ',' << p->pos_.x() << ','
                     << p->pos_.y() << ',' << p->pos_.z() << '\n';
            }
        }
    }

    void after(LIVMapper& m, const StatesGroup& predicted) {
        if (!m.lidar_map_inited) return;
        auto& v = *m.vio_manager;
        auto& map = *m.voxelmap_manager;
        const auto stage = m.LidarMeasures.lio_vio_flg;
        int ds = std::lround(10*m.LidarMeasures.last_lio_update_time);
        bool lidar = stage == LIO;
        auto& s = m._state;
        Digest cov, prior_cov, rows;
        cov.matrix(s.cov);
        prior_cov.matrix(predicted.cov);
        if (lidar) {
            laser(map,ds == event+1,rows);
            if (ds <= event) history.remember(m,predicted);
        } else {
            if (ds <= event) visual.observe(v,m._pv_list);
            image(v,ds == event+1,rows);
        }
        auto& hash = livo_value::trace();
        trace << ds << ',' << int(stage) << ',' << epoch << ',' << hash.state_hash(predicted)
              << ',' << prior_cov.hash << ',' << hash.state_hash(s) << ',' << cov.hash << ','
              << (lidar ? map.effct_feat_num_ > 0 : v.last_frame_ekf_updated) << ','
              << (lidar ? map.ptpl_list_.size() : v.visual_submap->voxel_points.size()) << ',' << rows.hash;
        for (const auto& p : {s.vel_end,s.bias_g,s.bias_a}) trace << ',' << p.x() << ',' << p.y() << ',' << p.z();
        trace << '\n';
        if (!lidar && ds == event) commit(m);
        // 包装器模拟全局输出平移，事件后的第一帧起生效，连续里程计坐标和历史首发保持原样。
        output << ds << ',' << int(stage) << ',' << s.pos_end.x() + (epoch && ds > event ? global : 0.)
               << ',' << s.pos_end.y() << ',' << s.pos_end.z() << '\n';
    }
};
}
