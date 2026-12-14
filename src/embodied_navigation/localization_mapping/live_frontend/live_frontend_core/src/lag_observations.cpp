#include "LIVMapper.h"
#include "lag_measurements.h"
#include <geometry_msgs/msg/pose_stamped.hpp>

using namespace lag_fusion;
using PoseMessage = geometry_msgs::msg::PoseStamped;
using PosePublisher = rclcpp::Publisher<PoseMessage>::SharedPtr;

struct LagOutput {
    PosePublisher current, delayed;
    SampleBuffer imu;
    std::deque<Measurements> frames;
    RetractableLag graph{startup_prior()};
    size_t count = 0, revised = 0, removed = 0, patches = 0;
    double total_ms = 0.;

    void clear() {
        frames.clear();
        graph = RetractableLag(startup_prior());
    }
};

void LIVMapper::initializeLag() {
    const auto file = node->declare_parameter<std::string>("diagnostics.lag_observations", "");
    const auto publish = node->declare_parameter<bool>("publish.lag_poses", false);
    if (!publish && file.empty()) return;
    if (slam_mode_ != LIVO || !frontend_features_shm_path.empty() || vio_manager->inverse_composition_en)
        throw std::runtime_error("lag observations require standalone forward LIVO");
    if (!file.empty()) {
        lag_stream_.exceptions(std::ios::failbit | std::ios::badbit);
        lag_stream_.open(file, std::ios::binary);
        lag_stream_.write("LAGOBS01", 8);
    }
    if (publish) {
        lag_output_ = std::make_shared<LagOutput>();
        lag_output_->current = node->create_publisher<PoseMessage>("/dynanav/slam/lag_current",10);
        lag_output_->delayed = node->create_publisher<PoseMessage>("/dynanav/slam/lag_center",10);
    }
    vio_manager->record_lag = true;
}

// 在已有缓冲锁内写入，保留最近两秒以应对相机停顿。每次消费后只保留前一端点和后来样本。
void LIVMapper::lagImu(const sensor_msgs::msg::Imu &sample) {
    auto &s = lag_output_->imu.samples;
    const auto t = rclcpp::Time(sample.header.stamp).nanoseconds();
    if (!s.empty() && t <= s.back().stamp_ns) return;
    const auto &a = sample.linear_acceleration;
    const auto &w = sample.angular_velocity;
    s.push_back({t,{w.x,w.y,w.z},{a.x,a.y,a.z}});
    if (t - s.front().stamp_ns > 2'000'000'000)
        s.erase(s.begin(),std::lower_bound(s.begin(),s.end(),t-2'000'000'000,
            [](const auto &x, int64_t stamp) { return x.stamp_ns < stamp; }));
}

void LIVMapper::updateLag(int64_t stamp_ns, const std::optional<CommittedScan> &center) {
    const auto start = std::chrono::steady_clock::now();
    auto &manager = *voxelmap_manager;
    auto &v = *vio_manager;
    const double scale = G_m_s2 / p_imu->IMU_mean_acc_norm;
    const bool record = lag_stream_.is_open();
    auto put = [&](const auto &x) {
        if (record) lag_stream_.write(reinterpret_cast<const char *>(&x),sizeof(x));
    };
    auto matrix = [&](const auto &m) {
        if (record) lag_stream_.write(reinterpret_cast<const char *>(m.data()),sizeof(double)*m.size());
    };
    put(stamp_ns);
    matrix(_state.rot_end);
    matrix(_state.pos_end);
    matrix(_state.vel_end);
    matrix(_state.bias_g);
    matrix(_state.bias_a);
    matrix(_state.gravity);
    put(scale);
    put(uint32_t(manager.pv_list_.size()));
    put(uint32_t(manager.ptpl_list_.size()));
    Measurements frame{stamp_ns, {_state.rot_end,_state.pos_end,_state.vel_end,_state.bias_g,_state.bias_a},
                       _state.gravity,scale,ScanInformation(lag_output_ ? manager.pv_list_.size() : 0)};
    for (const auto &row : manager.ptpl_list_) {
        const Vec p = extR * row.point_b_ + extT;
        const auto index = static_cast<uint32_t>(row.diag_source_index_);
        put(index);
        matrix(p);
        matrix(row.normal_);
        put(row.d_);
        put(row.lag_precision_);
        if (lag_output_) frame.add_plane(index,p,row.normal_,row.d_,row.lag_precision_);
    }
    put(uint32_t(v.lag_patches.size()));
    if (!v.lag_patches.empty()) {
        matrix(v.lag_rotation);
        matrix(v.lag_position);
        const auto T = frame.camera_transform(v.lag_rotation,v.lag_position);
        for (const auto &patch : v.lag_patches) {
            matrix(patch.first);
            matrix(patch.second);
            if (lag_output_) frame.add_patch(T,patch.first,patch.second);
        }
        v.lag_patches.clear();
    }
    put(int64_t(center ? center->stamp_ns : 0));
    if (center && record) {
        put(uint32_t(center->dynamic_indices.size()));
        for (size_t i = 0; i < center->dynamic_indices.size(); ++i) {
            put(center->dynamic_indices[i]);
            matrix(center->dynamic_W[i]);
        }
    }
    if (!lag_output_) return;

    // 单独发布实验估计，不修改原滤波器的先验、地图、控制或 TF。
    auto &lag = *lag_output_;
    auto &history = lag.frames;
    if (!history.empty() && (stamp_ns <= history.back().t ||
        stamp_ns-history.back().t > 500'000'000 || (history.size()>=6 && !center))) lag.clear();
    if (!history.empty()) {
        const auto &prev = history.back();
        std::vector<ImuReading> seq;
        try {
            std::lock_guard<std::mutex> lock(mtx_buffer);
            auto &s = lag.imu.samples;
            seq = lag.imu.interval(prev.t, stamp_ns,scale);
            auto it = std::upper_bound(s.begin(),s.end(),stamp_ns,
                [](int64_t t,const auto &x){ return t<x.stamp_ns; });
            s.erase(s.begin(),std::prev(it));
        } catch (const std::runtime_error &e) {
            RCLCPP_WARN(node->get_logger(),"[LAG] reset: %s",e.what());
            lag.clear();
        }
        if (!seq.empty()) {
            InertialInterval interval(seq,prev.anchor);
            lag.graph.append(interval.linearize(prev.anchor,frame.anchor,prev.gravity),
                             frame.scan.gram()+eliminate_exposure(frame.visual));
        }
    }
    if (history.size()==7) history.pop_front();
    history.push_back(std::move(frame));
    if (history.size()==7) {
        auto &mid = history[3];
        if (!center || center->stamp_ns!=mid.t) {
            RCLCPP_WARN(node->get_logger(),"[LAG] reset: unmatched center");
            lag.clear();
            return;
        }
        std::vector<Mask> mask;
        mask.reserve(center->dynamic_indices.size());
        for (size_t i=0; i<center->dynamic_indices.size(); ++i) {
            const auto index=center->dynamic_indices[i];
            lag.removed += mid.scan.remove(index);
            mask.push_back({index,center->dynamic_W[i]});
        }
        lag.patches += mid.drop_patches(mask);
        lag.graph.replace(3,mid.scan.gram()+eliminate_exposure(mid.visual));
        ++lag.revised;
    }
    const auto dx = lag.graph.solve();
    auto send = [&](const PosePublisher &pub,size_t i) {
        const auto &state = history[i].anchor;
        const Vec angle = dx[i].head<3>();
        const Eigen::Quaterniond q(state.R * Eigen::AngleAxisd(angle.norm(),angle.normalized()));
        const Vec p = state.p + dx[i].segment<3>(3);
        PoseMessage msg;
        msg.header.stamp = rclcpp::Time(history[i].t);
        msg.header.frame_id = odom_frame;
        auto &pose=msg.pose;
        pose.position.x=p.x(); pose.position.y=p.y(); pose.position.z=p.z();
        pose.orientation.x=q.x(); pose.orientation.y=q.y();
        pose.orientation.z=q.z(); pose.orientation.w=q.w();
        pub->publish(msg);
    };
    send(lag.current,history.size()-1);
    if (history.size()==7) send(lag.delayed,3);
    ++lag.count;
    lag.total_ms += std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count();
}

void LIVMapper::summarizeLag() const {
    if (!lag_output_) return;
    const auto &lag = *lag_output_;
    RCLCPP_INFO(node->get_logger(),"[LAG] frames=%zu revised=%zu lidar=%zu patches=%zu total_ms=%.3f",
        lag.count,lag.revised,lag.removed,lag.patches,lag.total_ms);
}
