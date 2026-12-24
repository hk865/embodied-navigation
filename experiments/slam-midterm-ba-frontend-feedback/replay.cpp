#include "input.hpp"
#include "window.hpp"
#include <fast_livo2_core/backend/local_feedback.hpp>
#include <rclcpp/rclcpp.hpp>
#include <chrono>
#include <iomanip>

namespace {
using midterm::Pose;
using Clock = std::chrono::steady_clock;
using Feedback = fastlivo_backend::LocalFeedback;

double millis(Clock::time_point start) {
    return std::chrono::duration<double,std::milli>(Clock::now()-start).count();
}

void writePose(std::ostream &out, const Pose &pose) {
    Eigen::Quaterniond q(pose.linear());
    out << ' ' << pose.translation().transpose() << ' ' << q.normalized().coeffs().transpose();
}

class Replay {
    int arm;
    midterm::Window window;
    midterm::ReanchorGate gate;
    Feedback feedback;
    Pose correction = Pose::Identity(), initial_from_live = Pose::Identity();
    bool weak = false;
    std::ofstream online, revisions, log;

    void keyframe(LIVMapper &m, uint64_t stamp, const Pose &raw) {
        const auto start = Clock::now();
        const auto &map = *m.voxelmap_manager;
        M3D H = M3D::Zero();
        for (const auto &match : map.ptpl_list_) H.noalias() += match.normal_*match.normal_.transpose();
        const double strength = map.ptpl_list_.size() < 20 ? 0 :
            Eigen::SelfAdjointEigenSolver<M3D>(H).eigenvalues()[0]/map.ptpl_list_.size();
        weak = strength < (weak ? .04 : .025);

        auto k = std::make_shared<midterm::Frame>();
        k->stamp = stamp;
        k->world = correction*raw;
        k->odom = initial_from_live*raw;
        const auto &pv = m._pv_list;
        const size_t count = std::min<size_t>(4096, pv.size());
        k->points.reserve(count);
        for (size_t i=0; i<count; ++i) {
            const auto &p = pv[i*pv.size()/count];
            const M3D &R = map.state_.rot_end;
            k->points.push_back({m.extR*p.point_b+m.extT, R.transpose()*p.var*R});
        }
        const auto batch = window.push(k, weak);
        const double select_ms = millis(start);
        const auto solve = Clock::now();
        const auto q = midterm::optimize(batch, window.anchor());
        const double ba_ms = millis(solve);
        for (const auto &f : batch) {
            revisions << stamp << ' ' << f->stamp;
            writePose(revisions, f->world);
            revisions << '\n';
        }
        // 外部校正始终左乘原生姿态。纯换图用其逆把局部地图送回当前原生系。
        if (q.retained) correction = midterm::relativeCorrection(k->world, raw);
        const V3D drift = k->world.translation()-raw.translation();
        Feedback::Receipt r;
        int support = 0;
        double prepare_ms = 0, retire_ms = 0;
        const auto ready = Clock::now();
        if (arm != 1) {
            auto points = midterm::cleanMap(batch, correction.inverse(), support);
            const bool supported = q.retained && batch.size()==midterm::Window::budget &&
                                   support >= 200 && support*5 >= int(count);
            const bool rebase = arm==3 && gate.observe(stamp, drift, correction.linear(), weak, supported);
            if (supported && keys%4==0) {
                const Pose delta = rebase ? correction : Pose::Identity();
                std::vector<pointWithVar> world(points.size());
                for (size_t i=0; i<points.size(); ++i) {
                    world[i].point_w = delta*points[i].body;
                    world[i].var = delta.linear()*points[i].covariance*delta.linear().transpose();
                }
                auto buffer = feedback.prepare(map.config_setting_, stamp, world,
                                               delta.linear(), delta.translation(), rebase);
                const Pose target = delta*raw;
                feedback.seedVisual(*buffer, m, target.linear(), target.translation());
                prepare_ms = millis(ready);
                r = feedback.commit(m, stamp, std::move(buffer));
                if (!r.applied) std::cerr << "拒绝候选 " << stamp << " 活跃配对 " << m.pending_pair.active()
                    << " 体素 " << buffer->lidar.voxel_map_.size() << " 重锚 " << rebase << " 正交误差 "
                    << (delta.linear().transpose()*delta.linear()-M3D::Identity()).norm() << std::endl;
                if (!r.applied) throw std::runtime_error("同代换图提交被拒绝");
                if (r.reanchored) {
                    // 旧里程计边继续以起始系表达，防止下一窗再次吸收同一重锚增量。
                    initial_from_live = initial_from_live*delta.inverse();
                    correction.setIdentity();
                    gate.committed();
                }
                const auto retire = Clock::now();
                buffer.reset();
                retire_ms = millis(retire);
            }
        }
        log << stamp << ' ' << batch.size() << ' ' << window.resident() << ' ' << window.anchor()
            << ' ' << window.reactivated << ' ' << strength << ' ' << weak << ' ' << q.clusters
            << ' ' << q.observations << ' ' << q.accepted << ' ' << q.retained << ' ' << drift.norm()
            << ' ' << support << ' ' << r.swap_ns << ' ' << r.reanchored << ' ' << r.voxels
            << ' ' << r.visual_voxels << ' ' << select_ms << ' ' << ba_ms << ' ' << prepare_ms
            << ' ' << retire_ms << ' ' << millis(start) << std::endl;
    }
public:
    int frames = 0, keys = 0;
    Replay(int arm, bool adaptive, const std::string &out): arm(arm), window(adaptive),
            online(out+"/online.txt"), revisions(out+"/revisions.txt"), log(out+"/events.txt") {
        for (auto *file : {&online, &revisions, &log}) {
            file->exceptions(std::ios::badbit | std::ios::failbit);
            *file << std::setprecision(17);
        }
        log << "stamp count resident anchor reactivated strength weak clusters observations steps retained "
               "drift support swap_ns reanchored voxels visual select_ms ba_ms prepare_ms retire_ms total_ms\n";
    }

    void process(LIVMapper &m) {
        while (m.sync_packages(m.LidarMeasures)) {
            m.handleFirstFrame();
            m.processImu();
            m.stateEstimationAndMapping();
            if (m.LidarMeasures.lio_vio_flg != VIO ||
                m.pending_pair.outcome != PendingLivoPair::VioCompleted) continue;
            const auto stamp = m.pending_pair.source_stamp_ns;
            Pose raw = Pose::Identity();
            raw.linear() = m._state.rot_end;
            raw.translation() = m._state.pos_end;
            if (!raw.matrix().allFinite()) throw std::runtime_error("原生状态发散");
            if (frames++ % 5 == 0) {
                ++keys;
                keyframe(m, stamp, raw);
            }
            Pose live = Pose::Identity();
            live.linear() = m._state.rot_end;
            live.translation() = m._state.pos_end;
            online << stamp;
            writePose(online, correction*live);
            writePose(online, correction);
            writePose(online, live);
            online << ' ' << m.vio_manager->last_frame_ekf_updated << '\n';
        }
    }
};

void run(int argc, char **argv) {
    if (argc < 5 || (std::string(argv[3])!="fifo" && std::string(argv[3])!="adaptive") ||
        std::string(argv[4]).size()!=1 || argv[4][0]<'1' || argv[4][0]>'3')
        throw std::invalid_argument("用法 replay 输入流 输出目录 fifo|adaptive 1|2|3 --ros-args --params-file 配置");
    auto node = std::make_shared<rclcpp::Node>("midterm_replay");
    node->declare_parameter<std::string>("cam_model");
    for (const char *key : {"cam_width","cam_height"}) node->declare_parameter<int>(key);
    for (const char *key : {"scale","cam_fx","cam_fy","cam_cx","cam_cy","cam_d0","cam_d1","cam_d2","cam_d3"})
        node->declare_parameter<double>(key);
    image_transport::ImageTransport transport(node);
    LIVMapper mapper(node, node->get_name());
    if (mapper.pipeline_mode != "serial" || !mapper.same_pair_vio_handoff || mapper.use_gps ||
        !mapper.img_en || mapper.imu_prop_enable)
        throw std::runtime_error("需要原生串行同戳视觉配对且关闭真值和独立传播线程");
    mapper.initializeSubscribersAndPublishers(node, transport);
    Measurements input(argv[1]);
    Replay replay(argv[4][0]-'0', std::string(argv[3])=="adaptive", argv[2]);
    // 固定稠密代数的归约顺序，保留原生独立残差槽的并行计算。
    Eigen::setNbThreads(1);
    cv::setNumThreads(1);
    while (input.next(mapper)) replay.process(mapper);
    if (!replay.frames) throw std::runtime_error("无有效帧");
    std::cerr << "回放完成 " << input.imu << ' ' << input.scans << ' ' << input.images << ' '
              << replay.frames << ' ' << replay.keys << '\n';
}
}

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    try {
        run(argc, argv);
        rclcpp::shutdown();
        return 0;
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        rclcpp::shutdown();
        return 1;
    }
}
