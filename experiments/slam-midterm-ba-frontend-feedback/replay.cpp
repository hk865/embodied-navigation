#include "input.hpp"
#include "publication.hpp"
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

using midterm::writePose;

class Replay {
    int arm;
    midterm::Window window;
    midterm::ReanchorGate gate;
    Feedback feedback;
    Pose correction = Pose::Identity();
    int revision_fd;
    uint64_t pose_revision = 0;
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
        k->odom = raw;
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
        if (q.retained) {
            correction = midterm::relativeCorrection(k->world, raw);
            midterm::publishRevision(revision_fd, ++pose_revision, stamp, correction, k->world);
        }
        const V3D drift = k->world.translation()-raw.translation();
        Feedback::Receipt r;
        int support = 0;
        bool permit = false;
        double prepare_ms = 0, retire_ms = 0;
        // 保持原生系。臂三仅用原有一致性门筛选局部写图机会，永不重置滤波器。
        const auto ready = Clock::now();
        if (arm != 1) {
            const auto points = midterm::cleanMap(batch, correction.inverse(), support);
            const bool supported = q.retained && batch.size()==midterm::Window::budget &&
                                   support >= 200 && support*5 >= int(count);
            permit = arm==2 ? supported : gate.observe(stamp, drift, correction.linear(), weak, supported);
            if (permit && keys%4==0) {
                // cleanMap 按关键帧时间顺序输出，末尾 support 个点来自本帧。
                // 不让本帧进入候选树拟合，直接使用原生系的本帧采样点核验新旧面。
                std::vector<pointWithVar> world(points.size()-support);
                std::vector<V3D> validation;
                validation.reserve(count);
                for (const auto &p : k->points) validation.push_back(raw*p.body);
                for (size_t i=0; i<world.size(); ++i) {
                    world[i].point_w = points[i].body;
                    world[i].var = points[i].covariance;
                }
                auto buffer = feedback.prepare(m, stamp, world, pose_revision, validation);
                prepare_ms = millis(ready);
                r = feedback.commit(m, stamp, std::move(buffer));
                if ((!r.applied && !r.empty) || r.pose_seq != pose_revision)
                    throw std::runtime_error("局部热图版本或同戳提交被拒绝");
                if (arm==3 && r.applied) gate.committed();
                const auto retire = Clock::now();
                buffer.reset();
                retire_ms = millis(retire);
            }
        }
        const bool reanchored = (raw.translation() != m._state.pos_end || raw.linear() != m._state.rot_end);
        log << stamp << ' ' << batch.size() << ' ' << window.resident() << ' ' << window.anchor()
            << ' ' << window.reactivated << ' ' << strength << ' ' << weak << ' ' << q.clusters
            << ' ' << q.observations << ' ' << q.accepted << ' ' << q.retained << ' ' << drift.norm()
            << ' ' << support << ' ' << (r.applied ? r.swap_ns : 0) << ' ' << reanchored << ' ' << r.voxels
            << ' ' << r.visual_voxels << ' ' << select_ms << ' ' << ba_ms << ' ' << prepare_ms
            << ' ' << retire_ms << ' ' << millis(start) << ' ' << pose_revision << ' ' << r.pose_seq
            << ' ' << r.invalidated << ' ' << r.preserved << ' ' << r.empty << ' ' << permit
            << ' ' << m.vio_manager->feat_map.size() << ' ' << map.voxel_map_.size() << std::endl;
    }
public:
    midterm::Tracking tracking;
    int frames = 0, keys = 0;
    Replay(int arm, bool adaptive, const std::string &out, int fd): arm(arm), window(adaptive), revision_fd(fd),
            online(out+"/online.txt"), revisions(out+"/revisions.txt"), log(out+"/events.txt"), tracking(out) {
        for (auto *file : {&online, &revisions, &log}) {
            file->exceptions(std::ios::badbit | std::ios::failbit);
            *file << std::setprecision(17);
        }
        log << "stamp count resident anchor reactivated strength weak clusters observations steps retained "
               "drift support swap_ns reanchored voxels visual select_ms ba_ms prepare_ms retire_ms total_ms "
               "pose_revision applied_revision invalidated preserved empty permit visual_buckets lidar_roots\n";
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
            if (live.matrix() != raw.matrix())
                throw std::runtime_error("换图直接改写了估计器位姿");
            tracking.update(m, stamp, correction, pose_revision);
            online << stamp;
            writePose(online, correction*live);
            writePose(online, correction);
            writePose(online, live);
            online << ' ' << m.vio_manager->last_frame_ekf_updated << std::endl;
        }
    }
};

void run(int argc, char **argv) {
    if (argc < 7 || std::string(argv[5])!="--revision-fd" || (std::string(argv[3])!="fifo" && std::string(argv[3])!="adaptive") ||
        std::string(argv[4]).size()!=1 || argv[4][0]<'1' || argv[4][0]>'3')
        throw std::invalid_argument("用法 replay 输入流 输出目录 fifo|adaptive 1|2|3 --revision-fd 通道 --ros-args --params-file 配置");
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
    Replay replay(argv[4][0]-'0', std::string(argv[3])=="adaptive", argv[2], std::stoi(argv[6]));
    // 固定稠密代数的归约顺序，保留原生独立残差槽的并行计算。
    Eigen::setNbThreads(1);
    cv::setNumThreads(1);
    while (input.next(mapper, replay.tracking)) replay.process(mapper);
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
