#include "input.hpp"
#include "publication.hpp"
#include "feedback_sampling.hpp"
#include "velocity_aiding.hpp"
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
    const bool optimize, swap;
    const midterm::Publication publication;
    fastlivo_backend::AidingStream camera, wheel;
    std::ofstream timing;
    double pair_ms = 0;
    midterm::Window window;
    midterm::ReanchorGate gate;
    Feedback feedback;
    // local 只确定采样点之间的相对位置，绝不直接送入里程计发布链。
    Pose local = Pose::Identity(), correction = Pose::Identity();
    uint64_t geometry_revision = 0;
    bool guard_interval = false;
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
        k->initial = k->world = local*raw;
        k->odom = raw;
        const size_t count = midterm::sampleFrame(m, *k);
        const auto batch = window.push(k, weak);
        const double select_ms = millis(start);
        const auto solve = Clock::now();
        const auto q = midterm::optimize(batch, window.anchor());
        const double ba_ms = millis(solve);
        const bool guarded = std::exchange(guard_interval, false);
        if (q.retained) {
            local = midterm::relativeCorrection(k->world, raw);
            ++geometry_revision;
        }
        // 五个相机周期内只要触发过补救就冻结。局部窗口仍可计算，但两个外部出口都不提交。
        const bool blocked = guarded || weak || !q.retained || !k->projection.observable;
        const bool issued = midterm::updatePublication(publication, batch, blocked, correction);
        if (issued)
            midterm::publishRevision(revision_fd, ++pose_revision, stamp, correction, k->published);
        for (const auto &f : batch) {
            revisions << stamp << ' ' << f->stamp;
            writePose(revisions, f->published);
            revisions << '\n';
        }
        const V3D drift = k->world.translation()-raw.translation();
        Feedback::Receipt r;
        int support = 0;
        bool permit = false;
        double prepare_ms = 0, retire_ms = 0;
        // 只允许满窗、有独立留出支撑且满足一致性门的增量写图，不重置估计器。
        const auto ready = Clock::now();
        if (swap) {
            const auto points = midterm::cleanMap(batch, local.inverse(), support);
            const bool supported = q.retained && batch.size()==midterm::Window::budget &&
                                   support >= 200 && support*5 >= int(count);
            permit = gate.observe(stamp, drift, local.linear(), blocked, supported);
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
                auto buffer = feedback.prepare(m, stamp, world, geometry_revision, validation);
                prepare_ms = millis(ready);
                r = feedback.commit(m, stamp, std::move(buffer));
                if ((!r.applied && !r.empty) || r.pose_seq != geometry_revision)
                    throw std::runtime_error("局部热图版本或同戳提交被拒绝");
                if (r.applied) gate.committed();
                const auto retire = Clock::now();
                buffer.reset();
                retire_ms = millis(retire);
            }
        }
        const bool reanchored = (raw.translation() != m._state.pos_end || raw.linear() != m._state.rot_end);
        log << stamp << ' ' << batch.size() << ' ' << window.resident() << ' ' << window.anchor()
            << ' ' << window.reactivated << ' ' << strength << ' ' << weak << ' ' << q.clusters
            << ' ' << q.observations << ' ' << q.accepted << ' ' << issued << ' ' << drift.norm()
            << ' ' << support << ' ' << (r.applied ? r.swap_ns : 0) << ' ' << reanchored << ' ' << r.voxels
            << ' ' << r.visual_voxels << ' ' << select_ms << ' ' << ba_ms << ' ' << prepare_ms
            << ' ' << retire_ms << ' ' << millis(start) << ' ' << pose_revision << ' ' << r.pose_seq
            << ' ' << r.invalidated << ' ' << r.preserved << ' ' << r.empty << ' ' << permit
            << ' ' << m.vio_manager->feat_map.size() << ' ' << map.voxel_map_.size()
            << ' ' << k->dynamic_points << ' ' << k->dynamic_surface_points << ' ' << k->dynamic_roots
            << ' ' << q.retained << ' ' << geometry_revision << ' ' << guarded << ' ' << blocked
            << ' ' << k->projection.minimum << ' ' << k->projection.ratio << std::endl;
    }
public:
    midterm::Tracking tracking;
    int frames = 0, keys = 0;
    Replay(bool ba, bool hot, midterm::Publication mode, const std::string &aiding, const std::string &out, int fd):
            optimize(ba), swap(hot), publication(mode), camera(aiding, !aiding.empty(), false),
            wheel(aiding, !aiding.empty(), true), timing(out+"/frames.txt"), window(true), revision_fd(fd),
            online(out+"/online.txt"), revisions(out+"/revisions.txt"), log(out+"/events.txt"), tracking(out) {
        for (auto *file : {&online, &revisions, &log, &timing}) {
            file->exceptions(std::ios::badbit | std::ios::failbit);
            *file << std::setprecision(17);
        }
        log << "stamp count resident anchor reactivated strength weak clusters observations steps retained "
               "drift support swap_ns reanchored voxels visual select_ms ba_ms prepare_ms retire_ms total_ms "
               "pose_revision applied_revision invalidated preserved empty permit visual_buckets lidar_roots "
               "dynamic_points dynamic_surface_points dynamic_roots "
               "ba_accepted geometry_revision guarded blocked minimum ratio\n";
        timing << "stamp ms mask degenerate damped visual wheel matches activated\n";
    }

    void process(LIVMapper &m) {
        while (m.sync_packages(m.LidarMeasures)) {
            const auto start = Clock::now();
            auto &map = *m.voxelmap_manager;
            const bool lidar = m.LidarMeasures.lio_vio_flg == LIO;
            if (lidar) pair_ms = 0;
            m.handleFirstFrame();
            m.processImu();
            if (lidar && map.guard_params.enabled) {
                const double now = m.LidarMeasures.last_lio_update_time;
                map.visual_velocity = camera.take(map.previous_stamp, now);
                map.wheel_velocity = wheel.take(map.previous_stamp, now);
            }
            m.stateEstimationAndMapping();
            if (lidar) {
                guard_interval |= map.guard_activated;
                pair_ms = millis(start);
            }
            if (m.LidarMeasures.lio_vio_flg != VIO ||
                m.pending_pair.outcome != PendingLivoPair::VioCompleted) continue;
            const auto stamp = m.pending_pair.source_stamp_ns;
            Pose raw = Pose::Identity();
            raw.linear() = m._state.rot_end;
            raw.translation() = m._state.pos_end;
            // 下次弱向速度残差相对本次视觉后位置，避免重复计入同戳视觉修正。
            map.previous_position = raw.translation();
            if (!raw.matrix().allFinite()) throw std::runtime_error("原生状态发散");
            if (frames++ % 5 == 0 && optimize) {
                ++keys;
                keyframe(m, stamp, raw);
            }
            Pose live = Pose::Identity();
            live.linear() = m._state.rot_end;
            live.translation() = m._state.pos_end;
            if (live.matrix() != raw.matrix())
                throw std::runtime_error("换图直接改写了估计器位姿");
            tracking.update(m, stamp, correction, pose_revision);
            // 计时含本次激光、视觉、局部优化、同步修订与回收，排除文件解码和两阶段之间的等待。
            const double ms = pair_ms + millis(start);
            timing << stamp << ' ' << ms << ' ' << std::count(map.guard_dynamic_mask.begin(),
                      map.guard_dynamic_mask.end(), uint8_t(1)) << ' ' << map.guard_result.is_degenerate
                   << ' ' << map.guard_projected << ' ' << map.used_visual << ' ' << map.used_wheel
                   << ' ' << map.ptpl_list_.size() << ' ' << map.guard_activated << '\n';
            online << stamp;
            writePose(online, correction*live);
            writePose(online, correction);
            writePose(online, live);
            online << ' ' << m.vio_manager->last_frame_ekf_updated << std::endl;
        }
    }
};

void run(int argc, char **argv) {
    if (argc < 5 || std::string(argv[3]) != "--revision-fd")
        throw std::invalid_argument("用法 replay 输入流 输出目录 --revision-fd 通道 --ros-args --params-file 配置");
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
    const bool ba = node->declare_parameter<bool>("feedback.optimize", false);
    const bool swap = node->declare_parameter<bool>("feedback.hot_swap", false);
    const auto aiding = node->declare_parameter<std::string>("feedback.aiding_directory", "");
    if (swap && !ba) throw std::invalid_argument("热换需要局部优化提供候选平面");
    if (!aiding.empty() && !mapper.voxelmap_manager->guard_params.enabled)
        throw std::invalid_argument("速度补救需要启用退化守卫");
    const auto publication = node->declare_parameter<std::string>("feedback.publication", "geometry");
    if (publication != "geometry" && publication != "regularized")
        throw std::invalid_argument("未知局部反馈发布方式");
    mapper.voxelmap_manager->preserve_lio_rows = node->declare_parameter<bool>("feedback.preserve_lio", false);
    const auto mode = publication == "geometry" ? midterm::Publication::Geometry : midterm::Publication::Regularized;
    Replay replay(ba, swap, mode, aiding, argv[2], std::stoi(argv[4]));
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
