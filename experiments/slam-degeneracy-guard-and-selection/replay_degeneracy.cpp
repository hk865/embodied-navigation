// 进程内串行驱动原生 LIVMapper，复用定时点适配、同步、去畸变、迭代更新及快照。
#include <fast_livo2_core/core/LIVMapper.h>
#include <image_transport/image_transport.hpp>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <stdexcept>

namespace fs = std::filesystem;
using Cloud = sensor_msgs::msg::PointCloud2;
using Imu = sensor_msgs::msg::Imu;

namespace {
template<class T> T read_value(std::istream &stream) {
    T value;
    stream.read(reinterpret_cast<char *>(&value), sizeof(value));
    return value;
}

Cloud::SharedPtr read_cloud(std::istream &stream) {
    auto msg = std::make_shared<Cloud>();
    msg->header.stamp = rclcpp::Time(read_value<int64_t>(stream));
    msg->header.frame_id = "livox_frame";
    msg->width = read_value<uint32_t>(stream);
    if (msg->width > 1000000)
        throw std::runtime_error("invalid cloud length");
    msg->height = 1;
    msg->point_step = 24;
    msg->row_step = msg->width * msg->point_step;
    msg->data.resize(msg->row_step);
    stream.read(reinterpret_cast<char *>(msg->data.data()), msg->row_step);
    for (const auto &name : {"x", "y", "z", "intensity", "t", "ring"}) {
        sensor_msgs::msg::PointField f;
        f.name = name;
        f.offset = msg->fields.size() * 4;
        f.count = 1;
        f.datatype = f.offset < 16 ? f.FLOAT32 : f.offset == 16 ? f.UINT32 : f.UINT8;
        msg->fields.push_back(f);
    }
    return msg;
}

Imu::SharedPtr read_imu(std::istream &stream) {
    auto msg = std::make_shared<Imu>();
    msg->header.stamp = rclcpp::Time(read_value<int64_t>(stream));
    for (auto *v : {&msg->angular_velocity, &msg->linear_acceleration}) {
        v->x = read_value<double>(stream);
        v->y = read_value<double>(stream);
        v->z = read_value<double>(stream);
    }
    return msg;
}

// 仅消费上次已发布激光帧以后、当前帧时刻及以前的最近观测，不复用陈旧速度。
class AidingStream {
    using Observation = VoxelMapManager::VelocityObservation;
    struct Row { double stamp; Observation observation; };
    std::vector<Row> rows;
    size_t next = 0;
  public:
    AidingStream(const fs::path &directory, bool enabled, bool wheel) {
        if (!enabled)
            return;
        std::ifstream input(directory / (wheel ? "proprio.txt" : "visual.txt"));
        Row row{};
        if (wheel) {
            std::ifstream axis(directory / "forward.txt");
            auto &a = row.observation.axis_body;
            if (!(axis >> a.x() >> a.y() >> a.z()) || std::abs(a.norm()-1) > 1e-6)
                throw std::runtime_error("invalid wheel axis");
        }
        auto &v = row.observation.velocity_body;
        while (input >> row.stamp) {
            if (!(input >> v.x() >> v.y() >> v.z() >> row.observation.sigma) ||
                !(row.observation.sigma > 0) || !v.allFinite() ||
                (!rows.empty() && row.stamp <= rows.back().stamp))
                throw std::runtime_error("invalid velocity");
            rows.push_back(row);
        }
        if (!input.eof() || rows.empty())
            throw std::runtime_error("invalid aiding stream");
    }

    Observation take(double previous, double now) {
        Observation out{};
        while (next < rows.size() && rows[next].stamp <= now) {
            if (previous > 0 && rows[next].stamp > previous)
                out = rows[next].observation;
            ++next;
        }
        return out;
    }
};

void spectrum(std::ostream &out, const VoxelMapManager &map) {
    if (!map.guard_params.enabled) {
        out << ",0,0,0,0,0,0,-1,-1," << map.effct_feat_num_ << ',' << map.effct_feat_num_
            << ",0,0,0,0,0,0,0,0";
        return;
    }
    const auto &r = map.guard_result;
    for (int i = 0; i < 6; ++i)
        out << ',' << r.eigenvectors[i * 6];
    out << ',' << r.eigenvalues[0] << ',' << map.guard_mean_weight << ',' << r.total_count
        << ',' << r.selected_count << ',' << r.is_degenerate << ',' << r.early_stopped
        << ',' << map.guard_projected << ',' << map.guard_length << ',' << map.guard_maximum
        << ',' << map.guard_ratio << ',' << map.used_visual << ',' << map.used_wheel;
}

void replay(const fs::path &input, const fs::path &output, const std::string &sensor,
            const std::string &arm, double deg, double recover, double early, const fs::path &aiding) {
    const bool mid = sensor == "mid360";
    const bool enabled = arm != "baseline";
    const bool visual = arm == "visual" || arm == "fused";
    const bool wheel = arm == "wheel" || arm == "fused";
    if ((!mid && sensor != "avia") || (enabled && arm != "select" && arm != "soft" && !visual && !wheel)
        || ((visual || wheel) && aiding.empty()))
        throw std::invalid_argument("invalid sensor or arm");
    AidingStream camera(aiding, visual, false), encoder(aiding, wheel, true);
    if (!fs::create_directories(output))
        throw std::runtime_error("output directory already exists");
    std::ifstream clouds(input / "clouds.bin", std::ios::binary), imu(input / "imu.bin", std::ios::binary);
    std::ofstream poses(output / "online.txt"), frames(output / "frames.csv"), params(output / "params.txt");
    for (std::ios *stream : std::vector<std::ios *>{&clouds, &imu, &poses, &frames, &params})
        stream->exceptions(std::ios::badbit | std::ios::failbit);
    const std::vector<double> extrinsic = mid ? std::vector<double>{-.011, -.02329, .04412}
                                               : std::vector<double>{.04165, .02326, -.0284};
    rclcpp::NodeOptions options;
    options.parameter_overrides({
        {"common.img_en", 0}, {"common.allow_lio_only", true},
        {"common.allow_ouster_lidar", true}, {"common.require_complete_imu", true},
        {"preprocess.lidar_type", int(OUST64)}, {"preprocess.scan_line", mid ? 4 : 6},
        {"preprocess.blind", mid ? .5 : .8}, {"preprocess.point_filter_num", 1},
        {"preprocess.filter_size_surf", .1}, {"uav.gravity_align_en", mid},
        {"extrin_calib.extrinsic_T", extrinsic},
        {"extrin_calib.extrinsic_R", std::vector<double>{1.,0.,0.,0.,1.,0.,0.,0.,1.}},
        {"imu.acc_cov", .5}, {"imu.gyr_cov", .3}, {"imu.b_acc_cov", .0001}, {"imu.b_gyr_cov", .0001},
        {"lio.dept_err", .02}, {"lio.beam_err", .05}, {"lio.min_eigen_value", .0025},
        {"lio.max_layer", 2}, {"lio.layer_init_num", std::vector<int64_t>{5,5,5,5,5}},
        {"local_map.map_sliding_en", true}, {"backend.snapshot_directory", (output/"spool").string()},
        {"backend.queue_capacity", 32}, {"backend.max_ready_directories", 256},
        {"backend.min_interval_s", 1.2}, {"backend.max_interval_s", 1.2},
        {"lio.guard.enabled", enabled}, {"lio.guard.project", enabled && arm != "select"},
        {"lio.guard.ratio_enter", deg}, {"lio.guard.ratio_recover", recover},
        {"lio.guard.ratio_early", early},
    });
    auto node = std::make_shared<rclcpp::Node>("guard_replay", options);
    LIVMapper mapper(node, node->get_name());
    if (!mapper.backend_snapshots || (enabled && !node->has_parameter("lio.guard.enabled")))
        throw std::runtime_error("missing native hooks");
    image_transport::ImageTransport images(node);
    mapper.initializeSubscribersAndPublishers(node, images);
    for (const auto &name : node->list_parameters({}, 0).names)
        params << name << '=' << node->get_parameter(name).value_to_string() << '\n';
    params.close();
    frames << "stamp,x,y,z,qx,qy,qz,qw,ux,uy,uz,vx,vy,vz,lambda_min,mean_weight,total,selected,"
              "degenerate,early,damped,length,lambda_max,ratio,visual,wheel,ms\n" << std::setprecision(17);
    poses << std::setprecision(17);
    auto &m = mapper.LidarMeasures;
    int scans = 0, written = 0;
    while (clouds.peek() != EOF) {
        const auto cloud = read_cloud(clouds);
        ++scans;
        mapper.receive_cloud(cloud);
        // 每次仅追加同步器要求的真实 IMU，末帧覆盖不足则保留缺口。
        bool ready = mapper.sync_packages(m);
        while (!ready && !mapper.lid_raw_data_buffer.empty() && !imu.eof() && imu.peek() != EOF) {
            mapper.receive_imu(read_imu(imu));
            ready = mapper.sync_packages(m);
        }
        if (!ready)
            continue;
        const auto start = std::chrono::steady_clock::now();
        mapper.handleFirstFrame();
        mapper.processImu();
        auto &map = *mapper.voxelmap_manager;
        map.visual_velocity = camera.take(map.previous_stamp, m.last_lio_update_time);
        map.wheel_velocity = encoder.take(map.previous_stamp, m.last_lio_update_time);
        mapper.stateEstimationAndMapping();
        const auto ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start);
        if (mapper.feats_undistort->empty())
            continue;
        const auto &state = mapper._state;
        if (!state.rot_end.allFinite() || !state.pos_end.allFinite() || !state.cov.allFinite())
            throw std::runtime_error("nonfinite posterior");
        const Eigen::Quaterniond q(state.rot_end);
        const auto &p = state.pos_end;
        poses << m.last_lio_update_time;
        frames << m.last_lio_update_time;
        for (double x : {p.x(), p.y(), p.z(), q.x(), q.y(), q.z(), q.w()}) {
            poses << ' ' << x;
            frames << ',' << x;
        }
        poses << '\n';
        spectrum(frames, map);
        frames << ',' << ms.count() << '\n';
        ++written;
    }
    mapper.backend_snapshots->close();
    const auto stats = mapper.backend_snapshots->stats();
    frames.close();
    poses.close();
    std::cerr << "scans=" << scans << " poses=" << written << " snapshots=" << stats.written << '\n';
    if (!written || stats.candidates != stats.written)
        throw std::runtime_error("missing trajectory or snapshots");
}
} // 匿名命名空间

int main(int argc, char **argv) {
    if (argc != 8 && argc != 9) {
        std::cerr << "replay_degeneracy INPUT OUTPUT mid360|avia baseline|select|soft|visual|wheel|fused ENTER REC EARLY [AIDING]\n";
        return 2;
    }
    rclcpp::init(0, nullptr);
    try {
        replay(argv[1], argv[2], argv[3], argv[4], std::stod(argv[5]), std::stod(argv[6]), std::stod(argv[7]),
               argc == 9 ? argv[8] : "");
    } catch (const std::exception &e) {
        std::cerr << e.what() << '\n';
        rclcpp::shutdown();
        return 1;
    }
    rclcpp::shutdown();
}
