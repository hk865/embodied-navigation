#include "LIVMapper.h"
#include "joint_replay.hpp"
#include <rclcpp/serialization.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <chrono>
#include <iomanip>

namespace livo_replay {
namespace {
using Vec = Eigen::Vector3d;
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
void save_map(const LIVMapper& m) {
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
    static std::ofstream output("planes.bin", std::ios::binary);
    output.exceptions(std::ios::badbit | std::ios::failbit);
    emit(output, m.LidarMeasures.last_lio_update_time, leaves);
}

}

using Packet = rosbag2_storage::SerializedBagMessage;
using Clock = std::chrono::steady_clock;

template<typename Message>
std::shared_ptr<Message> extract(const Packet& packet) {
    rclcpp::SerializedMessage msg(*packet.serialized_data);
    auto out = std::make_shared<Message>();
    rclcpp::Serialization<Message> converter;
    converter.deserialize_message(&msg, out.get());
    return out;
}

void Recorder::open() {
    auto output = [](std::ofstream& file, const char* name) {
        file.exceptions(std::ios::badbit | std::ios::failbit);
        file.open(name);
        file << std::setprecision(17);
    };
    output(lio, "aft_mapped_to_init.tum");
    output(vio, "post_vio_odometry.tum");
    output(status, "image_updates.csv");
    output(windows, "windows.csv");
    status << "time_ns,updated\n";
    windows << "stage,stamp,initializing,count,first_ns,last_ns\n";
}

void Recorder::pose(bool after_image, const nav_msgs::msg::Odometry& msg, bool updated) {
    if (!active()) return;
    const auto& t = msg.header.stamp;
    const auto& p = msg.pose.pose.position;
    const auto& q = msg.pose.pose.orientation;
    auto& stream = after_image ? vio : lio;
    stream << t.sec << '.' << std::setw(9) << std::setfill('0') << t.nanosec << ' '
           << p.x << ' ' << p.y << ' ' << p.z << ' ' << q.x << ' ' << q.y << ' ' << q.z << ' ' << q.w << '\n';
    if (after_image)
        status << rclcpp::Time(t).nanoseconds() << ',' << updated << '\n';
}

void Recorder::window(const LIVMapper& mapper, bool initializing) {
    const auto& group = mapper.LidarMeasures;
    const auto& m = group.measures.back();
    const auto& u = m.imu;
    windows << int(group.lio_vio_flg) << ',' << (group.lio_vio_flg == VIO ? m.vio_time : m.lio_time)
            << ',' << initializing << ',' << u.size() << ','
            << (u.empty() ? 0 : rclcpp::Time(u.front()->header.stamp).nanoseconds()) << ','
            << (u.empty() ? 0 : rclcpp::Time(u.back()->header.stamp).nanoseconds()) << '\n';
}

void run(LIVMapper& mapper, const std::string& path, double seconds) {
    // 每次只送入一个原始包，严格保持记录顺序，复用串行入口的回调和同步器。
    if (mapper.pipeline_mode != "serial")
        throw std::runtime_error("direct replay requires serial ingress");
    rosbag2_cpp::Reader reader;
    reader.open(path);
    std::ofstream times("processing.csv");
    times.exceptions(std::ios::badbit | std::ios::failbit);
    times << "stage,time,cost_ms\n" << std::setprecision(17);
    size_t imu = 0, cloud = 0, image = 0;
    int64_t first = 0, last = 0;
    auto begin = Clock::now();
    unsigned views = 0;
    mapper.start_ingress();
    while (reader.has_next() && rclcpp::ok()) {
        auto packet = reader.read_next();
        const int64_t stamp = packet->recv_timestamp;
        if (!first) first = stamp;
        if (seconds > 0 && stamp-first >= std::llround(seconds * 1e9)) break;
        if (stamp < last) throw std::runtime_error("backward MCAP record order");
        last = stamp;
        if (packet->topic_name == mapper.imu_topic) {
            mapper.receive_imu(extract<sensor_msgs::msg::Imu>(*packet));
            ++imu;
        } else if (packet->topic_name == mapper.lid_topic) {
            mapper.receive_cloud(extract<sensor_msgs::msg::PointCloud2>(*packet));
            ++cloud;
        } else if (packet->topic_name == mapper.img_topic && mapper.img_en) {
            mapper.receive_image(extract<sensor_msgs::msg::Image>(*packet));
            ++image;
        } else {
            continue;
        }
        while (mapper.sync_packages(mapper.LidarMeasures)) {
            const auto start = Clock::now();
            mapper.handleFirstFrame();
            mapper.processImu();
            mapper.stateEstimationAndMapping();
            const double ms = std::chrono::duration<double, std::milli>(Clock::now()-start).count();
            times << int(mapper.LidarMeasures.lio_vio_flg) << ','
                  << mapper.LidarMeasures.last_lio_update_time << ',' << ms << '\n';
            // 只在视觉处理结束后取稀疏地图诊断，另计开销，限制输出规模。
            if (mapper.LidarMeasures.lio_vio_flg == VIO && ++views % 30 == 0 && views <= 420)
                save_map(mapper);
        }
    }
    mapper.stop_ingress(rclcpp::ok());
    std::ofstream receipt("input.csv");
    receipt.exceptions(std::ios::badbit | std::ios::failbit);
    receipt << "imu,lidar,image,first_ns,last_ns,elapsed_s,imu_left,lidar_left,image_left\n"
            << imu << ',' << cloud << ',' << image << ',' << first << ',' << last << ','
            << std::chrono::duration<double>(Clock::now()-begin).count() << ','
            << mapper.imu_buffer.size() << ',' << mapper.lid_raw_data_buffer.size()
            << ',' << mapper.img_buffer.size() << '\n';
}
} // namespace livo_replay
