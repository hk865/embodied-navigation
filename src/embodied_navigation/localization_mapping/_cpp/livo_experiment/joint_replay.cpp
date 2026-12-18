#include "LIVMapper.h"
#include "joint_replay.hpp"
#include <rclcpp/serialization.hpp>
#include <rosbag2_cpp/reader.hpp>
#include <chrono>
#include <iomanip>

namespace livo_replay {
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
