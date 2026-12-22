// 从标准输入接收实录的三种序列化传感器消息。估计器不读里程计、轨迹、仿真参考或标签。
#include "LIVMapper.h"
#include "frozen_association.hpp"
#include <rclcpp/serialization.hpp>
#include <image_transport/image_transport.hpp>
#include <chrono>
#include <fstream>
#include <iomanip>
#include <sys/socket.h>

namespace {
using Clock = std::chrono::steady_clock;

template <typename T>
std::shared_ptr<T> read_packet(uint32_t size) {
    rclcpp::SerializedMessage buffer(size);
    auto &raw = buffer.get_rcl_serialized_message();
    raw.buffer_length = size;
    if (!std::cin.read(reinterpret_cast<char *>(raw.buffer), size))
        throw std::runtime_error("消息在传输中截断");
    auto data = std::make_shared<T>();
    rclcpp::Serialization<T>().deserialize_message(&buffer, data.get());
    return data;
}

void record(std::ostream &out, LIVMapper &m, size_t event, double ms, std::ostream &budget, std::ostream &time) {
    auto used = surface_prior::boundary();
    budget << used.queried << ' ' << used.stopped << ' ' << used.weak << '\n';
    time << used.timed_rows << ' ' << used.first << ' ' << used.last << '\n';
    const auto &s = m._state;
    Eigen::Quaterniond q(s.rot_end);
    out << m.post_vio_last_published_stamp_ns << ' ' << event << ' ' << ms << ' '
        << used.calls << ' ' << used.considered << ' ' << used.replaced << ' '
        << used.visual << ' ' << used.removed << ' ' << used.elapsed_ms << ' '
        << s.pos_end.transpose() << ' ' << q.coeffs().transpose() << ' '
        << s.vel_end.transpose() << ' ' << s.bias_g.transpose() << ' '
        << s.bias_a.transpose() << ' ' << s.cov.diagonal().transpose() << '\n';
}

// 只用继承的本地消息套接字。逐消息握手将中端的观测截止在触发原生状态的事件。
struct Handoff {
    int64_t stamp, publish;
    double data[12];
};

void transition(int channel, LIVMapper &m) {
    Handoff state{m.post_vio_last_published_stamp_ns, 0, {}};
    Eigen::Map<Eigen::Matrix3d>(state.data) = m._state.rot_end;
    Eigen::Map<Eigen::Vector3d>(state.data+9) = m._state.pos_end;
    if (send(channel, &state, sizeof(state), MSG_NOSIGNAL) != sizeof(state))
        throw std::runtime_error("前端位姿未送达");
    Handoff result{};
    if (recv(channel, &result, sizeof(result), MSG_TRUNC) != sizeof(result) || result.stamp != state.stamp)
        throw std::runtime_error("中端修订与当前帧不符");
    if (result.publish) {
        surface_prior::activate(Eigen::Map<Eigen::Matrix3d>(result.data),
                                Eigen::Map<Eigen::Vector3d>(result.data+9));
    }
}

void replay(LIVMapper &m, int limit, int channel) {
    if (m.pipeline_mode != "serial" || !m.complete_scan_watermark || !m.same_pair_vio_handoff || m.use_gps)
        throw std::runtime_error("需要串行、整扫水位、同帧移交并关闭外部定位");
    std::ofstream budget("selection.txt");
    budget.exceptions(std::ios::badbit | std::ios::failbit);
    std::ofstream times("times.txt");
    times.exceptions(std::ios::badbit | std::ios::failbit);
    std::ofstream output("states.txt");
    output.exceptions(std::ios::badbit | std::ios::failbit);
    output << std::setprecision(17);
    int frames = 0;
    size_t event = 0;
    double ms = 0.;
    m.start_ingress();
    while (!limit || frames < limit) {
        uint32_t header[2];
        if (!std::cin.read(reinterpret_cast<char *>(header), sizeof(header))) {
            if (std::cin.eof() && !std::cin.gcount())
                break;
            throw std::runtime_error("消息头截断");
        }
        auto size = header[1];
        if (!size || size > (16u << 20))
            throw std::runtime_error("无效的相机、激光或惯导包长度");
        ++event;
        using namespace sensor_msgs::msg;
        switch (header[0]) {
            case 1: m.receive_imu(read_packet<Imu>(size)); break;
            case 2: m.receive_complete_scan(read_packet<fastlivo_scan::Certificate>(size)); break;
            case 3: m.receive_image(read_packet<Image>(size)); break;
            default: throw std::runtime_error("输入包含非传感器消息");
        }
        while (m.sync_packages(m.LidarMeasures)) {
            const int64_t last = m.post_vio_last_published_stamp_ns;
            auto start = Clock::now();
            m.handleFirstFrame();
            const double begin = m.LidarMeasures.last_lio_update_time;
            m.processImu();
            if (m.LidarMeasures.lio_vio_flg == LIO)
                surface_prior::interval(m.LidarMeasures.last_lio_update_time-begin);
            m.stateEstimationAndMapping();
            ms += std::chrono::duration<double,std::milli>(Clock::now()-start).count();
            if (m.post_vio_last_published_stamp_ns != last) {
                record(output, m, event, ms, budget, times);
                ms = 0.;
                if (channel >= 0) transition(channel, m);
                if (!(++frames % 100)) {
                    output.flush();
                    std::cerr << "已发布视觉后位姿 " << frames << '\n';
                }
            }
        }
        if (channel >= 0 && send(channel, &event, sizeof(event), MSG_NOSIGNAL) != sizeof(event))
            throw std::runtime_error("无法确认输入事件");
    }
    m.stop_ingress(true);
    std::cerr << "输入事件 " << event << " 位姿 " << frames << '\n';
    if (!frames || (limit && frames != limit))
        throw std::runtime_error("没有收到要求数量的视觉后位姿");
}
}

int main(int argc, char **argv) {
    try {
        if (argc < 4)
            throw std::runtime_error("缺少回放臂、地图或帧数");
        surface_prior::configure(argv[2], argv[1]);
        rclcpp::init(argc, argv);
        auto node = std::make_shared<rclcpp::Node>("laserMapping");
        image_transport::ImageTransport transport(node);
        LIVMapper mapper(node, node->get_name());
        mapper.initializeSubscribersAndPublishers(node, transport);
        const int channel = argc > 4 && argv[4][0] != '-' ? std::stoi(argv[4]) : -1;
        replay(mapper, std::stoi(argv[3]), channel);
    } catch (const std::exception &e) {
        std::cerr << "前端隔离回放失败 " << e.what() << '\n';
        if (rclcpp::ok()) rclcpp::shutdown();
        return 2;
    }
    rclcpp::shutdown();
}
