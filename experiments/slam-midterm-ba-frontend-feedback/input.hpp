#pragma once

#include <fast_livo2_core/core/LIVMapper.h>
#include <cstring>
#include <fstream>

// 冻结流只包含估计器可见的三个传感器。按可用时刻顺序调用原生串行入口。
class Measurements {
    std::ifstream input;
    template<typename T> T read() {
        T value;
        input.read(reinterpret_cast<char*>(&value), sizeof(value));
        return value;
    }
public:
    int imu = 0, scans = 0, images = 0;
    explicit Measurements(const std::string &path): input(path, std::ios::binary) {
        input.exceptions(std::ios::badbit | std::ios::failbit);
    }

    template<class Publisher> bool next(LIVMapper &mapper, Publisher &tracking) {
        if (input.peek() == EOF) return false;
        auto type = read<char>();
        auto stamp = rclcpp::Time(int64_t(read<uint64_t>()));
        auto bytes = read<uint32_t>();
        if (type == 'I' && bytes == 48) {
            auto msg = std::make_shared<sensor_msgs::msg::Imu>();
            msg->header.stamp = stamp;
            for (auto *v : {&msg->linear_acceleration, &msg->angular_velocity}) {
                v->x = read<double>();
                v->y = read<double>();
                v->z = read<double>();
            }
            mapper.receive_imu(msg);
            tracking.measure(mapper, stamp.nanoseconds(), *msg);
            ++imu;
        } else if (type == 'C' && bytes > 8 && bytes < 16000000) {
            auto msg = std::make_shared<sensor_msgs::msg::Image>();
            msg->header.stamp = stamp;
            msg->width = msg->step = read<uint32_t>();
            msg->height = read<uint32_t>();
            if (uint64_t(msg->width) * msg->height != bytes - 8)
                throw std::runtime_error("相机载荷与分辨率不符");
            msg->encoding = "bgr8";
            msg->step = 3*msg->width;
            msg->data.resize((bytes-8)*3);
            cv::Mat gray(msg->height, msg->width, CV_8UC1);
            input.read(reinterpret_cast<char*>(gray.data), bytes - 8);
            cv::Mat color(msg->height, msg->width, CV_8UC3, msg->data.data());
            cv::cvtColor(gray, color, cv::COLOR_GRAY2BGR);
            mapper.receive_image(msg);
            ++images;
        } else if (type == 'O' && bytes && bytes % 32 == 0 && bytes < 32000000) {
            auto msg = std::make_shared<sensor_msgs::msg::PointCloud2>();
            msg->header.stamp = stamp;
            msg->height = 1;
            msg->width = bytes / 32;
            msg->point_step = 32;
            msg->row_step = bytes;
            msg->is_dense = false;
            const char *names[] = {"x","y","z","intensity","t","reflectivity","ring","ambient","range"};
            const uint32_t offsets[] = {0,4,8,12,16,20,22,24,28};
            const uint8_t types[] = {7,7,7,7,6,4,2,4,6};
            for (int i=0; i<9; ++i) {
                sensor_msgs::msg::PointField field;
                field.name = names[i];
                field.offset = offsets[i];
                field.datatype = types[i];
                field.count = 1;
                msg->fields.push_back(field);
            }
            msg->data.resize(bytes);
            input.read(reinterpret_cast<char*>(msg->data.data()), bytes);
            mapper.receive_cloud(msg);
            ++scans;
        } else {
            throw std::runtime_error("冻结流类型或长度不合法");
        }
        return true;
    }
};
