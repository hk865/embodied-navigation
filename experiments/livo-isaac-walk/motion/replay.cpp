// 只读三路本地传感器流。按扫描结束、惯导采样、图像采样的可用时刻驱动原生回调。
#include "LIVMapper.h"
#include <opencv2/imgcodecs.hpp>
#include <filesystem>
#include <chrono>
#include <iomanip>

namespace {
namespace fs = std::filesystem;
using namespace sensor_msgs::msg;
using Clock = std::chrono::steady_clock;
constexpr int64_t sweep = 100000000;
constexpr int64_t end = INT64_MAX;

struct Table {
    std::ifstream stream;
    std::string row;
    int64_t stamp = 0;
    explicit Table(const fs::path& file) : stream(file) {
        if (!std::getline(stream,row)) throw std::runtime_error("empty csv");
        next();
    }
    void next() {
        if (!std::getline(stream,row)) { stamp = end; return; }
        if (!row.empty() && row.back() == '\r') row.pop_back();
        const auto pos = row.find(',');
        auto ns = std::stoll(row.substr(0,pos));
        if (pos == std::string::npos || ns < stamp) throw std::runtime_error("sensor order");
        stamp = ns;
        row.erase(0,pos+1);
    }
    Imu::SharedPtr imu() const {
        auto p = std::make_shared<Imu>();
        p->header.stamp = rclcpp::Time(stamp);
        auto& w=p->angular_velocity;
        auto& a=p->linear_acceleration;
        if (std::sscanf(row.c_str(),"%lf,%lf,%lf,%lf,%lf,%lf",&w.x,&w.y,&w.z,&a.x,&a.y,&a.z)!=6)
            throw std::runtime_error("imu fields");
        return p;
    }
    Image::SharedPtr image(const fs::path& root) const {
        auto im=cv::imread((root/row).string(),cv::IMREAD_COLOR);
        if (im.empty()) throw std::runtime_error("image missing");
        auto p=std::make_shared<Image>();
        p->header.stamp = rclcpp::Time(stamp);
        p->encoding = "bgr8";
        p->height=im.rows; p->width=im.cols; p->step=im.step;
        p->data.assign(im.datastart,im.dataend);
        return p;
    }
};

struct Scan {
    std::ifstream stream;
    int64_t stamp=0;
    uint64_t points=0;
    explicit Scan(const fs::path& file) : stream(file,std::ios::binary) {
        stream.exceptions(std::ios::badbit | std::ios::failbit);
        next();
    }
    void next() {
        if (stream.peek()==EOF) { stamp=end; return; }
        int64_t start;
        stream.read(reinterpret_cast<char*>(&start),sizeof(start));
        if (start<stamp) throw std::runtime_error("scan overlap");
        stamp=start+sweep;
    }
    PointCloud2::SharedPtr cloud() {
        uint32_t n;
        stream.read(reinterpret_cast<char*>(&n),sizeof(n));
        if (n>32768 || n==0) throw std::runtime_error("OS1 packet size");
        std::vector<uint8_t> raw(n*18);
        stream.read(reinterpret_cast<char*>(raw.data()),raw.size());
        auto p=std::make_shared<PointCloud2>();
        p->header.stamp=rclcpp::Time(stamp-sweep);
        p->height=1; p->width=n; p->is_dense=true;
        p->point_step=24; p->row_step=24*n;
        p->data.resize(p->row_step,0);
        for (const std::string name: {"x","y","z","intensity","t","ring"}) {
            PointField f;
            f.name=name; f.count=1; f.offset=4*p->fields.size();
            f.datatype=name=="ring" ? PointField::UINT8 : name=="t" ? PointField::UINT32 : PointField::FLOAT32;
            p->fields.push_back(f);
        }
        // 适配器要求强度通道，但原数据无此项，统一为零。保留测量顺序和束时。
        for (uint32_t i=0;i<n;++i) {
            const auto* src=raw.data()+i*18;
            auto* dst=p->data.data()+i*24;
            uint32_t ns;
            std::memcpy(&ns,src+12,4);
            if (ns>=sweep || src[16]>=32 || src[17]!=0) throw std::runtime_error("invalid channel or time");
            std::memcpy(dst,src,12);
            std::memcpy(dst+16,src+12,5);
        }
        points+=n;
        return p;
    }
};

void replay(LIVMapper& mapper,const fs::path& root) {
    if (mapper.pipeline_mode!="serial") throw std::runtime_error("serial ingress required");
    Table imu_data(root/"imu.csv"), rgb(root/"images.csv");
    Scan scans(root/"cloud.bin");
    std::ofstream times("processing.csv");
    times.exceptions(std::ios::badbit | std::ios::failbit);
    times<<"stage,time,cost_ms\n"<<std::setprecision(17);
    size_t imu=0,cloud=0,image=0;
    int64_t first=std::min({imu_data.stamp,scans.stamp,rgb.stamp}),last=0;
    auto begin=Clock::now();
    mapper.start_ingress();
    for (;;) {
        const auto stamp=std::min({imu_data.stamp,scans.stamp,rgb.stamp});
        if (stamp==end) break;
        last=stamp;
        if (imu_data.stamp==stamp) {
            mapper.receive_imu(imu_data.imu()); imu_data.next(); ++imu;
        } else if (scans.stamp==stamp) {
            mapper.receive_cloud(scans.cloud()); scans.next(); ++cloud;
        } else {
            mapper.receive_image(rgb.image(root)); rgb.next(); ++image;
        }
        // 复用原实验逐包同步、处理及计时代码，不触发地图转储。
#include "replay_step.inc"
    }
#include "replay_end.inc"
    std::ofstream("points.txt")<<scans.points<<'\n';
}
}

int main(int argc,char** argv) {
    rclcpp::init(argc,argv);
    try {
        auto node=std::make_shared<rclcpp::Node>("laserMapping");
        image_transport::ImageTransport transport(node);
        LIVMapper mapper(node,node->get_name());
        mapper.initializeSubscribersAndPublishers(node,transport);
        replay(mapper,node->declare_parameter<std::string>("experiment.sensors",""));
    } catch (const std::exception& e) {
        std::cerr<<"replay failure: "<<e.what()<<'\n';
        rclcpp::shutdown();
        return 2;
    }
    rclcpp::shutdown();
}
