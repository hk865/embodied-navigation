// 无头离线 ORB-SLAM3 基准评测 Runner（同时支持 Mono-Inertial 与 RGBD-Inertial，输出标准 TUM 轨迹）

#include <algorithm>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <vector>

#include <opencv2/core/core.hpp>
#include <opencv2/imgcodecs.hpp>

#include "System.h"

namespace {

struct ImuRow {
  double t;
  cv::Point3f acc;
  cv::Point3f gyro;
};

bool LoadCamCsv(const std::string& csv_path,
                const std::string& img_dir,
                std::vector<std::string>& out_paths,
                std::vector<double>& out_stamps_s) {
  std::ifstream ifs(csv_path);
  if (!ifs.is_open()) return false;
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#') continue;
    auto comma = line.find(',');
    if (comma == std::string::npos) continue;
    double ts_ns = std::stod(line.substr(0, comma));
    std::string fname = line.substr(comma + 1);
    while (!fname.empty() && (fname.back() == '\r' || fname.back() == ' ')) {
      fname.pop_back();
    }
    out_stamps_s.push_back(ts_ns * 1e-9);
    out_paths.push_back(img_dir + "/" + fname);
  }
  return !out_stamps_s.empty();
}

bool LoadImuCsv(const std::string& csv_path, std::vector<ImuRow>& out_imu) {
  std::ifstream ifs(csv_path);
  if (!ifs.is_open()) return false;
  std::string line;
  while (std::getline(ifs, line)) {
    if (line.empty() || line[0] == '#') continue;
    std::stringstream ss(line);
    std::string cell;
    double vals[7];
    int idx = 0;
    while (std::getline(ss, cell, ',') && idx < 7) {
      vals[idx++] = std::stod(cell);
    }
    if (idx < 7) continue;
    ImuRow row;
    row.t = vals[0] * 1e-9;
    row.gyro = cv::Point3f(static_cast<float>(vals[1]), static_cast<float>(vals[2]), static_cast<float>(vals[3]));
    row.acc = cv::Point3f(static_cast<float>(vals[4]), static_cast<float>(vals[5]), static_cast<float>(vals[6]));
    out_imu.push_back(row);
  }
  return !out_imu.empty();
}

}  // namespace

int main(int argc, char** argv) {
  if (argc < 7) {
    std::cerr << "Usage: " << argv[0]
              << " <mono_imu|rgbd_imu> <voc_path> <settings_yaml> <dataset_dir> <out_tum> [out_kf_tum]\n";
    return 1;
  }
  const std::string mode = argv[1];
  const std::string voc_path = argv[2];
  const std::string yaml_path = argv[3];
  const std::string ds_dir = argv[4];
  const std::string out_tum = argv[5];
  const std::string out_kf_tum = argc >= 7 ? argv[6] : (out_tum + ".kf.tum");

  std::vector<std::string> rgb_paths, depth_paths;
  std::vector<double> rgb_ts, depth_ts;
  std::vector<ImuRow> imu_rows;

  if (!LoadCamCsv(ds_dir + "/cam0/data.csv", ds_dir + "/cam0/data", rgb_paths, rgb_ts)) {
    std::cerr << "Failed to load cam0/data.csv from " << ds_dir << "\n";
    return 2;
  }
  if (!LoadImuCsv(ds_dir + "/imu0/data.csv", imu_rows)) {
    std::cerr << "Failed to load imu0/data.csv from " << ds_dir << "\n";
    return 2;
  }
  const bool use_rgbd = (mode == "rgbd_imu");
  if (use_rgbd) {
    if (!LoadCamCsv(ds_dir + "/depth0/data.csv", ds_dir + "/depth0/data", depth_paths, depth_ts)) {
      std::cerr << "Failed to load depth0/data.csv from " << ds_dir << "\n";
      return 2;
    }
  }

  const auto sensor_type = use_rgbd ? ORB_SLAM3::System::IMU_RGBD : ORB_SLAM3::System::IMU_MONOCULAR;
  ORB_SLAM3::System SLAM(voc_path, yaml_path, sensor_type, false);

  size_t imu_idx = 0;
  // 跳过首帧图像之前的较早 IMU，仅保留与首帧邻近及之后段
  while (imu_idx < imu_rows.size() && imu_rows[imu_idx].t < rgb_ts.front() - 0.1) {
    ++imu_idx;
  }

  size_t d_idx = 0;
  for (size_t i = 0; i < rgb_paths.size(); ++i) {
    const double t_frame = rgb_ts[i];
    cv::Mat im_rgb = cv::imread(rgb_paths[i], cv::IMREAD_UNCHANGED);
    if (im_rgb.empty()) continue;

    std::vector<ORB_SLAM3::IMU::Point> v_imu;
    if (i > 0) {
      while (imu_idx < imu_rows.size() && imu_rows[imu_idx].t <= t_frame) {
        const auto& r = imu_rows[imu_idx++];
        v_imu.emplace_back(r.acc.x, r.acc.y, r.acc.z, r.gyro.x, r.gyro.y, r.gyro.z, r.t);
      }
    } else {
      // 首帧确保携带至少几条初始 IMU 供重力对齐初始化
      while (imu_idx < imu_rows.size() && imu_rows[imu_idx].t <= t_frame) {
        const auto& r = imu_rows[imu_idx++];
        v_imu.emplace_back(r.acc.x, r.acc.y, r.acc.z, r.gyro.x, r.gyro.y, r.gyro.z, r.t);
      }
    }

    if (use_rgbd) {
      while (d_idx + 1 < depth_ts.size() &&
             std::abs(depth_ts[d_idx + 1] - t_frame) < std::abs(depth_ts[d_idx] - t_frame)) {
        ++d_idx;
      }
      if (std::abs(depth_ts[d_idx] - t_frame) > 0.04) continue;
      cv::Mat im_depth = cv::imread(depth_paths[d_idx], cv::IMREAD_UNCHANGED);
      if (im_depth.empty()) continue;
      SLAM.TrackRGBD(im_rgb, im_depth, t_frame, v_imu);
    } else {
      SLAM.TrackMonocular(im_rgb, t_frame, v_imu);
    }
  }

  SLAM.Shutdown();
  SLAM.SaveTrajectoryTUM(out_tum);
  SLAM.SaveKeyFrameTrajectoryTUM(out_kf_tum);
  std::cout << "[orbslam3_bench_runner] saved trajectory to " << out_tum << "\n";
  return 0;
}
