#pragma once

#include "vio.h"
#include <iostream>
#include <stdexcept>

inline void verify(bool ok, const char *why) {
    if (!ok)
        throw std::runtime_error(why);
}

// 构造可精确配准的带纹理平面。光度和几何以同一成像模型生成。
struct Scene {
    vk::PinholeCamera camera{640, 480, 1., 500., 500., 320., 240.};
    StatesGroup prior, state;
    VIOManager manager;
    std::vector<pointWithVar> scan;
    std::unordered_map<VOXEL_LOCATION, VoxelOctoTree *> planes;
    cv::Mat reference = cv::Mat(480, 640, CV_8UC1);
    cv::Mat image = cv::Mat(480, 640, CV_8UC1);

    Scene() {
        auto &m = manager;
        m.cam = &camera;
        m.state = &state;
        m.state_propagat = &prior;
        m.normal_en = true;
        m.exposure_estimate_en = true;
        m.inverse_composition_en = false;
        m.raycast_en = false;
        m.plot_flag = false;
        m.img_point_cov = 100;
        m.grid_size = 5;
        m.grid_n_height = 17;
        m.patch_size = 8;
        m.patch_pyrimid_level = 4;
        m.outlier_threshold = 100;
        m.max_iterations = 5;
        m.setImuToLidarExtrinsic(V3D::Zero(), M3D::Identity());
        std::vector<double> rotation{1,0,0,0,1,0,0,0,1}, origin{0,0,0};
        m.setLidarToCameraExtrinsic(rotation, origin);
        m.initializeVIO();

        for (int j = 0; j < 8; ++j) {
            for (int i = 0; i < 10; ++i) {
                pointWithVar point;
                point.point_w = V3D((90+50*i-320)*.008, (95+40*j-240)*.008, 4.);
                point.normal = V3D::UnitZ();
                scan.push_back(point);
            }
        }
        for (int v = 0; v < image.rows; ++v) {
            for (int u = 0; u < image.cols; ++u) {
                auto intensity = [v](double x) {
                    return 120. + 35. * std::sin(0.135*x) + 24.*std::sin(0.153*v)
                        + 20.*std::sin(0.082*v + 0.067*x);
                };
                reference.at<unsigned char>(v,u) = static_cast<unsigned char>(intensity(u));
                image.at<unsigned char>(v,u) = static_cast<unsigned char>(intensity(u-0.65));
            }
        }
    }

    void seed() {
        manager.processFrame(reference, scan, planes, 0.);
        verify(!manager.feat_map.empty(), "empty visual map after seed");
    }

    void advance() {
        manager.processFrame(image, scan, planes, 0.1);
    }

    void prepare() {
        seed();
        auto &m = manager;
        m.new_frame_.reset(new Frame(&camera, image));
        m.updateFrameState(state);
        m.resetGrid();
        m.retrieveFromVisualSparseMap(image, scan, planes);
        verify(m.total_points == static_cast<int>(scan.size()), "unstable synthetic candidates");
    }
};
