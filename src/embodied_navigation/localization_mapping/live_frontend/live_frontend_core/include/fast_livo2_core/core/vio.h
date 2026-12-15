#ifndef VIO_H_
#define VIO_H_

#include "voxel_map.h"
#include "frame.h"
#include <vikit/abstract_camera.h>

// 视觉前端相机配置与显示缓存接口（已彻底移除旧版 feat_map / VisualPoint* / 串联 VIO 状态求解器）。
struct UnifiedVisualFrontConfig {
    int grid_size = 5;
    int grid_n_height = 17;
    int patch_pyramid_level = 4;
    int patch_size = 8;
    int max_iterations = 5;
    double img_point_cov = 100.0;
    double outlier_threshold = 100.0;
    bool normal_en = true;
    bool inverse_composition_en = false;
    bool exposure_estimate_en = true;
    bool raycast_en = false;
    bool colmap_output_en = false;
};

#endif // VIO_H_
