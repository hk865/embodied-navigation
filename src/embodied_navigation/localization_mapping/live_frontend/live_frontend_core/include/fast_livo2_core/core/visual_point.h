/*
This file is part of FAST-LIVO2: Fast, Direct LiDAR-Inertial-Visual Odometry.

Developer: Chunran Zheng <zhengcr@connect.hku.hk>

For commercial use, please contact me at <zhengcr@connect.hku.hk> or
Prof. Fu Zhang at <fuzhang@hku.hk>.

This file is subject to the terms and conditions outlined in the 'LICENSE' file,
which is included as part of this source code package.
*/

#ifndef LIVO_POINT_H_
#define LIVO_POINT_H_

#include <boost/noncopyable.hpp>
#include <cstdint>
#include "common_lib.h"
#include "frame.h"

class Feature;

/// A visual map point on the surface of the scene.
///
/// A new point has no observations and no selected reference patch. VIO adds
/// owned Feature* observations to obs_, selects a reference alias from that list,
/// and initializes/refines the normal from LiDAR plane support. Reference
/// selection can change with photometric/view scores; it is not fixed to the
/// oldest observation. obs_ owns its Feature* entries; ref_patch only borrows one.
class VisualPoint : boost::noncopyable {
  public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    Vector3d pos_;                //!< 3d pos of the point in the world coordinate frame.
    Vector3d normal_;             //!< Surface normal at point.
    Matrix3d normal_information_; //!< Inverse covariance matrix of normal estimation.
    Vector3d previous_normal_;    //!< Last updated normal vector.
    list<Feature *> obs_;         //!< Reference patches which observe the point.
    Eigen::Matrix3d covariance_;  //!< Covariance of the point.
    bool is_converged_;           //!< True if the point is converged.
    bool is_normal_initialized_;  //!< True if the normal is initialized.
    bool has_ref_patch_;          //!< True if the point has a reference patch.
    Feature *ref_patch = nullptr; // 引用由观测列表持有。
    // 持久的 SurfaceId：首次登记后跨帧保持不变，用于按表面检索与退役视觉点。
    uint64_t surface_id_ = 0;

    VisualPoint(const Vector3d &pos);
    ~VisualPoint();
    void findMinScoreFeature(const Vector3d &framepos, Feature *&ftr) const;
    void deleteNonRefPatchFeatures();
    void deleteFeatureRef(Feature *ftr);
    void addFrameRef(Feature *ftr);
    bool getCloseViewObs(const Vector3d &pos, Feature *&obs, const Vector2d &cur_px) const;
};

#endif // LIVO_POINT_H_
