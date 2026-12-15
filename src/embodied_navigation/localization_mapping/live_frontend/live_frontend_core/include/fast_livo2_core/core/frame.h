#ifndef LIVO_FRAME_H_
#define LIVO_FRAME_H_

#include <boost/noncopyable.hpp>
#include <opencv2/core/mat.hpp>
#include <vikit/abstract_camera.h>
#include <sophus/se3.hpp>
#include <memory>
#include <vector>

typedef std::vector<cv::Mat> ImgPyr;

// 轻量相机帧视图：仅保存当前灰度图、相机模型及投影辅助，不再持有旧版 Feature* 链表。
class Frame : boost::noncopyable {
  public:
    EIGEN_MAKE_ALIGNED_OPERATOR_NEW

    static int frame_counter_;
    int id_;
    vk::AbstractCamera *cam_;
    Sophus::SE3<double> T_f_w_;
    Sophus::SE3<double> T_f_w_prior_;
    cv::Mat img_;

    Frame(vk::AbstractCamera *cam, const cv::Mat &img);
    ~Frame() = default;

    void initFrame(const cv::Mat &img);

    inline Eigen::Vector2d w2c(const Eigen::Vector3d &xyz_w) const {
        return cam_->world2cam(T_f_w_ * xyz_w);
    }

    inline Eigen::Vector2d w2c_prior(const Eigen::Vector3d &xyz_w) const {
        return cam_->world2cam(T_f_w_prior_ * xyz_w);
    }

    inline Eigen::Vector3d c2f(const Eigen::Vector2d &px) const {
        return cam_->cam2world(px[0], px[1]);
    }

    inline Eigen::Vector3d c2f(const double x, const double y) const {
        return cam_->cam2world(x, y);
    }

    inline Eigen::Vector3d w2f(const Eigen::Vector3d &xyz_w) const { return T_f_w_ * xyz_w; }

    inline Eigen::Vector3d f2w(const Eigen::Vector3d &f) const { return T_f_w_.inverse() * f; }

    inline Eigen::Vector2d f2c(const Eigen::Vector3d &f) const { return cam_->world2cam(f); }

    inline Eigen::Vector3d pos() const { return T_f_w_.inverse().translation(); }
};

typedef std::unique_ptr<Frame> FramePtr;

namespace frame_utils {

// 构建半采样图像金字塔（每级由 2x2 盒式下采样生成）。
void createImgPyramid(const cv::Mat &img_level_0, int n_levels, ImgPyr &pyr);

} // namespace frame_utils

#endif // LIVO_FRAME_H_
