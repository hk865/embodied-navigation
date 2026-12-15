// post-VIO 与普通里程计发布的本地 pub/sub 契约测试：不启动仿真、相机服务或物理传感器。
#include <fast_livo2_core/core/LIVMapper.h>
#include <image_transport/image_transport.hpp>
#include <nlohmann/json.hpp>
#include <rclcpp/rclcpp.hpp>
#include <array>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <thread>
#include <vector>

namespace {
constexpr double kPi = 3.14159265358979323846;
constexpr double kUnavailable = 1e12;

void require(bool value, const char *reason) {
    if (!value)
        throw std::runtime_error(reason);
}

rclcpp::NodeOptions options() {
    rclcpp::NodeOptions value;
    value.parameter_overrides(std::vector<rclcpp::Parameter>{
        {"common.img_en", 0},
        {"common.allow_lio_only", true},
        {"common.lidar_en", 1},
        {"preprocess.lidar_type", 0},
        {"extrin_calib.extrinsic_T", std::vector<double>{0., 0., 0.}},
        {"extrin_calib.extrinsic_R", std::vector<double>{1., 0., 0., 0., 1., 0., 0., 0., 1.}},
        {"publish.odom_frame", "estimated_map"},
        {"publish.child_frame", "measured_imu"},
    });
    return value;
}

M3D rotationZ(double angle) {
    return Eigen::AngleAxisd(angle, V3D::UnitZ()).toRotationMatrix();
}

// 显式构造含旋转-平移交叉项且对角占优的对称正定 6x6 后验块。
Eigen::Matrix<double, 6, 6> knownCovariance() {
    Eigen::Matrix<double, 6, 6> covariance;
    covariance << 0.040, 0.003, -0.002, 0.004, 0.001, 0.0005,
                  0.003, 0.035, 0.002, -0.001, 0.003, 0.0008,
                  -0.002, 0.002, 0.045, 0.002, -0.001, 0.004,
                  0.004, -0.001, 0.002, 0.030, 0.002, 0.001,
                  0.001, 0.003, -0.001, 0.002, 0.032, 0.003,
                  0.0005, 0.0008, 0.004, 0.001, 0.003, 0.038;
    return covariance;
}

StatesGroup makeState(const M3D &rotation, const V3D &position,
                      const Eigen::Matrix<double, 6, 6> &covariance) {
    StatesGroup state;
    state.rot_end = rotation;
    state.pos_end = position;
    state.vel_end = V3D(0.25, -0.10, 0.05);
    state.bias_g = V3D(0.01, -0.02, 0.03);
    state.bias_a = V3D(0.02, 0.01, -0.01);
    state.gravity = V3D(0.0, 0.0, -9.81);
    state.inv_expo_time = 1.5;
    state.cov.setZero();
    state.cov.topLeftCorner<6, 6>() = covariance;
    state.cov.diagonal().tail<13>().setConstant(1e-5);
    return state;
}

// 独立按 ROS 标准顺序计算 [平移; 世界固定轴旋转] 协方差：
// C6 = [C_φφ C_φt; C_tφ C_tt] -> [[C_tt, C_tφ R^T], [R C_φt, R C_φφ R^T]]。
Eigen::Matrix<double, 6, 6> expectedWorldCovariance(const StatesGroup &state) {
    const auto body = state.cov.topLeftCorner<6, 6>();
    const Eigen::Matrix3d R = state.rot_end;
    Eigen::Matrix<double, 6, 6> world = Eigen::Matrix<double, 6, 6>::Zero();
    world.topLeftCorner<3, 3>() = body.bottomRightCorner<3, 3>();
    world.topRightCorner<3, 3>() = body.bottomLeftCorner<3, 3>() * R.transpose();
    world.bottomLeftCorner<3, 3>() = R * body.topRightCorner<3, 3>();
    world.bottomRightCorner<3, 3>() = R * body.topLeftCorner<3, 3>() * R.transpose();
    return world;
}

bool poseCovarianceMatches(const nav_msgs::msg::Odometry &message, const StatesGroup &state) {
    const auto expected = expectedWorldCovariance(state);
    for (int row = 0; row < 6; ++row)
        for (int col = 0; col < 6; ++col) {
            const double actual = message.pose.covariance[row * 6 + col];
            if (!std::isfinite(actual) || std::abs(actual - expected(row, col)) > 1e-12)
                return false;
        }
    return true;
}

bool covarianceUnavailable(const std::array<double, 36> &covariance) {
    for (int row = 0; row < 6; ++row)
        for (int col = 0; col < 6; ++col)
            if (covariance[row * 6 + col] != (row == col ? kUnavailable : 0.0))
                return false;
    return true;
}

bool orientationMatches(const geometry_msgs::msg::Quaternion &actual, const M3D &rotation) {
    const Eigen::Quaterniond expected(rotation);
    return std::abs(actual.w - expected.w()) < 1e-12 &&
           std::abs(actual.x - expected.x()) < 1e-12 &&
           std::abs(actual.y - expected.y()) < 1e-12 &&
           std::abs(actual.z - expected.z()) < 1e-12;
}

// 按位比较，确保含 NaN 的非法输入状态也不会被发布逻辑改写。
bool sameStateBits(const StatesGroup &a, const StatesGroup &b) {
    return std::memcmp(a.rot_end.data(), b.rot_end.data(), 9 * sizeof(double)) == 0 &&
           std::memcmp(a.pos_end.data(), b.pos_end.data(), 3 * sizeof(double)) == 0 &&
           std::memcmp(a.vel_end.data(), b.vel_end.data(), 3 * sizeof(double)) == 0 &&
           std::memcmp(a.bias_g.data(), b.bias_g.data(), 3 * sizeof(double)) == 0 &&
           std::memcmp(a.bias_a.data(), b.bias_a.data(), 3 * sizeof(double)) == 0 &&
           std::memcmp(a.gravity.data(), b.gravity.data(), 3 * sizeof(double)) == 0 &&
           std::memcmp(&a.inv_expo_time, &b.inv_expo_time, sizeof(double)) == 0 &&
           std::memcmp(a.cov.data(), b.cov.data(), 19 * 19 * sizeof(double)) == 0;
}

struct ExpectedPostVio {
    int64_t stamp_ns = 0;
    StatesGroup state{};
    bool visual_update_applied = false;
    bool pose_covariance_available = false;
};
} // namespace

int main(int argc, char **argv) {
    rclcpp::init(argc, argv);
    try {
        auto node = std::make_shared<rclcpp::Node>("post_vio_output_contract", options());
        LIVMapper mapper(node, node->get_name());
        require(!mapper.post_vio_odometry_en, "Final-pose output enabled without opt-in");
        require(mapper.img_en == 0, "Output fixture unexpectedly enabled camera input");
        image_transport::ImageTransport images(node);
        mapper.initializeSubscribersAndPublishers(node, images);
        require(!mapper.pubPostVioOdometry && !mapper.pubPostVioOdometryStatus,
                "Disabled final-pose output created publishers");
        require(!mapper.sub_img,
                "Output fixture unexpectedly enabled image subscription; GPS is rejected at construction");
        require(!node->get_parameter("common.use_gps").as_bool(),
                "Output fixture unexpectedly enabled GPS input");

        // 隔离发布逻辑与估计器：构造保持无相机，测试直接注入终态与 VIO 阶段时间戳。
        mapper.post_vio_odometry_en = true;
        mapper.pubPostVioOdometry = node->create_publisher<nav_msgs::msg::Odometry>(
            "/test_post_vio_pose", rclcpp::QoS(10));
        mapper.pubPostVioOdometryStatus = node->create_publisher<std_msgs::msg::String>(
            "/test_post_vio_status", rclcpp::QoS(10));
        const auto lio_odometry_publisher = node->create_publisher<nav_msgs::msg::Odometry>(
            "/test_lio_odometry", rclcpp::QoS(10));
        std::vector<nav_msgs::msg::Odometry> poses;
        std::vector<nlohmann::json> statuses;
        std::vector<nav_msgs::msg::Odometry> lio_poses;
        auto pose_subscription = node->create_subscription<nav_msgs::msg::Odometry>(
            "/test_post_vio_pose", rclcpp::QoS(10),
            [&](nav_msgs::msg::Odometry::ConstSharedPtr message) { poses.push_back(*message); });
        auto status_subscription = node->create_subscription<std_msgs::msg::String>(
            "/test_post_vio_status", rclcpp::QoS(10),
            [&](std_msgs::msg::String::ConstSharedPtr message) {
                statuses.push_back(nlohmann::json::parse(message->data));
            });
        auto lio_subscription = node->create_subscription<nav_msgs::msg::Odometry>(
            "/test_lio_odometry", rclcpp::QoS(10),
            [&](nav_msgs::msg::Odometry::ConstSharedPtr message) { lio_poses.push_back(*message); });
        const auto wait_for = [&](auto condition, const char *reason) {
            const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(2);
            while (!condition() && std::chrono::steady_clock::now() < deadline) {
                rclcpp::spin_some(node);
                std::this_thread::sleep_for(std::chrono::milliseconds(5));
            }
            require(condition(), reason);
        };
        const auto spin_quietly = [&] {
            for (int i = 0; i < 3; ++i)
                rclcpp::spin_some(node);
        };
        wait_for([&] {
            return mapper.pubPostVioOdometry->get_subscription_count() == 1 &&
                   mapper.pubPostVioOdometryStatus->get_subscription_count() == 1 &&
                   lio_odometry_publisher->get_subscription_count() == 1;
        }, "Output test subscriptions did not match");

        const Eigen::Matrix<double, 6, 6> covariance = knownCovariance();
        const M3D identity = M3D::Identity();
        const M3D quarter_turn = rotationZ(kPi / 2.0);
        const M3D odom_rotation = rotationZ(-0.4);
        mapper.LidarMeasures.lio_vio_flg = VIO;
        MeasureGroup measured{};
        measured.vio_time = 9.54;
        mapper.LidarMeasures.measures.push_back(measured);

        std::vector<ExpectedPostVio> expected;
        const auto publish_post_vio = [&](const StatesGroup &state, int64_t stamp_ns,
                                          bool visual_update_applied,
                                          bool pose_covariance_available) {
            mapper._state = state;
            const StatesGroup before = mapper._state;
            const size_t expected_count = expected.size() + 1;
            mapper.publish_post_vio_odometry(visual_update_applied);
            require(sameStateBits(before, mapper._state), "Publication mutated estimator arithmetic");
            expected.push_back({stamp_ns, mapper._state, visual_update_applied,
                                pose_covariance_available});
            wait_for([&] {
                return poses.size() >= expected_count && statuses.size() >= expected_count;
            }, "Expected final-pose/status messages were not delivered");
        };
        const auto withhold_post_vio = [&](const StatesGroup &state, double vio_time,
                                           bool visual_update_applied, bool lio_stage,
                                           const char *reason) {
            const size_t pose_count = poses.size();
            const size_t status_count = statuses.size();
            const StatesGroup before = state;
            mapper._state = state;
            mapper.LidarMeasures.lio_vio_flg = lio_stage ? LIO : VIO;
            if (!lio_stage)
                mapper.LidarMeasures.measures.back().vio_time = vio_time;
            mapper.publish_post_vio_odometry(visual_update_applied);
            require(sameStateBits(before, mapper._state), "Withheld publication mutated estimator state");
            spin_quietly();
            require(poses.size() == pose_count && statuses.size() == status_count, reason);
        };

        // 1) 单位姿态：世界系转换退化为恒等，验证状态外无额外改写。
        const StatesGroup state_identity = makeState(identity, V3D(1., 2., 3.), covariance);
        mapper.LidarMeasures.measures.back().vio_time = 9.54;
        publish_post_vio(state_identity, 9540000000LL, false, true);

        // 2) 非单位姿态：旋转块与交叉块必须随 R 换到世界系。
        const StatesGroup state_rotated = makeState(quarter_turn, V3D(4., 5., 6.), covariance);
        mapper.LidarMeasures.measures.back().vio_time = 9.64;
        publish_post_vio(state_rotated, 9640000000LL, true, true);

        // 3) 重复、倒序、非有限位置与 LIO 阶段一律不发布，且不得误置已发布戳。
        withhold_post_vio(state_rotated, 9.53, true, false,
                          "Backward image stamp was admitted");
        withhold_post_vio(state_rotated, 9.64, true, false,
                          "Duplicate image stamp was admitted");
        StatesGroup state_nan_position = state_rotated;
        state_nan_position.pos_end.x() = std::numeric_limits<double>::quiet_NaN();
        withhold_post_vio(state_nan_position, 9.74, true, false,
                          "Non-finite pose was admitted");

        // 4) 非正定、非对称与非有限协方差：位姿仍为有效终态，但协方差回退 1e12 且状态标记不可用。
        StatesGroup state_not_pd = makeState(quarter_turn, V3D(7., 8., 9.), covariance);
        state_not_pd.cov(0, 0) = -0.01;
        mapper.LidarMeasures.measures.back().vio_time = 9.74;
        publish_post_vio(state_not_pd, 9740000000LL, true, false);

        StatesGroup state_asymmetric = makeState(quarter_turn, V3D(10., 11., 12.), covariance);
        state_asymmetric.cov(0, 1) += 0.01;
        mapper.LidarMeasures.measures.back().vio_time = 9.84;
        publish_post_vio(state_asymmetric, 9840000000LL, false, false);

        StatesGroup state_nonfinite = makeState(quarter_turn, V3D(13., 14., 15.), covariance);
        state_nonfinite.cov(3, 3) = std::numeric_limits<double>::quiet_NaN();
        mapper.LidarMeasures.measures.back().vio_time = 9.94;
        publish_post_vio(state_nonfinite, 9940000000LL, true, false);

        withhold_post_vio(state_rotated, 10.04, true, true,
                          "LIO-stage sample was published on the post-VIO topic");
        spin_quietly();
        require(poses.size() == expected.size() && statuses.size() == expected.size(),
                "Unexpected extra final-pose/status sample was published");
        for (size_t i = 0; i < expected.size(); ++i) {
            const auto &pose = poses[i];
            const auto &status = statuses[i];
            const auto &item = expected[i];
            require(rclcpp::Time(pose.header.stamp).nanoseconds() == item.stamp_ns,
                    "Final pose did not retain the measured image stamp");
            require(pose.header.frame_id == "estimated_map" &&
                    pose.child_frame_id == "measured_imu",
                    "Configured output frames were not retained");
            require(pose.pose.pose.position.x == item.state.pos_end.x() &&
                    pose.pose.pose.position.y == item.state.pos_end.y() &&
                    pose.pose.pose.position.z == item.state.pos_end.z(),
                    "Output used another stage's state");
            require(orientationMatches(pose.pose.pose.orientation, item.state.rot_end),
                    "State rotation encoding changed");
            if (item.pose_covariance_available)
                require(poseCovarianceMatches(pose, item.state),
                        "Pose covariance did not follow ROS translation-then-world-rotation order");
            else
                require(covarianceUnavailable(pose.pose.covariance),
                        "Invalid posterior covariance did not fall back to 1e12");
            require(covarianceUnavailable(pose.twist.covariance),
                    "Unavailable twist covariance lost its 1e12 placeholder");
            for (size_t axis = 0; axis < 3; ++axis)
                require(pose.twist.twist.linear.x == 0. && pose.twist.twist.linear.y == 0. &&
                        pose.twist.twist.linear.z == 0. && pose.twist.twist.angular.x == 0. &&
                        pose.twist.twist.angular.y == 0. && pose.twist.twist.angular.z == 0.,
                        "Post-VIO twist placeholder changed");
            require(status.at("schema") == "fastlivo_post_vio_pose/v1" &&
                    status.at("image_stamp_ns") == item.stamp_ns &&
                    status.at("pose_source") == "livo_post_vio" &&
                    status.at("state_stage") == "post_vio" &&
                    status.at("visual_update_applied") == item.visual_update_applied &&
                    status.at("pose_covariance_available") == item.pose_covariance_available &&
                    status.at("pose_covariance_convention") == "trans_W_rot_W_left" &&
                    status.at("pose_covariance_frame") == "estimated_map" &&
                    status.at("twist_available") == false &&
                    status.at("unavailable_covariance_diagonal") == kUnavailable,
                    "Post-VIO status contract disagreed with published covariance");
        }

        // 5) 普通里程计同样发布世界系 pose 协方差；twist 虽有测量值但无协方差，标 1e12。
        const auto set_geo_quat = [&](const M3D &rotation) {
            const Eigen::Quaterniond q(rotation);
            mapper.geoQuat.w = q.w();
            mapper.geoQuat.x = q.x();
            mapper.geoQuat.y = q.y();
            mapper.geoQuat.z = q.z();
        };
        const StatesGroup odom_state =
            makeState(odom_rotation, V3D(-1.0, 0.5, 2.5), covariance);
        mapper.LidarMeasures.last_lio_update_time = 12.5;
        mapper._state = odom_state;
        set_geo_quat(odom_rotation);
        mapper.publish_odometry(lio_odometry_publisher);
        require(sameStateBits(odom_state, mapper._state),
                "Odometry publication mutated estimator arithmetic");
        wait_for([&] { return lio_poses.size() >= 1; }, "Expected odometry was not delivered");
        const auto &measured_odom = lio_poses.back();
        require(rclcpp::Time(measured_odom.header.stamp).nanoseconds() == 12500000000LL &&
                measured_odom.header.frame_id == "estimated_map" &&
                measured_odom.child_frame_id == "measured_imu",
                "Odometry header/frame contract changed");
        require(measured_odom.pose.pose.position.x == odom_state.pos_end.x() &&
                measured_odom.pose.pose.position.y == odom_state.pos_end.y() &&
                measured_odom.pose.pose.position.z == odom_state.pos_end.z() &&
                orientationMatches(measured_odom.pose.pose.orientation, odom_rotation),
                "Odometry pose encoding changed");
        require(poseCovarianceMatches(measured_odom, odom_state),
                "Odometry pose covariance did not follow ROS translation-then-world-rotation order");
        require(covarianceUnavailable(measured_odom.twist.covariance),
                "Odometry twist covariance was not marked unavailable");
        const V3D body_velocity = odom_rotation.transpose() * odom_state.vel_end;
        require(std::abs(measured_odom.twist.twist.linear.x - body_velocity.x()) < 1e-12 &&
                std::abs(measured_odom.twist.twist.linear.y - body_velocity.y()) < 1e-12 &&
                std::abs(measured_odom.twist.twist.linear.z - body_velocity.z()) < 1e-12 &&
                std::abs(measured_odom.twist.twist.angular.x + odom_state.bias_g.x()) < 1e-12 &&
                std::abs(measured_odom.twist.twist.angular.y + odom_state.bias_g.y()) < 1e-12 &&
                std::abs(measured_odom.twist.twist.angular.z + odom_state.bias_g.z()) < 1e-12,
                "Odometry twist measurement changed");
        StatesGroup odom_not_pd =
            makeState(odom_rotation, V3D(0.5, 0.25, 1.5), covariance);
        odom_not_pd.cov(1, 1) = -1.0;
        mapper._state = odom_not_pd;
        mapper.publish_odometry(lio_odometry_publisher);
        require(sameStateBits(odom_not_pd, mapper._state),
                "Odometry publication mutated estimator arithmetic");
        wait_for([&] { return lio_poses.size() >= 2; }, "Expected fallback odometry was not delivered");
        require(covarianceUnavailable(lio_poses.back().pose.covariance),
                "Odometry invalid covariance did not fall back to 1e12");

        rclcpp::shutdown();
        std::cout << "PASS opt-in post-VIO/odometry pose covariance ROS block order and world rotation, invalid fallback, twist unavailable, status convention, duplicate/stale/invalid rejection\n";
        return 0;
    } catch (const std::exception &error) {
        std::cerr << error.what() << '\n';
        rclcpp::shutdown();
        return 1;
    }
}
