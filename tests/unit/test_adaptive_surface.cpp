#include "embodied_navigation/unified_map_core/visibility_commit.hpp"

#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <stdexcept>
#include <utility>

using namespace embodied_navigation::unified_map;

namespace {

using Vec = Eigen::Vector3d;
constexpr int64_t dt_ns = 100'000'000;
const std::array<Vec, 2> centers{Vec(.125, .125, 2.12), Vec(.375, .125, 2.38)};

void check(bool ok, const char *reason) {
    if (!ok) throw std::runtime_error(reason);
}

// 两块板在同一半米格内。从原点看，左右投影不相交，中心分别落在不同的四分之一米格中。
PendingScan panels(int frame, int absent = -1, bool clear = false) {
    PendingScan scan;
    scan.scan.stamp_ns = (frame + 1) * dt_ns;
    for (int side = 0; side < 2; ++side) {
        if (side == absent) continue;
        for (int y = -4; y <= 4; ++y) {
            for (int x = -4; x <= 4; ++x) {
                scan.scan.points_W.emplace_back(centers[side] + Vec(.02 * x, .025 * y, 0.));
            }
        }
    }
    if (clear) {
        // 只在移走的板中央获得真实远回波。两块板的无限平面均在回波前方。
        const Vec p = centers[absent];
        auto &ray = scan.cleared.emplace_back();
        ray.scan_id = frame + 1;
        ray.stamp_ns = scan.scan.stamp_ns;
        ray.voxel_center_W = ((p.array() / .25).floor() + .5) * .25;
        ray.ray_hit_W = 2. * p;
        scan.scan.points_W.push_back(ray.ray_hit_W);
    }
    auto &points = scan.scan.points_W;
    if (frame % 2) std::reverse(points.begin(), points.end());
    scan.rejected.assign(points.size(), 0);

    VisualPatchEvidence image;
    image.stamp_ns = scan.scan.stamp_ns;
    image.fx = image.fy = 160.;
    image.cx = 64.;
    image.cy = 48.;
    image.image.width = 128;
    image.image.height = 96;
    for (int y = 0; y < image.image.height; ++y) {
        for (int x = 0; x < image.image.width; ++x) {
            const double value = 120. + 42. * std::sin(.51 * x) + 29. * std::cos(.73 * y);
            image.image.intensities.push_back(static_cast<float>(value));
        }
    }
    check(scan.attach_camera(std::move(image)), "同戳相机配对失败");
    return scan;
}

using Pair = std::array<FusedSurfaceEstimate, 2>;

Pair read_pair(const UnifiedReversibleMap &map) {
    auto faces = map.query_tracking_surfaces(map.current_metadata());
    check(faces.size() == 2, "同格两板未分离或产生多余面");
    if (faces[0].center_W.x() > faces[1].center_W.x()) std::swap(faces[0], faces[1]);
    check(faces[0].surface_id != faces[1].surface_id && faces[0].voxel_key == faces[1].voxel_key,
          "同一体素的两个面必须有不同身份");
    for (int i = 0; i < 2; ++i) {
        check(faces[i].state == LifecycleState::Verified && !faces[i].needs_split,
              "独立的平面没有通过验证");
        check((faces[i].center_W - centers[i]).norm() < 1e-7 && std::abs(faces[i].normal_W.z()) > .999,
              "平面混入另一块板的几何");
    }
    return {faces[0], faces[1]};
}

void identity_revision(UnifiedReversibleMap &map, const Pair &before) {
    const auto meta = map.current_metadata();
    BackendDeltaProposal delta;
    delta.base_snapshot_id = meta.snapshot_id;
    delta.base_observation_watermark = meta.observation_watermark;
    delta.reset_generation = meta.reset_generation;
    delta.calibration_revision = meta.calibration_revision;
    delta.correction_reference_keyframe_id = meta.correction_reference_keyframe_id;
    delta.updated_keyframe_poses[meta.correction_reference_keyframe_id] = Eigen::Isometry3d::Identity();
    check(map.commit_backend_delta(delta).committed, "恒等修订失败");
    const auto after = read_pair(map);
    for (int i = 0; i < 2; ++i) {
        check(after[i].surface_id == before[i].surface_id &&
              after[i].texture_views == before[i].texture_views &&
              std::abs(after[i].occupancy_log_odds - before[i].occupancy_log_odds) < 1e-8,
              "修订重放后身份、纹理或占据证据串面");
    }
}

void scenario(int target, bool raw) {
    UnifiedMapConfig config;
    config.store_raw_points = raw;
    UnifiedReversibleMap map(config);
    VisibilityCommitQueue queue;
    const int other = 1 - target;

    // 前三次关键帧间隔五帧，点序反转。首个被分配的编号不预设属于哪一侧。
    for (int j = 0; j <= 16; ++j) queue.push(panels(j), map);
    const auto first = read_pair(map);
    for (const auto &face : first) {
        check(face.texture_views == 3 && std::abs(face.occupancy_log_odds - 3 * config.log_odds_hit) < 1e-8,
              "几何、纹理与命中票没有按面独立累计");
    }

    // 第四次只见其中一面，缺测不能当成穿空，也不能把剩下的板改绑到另一面。
    for (int j = 17; j <= 21; ++j) queue.push(panels(j, target), map);
    const auto single = read_pair(map);
    const auto keyframe = map.current_metadata().correction_reference_keyframe_id;
    check(!map.get_raw_cluster(first[target].surface_id, keyframe) &&
          map.get_raw_cluster(first[other].surface_id, keyframe) &&
          single[target].texture_views == 3 && single[other].texture_views == 4,
          "单面暂时不可见时发生混面或纹理串写");
    identity_revision(map, single);

    for (int j = 22; j <= 28; ++j) {
        const auto out = queue.push(panels(j), map);
        check(j < 28 ? !out : out && out->keyframe, "修订后未重新收满七帧");
    }
    const auto both = read_pair(map);
    for (int i = 0; i < 2; ++i) {
        check(both[i].surface_id == first[i].surface_id && both[i].texture_views >= 4,
              "双面恢复后未沿用原身份或图块");
    }

    // 两次独立的穿空票分别在延迟三帧后生效，未命中的另一面保持原有支持。
    for (int j = 29; j <= 33; ++j) {
        queue.push(panels(j, target, j <= 30), map);
        const auto removed = map.get_surface(first[target].surface_id);
        const auto retained = map.get_surface(first[other].surface_id);
        const auto expected = j < 32 ? LifecycleState::Verified :
                              j == 32 ? LifecycleState::Disputed : LifecycleState::Archived;
        check(removed && removed->state == expected, "穿空没有按中心帧顺序作用于目标面");
        check(retained && retained->state == LifecycleState::Verified &&
              retained->occupancy_log_odds >= both[other].occupancy_log_odds - 1e-8,
              "一条穿空射线误删或削弱了邻面");
    }
    const auto episodes = map.get_presence_episodes(first[target].surface_id);
    check(episodes.size() == 1 && !episodes[0].is_open &&
          episodes[0].t_first_confirmed_cleared_ns == 31 * dt_ns, "归档未记录第二次穿空的采集时刻");

    map.trigger_reset();
    for (int j = 34; j <= 39; ++j) {
        check(!queue.push(panels(j, other), map) && !map.get_surface(first[0].surface_id) &&
              !map.get_surface(first[1].surface_id), "重置后仍引用上一代的窗口或面");
    }
    queue.push(panels(40, other), map);
    const auto fresh = map.get_surface(UnifiedReversibleMap::pack_grid_surface_id(centers[target]));
    check(fresh && fresh->state == LifecycleState::Candidate && fresh->texture_views == 1 &&
          (fresh->center_W - centers[target]).norm() < 1e-7 &&
          std::abs(fresh->occupancy_log_odds - config.log_odds_hit) < 1e-8,
          "重置后单面未恢复原始格号或沿用了旧证据");
}

void sequential_panels(bool raw) {
    UnifiedMapConfig config;
    config.store_raw_points = raw;
    UnifiedReversibleMap map(config);
    VisibilityCommitQueue queue;
    // 三次关键帧只见左近板，之后三次只见右远板。没有任何一帧可用同帧分面恢复身份。
    for (int j = 0; j <= 16; ++j) queue.push(panels(j, 1), map);
    const auto old = map.get_surface(UnifiedReversibleMap::pack_grid_surface_id(centers[0]));
    check(old && old->state == LifecycleState::Verified, "先出现的近板没有独立建立");
    for (int j = 17; j <= 31; ++j) queue.push(panels(j, 0), map);
    const auto both = read_pair(map);
    check(both[0].surface_id == old->surface_id && both[0].texture_views == 3 &&
          both[1].texture_views == 3, "先后出现的两块板共用了身份或纹理");
    for (const auto &face : both) {
        check(std::abs(face.occupancy_log_odds - 3 * config.log_odds_hit) < 1e-8,
              "先后出现的两块板没有各自累计三次命中");
    }
}

void empty_neighbor_ray(bool raw) {
    UnifiedMapConfig config;
    config.store_raw_points = raw;
    UnifiedReversibleMap map(config);
    VisibilityCommitQueue queue;
    // 只有左近板存在。右半格的光束穿过左板平面的延长线，两个穿空中心帧均非几何关键帧。
    for (int j = 0; j <= 21; ++j) queue.push(panels(j, 1, j == 19 || j == 20), map);
    const auto id = UnifiedReversibleMap::pack_grid_surface_id(centers[0]);
    const auto before = map.get_surface(id);
    check(before && before->state == LifecycleState::Verified, "穿空前缺少已验证的单面");
    for (int j : {22, 23}) {
        const auto out = queue.push(panels(j, 1), map);
        const auto after = map.get_surface(id);
        check(out && !out->keyframe && out->stamp_ns == (j - 2) * dt_ns, "穿空中心帧错位");
        check(after && after->state == LifecycleState::Verified &&
              std::abs(after->occupancy_log_odds - before->occupancy_log_odds) < 1e-8,
              "空半格的射线误删或削弱了唯一的邻面");
    }
}

} // 匿名命名空间

int main() {
    for (bool raw : {false, true}) {
        scenario(0, raw);
        scenario(1, raw);
        sequential_panels(raw);
        empty_neighbor_ray(raw);
    }
    std::cout << "体素内双面身份、纹理、穿空、修订与复位检查通过\n";
}
