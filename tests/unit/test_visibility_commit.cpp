// 在仓库根目录以 Bash 复现，RUN_DIR 为已核对挂载的独立数据卷运行目录。
// core=src/embodied_navigation/localization_mapping/unified_map_core
// TMPDIR="$RUN_DIR" g++ -pipe -std=c++17 -O2 -DNDEBUG -I/usr/include/eigen3 -I"$core/include" tests/unit/test_visibility_commit.cpp "$core"/src/{reversible_voxel_map,temporal_visibility,temporal_texture,visibility_commit,adaptive_surface}.cpp -o "$RUN_DIR/check_commit"
// "$RUN_DIR/check_commit"

#include "embodied_navigation/unified_map_core/visibility_commit.hpp"

#include <algorithm>
#include <cmath>
#include <iostream>
#include <stdexcept>

using namespace embodied_navigation::unified_map;

namespace {

constexpr int64_t dt_ns = 100'000'000;
const Eigen::Vector3d anchor(0.25, 0.25, 2.25);
const uint64_t sid = UnifiedReversibleMap::pack_grid_surface_id(anchor);

void require(bool condition, const char *why) {
    if (!condition) throw std::runtime_error(why);
}

// 25 个采样点全部位于同一表面，深度变化时保持各射线方向不变。
PendingScan panel(int index, double z = 2.25) {
    PendingScan frame;
    frame.scan.stamp_ns = (index + 1) * dt_ns;
    for (int j = -2; j <= 2; ++j) {
        for (int i = -2; i <= 2; ++i) {
            const Eigen::Vector3d p = anchor + Eigen::Vector3d(0.08 * i, 0.08 * j, 0.);
            frame.scan.points_W.emplace_back(p * (z / anchor.z()));
        }
    }
    frame.rejected.assign(frame.scan.points_W.size(), 0);
    return frame;
}

VisualPatchEvidence image(int64_t stamp_ns) {
    VisualPatchEvidence camera;
    camera.stamp_ns = stamp_ns;
    camera.fx = camera.fy = 100.;
    camera.cx = 40.;
    camera.cy = 32.;
    camera.image.width = 80;
    camera.image.height = 64;
    for (int y = 0; y < camera.image.height; ++y) {
        for (int x = 0; x < camera.image.width; ++x) {
            camera.image.intensities.push_back(float(128. + 45. * std::cos(x * 0.62 + y * 0.78)));
        }
    }
    return camera;
}

void attach(PendingScan &frame) {
    require(!frame.attach_camera(image(frame.scan.stamp_ns + 1)), "不得串用不同时戳图像");
    require(!frame.camera, "配对失败不能挂入纹理");
    require(frame.attach_camera(image(frame.scan.stamp_ns)), "同帧图像配对失败");
}

void static_startup() {
    UnifiedMapConfig config;
    config.store_raw_points = false;
    UnifiedReversibleMap map(config);
    VisibilityCommitQueue queue;
    int commits = 0;
    for (int j = 0; j < 27; ++j) {
        auto frame = panel(j);
        attach(frame);
        const auto out = queue.push(std::move(frame), map);
        if (j < 6) {
            require(!out && !map.get_surface(sid), "窗口未满时提前写入表面");
            continue;
        }
        require(out && out->stamp_ns == (j - 2) * dt_ns, "没有交付延迟三帧的观测");
        require(out->confirmed_W.size() == 25 && out->dynamic_W.empty() && !out->unknown,
                "稳定观测未完整保留");
        require(out->keyframe == ((j - 6) % 5 == 0), "静止起步时关键帧间隔有误");
        if (out->keyframe) {
            ++commits;
            require(out->patch_trials == 1 && out->patches == 1, "同面纹理核验失败");
        }
        const auto surface = map.get_surface(sid);
        require(surface && surface->texture_views == size_t(std::min(commits, 4)),
                "同面纹理未写入或超出在线留存上限");
        const auto expected = commits == 1 ? LifecycleState::Candidate :
                              commits == 2 ? LifecycleState::Active : LifecycleState::Verified;
        require(surface->state == expected, "静止建图未按独立关键帧晋升");
        if (commits == 1) {
            require(std::abs(surface->occupancy_log_odds - config.log_odds_hit) < 1e-8,
                    "相同关键帧的纹理或射线重复增加了占据权重");
        }
    }
    require(commits == 5, "关键帧累计数量错误");
    const auto tracking = map.query_tracking_surfaces(map.current_metadata());
    require(tracking.size() == 1 && tracking[0].surface_id == sid && tracking[0].texture_views == 4,
            "跟踪视图与同面纹理存储不一致");

    // 前景移去，两个独立时间戳的穿空观测应在各自的中心帧交付时撤销旧表面。
    for (int j = 27; j <= 38; ++j) {
        auto frame = panel(j, j < 32 ? 4.5 : 2.25);
        if (j == 27 || j == 28) {
            auto &ray = frame.cleared.emplace_back();
            ray.scan_id = j;
            ray.stamp_ns = frame.scan.stamp_ns;
            ray.voxel_center_W = anchor;
            ray.ray_hit_W = anchor * 2.;
        }
        queue.push(std::move(frame), map);
        const auto surface = map.get_surface(sid);
        require(surface.has_value(), "局部归档不应丢失历史存在区间");
        if (j < 30) require(surface->state == LifecycleState::Verified, "负证据过早生效");
        if (j == 30) require(surface->state == LifecycleState::Disputed, "首次穿空未令表面存疑");
        if (j == 31) require(surface->state == LifecycleState::Archived, "再次穿空未归档表面");
        if (j == 38) {
            require(surface->state == LifecycleState::Candidate && surface->texture_views == 0,
                    "重占据时继承了旧物体的纹理或静态资格");
        }
    }
    const auto episodes = map.get_presence_episodes(sid);
    require(episodes.size() == 2 && episodes[0].t_first_confirmed_cleared_ns == 29 * dt_ns &&
                episodes[1].is_open, "历史事件必须使用采集时间而非交付时间");
}

void occlusion_and_rejection() {
    // 远墙前三帧可见，后三帧被近景遮挡。即便各图都一样，遮挡也不能作为纹理支持。
    UnifiedReversibleMap map;
    VisibilityCommitQueue queue;
    std::optional<CommittedScan> result;
    for (int j = 0; j < 7; ++j) {
        auto frame = panel(j, j > 3 ? 1.4 : 2.25);
        attach(frame);
        result = queue.push(std::move(frame), map);
    }
    const auto wall = map.get_surface(sid);
    require(result && result->keyframe && result->confirmed_W.size() == 25 && wall,
            "一侧的遮挡不应反证历史墙面");
    require(!result->patches && !wall->texture_views, "遮挡视图给墙面引入了伪纹理");

    for (bool reject : {false, true}) {
        UnifiedReversibleMap other;
        VisibilityCommitQueue clean;
        for (int j = 0; j < 7; ++j) {
            // 分别测量靠墙瞬态前景、首轮已明确剔除的静止点。
            auto frame = panel(j, !reject && j != 3 ? 2.55 : 2.25);
            if (reject && j == 3) frame.rejected.assign(25, 1);
            attach(frame);
            result = clean.push(std::move(frame), other);
        }
        require(result && result->dynamic_W.size() == 25 && result->confirmed_W.empty() &&
                    !result->keyframe && !other.get_surface(sid),
                "动态点或已拒绝点被重新写入地图");
    }
}

void reset_and_calibration() {
    UnifiedReversibleMap map;
    VisibilityCommitQueue queue;
    for (int j = 0; j < 6; ++j) queue.push(panel(j), map);
    map.trigger_reset();
    for (int j = 6; j < 12; ++j) {
        require(!queue.push(panel(j), map) && !map.get_surface(sid), "重置后混入上代观测");
    }
    const auto recovered = queue.push(panel(12), map);
    require(recovered && recovered->stamp_ns == 10 * dt_ns && recovered->keyframe,
            "重置后没有以新窗口恢复");
    const auto before = map.current_metadata();
    for (int j = 13; j < 20; ++j) {
        auto stale = panel(j);
        ++stale.calibration_revision;
        require(!queue.push(std::move(stale), map), "过时外参仍产生有效交付");
    }
    require(map.current_metadata().observation_watermark == before.observation_watermark,
            "过时外参污染地图");
}

void replay_hits() {
    UnifiedReversibleMap map;
    VisibilityCommitQueue queue;
    for (int j = 0; j < 7; ++j) queue.push(panel(j), map);
    const auto meta = map.current_metadata();
    const auto before = map.get_surface(sid);
    require(before && before->occupancy_log_odds > 0., "重放前无有效占据");
    BackendDeltaProposal delta;
    delta.reset_generation = meta.reset_generation;
    delta.calibration_revision = meta.calibration_revision;
    delta.base_snapshot_id = meta.snapshot_id;
    delta.base_observation_watermark = meta.observation_watermark;
    delta.correction_reference_keyframe_id = meta.correction_reference_keyframe_id;
    delta.updated_keyframe_poses[meta.correction_reference_keyframe_id] = Eigen::Isometry3d::Identity();
    require(map.commit_backend_delta(delta).committed, "恒等位姿修订被拒");
    const auto after = map.get_surface(sid);
    require(after && std::abs(after->occupancy_log_odds - before->occupancy_log_odds) < 1e-8,
            "恒等位姿修订丢失了命中射线");
    for (int j = 7; j < 13; ++j) {
        require(!queue.push(panel(j), map), "位姿版本变化后未重建窗口");
    }
    require(queue.push(panel(13), map).has_value(), "位姿版本变化后未恢复");
}

}

int main() {
    static_startup();
    occlusion_and_rejection();
    reset_and_calibration();
    replay_hits();
    std::cout << "七帧提交、同面纹理、遮挡、复位与射线重放检查通过\n";
}
