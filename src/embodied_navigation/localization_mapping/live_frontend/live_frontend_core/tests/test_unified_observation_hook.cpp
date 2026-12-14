// 统一表面观测管线挂钩真实故障注入单测。
// 直接构造真实的 UnifiedObservationPipelineHook，覆盖以下契约场景：
// 1) 构造期旧成功摘要立即失效为进行中摘要；
// 2) 后台写盘故障注入（写前回调阻塞制造队列积压 + 注入异常）与帧计数严格守恒；
// 3) 摘要不可写/原子发布失败时 fail-closed；
// 4) 先验曝光冻结与后验视觉块曝光分离；
// 5) 关键帧中止与正常提交交错时的帧守恒；
// 6) 流尾刷新后故障与关闭前故障由显式 finalize 真实传播，不落盘假成功摘要，正常路径显式 finalize 成功；
// 7) 最终摘要原子发布失败保留初始 in_progress 摘要，观测流仍完整收尾；
// 8) max_tracked_retired_ids=16 有界去重、200 个退役表面与跨代重置；
// 9) vk::PinholeCamera d0=0、d1=0.1 时 OpenCV 去畸变与参考逐像素一致及缓存复用；
// 10) validate_online_free_ray 几何门控（正确穿空/错格/短量程/掠射角不足/未知表面）；
// 11) calibration_revision 不匹配触发台账拒收时的后台故障路径与帧守恒。
// 公共断言、临时目录、JSON 校验与在线表面夹具放在 test_unified_observation_hook_support.hpp。
// 所有临时文件均放在独立临时目录并在退出时清理，不依赖仓库内的固定路径。
#include "test_unified_observation_hook_support.hpp"
#include "unified_free_ray_validation.hpp"

#include <nlohmann/json.hpp>
#include <opencv2/calib3d.hpp>
#include <opencv2/core.hpp>

#include <atomic>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <future>
#include <initializer_list>
#include <iostream>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <utility>
#include <vector>

namespace {

namespace fs = std::filesystem;
using namespace hook_test;
using embodied_navigation::live_frontend::validate_online_free_ray;

// 场景 1：旧成功摘要在构造期立即失效。
// 构造前预置 summary_ok:true 的历史摘要；构造完成后、析构前读取文件必须已是进行中摘要。
void test_stale_success_summary_invalidated_on_construction() {
    TempDir temp_dir;
    const fs::path stream_path = temp_dir.path() / "obs.umcobs";
    const fs::path summary_path(stream_path.string() + ".summary.json");
    // 模拟上一次成功运行遗留的摘要；frames_observed:99 用于识别旧内容是否已被覆盖。
    write_text_file(summary_path,
                    R"({"summary_ok": true, "flush_ok": true, "worker_failed": false, "in_progress": false, "frames_observed": 99})");
    {
        auto hook = std::make_unique<UnifiedObservationPipelineHook>(stream_path.string(), 1);
        // 构造后、析构前直接读取摘要文件：旧成功摘要必须已经失效为进行中状态。
        const auto in_progress = read_summary_json(summary_path);
        require(!json_bool(in_progress, "summary_ok"),
                "构造后旧摘要 summary_ok:true 必须立即失效为 false");
        require(json_bool(in_progress, "in_progress"), "构造后摘要必须标记 in_progress:true");
        require(!json_bool(in_progress, "flush_ok"), "构造后进行中摘要 flush_ok 必须为 false");
        require(!json_bool(in_progress, "worker_failed"),
                "构造后进行中摘要 worker_failed 必须为 false");
        require(!hook->summary_ok(), "构造后未析构前 hook.summary_ok() 必须为 false");
        require(!hook->worker_failed(), "合法路径构造后 worker_failed() 应为 false");
    }
    // 作用域结束触发析构：空流应正常收尾并发布最终成功摘要。
    const auto final_summary = read_summary_json(summary_path);
    require_final_summary_schema(final_summary);
    require(final_summary["stream_path"].get<std::string>() == stream_path.string(),
            "最终摘要 stream_path 应等于构造时传入路径");
    require_eq_u64(json_u64(final_summary, "calibration_revision"), 1, "空流 calibration_revision");
    require(!json_bool(final_summary, "in_progress"), "析构后最终摘要 in_progress 必须为 false");
    require(json_bool(final_summary, "summary_ok"),
            "最终摘要原子发布成功后 summary_ok 必须为 true");
    require(json_bool(final_summary, "flush_ok"), "空流正常收尾后 flush_ok 必须为 true");
    require(!json_bool(final_summary, "worker_failed"),
            "空流正常收尾后 worker_failed 必须为 false");
    require_eq_u64(json_u64(final_summary, "frames_observed"), 0, "空流 frames_observed");
    require_eq_u64(json_u64(final_summary, "frames_enqueued"), 0, "空流 frames_enqueued");
    require_eq_u64(json_u64(final_summary, "frames_committed"), 0, "空流 frames_committed");
    require_eq_u64(json_u64(final_summary, "stream_frames_written"), 0,
                   "空流 stream_frames_written");
    require_eq_u64(json_u64(final_summary, "frames_aborted"), 0, "空流 frames_aborted");
    require_eq_u64(json_u64(final_summary, "frames_rejected_or_failed"), 0,
                   "空流 frames_rejected_or_failed");
    // 空观测流必须带完整 UEOF 尾收据，可被严格读取器无异常加载。
    require(fs::exists(stream_path), "空流正常收尾后观测流文件应存在");
    require(ObservationStreamReader::load_all(stream_path.string()).empty(),
            "空流正常收尾后应可被严格读取器加载且无观测帧");
}

// 场景 2：真实后台写故障注入 + 队列积压 + 故障后主线程再提交 1 帧。
// 第 0 帧成功写出；第 1 帧在写前回调阻塞时提交第 2、3、4 帧形成积压；
// 放行后第 1 帧写出，第 2 帧在写前回调抛异常，第 3、4 帧成为未消费积压；
// 主线程在 worker_failed 后再提交第 5 帧应被入队前拒收，最终计数严格守恒。
void test_worker_write_failure_injection_and_queue_backlog() {
    TempDir temp_dir;
    const fs::path stream_path = temp_dir.path() / "fault.umcobs";
    const fs::path summary_path(stream_path.string() + ".summary.json");

    auto entered_promise = std::make_shared<std::promise<void>>();
    auto entered_future = entered_promise->get_future().share();
    auto release_promise = std::make_shared<std::promise<void>>();
    auto release_future = release_promise->get_future().share();
    auto entered_flag = std::make_shared<std::atomic<bool>>(false);

    UnifiedObservationHookOptions options;
    options.before_write_frame_for_test = [=](size_t frame_idx) {
        if (frame_idx == 1) {
            // 第 2 帧（0-based 序号 1）在写盘前阻塞，等待测试主线程放行。
            if (!entered_flag->exchange(true)) entered_promise->set_value();
            release_future.wait();
        } else if (frame_idx == 2) {
            // 第 3 帧（0-based 序号 2）在写盘前直接抛出真实异常，注入后台写盘故障。
            throw std::runtime_error("注入写盘故障");
        }
    };

    {
        auto hook = std::make_unique<UnifiedObservationPipelineHook>(stream_path.string(), 1, options);
        // 异常展开保护：无论断言在第几步失败，都先放行阻塞回调再让 Hook 析构 join，避免死锁。
        struct ReleaseGuard {
            std::shared_ptr<std::promise<void>> promise;
            bool released = false;
            ~ReleaseGuard() {
                if (!released && promise) {
                    try {
                        promise->set_value();
                    } catch (...) {
                    }
                }
            }
        } release_guard{release_promise};

        VoxelMapManager voxel_map;
        StatesGroup state;
        state.inv_expo_time = 1.0;
        const auto submit = [&](size_t index) {
            const uint64_t seq = static_cast<uint64_t>(index);
            const int64_t stamp_ns = static_cast<int64_t>(1000000 + index * 100000);
            hook->on_post_lio_surfaces(seq, seq, stamp_ns, state, voxel_map, PointCloudXYZI::Ptr());
            hook->on_keyframe_committed(seq, seq, stamp_ns, false, state, voxel_map, nullptr);
        };

        // a. 第 0 帧提交并等待写出，确认回调链路与已写帧计数就绪。
        submit(0);
        require(wait_until([&] { return hook->frames_committed() == 1; }, std::chrono::seconds(5)),
                "第 0 帧应在 5 秒内成功写出");
        // b. 提交第 1 帧，等待后台进入 frame_idx==1 回调；此时第 1 帧尚未写出。
        submit(1);
        require(entered_future.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
                "后台应在 5 秒内进入第 1 帧写前回调");
        require_eq_u64(hook->frames_committed(), 1, "第 1 帧阻塞在写前回调时的已写帧数");
        // c. 主线程连续提交第 2、3、4 帧，此时全部积压在队列中等待 worker 消费。
        submit(2);
        submit(3);
        submit(4);
        require_eq_u64(hook->frames_enqueued(), 5, "积压后已入队帧数");
        require_eq_u64(hook->frames_observed(), 5, "积压后已观测帧数");
        // d. 放行第 1 帧回调：worker 写出第 1 帧后出队第 2 帧，并触发 frame_idx==2 抛异常。
        release_guard.released = true;
        release_promise->set_value();
        // e. 主线程轮询等待后台故障标志置位。
        require(wait_until([&] { return hook->worker_failed(); }, std::chrono::seconds(5)),
                "后台写盘故障后 worker_failed() 应在 5 秒内变为 true");
        require_eq_u64(hook->frames_committed(), 2, "故障后已写帧数应停在 2");
        // f. 故障后主线程再提交第 5 帧，必须在入队前被拒收（不产生新的写出帧）。
        submit(5);
        require(wait_until(
                    [&] {
                        return hook->frames_rejected_or_failed() == 4 &&
                               hook->frames_committed() == 2;
                    },
                    std::chrono::seconds(5)),
                "故障后拒绝/失败计数与已提交计数应在 5 秒内稳定为 4 与 2");

        // 析构前断言：查询接口给出的精确计数与守恒关系。
        require(hook->worker_failed(), "析构前 worker_failed() 应为 true");
        require(!hook->flush_ok(), "析构前 flush_ok() 应为 false");
        require(!hook->summary_ok(), "析构前 summary_ok() 应为 false");
        require_eq_u64(hook->frames_observed(), 6, "析构前 frames_observed");
        require_eq_u64(hook->frames_enqueued(), 5, "析构前 frames_enqueued");
        require_eq_u64(hook->frames_committed(), 2, "析构前 frames_committed");
        require_eq_u64(hook->frames_aborted(), 0, "析构前 frames_aborted");
        require_eq_u64(hook->frames_rejected_or_failed(), 4, "析构前 frames_rejected_or_failed");
        require_eq_u64(hook->frames_observed(),
                       hook->frames_aborted() + hook->frames_rejected_or_failed() +
                           hook->frames_committed(),
                       "析构前帧数守恒（observed == aborted + rejected_or_failed + committed）");
    }

    // 析构后断言：最终摘要必须可原子发布且准确记录故障与守恒细分计数。
    const auto summary = read_summary_json(summary_path);
    require_final_summary_schema(summary);
    require(summary["stream_path"].get<std::string>() == stream_path.string(),
            "故障场景最终摘要 stream_path 应等于流路径");
    require_eq_u64(json_u64(summary, "calibration_revision"), 1, "故障场景 calibration_revision");
    require(!json_bool(summary, "in_progress"), "故障结束后摘要 in_progress 必须为 false");
    require(json_bool(summary, "summary_ok"),
            "析构后最终摘要原子发布成功时 summary_ok 必须为 true");
    require(json_bool(summary, "worker_failed"), "注入写盘故障后摘要 worker_failed 必须为 true");
    require(!json_bool(summary, "flush_ok"), "后台故障后摘要 flush_ok 必须为 false");
    const uint64_t observed = json_u64(summary, "frames_observed");
    const uint64_t enqueued = json_u64(summary, "frames_enqueued");
    const uint64_t committed = json_u64(summary, "frames_committed");
    const uint64_t stream_written = json_u64(summary, "stream_frames_written");
    const uint64_t aborted = json_u64(summary, "frames_aborted");
    const uint64_t rejected_or_failed = json_u64(summary, "frames_rejected_or_failed");
    const uint64_t rejected = json_u64(summary, "frames_rejected");
    const uint64_t worker_failed_frames = json_u64(summary, "frames_worker_failed");
    const uint64_t unconsumed = json_u64(summary, "frames_unconsumed");
    require_eq_u64(observed, 6, "最终摘要 frames_observed");
    require_eq_u64(enqueued, 5, "最终摘要 frames_enqueued");
    require_eq_u64(committed, 2, "最终摘要 frames_committed");
    require_eq_u64(stream_written, 2, "最终摘要 stream_frames_written");
    require_eq_u64(committed, stream_written, "最终摘要 frames_committed 应等于 stream_frames_written");
    require_eq_u64(aborted, 0, "最终摘要 frames_aborted");
    require_eq_u64(rejected_or_failed, 4, "最终摘要 frames_rejected_or_failed");
    require_eq_u64(rejected, 1, "最终摘要 frames_rejected");
    require_eq_u64(worker_failed_frames, 1, "最终摘要 frames_worker_failed");
    require_eq_u64(unconsumed, 2, "最终摘要 frames_unconsumed");
    require_eq_u64(rejected_or_failed, rejected + worker_failed_frames + unconsumed,
                   "最终摘要拒绝/失败细分之和应等于 frames_rejected_or_failed");
    require(observed > 0 && observed == aborted + rejected_or_failed + stream_written,
            "最终摘要必须满足严格帧守恒：observed == aborted + rejected_or_failed + "
            "stream_frames_written 且 observed > 0");

    // 观测流应保留前 2 帧且缺少 "UEOF" 尾收据：严格读取器在第 2 帧之后必须报错。
    require(fs::exists(stream_path), "观测流文件应存在（已写出 2 帧）");
    const std::string stream_bytes = read_file_bytes(stream_path);
    require(stream_bytes.find("UEOF") == std::string::npos,
            "后台故障后析构不得补写 UEOF 流尾收据");
    ObservationStreamReader reader(stream_path.string());
    ObservationFrameRecord frame;
    require(reader.read_next(frame), "缺少 UEOF 的观测流仍应能读出第 0 帧");
    require_eq_u64(frame.scan_seq, 0, "故障场景第 0 帧 scan_seq");
    require(reader.read_next(frame), "缺少 UEOF 的观测流仍应能读出第 1 帧");
    require_eq_u64(frame.scan_seq, 1, "故障场景第 1 帧 scan_seq");
    require_throws<std::exception>([&]() { (void)reader.read_next(frame); },
                                   "缺少 UEOF 尾收据时第 3 次 read_next 必须抛出异常");
    require_throws<std::exception>(
        [&]() { (void)ObservationStreamReader::load_all(stream_path.string()); },
        "缺少 UEOF 尾收据时 load_all 必须抛出异常");
}

// 场景 3：摘要不可写/原子发布失败时必须在构造期 fail-closed。
// 采用确定性方式构造失败：A) 父目录不存在；B) 用同名目录占住摘要目标路径触发原子 rename 失败。
void test_summary_unwritable_fails_closed() {
    TempDir temp_dir;

    // A. 父目录不存在：writer 打开与摘要发布都会失败，必须立即 fail-closed。
    {
        const fs::path missing_parent = temp_dir.path() / "missing_dir";
        const fs::path stream_path = missing_parent / "obs.umcobs";
        const fs::path summary_path(stream_path.string() + ".summary.json");
        require(!fs::exists(missing_parent), "前置条件：父目录不应存在");
        {
            auto hook = std::make_unique<UnifiedObservationPipelineHook>(stream_path.string(), 1);
            require(!hook->summary_ok(), "不可写路径构造后 summary_ok() 必须为 false");
            require(hook->worker_failed(), "不可写路径构造失败后 worker_failed() 必须为 true");
            require(!hook->flush_ok(), "不可写路径构造失败后 flush_ok() 必须为 false");
            require(!fs::exists(summary_path), "父目录缺失时不应产生摘要文件");
        }
        require(!fs::exists(summary_path), "析构后仍不应出现摘要文件");
        require(!fs::exists(stream_path), "writer 打开失败时不应产生观测流文件");
    }

    // B. 合法流路径，但摘要目标路径被同名目录占住，确定性触发原子发布失败。
    {
        const fs::path stream_path = temp_dir.path() / "atomic.umcobs";
        const fs::path summary_path(stream_path.string() + ".summary.json");
        const fs::path summary_tmp_path(stream_path.string() + ".summary.json.tmp");
        fs::create_directories(summary_path);
        {
            auto hook = std::make_unique<UnifiedObservationPipelineHook>(stream_path.string(), 1);
            require(!hook->summary_ok(), "摘要原子发布失败构造后 summary_ok() 必须为 false");
            require(hook->worker_failed(), "摘要原子发布失败构造后 worker_failed() 必须为 true");
            require(!hook->flush_ok(), "摘要原子发布失败构造后 flush_ok() 必须为 false");
            require(!fs::exists(summary_tmp_path), "摘要原子发布的临时文件应已清理");
            require(fs::is_directory(summary_path), "被占用的摘要目标路径状态不应被破坏");
        }
        require(!fs::exists(summary_tmp_path), "析构后摘要临时文件仍应保持清理");
        require(fs::is_directory(summary_path), "析构后摘要占位目录应保持不变");
    }
}

// 场景 4：先验曝光冻结（P1-8）。
// LIO 后记录到 state.inv_expo_time=2.0（先验曝光增益 0.5），提交前篡改为 0.5；
// 观测流帧级 exposure_a 必须冻结为先验 0.5，而视觉参考块 patch 使用提交时后验 2.0。
void test_exposure_prior_frozen_and_posterior_patch_exposure() {
    TempDir temp_dir;
    const fs::path stream_path = temp_dir.path() / "exposure.umcobs";
    const fs::path summary_path(stream_path.string() + ".summary.json");
    {
        // 声明顺序：hook 先构造（显式重置时析构），VisualPoint 与 VIOManager 后构造先析构，
        // 保证视觉点与 VIO 在后台收尾期间仍有效；VIOManager 析构只释放 visual_submap 拥有对象。
        auto hook = std::make_unique<UnifiedObservationPipelineHook>(stream_path.string(), 1);
        VisualPoint vp(Eigen::Vector3d(0.0, 0.0, 2.0));
        vp.surface_id_ = embodied_navigation::unified_map::encode_surface_id_from_point(vp.pos_);
        vp.normal_ = Eigen::Vector3d::UnitZ();
        VIOManager vio;
        // VIOManager 默认构造函数不初始化全部标量，测试中显式设置所有被测字段。
        vio.exposure_estimate_en = true;
        vio.fx = 100.0;
        vio.fy = 100.0;
        vio.cx = 32.0;
        vio.cy = 32.0;
        vio.cam = nullptr;
        vio.Rci = Eigen::Matrix3d::Identity();
        vio.Pci = Eigen::Vector3d::Zero();
        vio.img_point_cov = 1.0;
        vio.bound_visual_points_total_ = 0;
        vio.visual_submap = new SubSparseMap;
        vio.visual_submap->voxel_points.push_back(&vp);
        vio.img_cp = cv::Mat(64, 64, CV_8UC3, cv::Scalar(128, 128, 128));

        VoxelMapManager voxel_map;
        StatesGroup state;
        state.rot_end = Eigen::Matrix3d::Identity();
        state.pos_end = Eigen::Vector3d::Zero();
        // 先验阶段：inv_expo_time=2.0，对应线性亮度增益 1/2.0=0.5。
        state.inv_expo_time = 2.0;
        hook->on_post_lio_surfaces(1, 0, 1000, state, voxel_map, PointCloudXYZI::Ptr());
        // 提交前篡改状态曝光为 0.5：帧级 exposure_a 必须仍冻结在先验 0.5。
        state.inv_expo_time = 0.5;
        hook->on_keyframe_committed(1, 0, 1000, true, state, voxel_map, &vio);
        require(wait_until([&] { return hook->frames_committed() == 1; }, std::chrono::seconds(5)),
                "曝光冻结用例的观测帧应在 5 秒内写出");
        require(!hook->worker_failed(), "曝光冻结用例正常路径不应出现 worker_failed");
        // 显式析构，确保观测流写出 UEOF 尾收据并可被读取器严格加载。
        hook.reset();
    }
    const auto frames = ObservationStreamReader::load_all(stream_path.string());
    require_eq_u64(frames.size(), 1, "曝光冻结用例应恰好写出 1 帧");
    const ObservationFrameRecord &frame = frames[0];
    require_near(frame.exposure_a, 0.5, 1e-12,
                 "帧级 exposure_a 必须冻结为先验 1/2.0=0.5（误用后验会得到 2.0）");
    require_eq_u64(frame.visual_patches.size(), 1, "视觉子图应产出恰好 1 个视觉块观测");
    require_near(frame.visual_patches[0].exposure_a, 2.0, 1e-12,
                 "视觉块 exposure_a 应使用提交时后验 1/0.5=2.0（后验历史参考块曝光）");

    // 正常路径最终摘要应完整成功，并反映本帧的相机/视觉块统计。
    const auto summary = read_summary_json(summary_path);
    require_final_summary_schema(summary);
    require(!json_bool(summary, "in_progress"), "曝光冻结用例最终摘要 in_progress 应为 false");
    require(json_bool(summary, "summary_ok"), "曝光冻结用例最终摘要 summary_ok 应为 true");
    require(json_bool(summary, "flush_ok"), "曝光冻结用例最终摘要 flush_ok 应为 true");
    require(!json_bool(summary, "worker_failed"), "曝光冻结用例最终摘要 worker_failed 应为 false");
    require_eq_u64(json_u64(summary, "frames_observed"), 1, "曝光冻结用例 frames_observed");
    require_eq_u64(json_u64(summary, "frames_committed"), 1, "曝光冻结用例 frames_committed");
    require_eq_u64(json_u64(summary, "stream_frames_written"), 1,
                   "曝光冻结用例 stream_frames_written");
    require_eq_u64(json_u64(summary, "frames_rejected_or_failed"), 0,
                   "曝光冻结用例 frames_rejected_or_failed");
    require_eq_u64(json_u64(summary, "frames_with_camera"), 1, "曝光冻结用例 frames_with_camera");
    require_eq_u64(json_u64(summary, "visual_patches_total"), 1,
                   "曝光冻结用例 visual_patches_total");
    require_eq_u64(json_u64(summary, "visual_patches_bound_total"), 1,
                   "曝光冻结用例 visual_patches_bound_total");
}

// 场景 5（补充）：关键帧中止与正常提交交错时，帧数守恒与正常收尾仍然成立。
void test_aborted_keyframe_conservation() {
    TempDir temp_dir;
    const fs::path stream_path = temp_dir.path() / "mixed.umcobs";
    const fs::path summary_path(stream_path.string() + ".summary.json");
    {
        auto hook = std::make_unique<UnifiedObservationPipelineHook>(stream_path.string(), 1);
        VoxelMapManager voxel_map;
        StatesGroup state;
        state.inv_expo_time = 1.0;
        // 帧 0 正常提交。
        hook->on_post_lio_surfaces(0, 0, 1000000, state, voxel_map, PointCloudXYZI::Ptr());
        hook->on_keyframe_committed(0, 0, 1000000, false, state, voxel_map, nullptr);
        // 帧 1 在 LIO 之后中止：只计入 observed 与 aborted，不得入队或写出。
        hook->on_post_lio_surfaces(1, 1, 1100000, state, voxel_map, PointCloudXYZI::Ptr());
        hook->on_keyframe_aborted(1, 1, 1100000, "测试注入关键帧中止");
        // 帧 2 正常提交。
        hook->on_post_lio_surfaces(2, 2, 1200000, state, voxel_map, PointCloudXYZI::Ptr());
        hook->on_keyframe_committed(2, 2, 1200000, false, state, voxel_map, nullptr);
        require(wait_until([&] { return hook->frames_committed() == 2; }, std::chrono::seconds(5)),
                "两张正常提交帧应在 5 秒内全部写出");
        require_eq_u64(hook->frames_observed(), 3, "混合场景 frames_observed");
        require_eq_u64(hook->frames_enqueued(), 2, "混合场景 frames_enqueued");
        require_eq_u64(hook->frames_committed(), 2, "混合场景 frames_committed");
        require_eq_u64(hook->frames_aborted(), 1, "混合场景 frames_aborted");
        require_eq_u64(hook->frames_rejected_or_failed(), 0,
                       "混合场景 frames_rejected_or_failed");
        require_eq_u64(hook->frames_observed(),
                       hook->frames_aborted() + hook->frames_rejected_or_failed() +
                           hook->frames_committed(),
                       "混合场景帧数守恒（observed == aborted + rejected_or_failed + committed）");
        require(!hook->worker_failed(), "混合场景 worker_failed() 应为 false");
    }
    const auto summary = read_summary_json(summary_path);
    require_final_summary_schema(summary);
    require(!json_bool(summary, "in_progress"), "混合场景最终摘要 in_progress 必须为 false");
    require(json_bool(summary, "summary_ok"), "混合场景最终摘要 summary_ok 必须为 true");
    require(json_bool(summary, "flush_ok"), "混合场景最终摘要 flush_ok 必须为 true");
    require(!json_bool(summary, "worker_failed"), "混合场景最终摘要 worker_failed 必须为 false");
    require_eq_u64(json_u64(summary, "frames_observed"), 3, "混合场景最终 frames_observed");
    require_eq_u64(json_u64(summary, "frames_enqueued"), 2, "混合场景最终 frames_enqueued");
    require_eq_u64(json_u64(summary, "frames_committed"), 2, "混合场景最终 frames_committed");
    require_eq_u64(json_u64(summary, "stream_frames_written"), 2,
                   "混合场景最终 stream_frames_written");
    require_eq_u64(json_u64(summary, "frames_aborted"), 1, "混合场景最终 frames_aborted");
    require_eq_u64(json_u64(summary, "frames_rejected_or_failed"), 0,
                   "混合场景最终 frames_rejected_or_failed");
    require_eq_u64(json_u64(summary, "frames_unconsumed"), 0, "混合场景最终 frames_unconsumed");
    const auto frames = ObservationStreamReader::load_all(stream_path.string());
    require_eq_u64(frames.size(), 2, "混合场景观测流应恰好包含 2 帧");
    require_eq_u64(frames[0].scan_seq, 0, "混合场景第 0 帧 scan_seq");
    require_eq_u64(frames[1].scan_seq, 2, "混合场景第 1 帧 scan_seq（中止帧不得写出）");
}

// 场景 6a：流尾刷新后故障（after_footer_hook 置 failbit）必须由显式 finalize 传播。
// 观测流已写出 1 帧；writer finish 的关闭/fail 检查捕获故障，摘要必须真实落盘失败状态，
// 二次 finalize 幂等失败且析构不得改写摘要或观测流。
void test_finalize_propagates_after_footer_failure() {
    std::atomic<int> footer_calls{0};
    UnifiedObservationHookOptions options;
    options.after_footer_hook = [&footer_calls](std::ostream &stream) {
        ++footer_calls;
        stream.setstate(std::ios::failbit);
    };
    run_stream_failure_finalize_case("流尾刷新后故障", "after_footer_fail.umcobs",
                                     std::move(options));
    require_eq_u64(static_cast<uint64_t>(footer_calls.load()), 1,
                   "流尾刷新后故障钩子应在 finalize 中恰好被触发 1 次（二次 finalize 不得重入）");
}

// 场景 6b：观测流关闭前故障（on_before_stream_close 返回 false）同样由 finalize 传播。
void test_finalize_propagates_before_close_failure() {
    std::atomic<int> close_calls{0};
    UnifiedObservationHookOptions options;
    options.on_before_stream_close = [&close_calls]() {
        ++close_calls;
        return false;
    };
    run_stream_failure_finalize_case("观测流关闭前故障", "before_close_fail.umcobs",
                                     std::move(options));
    require_eq_u64(static_cast<uint64_t>(close_calls.load()), 1,
                   "关闭前故障钩子应在 finalize 中恰好被触发 1 次（二次 finalize 不得重入）");
}

// 场景 6c：正常路径显式 finalize(&err) 返回 true，重复调用保持幂等成功且摘要不变。
void test_explicit_finalize_success_is_idempotent() {
    TempDir temp_dir;
    const fs::path stream_path = temp_dir.path() / "explicit_finalize.umcobs";
    const fs::path summary_path(stream_path.string() + ".summary.json");
    std::string summary_after_finalize;
    {
        auto hook = std::make_unique<UnifiedObservationPipelineHook>(stream_path.string(), 1);
        VoxelMapManager voxel_map;
        StatesGroup state;
        state.inv_expo_time = 1.0;
        hook->on_post_lio_surfaces(1, 0, 1000000, state, voxel_map, PointCloudXYZI::Ptr());
        hook->on_keyframe_committed(1, 0, 1000000, false, state, voxel_map, nullptr);
        require(wait_until([&] { return hook->frames_committed() == 1; }, std::chrono::seconds(5)),
                "显式 finalize 正常路径应在 5 秒内写出观测帧");
        std::string err;
        const bool finalized = hook->finalize(&err);
        require(finalized, "正常路径显式 finalize 应返回 true: " + err);
        require(err.empty(), "正常路径 finalize 成功不应填充错误信息");
        require(hook->flush_ok() && hook->summary_ok() && !hook->worker_failed(),
                "正常路径 finalize 成功后应为 flush_ok/summary_ok 且非 worker_failed");
        require_eq_u64(hook->frames_rejected_or_failed(), 0, "正常路径 finalize 后无拒绝/失败帧");
        require_eq_u64(hook->frames_committed(), 1, "正常路径 finalize 后已写帧数");
        summary_after_finalize = read_file_bytes(summary_path);
        std::string err2;
        require(hook->finalize(&err2), "正常路径二次 finalize 应幂等返回 true");
        require(read_file_bytes(summary_path) == summary_after_finalize,
                "正常路径二次 finalize 不得改写摘要");
    }
    require(read_file_bytes(summary_path) == summary_after_finalize,
            "正常路径析构后摘要必须保持不变");
    (void)require_success_summary(summary_path, 1, "显式 finalize");
    const auto frames = ObservationStreamReader::load_all(stream_path.string());
    require_eq_u64(frames.size(), 1, "显式 finalize 正常路径观测流应含 1 帧");
}

// 场景 7：最终摘要原子发布失败时必须保留构造期 in_progress 摘要，观测流仍完整含 1 帧与 UEOF。
void test_final_summary_publish_failure_keeps_in_progress_summary() {
    TempDir temp_dir;
    const fs::path stream_path = temp_dir.path() / "summary_publish_fail.umcobs";
    const fs::path summary_path(stream_path.string() + ".summary.json");
    std::atomic<int> publish_attempts{0};
    UnifiedObservationHookOptions options;
    options.on_before_final_summary_publish = [&publish_attempts]() {
        ++publish_attempts;
        return false;
    };
    std::string initial_summary_bytes;
    std::string stream_after_finalize;
    {
        auto hook = std::make_unique<UnifiedObservationPipelineHook>(stream_path.string(), 1, options);
        // 构造期已原子写入 in_progress:true 占位摘要；记录字节用于证明失败后原样保留。
        initial_summary_bytes = read_file_bytes(summary_path);
        require_in_progress_summary(read_summary_json(summary_path), "摘要发布失败初始摘要");
        require_contains(initial_summary_bytes, "\"in_progress\": true",
                         "初始摘要原文 in_progress 应为 true");
        require_contains(initial_summary_bytes, "\"summary_ok\": false",
                         "初始摘要原文 summary_ok 应为 false");
        require_contains(initial_summary_bytes, "\"flush_ok\": false",
                         "初始摘要原文 flush_ok 应为 false");
        require_contains(initial_summary_bytes, "\"worker_failed\": false",
                         "初始摘要原文 worker_failed 应为 false");
        VoxelMapManager voxel_map;
        StatesGroup state;
        state.inv_expo_time = 1.0;
        hook->on_post_lio_surfaces(1, 0, 1000000, state, voxel_map, PointCloudXYZI::Ptr());
        hook->on_keyframe_committed(1, 0, 1000000, false, state, voxel_map, nullptr);
        require(wait_until([&] { return hook->frames_committed() == 1; }, std::chrono::seconds(5)),
                "摘要发布失败用例应在 5 秒内写出 1 帧");
        require_eq_u64(static_cast<uint64_t>(publish_attempts.load()), 0,
                       "帧写出阶段不得触达最终摘要发布钩子");
        std::string err;
        const bool finalized = hook->finalize(&err);
        require(!finalized, "最终摘要发布失败时 finalize 必须返回 false");
        require(!err.empty(), "最终摘要发布失败时 finalize 必须返回非空错误原因");
        require_eq_u64(static_cast<uint64_t>(publish_attempts.load()), 1,
                       "最终摘要发布钩子应恰好被调用 1 次");
        require(!hook->summary_ok(), "摘要发布失败后 summary_ok() 必须为 false");
        require(hook->flush_ok(), "摘要发布失败时观测流收尾成功，flush_ok() 应为 true");
        require(!hook->worker_failed(), "摘要发布失败不应误标 worker_failed");
        require_eq_u64(hook->frames_rejected_or_failed(), 0, "摘要发布失败用例帧拒绝/失败数");
        const std::string final_summary_bytes = read_file_bytes(summary_path);
        require(final_summary_bytes == initial_summary_bytes,
                "摘要发布失败后磁盘摘要必须逐字节保留初始 in_progress 摘要");
        require_in_progress_summary(read_summary_json(summary_path), "摘要发布失败终态摘要");
        stream_after_finalize = read_file_bytes(stream_path);
        require_contains(stream_after_finalize, "UEOF", "摘要发布失败不得影响观测流 UEOF 收尾");
        const auto frames = ObservationStreamReader::load_all(stream_path.string());
        require_eq_u64(frames.size(), 1, "摘要发布失败后观测流仍应含完整 1 帧");
        require_eq_u64(frames[0].scan_seq, 1, "摘要发布失败后观测流首帧 scan_seq");
        // 二次 finalize 幂等失败，不重复发布摘要、不改写文件。
        std::string err2;
        require(!hook->finalize(&err2), "摘要发布失败后二次 finalize 必须幂等返回 false");
        require(!err2.empty(), "摘要发布失败后二次 finalize 必须返回非空错误原因");
        require_eq_u64(static_cast<uint64_t>(publish_attempts.load()), 1,
                       "二次 finalize 不得重复调用摘要发布钩子");
        require(read_file_bytes(summary_path) == initial_summary_bytes,
                "二次 finalize 后摘要仍应保持初始 in_progress 摘要");
        require(read_file_bytes(stream_path) == stream_after_finalize,
                "二次 finalize 后观测流不得变化");
    }
    require(read_file_bytes(summary_path) == initial_summary_bytes,
            "析构后摘要仍应保持初始 in_progress 摘要");
    require(read_file_bytes(stream_path) == stream_after_finalize,
            "析构后观测流不得变化");
}

// 场景 8（新增）：max_tracked_retired_ids=16 有界去重、200 个退役表面与跨代重置。
// 离线把在线地图 200 个独立体素平面推进到 Disputed；帧 0 扫描入队 200 条前台退役通知并立即下发，
// 帧 1/2 补齐第 2/3 次命中与自由射线使后台台账也产出 200 条退役事件；再触发 reset_generation
// 验证在线派生集合复位，并检查新世代 F（下发）与 G（挂起）在最终摘要中的计数。
void test_bounded_retired_tracking_and_generation_reset() {
    TempDir temp_dir;
    const fs::path stream_path = temp_dir.path() / "retired_bounded.umcobs";
    const fs::path summary_path(stream_path.string() + ".summary.json");
    constexpr size_t kRetiredSurfaceCount = 200;
    constexpr size_t kMaxTrackedRetiredIds = 16;
    const auto centers = make_retired_surface_centers(kRetiredSurfaceCount);
    const auto surfaces = make_online_plane_surfaces(centers);
    UnifiedObservationHookOptions options;
    options.max_tracked_retired_ids = kMaxTrackedRetiredIds;
    {
        auto hook = std::make_unique<UnifiedObservationPipelineHook>(stream_path.string(), 1, options);
        VoxelMapManager voxel_map;
        // 在线地图先离线推进到 Disputed：1/2/3 次命中 -> Verified，第 4 批自由射线 -> Disputed。
        advance_online_surfaces_to_disputed(voxel_map.unified_reversible_map_, surfaces, 1,
                                            1'000'000'000, 1'000'000'000);
        voxel_map.static_pv_list_ = make_static_pv_list(surfaces);
        voxel_map.last_rev_kf_lidar_admitted_ = true;
        voxel_map.last_rev_kf_rays_.clear();
        StatesGroup state;
        state.inv_expo_time = 1.0;
        VIOManager vio_default;

        // 帧 0：扫描到 200 个 Disputed 表面，入队 200 条前台退役通知并在 VIO 检索前下发；提交第 1 次命中。
        hook->on_post_lio_surfaces(1, 1, 1'000'000'000, state, voxel_map, PointCloudXYZI::Ptr());
        hook->on_pre_vio_retrieve(1'000'000'000, vio_default);
        hook->on_keyframe_committed(1, 1, 1'000'000'000, false, state, voxel_map, nullptr);

        // 帧 1：第 2 次命中；在线地图仍为 Disputed，retired_reported_ 防止重复入队。
        hook->on_post_lio_surfaces(2, 2, 2'000'000'000, state, voxel_map, PointCloudXYZI::Ptr());
        hook->on_keyframe_committed(2, 2, 2'000'000'000, false, state, voxel_map, nullptr);

        // 帧 2：第 3 次命中 + 200 条自由射线；后台台账先 Verified 后 Disputed，产出 200 条 ledger 退役事件。
        voxel_map.last_rev_kf_rays_ = make_free_rays_for_surfaces(surfaces, 3, 3'000'000'000);
        hook->on_post_lio_surfaces(3, 3, 3'000'000'000, state, voxel_map, PointCloudXYZI::Ptr());
        hook->on_keyframe_committed(3, 3, 3'000'000'000, false, state, voxel_map, nullptr);
        const bool wait_ready = wait_until(
            [&] {
                const auto stats = hook->retired_tracking_stats();
                return hook->frames_committed() == 3 &&
                       stats.ledger_retired_unique == kMaxTrackedRetiredIds;
            },
            std::chrono::seconds(10));
        const auto wait_stats = hook->retired_tracking_stats();
        require(wait_ready,
                "3 帧应写出且台账退役去重集合应稳定裁剪到 16；实际 frames_committed=" +
                    std::to_string(hook->frames_committed()) +
                    " ledger_retired_unique=" + std::to_string(wait_stats.ledger_retired_unique) +
                    " foreground_retired_unique=" +
                    std::to_string(wait_stats.foreground_retired_unique) +
                    " worker_failed=" + std::to_string(hook->worker_failed() ? 1 : 0));
        const auto stats_before_reset = hook->retired_tracking_stats();
        require(stats_before_reset.foreground_retired_unique <= kMaxTrackedRetiredIds,
                "前台唯一退役集合大小必须不超过 max_tracked_retired_ids=16");
        require(stats_before_reset.foreground_delivered <= kMaxTrackedRetiredIds,
                "前台已下发集合大小必须不超过 max_tracked_retired_ids=16");
        require(stats_before_reset.ledger_retired_unique <= kMaxTrackedRetiredIds,
                "台账唯一退役集合大小必须不超过 max_tracked_retired_ids=16");
        require(stats_before_reset.capped, "200 个退役表面超过容量 16 后 capped 必须为 true");
        require_eq_u64(stats_before_reset.foreground_retired_unique, kMaxTrackedRetiredIds,
                       "前台唯一退役集合应达到容量上限 16");
        require_eq_u64(stats_before_reset.foreground_delivered, kMaxTrackedRetiredIds,
                       "前台已下发集合应达到容量上限 16");
        require_eq_u64(stats_before_reset.ledger_retired_unique, kMaxTrackedRetiredIds,
                       "台账唯一退役集合应达到容量上限 16");

        // 跨代重置：在线地图清空并递增 reset_generation；下一次 on_post_lio 同步清空 hook 在线派生集合。
        voxel_map.unified_reversible_map_.trigger_reset();
        hook->on_post_lio_surfaces(4, 0, 4'000'000'000, state, voxel_map, PointCloudXYZI::Ptr());
        hook->on_keyframe_aborted(4, 0, 4'000'000'000, "generation_reset");
        const auto stats_after_reset = hook->retired_tracking_stats();
        require_eq_u64(stats_after_reset.foreground_delivered, 0,
                       "跨代重置后 foreground_delivered 必须清零");
        require(stats_after_reset.foreground_retired_unique <= kMaxTrackedRetiredIds,
                "跨代重置后前台唯一退役集合仍须有界");
        require(stats_after_reset.ledger_retired_unique <= kMaxTrackedRetiredIds,
                "跨代重置后台账唯一退役集合仍须有界");
        require(stats_after_reset.capped, "跨代重置后 capped 标志应保持 true");

        // 新世代新表面 F/G：使用 200 个体素之外的新坐标，避免复用旧世代表面编号。
        const auto generation_surfaces = make_online_plane_surfaces(
            {Eigen::Vector3d(200.75, 0.75, 0.75), Eigen::Vector3d(201.75, 0.75, 0.75)});
        const OnlinePlaneSurface &f_surface = generation_surfaces[0];
        const OnlinePlaneSurface &g_surface = generation_surfaces[1];

        // 新世代表面 F：重新推进到 Disputed；非零 rev_kf_id 触发 scan_retired_surfaces 入队并立即下发。
        advance_online_surfaces_to_disputed(voxel_map.unified_reversible_map_, {f_surface}, 101,
                                            5'000'000'000, 250'000'000);
        voxel_map.static_pv_list_ = make_static_pv_list({f_surface});
        voxel_map.last_rev_kf_rays_.clear();
        voxel_map.last_rev_kf_lidar_admitted_ = false;
        hook->on_post_lio_surfaces(5, 5, 5'000'000'000, state, voxel_map, PointCloudXYZI::Ptr());
        hook->on_pre_vio_retrieve(5'000'000'000, vio_default);
        hook->on_keyframe_aborted(5, 5, 5'000'000'000, "new_generation_delivered");
        require_eq_u64(hook->retired_tracking_stats().foreground_delivered, 1,
                       "新世代 F 下发后 foreground_delivered 应为 1");

        // 新世代表面 G：只入队不调用 on_pre_vio_retrieve，验证退出时挂起计数为 1。
        advance_online_surfaces_to_disputed(voxel_map.unified_reversible_map_, {g_surface}, 201,
                                            6'000'000'000, 250'000'000);
        voxel_map.static_pv_list_ = make_static_pv_list({g_surface});
        voxel_map.last_rev_kf_rays_.clear();
        hook->on_post_lio_surfaces(6, 6, 6'000'000'000, state, voxel_map, PointCloudXYZI::Ptr());
        hook->on_keyframe_aborted(6, 6, 6'000'000'000, "pending_at_exit");

        std::string err;
        const bool finalized = hook->finalize(&err);
        require(finalized, "有界退役与跨代重置场景正常收尾应成功: " + err);
        require(err.empty(), "成功 finalize 不应填充错误信息");
        require(hook->flush_ok() && hook->summary_ok() && !hook->worker_failed(),
                "正常收尾后应为 flush_ok/summary_ok 且非 worker_failed");
        require_eq_u64(hook->frames_observed(), 6, "Hook frames_observed");
        require_eq_u64(hook->frames_enqueued(), 3, "Hook frames_enqueued");
        require_eq_u64(hook->frames_committed(), 3, "Hook frames_committed");
        require_eq_u64(hook->frames_aborted(), 3, "Hook frames_aborted");
        require_eq_u64(hook->frames_rejected_or_failed(), 0, "Hook frames_rejected_or_failed");
        require_eq_u64(hook->frames_observed(),
                       hook->frames_aborted() + hook->frames_rejected_or_failed() +
                           hook->frames_committed(),
                       "Hook 侧帧数守恒");
    }
    require_bounded_retired_summary(summary_path, stream_path);
}

// 场景 9（新增）：vk::PinholeCamera 仅 d1=0.1 非零时的 OpenCV 去畸变一致性。
// 旧实现只按 d0 判断畸变会错误直通；现实现应检测全部五项系数，去畸变结果与
// cv::undistort(K, D=[0,0.1,0,0,0]) + 同款 2x2 盒均值下采样逐像素一致，且第 2 帧缓存复用一致。
void test_pinhole_camera_nonzero_d1_undistortion_matches_opencv() {
    TempDir temp_dir;
    const fs::path stream_path = temp_dir.path() / "undistort_d1.umcobs";
    const fs::path summary_path(stream_path.string() + ".summary.json");
    constexpr int kImageSide = 64;
    constexpr double kFx = 100.0, kFy = 100.0, kCx = 32.0, kCy = 32.0;
    const cv::Mat gray = make_distortion_test_image();
    const cv::Mat cvK = (cv::Mat_<double>(3, 3) << kFx, 0.0, kCx, 0.0, kFy, kCy, 0.0, 0.0, 1.0);
    const cv::Mat cvD = (cv::Mat_<double>(1, 5) << 0.0, 0.1, 0.0, 0.0, 0.0);
    cv::Mat reference_undistorted;
    cv::undistort(gray, reference_undistorted, cvK, cvD);
    const std::vector<float> expected = reference_downsample_2x(reference_undistorted);
    const std::vector<float> direct = reference_downsample_2x(gray);
    const ImageDiffStats expected_vs_direct = diff_images(expected, direct, 5.0);
    require(expected_vs_direct.differing_pixels > 100,
            "测试图必须让 d0=0,d1=0.1 去畸变与未去畸变产生超过 100 个显著差异像素");
    require(expected_vs_direct.max_abs_diff > 5.0,
            "测试图必须让去畸变与未去畸变的最大差异显著大于 5");
    vk::PinholeCamera pinhole(kImageSide, kImageSide, 1.0, kFx, kFy, kCx, kCy,
                              0.0, 0.1, 0.0, 0.0, 0.0);
    {
        auto hook = std::make_unique<UnifiedObservationPipelineHook>(stream_path.string(), 1);
        VioVisualFixture fixture(pinhole, gray, kFx, kFy, kCx, kCy);
        VoxelMapManager voxel_map;
        StatesGroup state;
        state.rot_end = Eigen::Matrix3d::Identity();
        state.pos_end = Eigen::Vector3d::Zero();
        state.inv_expo_time = 1.0;
        hook->on_post_lio_surfaces(11, 0, 1100000, state, voxel_map, PointCloudXYZI::Ptr());
        hook->on_keyframe_committed(11, 0, 1100000, false, state, voxel_map, &fixture.vio);
        require(wait_until([&] { return hook->frames_committed() == 1; }, std::chrono::seconds(5)),
                "去畸变用例第 1 帧应在 5 秒内写出");
        // 第 2 帧保持同尺寸、同内参、同畸变，验证重映射表缓存复用结果一致。
        hook->on_post_lio_surfaces(12, 0, 1200000, state, voxel_map, PointCloudXYZI::Ptr());
        hook->on_keyframe_committed(12, 0, 1200000, false, state, voxel_map, &fixture.vio);
        require(wait_until([&] { return hook->frames_committed() == 2; }, std::chrono::seconds(5)),
                "去畸变用例第 2 帧应在 5 秒内写出");
        require(!hook->worker_failed(), "去畸变用例正常路径不应出现 worker_failed");
        std::string err;
        const bool finalized = hook->finalize(&err);
        require(finalized, "去畸变用例显式收尾应成功: " + err);
        require(err.empty(), "去畸变用例成功 finalize 不应填充错误信息");
    }
    const auto frames = ObservationStreamReader::load_all(stream_path.string());
    require_eq_u64(frames.size(), 2, "去畸变用例应恰好写出 2 帧");
    for (size_t i = 0; i < frames.size(); ++i) {
        const auto &frame = frames[i];
        require(frame.has_camera, "去畸变用例帧必须标记 has_camera");
        const auto &image = frame.heldout_gray_image;
        require_eq_u64(static_cast<uint64_t>(image.width), kImageSide / 2, "去畸变灰度图宽度");
        require_eq_u64(static_cast<uint64_t>(image.height), kImageSide / 2, "去畸变灰度图高度");
        const ImageDiffStats exact = diff_images(image.intensities, expected, 0.0);
        require_eq_u64(static_cast<uint64_t>(exact.differing_pixels), 0,
                       "去畸变灰度图必须与 OpenCV 参考逐像素完全相等");
        require_near(exact.max_abs_diff, 0.0, 1e-6, "去畸变灰度图与参考的最大绝对差");
        const ImageDiffStats vs_direct = diff_images(image.intensities, direct, 5.0);
        require(vs_direct.differing_pixels > 100,
                "去畸变灰度图必须与未去畸变直接下采样存在超过 100 个显著差异像素");
        require(vs_direct.max_abs_diff > 5.0,
                "去畸变灰度图与未去畸变直接下采样的最大差必须大于 5");
        require_near(frame.fx, kFx * 0.5, 1e-12, "下采样后 fx");
        require_near(frame.fy, kFy * 0.5, 1e-12, "下采样后 fy");
        require_near(frame.cx, kCx * 0.5 - 0.25, 1e-12, "下采样后 cx");
        require_near(frame.cy, kCy * 0.5 - 0.25, 1e-12, "下采样后 cy");
    }
    require(frames[0].heldout_gray_image.intensities == frames[1].heldout_gray_image.intensities,
            "第 2 帧复用重映射表缓存后图像必须与第 1 帧严格一致");
    const auto summary = require_success_summary(summary_path, 2, "去畸变用例");
    require_summary_u64(summary, "frames_with_camera", 2, "去畸变用例");
    require_summary_u64(summary, "visual_patches_total", 2, "去畸变用例");
    require_summary_u64(summary, "visual_patches_bound_total", 2, "去畸变用例");
}

// 场景 10（新增）：validate_online_free_ray 几何门控单测。
// 在线地图构造 1 个有效 Verified 平面表面后，正确穿空世界射线通过；错格、短量程、掠射角不足与
// 未建档表面必须拒绝。
void test_validate_online_free_ray_geometry_gates() {
    const Eigen::Vector3d center(0.75, 0.75, 0.75);
    const auto surfaces = make_online_plane_surfaces({center});
    const OnlinePlaneSurface &surface = surfaces[0];
    UnifiedReversibleMap online_map;
    advance_online_surfaces_to_verified(online_map, surfaces, 1, 1'000'000'000, 1'000'000'000);
    const uint64_t surface_id = surface.surface_id;
    // 正确穿空：射线沿 +Z 穿过 z=0.75 平面与目标体素，量程与掠射角均满足门限。
    require(validate_online_free_ray(surface_id,
                                     Eigen::Vector3d(center.x(), center.y(), 0.0),
                                     Eigen::Vector3d(center.x(), center.y(), 3.0), online_map),
            "穿过目标表面体素与平面的自由射线应通过几何校验");
    // 错格：射线在相邻体素沿 +Z 上行，不经过目标表面编码体素。
    require(!validate_online_free_ray(surface_id,
                                      Eigen::Vector3d(center.x() + 1.0, center.y(), 0.0),
                                      Eigen::Vector3d(center.x() + 1.0, center.y(), 3.0), online_map),
            "未经过目标表面体素的错格射线必须被拒绝");
    // 短量程：端点过近导致扣除遮挡余量后的可穿空量程不足最小净空阈值。
    require(!validate_online_free_ray(surface_id,
                                      Eigen::Vector3d(center.x(), center.y(), 0.0),
                                      Eigen::Vector3d(center.x(), center.y(), 0.55), online_map),
            "量程过短的射线必须被拒绝");
    // 掠射角不足：射线穿过目标体素且平面交点落格，但与法向夹角余弦小于 min_pass_cos(0.20)。
    require(!validate_online_free_ray(surface_id, Eigen::Vector3d(0.6, center.y(), 0.70),
                                      Eigen::Vector3d(1.4, center.y(), 0.82), online_map),
            "掠射角不足的射线必须被拒绝");
    // 未知表面：几何射线本身有效，但目标编号未在在线地图建档。
    const auto unknown_surface = make_online_plane_surface(Eigen::Vector3d(2.75, 0.75, 0.75));
    require(!validate_online_free_ray(
                unknown_surface.surface_id,
                Eigen::Vector3d(unknown_surface.center_W.x(), unknown_surface.center_W.y(), 0.0),
                Eigen::Vector3d(unknown_surface.center_W.x(), unknown_surface.center_W.y(), 3.0),
                online_map),
            "在线地图未建档的表面编号必须被拒绝");
}

// 场景 11（新增）：标定版本不匹配触发后台账本拒收时，Hook 必须走 worker_failed 路径且帧守恒。
// Hook 以 calibration_revision=0 构造并把 0 写入观测帧；内部台账地图默认标定版本为 1，
// 因此 ingest_observation_frame 返回 false 并进入后台故障收口，该帧不得写出也不得补写 UEOF。
void test_calibration_revision_mismatch_worker_failure() {
    TempDir temp_dir;
    const fs::path stream_path = temp_dir.path() / "calibration_reject.umcobs";
    const fs::path summary_path(stream_path.string() + ".summary.json");
    {
        auto hook = std::make_unique<UnifiedObservationPipelineHook>(
            stream_path.string(), /*calibration_revision=*/0);
        VoxelMapManager voxel_map;
        StatesGroup state;
        state.inv_expo_time = 1.0;
        hook->on_post_lio_surfaces(1, 0, 1000000, state, voxel_map, PointCloudXYZI::Ptr());
        hook->on_keyframe_committed(1, 0, 1000000, false, state, voxel_map, nullptr);
        require(wait_until([&] { return hook->worker_failed(); }, std::chrono::seconds(5)),
                "台账标定版本拒收后 worker_failed() 应在 5 秒内变为 true");
        require_eq_u64(hook->frames_observed(), 1, "标定拒收后 frames_observed 应为 1");
        require_eq_u64(hook->frames_enqueued(), 1, "标定拒收后 frames_enqueued 应为 1");
        require_eq_u64(hook->frames_committed(), 0, "标定拒收帧不得写出，frames_committed 应为 0");
        require_eq_u64(hook->frames_rejected_or_failed(), 1,
                       "标定拒收后 frames_rejected_or_failed 应为 1");
        require_eq_u64(hook->frames_observed(),
                       hook->frames_aborted() + hook->frames_rejected_or_failed() +
                           hook->frames_committed(),
                       "标定拒收后 Hook 帧计数必须守恒");
        require(!hook->flush_ok(), "后台故障后 flush_ok() 必须为 false");
        std::string err;
        const bool finalized = hook->finalize(&err);
        require(!finalized, "后台账本拒收时 finalize 必须返回 false");
        require(!err.empty(), "后台账本拒收时 finalize 必须返回非空错误原因");
        require(!hook->flush_ok(), "后台账本拒收 finalize 后 flush_ok() 必须为 false");
        require(hook->worker_failed(), "后台账本拒收 finalize 后 worker_failed() 必须为 true");
        require(hook->summary_ok(), "后台账本拒收 finalize 后摘要仍应原子发布，summary_ok() 应为 true");
        require_stream_failure_summary(summary_path, "标定版本拒收后台故障");
    }
    require_calibration_rejection_summary(summary_path, stream_path, "标定版本拒收");
}

} // 命名空间

// 依次运行全部场景并汇总 PASS/FAIL；任一场景失败返回非零退出码。
int main() {
    const std::pair<const char *, void (*)()> cases[] = {
        {"场景1：旧成功摘要在构造期立即失效", test_stale_success_summary_invalidated_on_construction},
        {"场景2：后台写盘故障注入+队列积压+再提交拒收",
         test_worker_write_failure_injection_and_queue_backlog},
        {"场景3：摘要不可写/原子发布失败 fail-closed", test_summary_unwritable_fails_closed},
        {"场景4：先验曝光冻结与后验视觉块曝光",
         test_exposure_prior_frozen_and_posterior_patch_exposure},
        {"场景5（补充）：关键帧中止守恒与正常收尾", test_aborted_keyframe_conservation},
        {"场景6a：流尾刷新后故障 finalize 传播与摘要落盘",
         test_finalize_propagates_after_footer_failure},
        {"场景6b：观测流关闭前故障 finalize 传播", test_finalize_propagates_before_close_failure},
        {"场景6c：正常路径显式 finalize 成功且幂等", test_explicit_finalize_success_is_idempotent},
        {"场景7：最终摘要发布失败保留进行中摘要",
         test_final_summary_publish_failure_keeps_in_progress_summary},
        {"场景8：max_tracked_retired_ids=16 有界去重与跨代重置（200 表面）",
         test_bounded_retired_tracking_and_generation_reset},
        {"场景9：vk::PinholeCamera d0=0,d1=0.1 去畸变与 OpenCV 参考一致",
         test_pinhole_camera_nonzero_d1_undistortion_matches_opencv},
        {"场景10：validate_online_free_ray 几何门控",
         test_validate_online_free_ray_geometry_gates},
        {"场景11：标定版本不匹配台账拒收后台故障路径",
         test_calibration_revision_mismatch_worker_failure},
    };
    size_t failures = 0;
    for (const auto &item : cases) {
        try {
            item.second();
            std::cout << "[PASS] " << item.first << std::endl;
        } catch (const std::exception &error) {
            ++failures;
            std::cerr << "[FAIL] " << item.first << ": " << error.what() << std::endl;
        }
    }
    if (failures > 0) {
        std::cerr << "失败场景数: " << failures << std::endl;
        return 1;
    }
    std::cout << "全部 " << (sizeof(cases) / sizeof(cases[0])) << " 个真实 Hook 场景通过" << std::endl;
    return 0;
}
