"""Wave 2C DALIO 退化护栏、子空间止损、视觉补全、本体兜底、细结构保护与 C++17 一致性测试。"""

from __future__ import annotations

from dataclasses import replace
import json
import math
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest

import numpy as np

from embodied_navigation.localization_mapping.fast_livo2_source import (
    FAST_LIVO2_BUILD_PATCHES,
    stage_fast_livo2_source,
)
from embodied_navigation.localization_mapping.midterm_map import (
    DegeneracyGuardConfig,
    FineStructureProtector,
    MidtermSpatialMap,
    RawRayFrame,
    ShadowStepOutput,
    SphericalOccupancyEngine,
    SphericalOccupancyConfig,
    SurfaceElement,
    sensor_profile_preset,
    VisualPatchCandidate,
    dalio_incremental_select,
    fuse_proprio_velocity_fallback,
    project_observable_subspace_update,
    query_covisible_keyframes,
    score_and_select_visual_patches,
)


REPO_ROOT = Path(__file__).resolve().parents[2]


def _plane_jacobians(points: np.ndarray, normals: np.ndarray) -> np.ndarray:
    """构造点到面位姿雅可比 ``[(p x n)^T, n^T]``（旋转前 3 维、平移后 3 维）。"""
    rot = np.cross(points, normals)
    return np.hstack([rot, normals]).astype(np.float64)


def _make_six_wall_room(points_per_wall: int = 120, seed: int = 7) -> tuple[np.ndarray, np.ndarray]:
    """生成 6 墙封闭房间点云及对应单位法向量（全自由度良态可观）。"""
    rng = np.random.default_rng(seed)
    pts_list = []
    nrm_list = []
    walls = [
        (np.array([1.0, 0.0, 0.0]), 0, 3.0),
        (np.array([-1.0, 0.0, 0.0]), 0, -3.0),
        (np.array([0.0, 1.0, 0.0]), 1, 2.5),
        (np.array([0.0, -1.0, 0.0]), 1, -2.5),
        (np.array([0.0, 0.0, 1.0]), 2, 2.0),
        (np.array([0.0, 0.0, -1.0]), 2, -1.5),
    ]
    for normal, axis, coord in walls:
        pts = rng.uniform(-2.0, 2.0, size=(points_per_wall, 3))
        pts[:, axis] = coord
        pts_list.append(pts)
        nrm_list.append(np.tile(normal, (points_per_wall, 1)))
    pts_all = np.vstack(pts_list)
    nrm_all = np.vstack(nrm_list)
    perm = rng.permutation(pts_all.shape[0])
    return pts_all[perm], nrm_all[perm]


def _make_corridor(points_per_plane: int = 120, seed: int = 13) -> tuple[np.ndarray, np.ndarray]:
    """生成沿 +x 方向无限延伸的长走廊（仅地面与左右墙，沿 x 平移不可观）。"""
    rng = np.random.default_rng(seed)
    planes = [
        (np.array([0.0, 0.0, 1.0]), 2, -1.0),
        (np.array([0.0, 1.0, 0.0]), 1, -2.0),
        (np.array([0.0, -1.0, 0.0]), 1, 2.0),
    ]
    pts_list = []
    nrm_list = []
    for normal, axis, coord in planes:
        pts = np.column_stack(
            [
                rng.uniform(-6.0, 6.0, size=points_per_plane),
                rng.uniform(-2.0, 2.0, size=points_per_plane),
                rng.uniform(-1.0, 2.0, size=points_per_plane),
            ]
        )
        pts[:, axis] = coord
        pts_list.append(pts)
        nrm_list.append(np.tile(normal, (points_per_plane, 1)))
    pts_all = np.vstack(pts_list)
    nrm_all = np.vstack(nrm_list)
    perm = rng.permutation(pts_all.shape[0])
    return pts_all[perm], nrm_all[perm]


def _make_surface(
    surface_id: int,
    center: tuple[float, float, float],
    normal: tuple[float, float, float],
    *,
    source_frames: tuple[int, ...] = (1,),
) -> SurfaceElement:
    return SurfaceElement(
        surface_id=surface_id,
        submap_id="default",
        center=np.array(center, dtype=np.float64),
        normal=np.array(normal, dtype=np.float64),
        radius=0.25,
        covariance=np.eye(3, dtype=np.float64) * 1e-4,
        point_count=30,
        source_frames=source_frames,
    )


class TestDalioDegeneracyGuard(unittest.TestCase):
    """验证 Wave 2C 全部核心算法行为与边界条件。"""

    def test_1_well_conditioned_room_early_stops_under_45_percent(self) -> None:
        pts, nrms = _make_six_wall_room(points_per_wall=220, seed=7)
        jac = _plane_jacobians(pts, nrms)
        rng = np.random.default_rng(1)
        true_dx = np.array([0.008, -0.006, 0.011, 0.04, -0.03, 0.02], dtype=np.float64)
        noise = rng.normal(0.0, 1e-4, size=jac.shape[0])
        residuals = -(jac @ true_dx) + noise
        variances = np.full(jac.shape[0], 0.01, dtype=np.float64)
        cfg = DegeneracyGuardConfig(
            scale_l0_m=2.0,
            batch_size=64,
            lambda_early_stop=180.0,
            lambda_degenerate=45.0,
            lambda_recover=65.0,
        )

        mask, analysis = dalio_incremental_select(jac, residuals, variances, cfg)
        ratio = analysis.selected_count / analysis.total_count
        self.assertTrue(analysis.early_stopped)
        self.assertFalse(analysis.is_degenerate)
        self.assertFalse(analysis.is_budget_starved)
        self.assertLess(ratio, 0.45)
        self.assertEqual(int(np.count_nonzero(mask)), analysis.selected_count)
        self.assertEqual(analysis.weak_basis_Uw.shape, (6, 0))

        # 对比早停子集求解与全量求解误差 < 1e-3。
        inv_var = 1.0 / variances
        h_full = (jac[mask].T * inv_var[mask]) @ jac[mask]
        g_full = (jac[mask].T * inv_var[mask]) @ residuals[mask]
        h_all = (jac.T * inv_var) @ jac
        g_all = (jac.T * inv_var) @ residuals
        prior = np.eye(6, dtype=np.float64) * 1e-3

        h_proj, g_proj, dx_sel = project_observable_subspace_update(h_full, g_full, prior, analysis)
        np.testing.assert_allclose(h_proj, h_full)
        np.testing.assert_allclose(g_proj, g_full)
        dx_all = -np.linalg.solve(prior + h_all, g_all)
        self.assertLess(float(np.linalg.norm(dx_sel - dx_all)), 1e-3)

    def test_2_degenerate_corridor_consumes_all_and_suppresses_slide(self) -> None:
        pts, nrms = _make_corridor(points_per_plane=160, seed=13)
        jac = _plane_jacobians(pts, nrms)
        variances = np.full(jac.shape[0], 0.04, dtype=np.float64)
        cfg = DegeneracyGuardConfig(
            scale_l0_m=2.0,
            batch_size=64,
            lambda_early_stop=180.0,
            lambda_degenerate=45.0,
            lambda_recover=65.0,
        )

        mask, analysis = dalio_incremental_select(jac, None, variances, cfg)
        self.assertFalse(analysis.early_stopped)
        self.assertTrue(analysis.is_degenerate)
        self.assertFalse(analysis.is_budget_starved)
        self.assertEqual(analysis.selected_count, analysis.total_count)
        self.assertTrue(bool(mask.all()))

        # 导出只读状态并写入 MidtermSpatialMap。
        status = analysis.to_degeneracy_status(stamp_ns=123456)
        self.assertTrue(status.is_degenerate)
        self.assertGreater(abs(status.weak_direction_odom[0]), 0.99)
        self.assertLess(abs(status.weak_direction_odom[1]), 0.1)
        self.assertLess(abs(status.weak_direction_odom[2]), 0.1)
        m = MidtermSpatialMap()
        m.update_degeneracy_status(status)
        got_status, _ = m.read_observability_snapshot()
        self.assertEqual(got_status, status)

        # 注入沿走廊 x 轴的虚假测量滑移梯度 + 真实可观 y/z 梯度，验证投影压低滑移 > 90%。
        inv_var = 1.0 / variances
        h_pose = (jac.T * inv_var) @ jac
        # 人为加入微小病态数值耦合（模拟实际数值噪声导致沿着弱轴飙升）。
        h_noisy = h_pose + np.diag([0.0, 0.0, 0.0, 0.05, 0.0, 0.0])
        g_pose = np.array([0.0, 0.0, 0.0, -5.0, -10.0, 5.0], dtype=np.float64)
        prior = np.eye(6, dtype=np.float64) * 1.0

        dx_raw = -np.linalg.solve(prior + h_noisy, g_pose)
        _, _, dx_proj = project_observable_subspace_update(h_noisy, g_pose, prior, analysis)
        self.assertGreater(abs(dx_raw[3]), 4.0)
        self.assertLess(abs(dx_proj[3]), 0.1 * abs(dx_raw[3]))

    def test_3_budget_starvation_not_misreported_as_degeneracy(self) -> None:
        pts, nrms = _make_six_wall_room(points_per_wall=200, seed=9)
        jac = _plane_jacobians(pts, nrms)
        variances = np.full(jac.shape[0], 0.01, dtype=np.float64)
        cfg = DegeneracyGuardConfig(
            scale_l0_m=2.0,
            batch_size=8,
            lambda_early_stop=180.0,
            lambda_degenerate=45.0,
            lambda_recover=65.0,
        )
        # 故意把候选预算卡死在极少数点，使得 H_selected 极弱而 H_candidate 极强。
        _, analysis = dalio_incremental_select(jac, None, variances, cfg, max_selected_count=4)
        self.assertTrue(analysis.is_budget_starved)
        self.assertFalse(analysis.is_degenerate)
        self.assertEqual(analysis.weak_basis_Uw.shape, (6, 0))
        cand_min = float(np.linalg.eigvalsh(analysis.H_candidate)[0])
        sel_min = float(analysis.eigenvalues[0])
        self.assertGreater(cand_min, cfg.lambda_degenerate)
        self.assertLess(sel_min, cfg.lambda_degenerate)
        _, limited = dalio_incremental_select(
            jac, None, variances, cfg, max_selected_count=4, compute_full_candidate=False,
        )
        self.assertTrue(limited.is_budget_starved)
        self.assertFalse(limited.is_degenerate)
        np.testing.assert_allclose(limited.H_candidate, analysis.H_candidate)

    def test_last_batch_is_not_an_early_stop(self) -> None:
        """末批达标并未节省判别点，滞回期间也不能用较低的早停线抢停。"""
        cfg = DegeneracyGuardConfig(batch_size=6, scale_l0_m=1., lambda_early_stop=20.)
        rows = np.vstack([np.eye(6), np.eye(6)])
        _, recovered = dalio_incremental_select(rows, None, 0.02, cfg, prev_degenerate=True)
        self.assertFalse(recovered.early_stopped)
        self.assertEqual(recovered.selected_count, 12)
        self.assertFalse(recovered.is_degenerate)

    def test_4_visual_patch_weak_sensitivity_and_blank_wall_rejection(self) -> None:
        pts, nrms = _make_corridor(points_per_plane=120, seed=21)
        cfg = DegeneracyGuardConfig(
            base_visual_budget=4,
            degenerate_visual_budget=8,
            min_patch_quality=0.35,
            min_weak_sensitivity=1e-3,
            spatial_dedup_radius_m=0.35,
        )
        _, analysis = dalio_incremental_select(_plane_jacobians(pts, nrms), None, 0.04, cfg)
        self.assertTrue(analysis.is_degenerate)

        # 门框竖条（对 x 平移高度敏感）vs 地面横条（仅对 y/z 敏感）vs 白墙低质量 Patch。
        doorframe = VisualPatchCandidate(
            patch_id=10,
            position=np.array([2.0, 1.0, 1.0]),
            jacobian_pose=np.array([[0.0, 0.0, 0.0, 12.0, 0.5, 0.0]]),
            variance=0.25,
            quality_score=0.9,
        )
        floor_stripe = VisualPatchCandidate(
            patch_id=20,
            position=np.array([2.0, 0.0, -1.0]),
            jacobian_pose=np.array([[0.0, 0.0, 0.0, 0.0, 15.0, 15.0]]),
            variance=0.25,
            quality_score=0.95,
        )
        dup_doorframe = VisualPatchCandidate(
            patch_id=11,
            position=np.array([2.1, 1.05, 1.0]),  # 距 doorframe < 0.35m，应被空间去重。
            jacobian_pose=np.array([[0.0, 0.0, 0.0, 11.0, 0.4, 0.0]]),
            variance=0.25,
            quality_score=0.88,
        )
        blank_wall = VisualPatchCandidate(
            patch_id=30,
            position=np.array([3.0, -1.0, 1.0]),
            jacobian_pose=np.array([[0.0, 0.0, 0.0, 20.0, 0.0, 0.0]]),
            variance=0.25,
            quality_score=0.12,
        )
        chosen, total_gain = score_and_select_visual_patches(
            [floor_stripe, blank_wall, dup_doorframe, doorframe],
            analysis,
            cfg,
        )
        self.assertEqual([c.patch_id for c in chosen], [10])
        self.assertGreater(total_gain, 100.0)

        # 全为低质量白墙 Patch：必须返回空集且增益为 0。
        empty_chosen, empty_gain = score_and_select_visual_patches(
            [
                VisualPatchCandidate(1, np.zeros(3), np.array([0, 0, 0, 10, 0, 0], dtype=float), 0.1, 0.1),
                VisualPatchCandidate(2, np.ones(3), np.array([0, 0, 0, 10, 0, 0], dtype=float), 0.1, 0.34),
            ],
            analysis,
            cfg,
        )
        self.assertEqual(empty_chosen, ())
        self.assertEqual(empty_gain, 0.0)

    def test_5_dual_degeneracy_proprio_velocity_fallback_only_fills_weak_axis(self) -> None:
        pts, nrms = _make_corridor(points_per_plane=120, seed=31)
        cfg = DegeneracyGuardConfig(proprio_dual_degeneracy_gain_min=5.0)
        _, analysis = dalio_incremental_select(_plane_jacobians(pts, nrms), None, 0.04, cfg)
        self.assertTrue(analysis.is_degenerate)

        h_base = np.diag([200.0, 200.0, 200.0, 0.0, 500.0, 500.0])
        g_base = np.array([1.0, 2.0, 3.0, 0.0, 4.0, 5.0], dtype=np.float64)
        res_v = np.array([-0.5, 9.0, -7.0], dtype=np.float64)
        cov_v = np.diag([0.04, 0.04, 0.04])

        # 视觉增益足够时，不触发本体兜底。
        h_skip, g_skip, fused_skip = fuse_proprio_velocity_fallback(
            h_base, g_base, analysis, visual_weak_gain=8.0,
            proprio_vel_residual_3=res_v, proprio_vel_cov_3x3=cov_v, config=cfg,
        )
        self.assertFalse(fused_skip)
        np.testing.assert_allclose(h_skip, h_base)
        np.testing.assert_allclose(g_skip, g_base)

        # 双退化时，仅补足弱平移 x 轴，绝不扰动 y/z 或旋转轴。
        h_fused, g_fused, fused_ok = fuse_proprio_velocity_fallback(
            h_base, g_base, analysis, visual_weak_gain=0.5,
            proprio_vel_residual_3=res_v, proprio_vel_cov_3x3=cov_v, config=cfg,
        )
        self.assertTrue(fused_ok)
        self.assertAlmostEqual(h_fused[3, 3], 25.0, delta=0.5)
        self.assertAlmostEqual(g_fused[3], -12.5, delta=0.5)
        # 已可观的旋转块及 y/z 平移对角几乎零扰动。
        np.testing.assert_allclose(h_fused[:3, :3], h_base[:3, :3], atol=1e-9)
        np.testing.assert_allclose(np.diag(h_fused)[4:], np.diag(h_base)[4:], atol=1e-2)
        np.testing.assert_allclose(g_fused[:3], g_base[:3], atol=1e-9)
        np.testing.assert_allclose(g_fused[4:], g_base[4:], atol=0.1)

    def test_6_fine_structure_protector_and_anchor_pinning(self) -> None:
        cfg = DegeneracyGuardConfig(fine_voxel_size=0.125, scarce_normal_ratio_max=0.15)
        protector = FineStructureProtector(cfg)
        # 帧 1、2 良态，进入帧 3 退化走廊后必须钉住帧 2。
        self.assertEqual(protector.update_frame_health(1, is_degenerate=False), ())
        self.assertEqual(protector.update_frame_health(2, is_degenerate=False), ())
        pinned = protector.update_frame_health(3, is_degenerate=True)
        self.assertEqual(pinned, (2,))
        # 退化持续时仍保持入口锚点帧 2。
        self.assertEqual(protector.update_frame_health(4, is_degenerate=True), (2,))

        m = MidtermSpatialMap(voxel_size=0.5)
        for fid in (2, 10, 11):
            m.ingest_raw_frame(
                RawRayFrame(
                    frame_id=fid,
                    stamp_ns=fid * 1000,
                    submap_id="default",
                    T_odom_body=np.eye(4),
                    T_body_lidar=np.eye(4),
                    points_lidar=np.zeros((1, 3), dtype=np.float32),
                    ray_origins_lidar=np.zeros(3, dtype=np.float32),
                )
            )
        # 20 个走廊主面（地面 + 左右墙）+ 1 个稀缺门框面（法向沿 x）。
        surfaces = []
        for i in range(10):
            surfaces.append(_make_surface(i + 1, (float(i), 0.0, 0.0), (0.0, 0.0, 1.0), source_frames=(10, 11)))
        for i in range(10):
            surfaces.append(_make_surface(i + 11, (float(i), 2.0, 1.0), (0.0, -1.0, 0.0), source_frames=(10,)))
        doorframe = _make_surface(99, (3.0, 1.8, 1.2), (-1.0, 0.0, 0.0), source_frames=(11,))
        surfaces.append(doorframe)
        for s in surfaces:
            m.upsert_surface(s)

        pts, nrms = _make_corridor(points_per_plane=120, seed=41)
        _, analysis = dalio_incremental_select(_plane_jacobians(pts, nrms), None, 0.04, cfg)
        res = protector.protect_surfaces(surfaces, analysis)
        self.assertIn(99, res.protected_surface_ids)
        self.assertIn(99, res.scarce_surface_ids)
        self.assertIn(99, res.weak_sensitive_surface_ids)
        self.assertEqual(res.pinned_anchor_frame_ids, (2,))
        self.assertGreater(len(res.fine_voxel_keys), 0)

        # 与 query_covisible_keyframes 联动，保证走廊入口锚点帧 2 不被挤出。
        covisible = query_covisible_keyframes(
            m,
            [s.surface_id for s in surfaces],
            max_frames=2,
            pinned_frame_ids=res.pinned_anchor_frame_ids,
        )
        self.assertEqual(covisible[0], 2)

        # 恢复良态后自动解除锚点钉住。
        self.assertEqual(protector.update_frame_health(5, is_degenerate=False), ())

    def test_fine_structure_survival_counts_distinct_observed_keyframes(self) -> None:
        """重复评分、空帧、穿空和回放倒退均不能伪造连续命中。"""
        _, analysis = dalio_incremental_select(_plane_jacobians(*_make_corridor()), None, 0.04, DegeneracyGuardConfig())
        protector = FineStructureProtector()
        protector.update_frame_health(1, is_degenerate=False)
        protector.update_frame_health(2, is_degenerate=True)
        edge = _make_surface(9, (0.0, 1.0, 0.0), (1.0, 0.0, 0.0), source_frames=(2, 2))
        for _ in range(2):
            result = protector.protect_surfaces([edge], analysis, keyframe_id=2)
            self.assertEqual(result.survival_counts, {9: 1})
            self.assertEqual(result.protected_surface_ids, ())
            self.assertEqual(result.pinned_anchor_frame_ids, (1,))
        # 单帧查询不推进时序；末端关键帧编号可能跨越多个普通扫描。
        self.assertEqual(protector.protect_surfaces([edge], analysis).survival_counts, {})
        observed = replace(edge, source_frames=(2, 5), normal=-edge.normal, last_hit_ns=500)
        stable = protector.protect_surfaces([observed], analysis, keyframe_id=5)
        self.assertEqual(stable.survival_counts, {9: 2})
        self.assertEqual(stable.protected_surface_ids, (9,))
        self.assertEqual(stable.fine_voxel_keys, ((0, 8, 0),))
        self.assertEqual(protector.protect_surfaces([observed], analysis, keyframe_id=5), stable)
        pierced = replace(observed, source_frames=(2, 5, 6), last_free_ns=610)
        missing = protector.protect_surfaces([pierced], analysis, keyframe_id=6)
        self.assertEqual(missing.survival_counts, {9: 0})
        self.assertEqual(missing.protected_surface_ids, ())
        for frame_id in (7, 9, 11, 2):
            hit = replace(edge, source_frames=(frame_id,))
            fresh = protector.protect_surfaces([hit], analysis, keyframe_id=frame_id)
            self.assertEqual(fresh.survival_counts, {9: 1})
            if frame_id == 7:
                stale = protector.protect_surfaces([hit], analysis, keyframe_id=8)
                self.assertEqual(stale.survival_counts, {9: 0})
            if frame_id == 9:
                empty = protector.protect_surfaces([], analysis, keyframe_id=10)
                self.assertEqual(empty.survival_counts, {})

    def test_fine_structure_suppresses_moving_and_transient_edges(self) -> None:
        """短暂、缓慢移动、变向及换子图的边缘不得借用门框的生存计数。"""
        _, analysis = dalio_incremental_select(_plane_jacobians(*_make_corridor()), None, 0.04, DegeneracyGuardConfig())
        protector = FineStructureProtector(min_survival_keyframes=3)
        for frame_id in (1, 2, 3):
            static = _make_surface(1, (1.0, 2.0, 0.0), (1.0, 0.0, 0.0), source_frames=(frame_id,))
            moving = replace(static, surface_id=2, center=np.array([0.04 * frame_id, 0.0, 0.0]))
            transient = replace(static, surface_id=10 + frame_id)
            rotated = replace(static, surface_id=3, normal=np.eye(3)[int(frame_id == 2)])
            other = replace(static, surface_id=4, submap_id=str(frame_id))
            result = protector.protect_surfaces(
                [static, moving, transient, rotated, other], analysis, keyframe_id=frame_id,
            )
            self.assertEqual(result.survival_counts[1], frame_id)
            self.assertEqual(result.survival_counts[2], 2 if frame_id == 2 else 1)
            self.assertEqual(result.survival_counts[3], 1)
            self.assertEqual(result.survival_counts[4], 1)
            self.assertEqual(result.protected_surface_ids, (1,) if frame_id == 3 else ())
        self.assertEqual(result.weak_sensitive_surface_ids, (1,))
        self.assertEqual(result.fine_voxel_keys, ((8, 16, 0),))

    def test_relative_spectrum_cancels_population_variance_and_scene_scale(self):
        """复制点、统一缩放方差、改变房间尺度均不能改变全量相对谱。"""
        p, n = _make_six_wall_room()
        cfg = DegeneracyGuardConfig(normalized=True)
        ratios = []
        for size, copies, var in ((1.0, 1, .01), (8.0, 4, 1.0), (0.5, 2, .1)):
            points = np.tile(size * p, (copies, 1))
            rows = _plane_jacobians(points, np.tile(n, (copies, 1)))
            radii = np.linalg.norm(points, axis=1)
            _, analysis = dalio_incremental_select(rows, None, var, cfg, point_ranges_m=radii)
            self.assertAlmostEqual(analysis.scale_l0_m, np.median(radii))
            self.assertTrue(analysis.early_stopped)
            self.assertFalse(analysis.is_degenerate)
            self.assertAlmostEqual(analysis.eigenvalues[0], np.linalg.eigvalsh(analysis.H_candidate)[0], places=8)
            ratios.append(analysis.spectral_ratio)
        np.testing.assert_allclose(ratios, ratios[0], rtol=1e-10)

    def test_smooth_regularizer_retains_gradient_and_is_continuous(self):
        """进入线附近额外精度与斜率平滑归零，弱向梯度和可观轴不丢失。"""
        cfg = DegeneracyGuardConfig(scale_l0_m=1., normalized=True, ratio_enter=.01, prior_strength=.5)
        grad = np.ones(6)
        for fraction in (0., .5, .99999, 1., 1.1):
            h = np.eye(6)
            h[3, 3] = .06 * fraction
            _, result = dalio_incremental_select(np.sqrt(h), None, 1., cfg)
            hp, gp, dx = project_observable_subspace_update(h, grad, np.eye(6), result)
            u = max(0., 1. - fraction)
            self.assertAlmostEqual(hp[3, 3] - h[3, 3], .03 * u**2 * (3 - 2*u), places=12)
            np.testing.assert_array_equal(gp, grad)
            np.testing.assert_array_equal(hp[:3, :3], h[:3, :3])
            self.assertLess(dx[3], 0.)

    def test_dynamic_occlusions_cannot_fake_constraint_along_corridor(self):
        """用多向行人和车辆表面遮挡长廊，剔除已知动态簇和单帧新面元后恢复弱轴。"""
        cfg = DegeneracyGuardConfig(normalized=True)
        points, normals = _make_corridor()
        j = _plane_jacobians(points, normals)
        _, corridor = dalio_incremental_select(j, None, .04, cfg)
        self.assertTrue(corridor.is_degenerate)
        protector = FineStructureProtector(cfg, min_survival_keyframes=2)
        for frame_id in (1, 2):
            hits = [_make_surface(i, (i, 0., 0.), (1., 0., 0.), source_frames=(frame_id,))
                    for i in range(1, 3 + int(frame_id == 2))]
            protector.protect_surfaces(hits, corridor, keyframe_id=frame_id)
        for name, count, scale in (("行人", 60, .25), ("车辆", 120, .8)):
            with self.subTest(name=name):
                p, n = _make_six_wall_room(count)
                p = p * scale + [2., 0., 0.]
                rows = np.vstack((j, _plane_jacobians(p, n)))
                radii = np.linalg.norm(np.vstack((points, p)), axis=1)
                ids = np.r_[np.ones(len(j), int), np.resize([2, 3], len(p))]
                _, naive = dalio_incremental_select(rows, None, .04, cfg, point_ranges_m=radii)
                self.assertFalse(naive.is_degenerate)
                self.assertGreater(naive.eigenvalues[0], naive.onset)
                keep = protector.static_candidate_mask(ids, dynamic_mask=ids == 2)
                selected, fixed = dalio_incremental_select(rows, None, .04, cfg, point_ranges_m=radii,
                                                           static_mask=keep)
                np.testing.assert_array_equal(selected, ids == 1)
                self.assertTrue(fixed.is_degenerate)
                # 走廊沿轴的雅可比严格为零，特征值分解可能残留机器精度量级的正数。
                np.testing.assert_array_equal(fixed.H_candidate[:, 3], np.zeros(6))
                self.assertLess(fixed.eigenvalues[0] / fixed.eigenvalues[-1], np.finfo(float).eps)
                self.assertAlmostEqual(fixed.scale_l0_m, np.median(radii[:len(j)]))
                self.assertFalse(fixed.is_budget_starved)
                self.assertGreater(abs(fixed.weak_basis_Uw[3, 0]), .99999)
        _, empty = dalio_incremental_select(j, None, .04, cfg, static_mask=np.zeros(len(j), bool))
        self.assertEqual(empty.to_degeneracy_status(100).weak_direction_odom, (0., 0., 0.))
        self.assertTrue(empty.is_degenerate)

    def test_static_matches_use_live_lidar_indices_and_confirmed_tracks(self):
        """球面占据产生的当前掩码按匹配源序裁剪，候选轨迹不剔除，已确认轨迹剔除。"""
        store = MidtermSpatialMap()
        store.register_submap("default")
        engine = SphericalOccupancyEngine(
            store, SphericalOccupancyConfig(profile=sensor_profile_preset("os1_32")),
        )
        y, z = np.meshgrid(np.arange(9) * .006, np.arange(-6, 7) * .021)
        rays = np.column_stack((np.ones(y.size), y.ravel(), z.ravel()))
        for i, distance in enumerate((12., 12., 12., 5.)):
            frame = RawRayFrame(i, i * 300_000_000, "default", np.eye(4), np.eye(4),
                                rays * distance, np.zeros(3))
            result = engine.process_frame(frame)
        moving, static = np.flatnonzero(result.dynamic_mask), np.flatnonzero(~result.dynamic_mask)
        self.assertGreater(len(moving), 0)
        self.assertGreaterEqual(len(static), 4)
        protector = FineStructureProtector(DegeneracyGuardConfig(normalized=True))
        _, prior = dalio_incremental_select(np.eye(6), None, 1., protector.config)
        for fid in (1, 2):
            surfaces = [_make_surface(sid, (0., 0., 1.), (0., 0., 1.), source_frames=(fid,))
                        for sid in (1, 2)]
            protector.protect_surfaces(surfaces, prior, keyframe_id=fid)
        # 模拟一个静态墙面上的动态遮挡点、已清退面和未确认目标并存。
        indices = np.array([static[0], moving[-1], static[1], static[2], static[3], moving[0]])
        ids = np.array([1, 1, 1, 2, 3, 1])
        result = replace(result, evicted_surface_ids=(2,))
        confirmed = np.zeros(len(rays), bool)
        confirmed[static[1]] = True
        tracking = ShadowStepOutput(np.ones(len(rays), bool), confirmed, (), 0, 0, 0)
        selected, analysis = protector.select_static_matches(
            np.eye(6), None, 1., segmentation=result, tracking=tracking, point_indices=indices,
            surface_ids=ids, point_ranges_m=np.arange(1., 7.),
        )
        np.testing.assert_array_equal(selected, [True, False, False, False, False, False])
        self.assertTrue(analysis.is_degenerate)
        self.assertEqual(analysis.scale_l0_m, 1.)
        self.assertFalse(result.dynamic_mask[static[1]])
        with self.assertRaisesRegex(ValueError, "同戳"):
            protector.select_static_matches(
                np.eye(6), None, 1., segmentation=result, point_indices=indices, surface_ids=ids,
                tracking=replace(tracking, stamp_ns=result.stamp_ns - 1),
            )
        indices[0] = -1
        with self.assertRaises(ValueError):
            protector.select_static_matches(np.eye(6), None, 1., segmentation=result,
                                            point_indices=indices, surface_ids=ids)

    def test_proprio_residual_rotates_and_marginalizes_before_inversion(self):
        """世界系负 y 轴旋至局部 x 轴，位移信息随时长平方反比变化。"""
        cfg = DegeneracyGuardConfig(normalized=True)
        _, weak = dalio_incremental_select(_plane_jacobians(*_make_corridor()), None, .04, cfg)
        rot = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
        cov = np.array([[.1, .02, 0.], [.02, .04, 0.], [0., 0., .1]])
        for dt in (.1, .2, .5):
            h, g, fused = fuse_proprio_velocity_fallback(
                np.zeros((6, 6)), np.zeros(6), weak, 0., np.array([20., -.5, 7.]), cov, cfg,
                dt_s=dt, rot_target_source=rot)
            self.assertTrue(fused)
            np.testing.assert_allclose(np.diag(h), [0., 0., 0., 25. / dt**2, 0., 0.], atol=1e-9)
            np.testing.assert_allclose(g, [0., 0., 0., 12.5 / dt, 0., 0.], atol=1e-9)

    def test_7_patch_0014_cpp17_eigen_and_projection_parity(self) -> None:
        self.assertIn("0014-degeneracy-subspace-guard.patch", FAST_LIVO2_BUILD_PATCHES)
        vendor_hpp = REPO_ROOT / "third_party/fast_livo2/fast_livo2_core/include/fast_livo2_core/backend/degeneracy_subspace_guard.hpp"
        self.assertFalse(vendor_hpp.exists())

        gxx = shutil.which("g++")
        if gxx is None:
            self.skipTest("当前环境缺少 g++，跳过 C++17 一致性编译测试")

        pts, nrms = _make_corridor(points_per_plane=80, seed=55)
        jac = _plane_jacobians(pts, nrms)
        variances = np.full(jac.shape[0], 0.04, dtype=np.float64)
        cfg = DegeneracyGuardConfig(
            scale_l0_m=2.0,
            batch_size=64,
            lambda_early_stop=180.0,
            lambda_degenerate=45.0,
            lambda_recover=65.0,
        )
        _, py_res = dalio_incremental_select(jac, None, variances, cfg)
        h_pose = (jac.T / variances) @ jac + np.diag([0.0, 0.0, 0.0, 0.05, 0.0, 0.0])
        g_pose = np.array([0.4, -0.3, 0.2, -5.0, -8.0, 4.5], dtype=np.float64)
        prior = np.eye(6, dtype=np.float64) * 1.5
        py_h_proj, py_g_proj, py_dx = project_observable_subspace_update(h_pose, g_pose, prior, py_res)

        with tempfile.TemporaryDirectory() as td:
            staged = stage_fast_livo2_source(REPO_ROOT / "third_party/fast_livo2", Path(td) / "stage")
            inc_dir = staged / "fast_livo2_core/include"
            self.assertTrue((inc_dir / "fast_livo2_core/backend/degeneracy_subspace_guard.hpp").is_file())

            data_file = Path(td) / "input.txt"
            lines = [f"{jac.shape[0]}"]
            for i in range(jac.shape[0]):
                vals = " ".join(f"{v:.17g}" for v in jac[i])
                lines.append(f"{vals} {variances[i]:.17g}")
            lines.append(" ".join(f"{v:.17g}" for v in h_pose.reshape(-1)))
            lines.append(" ".join(f"{v:.17g}" for v in g_pose))
            lines.append(" ".join(f"{v:.17g}" for v in prior.reshape(-1)))
            data_file.write_text("\n".join(lines) + "\n", encoding="utf-8")

            driver = Path(td) / "parity.cpp"
            binary = Path(td) / "parity"
            driver.write_text(
                r"""
#include "fast_livo2_core/backend/degeneracy_subspace_guard.hpp"
#include <cassert>
#include <fstream>
#include <iomanip>
#include <iostream>

int main(int argc, char** argv) {
    assert(argc == 2);
    std::ifstream in(argv[1]);
    std::size_t n = 0;
    in >> n;
    std::vector<fastlivo_backend::Vec6> jacs(n);
    std::vector<double> vars(n);
    for (std::size_t i = 0; i < n; ++i) {
        for (std::size_t c = 0; c < 6; ++c) in >> jacs[i][c];
        in >> vars[i];
    }
    fastlivo_backend::Mat6 H{}, P{};
    fastlivo_backend::Vec6 g{};
    for (std::size_t i = 0; i < 36; ++i) in >> H[i];
    for (std::size_t i = 0; i < 6; ++i) in >> g[i];
    for (std::size_t i = 0; i < 36; ++i) in >> P[i];

    // 验证默认关闭路径不破坏原始逻辑。
    fastlivo_backend::DegeneracyGuardParams off_params;
    assert(!off_params.enabled);
    fastlivo_backend::DalioBatchSelector off_sel(off_params);
    auto off_res = off_sel.select(jacs, vars);
    assert(!off_res.is_degenerate && off_res.selected_count == n);

    fastlivo_backend::DegeneracyGuardParams params;
    params.enabled = true;
    params.scale_l0_m = 2.0;
    params.batch_size = 64;
    params.lambda_early_stop = 180.0;
    params.lambda_degenerate = 45.0;
    params.lambda_recover = 65.0;
    fastlivo_backend::DalioBatchSelector selector(params);
    auto res = selector.select(jacs, vars);

    fastlivo_backend::Mat6 H_proj{};
    fastlivo_backend::Vec6 g_proj{}, dx{};
    bool ok = fastlivo_backend::project_observable_subspace(
        H, g, P, res, params.scale_l0_m, H_proj, g_proj, dx);
    assert(ok);

    std::cout << std::setprecision(17) << "{";
    std::cout << "\"is_degenerate\":" << (res.is_degenerate ? "true" : "false") << ",";
    std::cout << "\"is_budget_starved\":" << (res.is_budget_starved ? "true" : "false") << ",";
    std::cout << "\"early_stopped\":" << (res.early_stopped ? "true" : "false") << ",";
    std::cout << "\"selected_count\":" << res.selected_count << ",";
    std::cout << "\"eigenvalues\":[";
    for (int i = 0; i < 6; ++i) std::cout << (i ? "," : "") << res.eigenvalues[i];
    std::cout << "],\"H_proj\":[";
    for (int i = 0; i < 36; ++i) std::cout << (i ? "," : "") << H_proj[i];
    std::cout << "],\"g_proj\":[";
    for (int i = 0; i < 6; ++i) std::cout << (i ? "," : "") << g_proj[i];
    std::cout << "],\"dx\":[";
    for (int i = 0; i < 6; ++i) std::cout << (i ? "," : "") << dx[i];
    std::cout << "]}\n";
    return 0;
}
""",
                encoding="utf-8",
            )
            subprocess.run(
                [gxx, "-std=c++17", "-O2", "-Wall", "-Wextra", f"-I{inc_dir}", str(driver), "-o", str(binary)],
                check=True,
            )
            proc = subprocess.run([str(binary), str(data_file)], check=True, capture_output=True, text=True)
            cpp_out = json.loads(proc.stdout)

        self.assertEqual(cpp_out["is_degenerate"], py_res.is_degenerate)
        self.assertEqual(cpp_out["is_budget_starved"], py_res.is_budget_starved)
        self.assertEqual(cpp_out["early_stopped"], py_res.early_stopped)
        self.assertEqual(cpp_out["selected_count"], py_res.selected_count)
        np.testing.assert_allclose(cpp_out["eigenvalues"], py_res.eigenvalues, rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(np.array(cpp_out["H_proj"]).reshape(6, 6), py_h_proj, rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(cpp_out["g_proj"], py_g_proj, rtol=1e-6, atol=1e-5)
        np.testing.assert_allclose(cpp_out["dx"], py_dx, rtol=1e-6, atol=1e-5)
        self.assertFalse(vendor_hpp.exists())

    def test_hysteresis_prevents_boundary_chatter(self) -> None:
        # 构造最小特征值恰好在 [lambda_degenerate=45, lambda_recover=65) 之间的测量矩阵。
        # H_w = diag(55, 200, 200, 55, 200, 200) -> 从良态不进入退化，从退化保持退化。
        scale_inv = np.diag([2.0, 2.0, 2.0, 1.0, 1.0, 1.0])
        jac = np.diag([math.sqrt(55.0), math.sqrt(200.0), math.sqrt(200.0), math.sqrt(55.0), math.sqrt(200.0), math.sqrt(200.0)]) @ scale_inv
        cfg = DegeneracyGuardConfig(lambda_degenerate=45.0, lambda_recover=65.0, lambda_early_stop=180.0)
        _, res_from_good = dalio_incremental_select(jac, None, 1.0, cfg, prev_degenerate=False)
        _, res_from_deg = dalio_incremental_select(jac, None, 1.0, cfg, prev_degenerate=True)
        self.assertFalse(res_from_good.is_degenerate)
        self.assertTrue(res_from_deg.is_degenerate)


if __name__ == "__main__":
    unittest.main()
