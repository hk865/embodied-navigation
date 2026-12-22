"""SE(3) pose graph solved by Levenberg-Marquardt on sparse normal equations.

Node poses are ``T_world_body`` (4x4). An edge ``(a, b, T_a_b)`` measures the
pose of node b in node a's frame. Tangent vectors are ordered
``(translation rho, rotation phi)``; 6x6 information matrices use the same
order. Updates are right-multiplied: ``T <- T @ exp(delta)``. The first node
added is held fixed (gauge).

Edge residual: ``e = log(inv(T_a_b) @ inv(T_a) @ T_b)``. Robust edges are
weighted with a Cauchy kernel on the Mahalanobis norm ``s = e^T I e``:
cost ``c^2 log(1 + s / c^2)``, IRLS weight ``1 / (1 + s / c^2)``.
"""

from __future__ import annotations

import numpy as np
import scipy.sparse as sparse
from scipy.sparse.linalg import spsolve

from embodied_navigation.common.geometry.lie import (
    adjoint, hat, project_so3, se3_exp, se3_log, se3_right_jacobian_inv,
)
from embodied_navigation.common.geometry.rigid import inverse_transform as invert, pose_difference, rotation_angle


class PoseGraph:
    def __init__(self, *, cauchy_scale: float = 1.0):
        self.cauchy_scale = cauchy_scale
        self.keys: list = []
        self.index: dict = {}
        self.poses: list[np.ndarray] = []
        self.edges: list[tuple[int, int, np.ndarray, np.ndarray, bool]] = []
        self.gravity_priors: list[tuple[int, np.ndarray, float, bool]] = []
        self.gravity_world: np.ndarray = np.array([0.0, 0.0, 1.0], dtype=np.float64)
        self.plane_clusters: list[tuple[int, np.ndarray, np.ndarray, np.ndarray, float]] = []
        self.z_priors: list[tuple[int, float, float, bool]] = []

    def set_gravity_world(self, up_world: np.ndarray) -> None:
        vec = np.asarray(up_world, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-6 or not np.isfinite(norm):
            raise ValueError("up_world must be a finite non-zero 3-vector")
        self.gravity_world = vec / norm

    def add_node(self, key, T_world_body: np.ndarray) -> None:
        if key in self.index:
            raise ValueError(f"duplicate pose-graph node key: {key!r}")
        self.index[key] = len(self.keys)
        self.keys.append(key)
        self.poses.append(np.array(T_world_body, dtype=np.float64))

    def add_edge(self, a, b, T_a_b: np.ndarray, information: np.ndarray, *, robust: bool = False) -> None:
        self.edges.append((self.index[a], self.index[b], invert(T_a_b), information, robust))

    def add_gravity_prior(self, key, up_body: np.ndarray, sigma_rad: float, *, robust: bool = False) -> None:
        """Constrain node's world-frame up vector ``R_world_body @ up_body`` toward ``+e_z``.

        Leaves translation and world-Z yaw completely unconstrained.
        """
        vec = np.asarray(up_body, dtype=np.float64).reshape(3)
        norm = float(np.linalg.norm(vec))
        if norm <= 1e-6 or not np.isfinite(norm):
            raise ValueError("up_body must be a finite non-zero 3-vector")
        if sigma_rad <= 0.0 or not np.isfinite(sigma_rad):
            raise ValueError(f"sigma_rad must be finite and positive, got {sigma_rad!r}")
        self.gravity_priors.append((self.index[key], vec / norm, 1.0 / (sigma_rad * sigma_rad), robust))

    def add_z_prior(self, key, target_z_m: float, sigma_m: float, *, robust: bool = True) -> None:
        """Softly constrain node's world-frame Z coordinate toward a shared floor slab elevation."""
        target = float(target_z_m)
        sig = float(sigma_m)
        if not np.isfinite(target):
            raise ValueError(f"target_z_m must be finite, got {target_z_m!r}")
        if not np.isfinite(sig) or sig <= 0.0:
            raise ValueError(f"sigma_m must be finite and positive, got {sigma_m!r}")
        self.z_priors.append((self.index[key], target, 1.0 / (sig * sig), robust))

    def pose(self, key) -> np.ndarray:
        return self.poses[self.index[key]].copy()

    def optimize(self, iterations: int = 20, *, use_cpp: bool = True) -> dict:
        """LM iterations; returns robust costs before/after and convergence."""
        if use_cpp:
            from .accel import cpp_optimize_pose_graph

            fast = cpp_optimize_pose_graph(
                self.poses,
                self.edges,
                self.gravity_priors,
                self.z_priors,
                cauchy_scale=self.cauchy_scale,
                iterations=iterations,
                gravity_world=self.gravity_world,
            )
            if fast is not None:
                self.poses, summary = fast
                return summary
        before = cost = self._cost(self.poses)
        if len(self.poses) <= 1 or iterations <= 0:
            return {"converged": True, "iterations": 0, "error_before": before, "error_after": cost}
        damping = 1e-4
        converged = False
        done = 0
        for done in range(1, iterations + 1):
            H, g = self.linearize()
            diag = H.diagonal().copy()
            diag[diag <= 0.0] = 1e-6
            step = spsolve((H + damping * sparse.diags(diag)).tocsc(), -g)
            trial = self._retract(step)
            trial_cost = self._cost(trial)
            if trial_cost < cost:
                self.poses, damping = trial, damping / 10
                converged = cost - trial_cost <= 1e-9 * max(cost, 1e-12) or np.abs(step).max() < 1e-8
                cost = trial_cost
            else:
                damping *= 10
                converged = np.abs(step).max() < 1e-8
            if converged:
                break
        return {"converged": bool(converged), "iterations": done, "error_before": before, "error_after": cost}

    def _residual(self, poses, edge) -> np.ndarray:
        a, b, Z_inv, _, _ = edge
        return se3_log(Z_inv @ invert(poses[a]) @ poses[b])

    def _weight(self, e, information, robust) -> float:
        if not robust:
            return 1.0
        return 1.0 / (1.0 + e @ information @ e / self.cauchy_scale**2)

    def _cost(self, poses) -> float:
        total = 0.0
        c2 = self.cauchy_scale**2
        for edge in self.edges:
            e = self._residual(poses, edge)
            s = e @ edge[3] @ e
            total += c2 * np.log1p(s / c2) if edge[4] else s
        for node_idx, g_body, weight, robust in self.gravity_priors:
            u = poses[node_idx][:3, :3] @ g_body
            e_g = u - self.gravity_world
            s = weight * float(e_g @ e_g)
            total += c2 * np.log1p(s / c2) if robust else s
        for node_idx, target_z, weight, robust in self.z_priors:
            e_z = float(poses[node_idx][2, 3]) - target_z
            s = weight * (e_z * e_z)
            total += c2 * np.log1p(s / c2) if robust else s
        return float(total)

    def linearize(self):
        """在当前节点上形成右扰动正规方程，锚点不占列，节点顺序与加入顺序一致。"""
        return self._normal_equations(self.poses)

    def _normal_equations(self, poses):
        """H and g over the free nodes (all but the first)."""
        size = 6 * (len(poses) - 1)
        rows, cols, values = [], [], []
        g = np.zeros(size)
        c2 = self.cauchy_scale**2
        for edge in self.edges:
            a, b, _, information, robust = edge
            if a == b:
                # 自环边 inv(T_a) @ T_a = I，残差与节点位姿无关，导数恒为零。
                continue
            e = self._residual(poses, edge)
            weighted = self._weight(e, information, robust) * information
            J_r_inv = se3_right_jacobian_inv(e)
            jacobians = {
                a: -(J_r_inv @ adjoint(invert(poses[b]) @ poses[a])),
                b: J_r_inv,
            }
            for i, Ji in jacobians.items():
                if i == 0:
                    continue
                g[6 * (i - 1) : 6 * i] += Ji.T @ weighted @ e
                for j, Jj in jacobians.items():
                    if j == 0:
                        continue
                    block_rows, block_cols = np.meshgrid(
                        np.arange(6 * (i - 1), 6 * i), np.arange(6 * (j - 1), 6 * j), indexing="ij"
                    )
                    rows.append(block_rows.ravel())
                    cols.append(block_cols.ravel())
                    values.append((Ji.T @ weighted @ Jj).ravel())
        for node_idx, g_body, weight, robust in self.gravity_priors:
            if node_idx == 0:
                continue
            R = poses[node_idx][:3, :3]
            u = R @ g_body
            e_g = u - self.gravity_world
            s = weight * float(e_g @ e_g)
            w_eff = (weight / (1.0 + s / c2)) if robust else weight
            # Right perturbation: R exp(phi^) g_b ≈ R (g_b - [g_b]_x phi)
            J_rot = -(R @ hat(g_body))  # (3, 3)
            slot = 6 * (node_idx - 1) + 3
            g[slot : slot + 3] += w_eff * (J_rot.T @ e_g)
            H_rot = w_eff * (J_rot.T @ J_rot)
            br, bc = np.meshgrid(np.arange(slot, slot + 3), np.arange(slot, slot + 3), indexing="ij")
            rows.append(br.ravel())
            cols.append(bc.ravel())
            values.append(H_rot.ravel())
        for node_idx, target_z, weight, robust in self.z_priors:
            if node_idx == 0:
                continue
            e_z = float(poses[node_idx][2, 3]) - target_z
            s = weight * (e_z * e_z)
            w_eff = (weight / (1.0 + s / c2)) if robust else weight
            J_t = poses[node_idx][2, :3]
            slot = 6 * (node_idx - 1)
            g[slot : slot + 3] += (w_eff * e_z) * J_t
            H_t = w_eff * np.outer(J_t, J_t)
            br, bc = np.meshgrid(np.arange(slot, slot + 3), np.arange(slot, slot + 3), indexing="ij")
            rows.append(br.ravel())
            cols.append(bc.ravel())
            values.append(H_t.ravel())
        if not values:
            return sparse.csr_matrix((size, size), dtype=np.float64), g
        H = sparse.coo_matrix(
            (np.concatenate(values), (np.concatenate(rows), np.concatenate(cols))), shape=(size, size)
        )
        return H.tocsr(), g

    def _retract(self, step) -> list[np.ndarray]:
        moved = [self.poses[0]]
        for i, T in enumerate(self.poses[1:]):
            moved.append(T @ se3_exp(step[6 * i : 6 * i + 6]))
        return moved
