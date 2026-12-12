"""在每次离散动作前重查当前测量，并按实际里程反馈推进。"""

from __future__ import annotations

import math

import numpy as np

from embodied_navigation.planning.local_trajectory import next_action


class DiscreteFollower:
    def __init__(self, profile):
        self.profile = profile

    def follow(self, world, sweep, budget, *, goal=None, primitive=None, after_step=None, revalidate=None, guide=None):
        """一次调用只追踪一个目标或指定机动，预测序列在下一帧重新计算。"""
        if goal is not None:
            goal = tuple(float(v) for v in goal)
        taken, traveled = 0, 0.
        reason = "primitive_budget_exhausted"
        while taken < budget:
            pose = world.odometry.T_episode_body
            if not world.odometry.tracking:
                reason = "localization_lost"
                break
            if primitive is None:
                if guide is None:
                    waypoint = goal
                else:
                    waypoint, reason = guide(pose, goal)
                    if waypoint is None:
                        break
                choice = next_action(pose, waypoint, self.profile, sweep)
                if choice.action == "wait":
                    reason = choice.reason
                    break
                action = choice.action
            else:
                action = primitive
                if action not in ("move_forward", "turn_left", "turn_right"):
                    raise ValueError("unsupported discrete action")
                reason = sweep(pose, pose @ self.profile.transform(action), action)
                if reason != "free":
                    break
            command = self.profile.transform(action)
            if revalidate is not None:
                reason = revalidate(pose, pose @ command, action)
                if reason != "free":
                    break
            world.advance(action, command)
            taken += 1
            if after_step is not None:
                after_step()
            if not world.odometry.tracking:
                reason = "localization_lost"
                break
            increment = float(np.linalg.norm(world.odometry.T_episode_body[:3, 3] - pose[:3, 3]))
            traveled += increment
            if action == "move_forward" and increment < self.profile.forward_m * 0.10:
                reason = "no_forward_progress"
                break
            reason = "action_executed"
        residual = math.dist(goal, world.odometry.T_episode_body[:3, 3]) if goal is not None else None
        reached = bool(world.odometry.tracking and residual is not None and residual <= self.profile.goal_radius_m)
        if reached and residual > 1e-6:
            current = world.odometry.T_episode_body
            destination = current.copy()
            destination[:3, 3] = goal
            verdict = sweep(current, destination, "move_forward")
            reached = verdict == "free"
            if not reached:
                reason = verdict
        if reached:
            reason = "waypoint_reached"
        complete = reached or (primitive is not None and taken == budget and reason == "action_executed")
        status = ("completed" if complete else "unknown" if reason.startswith(("unknown", "stale")) or reason == "localization_lost"
                  else "partial_progress" if taken else "blocked")
        return dict(status=status, reason=reason, reached_goal=complete,
                    outcome="waypoint_reached" if reached else status,
                    navigation_outcome="waypoint_reached" if reached else status,
                    requested_goal_xyz=goal, snapped_goal_xyz=None, waypoint_residual_m=residual,
                    remaining_geodesic_m=None, traveled_m=traveled, primitives=taken)
