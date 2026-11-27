# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Command terms. See :class:`hsrlab.mdp.commands_cfg.PositionGoalCommandCfg`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.commands.pose_command import UniformPoseCommand
from isaaclab.managers import CommandTerm
from isaaclab.markers import VisualizationMarkers

if TYPE_CHECKING:
    from .commands_cfg import NavGoalCommandCfg, PlaceTargetCommandCfg, PositionGoalCommandCfg


class PositionGoalCommand(UniformPoseCommand):
    """:class:`UniformPoseCommand` drawn as a goal region and the scored point."""

    cfg: PositionGoalCommandCfg

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "goal_region_visualizer"):
                self.goal_region_visualizer = VisualizationMarkers(self.cfg.goal_region_visualizer_cfg)
                self.scored_point_visualizer = VisualizationMarkers(self.cfg.scored_point_visualizer_cfg)
            self.goal_region_visualizer.set_visibility(True)
            self.scored_point_visualizer.set_visibility(True)
        elif hasattr(self, "goal_region_visualizer"):
            self.goal_region_visualizer.set_visibility(False)
            self.scored_point_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        if not self.robot.is_initialized:
            return
        radius = self.cfg.position_success_threshold or 0.05
        scales = torch.full((self.num_envs, 3), radius, device=self.device)
        self.goal_region_visualizer.visualize(translations=self.pose_command_w[:, :3], scales=scales)
        scored = self._env.scene[self.cfg.scored_frame_name].data.target_pos_w.torch[:, 0, :]
        self.scored_point_visualizer.visualize(translations=scored)


class PlaceTargetCommand(CommandTerm):
    """One placement target per episode, at least ``min_distance`` from the object. See the cfg."""

    cfg: PlaceTargetCommandCfg

    def __init__(self, cfg: PlaceTargetCommandCfg, env):
        super().__init__(cfg, env)
        self._object = env.scene[cfg.object_name]
        self.target_pos_e = torch.zeros(self.num_envs, 3, device=self.device)
        self.target_pos_e[:, 2] = cfg.z
        self.fallback_count = 0
        """Targets that fell back to the farthest candidate (< min_distance). Reported by validation."""

    @property
    def command(self) -> torch.Tensor:
        """Target position in the environment (= robot root) frame. Shape (N, 3)."""
        return self.target_pos_e

    @property
    def target_pos_w(self) -> torch.Tensor:
        return self.target_pos_e + self._env.scene.env_origins

    def _update_metrics(self):
        pass

    def _resample_command(self, env_ids):
        if len(env_ids) == 0:
            return
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        obj_xy = (self._object.data.root_pos_w.torch[env_ids] - self._env.scene.env_origins[env_ids])[:, :2]
        lo = torch.tensor([self.cfg.x_range[0], self.cfg.y_range[0]], device=self.device)
        hi = torch.tensor([self.cfg.x_range[1], self.cfg.y_range[1]], device=self.device)
        # Rejection sampling, keeping the farthest candidate as a fallback. A hard failure is wrong
        # here: with the object at the centre of the box, almost none of it lies >= min_distance away
        # (its corners are only 0.156 m from the centre), so an unlucky draw is expected, not a bug.
        m = len(env_ids)
        best = torch.empty(m, 2, device=self.device)
        best_d = torch.full((m,), -1.0, device=self.device)
        pending = torch.ones(m, dtype=torch.bool, device=self.device)
        for _ in range(64):
            cand = lo + torch.rand(m, 2, device=self.device) * (hi - lo)
            d = torch.norm(cand - obj_xy, dim=1)
            take = pending & ((d >= self.cfg.min_distance) | (d > best_d))
            best[take], best_d[take] = cand[take], d[take]
            pending &= best_d < self.cfg.min_distance
            if not pending.any():
                break
        self.fallback_count += int(pending.sum())
        self.target_pos_e[env_ids, :2] = best
        self.target_pos_e[env_ids, 2] = self.cfg.z
        # Release curriculum (hsrlab.mdp.release_curriculum): an episode that starts from a recorded placed-and-gripped
        # state keeps the target it was recorded against. The event that chose it ran before this reset.
        start = getattr(self._env, "_release_start", None)
        if start is not None and hasattr(self._env, "_release_target_e"):
            sel = env_ids[start[env_ids]]
            if len(sel):
                self.target_pos_e[sel] = self._env._release_target_e[sel]

    def _update_command(self):
        pass

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "target_visualizer"):
                self.target_visualizer = VisualizationMarkers(self.cfg.target_visualizer_cfg)
            self.target_visualizer.set_visibility(True)
        elif hasattr(self, "target_visualizer"):
            self.target_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        pos = self.target_pos_w.clone()
        # Draw the disc on the table surface, under the object's resting centre.
        pos[:, 2] -= self.cfg.marker_depth
        scales = torch.tensor([self.cfg.tolerance, self.cfg.tolerance, 1.0], device=self.device).repeat(self.num_envs, 1)
        self.target_visualizer.visualize(translations=pos, scales=scales)


class NavGoalCommand(CommandTerm):
    """Base goal pose per episode, clear of obstacles. See the cfg."""

    cfg: NavGoalCommandCfg

    def __init__(self, cfg: NavGoalCommandCfg, env):
        super().__init__(cfg, env)
        self._robot = env.scene[cfg.asset_name]
        self._base_ids, _ = self._robot.find_joints(cfg.base_joint_names, preserve_order=True)
        self.goal_e = torch.zeros(self.num_envs, 3, device=self.device)   # x, y, yaw (env frame)
        self.fallback_count = 0

    @property
    def command(self) -> torch.Tensor:
        return self.goal_e

    def _update_metrics(self):
        pass

    def _update_command(self):
        pass

    def base_pose_e(self) -> torch.Tensor:
        """(x, y, yaw) of the base in the environment frame: the odom joints themselves."""
        return self._robot.data.joint_pos.torch[:, self._base_ids]

    def _resample_command(self, env_ids):
        if len(env_ids) == 0:
            return
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        m = len(env_ids)
        start = self.base_pose_e()[env_ids, :2]
        obs_xy = [(self._env.scene[name].data.root_pos_w.torch[env_ids] - self._env.scene.env_origins[env_ids])[:, :2]
                  for name in self.cfg.obstacle_names]
        best = torch.zeros(m, 2, device=self.device)
        best_clear = torch.full((m,), -1.0, device=self.device)
        for _ in range(64):
            ang = torch.rand(m, device=self.device) * 2 * torch.pi
            dist = self.cfg.distance_range[0] + torch.rand(m, device=self.device) * (
                self.cfg.distance_range[1] - self.cfg.distance_range[0])
            cand = start + torch.stack([dist * torch.cos(ang), dist * torch.sin(ang)], dim=1)
            clear = torch.stack([torch.norm(cand - o, dim=1) for o in obs_xy], 1).min(1).values if obs_xy \
                else torch.full((m,), 1e3, device=self.device)
            take = (clear > best_clear) & (best_clear < self.cfg.obstacle_clearance)
            best[take], best_clear[take] = cand[take], clear[take]
            if (best_clear >= self.cfg.obstacle_clearance).all():
                break
        self.fallback_count += int((best_clear < self.cfg.obstacle_clearance).sum())
        self.goal_e[env_ids, :2] = best
        lo, hi = self.cfg.yaw_range
        self.goal_e[env_ids, 2] = lo + torch.rand(m, device=self.device) * (hi - lo)

    def _set_debug_vis_impl(self, debug_vis: bool):
        if debug_vis:
            if not hasattr(self, "goal_visualizer"):
                self.goal_visualizer = VisualizationMarkers(self.cfg.goal_visualizer_cfg)
            self.goal_visualizer.set_visibility(True)
        elif hasattr(self, "goal_visualizer"):
            self.goal_visualizer.set_visibility(False)

    def _debug_vis_callback(self, event):
        from isaaclab.utils.math import quat_from_euler_xyz

        origins = self._env.scene.env_origins
        n = self.num_envs
        pos_disc = torch.cat([self.goal_e[:, :2] + origins[:, :2], torch.full((n, 1), 0.005, device=self.device)], 1)
        yaw = self.goal_e[:, 2]
        pos_arrow = pos_disc + torch.stack([0.15 * torch.cos(yaw), 0.15 * torch.sin(yaw),
                                            torch.full_like(yaw, 0.05)], 1)
        zeros = torch.zeros_like(yaw)
        quat = quat_from_euler_xyz(zeros, zeros, yaw)
        ident = quat_from_euler_xyz(zeros, zeros, zeros)
        scales = torch.cat([torch.tensor([[self.cfg.position_tolerance, self.cfg.position_tolerance, 1.0]],
                                         device=self.device).repeat(n, 1), torch.ones(n, 3, device=self.device)])
        self.goal_visualizer.visualize(
            translations=torch.cat([pos_disc, pos_arrow]), orientations=torch.cat([ident, quat]),
            scales=scales, marker_indices=torch.cat([torch.zeros(n, dtype=torch.long), torch.ones(n, dtype=torch.long)]).to(self.device),
        )
