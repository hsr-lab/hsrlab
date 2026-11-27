# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Navigation task state, events, observations, rewards and terminations.

As in hsrlab.mdp.pickplace, success is defined once, in a tracker that the
reward, the terminations and the evaluator all read:

``in_tolerance``
    Base within ``position_tolerance`` of the goal position AND within
    ``yaw_tolerance`` of the goal heading.
``stopped``
    Base speed below ``stop_speed`` and yaw rate below ``stop_yaw_rate``.
``success``
    In tolerance and stopped for ``stable_steps`` consecutive control steps.
    Arriving is not enough: a base that sweeps through the goal at speed has
    not navigated to it.
``collided``
    Filtered contact force between ``base_link`` and any obstacle above
    ``collision_force``. Terminates the episode.

Success does not terminate the episode, for the reason measured on PickPlace:
ending on success throws away the reward of staying there, and a discounted
learner then prefers hovering short of the goal.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


@dataclass
class NavCriteria:
    position_tolerance: float = 0.10
    yaw_tolerance: float = 0.15
    stop_speed: float = 0.05
    stop_yaw_rate: float = 0.10
    stable_steps: int = 30
    collision_force: float = 1.0


def _wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def nav_tracker(env: ManagerBasedRLEnv) -> NavTracker:
    t = getattr(env, "_nav_tracker", None)
    if t is None:
        t = env._nav_tracker = NavTracker(env, NavCriteria(**env.cfg.nav_criteria))
    t.update()
    return t


class NavTracker:
    def __init__(self, env: ManagerBasedRLEnv, criteria: NavCriteria, command_name: str = "nav_goal"):
        self.env, self.c, self.command_name = env, criteria, command_name
        n, dev = env.num_envs, env.device
        z = lambda dtype=torch.bool: torch.zeros(n, dtype=dtype, device=dev)  # noqa: E731
        self._last_step = -1
        self.dist, self.yaw_err, self.speed, self.yaw_rate = (z(torch.float32) for _ in range(4))
        self.in_tol, self.stopped, self.collided_now = z(), z(), z()
        self.stop_ctr = z(torch.int32)
        self.success, self.success_new, self.collided, self.reached = z(), z(), z(), z()
        self.success_step = torch.full((n,), -1, dtype=torch.int32, device=dev)
        self.path_len = z(torch.float32)
        self.start_dist = z(torch.float32)
        self.min_clearance = torch.full((n,), 1e3, device=dev)
        self._prev_xy = torch.zeros(n, 2, device=dev)
        self._need_init = torch.ones(n, dtype=torch.bool, device=dev)
        self.last_episode: dict[str, torch.Tensor] = {}

    def update(self) -> None:
        step = int(getattr(self.env, "common_step_counter", 0))
        if step == self._last_step:
            return
        self._last_step = step
        env, c = self.env, self.c
        term = env.command_manager.get_term(self.command_name)
        pose = term.base_pose_e()
        goal = term.goal_e
        robot = env.scene["robot"]
        vel = robot.data.joint_vel.torch[:, term._base_ids]
        self.dist = torch.norm(goal[:, :2] - pose[:, :2], dim=1)
        self.yaw_err = _wrap(goal[:, 2] - pose[:, 2])
        self.speed = torch.norm(vel[:, :2], dim=1)
        self.yaw_rate = vel[:, 2].abs()
        init = self._need_init
        if init.any():
            self._prev_xy[init] = pose[init, :2]
            self.start_dist[init] = self.dist[init]
            self._need_init[init] = False
        self.path_len += torch.norm(pose[:, :2] - self._prev_xy, dim=1)
        self._prev_xy = pose[:, :2].clone()
        self.in_tol = (self.dist < c.position_tolerance) & (self.yaw_err.abs() < c.yaw_tolerance)
        self.reached |= self.dist < c.position_tolerance
        self.stopped = (self.speed < c.stop_speed) & (self.yaw_rate < c.stop_yaw_rate)
        ok = self.in_tol & self.stopped
        self.stop_ctr = torch.where(ok, self.stop_ctr + 1, torch.zeros_like(self.stop_ctr))
        done = self.stop_ctr >= c.stable_steps
        self.success_new = done & ~self.success
        ep_len = getattr(env, "episode_length_buf", None)
        if ep_len is not None:
            self.success_step = torch.where(self.success_new, ep_len.int(), self.success_step)
        self.success |= done
        if "base_contact" in env.scene.keys():
            fm = env.scene["base_contact"].data.force_matrix_w
            fm = fm.torch if hasattr(fm, "torch") else fm
            force = torch.nan_to_num(torch.norm(fm.reshape(fm.shape[0], -1, 3), dim=-1)).max(dim=1).values
            self.collided_now = force > c.collision_force
            self.collided |= self.collided_now
        obs = obstacle_positions_e(env)
        if obs is not None:
            self.min_clearance = torch.minimum(self.min_clearance,
                                               torch.norm(obs - pose[:, None, :2], dim=-1).min(dim=1).values)

    def reset(self, env_ids) -> None:
        ids = torch.as_tensor(env_ids, device=self.env.device, dtype=torch.long)
        fields = {"success": self.success, "reached": self.reached, "collided": self.collided,
                  "final_dist": self.dist, "final_yaw_err": self.yaw_err.abs(), "success_step": self.success_step,
                  "path_len": self.path_len, "start_dist": self.start_dist, "min_clearance": self.min_clearance}
        if not self.last_episode:
            self.last_episode = {k: torch.zeros(self.env.num_envs, dtype=v.dtype, device=self.env.device)
                                 for k, v in fields.items()}
        for k, v in fields.items():
            self.last_episode[k][ids] = v[ids]
        for name in ("success", "success_new", "collided", "reached", "in_tol", "stopped", "collided_now"):
            getattr(self, name)[ids] = False
        self.stop_ctr[ids] = 0
        self.success_step[ids] = -1
        self.path_len[ids] = 0.0
        self.min_clearance[ids] = 1e3
        self._need_init[ids] = True


def obstacle_positions_e(env: ManagerBasedRLEnv) -> torch.Tensor | None:
    names = getattr(env.cfg, "obstacle_names", [])
    if not names:
        return None
    return torch.stack([(env.scene[n].data.root_pos_w.torch - env.scene.env_origins)[:, :2] for n in names], dim=1)


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------


def reset_base_pose(env: ManagerBasedRLEnv, env_ids: torch.Tensor, joint_names: list[str],
                    yaw_range: tuple[float, float] = (-3.14159, 3.14159)):
    """Base at the environment origin with a random heading, at rest."""
    robot = env.scene["robot"]
    ids, _ = robot.find_joints(joint_names, preserve_order=True)
    q = robot.data.joint_pos.torch[env_ids].clone()
    qd = robot.data.joint_vel.torch[env_ids].clone()
    q[:, ids[0]] = 0.0
    q[:, ids[1]] = 0.0
    q[:, ids[2]] = yaw_range[0] + torch.rand(len(env_ids), device=env.device) * (yaw_range[1] - yaw_range[0])
    qd[:, ids] = 0.0
    robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)
    robot.set_joint_velocity_target_index(target=torch.zeros(len(env_ids), 3, device=env.device),
                                          joint_ids=ids, env_ids=env_ids)


def reset_obstacles(env: ManagerBasedRLEnv, env_ids: torch.Tensor, names: list[str], half_extent: float,
                    min_start_distance: float, min_separation: float):
    """Scatter kinematic obstacles in a square around the start, clear of the start and of each other."""
    if len(env_ids) == 0:
        return
    m, dev = len(env_ids), env.device
    placed: list[torch.Tensor] = []
    for name in names:
        best = torch.zeros(m, 2, device=dev)
        ok_mask = torch.zeros(m, dtype=torch.bool, device=dev)
        for _ in range(64):
            cand = (torch.rand(m, 2, device=dev) * 2 - 1) * half_extent
            good = torch.norm(cand, dim=1) >= min_start_distance
            for p in placed:
                good &= torch.norm(cand - p, dim=1) >= min_separation
            take = good & ~ok_mask
            best[take] = cand[take]
            ok_mask |= good
            if ok_mask.all():
                break
        placed.append(best)
        obj = env.scene[name]
        pose = obj.data.default_root_state.torch[env_ids, :7].clone()
        pose[:, :2] = best + env.scene.env_origins[env_ids, :2]
        obj.write_root_pose_to_sim(pose, env_ids=env_ids)


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


def _base_frame(env):
    term = env.command_manager.get_term("nav_goal")
    pose = term.base_pose_e()
    c, s = torch.cos(pose[:, 2]), torch.sin(pose[:, 2])
    return term, pose, c, s


def goal_in_base_frame(env: ManagerBasedRLEnv) -> torch.Tensor:
    """POLICY-VISIBLE: goal (dx, dy) in the base frame, sin and cos of the heading error. Shape (N, 4).

    On hardware this comes from localization against a map, which a real HSR runs.
    """
    term, pose, c, s = _base_frame(env)
    d = term.goal_e[:, :2] - pose[:, :2]
    err = _wrap(term.goal_e[:, 2] - pose[:, 2])
    return torch.stack([c * d[:, 0] + s * d[:, 1], -s * d[:, 0] + c * d[:, 1], torch.sin(err), torch.cos(err)], 1)


def base_velocity_b(env: ManagerBasedRLEnv) -> torch.Tensor:
    """POLICY-VISIBLE: base (vx, vy, wz) in the base frame, from odometry. Shape (N, 3)."""
    term, pose, c, s = _base_frame(env)
    v = env.scene["robot"].data.joint_vel.torch[:, term._base_ids]
    return torch.stack([c * v[:, 0] + s * v[:, 1], -s * v[:, 0] + c * v[:, 1], v[:, 2]], 1)


def obstacles_in_base_frame(env: ManagerBasedRLEnv) -> torch.Tensor:
    """POLICY-VISIBLE: obstacle centres in the base frame, nearest first. Shape (N, 2K).

    Ground truth here. On hardware these are detections from the HSR's base laser
    scanner; swapping in a scan-based estimate is a change of this one term.
    """
    term, pose, c, s = _base_frame(env)
    obs = obstacle_positions_e(env)
    d = obs - pose[:, None, :2]
    xb = c[:, None] * d[..., 0] + s[:, None] * d[..., 1]
    yb = -s[:, None] * d[..., 0] + c[:, None] * d[..., 1]
    rel = torch.stack([xb, yb], dim=-1)
    order = torch.argsort(torch.norm(rel, dim=-1), dim=1)
    rel = torch.gather(rel, 1, order[..., None].expand(-1, -1, 2))
    return rel.reshape(rel.shape[0], -1)


def base_pose_e(env: ManagerBasedRLEnv) -> torch.Tensor:
    """PRIVILEGED: base (x, y, sin yaw, cos yaw) in the environment frame."""
    _, pose, c, s = _base_frame(env)
    return torch.stack([pose[:, 0], pose[:, 1], s, c], 1)


def obstacle_positions_flat(env: ManagerBasedRLEnv) -> torch.Tensor:
    """PRIVILEGED: obstacle centres in the environment frame. Shape (N, 2K)."""
    return obstacle_positions_e(env).reshape(env.num_envs, -1)


def nav_stage_flags(env: ManagerBasedRLEnv) -> torch.Tensor:
    """PRIVILEGED: in_tolerance, stopped, collided_now. Shape (N, 3)."""
    t = nav_tracker(env)
    return torch.stack([t.in_tol, t.stopped, t.collided_now], 1).float()


# ---------------------------------------------------------------------------
# Rewards and terminations
# ---------------------------------------------------------------------------


class nav_progress(ManagerTermBase):
    """One-off success bonus; resets the tracker with the episode and logs stage rates."""

    _WINDOW = 1024

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._hist = torch.zeros(3, self._WINDOW, device=env.device)
        self._count = self._cursor = 0

    def reset(self, env_ids=None):
        t = nav_tracker(self._env)
        ids = torch.arange(self._env.num_envs, device=self._env.device) if env_ids is None else \
            torch.as_tensor(env_ids, device=self._env.device, dtype=torch.long)
        started = ids[self._env.episode_length_buf[ids] > 0]
        n = len(started)
        if n:
            idx = (torch.arange(n, device=self._env.device) + self._cursor) % self._WINDOW
            for k, name in enumerate(("reached", "success", "collided")):
                self._hist[k, idx] = getattr(t, name)[started].float()
            self._cursor = (self._cursor + n) % self._WINDOW
            self._count = min(self._count + n, self._WINDOW)
            log = self._env.extras.setdefault("log", {})
            for k, name in enumerate(("reached", "success", "collided")):
                log[f"Metrics/nav_{name}"] = self._hist[k, : self._count].mean().item()
        t.reset(ids)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        return nav_tracker(env).success_new.float()


def nav_distance(env: ManagerBasedRLEnv) -> torch.Tensor:
    return nav_tracker(env).dist


def nav_distance_tanh(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    return 1.0 - torch.tanh(nav_tracker(env).dist / std)


def nav_heading_near_goal(env: ManagerBasedRLEnv, std: float, radius: float) -> torch.Tensor:
    t = nav_tracker(env)
    return (1.0 - torch.tanh(t.yaw_err.abs() / std)) * (t.dist < radius).float()


def nav_stopped_at_goal(env: ManagerBasedRLEnv) -> torch.Tensor:
    t = nav_tracker(env)
    return (t.in_tol & t.stopped).float()


def nav_obstacle_proximity(env: ManagerBasedRLEnv, radius: float) -> torch.Tensor:
    """How far inside ``radius`` of the nearest obstacle centre the base is, in [0, 1]."""
    _, pose, _, _ = _base_frame(env)
    obs = obstacle_positions_e(env)
    d = torch.norm(obs - pose[:, None, :2], dim=-1).min(dim=1).values
    return ((radius - d) / radius).clamp(0.0, 1.0)


def nav_collision(env: ManagerBasedRLEnv) -> torch.Tensor:
    return nav_tracker(env).collided_now
