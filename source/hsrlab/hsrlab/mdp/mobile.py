# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""MobilePickPlace terms: base-frame observations, the navigation stage, base shaping and a workspace boundary.

The manipulation stages (secure grasp, transport, place, release, success)
come unchanged from hsrlab.mdp.pickplace's tracker. This module adds what a
moving base needs:

``navigation_success``
    Before any secure grasp, the object entered the arm's validated dexterous
    box in the BASE frame (the fixed-base PickPlace region) with the base
    slowed below ``ready_speed``. Latched per episode.

Every position the actor sees is expressed in the base frame: with the base
moving, an environment-frame object position would be meaningless to a policy
that has to act from where it stands.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import ManagerTermBase, RewardTermCfg

from .pickplace import tracker as pickplace_tracker
from .rewards import _f

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def _base(env: ManagerBasedRLEnv):
    robot = env.scene["robot"]
    ids = env.cfg.mobile["base_joint_ids_cache"] if "base_joint_ids_cache" in env.cfg.mobile else None
    if ids is None:
        ids = robot.find_joints(env.cfg.mobile["base_joints"], preserve_order=True)[0]
        env.cfg.mobile["base_joint_ids_cache"] = ids
    pose = robot.data.joint_pos.torch[:, ids]
    vel = robot.data.joint_vel.torch[:, ids]
    return pose, vel, torch.cos(pose[:, 2]), torch.sin(pose[:, 2])


def _to_base(env: ManagerBasedRLEnv, p_w: torch.Tensor) -> torch.Tensor:
    """World point -> base frame (x, y rotated by base yaw; z relative to the floor)."""
    pose, _, c, s = _base(env)
    d = p_w - env.scene.env_origins
    dx, dy = d[:, 0] - pose[:, 0], d[:, 1] - pose[:, 1]
    return torch.stack([c * dx + s * dy, -s * dx + c * dy, d[:, 2]], 1)


def _vec_to_base(env: ManagerBasedRLEnv, v_w: torch.Tensor) -> torch.Tensor:
    _, _, c, s = _base(env)
    return torch.stack([c * v_w[:, 0] + s * v_w[:, 1], -s * v_w[:, 0] + c * v_w[:, 1], v_w[:, 2]], 1)


# ---------------------------------------------------------------------------
# Observations
# ---------------------------------------------------------------------------


def object_position_base(env: ManagerBasedRLEnv) -> torch.Tensor:
    """POLICY-VISIBLE: object position in the base frame (head camera + odometry on hardware)."""
    return _to_base(env, _f(env.scene["object"].data.root_pos_w.torch))


def target_position_base(env: ManagerBasedRLEnv) -> torch.Tensor:
    """POLICY-VISIBLE: placement target in the base frame (task specification + localization)."""
    return _to_base(env, env.command_manager.get_term("place_target").target_pos_w)


def object_ee_offset_base(env: ManagerBasedRLEnv) -> torch.Tensor:
    """POLICY-VISIBLE: palm-to-object vector, base-frame axes."""
    obj = _f(env.scene["object"].data.root_pos_w.torch)
    palm = env.scene["ee_frame"].data.target_pos_w.torch[:, 0, :]
    return _vec_to_base(env, obj - palm)


def base_velocity_base(env: ManagerBasedRLEnv) -> torch.Tensor:
    """POLICY-VISIBLE: base (vx, vy, wz) in the base frame, from odometry."""
    _, vel, c, s = _base(env)
    return torch.stack([c * vel[:, 0] + s * vel[:, 1], -s * vel[:, 0] + c * vel[:, 1], vel[:, 2]], 1)


def base_pose_env(env: ManagerBasedRLEnv) -> torch.Tensor:
    """PRIVILEGED: base (x, y, sin yaw, cos yaw), environment frame."""
    pose, _, c, s = _base(env)
    return torch.stack([pose[:, 0], pose[:, 1], s, c], 1)


def mobile_stage_flags(env: ManagerBasedRLEnv) -> torch.Tensor:
    """PRIVILEGED: navigation_success, object in dexterous box now, target in dexterous box now."""
    t = mobile_tracker(env)
    return torch.stack([t.nav_success, t.obj_in_box, t.tgt_in_box], 1).float()


# ---------------------------------------------------------------------------
# Tracker (navigation stage only; manipulation stages live in the PickPlace tracker)
# ---------------------------------------------------------------------------


def mobile_tracker(env: ManagerBasedRLEnv) -> MobileTracker:
    t = getattr(env, "_mobile_tracker", None)
    if t is None:
        t = env._mobile_tracker = MobileTracker(env)
    t.update()
    return t


class MobileTracker:
    def __init__(self, env: ManagerBasedRLEnv):
        self.env = env
        cfg = env.cfg.mobile
        self.box_x = cfg["dexterous_x"]
        self.box_y = cfg["dexterous_y"]
        self.ready_speed = cfg["ready_speed"]
        n, dev = env.num_envs, env.device
        self._last_step = -1
        self.obj_in_box = torch.zeros(n, dtype=torch.bool, device=dev)
        self.tgt_in_box = torch.zeros(n, dtype=torch.bool, device=dev)
        self.nav_success = torch.zeros(n, dtype=torch.bool, device=dev)
        # Why the grasp happened where it did. nav_success is `obj_in_box & slow & ~secure_grasp`, so
        # it can only latch BEFORE a grasp -- which means a policy that grasps while still moving, or
        # from outside the dexterous box, scores nav_success 0 while still succeeding at the task.
        # MobilePickPlace V1 does exactly that: its only working seed has nav_success 0.01 against
        # secure_grasp 0.67, while the two seeds that DO settle correctly never grasp at all
        # (docs/v1_abstract_base.md). These three record which condition the grasp violated, so the
        # question stops being inferred from an anti-correlation.
        self.grasp_base_speed = torch.zeros(n, device=dev)
        self.grasp_obj_in_box = torch.zeros(n, dtype=torch.bool, device=dev)
        self.grasp_seen = torch.zeros(n, dtype=torch.bool, device=dev)
        # For base_approach_progress: last step's object-to-box-centre distance, and a flag for the
        # first step of an episode where no previous distance exists yet.
        self.prev_box_distance = torch.zeros(n, device=dev)
        self.box_distance_unset = torch.ones(n, dtype=torch.bool, device=dev)
        self.base_path = torch.zeros(n, device=dev)
        self._prev_xy = torch.zeros(n, 2, device=dev)
        self._need_init = torch.ones(n, dtype=torch.bool, device=dev)
        # WHERE THE BASE PARKED, against the window it is allowed to park in. The feasible band is
        # narrow and bounded by a terminating penalty: `base_into_table` ends the episode once the
        # footprint overlaps the table, at `base_x > table_x[0] - base_radius`, while the arm needs
        # the object inside `box_x`. For an object at the far end of its strip those two leave about
        # 6 cm of legal base positions (docs/known_issues.md N18). A policy that learns to respect the
        # terminating edge therefore parks short of the only poses from which it can grasp, which is
        # what the measured 0.104 m standoff looks like.
        #
        # Both quantities are minima/maxima over the episode rather than end-of-episode values,
        # because the question is whether the base was EVER in a position to grasp, not where it
        # finished. `min_obj_x_b` is in the BASE frame, so it is directly comparable to `box_x`
        # without reconstructing the table geometry; `max_base_x` is in the environment frame, where
        # the termination lives.
        self.min_obj_x_b = torch.full((n,), float("inf"), device=dev)
        self.max_base_x = torch.full((n,), -float("inf"), device=dev)
        self.last_episode: dict[str, torch.Tensor] = {}

    def _in_box(self, p_b: torch.Tensor) -> torch.Tensor:
        return (p_b[:, 0] >= self.box_x[0]) & (p_b[:, 0] <= self.box_x[1]) & \
               (p_b[:, 1] >= self.box_y[0]) & (p_b[:, 1] <= self.box_y[1])

    def update(self) -> None:
        step = int(getattr(self.env, "common_step_counter", 0))
        if step == self._last_step:
            return
        self._last_step = step
        pose, vel, _, _ = _base(self.env)
        obj_b = object_position_base(self.env)
        self.min_obj_x_b = torch.minimum(self.min_obj_x_b, obj_b[:, 0])
        self.max_base_x = torch.maximum(self.max_base_x, pose[:, 0])
        self.obj_in_box = self._in_box(obj_b)
        self.tgt_in_box = self._in_box(target_position_base(self.env))
        slow = torch.norm(vel[:, :2], dim=1) < self.ready_speed
        pp = pickplace_tracker(self.env)
        self.nav_success |= self.obj_in_box & slow & ~pp.secure_grasp

        # Latch the base's state at the MOMENT the grasp first becomes secure, once per episode.
        newly = pp.secure_grasp & ~self.grasp_seen
        if newly.any():
            self.grasp_base_speed[newly] = torch.norm(vel[newly, :2], dim=1)
            self.grasp_obj_in_box[newly] = self.obj_in_box[newly]
            self.grasp_seen[newly] = True
        init = self._need_init
        if init.any():
            self._prev_xy[init] = pose[init, :2]
            self._need_init[init] = False
        self.base_path += torch.norm(pose[:, :2] - self._prev_xy, dim=1)
        self._prev_xy = pose[:, :2].clone()

    def reset(self, env_ids) -> None:
        ids = torch.as_tensor(env_ids, device=self.env.device, dtype=torch.long)
        fields = {
            "navigation_success": self.nav_success,
            "base_path_length": self.base_path,
            "grasp_base_speed": self.grasp_base_speed,
            "grasp_obj_in_box": self.grasp_obj_in_box,
            "grasp_seen": self.grasp_seen,
            "min_obj_x_b": self.min_obj_x_b,
            "max_base_x": self.max_base_x,
        }
        if not self.last_episode:
            self.last_episode = {k: torch.zeros(self.env.num_envs, dtype=v.dtype, device=self.env.device)
                                 for k, v in fields.items()}
        for k, v in fields.items():
            self.last_episode[k][ids] = v[ids]
        self.nav_success[ids] = False
        self.obj_in_box[ids] = False
        self.tgt_in_box[ids] = False
        self.grasp_base_speed[ids] = 0.0
        self.grasp_obj_in_box[ids] = False
        self.grasp_seen[ids] = False
        self.prev_box_distance[ids] = 0.0
        self.box_distance_unset[ids] = True
        self.base_path[ids] = 0.0
        self._need_init[ids] = True
        self.min_obj_x_b[ids] = float("inf")
        self.max_base_x[ids] = -float("inf")


class mobile_progress(ManagerTermBase):
    """Resets the mobile tracker with the episode and logs ``Metrics/mobile_navigation_success``.

    Must be listed AFTER ``pickplace_progress`` in the rewards config: its reset reads nothing from the
    PickPlace tracker, but its update does, and the reward manager resets and calls terms in order.
    """

    _WINDOW = 1024

    def __init__(self, cfg: RewardTermCfg, env: ManagerBasedRLEnv):
        super().__init__(cfg, env)
        self._hist = torch.zeros(self._WINDOW, device=env.device)
        self._count = self._cursor = 0

    def reset(self, env_ids=None):
        t = mobile_tracker(self._env)
        ids = torch.arange(self._env.num_envs, device=self._env.device) if env_ids is None else \
            torch.as_tensor(env_ids, device=self._env.device, dtype=torch.long)
        started = ids[self._env.episode_length_buf[ids] > 0]
        n = len(started)
        if n:
            idx = (torch.arange(n, device=self._env.device) + self._cursor) % self._WINDOW
            self._hist[idx] = t.nav_success[started].float()
            self._cursor = (self._cursor + n) % self._WINDOW
            self._count = min(self._count + n, self._WINDOW)
            self._env.extras.setdefault("log", {})["Metrics/mobile_navigation_success"] = \
                self._hist[: self._count].mean().item()
        t.reset(ids)

    def __call__(self, env: ManagerBasedRLEnv) -> torch.Tensor:
        return torch.zeros(env.num_envs, device=env.device)


# ---------------------------------------------------------------------------
# Rewards and terminations
# ---------------------------------------------------------------------------


def _box_centre(env):
    c = env.cfg.mobile
    return torch.tensor([sum(c["dexterous_x"]) / 2, sum(c["dexterous_y"]) / 2], device=env.device)


def base_approach_object(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    """Before a secure grasp: bring the object to the centre of the dexterous box, in the base frame."""
    d = torch.norm(object_position_base(env)[:, :2] - _box_centre(env), dim=1)
    return (1.0 - torch.tanh(d / std)) * (~pickplace_tracker(env).secure_grasp).float()


def base_approach_progress(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    """Pay the per-step DECREASE in object-to-box-centre distance, not the distance itself.

    Why this exists. :func:`base_approach_object` is a dense attractor gated only on
    ``~secure_grasp``, so a policy that never grasps collects it for the whole 24 s episode. Measured
    on MobilePickPlace V1 (``docs/v1_abstract_base.md``), seed 42's final per-episode reward is::

        base_approach_coarse  2.575      (86 % of its weight-3.0 ceiling)
        reaching_fine         1.724
        grasped               0.000      <- never grasps, in any of 100 episodes

    against the one scoring seed, which collects only 0.506 from the same term and 16.40 from
    ``placed``. The dead seed found a comfortable optimum: saturate the approach shaping and stop.
    Two of three seeds do this, and they are precisely the seeds that navigate *correctly*.

    This is the same defect class the fixed-base task already fixed once -- holding stopped paying
    after release because a policy was re-picking a placed cube -- and the same one that forced
    ``base_approach_fine`` to weight zero (the ArmFirst arm). A term that should stop once its stage
    is done keeps paying.

    A progress formulation removes the optimum rather than reweighting it. The total available is
    bounded by the initial distance, standing still pays exactly zero, and retreating costs. There is
    no saturation to sit in and no cliff at the box boundary to avoid -- which a gate on
    ``~obj_in_box`` would have created, since entering the box would drop a near-maximal dense reward
    to nothing and so discourage entering it.

    ``std`` normalises the step so the scale is comparable to the dense term it replaces: progress is
    divided by ``std``, making one ``std`` of closure worth 1.0.
    """
    d = torch.norm(object_position_base(env)[:, :2] - _box_centre(env), dim=1)
    t = mobile_tracker(env)
    prev = t.prev_box_distance
    first = t.box_distance_unset
    # On the first step of an episode there is no previous distance, so pay nothing rather than
    # paying the whole initial distance as if it had just been closed.
    progress = torch.where(first, torch.zeros_like(d), (prev - d) / std)
    t.prev_box_distance = d.clone()
    t.box_distance_unset = torch.zeros_like(first)
    return progress * (~pickplace_tracker(env).secure_grasp).float()


def base_carry_to_target(env: ManagerBasedRLEnv, std: float) -> torch.Tensor:
    """While securely held: bring the TARGET to the centre of the dexterous box, in the base frame."""
    d = torch.norm(target_position_base(env)[:, :2] - _box_centre(env), dim=1)
    return (1.0 - torch.tanh(d / std)) * pickplace_tracker(env).secure_now.float()


def base_into_table(env: ManagerBasedRLEnv) -> torch.Tensor:
    """Workspace boundary: the base footprint overlaps the table's floor projection.

    Geometric rather than a contact sensor, because the table is a static collider and PhysX
    contact filtering pairs rigid bodies. Treated as a collision: terminates.
    """
    c = env.cfg.mobile
    pose, _, _, _ = _base(env)
    r = c["base_radius"]
    return (pose[:, 0] + r > c["table_x"][0]) & (pose[:, 0] - r < c["table_x"][1]) & \
           (pose[:, 1] + r > c["table_y"][0]) & (pose[:, 1] - r < c["table_y"][1])


def reset_mobile_base(env: ManagerBasedRLEnv, env_ids: torch.Tensor, joint_names: list[str],
                      x_range: tuple[float, float], y_range: tuple[float, float], yaw_range: tuple[float, float]):
    """Base at a random start pose, at rest."""
    robot = env.scene["robot"]
    ids, _ = robot.find_joints(joint_names, preserve_order=True)
    m = len(env_ids)
    q = robot.data.joint_pos.torch[env_ids].clone()
    qd = robot.data.joint_vel.torch[env_ids].clone()
    for k, (lo, hi) in enumerate((x_range, y_range, yaw_range)):
        q[:, ids[k]] = lo + torch.rand(m, device=env.device) * (hi - lo)
    qd[:, ids] = 0.0
    robot.write_joint_state_to_sim(q, qd, env_ids=env_ids)
    robot.set_joint_position_target_index(target=q[:, ids], joint_ids=ids, env_ids=env_ids)
    robot.set_joint_velocity_target_index(target=torch.zeros(m, 3, device=env.device), joint_ids=ids, env_ids=env_ids)
