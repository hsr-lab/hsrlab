# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Event terms for HSRLab tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def reset_joint_targets_to_state(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Set every joint's POSITION TARGET to the joint's reset position, for the environments being reset.

    Isaac Lab's reset events write joint STATE (``write_joint_state_to_sim``) and leave ``joint_pos_target``
    untouched, so the previous episode's last command survives into the next episode and the robot drives back
    toward it on the first step. HSRLab found this on PickPlace, where it leaked across the episode boundary hard
    enough to change results: the one-way release freezes the arm's targets, and after a released episode the next
    episode inherited that frozen command. In a 100-episode / 16-env evaluation, which is about six episodes per
    environment, every episode after the first carried it. Measured effect: episodes following a released episode
    scored secure grasp 0.85 / transported 0.78 / success 0.60 under one freeze implementation against 0.61 / 0.46
    / 0.25 under another, while episodes following a non-released one agreed (0.60 / 0.51 / 0.25 vs 0.62 / 0.56 /
    0.37). ``secure_grasp`` latches before any release, so no in-episode mechanism can explain that gap.

    Declare this AFTER the events that write the reset state, so it reads the state they wrote.
    """
    asset = env.scene[asset_cfg.name]
    ids = torch.as_tensor(env_ids, device=env.device, dtype=torch.long)
    q = asset.data.joint_pos.torch[ids]
    asset.set_joint_position_target_index(target=q, env_ids=ids)
    asset.set_joint_velocity_target_index(target=torch.zeros_like(q), env_ids=ids)


def set_joint_position_limits(
    env: ManagerBasedRLEnv,
    env_ids: torch.Tensor | None,
    limits: dict[str, tuple[float, float]],
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> None:
    """Overwrite named joints' position limits with absolute values. Meant for ``mode="startup"``.

    Writes the physics limit AND, through Isaac Lab, ``soft_joint_pos_limits`` -- which is what
    ``JointPositionToLimitsAction(rescale_to_limits=True)`` maps an action onto, read every step. So
    this moves the action envelope and the physical stop together, which is the point: it lets one
    robot's geometry run under the other robot's joint window (benchmark B2c).
    """
    asset = env.scene[asset_cfg.name]
    names = list(limits)
    joint_ids, found = asset.find_joints(names, preserve_order=True)
    if list(found) != names:
        raise ValueError(f"set_joint_position_limits: asked for {names}, the asset resolved {list(found)}")
    ids = torch.arange(env.num_envs, device=env.device) if env_ids is None else env_ids
    values = torch.tensor([limits[n] for n in names], device=env.device, dtype=torch.float32)
    asset.write_joint_position_limit_to_sim_index(
        limits=values.expand(len(ids), -1, -1).contiguous(), joint_ids=joint_ids, env_ids=ids,
        warn_limit_violation=True,
    )
