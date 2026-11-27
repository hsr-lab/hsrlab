# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Termination terms for HSR tasks."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg

if TYPE_CHECKING:
    from isaaclab.envs import ManagerBasedRLEnv


def root_pos_out_of_range(
    env: ManagerBasedRLEnv,
    max_distance: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """True when the asset is further than ``max_distance`` from its env origin.

    Complements a height-based drop check, which only catches things that fall.
    A light object struck by a fast gripper can be launched sideways or upward,
    and the episode then continues with the object receding out of the scene.
    """
    asset = env.scene[asset_cfg.name]
    offset = asset.data.root_pos_w.torch - env.scene.env_origins
    return torch.norm(offset, dim=1) > max_distance


def robot_state_unstable(
    env: ManagerBasedRLEnv,
    max_velocity: float,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Terminate when the articulation is numerically unstable OR already broken.

    Isaac Lab's stock :func:`joint_vel_out_of_manual_limit` tests
    ``abs(v) > max_velocity``. For ``v = NaN`` that comparison is **False**, so
    the moment a joint state goes non-finite the guard stops firing and the NaN
    survives every subsequent step. Measured: a 512-env Grasp run kept
    ``robot_diverged`` pinned at 0.0039 while the ``joint_vel`` penalty climbed
    through -1.4e19, and training died on a NaN observation regardless.

    Two scopes, deliberately different:

    * the **velocity threshold** applies only to ``asset_cfg.joint_ids``, because
      the free-spinning wheels and casters reach 189 rad/s in normal operation
      and a threshold over them fires on 44% of episodes;
    * the **finiteness check** applies to EVERY joint and to the root pose,
      because a NaN anywhere in the articulation propagates through the solve
      into body poses and hence into observations. Scoping this check to the
      driven joints was the reason a second run still died on a NaN
      observation: the guard could not see the joints it had excluded.

    Ordering works in our favour: ManagerBasedRLEnv computes terminations, then
    rewards, then resets, and only then observations -- so an environment caught
    here is reset before its state can reach the policy.
    """
    asset = env.scene[asset_cfg.name]
    vel_all = asset.data.joint_vel.torch
    pos_all = asset.data.joint_pos.torch
    non_finite = ~torch.isfinite(vel_all).all(dim=1) | ~torch.isfinite(pos_all).all(dim=1)
    non_finite |= ~torch.isfinite(asset.data.root_pos_w.torch).all(dim=1)
    non_finite |= ~torch.isfinite(asset.data.root_quat_w.torch).all(dim=1)
    too_fast = (vel_all[:, asset_cfg.joint_ids].abs() > max_velocity).any(dim=1)
    return non_finite | too_fast


def object_state_unstable(
    env: ManagerBasedRLEnv,
    asset_cfg: SceneEntityCfg = SceneEntityCfg("object"),
) -> torch.Tensor:
    """Terminate when a rigid object's own state goes non-finite.

    The robot guard cannot see this. Grasp observations include the object's
    position in the robot frame, so a NaN in the cube reaches the policy just as
    surely as a NaN in a joint.
    """
    obj = env.scene[asset_cfg.name]
    bad = ~torch.isfinite(obj.data.root_pos_w.torch).all(dim=1)
    bad |= ~torch.isfinite(obj.data.root_quat_w.torch).all(dim=1)
    bad |= ~torch.isfinite(obj.data.root_lin_vel_w.torch).all(dim=1)
    return bad
