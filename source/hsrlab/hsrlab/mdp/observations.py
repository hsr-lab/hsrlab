# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Observation terms for HSR tasks.

HSRLab keeps two observation groups from the very first task, not as a later
refactor:

``policy``
    Only what a real HSR can measure about itself -- joint encoders, the
    commanded goal, and the previous action. This is the group a sim-to-real
    policy is allowed to consume.
``privileged``
    Simulator ground truth (exact end-effector pose, exact error). Useful for a
    critic, for diagnostics, and for asymmetric actor-critic training; NEVER
    available on hardware.

Splitting them up front costs nothing and makes the sim-to-real claim checkable:
if a term is in ``policy``, there has to be a sensor behind it.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers import SceneEntityCfg
from isaaclab.utils.math import combine_frame_transforms, subtract_frame_transforms

if TYPE_CHECKING:
    from isaaclab.assets import Articulation
    from isaaclab.envs import ManagerBasedRLEnv
    from isaaclab.sensors import FrameTransformer


def ee_pose_b(
    env: ManagerBasedRLEnv,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """End-effector pose in the robot root frame. Shape (N, 7): xyz + quat XYZW.

    PRIVILEGED. A real HSR can compute this from forward kinematics and its own
    encoders, so it is not strictly unobservable -- but it depends on the
    kinematic model being right, which is one of the things a sim-to-real study
    is meant to test, so HSRLab does not hand it to the policy for free.
    """
    robot: Articulation = env.scene[robot_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    ee_pos_w = ee_frame.data.target_pos_w.torch[..., 0, :]
    ee_quat_w = ee_frame.data.target_quat_w.torch[..., 0, :]
    pos_b, quat_b = subtract_frame_transforms(
        robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, ee_pos_w, ee_quat_w
    )
    return torch.cat([pos_b, quat_b], dim=-1)


def ee_position_error_vec(
    env: ManagerBasedRLEnv,
    command_name: str,
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Vector from the end effector to the commanded position, in the root frame.

    PRIVILEGED. Shape (N, 3).
    """
    robot: Articulation = env.scene[robot_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    command = env.command_manager.get_command(command_name)
    des_pos_w, _ = combine_frame_transforms(
        robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, command[:, :3], command[:, 3:7]
    )
    return des_pos_w - ee_frame.data.target_pos_w.torch[..., 0, :]


def base_pose_2d(
    env: ManagerBasedRLEnv, asset_cfg: SceneEntityCfg = SceneEntityCfg("robot")
) -> torch.Tensor:
    """Base pose ``(x, y, yaw)`` read straight off the odom_x/y/t joints.

    Exact, with no odometry drift, because those joints ARE the base pose in
    this model. Included in the policy group: a real HSR publishes an equivalent
    estimate from wheel odometry and its laser scanner.
    """
    asset: Articulation = env.scene[asset_cfg.name]
    return asset.data.joint_pos.torch[:, asset_cfg.joint_ids]


def object_position_b(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    robot_cfg: SceneEntityCfg = SceneEntityCfg("robot"),
) -> torch.Tensor:
    """Object position in the robot root frame. Shape (N, 3).

    POLICY-VISIBLE. A real HSR estimates this from its head RGB-D camera, so a
    policy that consumes it has a plausible hardware counterpart -- unlike, say,
    the object's exact velocity. HSRLab uses ground truth here because the
    initial benchmark is deliberately not a visual-RL benchmark; swapping in a
    perception estimate later is then a change of one observation term.
    """
    obj = env.scene[object_cfg.name]
    robot: Articulation = env.scene[robot_cfg.name]
    pos_b, _ = subtract_frame_transforms(
        robot.data.root_pos_w.torch, robot.data.root_quat_w.torch, obj.data.root_pos_w.torch
    )
    return pos_b


def object_ee_offset(
    env: ManagerBasedRLEnv,
    object_cfg: SceneEntityCfg = SceneEntityCfg("object"),
    ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame"),
) -> torch.Tensor:
    """Vector from the end effector to the object, in world axes. Shape (N, 3).

    POLICY-VISIBLE, and the single most useful signal for a reach-to-grasp: it
    turns the task from "know where you are and where the object is" into
    "reduce this vector".
    """
    obj = env.scene[object_cfg.name]
    ee_frame: FrameTransformer = env.scene[ee_frame_cfg.name]
    return obj.data.root_pos_w.torch - ee_frame.data.target_pos_w.torch[..., 0, :]


def fingertip_span(
    env: ManagerBasedRLEnv, ee_frame_cfg: SceneEntityCfg = SceneEntityCfg("ee_frame")
) -> torch.Tensor:
    """Distance between the two fingertips. Shape (N, 1).

    POLICY-VISIBLE: it is a function of the gripper's own joint encoders. Given
    as a distance rather than a raw joint angle because the HSR's gripper is an
    underactuated linkage -- the span is what the policy actually needs, and it
    is what transfers to hardware whose linkage geometry differs slightly.
    """
    from .rewards import _pad_positions

    left, right = _pad_positions(env, ee_frame_cfg)
    return torch.norm(left - right, dim=1, keepdim=True)


def finite(data: torch.Tensor, bound: float = 1.0e6) -> torch.Tensor:
    """Observation modifier: replace non-finite values and clamp to ``+/-bound``.

    A last-resort backstop, not a substitute for the state guards. rsl_rl calls
    ``check_nan`` on the policy observation group and raises, so a single NaN in
    one of 512 environments ends a 400-iteration run outright -- which happened
    twice, at iteration 91 both times. The state guards reset a diverging
    environment before its observation is computed; this ensures that a NaN
    arising from a source they do not cover cannot still destroy hours of
    training.

    It is deliberately loud in its effect but silent in the log: an environment
    producing values this large is already being terminated, so a sanitised
    observation is only ever seen for the step in which that happens.
    """
    return torch.nan_to_num(data, nan=0.0, posinf=bound, neginf=-bound).clamp(-bound, bound)


def hand_depth_image(
    env: ManagerBasedRLEnv,
    sensor_cfg: SceneEntityCfg = SceneEntityCfg("hand_depth"),
    min_range: float = 0.07,
    max_range: float = 0.5,
    noise_std: float = 0.002,
    dropout: float = 0.02,
) -> torch.Tensor:
    """Hand depth image as a (N, 1, H, W) tensor in [0, 1], the layout rsl-rl's CNNModel expects.

    Modelled on the Intel RealSense D405 on the HSR's hand: returns outside ``[min_range, max_range]`` are INVALID
    and read 0, as the sensor reports no-data pixels; valid depth maps linearly to ``(d - min) / (max - min)``.
    When the group's corruption is enabled (training), each valid pixel gets Gaussian noise of ``noise_std``
    metres and is dropped to 0 with probability ``dropout``: a stand-in for stereo holes, not a measured model.
    """
    sensor = env.scene.sensors[sensor_cfg.name]
    d = sensor.data.output["distance_to_image_plane"]
    d = torch.as_tensor(d).float()
    if d.dim() == 4:
        d = d[..., 0]
    d = torch.nan_to_num(d, nan=0.0, posinf=0.0, neginf=0.0)
    corrupt = bool(getattr(env.cfg.observations, "depth", None) is not None
                   and env.cfg.observations.depth.enable_corruption)
    if corrupt and noise_std > 0:
        d = d + noise_std * torch.randn_like(d)
    valid = (d >= min_range) & (d <= max_range)
    if corrupt and dropout > 0:
        valid &= torch.rand_like(d) >= dropout
    img = torch.where(valid, (d - min_range) / (max_range - min_range), torch.zeros_like(d))
    return img.unsqueeze(1)
