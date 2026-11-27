# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Command configurations. Config-only imports: resolved before the app launches."""

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

import isaaclab.sim as sim_utils
from isaaclab.envs.mdp.commands.commands_cfg import UniformPoseCommandCfg
from isaaclab.managers import CommandTermCfg
from isaaclab.markers import VisualizationMarkersCfg
from isaaclab.utils.configclass import configclass

if TYPE_CHECKING:
    from .commands import PositionGoalCommand


@configclass
class PositionGoalCommandCfg(UniformPoseCommandCfg):
    """A uniform pose command for a POSITION task, drawn as what the task scores.

    Sampling, the command tensor and every observation and reward that reads it
    are inherited unchanged. Only the debug drawing differs: a translucent sphere
    at the goal whose radius is the success threshold, and a small solid sphere
    on the frame the reward actually measures.

    Isaac Lab's default draws two coordinate frames instead -- one at the goal,
    one on ``body_name`` -- which is wrong for this task twice over. HSR-Reach-v0
    scores position only, so the goal frame's axes show an orientation target
    that does not exist (the palm ends 140-177 degrees away from it while within
    5 cm). And ``body_name`` is ``wrist_roll_link``, because ``hand_palm_link``
    does not survive fixed-joint merging, so the frame drawn on the hand sat
    14.1 cm behind the palm the reward scores. Together they made a policy with
    3 cm palm error look as if it missed every goal.
    """

    class_type: type["PositionGoalCommand"] | str = "hsrlab.mdp.commands:PositionGoalCommand"

    scored_frame_name: str = "ee_frame"
    """FrameTransformer whose first target is the point the reward measures."""

    goal_region_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/goal_region",
        markers={
            "sphere": sim_utils.SphereCfg(
                radius=1.0,  # scaled to the success threshold at draw time
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(1.0, 0.33, 0.08), opacity=0.45),
            )
        },
    )
    scored_point_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/scored_point",
        markers={
            "sphere": sim_utils.SphereCfg(
                radius=0.015,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.12, 0.45, 0.85)),
            )
        },
    )


if TYPE_CHECKING:
    from .commands import PlaceTargetCommand


@configclass
class PlaceTargetCommandCfg(CommandTermCfg):
    """Where a PickPlace object must end up: a point on the table, one per episode.

    Sampled at reset AFTER the object has been placed (the command manager resets
    after the event manager), uniformly in ``x_range`` x ``y_range`` of the
    environment frame, rejecting samples closer than ``min_distance`` to the
    object so that every episode requires a transport. The command is the
    target's position in the environment frame, which for HSRLab's fixed-root
    robot is also the robot root frame.

    Drawn as a translucent disc whose radius is the placement tolerance, for the
    same reason the Reach goal is a sphere: the marker should show exactly what
    the success detector accepts.
    """

    class_type: type["PlaceTargetCommand"] | str = "hsrlab.mdp.commands:PlaceTargetCommand"

    object_name: str = "object"
    x_range: tuple[float, float] = MISSING
    y_range: tuple[float, float] = MISSING
    z: float = MISSING
    """Height of the object's CENTRE when resting on the target."""
    min_distance: float = 0.15
    """Minimum horizontal distance from the object's reset position, metres."""
    tolerance: float = 0.03
    """Placement tolerance drawn by the marker; the success detector reads its own copy."""
    marker_depth: float = 0.023
    """How far below ``z`` to draw the disc: the object's half-height minus 2 mm, so it sits on the table."""

    target_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/place_target",
        markers={
            "disc": sim_utils.CylinderCfg(
                radius=1.0,  # scaled to the tolerance at draw time
                height=0.004,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.75, 0.35), opacity=0.55),
            )
        },
    )


if TYPE_CHECKING:
    from .commands import NavGoalCommand


@configclass
class NavGoalCommandCfg(CommandTermCfg):
    """A base goal pose (x, y, yaw) in the environment frame, one per episode.

    Sampled at reset, after the obstacles have been placed: a random direction
    and a distance in ``distance_range`` from the robot's start, rejecting goals
    closer than ``obstacle_clearance`` to any obstacle centre. Drawn as a disc
    of the position tolerance with an arrow for the goal heading.
    """

    class_type: type["NavGoalCommand"] | str = "hsrlab.mdp.commands:NavGoalCommand"
    asset_name: str = "robot"
    base_joint_names: list[str] = MISSING
    obstacle_names: list[str] = []
    distance_range: tuple[float, float] = (1.5, 3.0)
    yaw_range: tuple[float, float] = (-1.5708, 1.5708)
    """Goal heading, environment frame. Kept within +/-pi/2 because odom_t_joint is a bounded
    revolute at +/-pi: with the start heading also in +/-pi/2, the shortest turn to the goal
    never crosses the joint limit. Relative turns still span the full +/-pi."""
    obstacle_clearance: float = 0.7
    position_tolerance: float = 0.10

    goal_visualizer_cfg: VisualizationMarkersCfg = VisualizationMarkersCfg(
        prim_path="/Visuals/Command/nav_goal",
        markers={
            "disc": sim_utils.CylinderCfg(
                radius=1.0, height=0.01,
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.75, 0.35), opacity=0.55),
            ),
            "arrow": sim_utils.ConeCfg(
                radius=0.04, height=0.25, axis="X",
                visual_material=sim_utils.PreviewSurfaceCfg(diffuse_color=(0.1, 0.55, 0.25)),
            ),
        },
    )
