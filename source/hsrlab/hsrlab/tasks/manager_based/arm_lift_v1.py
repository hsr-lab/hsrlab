"""Reach and Grasp ``-v1`` eval variants: arm_lift held to its real 0.2 m/s (N45 exposure).

The converted asset carries ``physxJoint:maxJointVelocity = 11.459`` for arm_lift -- the vendor's
0.2 m/s on a prismatic joint, converted as if it were rad/s -- and Reach and Grasp set no
``velocity_limit_sim`` of their own (``robots/hsr.py``, "On velocity limits"), so arm_lift is
effectively unlimited in both. These eval-only variants set ``velocity_limit_sim`` to arm_lift = 0.2
with the four revolute joints restated at the asset's own values, so only arm_lift changes. They exist to measure N45's exposure
(internal note n45_reach_grasp_exposure_plan); they are physical-fidelity evaluation variants, not new
benchmark tasks, and the ``-v0`` ids remain the v0.1 canonical tasks.
"""

from __future__ import annotations

from isaaclab.utils.configclass import configclass

from .grasp.grasp_env_cfg import HSRGraspSmoothLateEnvCfg_PLAY
from .reach.reach_env_cfg import HSRReachEnvCfg_PLAY

#: The vendor URDF's arm_lift limit (``hsrb4s.urdf``: ``velocity="0.2"``), in m/s.
ARM_LIFT_VELOCITY_LIMIT = 0.2

#: The full table. A dict naming only arm_lift is NOT "arm_lift and leave the rest": measured
#: 2026-10-31 (internal file probe_arm_lift_speed.py (not released)), Isaac Lab then writes 0.0 to the four revolute
#: joints of the group, freezing them. So the revolute entries are restated at exactly the values the
#: asset gives them (PhysX reads 1.2 / 2.0 / 1.5 / 1.5 on ``-v0``), which the probe checks on ``-v1``.
ARM_VELOCITY_LIMITS_V1 = {
    "arm_lift_joint": ARM_LIFT_VELOCITY_LIMIT,
    "arm_flex_joint": 1.2,
    "arm_roll_joint": 2.0,
    "wrist_flex_joint": 1.5,
    "wrist_roll_joint": 1.5,
}


def limit_arm_lift_only(env_cfg) -> None:
    """Set arm_lift's ``velocity_limit_sim``; refuse if the parent already sets any arm limit."""
    arm = env_cfg.scene.robot.actuators["arm"]
    if arm.velocity_limit_sim is not None:
        raise AssertionError(
            f"the arm actuator already sets velocity_limit_sim={arm.velocity_limit_sim!r}; this variant "
            "assumes the asset's limits are the only ones, as in Reach and Grasp -v0. Use "
            "pickplace.physical_limits_v1 for the speed-limited PickPlace configurations.")
    arm.velocity_limit_sim = dict(ARM_VELOCITY_LIMITS_V1)


@configclass
class HSRReachArmLiftV1EnvCfg_PLAY(HSRReachEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        limit_arm_lift_only(self)


@configclass
class HSRGraspSmoothLateArmLiftV1EnvCfg_PLAY(HSRGraspSmoothLateEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        limit_arm_lift_only(self)
