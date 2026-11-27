"""PickPlace v1 of the speed-limited configurations: arm_lift held to its real 0.2 m/s (N45).

``VELOCITY_LIMITS_DECLARED`` in ``pickplace_env_cfg`` gives ``arm_lift_joint`` 11.459. That is the
vendor URDF's ``velocity="0.2"`` -- metres per second, on a **prismatic** joint -- passed through the
radians-to-degrees conversion that applies only to revolute joints (0.2 x 180 / pi). Every
``-v0`` configuration that sets ``velocity_limit_sim`` from that table has therefore run with no
effective arm_lift ceiling; the four revolute limits are correct.

The ``-v0`` ids are left exactly as they were, because every result measured on them is recorded
against them (``known_issues.md`` N45). The fix is a plant change, so under the task-version policy
(an internal record §2.2) it is a new version: ``-v1``. Each class here is its ``-v0``
parent with one value changed, and refuses to build if the parent no longer carries the value it
corrects -- a silent double-correction or a parent fix would otherwise go unnoticed.
"""

from __future__ import annotations

from isaaclab.utils.configclass import configclass

from .pickplace_env_cfg import (
    HSRPickPlaceDeployableEnvCfg,
    HSRPickPlaceDeployableEnvCfg_PLAY,
    HSRPickPlaceDeployableStagedEnvCfg,
    HSRPickPlaceDeployableStagedEnvCfg_PLAY,
    HSRPickPlaceEMAVelLimitEnvCfg,
    HSRPickPlaceEMAVelLimitEnvCfg_PLAY,
    HSRPickPlaceFullyDeployableEnvCfg,
    HSRPickPlaceFullyDeployableEnvCfg_PLAY,
)

#: The vendor URDF's arm_lift limit (``hsrb4s.urdf``: ``velocity="0.2"``), in m/s.
ARM_LIFT_VELOCITY_LIMIT = 0.2
#: The value the ``-v0`` table carries: 0.2 m/s read as rad/s and converted to deg/s.
N45_V0_VALUE = 11.459


def use_physical_arm_lift_limit(env_cfg) -> None:
    """Replace the ``-v0`` arm_lift speed limit with the real one. Applied once, after the parent."""
    arm = env_cfg.scene.robot.actuators["arm"]
    limits = dict(arm.velocity_limit_sim)
    got = limits.get("arm_lift_joint")
    if got != N45_V0_VALUE:
        raise AssertionError(
            f"arm_lift_joint velocity_limit_sim is {got!r}, expected the -v0 value {N45_V0_VALUE}. "
            "Either the parent was fixed (then this -v1 class is redundant) or the correction was "
            "applied twice.")
    limits["arm_lift_joint"] = ARM_LIFT_VELOCITY_LIMIT
    arm.velocity_limit_sim = limits


@configclass
class HSRPickPlaceEMAVelLimitV1EnvCfg(HSRPickPlaceEMAVelLimitEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        use_physical_arm_lift_limit(self)


@configclass
class HSRPickPlaceEMAVelLimitV1EnvCfg_PLAY(HSRPickPlaceEMAVelLimitEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        use_physical_arm_lift_limit(self)


@configclass
class HSRPickPlaceDeployableV1EnvCfg(HSRPickPlaceDeployableEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        use_physical_arm_lift_limit(self)


@configclass
class HSRPickPlaceDeployableV1EnvCfg_PLAY(HSRPickPlaceDeployableEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        use_physical_arm_lift_limit(self)


@configclass
class HSRPickPlaceDeployableStagedV1EnvCfg(HSRPickPlaceDeployableStagedEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        use_physical_arm_lift_limit(self)


@configclass
class HSRPickPlaceDeployableStagedV1EnvCfg_PLAY(HSRPickPlaceDeployableStagedEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        use_physical_arm_lift_limit(self)


@configclass
class HSRPickPlaceFullyDeployableV1EnvCfg(HSRPickPlaceFullyDeployableEnvCfg):
    def __post_init__(self):
        super().__post_init__()
        use_physical_arm_lift_limit(self)


@configclass
class HSRPickPlaceFullyDeployableV1EnvCfg_PLAY(HSRPickPlaceFullyDeployableEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        use_physical_arm_lift_limit(self)
