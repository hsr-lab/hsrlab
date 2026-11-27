# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Env cfgs of the six CalArm ids (HSRLab v0.2.0): each Physical-v1.1 cfg + the robot profile
``hsrb-calibrated-arm-v1`` (``hsrlab.profiles.hsrb_calibrated_arm_v1``), applied at construction.

Nothing else differs from the Physical-v1.1 parent: observations, rewards, terminations, events, scene, domain
randomisation and the agents are the parent's. The parent classes in ``tasks/manager_based/physical/`` are imported,
never edited.
"""

from __future__ import annotations

from isaaclab.utils import configclass

from hsrlab.profiles import hsrb_calibrated_arm_v1 as CALARM
from hsrlab.tasks.manager_based.physical.physical_env_cfg import (
    HSRGraspPhysicalV1_1EnvCfg,
    HSRGraspPhysicalV1_1EnvCfg_PLAY,
    HSRPickPlacePhysicalV1_1EnvCfg,
    HSRPickPlacePhysicalV1_1EnvCfg_PLAY,
    HSRReachPhysicalV1_1EnvCfg,
    HSRReachPhysicalV1_1EnvCfg_PLAY,
)

PROFILE = CALARM.NAME


@configclass
class HSRReachCalArmV1EnvCfg(HSRReachPhysicalV1_1EnvCfg):
    """HSR-Reach-CalArm-v1: HSR-Reach-Physical-v1.1 + hsrb-calibrated-arm-v1."""

    def __post_init__(self):
        super().__post_init__()
        CALARM.apply(self)


@configclass
class HSRReachCalArmV1EnvCfg_PLAY(HSRReachPhysicalV1_1EnvCfg_PLAY):
    """HSR-Reach-CalArm-Play-v1: HSR-Reach-Physical-Play-v1.1 + hsrb-calibrated-arm-v1."""

    def __post_init__(self):
        super().__post_init__()
        CALARM.apply(self)


@configclass
class HSRGraspCalArmV1EnvCfg(HSRGraspPhysicalV1_1EnvCfg):
    """HSR-Grasp-CalArm-v1: HSR-Grasp-Physical-v1.1 + hsrb-calibrated-arm-v1."""

    def __post_init__(self):
        super().__post_init__()
        CALARM.apply(self)


@configclass
class HSRGraspCalArmV1EnvCfg_PLAY(HSRGraspPhysicalV1_1EnvCfg_PLAY):
    """HSR-Grasp-CalArm-Play-v1: HSR-Grasp-Physical-Play-v1.1 + hsrb-calibrated-arm-v1."""

    def __post_init__(self):
        super().__post_init__()
        CALARM.apply(self)


@configclass
class HSRPickPlaceCalArmV1EnvCfg(HSRPickPlacePhysicalV1_1EnvCfg):
    """HSR-PickPlace-CalArm-v1: HSR-PickPlace-Physical-v1.1 + hsrb-calibrated-arm-v1."""

    def __post_init__(self):
        super().__post_init__()
        CALARM.apply(self)


@configclass
class HSRPickPlaceCalArmV1EnvCfg_PLAY(HSRPickPlacePhysicalV1_1EnvCfg_PLAY):
    """HSR-PickPlace-CalArm-Play-v1: HSR-PickPlace-Physical-Play-v1.1 + hsrb-calibrated-arm-v1."""

    def __post_init__(self):
        super().__post_init__()
        CALARM.apply(self)
