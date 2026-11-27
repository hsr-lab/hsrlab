# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Gym registration of the six CalArm ids: Physical-v1.1 Reach / Grasp / PickPlace on the robot profile
``hsrb-calibrated-arm-v1`` (HSRLab v0.2.0; ``docs/robot/calibrated_hsrb.md``).

A calibrated ARM, not a calibrated robot: wrist_roll, the gripper and the base are uncalibrated. No Navigation /
MobilePickPlace id (abstract base). Each registration copies its Physical-v1.1 parent's kwargs (rsl_rl and other
agent entry points) and replaces only ``env_cfg_entry_point``; the parents are imported first.
"""

import gymnasium as gym

from .. import physical as _physical  # noqa: F401  (registers the Physical-v1.1 parent ids)

PROFILE = "hsrb-calibrated-arm-v1"

#: CalArm id -> (Physical-v1.1 parent id whose agent is reused, cfg class in calibrated_env_cfg).
CALARM_V1_TASKS = {
    "HSR-Reach-CalArm-v1": ("HSR-Reach-Physical-v1.1", "HSRReachCalArmV1EnvCfg"),
    "HSR-Reach-CalArm-Play-v1": ("HSR-Reach-Physical-Play-v1.1", "HSRReachCalArmV1EnvCfg_PLAY"),
    "HSR-Grasp-CalArm-v1": ("HSR-Grasp-Physical-v1.1", "HSRGraspCalArmV1EnvCfg"),
    "HSR-Grasp-CalArm-Play-v1": ("HSR-Grasp-Physical-Play-v1.1", "HSRGraspCalArmV1EnvCfg_PLAY"),
    "HSR-PickPlace-CalArm-v1": ("HSR-PickPlace-Physical-v1.1", "HSRPickPlaceCalArmV1EnvCfg"),
    "HSR-PickPlace-CalArm-Play-v1": ("HSR-PickPlace-Physical-Play-v1.1", "HSRPickPlaceCalArmV1EnvCfg_PLAY"),
}

for _id, (_parent, _cfg) in CALARM_V1_TASKS.items():
    if _id in gym.registry:
        continue
    _kwargs = dict(gym.registry[_parent].kwargs)
    _kwargs["env_cfg_entry_point"] = f"{__name__}.calibrated_env_cfg:{_cfg}"
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs=_kwargs,
    )
