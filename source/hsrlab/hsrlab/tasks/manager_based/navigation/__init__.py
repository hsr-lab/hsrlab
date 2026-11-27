# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Gym registration for the HSR navigation task."""

import gymnasium as gym

from . import agents

for _id, _cfg in (("HSR-Navigation-v0", "HSRNavigationEnvCfg"), ("HSR-Navigation-Play-v0", "HSRNavigationEnvCfg_PLAY")):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.navigation_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRNavigationPPORunnerCfg",
        },
    )


# ----------------------------------------------------------------------------------------
# HSR-C (hsrc1s) plant variants. Separate module so `navigation_env_cfg.py` stays untouched -- the
# published Navigation baseline is defined in it.
#
# Same agent entry points as their HSR-B parents, deliberately: the robots share every joint
# name, so the observation and action layouts are identical and a frozen HSR-B checkpoint loads
# here with no adapter. That is what makes the robot-swap gap measurement (N22) a measurement
# rather than a port.
# ----------------------------------------------------------------------------------------
for _id, _cfg in (
    ("HSR-Navigation-HSRC-v0", "HSRNavigationHSRCEnvCfg"),
    ("HSR-Navigation-HSRC-Play-v0", "HSRNavigationHSRCEnvCfg_PLAY"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.hsrc_variants:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRNavigationPPORunnerCfg",
        },
    )
