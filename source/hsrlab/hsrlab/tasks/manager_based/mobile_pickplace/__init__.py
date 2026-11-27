# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Gym registration for the HSR mobile pick-and-place task."""

import gymnasium as gym

from . import agents

for _id, _cfg in (("HSR-MobilePickPlace-v0", "HSRMobilePickPlaceEnvCfg"),
                  ("HSR-MobilePickPlace-Play-v0", "HSRMobilePickPlaceEnvCfg_PLAY"),
                  # The recipe that unblocked fixed-base PickPlace (internal note pickplace_validation, "B3 unblocked"):
                  # one-way latched release, robot stopped after it, linear descent reward. The plain tasks above
                  # carry no part of it, so training them would reproduce the "grasps, carries, never releases" wall.
                  ("HSR-MobilePickPlace-ReleaseStop-v0", "HSRMobilePickPlaceReleaseStopEnvCfg"),
                  ("HSR-MobilePickPlace-ReleaseStop-Play-v0", "HSRMobilePickPlaceReleaseStopEnvCfg_PLAY"),
                  # Job 145's diagnosis: base_approach_fine is saturated, is 43 % of the post-navigation
                  # return and out-gradients the reach terms 2.6 : 1 against any arm motion that touches the
                  # cube. See mobile_pickplace_env_cfg._drop_base_approach_fine.
                  ("HSR-MobilePickPlace-ReleaseStopArmFirst-v0", "HSRMobilePickPlaceReleaseStopArmFirstEnvCfg"),
                  ("HSR-MobilePickPlace-ReleaseStopArmFirst-Play-v0",
                   "HSRMobilePickPlaceReleaseStopArmFirstEnvCfg_PLAY")):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.mobile_pickplace_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRMobilePickPlacePPORunnerCfg",
        },
    )

# Training-only arm: the ReleaseStop environment with the gripper's open probability floored during sampling.
# Evaluated through HSR-MobilePickPlace-ReleaseStop-Play-v0, so the benchmark samples the network's own probability.
gym.register(
    id="HSR-MobilePickPlace-ReleaseStopFloor-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mobile_pickplace_env_cfg:HSRMobilePickPlaceReleaseStopEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRMobilePickPlaceFloorPPORunnerCfg",
    },
)

# Job 145's single controlled change: the same training arm with base_approach_fine at weight 0.
# Evaluated through HSR-MobilePickPlace-ReleaseStopArmFirst-Play-v0.
gym.register(
    id="HSR-MobilePickPlace-ReleaseStopFloorArmFirst-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mobile_pickplace_env_cfg:HSRMobilePickPlaceReleaseStopArmFirstEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRMobilePickPlaceFloorPPORunnerCfg",
    },
)


# Evaluation of the discrete-gripper (floor-trained) mobile policies: same env as the ArmFirst PLAY config, but the
# agent is the discrete-gripper one the checkpoints were trained with. The tasks above register the older Gaussian
# agent, into which those checkpoints cannot load.
gym.register(
    id="HSR-MobilePickPlace-ArmFirst-EvalPlay-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.mobile_pickplace_env_cfg:HSRMobilePickPlaceReleaseStopArmFirstEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRMobilePickPlaceDiscretePPORunnerCfg",
    },
)


# The fixed-base PickPlace finding ported to the mobile task: the arm's joint targets low-pass
# filtered, nothing else changed against the ArmFirst arm. Trained with the gripper's open
# probability floored; evaluated through the PLAY id below, which samples the network's own
# probability. See mobile_pickplace_env_cfg._ema_arm for why this is worth a run.
gym.register(
    id="HSR-MobilePickPlace-ReleaseStopFloorArmFirstEMA-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":
            f"{__name__}.mobile_pickplace_env_cfg:HSRMobilePickPlaceReleaseStopArmFirstEMAEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRMobilePickPlaceFloorPPORunnerCfg",
    },
)

gym.register(
    id="HSR-MobilePickPlace-ArmFirstEMA-EvalPlay-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point":
            f"{__name__}.mobile_pickplace_env_cfg:HSRMobilePickPlaceReleaseStopArmFirstEMAEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRMobilePickPlaceDiscretePPORunnerCfg",
    },
)


# V2 constrained tier (mobile_pickplace_env_cfg._constrained_base): the real mechanism's command
# mapping on V1's own asset. The PLAY id exists so the FROZEN V1 checkpoints can be evaluated under
# the real mapping with no training -- gate G2a of the V2 programme.
for _id, _cfg, _agent in (
    ("HSR-MobilePickPlace-ConstrainedV2-v0", "HSRMobilePickPlaceConstrainedV2EnvCfg",
     "HSRMobilePickPlaceFloorPPORunnerCfg"),
    ("HSR-MobilePickPlace-ConstrainedV2-EvalPlay-v0", "HSRMobilePickPlaceConstrainedV2EnvCfg_PLAY",
     "HSRMobilePickPlaceDiscretePPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.mobile_pickplace_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
        },
    )


# The approach-shaping trap (mobile_pickplace_env_cfg._progress_base_approach): one controlled change
# against the attractor that captures two V1 seeds in three.
for _id, _cfg, _agent in (
    ("HSR-MobilePickPlace-Progress-v0", "HSRMobilePickPlaceProgressEnvCfg",
     "HSRMobilePickPlaceFloorPPORunnerCfg"),
    ("HSR-MobilePickPlace-Progress-EvalPlay-v0", "HSRMobilePickPlaceProgressEnvCfg_PLAY",
     "HSRMobilePickPlaceDiscretePPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.mobile_pickplace_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
        },
    )


# The two reset events this task never had (mobile_pickplace_env_cfg._add_missing_resets). Leading
# candidate for the "reaches 0.95, grasps 0.00" signature: a hand that starts a closed episode still
# closed cannot satisfy the grasp criterion at all.
for _id, _cfg, _agent in (
    ("HSR-MobilePickPlace-ResetFix-v0", "HSRMobilePickPlaceResetFixEnvCfg",
     "HSRMobilePickPlaceFloorPPORunnerCfg"),
    ("HSR-MobilePickPlace-ResetFix-EvalPlay-v0", "HSRMobilePickPlaceResetFixEnvCfg_PLAY",
     "HSRMobilePickPlaceDiscretePPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.mobile_pickplace_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
        },
    )


# The sustained table press (mobile_pickplace_env_cfg._penalise_table_press). The first quantity
# measured on this task that separates the working seed from the dead ones by an order of magnitude:
# the two seeds that never grasp hold a fingertip loaded against the tabletop for ~91 % of every
# episode (median 2181 and 2159 steps of ~2400), the one that grasps for ~6 % (140).
for _id, _cfg, _agent in (
    ("HSR-MobilePickPlace-NoTablePress-v0", "HSRMobilePickPlaceNoTablePressEnvCfg",
     "HSRMobilePickPlaceFloorPPORunnerCfg"),
    ("HSR-MobilePickPlace-NoTablePress-EvalPlay-v0", "HSRMobilePickPlaceNoTablePressEnvCfg_PLAY",
     "HSRMobilePickPlaceDiscretePPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.mobile_pickplace_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
        },
    )


# ----------------------------------------------------------------------------------------
# MPP-DECIDE (2026-10-10): the uniform-window arm.
#
# The legal base window is 9 cm when the cube sits 0.10 m from the table edge and clips to 6 cm
# at 0.20 m, and the committed object strip spans both -- so the "6 cm window" on record is the
# strip's worst case, not the task. This arm pulls the far end in so the window is a uniform 9 cm.
#
# Decided on hardware evidence: Toyota's own controller declares a 0.05 m arrival tolerance and
# the measured stopping distance is 44 mm at 0.5 m/s, so a 6 cm band with a -300 termination at
# one edge asks for precision this base does not have. the lab hardware record §3, §9.5.
#
# NOT an RL arm yet. Gate G5 stands: >=20 scripted trials must pass before any training runs.
# ----------------------------------------------------------------------------------------
for _id, _cfg, _agent in (
    ("HSR-MobilePickPlace-UniformWindow-v0", "HSRMobilePickPlaceUniformWindowEnvCfg",
     "HSRMobilePickPlaceFloorPPORunnerCfg"),
    ("HSR-MobilePickPlace-UniformWindow-EvalPlay-v0", "HSRMobilePickPlaceUniformWindowEnvCfg_PLAY",
     "HSRMobilePickPlaceDiscretePPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.mobile_pickplace_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
        },
    )
