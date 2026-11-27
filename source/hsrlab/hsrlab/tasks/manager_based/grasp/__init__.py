# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Gym registration for the HSR grasp tasks."""

import gymnasium as gym

from . import agents

gym.register(
    id="HSR-Grasp-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.grasp_env_cfg:HSRGraspEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRGraspPPORunnerCfg",
    },
)

gym.register(
    id="HSR-Grasp-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.grasp_env_cfg:HSRGraspEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRGraspPPORunnerCfg",
    },
)

# Video/figure capture: HSR-Grasp-Play-v0 with a close camera. Same dynamics,
# different viewpoint. Not part of the benchmark.
gym.register(
    id="HSR-Grasp-Demo-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.grasp_env_cfg:HSRGraspEnvCfg_DEMO",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRGraspPPORunnerCfg",
    },
)

# Grasp stabilisation experiment (internal note grasp_stabilization). G0 is HSR-Grasp-v0.
#   G1: action-rate penalty from iteration 0 + privileged, unnormalised critic
#   G2: G1 + low-pass filter on the arm joint targets
#   G3: action-rate penalty only, published critic -- added mid-experiment to separate G1's two changes
#       after G1 and G2 had not learned to lift by iteration ~500 while G0 had by ~300.
for _id, _cfg in (
    ("HSR-Grasp-G1-v0", "HSRGraspSmoothEnvCfg"),
    ("HSR-Grasp-G1-Play-v0", "HSRGraspSmoothEnvCfg_PLAY"),
    ("HSR-Grasp-G2-v0", "HSRGraspSmoothEMAEnvCfg"),
    ("HSR-Grasp-G2-Play-v0", "HSRGraspSmoothEMAEnvCfg_PLAY"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.grasp_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRGraspPrivilegedCriticPPORunnerCfg",
        },
    )

for _id, _cfg in (
    ("HSR-Grasp-G3-v0", "HSRGraspSmoothEnvCfg"),
    ("HSR-Grasp-G3-Play-v0", "HSRGraspSmoothEnvCfg_PLAY"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.grasp_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRGraspPPORunnerCfg",
        },
    )

# G4: G1's reward with the privileged critic WITH normalisation (G1's critic change, split in two).
# G5/G6: smoothing on G4's critic, after the gate evaluation showed G1's penalty did not reduce chatter:
#   G5: action-rate weight raised to -1e-1 at iteration 400; G6: incremental (rate-bounded) arm targets.
for _id, _cfg in (
    ("HSR-Grasp-G4-v0", "HSRGraspSmoothEnvCfg"),
    ("HSR-Grasp-G4-Play-v0", "HSRGraspSmoothEnvCfg_PLAY"),
    ("HSR-Grasp-G5-v0", "HSRGraspSmoothLateEnvCfg"),
    ("HSR-Grasp-G5-Play-v0", "HSRGraspSmoothLateEnvCfg_PLAY"),
    # Sim-to-real (hsrlab.randomization): G5 trained under medium DR; held-out perturbed evaluation of any G5-shaped policy.
    ("HSR-Grasp-G5-DR-v0", "HSRGraspSmoothLateDREnvCfg"),
    ("HSR-Grasp-G5-DR-Play-v0", "HSRGraspSmoothLateEnvCfg_PLAY"),
    ("HSR-Grasp-G5-Perturbed-Play-v0", "HSRGraspSmoothLateEnvCfg_PERTURBED"),
    ("HSR-Grasp-G6-v0", "HSRGraspDeltaEnvCfg"),
    ("HSR-Grasp-G6-Play-v0", "HSRGraspDeltaEnvCfg_PLAY"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.grasp_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRGraspPrivilegedCriticNormPPORunnerCfg",
        },
    )


# ----------------------------------------------------------------------------------------
# HSR-C (hsrc1s) plant variants. Separate module so `grasp_env_cfg.py` stays untouched -- the
# published G5 Grasp baseline is defined in it.
#
# Same agent entry points as their HSR-B parents, deliberately: the robots share every joint
# name, so the observation and action layouts are identical and a frozen HSR-B checkpoint loads
# here with no adapter. That is what makes the robot-swap gap measurement (N22) a measurement
# rather than a port.
# ----------------------------------------------------------------------------------------
for _id, _cfg in (
    ("HSR-Grasp-G5-HSRC-v0", "HSRGraspSmoothLateHSRCEnvCfg"),
    ("HSR-Grasp-G5-HSRC-Play-v0", "HSRGraspSmoothLateHSRCEnvCfg_PLAY"),
    # B2c's off-diagonal cells: one plant's links under the other plant's joint window. Play only.
    ("HSR-Grasp-G5-BGeomCWindow-Play-v0", "HSRGraspSmoothLateBGeomCWindowEnvCfg_PLAY"),
    ("HSR-Grasp-G5-CGeomBWindow-Play-v0", "HSRGraspSmoothLateCGeomBWindowEnvCfg_PLAY"),
    # B2d: body x hand, and HSR-C with HSR-B's hand inertials. Play only; hybrids are never plants.
    ("HSR-Grasp-G5-BBodyCHand-Play-v0", "HSRGraspSmoothLateBBodyCHandEnvCfg_PLAY"),
    ("HSR-Grasp-G5-CBodyBHand-Play-v0", "HSRGraspSmoothLateCBodyBHandEnvCfg_PLAY"),
    ("HSR-Grasp-G5-CBHandInertia-Play-v0", "HSRGraspSmoothLateCBHandInertiaEnvCfg_PLAY"),
    # B2e: HSR-C-v2 (N44 corrected). Play only until a v2 training run is decided.
    ("HSR-Grasp-G5-HSRCv2-Play-v0", "HSRGraspSmoothLateHSRCv2EnvCfg_PLAY"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.hsrc_variants:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRGraspPrivilegedCriticNormPPORunnerCfg",
        },
    )


# N45 exposure: HSR-Grasp-G5-Play-v0 with arm_lift held to its real 0.2 m/s; the revolute joints keep
# the asset's limits. A physical-fidelity EVALUATION variant -- the -v0 id stays the v0.1 task. Used
# for both G5 and the DR (@1998) checkpoints, as -Play-v0 is.
gym.register(
    id="HSR-Grasp-G5-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "hsrlab.tasks.manager_based.arm_lift_v1:HSRGraspSmoothLateArmLiftV1EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRGraspPrivilegedCriticNormPPORunnerCfg",
    },
)
