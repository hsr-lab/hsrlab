# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Gym registration for the HSR reach tasks."""

import gymnasium as gym

from . import agents

##
# Register Gym environments.
##

gym.register(
    id="HSR-Reach-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:HSRReachEnvCfg",
        # NOTE the key names. Isaac Lab's trainers default to
        # `--agent rsl_rl_cfg_entry_point`, and the rsl_rl entry point is a
        # Python "module:Class" reference while every other library's is a
        # "package:file.yaml" reference. The project template that scaffolded
        # this repo emits `rsl_rl_PPO_cfg_entry_point` pointing at a module
        # named `rsl_rl_PPO_cfg`, while writing the file out in lowercase --
        # so a task registered its way fails at train time with a missing
        # config. These keys are the ones the trainer actually looks up.
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRReachPPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)

gym.register(
    id="HSR-Reach-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:HSRReachEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRReachPPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)


# Diagnostic variant: identical to HSR-Reach-v0 with the reward-weight curriculum
# removed. Exists to test whether the 10x action_rate/joint_vel penalty increase
# at iteration 333 drives the late collapse documented in an internal record.
# Not part of the benchmark.
gym.register(
    id="HSR-Reach-NoCurriculum-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:HSRReachNoCurriculumEnvCfg",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRReachPPORunnerCfg",
    },
)



# Diagnostic variant: the stock HSR-Reach-v0 environment with the critic
# restricted to the `policy` observation group -- what every run before
# 2026-09-08 did unintentionally, because `obs_groups` was never declared.
# Kept so the privileged-critic A/B is reproducible and so the published
# 0.6967 +/- 0.0611 baseline remains explicable. Not part of the benchmark.
gym.register(
    id="HSR-Reach-PolicyOnlyCritic-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:HSRReachEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:HSRReachPolicyOnlyCriticPPORunnerCfg"
        ),
    },
)

# Its evaluation counterpart. Needed, not merely symmetrical: scripts/evaluate.py
# and internal file diagnose_critic.py (not released) rebuild the runner from the TASK's registered
# agent config before loading a checkpoint, so evaluating a policy-only-critic
# checkpoint against HSR-Reach-Play-v0 -- which now builds a 32-D critic --
# dies in `load_state_dict` on a shape mismatch with the stored 22-D one.
gym.register(
    id="HSR-Reach-PolicyOnlyCritic-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:HSRReachEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:HSRReachPolicyOnlyCriticPPORunnerCfg"
        ),
    },
)

# Diagnostic variant: observation normalisation disabled on both networks. Tests
# whether the non-stationary input transform drives the late unlearning -- the
# last untested candidate, and the only one left after the critic was repaired
# and made no difference. See HSRReachNoObsNormPPORunnerCfg for the measured
# drift that motivates it. Not part of the benchmark.
gym.register(
    id="HSR-Reach-NoObsNorm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:HSRReachEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:HSRReachNoObsNormPPORunnerCfg"
        ),
    },
)

# Its evaluation counterpart. With obs_normalization=False the model carries an
# Identity in place of the EmpiricalNormalization buffers, so a checkpoint from
# this variant cannot be loaded into a runner built from the shipped config.
gym.register(
    id="HSR-Reach-NoObsNorm-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:HSRReachEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:HSRReachNoObsNormPPORunnerCfg"
        ),
    },
)

# Diagnostic variant: observation normalisation off on the actor, on for the
# critic. Splits the obs-normalisation result, which was measured with both
# disabled at once. Not part of the benchmark.
gym.register(
    id="HSR-Reach-ActorNoObsNorm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:HSRReachEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:HSRReachActorNoObsNormPPORunnerCfg"
        ),
    },
)

gym.register(
    id="HSR-Reach-ActorNoObsNorm-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:HSRReachEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:HSRReachActorNoObsNormPPORunnerCfg"
        ),
    },
)

# Diagnostic variant: anchors `wrist_roll_joint` -- the one arm-chain joint that
# barely translates the end effector (a 12 mm radius circle), and the one that drifts
# furthest -- to its default. Asks whether the late unlearning starts as a random
# walk through the reward's null space. Not part of the benchmark.
gym.register(
    id="HSR-Reach-NullSpaceAnchor-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:HSRReachNullSpaceAnchorEnvCfg",
        # Pinned to the SUPERSEDED agent config, not the shipped one. The anchor
        # was measured against a normalised critic, and the question it asks --
        # does removing the wander remove the degradation? -- only means anything
        # against the configuration that degrades.
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:HSRReachCriticObsNormPPORunnerCfg"
        ),
    },
)

gym.register(
    id="HSR-Reach-NullSpaceAnchor-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:HSRReachEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:HSRReachCriticObsNormPPORunnerCfg"
        ),
    },
)

# Diagnostic: the superseded setting, with BOTH networks normalising their
# observations. This is what the shipped config did before 2026-09-13; kept so the
# A/B stays reproducible and the superseded baseline stays explicable.
# Not part of the benchmark.
gym.register(
    id="HSR-Reach-CriticObsNorm-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:HSRReachEnvCfg",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:HSRReachCriticObsNormPPORunnerCfg"
        ),
    },
)

gym.register(
    id="HSR-Reach-CriticObsNorm-Play-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:HSRReachEnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": (
            f"{agents.__name__}.rsl_rl_ppo_cfg:HSRReachCriticObsNormPPORunnerCfg"
        ),
    },
)

# Video/figure capture: HSR-Reach-Play-v0 with a close camera. Same dynamics,
# different viewpoint. Not part of the benchmark.
gym.register(
    id="HSR-Reach-Demo-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.reach_env_cfg:HSRReachEnvCfg_DEMO",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRReachPPORunnerCfg",
    },
)


# ----------------------------------------------------------------------------------------
# HSR-C (hsrc1s) plant variants. Separate module so `reach_env_cfg.py` stays untouched -- the
# published Reach baseline is defined in it.
#
# Same agent entry points as their HSR-B parents, deliberately: the robots share every joint
# name, so the observation and action layouts are identical and a frozen HSR-B checkpoint loads
# here with no adapter. That is what makes the robot-swap gap measurement (N22) a measurement
# rather than a port.
# ----------------------------------------------------------------------------------------
for _id, _cfg in (
    ("HSR-Reach-HSRC-v0", "HSRReachHSRCEnvCfg"),
    ("HSR-Reach-HSRC-Play-v0", "HSRReachHSRCEnvCfg_PLAY"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.hsrc_variants:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRReachPPORunnerCfg",
        },
    )


# N45 exposure: HSR-Reach-Play-v0 with arm_lift held to its real 0.2 m/s; every other joint keeps the
# asset's limit. A physical-fidelity EVALUATION variant -- HSR-Reach-Play-v0 stays the v0.1 task.
gym.register(
    id="HSR-Reach-Play-v1",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": "hsrlab.tasks.manager_based.arm_lift_v1:HSRReachArmLiftV1EnvCfg_PLAY",
        "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRReachPPORunnerCfg",
        "skrl_cfg_entry_point": f"{agents.__name__}:skrl_ppo_cfg.yaml",
    },
)
