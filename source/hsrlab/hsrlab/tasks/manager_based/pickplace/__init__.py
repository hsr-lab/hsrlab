# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Gym registration for the HSR pick-and-place tasks."""

import gymnasium as gym

from . import agents

for _id, _cfg in (
    ("HSR-PickPlace-v0", "HSRPickPlaceEnvCfg"),
    ("HSR-PickPlace-Play-v0", "HSRPickPlaceEnvCfg_PLAY"),
    ("HSR-PickPlace-Demo-v0", "HSRPickPlaceEnvCfg_DEMO"),
    ("HSR-PickPlace-Delta-v0", "HSRPickPlaceDeltaEnvCfg"),
    ("HSR-PickPlace-Delta-Play-v0", "HSRPickPlaceDeltaEnvCfg_PLAY"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.pickplace_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRPickPlacePPORunnerCfg",
        },
    )

# Critic arm: the same task with the normalised privileged critic (Grasp G4/G5's), trained beside the prescribed one.
for _id, _cfg in (
    ("HSR-PickPlace-CriticNorm-v0", "HSRPickPlaceEnvCfg"),
    ("HSR-PickPlace-CriticNorm-Play-v0", "HSRPickPlaceEnvCfg_PLAY"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.pickplace_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:HSRPickPlaceCriticNormPPORunnerCfg",
        },
    )

# Release arms (internal note pickplace_validation).
for _id, _cfg, _agent in (
    ("HSR-PickPlace-Drop-v0", "HSRPickPlaceDropEnvCfg", "HSRPickPlacePPORunnerCfg"),
    ("HSR-PickPlace-Drop-Play-v0", "HSRPickPlaceDropEnvCfg_PLAY", "HSRPickPlacePPORunnerCfg"),
    ("HSR-PickPlace-DropCriticNorm-v0", "HSRPickPlaceDropEnvCfg", "HSRPickPlaceCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DropCriticNorm-Play-v0", "HSRPickPlaceDropEnvCfg_PLAY", "HSRPickPlaceCriticNormPPORunnerCfg"),
    # Graded release arm, prescribed critic (internal note pickplace_validation, sixth finding).
    ("HSR-PickPlace-OpenGrad-v0", "HSRPickPlaceOpenGradEnvCfg", "HSRPickPlacePPORunnerCfg"),
    ("HSR-PickPlace-OpenGrad-Play-v0", "HSRPickPlaceOpenGradEnvCfg_PLAY", "HSRPickPlacePPORunnerCfg"),
    # Release curriculum arm, prescribed critic (internal note known_issues B3). Play evaluates without the curriculum.
    ("HSR-PickPlace-ReleaseCurriculum-v0", "HSRPickPlaceReleaseCurriculumEnvCfg", "HSRPickPlacePPORunnerCfg"),
    ("HSR-PickPlace-ReleaseCurriculum-Play-v0", "HSRPickPlaceReleaseCurriculumEnvCfg_PLAY", "HSRPickPlacePPORunnerCfg"),
    ("HSR-PickPlace-ReleaseCurriculum10-v0", "HSRPickPlaceReleaseCurriculum10EnvCfg", "HSRPickPlacePPORunnerCfg"),
    ("HSR-PickPlace-ReleaseCurriculum10-Play-v0", "HSRPickPlaceReleaseCurriculum10EnvCfg_PLAY", "HSRPickPlacePPORunnerCfg"),
    # Discrete gripper decision (Bernoulli), prescribed critic, baseline task (internal note known_issues B3).
    ("HSR-PickPlace-DiscreteGripper-v0", "HSRPickPlaceEnvCfg", "HSRPickPlaceDiscreteGripperPPORunnerCfg"),
    ("HSR-PickPlace-DiscreteGripper-Play-v0", "HSRPickPlaceEnvCfg_PLAY", "HSRPickPlaceDiscreteGripperPPORunnerCfg"),
    ("HSR-PickPlace-DiscreteGripperCriticNorm-v0", "HSRPickPlaceEnvCfg", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DiscreteGripperCriticNorm-Play-v0", "HSRPickPlaceEnvCfg_PLAY", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # Discrete gripper + normalised critic, WARM-STARTED (--resume) from its own iteration-1999 checkpoint, with release
    # curriculum starts. That arm transports 0.85-0.90 of episodes and still almost never opens on the target; the
    # curriculum arms trained from scratch lost the pick. Warm-starting keeps the pick and adds the release decision.
    ("HSR-PickPlace-DGCN-ReleaseCurriculum10-v0", "HSRPickPlaceReleaseCurriculum10EnvCfg", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-ReleaseCurriculum30-v0", "HSRPickPlaceReleaseCurriculumEnvCfg", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # Same warm start, release-height reward instead of the curriculum: the warm-started curriculum arms still released
    # on <3 % of training episodes, and the release diagnostic found the policy holding the cube 1-12 cm ABOVE the
    # target (0 steps inside the 1 cm band), exactly the zone this reward pays the open command in. The Gaussian
    # gripper could not sample open there (P 1e-6..1e-4); the Bernoulli gripper samples it with P ~1e-3.
    ("HSR-PickPlace-DGCN-Drop-v0", "HSRPickPlaceDropEnvCfg", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # Latched-open gripper (hsrlab.mdp.LatchedOpenBinaryJointPositionAction): one sampled open is a whole release.
    # From placed starts the discrete-gripper policies kept P(open) < 1e-5: single-step opens only loosen the grip.
    ("HSR-PickPlace-DGCN-Latched-v0", "HSRPickPlaceLatchedEnvCfg", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-Latched-Play-v0", "HSRPickPlaceLatchedEnvCfg_PLAY", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-LatchedReleaseCurriculum10-v0", "HSRPickPlaceLatchedReleaseCurriculum10EnvCfg", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # Hand depth camera (D405-like, hsrlab.mdp.hand_depth_image) with a CNN actor. HandDepth ADDS the image to every
    # existing observation; HandDepthVision REPLACES the precise object state with the image and a coarse position.
    ("HSR-PickPlace-HandDepth-v0", "HSRPickPlaceHandDepthEnvCfg", "HSRPickPlaceHandDepthPPORunnerCfg"),
    ("HSR-PickPlace-HandDepth-Play-v0", "HSRPickPlaceHandDepthEnvCfg_PLAY", "HSRPickPlaceHandDepthPPORunnerCfg"),
    ("HSR-PickPlace-HandDepthVision-v0", "HSRPickPlaceHandDepthVisionEnvCfg", "HSRPickPlaceHandDepthPPORunnerCfg"),
    ("HSR-PickPlace-HandDepthVision-Play-v0", "HSRPickPlaceHandDepthVisionEnvCfg_PLAY", "HSRPickPlaceHandDepthPPORunnerCfg"),
    # One-way release (permanent_after_grasp): the 0.5 s latch alone taught the policy to hover above the target.
    ("HSR-PickPlace-DGCN-OneWay-v0", "HSRPickPlaceReleaseEnvCfg", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-OneWay-Play-v0", "HSRPickPlaceReleaseEnvCfg_PLAY", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-OneWayReleaseCurriculum10-v0", "HSRPickPlaceReleaseCurriculum10OneWayEnvCfg", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-OneWayReleaseCurriculum30-v0", "HSRPickPlaceReleaseCurriculum30OneWayEnvCfg", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-OneWayDescendRC30-v0", "HSRPickPlaceDescendOneWayRC30EnvCfg", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-OneWayDescend-v0", "HSRPickPlaceDescendOneWayEnvCfg", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # Release-and-stop: after the one-way release the arm holds still (policies knocked the placed object off).
    ("HSR-PickPlace-DGCN-ReleaseStop-v0", "HSRPickPlaceReleaseStopEnvCfg", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-ReleaseStop-Play-v0", "HSRPickPlaceReleaseStopEnvCfg_PLAY", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-ReleaseStop-Demo-v0", "HSRPickPlaceReleaseStopEnvCfg_DEMO", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # Training-only arm: identical environment, gripper sampled with a minimum open probability (exploration floor).
    # Deliberately has NO -Play- id: a floor-trained checkpoint is EVALUATED through HSR-PickPlace-DGCN-ReleaseStop-Play-v0
    # so the benchmark samples the network's own probability, not the floor (which would open spuriously mid-carry).
    ("HSR-PickPlace-DGCN-ReleaseStopFloor-v0", "HSRPickPlaceReleaseStopEnvCfg", "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    # Latch disabled until the object is gripped: the latch delays CLOSING too, which costs grasps.
    ("HSR-PickPlace-DGCN-FreeGrasp-v0", "HSRPickPlaceFreeGraspEnvCfg", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-FreeGrasp-Play-v0", "HSRPickPlaceFreeGraspEnvCfg_PLAY", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-FreeGraspFloor-v0", "HSRPickPlaceFreeGraspEnvCfg", "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    # Approach arm: FreeGrasp plus the four pre-grasp terms (object displacement, non-object finger contact,
    # approach speed, hand tilt) at pickplace_env_cfg.APPROACH_WEIGHTS. The diagnosis in
    # outputs/pickplace_behaviour/approach_and_table_contact.md found the approach, not the release, is the
    # dominant remaining loss: 75 % of episodes knock the cube before any grasp and succeed 0.29 against 0.88.
    # ApproachFloor mirrors FreeGraspFloor (gripper exploration floor) and is the arm to TRAIN; the -Play- id
    ("HSR-PickPlace-DGCN-ApproachEMA-Play-v0", "HSRPickPlaceApproachEMAEnvCfg_PLAY", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-ApproachEMAFloor-v0", "HSRPickPlaceApproachEMAEnvCfg", "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-FreeGraspEMA-Play-v0", "HSRPickPlaceFreeGraspEMAEnvCfg_PLAY", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-FreeGraspEMAFloor-v0", "HSRPickPlaceFreeGraspEMAEnvCfg", "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    # evaluates a checkpoint with the network's own gripper probability, as every other floored arm does.
    ("HSR-PickPlace-DGCN-Approach-v0", "HSRPickPlaceApproachEnvCfg", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-Approach-Play-v0", "HSRPickPlaceApproachEnvCfg_PLAY", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-ApproachFloor-v0", "HSRPickPlaceApproachEnvCfg", "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DGCN-ReleaseStopRC30-v0", "HSRPickPlaceReleaseStopRC30EnvCfg", "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # Camera arms on the recipe that unblocked B3 (one-way release + arm stop + linear descent).
    ("HSR-PickPlace-HandDepth-FGFloor-v0", "HSRPickPlaceHandDepthFreeGraspEnvCfg", "HSRPickPlaceHandDepthFloorPPORunnerCfg"),
    ("HSR-PickPlace-HandDepth-FG-v0", "HSRPickPlaceHandDepthFreeGraspEnvCfg", "HSRPickPlaceHandDepthPPORunnerCfg"),
    ("HSR-PickPlace-HandDepth-FG-Play-v0", "HSRPickPlaceHandDepthFreeGraspEnvCfg_PLAY", "HSRPickPlaceHandDepthPPORunnerCfg"),
    ("HSR-PickPlace-HandDepth-RS-v0", "HSRPickPlaceHandDepthRSEnvCfg", "HSRPickPlaceHandDepthPPORunnerCfg"),
    ("HSR-PickPlace-HandDepth-RS-Play-v0", "HSRPickPlaceHandDepthRSEnvCfg_PLAY", "HSRPickPlaceHandDepthPPORunnerCfg"),
    ("HSR-PickPlace-HandDepthVision-RS-v0", "HSRPickPlaceHandDepthVisionRSEnvCfg", "HSRPickPlaceHandDepthPPORunnerCfg"),
    ("HSR-PickPlace-HandDepthVision-RS-Play-v0", "HSRPickPlaceHandDepthVisionRSEnvCfg_PLAY", "HSRPickPlaceHandDepthPPORunnerCfg"),
    ("HSR-PickPlace-HandDepth-OneWay-v0", "HSRPickPlaceHandDepthOneWayEnvCfg", "HSRPickPlaceHandDepthPPORunnerCfg"),
    ("HSR-PickPlace-HandDepth-OneWay-Play-v0", "HSRPickPlaceHandDepthOneWayEnvCfg_PLAY", "HSRPickPlaceHandDepthPPORunnerCfg"),
    ("HSR-PickPlace-HandDepthVision-OneWay-v0", "HSRPickPlaceHandDepthVisionOneWayEnvCfg", "HSRPickPlaceHandDepthPPORunnerCfg"),
    ("HSR-PickPlace-HandDepthVision-OneWay-Play-v0", "HSRPickPlaceHandDepthVisionOneWayEnvCfg_PLAY", "HSRPickPlaceHandDepthPPORunnerCfg"),
    ("HSR-PickPlace-HandDepth-Latched-v0", "HSRPickPlaceHandDepthLatchedEnvCfg", "HSRPickPlaceHandDepthPPORunnerCfg"),
    ("HSR-PickPlace-HandDepth-Latched-Play-v0", "HSRPickPlaceHandDepthLatchedEnvCfg_PLAY", "HSRPickPlaceHandDepthPPORunnerCfg"),
    ("HSR-PickPlace-HandDepthVision-Latched-v0", "HSRPickPlaceHandDepthVisionLatchedEnvCfg", "HSRPickPlaceHandDepthPPORunnerCfg"),
    ("HSR-PickPlace-HandDepthVision-Latched-Play-v0", "HSRPickPlaceHandDepthVisionLatchedEnvCfg_PLAY", "HSRPickPlaceHandDepthPPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.pickplace_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
        },
    )


# Sim-to-real arms on the adopted EMA interface (pickplace_env_cfg, "Sim-to-real arms").
# Trained with the gripper's open-probability floor, as every arm since 2026-09-19;
# evaluated through the PLAY ids, which sample the network's own probability.
for _id, _cfg, _agent in (
    ("HSR-PickPlace-EMA-DR-v0", "HSRPickPlaceEMADREnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-EMA-DR-Play-v0", "HSRPickPlaceEMADREnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-EMA-Perception-v0", "HSRPickPlaceEMAPerceptionEnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-EMA-Perception-Play-v0", "HSRPickPlaceEMAPerceptionEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.pickplace_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
        },
    )


for _id, _cfg, _agent in (
    ("HSR-PickPlace-EMA-PerceptionCoarse-v0", "HSRPickPlaceEMAPerceptionCoarseEnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-EMA-PerceptionCoarse-Play-v0", "HSRPickPlaceEMAPerceptionCoarseEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.pickplace_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
        },
    )


for _id, _cfg, _agent in (
    ("HSR-PickPlace-EMA-Latency-v0", "HSRPickPlaceEMALatencyEnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-EMA-Latency-Play-v0", "HSRPickPlaceEMALatencyEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.pickplace_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
        },
    )


# The discount-factor arm: the EMA environment, unchanged, with gamma = 0.998 instead of 0.99.
# outputs/pickplace_behaviour/approach_and_table_contact.md section 5(b)2 names the discount as the
# dominant speed incentive and as something no reward weight can reach; the reward search then closed
# negative, which is consistent with that. Evaluated through the plain EMA PLAY id, because nothing
# about the environment differs -- only the agent that trained in it.
gym.register(
    id="HSR-PickPlace-EMA-LongHorizon-v0",
    entry_point="isaaclab.envs:ManagerBasedRLEnv",
    disable_env_checker=True,
    kwargs={
        "env_cfg_entry_point": f"{__name__}.pickplace_env_cfg:HSRPickPlaceFreeGraspEMAEnvCfg",
        "rsl_rl_cfg_entry_point":
            f"{agents.__name__}.rsl_rl_ppo_cfg:HSRPickPlaceDiscreteGripperFloorLongHorizonPPORunnerCfg",
    },
)


for _id, _cfg, _agent in (
    ("HSR-PickPlace-EMA-VelLimit-v0", "HSRPickPlaceEMAVelLimitEnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-EMA-VelLimit-Play-v0", "HSRPickPlaceEMAVelLimitEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.pickplace_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
        },
    )


for _id, _cfg, _agent in (
    ("HSR-PickPlace-EMA-Latency1-v0", "HSRPickPlaceEMALatency1EnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-EMA-Latency1-Play-v0", "HSRPickPlaceEMALatency1EnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.pickplace_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
        },
    )


for _id, _cfg, _agent in (
    ("HSR-PickPlace-Deployable-v0", "HSRPickPlaceDeployableEnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-Deployable-Play-v0", "HSRPickPlaceDeployableEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.pickplace_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
        },
    )


# Pick-only (pickplace_env_cfg._drop_target_from_actor): the target leaves the ACTOR's observation,
# the critic keeps it. Tests whether the fixed-base pick is target-conditioned by necessity or by
# accident -- see internal note base_v2 gate G7.
for _id, _cfg, _agent in (
    ("HSR-PickPlace-PickOnly-v0", "HSRPickPlacePickOnlyEnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-PickOnly-Play-v0", "HSRPickPlacePickOnlyEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # The fix N21 implies: the target is withheld from the ACTOR until the grasp latches, so it cannot
    # distort the approach, then supplied once the object is in hand and placing needs it. Dropping it
    # outright cut the knock 0.863 -> 0.692 over nine matched seeds (t = -4.07) but destroyed placing.
    ("HSR-PickPlace-StagedTarget-v0", "HSRPickPlaceStagedTargetEnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-StagedTarget-Play-v0", "HSRPickPlaceStagedTargetEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # The candidate SHIPPABLE policy: the deployable configuration with the approach fix. The hardware
    # risk concentrates here -- a finger is loaded against the table for over ten seconds in 13.3% of
    # deployable episodes against 3.8% on the EMA baseline -- so this is where staging has room to help.
    ("HSR-PickPlace-DeployableStaged-v0", "HSRPickPlaceDeployableStagedEnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DeployableStaged-Play-v0", "HSRPickPlaceDeployableStagedEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # No privileged signal left in the policy's own loop: the release gate reads the gripper's joint
    # position and a perception estimate instead of object-filtered contact force and the true object
    # pose. Scoring stays on ground truth.
    ("HSR-PickPlace-FullyDeployable-v0", "HSRPickPlaceFullyDeployableEnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-FullyDeployable-Play-v0", "HSRPickPlaceFullyDeployableEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.pickplace_env_cfg:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
        },
    )


# ----------------------------------------------------------------------------------------
# HSR-C (hsrc1s) plant variants. Separate block because the loop above hard-codes
# `pickplace_env_cfg` as the module, and these live in `hsrc_variants` so that file stays
# untouched -- every published PickPlace result is defined in it.
#
# Same agent entry points as their HSR-B parents, deliberately: the robots share every joint
# name, so the observation and action layouts are identical and a frozen HSR-B checkpoint loads
# here with no adapter. That is what makes the robot-swap gap measurement (N22) a measurement
# rather than a port.
# ----------------------------------------------------------------------------------------
for _id, _cfg, _agent in (
    ("HSR-PickPlace-FullyDeployable-HSRC-v0", "HSRPickPlaceFullyDeployableHSRCEnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-FullyDeployable-HSRC-Play-v0", "HSRPickPlaceFullyDeployableHSRCEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # The NOMINAL task on HSR-C, for the scripted plant comparison only. FullyDeployable costs the
    # scripted controller ~0.22 on its own (1.00/0.78 nominal against 0.938/0.562 deployable), so
    # comparing plants on that arm measures the controller's handicaps as much as the robot.
    ("HSR-PickPlace-HSRC-Play-v0", "HSRPickPlaceHSRCEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # Surface friction from the robot's own dropped Gazebo tags (gap 6). HSR-B plant otherwise
    # untouched; separate ids because binding materials changes the plant and every published
    # PickPlace number was measured on an asset that has none.
    ("HSR-PickPlace-Friction-Play-v0", "HSRPickPlaceFrictionEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-FullyDeployable-Friction-Play-v0",
     "HSRPickPlaceFullyDeployableFrictionEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # HSR-C plant plus the measured command delay, at 60 Hz. The published FullyDeployable number
    # excludes latency because 33 ms was once judged unaffordable; the measurement is ~29-57 ms and
    # a robot does not offer the option of excluding it.
    #
    # This is NO LONGER the deployment configuration -- it is the 60 Hz half of the control-rate
    # 2x2 (sim_to_real_critical_path.md 0s). It scores 0.3289; the same plant at 30 Hz scores
    # 0.5708, because the identical wall-clock delay spans 0.9-1.7 control steps instead of
    # 1.7-3.4. The deployment arm is the -30Hz-Latency-Friction- pair below.
    ("HSR-PickPlace-FullyDeployable-HSRC-Latency-v0",
     "HSRPickPlaceFullyDeployableHSRCLatencyEnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-FullyDeployable-HSRC-Latency-Play-v0",
     "HSRPickPlaceFullyDeployableHSRCLatencyEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # The control-rate arm. The -0.207 latency cost is paid in control STEPS, and the measured
    # 29-57 ms spans half as many of them at 30 Hz. The no-latency 30 Hz pair is the control
    # without which a 30 Hz latency number cannot be told apart from halved control authority.
    ("HSR-PickPlace-FullyDeployable-HSRC-30Hz-v0",
     "HSRPickPlaceFullyDeployableHSRC30HzEnvCfg",
     "HSRPickPlaceDiscreteGripperFloor30HzPPORunnerCfg"),
    ("HSR-PickPlace-FullyDeployable-HSRC-30Hz-Play-v0",
     "HSRPickPlaceFullyDeployableHSRC30HzEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-FullyDeployable-HSRC-30Hz-Latency-v0",
     "HSRPickPlaceFullyDeployableHSRC30HzLatencyEnvCfg",
     "HSRPickPlaceDiscreteGripperFloor30HzPPORunnerCfg"),
    ("HSR-PickPlace-FullyDeployable-HSRC-30Hz-Latency-Play-v0",
     "HSRPickPlaceFullyDeployableHSRC30HzLatencyEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # THE DEPLOYMENT CANDIDATE: HSR-C plant, 30 Hz, the measured delay, and the robot's own
    # surface friction. The first configuration whose every plant parameter is either measured on
    # the robot or taken from its own description. See hsrc_variants.py.
    ("HSR-PickPlace-FullyDeployable-HSRC-30Hz-Latency-Friction-v0",
     "HSRPickPlaceFullyDeployableHSRC30HzLatencyFrictionEnvCfg",
     "HSRPickPlaceDiscreteGripperFloor30HzPPORunnerCfg"),
    ("HSR-PickPlace-FullyDeployable-HSRC-30Hz-Latency-Friction-Play-v0",
     "HSRPickPlaceFullyDeployableHSRC30HzLatencyFrictionEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # pi_arm ON THE DEPLOYMENT CONFIGURATION: the candidate above with the target removed from the
    # ACTOR only. This is the modular path's arm policy, which has never been trained on the
    # deployment plant -- `HSR-PickPlace-PickOnly-v0` is HSR-B at 60 Hz. Pre-registration, decision
    # rule and budget note are in hsrc_variants.py. Judge secure_grasp, NOT success: a target-free
    # actor cannot place, which is arithmetic rather than a result.
    ("HSR-PickPlace-PickOnly-HSRC-30Hz-Latency-Friction-v0",
     "HSRPickPlacePickOnlyHSRC30HzLatencyFrictionEnvCfg",
     "HSRPickPlaceDiscreteGripperFloor30HzPPORunnerCfg"),
    ("HSR-PickPlace-PickOnly-HSRC-30Hz-Latency-Friction-Play-v0",
     "HSRPickPlacePickOnlyHSRC30HzLatencyFrictionEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    # THE DEPLOYMENT CANDIDATE + THE TORSO TARGET THE ACTION PATH NEVER WROTE (N32). Nothing else
    # selects the coupled action, so every published figure keeps its plant. Pre-registration,
    # expectation and decision rule are in hsrc_variants.py.
    ("HSR-PickPlace-FullyDeployable-HSRC-30Hz-Latency-Friction-Torso-v0",
     "HSRPickPlaceFullyDeployableHSRC30HzLatencyFrictionTorsoEnvCfg",
     "HSRPickPlaceDiscreteGripperFloor30HzPPORunnerCfg"),
    ("HSR-PickPlace-FullyDeployable-HSRC-30Hz-Latency-Friction-Torso-Play-v0",
     "HSRPickPlaceFullyDeployableHSRC30HzLatencyFrictionTorsoEnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.hsrc_variants:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
        },
    )


# v1 of the four speed-limited configurations: arm_lift held to its real 0.2 m/s instead of the
# unit-error 11.459 the -v0 table carries (N45). The -v0 ids above are unchanged, because every
# result recorded against them was measured on that plant. Same agents as the -v0 ids.
for _id, _cfg, _agent in (
    ("HSR-PickPlace-EMA-VelLimit-v1", "HSRPickPlaceEMAVelLimitV1EnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-EMA-VelLimit-Play-v1", "HSRPickPlaceEMAVelLimitV1EnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-Deployable-v1", "HSRPickPlaceDeployableV1EnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-Deployable-Play-v1", "HSRPickPlaceDeployableV1EnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DeployableStaged-v1", "HSRPickPlaceDeployableStagedV1EnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-DeployableStaged-Play-v1", "HSRPickPlaceDeployableStagedV1EnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-FullyDeployable-v1", "HSRPickPlaceFullyDeployableV1EnvCfg",
     "HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg"),
    ("HSR-PickPlace-FullyDeployable-Play-v1", "HSRPickPlaceFullyDeployableV1EnvCfg_PLAY",
     "HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg"),
):
    gym.register(
        id=_id,
        entry_point="isaaclab.envs:ManagerBasedRLEnv",
        disable_env_checker=True,
        kwargs={
            "env_cfg_entry_point": f"{__name__}.physical_limits_v1:{_cfg}",
            "rsl_rl_cfg_entry_point": f"{agents.__name__}.rsl_rl_ppo_cfg:{_agent}",
        },
    )
