# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""PPO configuration for HSR-MobilePickPlace-v0 (rsl-rl 5.0.1)."""

from isaaclab.utils.configclass import configclass

from hsrlab.tasks.manager_based.pickplace.agents.rsl_rl_ppo_cfg import (
    HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg,
    HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg,
    HSRPickPlacePPORunnerCfg,
)


@configclass
class HSRMobilePickPlacePPORunnerCfg(HSRPickPlacePPORunnerCfg):
    """PickPlace's agent: privileged critic without obs normalisation, actor on the policy group."""

    num_steps_per_env = 48
    max_iterations = 2000
    experiment_name = "hsr_mobile_pickplace"


@configclass
class HSRMobilePickPlaceFloorPPORunnerCfg(HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg):
    """The PickPlace recipe's agent for the mobile task: discrete gripper with an open-probability floor.

    The floor is what moved a stuck fixed-base seed from success 0.01 to 0.19 in training (job 142). MobilePickPlace
    has the same release decision one link further out, so it starts from the agent that learns it rather than from
    the one that did not.
    """

    num_steps_per_env = 48
    max_iterations = 3000
    experiment_name = "hsr_mobile_pickplace"


@configclass
class HSRMobilePickPlaceDiscretePPORunnerCfg(HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg):
    """Evaluation counterpart of HSRMobilePickPlaceFloorPPORunnerCfg: same network, gripper sampled WITHOUT the
    floor. A floor-trained checkpoint loads into it unchanged, which is how the benchmark reads the network's own
    open probability instead of the training-time exploration floor."""

    num_steps_per_env = 48
    experiment_name = "hsr_mobile_pickplace"
