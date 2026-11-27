# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""PPO configuration for HSR-Grasp-v0 (rsl-rl 5.0.1)."""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class HSRGraspPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 32
    """Longer rollouts than Reach's 24. Grasping is a sequence -- approach,
    close, lift -- and the terminal reward arrives only at the end of it, so the
    horizon inside one update needs to span more of that sequence."""

    max_iterations = 1000
    """400 was measured to under-train this task by roughly half.

    Evaluated at the pinned protocol, the same three seeds give:

        iter    mean      sd    min    max
         400   0.200   0.092   0.10   0.28
         700   0.443   0.293   0.11   0.66
         999   0.487   0.418   0.03   0.85

    The mean more than doubles between 400 and 1000. Note the spread grows with
    it: longer training amplifies whichever basin a seed is already in rather
    than pulling stragglers up (seed 42 went 0.28 -> 0.85, seed 43 went
    0.10 -> 0.03). See an internal record."""
    save_interval = 25
    """Frequent checkpoints, deliberately. Evaluated performance on Reach peaked
    at iteration 150 and then degraded while the return kept rising, so
    checkpoints are the unit of evaluation here rather than the final model."""

    experiment_name = "hsr_grasp"
    run_name = ""

    # Declared explicitly. Left MISSING, rsl-rl does not use a sensible default:
    # `resolve_obs_groups()` looks for observation groups literally named
    # "actor"/"critic", fails, and silently assigns `["policy"]` to both. Every
    # grasp run in logs/ recorded `obs_groups: {}` and trained a critic whose
    # input was (256, 23) -- the policy group alone, where policy+privileged
    # would be 33-D. The `privileged` group (noise-free ee_pose and
    # object_position) was computed every step and discarded.
    #
    # Held at the measured behaviour so the 0.72 +/- 0.19 baseline still
    # describes this config. The privileged-critic fix is being A/B tested on
    # Reach first (HSRReachPrivilegedCriticPPORunnerCfg); if it holds there it
    # should be tried here too, since this task's seed bimodality
    # (0.81 / 0.85 / 0.50) is an unexplained variance problem and a critic that
    # cannot see the object's true pose is a candidate for it.
    obs_groups = {"actor": ["policy"], "critic": ["policy"]}

    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # Higher than Reach's 0.005. The grasp reward is far more sparse -- the
        # lift terms pay nothing at all until the object is actually held -- so
        # premature entropy collapse is the more likely failure.
        # 0.01 was inherited from Isaac Lab's UR10 reach config and is far too
        # high for this task. At that value the entropy bonus overwhelms the
        # advantage signal and PPO is driven toward maximum randomness: mean
        # action std climbs monotonically 1.03 -> 5.77 over 1000 iterations,
        # rather than falling as a converging policy should. The visible
        # consequence is that every seed learns the approach (stage_reached
        # ~0.98 by iteration 75) and then progressively UNLEARNS it.
        #
        # Swept on seed 43 -- the seed that collapsed to 0.03 at 1000 iterations
        # -- at 400 iterations, evaluated at the pinned protocol:
        #
        #   entropy_coef   success  reached  grasped  lifted   action std
        #        0.01         0.10     0.58     0.56    0.10   2.3, rising
        #        0.005        0.43     0.90     0.87    0.43   0.92, flat
        #        0.001        0.75     0.97     0.90    0.75   0.44, falling
        #
        # Monotone in every column. 0.001 is also what Isaac Lab's own Franka
        # reach config uses. Note the sweep must be run by EDITING this file:
        # Hydra overrides are silently ignored by the 3.0 trainer, which is
        # guarded against in scripts/_launcher.py.
        entropy_coef=0.001,
        num_learning_epochs=8,
        num_mini_batches=4,
        learning_rate=1.0e-3,
        schedule="adaptive",
        gamma=0.99,
        lam=0.95,
        desired_kl=0.01,
        max_grad_norm=1.0,
    )


@configclass
class HSRGraspPrivilegedCriticPPORunnerCfg(HSRGraspPPORunnerCfg):
    """The Reach-derived critic correction, applied to Grasp.

    Two changes, both measured on HSR-Reach-v0 first (an internal record):
    the critic also receives the `privileged` group (noise-free ee_pose and
    object position), and the critic does not normalise its observations,
    whose running statistics otherwise drift for the whole run. The actor is
    untouched -- `policy` group only, normalisation on -- so the deployed
    interface is exactly the published one.
    """

    obs_groups = {"actor": ["policy"], "critic": ["policy", "privileged"]}

    critic = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=False,
    )


@configclass
class HSRGraspPrivilegedCriticNormPPORunnerCfg(HSRGraspPPORunnerCfg):
    """G4: the privileged critic group WITH critic observation normalisation.

    Added to separate G1's critic change into its two parts after G1 (privileged group, normalisation
    off, plus the action-rate penalty) was still at 0.00 training-time grasp success on two of three
    seeds at iteration ~800, while G3 (the same penalty, published critic) reached 0.27-0.50 by
    iteration ~150.
    """

    obs_groups = {"actor": ["policy"], "critic": ["policy", "privileged"]}
