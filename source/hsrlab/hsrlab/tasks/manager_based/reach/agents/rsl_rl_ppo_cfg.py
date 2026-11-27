# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""PPO configuration for HSR-Reach-v0 (rsl-rl 5.0.1).

Seeded from Isaac Lab's own FrankaReachPPORunnerCfg, which is the closest
validated reference: same task family, same manager-based env, same library.
Deviations from it are noted inline rather than silently retuned.

Note the API: rsl-rl 5.0.1 takes separate `actor` and `critic` RslRlMLPModelCfg
objects. The single `RslRlPpoActorCriticCfg` of Isaac Lab 2.x is gone, and
`scripts/reinforcement_learning/rsl_rl/train_rsl_rl.py` hard-pins the library
version, so a config written against the older API fails at import.
"""

from isaaclab.utils.configclass import configclass

from isaaclab_rl.rsl_rl import RslRlMLPModelCfg, RslRlOnPolicyRunnerCfg, RslRlPpoAlgorithmCfg


@configclass
class HSRReachPPORunnerCfg(RslRlOnPolicyRunnerCfg):
    num_steps_per_env = 24
    # 200, not the reference's 1000+. Measured on this task: evaluated success
    # PEAKS near iteration 150 and then degrades monotonically --
    #
    #   iter  50  ->  0.58 success, 0.062 m best-in-episode error
    #   iter 150  ->  0.60          0.045
    #   iter 300  ->  0.31          0.080
    #   iter 450  ->  0.15          0.099
    #   iter 599  ->  0.19          0.101
    #
    # all at 48 episodes, seed 1000. Episodic return kept rising throughout, so
    # the training curve alone does not show this; only independent evaluation
    # does. Diagnosing the cause (entropy collapse is the obvious suspect) is
    # open work -- until then, train shorter and evaluate checkpoints.
    max_iterations = 200
    save_interval = 50
    experiment_name = "hsr_reach"
    run_name = ""

    # The critic sees the privileged observation group; the actor does not.
    #
    # Declared explicitly, because leaving `obs_groups` MISSING does NOT mean
    # "the default" -- it means rsl-rl guesses, and it guessed wrong for the
    # first three phases of this project. This environment publishes `policy`
    # and `privileged` (see reach_env_cfg.ObservationsCfg); rsl-rl 5.0.1 asks
    # for sets named `actor` and `critic` and resolves them in
    # `rsl_rl.utils.resolve_obs_groups()`, which looks for groups with those
    # literal names, does not find them, and falls back to `["policy"]` for
    # both -- with a warning lost in Isaac Sim's startup output. Every run
    # before 2026-09-08 recorded `obs_groups: {}` and trained a critic whose
    # input was the same 22-D policy observation as the actor's, so the
    # privileged group was computed every step and discarded.
    #
    # Measured A/B, three seeds x 600 iterations, pinned evaluation protocol:
    #
    #   checkpoint   critic = policy   critic = policy+privileged
    #      150       0.6967 +/- 0.0611   0.8400 +/- 0.0656
    #      300       --                  0.4700 +/- 0.1082
    #      599       --                  0.0833 +/- 0.0289
    #
    #   corr(V, G)   -0.096 / -0.383 / -0.360   +0.727 / +0.707 / +0.632
    #
    # Every seed improved at checkpoint 150 (0.63->0.91, 0.75->0.78, 0.71->0.83)
    # and the critic stopped inverting at every checkpoint. It did NOT stop the
    # late unlearning, which is unchanged and remains open -- see
    # an internal record. Adopted for the peak gain and because a discarded
    # observation group is a defect regardless.
    #
    # The actor is deliberately left on `policy` alone: it is the half that has
    # to run on real hardware, where `ee_pose` and `ee_position_error_vec` are
    # not measurable.
    obs_groups = {"actor": ["policy"], "critic": ["policy", "privileged"]}

    # [64, 64] in the Franka reference. Widened because the HSR's observation
    # is larger (a 5-DOF arm plus a 7-D pose command) and its arm is
    # kinematically awkward: arm_flex's neutral pose sits on a joint limit and
    # wrist_roll barely translates the end effector -- it rotates about its own
    # z axis with the palm at xyz=(0.012, 0, 0.1405), sweeping a 12 mm radius
    # circle and no z at all -- so the
    # position-to-joint mapping has more structure to represent.
    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    # The critic does NOT normalise its observations; the actor does.
    #
    # rsl-rl's `EmpiricalNormalization` updates its running statistics for the
    # entire run, so a normalised network's input transform is non-stationary --
    # the same weights implement a different function at iteration 599 than at
    # 150. On this task that is what makes the policy unlearn, and it is
    # specifically the CRITIC's normaliser: turning the actor's off does nothing.
    #
    # Measured A/B, five seeds x 600 iterations, pinned evaluation protocol:
    #
    #   checkpoint   critic normalised   critic NOT normalised
    #      150       0.8520 +/- 0.0497   0.8480 +/- 0.0665
    #      300       0.5440 +/- 0.1350   0.8000 +/- 0.0784
    #      599       0.1060 +/- 0.0378   0.4640 +/- 0.0503
    #
    # Free at the checkpoint the benchmark reports, four times better at the end
    # of training, and tighter at every checkpoint -- no seed falls below 0.42 at
    # 599, against a spread of 0.05-0.15 for the normalised critic. It does not
    # eliminate the decay; it removes most of it, and with it the benchmark's
    # dependence on stopping at exactly the right iteration.
    #
    # The ACTOR keeps its normalisation deliberately. It is the half that has to
    # run on real hardware, so leaving it alone makes this a training-time change
    # with nothing to re-validate at deployment -- and the actor-only arm shows
    # there is nothing to gain there anyway (0.0467 at checkpoint 599, if
    # anything worse than leaving both on).
    #
    # What this does NOT come with is a mechanism. Four critic-quality metrics --
    # corr(V, G), explained variance, sd(V)/sd(G) and the raw residual var(G-V) --
    # all fail to rank the arms by outcome, and on the last one the relationship
    # inverts. We know which knob; not why. See an internal record.
    critic = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 64],
        activation="elu",
        obs_normalization=False,
    )

    algorithm = RslRlPpoAlgorithmCfg(
        value_loss_coef=1.0,
        use_clipped_value_loss=True,
        clip_param=0.2,
        # 0.005, NOT the 0.001 that HSR-Grasp-v0 uses. Tested, and the grasp
        # finding does not transfer.
        #
        # In Grasp, entropy_coef 0.01 made mean action std EXPLODE (1.03 -> 5.77)
        # and lowering it to 0.001 raised the mean 48% and cut seed variance 54%.
        # Reach fails the opposite way: its action std FALLS throughout (0.99 ->
        # 0.26) while the policy still degrades, position error rising
        # 0.147 -> 0.392. It is not drowning in exploration noise.
        #
        # Measured over three seeds x 100 episodes at the pinned protocol:
        #
        #   checkpoint   ec = 0.005        ec = 0.001
        #      150       0.6967 +/- 0.0611  0.7033 +/- 0.0874
        #      300            --            0.5167 +/- 0.1305
        #      599            --            0.3767 +/- 0.1429
        #
        # Indistinguishable at the checkpoint that matters (difference 0.007
        # against sd ~0.06-0.09) and worse everywhere after. Left at 0.005, which
        # is what the documented baseline was measured with.
        entropy_coef=0.005,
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
class HSRReachPolicyOnlyCriticPPORunnerCfg(HSRReachPPORunnerCfg):
    """HSR-Reach-v0 with the critic restricted to the policy observation group.

    Diagnostic only, not part of the benchmark. Backs `HSR-Reach-PolicyOnlyCritic-v0`.

    This is what every run before 2026-09-08 did by accident, and it is kept as a
    deliberate configuration for two reasons: it makes the privileged-critic A/B
    reproducible from the shipped tree, and it is the configuration under which
    the published 0.6967 +/- 0.0611 baseline and the documented critic inversion
    were measured, so that history stays explicable rather than merely superseded.

    Against the shipped config, three seeds at the pinned protocol:

        checkpoint   this variant        shipped (privileged critic)
           150       0.6967 +/- 0.0611   0.8400 +/- 0.0656
        corr(V, G)   negative at every   positive at every checkpoint
                     checkpoint          and every seed
    """

    obs_groups = {"actor": ["policy"], "critic": ["policy"]}

    # 600, not the baseline's 200: the degradation under study only appears
    # after ~150, so a run that stops at 200 cannot measure it.
    max_iterations = 600


@configclass
class HSRReachNoObsNormPPORunnerCfg(HSRReachPPORunnerCfg):
    """HSR-Reach-v0 with observation normalisation disabled on both networks.

    Diagnostic only, not part of the benchmark. Backs `HSR-Reach-NoObsNorm-v0`.

    Tests the last untested candidate for the late unlearning, and the only one
    left after the critic was fixed and made no difference. rsl-rl's
    `EmpiricalNormalization` keeps updating its running statistics for the whole
    run, so the network's input transform is non-stationary: the same weights
    implement a different function at iteration 599 than at 150.

    That drift is not hypothetical here, and it is not uniform -- it is
    concentrated in exactly the observations the policy is free to move. Measured
    from the shipped run's own checkpoints, actor normaliser mean shift between
    checkpoints 150 and 599, in units of the checkpoint-150 standard deviation:

        joint_pos[4]  (wrist_roll)   2.370    std 0.600 -> 1.771
        joint_pos[2]  (arm_roll)     1.369    std 0.536 -> 0.642
        action[4]                    0.934
        joint_vel[*]                <0.140
        pose command[*]             <0.014    (sampled from a fixed distribution)

    The command dimensions are static, as they must be. The joint and action
    dimensions are not, and `wrist_roll_joint` -- which contributes no
    end-effector translation at all, so nothing in a position-only reward
    constrains it -- moves furthest and nearly triples its spread.

    Note what this does NOT explain, checked first because it was the cheaper
    hypothesis: the regularisers do not take over. Per-term episode rewards at
    checkpoints 150 -> 599 are `joint_limits` 0.0000 -> 0.0000 (it never fires at
    all), `action_rate` -0.0012 -> -0.0238 and `joint_vel` -0.0008 -> -0.0065,
    against task terms of order 1.0. The task reward itself decays --
    `ee_position_tracking_fine` 1.3434 -> 0.4468 -- so the policy is genuinely
    losing the skill rather than being taxed out of it.

    If disabling normalisation removes the degradation, the drift is the cause.
    If the degradation persists, the drift is a consequence of the policy moving
    and this hypothesis is eliminated too -- at which point the remaining
    candidates are structural and should be attacked by instrumenting the
    advantage distribution, not by more configuration sweeps.
    """

    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 64],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 64],
        activation="elu",
        obs_normalization=False,
    )

    max_iterations = 600


@configclass
class HSRReachActorNoObsNormPPORunnerCfg(HSRReachPPORunnerCfg):
    """Observation normalisation disabled on the ACTOR only; the critic keeps its own.

    Diagnostic only, not part of the benchmark. Backs `HSR-Reach-ActorNoObsNorm-v0`.

    Separates the two halves of a result that was measured on both at once.
    Disabling normalisation on both networks removes most of the late unlearning
    (checkpoint 599 goes 0.0833 -> 0.5333 over three seeds, with the peak
    unchanged), but that experiment cannot say which network was responsible.

    The prediction, recorded before the run so it can be wrong: the ACTOR. The
    critic is healthy under both settings -- corr(V, G) is positive at every
    checkpoint in both arms of the obs-normalisation A/B and in both arms of the
    privileged-critic A/B that preceded it -- so there is no critic pathology left
    for normalisation to be causing. The actor is also where the mechanism has to
    act: `Policy/mean_std` re-expands after the peak with normalisation on and
    does not with it off, and that is a property of the policy, not the value
    function.

    It matters which, for a reason beyond tidiness. The actor is the half that has
    to run on real HSR hardware. If the fix belongs there, it is a change to the
    deployable artefact and has to survive sim-to-real; if it belongs on the
    critic, it is training-time only and free.
    """

    actor = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 64],
        activation="elu",
        obs_normalization=False,
        distribution_cfg=RslRlMLPModelCfg.GaussianDistributionCfg(init_std=1.0),
    )
    critic = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 64],
        activation="elu",
        obs_normalization=True,
    )

    max_iterations = 600


@configclass
class HSRReachCriticObsNormPPORunnerCfg(HSRReachPPORunnerCfg):
    """The superseded setting: BOTH networks normalise their observations.

    Diagnostic only, not part of the benchmark. Backs `HSR-Reach-CriticObsNorm-v0`.

    This is what the shipped config did before 2026-09-13, and it is kept for the
    same reason `HSR-Reach-PolicyOnlyCritic-v0` is: it makes the A/B reproducible
    from the shipped tree, and it keeps the superseded 0.8400 +/- 0.0656 baseline
    and the whole documented degradation curve explicable rather than merely
    replaced.

    Five seeds, pinned protocol, against the shipped config:

        checkpoint   this variant        shipped (critic unnormalised)
           150       0.8520 +/- 0.0497   0.8480 +/- 0.0665
           300       0.5440 +/- 0.1350   0.8000 +/- 0.0784
           599       0.1060 +/- 0.0378   0.4640 +/- 0.0503
    """

    critic = RslRlMLPModelCfg(
        hidden_dims=[128, 128, 64],
        activation="elu",
        obs_normalization=True,
    )

    max_iterations = 600
