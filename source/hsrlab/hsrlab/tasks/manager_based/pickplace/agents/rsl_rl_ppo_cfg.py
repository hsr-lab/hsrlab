# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""PPO configuration for HSR-PickPlace-v0 (rsl-rl 5.0.1)."""

import torch
from isaaclab.utils.configclass import configclass
from isaaclab_rl.rsl_rl import RslRlCNNModelCfg, RslRlMLPModelCfg
from torch.distributions import Bernoulli, Normal

from hsrlab.learning.distributions import GaussianBernoulliDistribution
from hsrlab.tasks.manager_based.grasp.agents.rsl_rl_ppo_cfg import HSRGraspPrivilegedCriticPPORunnerCfg


@configclass
class HSRPickPlacePPORunnerCfg(HSRGraspPrivilegedCriticPPORunnerCfg):
    """Grasp's corrected agent from day one: critic on policy+privileged, critic obs normalisation off.

    The privileged group adds what the actor cannot measure on hardware: exact
    object pose and velocity, finger contact forces, and the task's own stage
    flags. The actor is on the policy group only, normalised, so it deploys on
    the same interface as the Grasp policy.
    """

    max_iterations = 2000
    """1500 was not enough: with the staged rewards fixed, secure grasps appear by iteration ~300,
    transports by ~600 and the first releases inside the tolerance only at ~1200."""
    save_interval = 50
    experiment_name = "hsr_pickplace"


@configclass
class HSRPickPlaceCriticNormPPORunnerCfg(HSRPickPlacePPORunnerCfg):
    """The same privileged critic WITH critic observation normalisation (Grasp arm G4's critic).

    Trained beside the prescribed configuration because the two tasks this one is built from disagree:
    on Reach, turning critic normalisation off held late-training success (five seeds); on Grasp, with the
    same action-rate penalty, the privileged critic without normalisation (G1) evaluated 0.20 +/- 0.33 and
    the same critic normalised (G4) 0.70 +/- 0.27 (3 seeds x 100 episodes each). internal note grasp_stabilization.
    """

    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)


@configclass
class GaussianBernoulliDistributionCfg(RslRlMLPModelCfg.GaussianDistributionCfg):
    """Gaussian arm, Bernoulli gripper (last action dimension). See hsrlab.learning.distributions."""

    class_name: str = "hsrlab.learning.distributions:GaussianBernoulliDistribution"


@configclass
class HSRPickPlaceDiscreteGripperPPORunnerCfg(HSRPickPlacePPORunnerCfg):
    """The prescribed agent with ONE change: the gripper is a Bernoulli decision with a state-dependent logit.

    Single change against HSRPickPlacePPORunnerCfg: the actor's output distribution. Same network, observations,
    critic, reward, task and action interface (the gripper command is still exactly +1 open / -1 close). Tests
    blocking issue B3: with a Gaussian gripper, one shared std could not keep the hand closed in the carry and still
    explore opening on the target (internal note pickplace_validation).
    """

    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=GaussianBernoulliDistributionCfg(init_std=1.0),
    )


@configclass
class HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg(HSRPickPlaceDiscreteGripperPPORunnerCfg):
    """Discrete gripper with the normalised privileged critic (Grasp G4/G5's critic, +0.51 success over the
    unnormalised one on Grasp). Paired with HSRPickPlaceDiscreteGripperPPORunnerCfg on the same node."""

    critic = RslRlMLPModelCfg(hidden_dims=[256, 128, 64], activation="elu", obs_normalization=True)



OPEN_PROBABILITY_FLOOR = 1.0e-3
"""Minimum per-step probability that a training-time sample commands the gripper open.

Sized from the release diagnostics of the three release-and-stop seeds (job 130/137, checkpoints ~5500,
`outputs/pickplace_release_diag/rsw2_s4*_it*.json`), which measured, on each policy's OWN state distribution,
the per-step probability that a sample opens where opening pays:

    seed 43 (works)   on the target      P(open) 2.0e-2   ->  releases, success 0.35
    seed 42 (fails)   on the target      P(open) 6.6e-7   ->  2259 steps inside the 1 cm band, never opens
    seed 44 (fails)   hovering 5.8 cm up P(open) 1.4e-5   ->  11029 steps over the target, never opens

Both failing seeds put the cube over the target and hold it there for a third to a half of every episode; the
gripper logit in exactly those states has collapsed to about -14 (seed 42), which no reward can correct because
no sample ever crosses. The +5 logit shift (internal file shift_gripper_logit.py (not released)) was applied at iteration 1999,
when those seeds still spent almost no time over the target, and was extinguished by the carry, where an open
command is fatal under `permanent_after_grasp`. A floor cannot be extinguished.

The value trades one against the other, using the step budgets those diagnostics measured (16 envs x 1440 steps,
scaled to a 512-env x 32-step PPO iteration = 16384 env-steps):

- pays: seed 42 holds the cube inside the placement band on 9.8 % of env-steps -> ~1.6 exploratory opens per
  iteration; seed 44 holds it over the target on 48 % -> ~7.9. Seed 44's cube is 1.5 cm off in xy, so an open
  at its 5.8 cm hover drops it inside the 3 cm placement tolerance and `pp_placed` pays.
- costs: an open after the secure grasp and before the target is a permanent release of a carried object. Both
  failing seeds spend ~0 measured steps carrying away from the target (`transport_away` 0 steps, targets are
  7-10 cm from the object), so that window is short; at 1e-3 per step it costs well under 1 % of episodes.

The deployed policy is unchanged: the floor only affects sampling, never `deterministic_output`.
"""


class FlooredGaussianBernoulliDistribution(GaussianBernoulliDistribution):
    """:class:`~hsrlab.learning.distributions.GaussianBernoulliDistribution` with a floor on P(open).

    The Bernoulli is sampled with ``p = eps + (1 - 2 eps) * sigmoid(logit)`` instead of ``sigmoid(logit)``, so the
    open decision keeps a minimum exploration rate in EVERY state while the network keeps full control of the
    state dependence above the floor. ``_logit`` is set to the logit of that floored probability, so log-probs,
    entropy, the KL used by the adaptive learning-rate schedule and
    internal file diagnose_pickplace_release.py (not released) all read the distribution that was actually sampled.

    Lives here rather than in ``hsrlab.learning.distributions`` only because this arm is a proposal; it belongs
    beside :class:`GaussianBernoulliDistribution` if it is kept.
    """

    def __init__(self, output_dim: int, init_std: float = 1.0, std_type: str = "scalar",
                 open_value: float = 1.0, close_value: float = -1.0,
                 open_probability_floor: float = OPEN_PROBABILITY_FLOOR) -> None:
        super().__init__(output_dim, init_std=init_std, std_type=std_type,
                         open_value=open_value, close_value=close_value)
        if not 0.0 <= open_probability_floor < 0.5:
            raise ValueError(f"open_probability_floor must be in [0, 0.5), got {open_probability_floor}.")
        self.open_probability_floor = float(open_probability_floor)

    def update(self, mlp_output: torch.Tensor) -> None:
        mean, logit = mlp_output[..., :-1], mlp_output[..., -1]
        eps = self.open_probability_floor
        p = (eps + (1.0 - 2.0 * eps) * torch.sigmoid(logit)).clamp(eps, 1.0 - eps)
        self._normal = Normal(mean, self._arm_std(mean))
        self._bernoulli = Bernoulli(probs=p)
        self._logit = torch.log(p) - torch.log1p(-p)


@configclass
class FlooredGaussianBernoulliDistributionCfg(GaussianBernoulliDistributionCfg):
    """Gaussian arm, Bernoulli gripper with a minimum open probability. See OPEN_PROBABILITY_FLOOR."""

    class_name: str = (
        "hsrlab.tasks.manager_based.pickplace.agents.rsl_rl_ppo_cfg:FlooredGaussianBernoulliDistribution"
    )
    open_probability_floor: float = OPEN_PROBABILITY_FLOOR


@configclass
class HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg(HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg):
    """The B3 recipe's agent with ONE change: a floor under the gripper's open probability.

    Everything else -- network, observations, critic, reward, task, action interface, PPO hyper-parameters -- is
    identical to :class:`HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg`, the agent seeds 42/43/44 were trained
    with. Intended for a warm-started continuation of `rsw2_s42` and `rsw2_s44` on the unchanged
    `HSRPickPlaceReleaseStopEnvCfg`, so the only difference against the run that produced seed 43 is the floor.
    """

    actor = RslRlMLPModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=FlooredGaussianBernoulliDistributionCfg(init_std=1.0),
    )


@configclass
class HSRPickPlaceHandDepthPPORunnerCfg(HSRPickPlaceDiscreteGripperCriticNormPPORunnerCfg):
    """Discrete gripper + normalised critic (the best PickPlace agent so far), with a CNN actor over the hand depth
    image. The critic stays an MLP on policy + privileged state (asymmetric actor-critic): the value needs no pixels."""

    obs_groups = {"actor": ["policy", "depth"], "critic": ["policy", "privileged"]}
    actor = RslRlCNNModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=GaussianBernoulliDistributionCfg(init_std=1.0),
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            output_channels=[16, 32, 32, 16], kernel_size=[5, 3, 3, 3], stride=[2, 2, 2, 2],
            padding="zeros", activation="elu",
        ),
    )
    experiment_name = "hsr_pickplace_depth"


@configclass
class HSRPickPlaceHandDepthFloorPPORunnerCfg(HSRPickPlaceHandDepthPPORunnerCfg):
    """CNN actor over the hand depth image, gripper open probability floored during sampling.

    The floor is what let the state-only recipe learn release from scratch (job 144); a camera arm compared against
    that one has to carry it too, or the comparison measures the floor rather than the camera."""

    actor = RslRlCNNModelCfg(
        hidden_dims=[256, 128, 64],
        activation="elu",
        obs_normalization=True,
        distribution_cfg=FlooredGaussianBernoulliDistributionCfg(init_std=1.0),
        cnn_cfg=RslRlCNNModelCfg.CNNCfg(
            output_channels=[16, 32, 32, 16], kernel_size=[5, 3, 3, 3], stride=[2, 2, 2, 2],
            padding="zeros", activation="elu",
        ),
    )


#: Discount factor for the long-horizon arm. See :class:`HSRPickPlaceDiscreteGripperFloorLongHorizonPPORunnerCfg`.
#:
#: At 60 Hz, gamma = 0.99 per control step gives an effective horizon of about 1/(1-gamma) = 100 steps
#: = 1.67 s inside a 24 s episode. 0.998 gives 500 steps = 8.3 s, which covers the approach, the grasp
#: and the carry rather than only the next second and a half.
LONG_HORIZON_GAMMA = 0.998


@configclass
class HSRPickPlaceDiscreteGripperFloorLongHorizonPPORunnerCfg(
    HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg
):
    """The adopted agent with ONE change: the discount factor.

    Why this and not another reward weight. `outputs/pickplace_behaviour/approach_and_table_contact.md`
    section 5(b)2 identified the discount as the dominant speed incentive and predicted, before the
    reward search ran, that no weight could fix the plunge. The search then closed negative across a
    2x2 factorial at 3000 iterations (internal file README.md (not released)), which is consistent.

    The mechanism, measured: gamma = 0.99 at 60 Hz means a reward collected 1 s later is worth 0.55x and
    10 s later 0.0025x. The policy latches success at a median 2.51 s; the scripted controller, which
    never knocks the cube and never touches the table before the grasp, takes 15.58 s. Under this
    discount, finishing 13 s earlier outweighs every weight in the reward set, so the policy is not
    hasty by accident -- it is hasty by construction. Re-weighting cannot change that ranking; the
    discount can.

    What this costs, stated because it is a real risk rather than a free win: a higher gamma raises the
    variance of the value target and lengthens credit assignment, so the arm may simply learn more
    slowly at the same iteration budget, and 3000 iterations may no longer be enough. It also
    invalidates the reasoning in `TerminationsCfg`, which argues in units of "gamma = 0.99 per step"
    about why the episode must not end on success. That argument needs re-checking for this arm before
    any result from it is adopted -- the ordering it protects (a released object on the target pays more
    than holding it there) is what unblocked the task in the first place.
    """

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.gamma = LONG_HORIZON_GAMMA


# ==========================================================================================
# The 30 Hz control-rate arm's agent (internal note sim_to_real_critical_path 0h)
# ==========================================================================================

#: Discount factor converted to hold the discount per unit TIME fixed at 30 Hz.
#:
#: ``gamma`` is per control step, so at 30 Hz an unchanged 0.99 doubles the effective horizon in
#: seconds -- 1/(1-gamma) = 100 steps is **1.67 s at 60 Hz and 3.33 s at 30 Hz**. That is not a
#: side effect worth ignoring: this project's own analysis
#: (`outputs/pickplace_behaviour/approach_and_table_contact.md` 5(b)2, and
#: :class:`HSRPickPlaceDiscreteGripperFloorLongHorizonPPORunnerCfg` above) identifies the discount
#: as **the dominant speed incentive** and the reason the policy plunges -- "hasty by
#: construction". A control-rate comparison that let the horizon double would mostly be measuring
#: the horizon.
#:
#: Discounting by ``gamma`` per 1/60 s is discounting by ``gamma**2`` per 1/30 s. Exact, not
#: approximate, and with no free parameter: 0.99**2 = 0.9801, giving 50 steps = 1.667 s, the 60 Hz
#: horizon to the millisecond.
GAMMA_30HZ = 0.99**2

#: GAE lambda, converted on the same principle.
#:
#: GAE's averaging horizon is set by the product ``gamma * lam``, so holding it fixed per unit time
#: needs ``(gamma*lam)_30 = (gamma*lam)_60**2``. With ``gamma_30 = gamma_60**2`` that reduces to
#: ``lam_30 = lam_60**2`` = 0.9025. Leaving lambda at 0.95 while gamma moves would change the
#: bias-variance trade-off as well as the horizon, which is a second uncontrolled change.
LAM_30HZ = 0.95**2


@configclass
class HSRPickPlaceDiscreteGripperFloor30HzPPORunnerCfg(
    HSRPickPlaceDiscreteGripperFloorCriticNormPPORunnerCfg
):
    """The adopted agent with its two per-step time-scale parameters converted for 30 Hz.

    Nothing else moves. ``num_steps_per_env`` (32), ``max_iterations``, the network, the learning
    rate, the entropy coefficient and the open-probability floor all stay, because those are
    **sample budget and capacity** and the right control for an RL comparison is to hold them
    fixed: 512 envs x 32 steps = 16384 env-steps per iteration at either rate, so both arms see
    the same number of policy samples per update and the same total.

    The open-probability floor deserves a note, because it looks rate-dependent and is not. It
    samples open with probability 1e-3 **per env-step**, so an episode at 30 Hz gets half as many
    exploratory opens -- but it also has twice as many episodes per iteration, and 16384 env-steps
    per iteration is the same either way. Exploration per unit of experience is unchanged.

    What is deliberately NOT claimed: that this is the *best* agent for 30 Hz. Tuning each rate to
    its own optimum would be a hyperparameter search, which the experiment's stop condition
    forbids. This holds the objective constant in physical time, which is what makes the two rates
    comparable at all.

    The converse arm -- 30 Hz with gamma left at 0.99, i.e. a deliberately doubled horizon -- is a
    legitimate but *different* question ("does a longer horizon help?"), and the repo already has
    ``...LongHorizonPPORunnerCfg`` for it. It is not this experiment.
    """

    def __post_init__(self):
        super().__post_init__()
        self.algorithm.gamma = GAMMA_30HZ
        self.algorithm.lam = LAM_30HZ
