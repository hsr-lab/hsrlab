# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""PickPlace on the HSR-C (``hsrc1s``) plant, for the robot-swap gap measurement.

This is a **separate file on purpose**. ``pickplace_env_cfg.py`` defines every published PickPlace
result; nothing here edits it, so no existing task id, config or number can move. The HSR-C
variants subclass the HSR-B ones and swap exactly two things.

Why it exists
-------------
On 2026-10-09 the lab robot was found to be an HSR-C while every HSRLab asset is an HSR-B
(**N22**, `the lab hardware record`). The pre-registered first response is a measurement, not a
retrain: run the **nine frozen HSR-B checkpoints** on the HSR-C plant and see what the swap costs.
Zero GPU-hours. The decision rule is on record in N22 -- within the 0.198 seed SD and the swap is
a documented correction; beyond it and the geometry is load-bearing.

What actually changes
--------------------
Only two things, which is the point:

1. ``scene.robot`` spawns the ``hsrc1s`` asset instead of ``hsrb4s``.
2. The ``ee_frame`` target moves to HSR-C's surviving wrist body with HSR-C's palm offset.

Everything else is untouched, and that is a *result* rather than an economy: the two robots share
every joint name, so the 29-D observation layout, the 6-D action layout, the reward terms, the
grasp criteria and the contact-sensor bodies are all identical. A frozen HSR-B checkpoint loads
and runs here with no adapter. If that had not been true, the gap measurement would have needed a
policy conversion and would no longer be measuring only the robot.

The `ee_frame` swap is not cosmetic. Fixed-joint merging removes ``wrist_roll_link`` on HSR-C, so
the HSR-B prim path resolves to nothing and a ``FrameTransformer`` built from it fails at startup
rather than silently -- which is the good outcome, but it does mean the swap is mandatory, not
optional. See :mod:`hsrlab.robots.hsr_c`.

A confound this measurement does NOT remove
-------------------------------------------
The arm action is ``EMAJointPositionToLimitsActionCfg(rescale_to_limits=True)``, so one action
unit is affine in the joint limits **present at runtime**. HSR-C's ``arm_roll`` window is 0.34 rad
narrower than HSR-B's, so the same action produces a slightly smaller excursion and a different
absolute target everywhere except the midpoint.

So what these variants measure is **geometry and action rescaling together**, which is what a
deployment decoding against the robot's own limits would experience. It is *not* a pure geometry
figure. Separating them needs a second arm with HSR-B's limits pinned for the decode, and that is
worth building only if this measurement comes back large -- if the swap is already inside the seed
SD, the decomposition is moot. Stated here so the number is not over-read later.
"""

from __future__ import annotations

from isaaclab.utils.configclass import configclass

from .... import mdp
from ....robots import hsr_c as C
from .. import hsrc_plant as _plant
from ..grasp import grasp_env_cfg as G
from .pickplace_env_cfg import (
    GRIPPER_OPEN_HOLD_STEPS,
    PICKPLACE_CRITERIA,
    HSRPickPlaceEnvCfg_PLAY,
    HSRPickPlaceFullyDeployableEnvCfg,
    HSRPickPlaceFullyDeployableEnvCfg_PLAY,
)

#: Bodies the finger contact sensors attach to. Identical on both robots -- asserted rather than
#: assumed, because a silently-missing contact sensor reads as "no contact" and the grasp reward
#: would then be measuring the robot swap and a broken sensor at the same time.
_CONTACT_BODIES = ("hand_l_distal_link", "hand_r_distal_link")


def use_hsrc1s(env_cfg) -> None:
    """Repoint an HSR-B PickPlace config at the HSR-C plant, in place.

    Applied in ``__post_init__`` after the parent has built the whole scene, so it overwrites
    rather than duplicating. Everything the parent decided about rewards, terminations,
    observations and actions is kept.

    The swap itself lives in :mod:`hsrlab.tasks.manager_based.hsrc_plant`, shared with Reach,
    Grasp and Navigation -- it is the same swap in all four and four copies would be four chances
    to drift. What stays here is the one check that is PickPlace's own: that both finger contact
    sensors survived it. A silently-missing contact sensor reads as "no contact", and the grasp
    reward would then be measuring the robot swap and a broken sensor at the same time.
    """
    _plant.use_hsrc1s(env_cfg)

    for side in ("l", "r"):
        sensor = getattr(env_cfg.scene, f"finger_contact_{side}", None)
        if sensor is None:
            raise AttributeError(
                f"finger_contact_{side} absent. The parent config is expected to declare both "
                "finger contact sensors; if that changed, this repointing is now incomplete and "
                "the grasp reward would read no contact on HSR-C."
            )
        expected = "{ENV_REGEX_NS}/Robot/" + C.BODY_REL_PATHS[f"hand_{side}_distal_link"]
        if sensor.prim_path != expected:
            raise AssertionError(
                f"finger_contact_{side} points at {sensor.prim_path!r}, not HSR-C's "
                f"{expected!r}. Its path runs through the wrist body that changed, so the sweep "
                "in hsrc_plant should have rewritten it; that it did not means the parent built "
                "the path some other way and this swap is incomplete."
            )


@configclass
class HSRPickPlaceFullyDeployableHSRCEnvCfg(HSRPickPlaceFullyDeployableEnvCfg):
    """Training variant. Not used by the gap measurement, which trains nothing.

    Present so the HSR-C plant is trainable without a second edit once the gap figure justifies
    it (plan Phase 4), and so ``scripts/train.py --task`` has a target that is not a Play config.
    """

    def __post_init__(self):
        super().__post_init__()
        use_hsrc1s(self)


@configclass
class HSRPickPlaceFullyDeployableHSRCEnvCfg_PLAY(HSRPickPlaceFullyDeployableEnvCfg_PLAY):
    """Evaluation variant -- this is what the gap measurement runs.

    Pairs with ``HSR-PickPlace-FullyDeployable-Play-v0`` on HSR-B: same episodes, same scoring,
    same pinned protocol (100 episodes, 16 envs, seed 1000, sampled gripper), one plant apart.
    """

    def __post_init__(self):
        super().__post_init__()
        use_hsrc1s(self)


#: Measured command-to-motion delay, in 60 Hz control steps, as a randomised inclusive range.
#:
#: the lab hardware record §9.1 and §10.6, plus the threshold-sensitivity analysis in §0b's
#: companion commit: onset is strongly threshold-dependent, with a median of 19.9 / 40.1 / 60.1 /
#: 110.2 ms under four detection rules against a 10 ms sampling floor. The two defensible anchors
#: are ~29 ms at the actuator and ~57 ms at the body, i.e. **1.7 to 3.4 steps**. So (2, 4) brackets
#: the measurement, where the committed HSR-B arm's fixed `ACTION_DELAY_STEPS = 2` sits at the
#: bottom of it.
#:
#: A range rather than a point because a fixed integer cannot represent a spread this wide, and a
#: policy that only ever meets one delay can rely on it. `DelayedAction` samples per environment
#: on reset.
HSRC_DELAY_STEPS = (2, 4)


@configclass
class HSRPickPlaceFullyDeployableHSRCLatencyEnvCfg(HSRPickPlaceFullyDeployableHSRCEnvCfg):
    """HSR-C plant **plus** the measured command delay -- the deployment configuration.

    This is the arm that answers the question the HSR-B results left open. The published
    `FullyDeployable` number (0.6067) deliberately **excludes** latency: `pickplace_env_cfg.py`
    records it as "the one measured gap that is not affordable (-0.345 at 33 ms, -0.203 at 17 ms)"
    and leaves it out. But 33 ms was an assumption, the measurement is ~29-57 ms, and a robot does
    not offer the option of excluding it.

    So the expectation going in is a loss, and possibly a large one: -0.345 was measured on HSR-B
    at a *fixed* 2 steps, and this stacks a wider randomised delay on top of HSR-C's already
    measured -0.168 geometry cost. If the two were additive the result would sit near 0.1, which
    would mean the deployment path does not survive its own plant.

    Two reasons it may not be that bad, both worth stating before the number lands so the
    interpretation is not retrofitted:

    * The -0.345 was measured on a policy trained against a fixed delay. Training against a
      *distribution* is a different problem and often an easier one -- a policy cannot overfit to
      one lag.
    * Perturbation costs in this project are consistently **sub-additive** (velocity limits alone
      0.122, perception alone 0.032, together 0.249 rather than 0.154 -- an internal record),
      and the one combination measured the other way round still did not simply add.

    Only the ARM command is delayed, matching the HSR-B latency arm exactly: it is the path the
    servo bus actually lags, and delaying the gripper too would confound this with a change to
    release timing, which the whole release recipe is built around.
    """

    def __post_init__(self):
        super().__post_init__()
        inner = self.actions.arm_action
        self.actions.arm_action = mdp.DelayedActionCfg(
            asset_name=inner.asset_name, wrapped=inner, delay_steps=HSRC_DELAY_STEPS,
        )


@configclass
class HSRPickPlaceFullyDeployableHSRCLatencyEnvCfg_PLAY(HSRPickPlaceFullyDeployableHSRCEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        inner = self.actions.arm_action
        self.actions.arm_action = mdp.DelayedActionCfg(
            asset_name=inner.asset_name, wrapped=inner, delay_steps=HSRC_DELAY_STEPS,
        )


# ==========================================================================================
# The 30 Hz control-rate arm
# ==========================================================================================
#
# Why this exists
# ---------------
# The latency arm above measured the deployment number at 0.3289, a cost of -0.207 against the
# no-latency HSR-C figure of 0.5356. That cost is paid in *control steps*, not in milliseconds:
# `DelayedAction` buffers whole steps, and the measured 29-57 ms spans 1.7-3.4 of them at 60 Hz.
# Nothing in simulation reduces the robot's 29-57 ms. But the same wall-clock delay spans *half*
# as many steps at 30 Hz -- 0.87 to 1.71, i.e. (1, 2).
#
# So the question is whether the -0.207 is a property of the delay or of its step count. Those
# are different claims with different consequences: if it is the step count, the deployment rate
# should be 30 Hz and most of the cost is recoverable at no hardware cost at all; if it is the
# delay itself, 30 Hz buys nothing and the number stands at 0.33.
#
# Holding the task constant while changing the rate
# -------------------------------------------------
# Halving the control rate is only a clean experiment if the *task* does not move with it, and
# four quantities in this task are specified in **steps**, so they would silently change meaning:
#
#   * `secure_steps` = 10 -- how long a grasp must hold to count as secure. 0.167 s at 60 Hz;
#     left alone it would become 0.333 s and the success detector would get stricter.
#   * `stable_steps` = 30 -- how long the placed object must rest. 0.5 s at 60 Hz; left alone,
#     1.0 s.
#   * `open_hold_steps` = 30 -- how long the gripper latch holds open. Also 0.5 s, and documented
#     in `pickplace_env_cfg.py` as deliberately equal to `stable_steps`.
#   * `delay_steps` -- the subject of the experiment.
#
# All four are converted, so every arm in the 2x2 scores the same task measured in seconds. The
# conversion is forced arithmetic, not a choice: each constant's own docstring states its value in
# seconds, and that is what is preserved. The halving is asserted against the 60 Hz values rather
# than computed blindly, so if an upstream edit moves `stable_steps` this fails loudly instead of
# converting the wrong number.
#
# What is deliberately NOT converted, and why
# -------------------------------------------
# `episode_length_s` stays at 24 s. Same wall-clock budget, half the decisions -- which is part of
# what the control arm is for.
#
# Reward weights stay. Isaac Lab multiplies every reward by `step_dt`, so a weight expressed per
# second is already rate-invariant and converting it would be the error.
#
# The curriculum schedules stay (`ACTION_RATE_LATE_STEP` = 400 x 32 env steps). They are learning
# schedules in policy updates, not physical times; holding them fixed holds the number of policy
# samples fixed, which is the right control for an RL comparison.
#
# **One acknowledged confound.** `action_rate_l2` penalises ||a_t - a_{t-1}||^2, and at 30 Hz a
# policy must take larger per-step steps to trace the same trajectory, so the same weight is a
# stronger smoothness penalty in physical terms. A rate-invariant version would divide the weight
# by 4 (matching w*||da||^2*dt to a per-second penalty on ||da/dt||^2 gives w ~ 1/dt^2). That is
# not done here, because changing a reward weight in the arm whose performance is being measured
# is indistinguishable from tuning it. The magnitude is recorded instead so the result can be read
# honestly: `pickplace_env_cfg.py` measures a trained policy's whole-episode `action_rate` return
# at about -12, roughly 1 % of what a correct trajectory earns. Unconverted at 30 Hz it is 4x per
# step over half as many steps, so about 2 %. Against the ~0.2 effect being chased that is small,
# but it is a real asymmetry and it works *against* the 30 Hz arms -- so a 30 Hz win is not
# explained by it, while a 30 Hz loss of a few points partly might be.

#: Physics stays at 120 Hz; only the policy rate changes. 4 x (1/120) = 1/30 s per control step.
CONTROL_RATE_30HZ_DECIMATION = 4

#: 60 Hz values every conversion is asserted against, so an upstream change cannot pass silently.
_SIXTY_HZ = {
    "decimation": 2,
    "secure_steps": 10,
    "stable_steps": 30,
    "open_hold_steps": 30,
    "ema_alpha": 0.3,
    "span_stall_eps": 2.0e-4,
}

#: The measured 29-57 ms command delay (the lab hardware record 9.1, 10.6) in 30 Hz control
#: steps: 0.87 to 1.71. (1, 2) brackets it exactly as (2, 4) brackets it at 60 Hz -- both are
#: 33.3-66.7 ms, which is the point: same wall-clock delay, half the steps.
HSRC_DELAY_STEPS_30HZ = (1, 2)

#: Low-pass weight on the arm joint targets, converted to hold the FILTER TIME CONSTANT fixed.
#:
#: This is the conversion that matters most, and it was missed on the first launch. An EMA
#: ``y_t = (1-a) y_{t-1} + a x_t`` has time constant ``tau = -dt / ln(1-a)``. At 60 Hz with
#: ``a = 0.3`` that is 47 ms (``grasp_env_cfg.ARM_ACTION_EMA_ALPHA`` documents "~40 ms, a cutoff
#: around 4 Hz"). Left alone at 30 Hz the SAME alpha gives **93 ms** -- double, on the interface
#: this project's own records call the biggest lever it has found, and comparable to the 29-57 ms
#: command delay the experiment is about.
#:
#: Holding tau fixed: ``(1 - a_30) = (1 - a_60)^2 = 0.49``, so ``a_30 = 0.51``. Forced arithmetic,
#: no free parameter: ``-(1/30) / ln(0.49) = 0.04673 s``, the 60 Hz value exactly.
ARM_EMA_ALPHA_30HZ = 1.0 - (1.0 - G.ARM_ACTION_EMA_ALPHA) ** 2

#: Settled-grip threshold, converted to hold the span SPEED fixed (N23).
#:
#: ``mdp/pickplace.py`` compares ``|span - prev_span|`` against this per control step, and that
#: test is the release gate of every ``FullyDeployable`` task. 0.2 mm per 60 Hz step is 12 mm/s;
#: left alone at 30 Hz it would be 6 mm/s, i.e. a gate twice as strict.
SPAN_STALL_EPS_30HZ = _SIXTY_HZ["span_stall_eps"] * 2.0

#: Divisor holding the action-rate penalty fixed in PHYSICAL terms.
#:
#: ``action_rate_l2`` penalises ||a_t - a_{t-1}||^2, and Isaac Lab multiplies a reward by
#: ``step_dt``. Matching ``w * ||da||^2 * dt`` to a per-second penalty on ||da/dt||^2 gives
#: ``w ~ 1/dt^2``, so halving the rate quadruples the weight's physical effect: divide by 4.
#:
#: Applied, unlike on the first launch where it was left alone and merely documented. The reason
#: for the change is consistency: once the filter, the discount and the gate are all being
#: converted on the principle "preserve the physical meaning", leaving one term unconverted
#: because it happens to be small is a weaker position than applying the principle throughout.
ACTION_RATE_RATE_DIVISOR = 4.0


def use_30hz(env_cfg) -> None:
    """Halve the control rate in place, holding the task AND the plant constant in physical time.

    Applied after the parent ``__post_init__`` has built the whole config, so it converts what the
    parent installed rather than racing it. Every conversion below is forced arithmetic with no
    free parameter, each asserted against its 60 Hz value so an upstream edit fails loudly rather
    than being converted from the wrong starting point.

    See internal note sim_to_real_critical_path 0h for the full list and each derivation, including
    the three quantities (EMA alpha, the discount, the settled-grip threshold) that were missed on
    the first launch and cost 18 runs.
    """
    if env_cfg.decimation != _SIXTY_HZ["decimation"]:
        raise ValueError(
            f"expected the 60 Hz parent (decimation {_SIXTY_HZ['decimation']}), got "
            f"{env_cfg.decimation}. Every conversion here assumes a 60 Hz baseline and would be "
            "wrong from any other rate."
        )
    env_cfg.decimation = CONTROL_RATE_30HZ_DECIMATION
    env_cfg.sim.render_interval = CONTROL_RATE_30HZ_DECIMATION

    # 1. The success detector's two hold durations. `pickplace_criteria` is a plain dict the parent
    #    copied from PICKPLACE_CRITERIA, so mutating it affects this config only.
    criteria = env_cfg.pickplace_criteria
    for key in ("secure_steps", "stable_steps"):
        want = _SIXTY_HZ[key]
        if PICKPLACE_CRITERIA[key] != want or criteria[key] != want:
            raise ValueError(
                f"{key} is {criteria[key]} (module default {PICKPLACE_CRITERIA[key]}), not the "
                f"{want} this conversion was derived against. Re-derive it in seconds first."
            )
        criteria[key] = want // 2

    # 2. The settled-grip threshold (N23). Absent from PICKPLACE_CRITERIA, so it is the dataclass
    #    default until set here; asserted so a future default change cannot slip past.
    from .... import mdp as _mdp  # noqa: PLC0415  -- local, to keep the module import graph flat

    if _mdp.pickplace.SPAN_STALL_EPS != _SIXTY_HZ["span_stall_eps"]:
        raise ValueError(
            f"SPAN_STALL_EPS is {_mdp.pickplace.SPAN_STALL_EPS}, not "
            f"{_SIXTY_HZ['span_stall_eps']}; re-derive SPAN_STALL_EPS_30HZ as a span speed."
        )
    criteria["span_stall_eps"] = SPAN_STALL_EPS_30HZ

    # 3. The gripper open latch.
    gripper = env_cfg.actions.gripper_action
    held = getattr(gripper, "open_hold_steps", None)
    if held is None:
        raise AttributeError(
            f"{type(gripper).__name__} has no `open_hold_steps`. The 30 Hz arm expects the latched "
            "gripper this task's release recipe is built around."
        )
    want = _SIXTY_HZ["open_hold_steps"]
    if held != want or GRIPPER_OPEN_HOLD_STEPS != want:
        raise ValueError(f"open_hold_steps is {held} (module default {GRIPPER_OPEN_HOLD_STEPS}).")
    gripper.open_hold_steps = want // 2

    # 4. The arm interface's filter time constant. MUST run before any DelayedAction wrapping,
    #    because the delay wrapper hides the EMA term behind `.wrapped`.
    arm = env_cfg.actions.arm_action
    alpha = getattr(arm, "alpha", None)
    if alpha is None:
        raise AttributeError(
            f"{type(arm).__name__} has no `alpha`. The 30 Hz arm expects the EMA arm interface; if "
            "the parent's interface changed, the filter time constant is no longer being held "
            "fixed and the rate comparison is confounded."
        )
    if alpha != _SIXTY_HZ["ema_alpha"]:
        raise ValueError(
            f"arm EMA alpha is {alpha}, not the {_SIXTY_HZ['ema_alpha']} ARM_EMA_ALPHA_30HZ was "
            "derived from. Re-derive it from the time constant."
        )
    arm.alpha = ARM_EMA_ALPHA_30HZ

    # 5. The action-rate penalty, in both places it is set: the initial weight and the weight the
    #    curriculum swaps in at ACTION_RATE_LATE_STEP. Missing the second would convert the term
    #    for the first 400 iterations of 3000 and leave it unconverted for the other 2600.
    env_cfg.rewards.action_rate.weight /= ACTION_RATE_RATE_DIVISOR
    curr = getattr(env_cfg.curriculum, "action_rate", None)
    if curr is None or "weight" not in getattr(curr, "params", {}):
        raise AttributeError(
            "curriculum.action_rate with a `weight` param is required; the late weight would "
            "otherwise stay unconverted for most of training."
        )
    curr.params["weight"] = curr.params["weight"] / ACTION_RATE_RATE_DIVISOR


def _delay_arm(env_cfg) -> None:
    """Delay only the ARM command, matching both 60 Hz latency arms exactly."""
    inner = env_cfg.actions.arm_action
    env_cfg.actions.arm_action = mdp.DelayedActionCfg(
        asset_name=inner.asset_name, wrapped=inner, delay_steps=HSRC_DELAY_STEPS_30HZ,
    )


@configclass
class HSRPickPlaceFullyDeployableHSRC30HzEnvCfg(HSRPickPlaceFullyDeployableHSRCEnvCfg):
    """30 Hz, no latency -- the **control arm**, and it is not optional.

    Without it a 30 Hz latency result is uninterpretable: a change could be the delay spanning
    fewer steps, or simply the halved control authority, and the two have opposite implications.
    With it the 2x2 ({60, 30} Hz x {no latency, latency}) gives the interaction directly, which is
    the quantity the question is actually about.
    """

    def __post_init__(self):
        super().__post_init__()
        use_30hz(self)


@configclass
class HSRPickPlaceFullyDeployableHSRC30HzEnvCfg_PLAY(HSRPickPlaceFullyDeployableHSRCEnvCfg_PLAY):
    def __post_init__(self):
        super().__post_init__()
        use_30hz(self)


@configclass
class HSRPickPlaceFullyDeployableHSRC30HzLatencyEnvCfg(HSRPickPlaceFullyDeployableHSRC30HzEnvCfg):
    """30 Hz plus the same measured wall-clock delay -- the candidate deployment configuration.

    Same robot, same task in seconds, same 29-57 ms. The only difference from the 0.3289 arm is
    that the delay now spans 1-2 control steps instead of 2-4.
    """

    def __post_init__(self):
        super().__post_init__()
        _delay_arm(self)


@configclass
class HSRPickPlaceFullyDeployableHSRC30HzLatencyEnvCfg_PLAY(
    HSRPickPlaceFullyDeployableHSRC30HzEnvCfg_PLAY
):
    def __post_init__(self):
        super().__post_init__()
        _delay_arm(self)


# ==========================================================================================
# The NOMINAL task on HSR-C -- for the scripted comparison, not for RL
# ==========================================================================================
#
# Why a second HSR-C evaluation config exists
# -------------------------------------------
# The first HSR-B/HSR-C scripted comparison (0j) was run on `FullyDeployable`, because that is
# the arm every HSR-C RL number uses. That turned out to confound two things. The authoritative
# scripted reference (internal note pickplace_validation, 100 trials, seed 11, `HSR-PickPlace-Play-v0`)
# is **reached 1.00, secure grasp 1.00, transport 0.94, release 0.81, success 0.78**. On
# `FullyDeployable` the same controller scored 0.938 / 0.562 -- so the deployable configuration,
# with its declared velocity limits and its substituted grasp gate, costs the SCRIPTED controller
# about 0.22 on its own, almost all of it after the grasp.
#
# Comparing plants on that arm therefore measures the controller fighting velocity limits as much
# as it measures the robot. This config is the clean comparison: the nominal task, where HSR-B's
# scripted controller is at its documented best and its grasp rate is a flat 1.00, so any HSR-C
# grasp loss is attributable to the plant rather than to the arm's handicaps.
#
# Evaluation only. There is deliberately no training variant: the nominal task is not the
# deployment path, and adding a trainable HSR-C nominal arm would invite exactly the
# apples-to-oranges comparison this file exists to avoid.


@configclass
class HSRPickPlaceHSRCEnvCfg_PLAY(HSRPickPlaceEnvCfg_PLAY):
    """The nominal PickPlace task on the HSR-C plant. Scripted comparison only.

    Pairs with `HSR-PickPlace-Play-v0`, which is what `docs/pickplace_validation.md`'s
    0.78 reference was measured on -- same episodes, same criteria, same scripted controller, one
    plant apart.
    """

    def __post_init__(self):
        super().__post_init__()
        use_hsrc1s(self)


# ==========================================================================================
# Surface friction from the robot's own description (internal note sim_to_real_critical_path 0n)
# ==========================================================================================
#
# What this closes
# ----------------
# an internal record gap 6 records friction as "absent from the simulation entirely". Verified
# rather than inherited: `staticFriction` appears **0 times** and `PhysicsMaterial` **0 times**
# across `hsrb4s_hsrlab_mipj.usda` and all four of its payload layers, and the only
# `material:binding` entries are visual. Every robot contact therefore runs on the PhysX scene
# default, while both URDFs specify mu1 = 1.0 on all twelve hand links and both drive wheels, 0.9
# on the shell and 0.1 on the passive casters -- with mu1 == mu2 throughout.
#
# Why it is worth closing on its own terms, independently of any score
# -------------------------------------------------------------------
# A simulated hand with roughly half its real finger friction under-grips. The object is
# deliberately high-friction (1.2/1.0, `grasp_env_cfg`: "the grasp is friction-held"), so the
# effective finger-object friction is avg(0.5, 1.2) = 0.85 where the robot's description implies
# avg(1.0, 1.2) = 1.1 -- about 29 % low. A policy that compensates by leaning on an artificially
# sticky object is learning something that will not hold on hardware, and that is a sim-to-real
# defect whether or not it moves the success rate.
#
# What it is NOT
# --------------
# Not a tuning knob, and not the `--object_friction` probe from §0n. That probe raised the
# **object's** material to 2.0/1.8, which also changes object-TABLE friction -- a cube that will
# not slide or settle -- and cost the grasp 1.00 -> 0.87. This changes only the robot's own
# surfaces, to the values its own description gives, and touches the object not at all.
#
# A SEPARATE variant, never an edit
# ---------------------------------
# Binding materials changes the plant, and every published PickPlace number was measured on an
# asset that has none. So this is a new task id. The expectation is recorded before the run:
# fewer drops (the hold gains margin) and a grasp rate that should NOT fall, because unlike the
# object probe nothing here makes the cube harder to position. If the grasp does fall, the
# interesting question is why a more accurate robot is harder to grasp with.


@configclass
class HSRPickPlaceFrictionEnvCfg_PLAY(HSRPickPlaceEnvCfg_PLAY):
    """Nominal PickPlace with the robot's URDF surface friction bound. Scripted comparison."""

    def __post_init__(self):
        super().__post_init__()
        _use_urdf_surface_friction(self)


@configclass
class HSRPickPlaceFullyDeployableFrictionEnvCfg_PLAY(HSRPickPlaceFullyDeployableEnvCfg_PLAY):
    """The deployment arm's evaluation config with URDF surface friction bound."""

    def __post_init__(self):
        super().__post_init__()
        _use_urdf_surface_friction(self)


def _use_urdf_surface_friction(env_cfg) -> None:
    """Re-spawn the robot with :data:`hsr.URDF_SURFACE_FRICTION`, keeping everything else.

    Rebuilt through the same factory the parent used rather than mutated in place, because the
    friction map has to reach the spawn hook and the parent may have chosen the plain
    ``UsdFileCfg`` that has no field for it.

    The rebuild reinstates ``hsr.py``'s actuator defaults, so the parent's actuator configs are
    carried over wholesale. Re-applying the base-hold stiffness alone was not enough: on a
    `FullyDeployable` parent the rebuild also dropped ``arm.velocity_limit_sim``, which is one of
    the three things that arm's own docstring says makes it deployable.
    """
    from ....robots import hsr as _H

    previous = env_cfg.scene.robot
    contact_bodies = list(getattr(previous.spawn, "contact_report_bodies", []) or [])
    env_cfg.scene.robot = _H.hsr_articulation_cfg(
        prim_path=previous.prim_path,
        contact_report_bodies=contact_bodies,
        surface_friction=dict(_H.URDF_SURFACE_FRICTION),
    )
    _plant.carry_over_actuators(previous, env_cfg.scene.robot)


# ==========================================================================================
# The deployment candidate: HSR-C + 30 Hz + measured latency + the robot's own friction
# ==========================================================================================
#
# Why this arm, and why it is the one that matters
# ------------------------------------------------
# Two results from 2026-10-11/12 point at the same configuration:
#
# * §0s: at 30 Hz the measured 29-57 ms delay costs **nothing detectable** (+0.054, t = 0.49 on
#   live seeds) where at 60 Hz it cost -0.21, because the same wall-clock delay spans 0.9-1.7
#   control steps instead of 1.7-3.4. The deployment number moved 0.33 -> 0.57.
# * §0o: the converted asset carries **no physics material at all**, so every robot contact runs
#   on the PhysX scene default of 0.5 while both URDFs specify 1.0 on each hand link. Binding the
#   robot's own values cut the scripted drop rate 0.20 -> 0.03 with the grasp rate unchanged.
#
# The 0.57 was measured on the plant WITHOUT the friction fix. So the best deployment number this
# project has is standing on a plant that is wrong about its own gripper, in the direction that
# flatters nothing: a hand with roughly 29 % less finger friction than the robot's description
# under-grips, and a policy that compensates by leaning on an artificially sticky object (the cube
# is deliberately 1.2/1.0) is learning something that will not hold on hardware.
#
# This composes both. It is the configuration an actual deployment should use, and the first one
# where every plant parameter is either measured on the robot or taken from its own description.
#
# EXPECTATION, recorded before the runs
# -------------------------------------
# No strong prior on the mean. The friction fix removed drops in the SCRIPTED controller but did
# not move its success (0.85 -> 0.86), because 15 of its 20 drops were recoverable (§0o) -- so the
# honest prediction is that it does not move the policy's success either, and the reason to do it
# is plant correctness rather than score. What would be genuinely informative is the **dead-seed
# count**: the latency arms have 0 of 21 across both rates against 3 of 21 for the controls
# (Fisher p = 0.232, §0s), and a firmer grip is one plausible route to that, so another 0-of-12
# would strengthen an observation that is currently only suggestive.
#
# A DROP would be the interesting outcome: it would mean the policies had been relying on the
# missing friction, which is exactly the sim-to-real trap the fix exists to close.


def _use_urdf_surface_friction_hsrc(env_cfg) -> None:
    """Re-spawn the HSR-C robot with the URDF's surface friction, keeping the HSR-C asset.

    Deliberately NOT the HSR-B helper in this file's sibling section. That one rebuilds through
    ``hsr.hsr_articulation_cfg``, which spawns **hsrb4s** -- so composing it onto an HSR-C config
    would silently swap the robot back and produce an arm labelled HSR-C that is not. The asset is
    asserted below rather than trusted.
    """
    from ....assets.hsr_usd import default_usd_path as _usd
    from ....robots import hsr as _H
    from ....robots import hsr_c as _C

    previous = env_cfg.scene.robot
    contact_bodies = list(getattr(previous.spawn, "contact_report_bodies", []) or [])
    env_cfg.scene.robot = _C.hsr_c_articulation_cfg(
        prim_path=previous.prim_path,
        contact_report_bodies=contact_bodies,
        surface_friction=dict(_H.URDF_SURFACE_FRICTION),
    )
    # Carries the base-hold stiffness AND the declared arm velocity limits. This is the
    # deployment candidate; it was running without the latter.
    _plant.carry_over_actuators(previous, env_cfg.scene.robot)
    expected = _usd(robot=_C.ROBOT)
    got = str(env_cfg.scene.robot.spawn.usd_path)
    if got != expected:
        raise ValueError(
            f"surface friction rebuilt the robot from {got!r}, expected the hsrc1s asset "
            f"{expected!r}. An HSR-C arm must not fall back to hsrb4s."
        )


@configclass
class HSRPickPlaceFullyDeployableHSRC30HzLatencyFrictionEnvCfg(
    HSRPickPlaceFullyDeployableHSRC30HzLatencyEnvCfg
):
    """The deployment candidate. HSR-C plant, 30 Hz, measured delay, URDF surface friction."""

    def __post_init__(self):
        super().__post_init__()
        _use_urdf_surface_friction_hsrc(self)


@configclass
class HSRPickPlaceFullyDeployableHSRC30HzLatencyFrictionEnvCfg_PLAY(
    HSRPickPlaceFullyDeployableHSRC30HzLatencyEnvCfg_PLAY
):
    def __post_init__(self):
        super().__post_init__()
        _use_urdf_surface_friction_hsrc(self)


# ---------------------------------------------------------------------------------------------
# PRE-REGISTRATION: pi_arm on the deployment configuration (2026-10-14)
# ---------------------------------------------------------------------------------------------
#
# QUESTION. The monolithic deployment policy scores 0.5482 +/- 0.1533 over 11 seeds on the
# corrected plant (§0t). The MODULAR path -- scripted base + a target-free policy arm -- has never
# been trained on that configuration at all; `HSR-PickPlace-PickOnly-v0` exists only on the HSR-B
# 60 Hz plant. So the two candidate deployment paths cannot be compared, and one of them is the
# safer one to put on a robot first: the modular path carries no base-policy risk, because the base
# is scripted.
#
# Does pi_arm, trained on the deployment configuration, reach a secure-grasp rate that makes the
# modular path a credible alternative to the monolithic policy?
#
# DECISION RULE, fixed in advance.
#   * secure_grasp >= 0.86 (what the EMA arm reaches on HSR-B, the figure PickOnly was judged
#     against originally) -> the pick skill survives the deployment configuration, and the modular
#     path is carried forward as the primary hardware candidate.
#   * secure_grasp in [0.60, 0.86) -> survives but degraded; report both paths and let the hardware
#     bridge result choose, since the modular path's advantage is risk, not score.
#   * secure_grasp < 0.60 -> the target-free pick does NOT survive HSR-C + 30 Hz + latency. The
#     modular path is withdrawn as a deployment candidate and the monolithic 0.5482 stands alone.
#
# NOT the success rate. Place WILL fail: a policy that cannot see the target cannot place on it,
# which is arithmetic, not a result (see `_drop_target_from_actor`'s docstring). Reading success
# here would repeat the error §0e made.
#
# STOP CONDITION. One seed, ~200 iterations, as a smoke test FIRST -- flat learning stops it there
# and no pack is launched (Phase 4's G3). If it learns, 6 seeds at 3000 iterations, two packs, one
# per node. Nothing beyond that without a new pre-registration.
#
# BUDGET NOTE. 30 Hz is decimation 4, so each policy step costs twice the physics of the 60 Hz
# arms: a 3000-iteration run takes ~22 h and the pack **must** be submitted with `--time` of about
# 24 h. The 12-hour default silently truncated seed 50 of the deployment candidate (§0t).


@configclass
class HSRPickPlacePickOnlyHSRC30HzLatencyFrictionEnvCfg(
    HSRPickPlaceFullyDeployableHSRC30HzLatencyFrictionEnvCfg
):
    """pi_arm on the deployment configuration: HSR-C, 30 Hz, measured delay, URDF friction, no target.

    The target is removed from the ``policy`` group only. The critic group is ``privileged`` and is
    left untouched: verified 2026-10-14 to carry 11 active terms against the policy's 10, identical
    to `HSR-PickPlace-PickOnly-v0`. So this differs from the deployment candidate in the actor's
    observation and in nothing else, which is what makes the comparison interpretable.

    Verified on construction: decimation 4 (30.0 Hz at sim.dt 1/120), the ``hsrc1s`` asset, 21
    surface-friction bodies, and both target terms None.
    """

    def __post_init__(self):
        super().__post_init__()
        from .pickplace_env_cfg import _drop_target_from_actor

        _drop_target_from_actor(self)
        if self.observations.policy.target_position is not None:
            raise ValueError("target_position survived _drop_target_from_actor")
        if self.observations.policy.object_target_offset is not None:
            raise ValueError("object_target_offset survived _drop_target_from_actor")


@configclass
class HSRPickPlacePickOnlyHSRC30HzLatencyFrictionEnvCfg_PLAY(
    HSRPickPlaceFullyDeployableHSRC30HzLatencyFrictionEnvCfg_PLAY
):
    def __post_init__(self):
        super().__post_init__()
        from .pickplace_env_cfg import _drop_target_from_actor

        _drop_target_from_actor(self)


def _couple_torso_to_arm_lift(env_cfg) -> None:
    """Swap the arm action's class for the torso-coupled one, changing nothing else.

    The deployment arm wraps its EMA action inside a ``DelayedActionCfg``, so the term to modify is
    ``arm_action.wrapped``, not ``arm_action``. Both shapes are handled and the one found is
    asserted, because silently editing the wrong level would leave the torso unwritten while the
    task id claimed otherwise -- the exact failure mode N32 is about.
    """
    from .... import mdp as _mdp

    term = env_cfg.actions.arm_action
    inner = getattr(term, "wrapped", None)
    target = inner if inner is not None else term
    expected = "EMAJointPositionToLimitsActionCfg"
    if type(target).__name__ != expected:
        raise ValueError(
            f"expected the arm action to be {expected} (optionally wrapped in DelayedActionCfg), "
            f"found {type(term).__name__}"
            + (f" wrapping {type(inner).__name__}" if inner is not None else "")
            + ". Refusing to couple the torso to an action term this was not written against."
        )
    coupled = _mdp.TorsoCoupledEMAJointPositionToLimitsActionCfg(
        **{f.name: getattr(target, f.name) for f in __import__("dataclasses").fields(target)
           if f.name != "class_type"}
    )
    if inner is not None:
        term.wrapped = coupled
    else:
        env_cfg.actions.arm_action = coupled

# ---------------------------------------------------------------------------------------------
# PRE-REGISTRATION: does writing the torso target change the deployment number? (2026-10-16)
# ---------------------------------------------------------------------------------------------
#
# QUESTION. N32: nothing in the task action path has ever written `torso_lift_joint`'s target, so
# the torso actuator holds 0.0 while the URDF mimic drags the joint toward 0.5 * arm_lift. Measured
# with the posture held fixed and settling verified, the arm settles **20-48 mm below its commanded
# height**, worst at LOW arm heights -- which is where a tabletop grasp happens. Writing the target
# removes the height dependence entirely and leaves a constant 6.67 mm. The real robot tracks the
# same joint to 0.03 mm.
#
# Against a 50 mm success threshold and a measured -0.360 cost for a 20 mm one-shot pose error,
# does correcting this change the deployment number (§0t: 0.5482 +/- 0.1533 over 11 seeds)?
#
# EXPECTATION, written before the runs. Unlike the friction fix (§0t), there IS a prior here, and
# it points UP: the defect is a systematic vertical position error of the same order as the success
# threshold, concentrated exactly where the grasp happens. But two reasons for caution against
# expecting a large gain:
#   * the policy TRAINS in the defective plant, so it learns to compensate -- the sag is consistent,
#     not noisy, and a learned offset absorbs a consistent error. §0t's friction fix had the same
#     structure and moved nothing.
#   * what the defect really costs is sim-to-real TRANSFER, not simulated success: a policy that has
#     learned to compensate for a 20-48 mm sag will systematically mis-reach on a robot that does
#     not sag. That cost does not appear in any simulated number, so a null result here would NOT
#     mean the fix is unnecessary.
#
# DECISION RULE, fixed in advance.
#   * difference inside the MDE -> no detectable change in simulated success. Adopt anyway, on
#     CORRECTNESS grounds and on the transfer argument above, exactly as §0t adopted the friction
#     fix. NOT reportable as "the torso target does not matter".
#   * difference above the MDE and positive -> the defect was costing simulated success too; report
#     the deployment number from the corrected plant.
#   * difference below -MDE -> the policies were exploiting the sag. That is the most interesting
#     outcome and the strongest possible argument for the fix, since exploiting a plant defect is
#     precisely what does not transfer.
#
# STOP CONDITION. One seed, ~200 iterations, as a smoke test first. Then 6 seeds at 3000 iterations
# paired against §0t's seeds 42-47, two packs with `--time=24:00:00` (30 Hz needs it; §0t's seed 50
# was truncated by the 12-hour default). Nothing beyond that without a new pre-registration.
#
# NOT TOUCHING THE PUBLISHED PLANT. No existing task selects the coupled action; this variant is
# the only path to it, so every published figure keeps its plant.


@configclass
class HSRPickPlaceFullyDeployableHSRC30HzLatencyFrictionTorsoEnvCfg(
    HSRPickPlaceFullyDeployableHSRC30HzLatencyFrictionEnvCfg
):
    """The deployment candidate plus the torso target the action path never wrote (N32)."""

    def __post_init__(self):
        super().__post_init__()
        _couple_torso_to_arm_lift(self)


@configclass
class HSRPickPlaceFullyDeployableHSRC30HzLatencyFrictionTorsoEnvCfg_PLAY(
    HSRPickPlaceFullyDeployableHSRC30HzLatencyFrictionEnvCfg_PLAY
):
    def __post_init__(self):
        super().__post_init__()
        _couple_torso_to_arm_lift(self)
