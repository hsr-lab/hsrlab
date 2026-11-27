# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""The PickPlace reward search space, the patch format, and the ordering constraint.

This module is deliberately **dependency-free**: no ``isaaclab``, no ``torch``, no
``optuna`` import at module scope. It is loaded by two different interpreters:

- internal file tune_rewards.py (not released) (the Optuna driver, a plain venv with optuna in it),
  which loads this file directly by path and never imports the ``hsrlab`` package;
- ``hsrlab.tuning.env_cfg`` (inside Isaac Lab's interpreter), which applies the
  sampled patch to the task config.

One definition, two readers, so the driver and the environment cannot drift.

Ordering constraint
-------------------
internal note pickplace_validation establishes the ordering the whole task rests on:
with the object gripped and resting on the target, **releasing must pay more per
second than holding**. A configuration that breaks it teaches the policy never to
let go (measured: with a success termination, "hold forever" returned 483 against
287 for placing, and every policy trained against it kept the cube).

Reward weights in Isaac Lab are per-step and multiplied by ``step_dt`` (1/60 s
here), so a term's contribution in *reward per second* is exactly its weight times
its value. At the decision point -- object gripped, ``secure_grasp`` and
``transported`` latched, object at rest height inside the placement tolerance --
the terms evaluate to:

===========================  =====================================================
term                         value in that state
===========================  =====================================================
``grasped``                  1
``secure_hold``              1
``transport_coarse/fine``    1        (``dxy`` = 0 -> ``1 - tanh(0)``)
``place_descend(_coarse)``   1        (``z`` = rest -> ``1 - tanh(0)``)
``place_descend_linear``     1        (``z`` = rest -> ``1 - 0``)
``lift_to_clearance``        0        (gated off by ``near_target``)
``overshoot``                0        (``z`` far below ``rest + 0.25``)
``placed``                   0        (fingers still on the object)
``release_on_target``        0        (gripper commanded closed)
===========================  =====================================================

so ``HOLD_RATE`` = grasped + secure_hold + transport_coarse + transport_fine +
place_descend + place_descend_coarse + place_descend_linear.

Once the object is released in the tolerance, ``_not_done`` switches every holding
term off and only ``placed`` pays: ``RELEASE_RATE`` = ``placed``.

The reaching, action-rate and joint-velocity terms are left out of both sides: they
are ungated and roughly equal in the two states, so they cancel. They are small --
the model is checked against measurement below.

Validation of the model against the measured rates (default weights):

    analytic hold    = 10 + 5 + 5 + 10 + 8 + 4 + 10 = 52     measured 49.2  (-5 %)
    analytic release = 80                                    measured 79.9  (-0 %)

Enforcement: **by construction, not by rejection.** ``placed`` is never sampled as
a free weight. It is always derived as ``hold_rate * placed_ratio`` with
``placed_ratio >= MIN_PLACED_RATIO``. Every sample therefore satisfies the ordering
exactly, no trial is wasted on a rejected draw, and TPE spends its modelling budget
on the quantity that actually matters (the size of the release premium) rather than
on an absolute weight whose admissible range moves with every other parameter.
``check_ordering`` re-asserts the invariant on the finished patch as a belt-and-
braces check, and internal file validate_release_curriculum.py (not released) confirms it in
simulation on the best trial only (it costs a full Isaac start-up, so running it per
trial would roughly double the study).
"""

from __future__ import annotations

import math

__all__ = [
    "BASELINE",
    "HOLD_TERMS",
    "MIN_PLACED_RATIO",
    "PARAMS",
    "SPACES",
    "build_patch",
    "check_ordering",
    "default_raw",
    "describe",
    "hold_rate",
    "release_rate",
    "suggest",
]


# --------------------------------------------------------------------------------------
# Baseline: the weights HSR-PickPlace-DGCN-FreeGraspFloor-v0 was measured with
# (pickplace_env_cfg.RewardsCfg + _release_stop_and_descent's place_descend_linear).
# --------------------------------------------------------------------------------------
BASELINE = {
    "reaching_far": -0.5,
    "reaching_coarse": 1.0,
    "reaching_coarse_std": 0.30,
    "reaching_fine": 3.0,
    "reaching_fine_std": 0.08,
    "grasped": 10.0,
    "secure_hold": 5.0,
    "lift_to_clearance": 5.0,
    "overshoot": -5.0,
    "transport_coarse": 5.0,
    "transport_fine": 10.0,
    "place_descend": 8.0,
    "place_descend_coarse": 4.0,
    "place_descend_linear": 10.0,
    "place_descend_linear_span": 0.15,
    "release_on_target": 20.0,
    "placed": 80.0,
    "success_bonus": 200.0,
    "action_rate": -5.0e-3,
    "action_rate_late": -1.0e-1,
    "joint_vel": -1.0e-4,
    "joint_vel_late": -1.0e-3,
}

HOLD_TERMS = (
    "grasped",
    "secure_hold",
    "transport_coarse",
    "transport_fine",
    "place_descend",
    "place_descend_coarse",
    "place_descend_linear",
)
"""Terms that pay, at value 1, while the object is held at rest on the target."""

APPROACH_FULL = {
    "pregrasp_displacement": -200.0,
    "pregrasp_env_contact": -10.0,
    "approach_speed": -5.0,
    "approach_tilt": -10.0,
}
"""The hand-set approach weights (pickplace_env_cfg.APPROACH_WEIGHTS). Sampled as a fraction of these; at
fraction 1.0 no seed learned to carry at all, so the useful range is expected to be well below it."""

MIN_PLACED_RATIO = 1.30
"""Smallest release premium a sample may have. The validated configuration sits at
80 / 52 = 1.54 analytic (79.9 / 49.2 = 1.62 measured); 1.30 keeps a 30 % per-second
premium for letting go, which is well outside the +-5 % error of the analytic model
against the measured rates, while still letting the search halve or double the
individual holding terms."""

BASELINE_PLACED_RATIO = BASELINE["placed"] / sum(BASELINE[t] for t in HOLD_TERMS)  # 1.538...

# Fixed couplings, so the search does not spend dimensions on ratios the task has
# already fixed by validation (coarse/fine pairs were introduced as a pair, at 1:2).
TRANSPORT_COARSE_FRACTION = BASELINE["transport_coarse"] / BASELINE["transport_fine"]  # 0.5
PLACE_DESCEND_COARSE_FRACTION = BASELINE["place_descend_coarse"] / BASELINE["place_descend"]  # 0.5


# --------------------------------------------------------------------------------------
# Search space
# --------------------------------------------------------------------------------------
def _p(name, low, high, default, log=True, sign=1.0, why=""):
    return {"name": name, "low": low, "high": high, "default": default, "log": log, "sign": sign, "why": why}


PARAMS = [
    # -- approach and contact. 62-99 % of episodes knock the object more than 3 cm
    #    before any grasp, and the pipeline loses 0.23 between reached (1.00) and
    #    secure grasp (0.77): these are the terms that decide how the hand arrives.
    #    None of them enters the ordering constraint, so they get the wide range
    #    (x0.2 .. x5 of the validated value).
    _p("reaching_far", 0.1, 2.5, 0.5, sign=-1.0,
       why="L2 pull on the hand-object distance. Too strong and the hand drives straight through the cube "
           "(the knock); too weak and the coarse/fine tanh terms saturate before contact."),
    _p("reaching_coarse", 0.2, 5.0, 1.0,
       why="Long-range tanh approach (std 30 cm). Sets how much of the return is earned just by getting close, "
           "i.e. how much a policy loses by slowing down for the last 5 cm."),
    _p("reaching_fine", 0.6, 15.0, 3.0,
       why="Short-range tanh approach (std 8 cm). The term that competes with `grasped`: if it out-pays the "
           "grasp it rewards hovering at the cube, if it under-pays there is no gradient into the pads."),
    _p("reaching_fine_std", 0.03, 0.16, 0.08,
       why="Width of the fine approach. Narrower means the reward only appears once the cube is nearly between "
           "the pads, which is exactly the last 5 cm where the knocks happen."),
    # -- the four pre-grasp approach terms (hsrlab.mdp.pp_pregrasp_*, pp_approach_*). Sampled as a FRACTION of the
    #    hand-set values in APPROACH_WEIGHTS, uniform on [0, 1] so that 0 (the term switched off, i.e. the arm that
    #    scores 0.43-0.53) is inside the space. Measured 2026-09-20: at the full hand-set values all three seeds of
    #    both arms never learned to carry at all -- transported 0.000 from iteration 0 to 3000 -- because the
    #    approach penalty is immediate while the grasp reward is delayed. The search decides how much is
    #    affordable. LOG-uniform over [0.002, 0.25] after the 2026-09-23 study: sampling the fractions uniformly
    #    on [0, 1] put at least one penalty above 0.20 of full strength in ALL 44 sampled trials (median 0.855),
    #    every one of which carried nothing at all by iteration 700, so the other 15 dimensions were never
    #    explored. Four independent uniform draws land all four below 0.05 about once in 170 000 trials. The
    #    penalties now get their own study; 0.002 is "effectively off" and remains reachable.
    _p("approach_displacement_frac", 0.002, 0.25, 0.002, log=True,
       why="Fraction of the -200 per-metre charge on pre-grasp object displacement. The knock is the single "
           "largest loss (clean approaches succeed 0.88, knocked 0.29) but charging it fully suppressed the "
           "approach entirely."),
    _p("approach_env_contact_frac", 0.002, 0.25, 0.002, log=True,
       why="Fraction of the -10 per-step charge for the fingers pressing on something that is not the object "
           "before a grasp exists (a lower bound: only the distal links report contact)."),
    _p("approach_speed_frac", 0.002, 0.25, 0.002, log=True,
       why="Fraction of the -5 squared-closing-rate cost near the object. This is the term meant to buy a "
           "decelerating approach rather than a 0.43 m/s plunge."),
    _p("approach_tilt_frac", 0.002, 0.25, 0.002, log=True,
       why="Fraction of the -10 tilt-weighted version of the same. Largely correlated with approach_speed; the "
           "search is expected to be able to zero it."),
    _p("action_rate", 1.0e-3, 2.5e-2, 5.0e-3, sign=-1.0,
       why="Smoothness. The Grasp gate picked -5e-3 -> -1e-1 at iteration 400 for a task with no carry phase; "
           "a knock before grasp is an approach-velocity problem, so this is the most direct lever on it. "
           "The late curriculum value is scaled by the same factor (see build_patch)."),
    _p("joint_vel", 2.0e-5, 5.0e-4, 1.0e-4, sign=-1.0,
       why="Bounded joint-velocity penalty, the other half of approach speed. Late curriculum value scaled too."),
    # -- grasp and hold. In the ordering sum, so the range is x0.5 .. x2 of validated:
    #    the release premium is derived from these, and staying within 2x keeps the
    #    total reward scale (and therefore PPO's value targets) near the measured run.
    _p("grasped", 5.0, 20.0, 10.0,
       why="Pays for a bilateral contact grasp. Raising it buys grasp attempts at the cost of shrinking the "
           "relative value of everything after the grasp."),
    _p("secure_hold", 2.5, 10.0, 5.0,
       why="Pays for keeping the grasp. The 0.77 -> 0.72 loss between secure grasp and carried is a hold "
           "failure during transport."),
    # -- lift and carry. Not in the ordering sum (both are zero at the decision point).
    _p("lift_to_clearance", 1.0, 25.0, 5.0,
       why="The only term that pays for getting the cube off the table. Sliding to the target instead of "
           "lifting was a measured failure mode, and this is what outbids it."),
    _p("transport_fine", 5.0, 20.0, 10.0,
       why="Carry accuracy (std 4 cm). transport_coarse is tied at half of it, the 1:2 pairing validation "
           "introduced. In the ordering sum."),
    # -- descend and release, where 0.72 -> 0.53 is lost.
    _p("place_descend", 4.0, 16.0, 8.0,
       why="Fine tanh descent (std 3 cm); place_descend_coarse tied at half. In the ordering sum. Nearly flat "
           "above 8 cm, which is why the linear term exists."),
    _p("place_descend_linear", 5.0, 20.0, 10.0,
       why="The constant descent slope that unblocked B3 (policies hovered 12-15 cm up because the tanh terms "
           "were flat there). In the ordering sum."),
    _p("place_descend_linear_span", 0.08, 0.25, 0.15, log=False,
       why="Height over which that slope acts. 15 cm covers the measured hover (p90 17 cm); shorter makes the "
           "slope steeper but starts it lower, which may be why some seeds never descend."),
    _p("release_on_target", 4.0, 100.0, 20.0,
       why="Pays the open COMMAND on the target -- the only part of a release a single PPO sample can change. "
           "Not in the ordering sum (it pays in both the hold-then-open and the released state), so it is free "
           "to go high; the wide range is deliberate, this is the stage with the largest residual loss."),
    # -- the release premium itself.
    _p("placed_ratio", MIN_PLACED_RATIO, 2.6, BASELINE_PLACED_RATIO, log=False,
       why="placed = placed_ratio * (sum of the holding terms). This is how the ordering constraint is "
           "enforced: it cannot be violated by construction. The validated config is at 1.54."),
]

_BY_NAME = {p["name"]: p for p in PARAMS}

SPACES = {
    "full": [p["name"] for p in PARAMS],
    "approach": [
        # The 0.23 lost between reached and secure grasp, plus the knock rate. Everything
        # else is held at the validated value; `placed` still tracks the holding sum.
        "reaching_far", "reaching_coarse", "reaching_fine", "reaching_fine_std",
        "action_rate", "joint_vel", "grasped",
    ],
    "core": [
        # The 15 dimensions that existed before the approach penalties, i.e. the space of the arm that scores
        # 0.43-0.53. The four penalty fractions are pinned OFF here, so a trial cannot be killed by a penalty
        # before the other dimensions have said anything (2026-09-23: that is exactly what happened).
        "reaching_far", "reaching_coarse", "reaching_fine", "reaching_fine_std",
        "action_rate", "joint_vel", "grasped", "secure_hold", "lift_to_clearance",
        "transport_fine", "place_descend", "place_descend_linear", "place_descend_linear_span",
        "release_on_target", "placed_ratio",
    ],
    "penalty": [
        # Only the four pre-grasp penalties, everything else at the validated value: how much approach penalty
        # the task can afford before it stops learning to carry at all.
        "approach_displacement_frac", "approach_env_contact_frac",
        "approach_speed_frac", "approach_tilt_frac",
    ],
    "release": [
        # The 0.72 -> 0.53 -> 0.46 tail.
        "place_descend", "place_descend_linear", "place_descend_linear_span",
        "release_on_target", "placed_ratio", "transport_fine",
    ],
}
"""Named subsets. ``full`` is 15 dimensions; the two subsets are 7 and 6, which a
60-trial budget models far better. Parameters outside the chosen subset are pinned
to :data:`BASELINE`."""


def default_raw() -> dict[str, float]:
    """The validated configuration expressed in the search space's own coordinates.

    Enqueued as the study's first trial so every later trial is scored against a
    baseline measured on the same budget, not against the 3000-iteration numbers.
    """
    return {p["name"]: p["default"] for p in PARAMS}


def suggest(trial, space: str = "full") -> dict[str, float]:
    """Sample one configuration. ``trial`` is an ``optuna.Trial`` (imported by the caller)."""
    if space not in SPACES:
        raise ValueError(f"unknown space {space!r}; known: {sorted(SPACES)}")
    raw = default_raw()
    for name in SPACES[space]:
        p = _BY_NAME[name]
        raw[name] = trial.suggest_float(name, p["low"], p["high"], log=p["log"])
    return raw


def describe(space: str = "full") -> str:
    """Human-readable table of the space, used by ``tune_rewards.py --print-space``."""
    lines = [f"search space {space!r}: {len(SPACES[space])} of {len(PARAMS)} parameters",
             f"{'parameter':<28} {'range':<22} {'default':>10}  justification"]
    for p in PARAMS:
        on = p["name"] in SPACES[space]
        rng = f"[{p['low']:g}, {p['high']:g}]{' log' if p['log'] else ''}"
        sign = "-" if p["sign"] < 0 else ""
        mark = " " if on else "#"
        lines.append(f"{mark}{p['name']:<27} {sign}{rng:<21} {sign}{p['default']:>9.4g}  "
                     + ("" if on else "[PINNED] ") + " ".join(p["why"].split()))
    lines.append("#  = pinned to the validated value in this space.")
    lines.append(f"derived: transport_coarse = {TRANSPORT_COARSE_FRACTION:g} * transport_fine; "
                 f"place_descend_coarse = {PLACE_DESCEND_COARSE_FRACTION:g} * place_descend; "
                 f"placed = placed_ratio * sum(holding terms)")
    lines.append("fixed:   overshoot, success_bonus, reaching_coarse_std, and every non-reward setting of the "
                 "task (action interface, curricula other than the two scaled here, terminations, episode length).")
    return "\n".join(lines)


# --------------------------------------------------------------------------------------
# From sampled values to a config patch
# --------------------------------------------------------------------------------------
def build_patch(raw: dict[str, float]) -> dict:
    """Turn sampled values into the JSON patch ``hsrlab.tuning.env_cfg`` applies.

    Returns a dict with two sections, ``rewards`` and ``curriculum``. Every entry is an
    absolute value, never a multiplier, so the patch file alone documents the run.
    """
    unknown = sorted(set(raw) - set(_BY_NAME))
    if unknown:
        raise ValueError(f"not parameters of this search space: {unknown}")

    signed = {}
    for p in PARAMS:
        n = p["name"]
        signed[n] = p["sign"] * float(raw.get(n, p["default"]))

    transport_fine = signed["transport_fine"]
    place_descend = signed["place_descend"]
    holding = {
        "grasped": signed["grasped"],
        "secure_hold": signed["secure_hold"],
        "transport_coarse": TRANSPORT_COARSE_FRACTION * transport_fine,
        "transport_fine": transport_fine,
        "place_descend": place_descend,
        "place_descend_coarse": PLACE_DESCEND_COARSE_FRACTION * place_descend,
        "place_descend_linear": signed["place_descend_linear"],
    }
    placed = signed["placed_ratio"] * sum(holding.values())

    # The two curricula overwrite these weights mid-run (action_rate at iteration 400,
    # joint_vel at iteration 250 -- both inside a trial's budget). Scaling the late value
    # by the same factor keeps the schedule's SHAPE and moves only its level; leaving it
    # alone would make the sampled weight irrelevant after iteration 400.
    action_rate_scale = signed["action_rate"] / BASELINE["action_rate"]
    joint_vel_scale = signed["joint_vel"] / BASELINE["joint_vel"]

    rewards = {
        "reaching_far": {"weight": signed["reaching_far"]},
        "reaching_coarse": {"weight": signed["reaching_coarse"]},
        "reaching_fine": {"weight": signed["reaching_fine"], "params": {"std": signed["reaching_fine_std"]}},
        "grasped": {"weight": holding["grasped"]},
        "secure_hold": {"weight": holding["secure_hold"]},
        "lift_to_clearance": {"weight": signed["lift_to_clearance"]},
        "transport_coarse": {"weight": holding["transport_coarse"]},
        "transport_fine": {"weight": holding["transport_fine"]},
        "place_descend": {"weight": holding["place_descend"]},
        "place_descend_coarse": {"weight": holding["place_descend_coarse"]},
        "place_descend_linear": {
            "weight": holding["place_descend_linear"],
            "params": {"span": signed["place_descend_linear_span"]},
        },
        "release_on_target": {"weight": signed["release_on_target"]},
        "placed": {"weight": placed},
        "action_rate": {"weight": signed["action_rate"]},
        "joint_vel": {"weight": signed["joint_vel"]},
        # Pre-grasp approach terms, as a fraction of the hand-set values. They gate on the latched secure_grasp,
        # so they are absent from HOLD_TERMS and cannot affect the hold-vs-release ordering.
        "pregrasp_displacement": {"weight": APPROACH_FULL["pregrasp_displacement"] * signed["approach_displacement_frac"]},
        "pregrasp_env_contact": {"weight": APPROACH_FULL["pregrasp_env_contact"] * signed["approach_env_contact_frac"]},
        "approach_speed": {"weight": APPROACH_FULL["approach_speed"] * signed["approach_speed_frac"]},
        "approach_tilt": {"weight": APPROACH_FULL["approach_tilt"] * signed["approach_tilt_frac"]},
    }
    curriculum = {
        "action_rate": {"weight": BASELINE["action_rate_late"] * action_rate_scale},
        "joint_vel": {"weight": BASELINE["joint_vel_late"] * joint_vel_scale},
    }
    patch = {"rewards": rewards, "curriculum": curriculum}
    check_ordering(patch)
    return patch


def hold_rate(patch: dict) -> float:
    """Reward per second for holding the object at rest on the target, from the patch."""
    r = patch["rewards"]
    return sum(float(r[t]["weight"]) for t in HOLD_TERMS)


def release_rate(patch: dict) -> float:
    """Reward per second for a released object resting on the target, from the patch."""
    return float(patch["rewards"]["placed"]["weight"])


def check_ordering(patch: dict, min_ratio: float = MIN_PLACED_RATIO) -> float:
    """Assert the ordering the task depends on. Returns the release premium.

    Raises:
        ValueError: if releasing on the target would pay less than ``min_ratio`` times
            what holding it there pays. Training against such a configuration is the
            failure this project spent days removing, so it is a hard error, never a
            penalty term folded into the objective.
    """
    hold, rel = hold_rate(patch), release_rate(patch)
    if not math.isfinite(hold) or not math.isfinite(rel) or hold <= 0.0:
        raise ValueError(f"degenerate reward rates: hold={hold}, release={rel}")
    ratio = rel / hold
    if ratio < min_ratio - 1e-9:
        raise ValueError(
            f"reward ordering violated: holding on the target pays {hold:.2f}/s and releasing pays {rel:.2f}/s "
            f"(ratio {ratio:.3f} < {min_ratio}). See internal note pickplace_validation and "
            "hsrlab.tuning.space's module docstring."
        )
    return ratio
