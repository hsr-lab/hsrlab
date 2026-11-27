# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""The hardware safety layer: measured thresholds and the pure checks over them.

WHY THIS IS A SEPARATE, DEPENDENCY-FREE MODULE
----------------------------------------------
Every number here is a threshold that decides whether the real robot keeps moving. A
threshold that can only be exercised by standing in front of the robot is a threshold
nobody checks. So this module imports nothing -- no ROS, no numpy, no torch, no Isaac Lab
-- and every check is a pure function over plain floats and sequences, which makes the
whole layer unit-testable on a laptop (internal file test_safety.py (not released)).

PROVENANCE IS THE POINT
-----------------------
Each constant below cites `the lab hardware record`. Two of them are *refusals* to use a
simulated number:

* The simulation reports 226-926 N gripper-object contact forces and a median 322 N table
  press. The real hand's sustained grasp is ~1.5 N*m per spring joint, which over the
  ~32 mm lever to the contact origin is of order 50 N at the pad. **The simulated forces
  are 7-20x anything this hand can produce** (§10.2), so no threshold here is derived from
  them.
* ``interface.py``'s ``HSRRobotSpec.arm_limits`` hard-codes HSR-B's ``arm_roll
  (-2.09, 3.84)`` and ``wrist_flex (-1.92, 1.22)``. The deployment robot is HSR-C, whose
  ``arm_roll`` is **narrowed by 0.17 rad at each end** about an unchanged midpoint (span
  5.93 -> 5.59 rad) and whose ``wrist_flex`` lower limit is 0.17 rad tighter. So the
  declared contract would command the real robot past its limits on two joints.
  :data:`HSR_C_JOINT_LIMITS` is the HSR-C table and is the one this layer clamps to. §2
  verifies that HSR-C's travel is a **strict subset** of HSR-B's on every arm joint, which
  is the good news here: an HSR-B-trained policy can only overshoot, never under-explore,
  and overshoot is exactly what a clamp catches.

STATUS: **untested against the real robot.** The thresholds are measurements; the *logic
that acts on them* has never run while the robot was powered. It is written to be reviewed
before it ever does. See internal note hardware_control_path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Mapping, Sequence

__all__ = [
    "BASE_VELOCITY_LIMIT_HARDWARE",
    "BASE_VELOCITY_LIMIT_HARDWARE_HSRB",
    "BASE_VELOCITY_LIMIT_TRIAL",
    "GRIPPER_SETTLE_S",
    "HAND_MOTOR_EFFORT_ABORT_NM",
    "HSR_C_JOINT_LIMITS",
    "JOINT_STATES_NOMINAL_HZ",
    "JOINT_STATES_STALE_S",
    "SPAN_STALL_EPS",
    "SafetyVerdict",
    "bumper_abort",
    "clamp_arm_positions",
    "clamp_base_velocity",
    "clamp_joint",
    "effort_abort",
    "evaluate",
    "is_stale",
    "rescale_span_step",
    "span_still",
]


# ---------------------------------------------------------------------------
# Measured thresholds
# ---------------------------------------------------------------------------

HAND_MOTOR_EFFORT_ABORT_NM: float = 8.0
"""Abort above 8 N*m of |effort| at ``hand_motor_joint``. MEASURED, §10.2.

Four closes on 2026-10-09 peaked at -8.09, -7.90, -7.80 and -7.99 N*m: *"The motor stall
peak is ~8 N*m regardless of what is in the hand -- it is a property of the closing
transient, not of the grasp."* The URDF says 100 N*m, which is 12x the realised value and
is useless as a ceiling.

**The consequence this threshold forces, stated because it is not obvious.** Because the
measured stall peaks straddle 8.0 N*m, an unconditional abort at 8.0 N*m will fire on a
perfectly normal close. That is not a reason to raise the number -- 8.09 N*m is the most
this hand was ever observed to produce, so a higher threshold would never fire at all and
would be decoration. It is a reason to *scope* the check in time: see
:func:`effort_abort`'s ``seconds_since_close_command`` argument and
:data:`GRIPPER_SETTLE_S`. Once stalled, sustained motor torque collapses to under
0.4 N*m (§10.2), so outside the closing transient anything near 8 N*m is genuinely
anomalous and aborting is right.
"""

SPRING_SUSTAINED_NM: float = 1.5
"""Sustained grasp torque per spring joint, N*m. MEASURED, §10.2 (1.496 / 1.552 settled).

Rated limit is 10.0 N*m, so a real 35 mm grasp uses about 15 % of the compliant element.
Recorded for context and for the pad-force sanity check in this module's docstring; it is
not an abort threshold, because the springs are the *compliant* element and loading them is
what holding an object means.
"""

GRIPPER_SETTLE_S: float = 4.0
"""Seconds to allow after a close command before trusting a span-based gate. MEASURED, §10.3.

The hand grips at ~0.7 s, **squeezes harder until the springs bottom out at ~2.4 s**,
relaxes, and settles by ~4 s. Fraction of steps satisfying ``span_still``, windowed by
start time: 91.8 % after 1.5 s, 94.6 % after 2.5 s, 98.4 % after 3.5 s, **100.0 % after
4.0 s** and after 4.5 s. For the first ~3 s the span moves up to 0.7 mm per step, 3.5x the
threshold.

In simulation the grasp settles within a few 60 Hz steps, so this delay does not exist
there at all. A hardware policy that lifts immediately on ``holding`` will see it flicker.
"""

SPAN_STALL_EPS: float = 2.0e-4
"""The camera-free release gate's threshold: < 0.2 mm span change per 60 Hz step.

This is the simulation's own constant (the gate validated at 0.677 over nine seeds), not a
hardware measurement. §10.3 measured its *premise* on hardware and it holds: over the
settled hold (t > 4.5 s, n = 350) the step-to-step change was median 0.0000 mm, p95
0.0393 mm, max 0.0554 mm; rescaled to a 60 Hz step, p95 0.0235 mm. **100 % of settled
steps satisfy the gate, with ~8.5x margin on p95.**

What is *not* validated is the 0.06 m ``grasp_min_span`` threshold: a 35 mm cube reads
-56.33 mm on ``fingertip_distance``, which is not a physical gap at all once the fingers
contact. Calibrating it needs the 5 cm cube the task actually uses (§10.3).
"""

JOINT_STATES_NOMINAL_HZ: float = 100.3
"""Measured ``/joint_states`` rate, Hz. §10.3.

Used to rescale a measured step-to-step span change onto the policy's 60 Hz step, which is
the rate :data:`SPAN_STALL_EPS` is expressed in. ``grip_object.py`` does the same rescale.
"""

POLICY_HZ: float = 60.0
"""Policy rate the published arms were trained and measured at: decimation 2 at 120 Hz physics.

**This is no longer the planned deployment rate** -- see :data:`DEPLOYMENT_POLICY_HZ`. Kept at
60.0 because every published PickPlace number, and the existing callers and tests of
:func:`rescale_span_step`, are at that rate. Changing it would silently restate those.
"""

DEPLOYMENT_POLICY_HZ: float = 30.0
"""The control rate a deployment should use, as of 2026-10-12.

internal note sim_to_real_critical_path 0s: the measured 29-57 ms command delay costs **nothing
detectable** at 30 Hz (+0.054 paired on live seeds, t = 0.49) against **-0.21** at 60 Hz, because
the same wall-clock delay spans 0.9-1.7 control steps instead of 1.7-3.4. Halving the rate costs
nothing by itself (control arms 0.5330 against 0.5356 on live seeds), and the two deployment arms
are 0.5708 against 0.3289, unpaired t = +2.814. The deployment planning number moved 0.33 -> 0.57.

Separated from :data:`POLICY_HZ` rather than replacing it so that nothing which quotes the 60 Hz
figures moves. Anything computing a **per-step** threshold for the deployed policy should use this
rate, via :func:`span_stall_eps`.
"""

SPAN_STALL_SPEED_M_PER_S: float = SPAN_STALL_EPS * POLICY_HZ
"""The settled-grip threshold as a SPEED, which is the rate-independent form: 12 mm/s.

:data:`SPAN_STALL_EPS` is 0.2 mm per **control step**, so its meaning depends on the rate -- 12
mm/s at 60 Hz, 6 mm/s at 30 Hz. That is the defect recorded as **N23**: the simulation hit exactly
this when the 30 Hz arms had to convert it (2.0e-4 -> 4.0e-4) to keep the release gate from
becoming twice as strict, and `mdp/pickplace.py` carries its own independent copy of the per-step
literal.

Derived from :data:`SPAN_STALL_EPS` rather than written as 0.012 so the two cannot drift: if the
per-step constant is ever restated, this follows it.
"""


def span_stall_eps(policy_hz: float = DEPLOYMENT_POLICY_HZ) -> float:
    """The settled-grip threshold in metres per control step, at ``policy_hz``.

    Use this instead of :data:`SPAN_STALL_EPS` anywhere the rate is not 60 Hz. At the deployment
    rate of 30 Hz it returns 4.0e-4, which is the same 12 mm/s the simulation's gate was validated
    at -- not the 2.0e-4 that would make the gate twice as strict for no stated reason.

    Raises:
        ValueError: ``policy_hz`` is not positive.
    """
    if policy_hz <= 0.0:
        raise ValueError(f"policy_hz must be positive, got {policy_hz}.")
    return SPAN_STALL_SPEED_M_PER_S / policy_hz

COMMAND_TO_MOTION_LATENCY_S: float = 0.053
"""Measured command-to-motion latency, seconds. §9.1: ~53 ms, reproducible to +-0.7 ms.

An upper bound -- it spans publish, DDS, controller, motor, IMU sample, DDS, callback -- and
the first command after stack startup cost 81 ms, which a trial should treat as warm-up.
Recorded here because the watchdog timeout has to be larger than it for a safe-stop command
to mean anything.
"""

JOINT_STATES_STALE_S: float = 0.1
"""Watchdog timeout on ``/joint_states``, seconds. A CHOICE, not a measurement.

Ten nominal periods at :data:`JOINT_STATES_NOMINAL_HZ`, and about twice
:data:`COMMAND_TO_MOTION_LATENCY_S` so that a safe-stop command issued on expiry still
reaches the wheels within one lag of the robot having last been observed. Chosen rather
than measured, and the value is the kind that wants a few hundred supervised seconds of
``/joint_states`` jitter data before it is trusted unattended -- which is also exactly what
gate G5's >=20 scripted trials would produce.
"""

BASE_VELOCITY_LIMIT_HARDWARE: tuple[float, float, float] = (0.9256, 0.9256, 1.8)
"""(|vx|, |vy|, |wz|) ceiling the robot's own configuration implies. m/s, m/s, rad/s.

``vx``/``vy``: ``wheel_velocity_limit`` 20.8 * wheel radius 0.0445 = 0.9256 m/s (§10.5).
``wz``: 1.8 rad/s, read from the lab system (this closes N8, which had 1.5 rad/s INFERRED).

**Not an operating envelope.** Nothing was ever commanded above 0.5 m/s: §10.5 records the
ceiling as untested because testing it needs ~2.5 m of clear runway given the ~340 ms rise
time, and the user ran out of space. Use :data:`BASE_VELOCITY_LIMIT_TRIAL` for a trial.

**HSR-C only.** The 0.0445 m wheel radius is the HSR-C's. On the HSR-B (read-only session 2026-11-14) the vendor
limiter has the same ``wheel_velocity_limit`` 20.8 rad/s, but the ``hsrb4s`` URDF wheel radius is 0.04 m, so the
HSR-B's implied ceiling is :data:`BASE_VELOCITY_LIMIT_HARDWARE_HSRB`. No adapter uses either ceiling as a clamp.
"""

BASE_VELOCITY_LIMIT_HARDWARE_HSRB: tuple[float, float] = (0.832, 0.832)
"""HSR-B (|vx|, |vy|) ceiling implied by its own configuration: ``motion_command_limitter_controller``
``wheel_velocity_limit`` 20.8 rad/s × URDF wheel radius 0.04 m = 0.832 m/s (observed read-only, 2026-11-14,
design review). Informational; never commanded. ``wz`` is not derived (it needs the wheel geometry about the
base centre), so it is left out rather than guessed.
"""

BASE_VELOCITY_LIMIT_TRIAL: tuple[float, float, float] = (0.2, 0.2, 0.3)
"""(|vx|, |vy|, |wz|) envelope with clean, replicated measured behaviour. The DEFAULT clamp.

Chosen from what was actually commanded and measured on 2026-10-09:

* 0.2 m/s forward from an aligned turntable: body yaw +1.00 deg, odometry accurate to
  2.2 %, **stopping distance 8-9 mm** = 15 % of MobilePickPlace's 6 cm base window (§9.3,
  §10.4).
* 0.3 rad/s spin in place: wheels stationary to 0.06 deg, three independent yaw estimates
  agreeing to 0.5 deg (§9.2).

The alternative is worse by a measured amount: at 0.5 m/s the stopping distance is **44 mm,
73 % of the 6 cm window** (§10.4, §11.5), so approaching at that speed spends most of the
window on overshoot. The base is a first-order lag with tau ~150 ms, not acceleration
limited -- rise time is 340 ms at *both* 0.2 and 0.5 m/s -- so there is no speed at which
the stop gets cheaper.
"""

HSR_C_JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "arm_lift_joint": (0.0, 0.69),
    "arm_flex_joint": (-2.62, 0.0),
    "arm_roll_joint": (-1.92, 3.67),
    "wrist_flex_joint": (-1.75, 1.22),
    "wrist_roll_joint": (-1.92, 3.67),
    "hand_motor_joint": (-0.798, 1.24),
}
"""HSR-C joint limits, from ``third_party/hsrc1s_robot_description.urdf`` (the expanded URDF
the running robot loaded). Units: m for ``arm_lift_joint``, rad otherwise. §2.

**``arm_roll_joint`` is the one to understand**, and §2 carries a correction about it worth
repeating here, because the superseded version is more alarming and still circulating. HSR-B
is (-2.09, 3.84), HSR-C is (-1.92, 3.67): the window is **narrowed by 0.17 rad (9.74 degrees)
at EACH end about an unchanged midpoint of +0.875 rad**, so the span goes 5.93 -> 5.59 rad. It
is *not* a rotation with an identical span. Two consequences:

* A **span** check does catch this. What slips through is a midpoint or symmetry check, so
  the weaker guard is the one to distrust -- the earlier claim that "every limits assertion
  passes" was itself wrong.
* HSR-C's travel is a **strict subset** of HSR-B's on every arm joint (``arm_lift``,
  ``arm_flex``, ``arm_roll``, ``wrist_flex``, ``wrist_roll``, ``hand_motor``; verified). So
  there is no HSR-C travel an HSR-B-trained policy under-explores. The HSR-B contract errs in
  exactly one direction -- overshoot at both ends -- which is what this clamp catches.

``wrist_flex_joint`` is narrowed at the lower end only: -1.92 -> -1.75, span 3.14 -> 2.97.
"""

HSRB_JOINT_LIMITS: dict[str, tuple[float, float]] = {
    "arm_lift_joint": (0.0, 0.69),
    "arm_flex_joint": (-2.62, 0.0),
    "arm_roll_joint": (-2.09, 3.84),
    "wrist_flex_joint": (-1.92, 1.22),
    "wrist_roll_joint": (-1.92, 3.67),
}
"""HSR-B (``hsrb4s``) arm-chain position limits, m / rad. ADDITIVE: :data:`HSR_C_JOINT_LIMITS` and every
function default above are unchanged, and :mod:`hsrlab.sim2real.hsrb_jtc` passes this table explicitly.

Source: the HSR-B column of `the lab hardware record` §2 (``hsrb_description/urdf/`` read on the lab robot;
e51d629), equal to the live HSR-B ``/robot_description`` limits that every HSR-B calibration script read before
motion (internal study 2026-11-11-wrist-flex-response "range [-1.92, 1.22]", 4bc9a92;
internal study 2026-11-11-arm-roll-response "range [-2.09, 3.84]", c5ca907).
The hand is not in this table: increment 1 commands the arm chain only.
"""

HSRB_COMMAND_LIMITS: dict[str, tuple[float, float]] = dict(HSRB_JOINT_LIMITS, arm_roll_joint=(-1.919, 3.665))
"""HSR-B limits the deployment adapter CLAMPS to (maintainer decision R9, design review).

``arm_roll_joint`` = the intersection of the live HSR-B ``/robot_description`` range (-2.09, 3.84; the table above) and
the vendor manual range (-1.919, 3.665 rad; ``HSR hardware user manual (members-only)`` §5.1 and
``ros2_stack.md`` §7.2, members-only). The other joints keep the robot's own limits. Their
documented ranges differ by rounding only (<= 5 mrad).

:data:`HSRB_JOINT_LIMITS` itself is unchanged. It is what the robot reports, so it is used for the identity check,
and it is the sim's soft limits, so it bounds the frozen BIncFST action path that reproduces the sim term."""

HSRB_OPERATIONAL_SPEEDS: dict[str, float] = {
    "arm_lift_joint": 0.15,
    "arm_flex_joint": 1.0,
    "arm_roll_joint": 1.0,
    "wrist_flex_joint": 1.0,
    "wrist_roll_joint": 1.0,
}
"""HSR-B operational joint speeds, m/s / rad/s: the servo-configuration velocity limits.

Source: internal study regression §12 (6054036), from
internal study 2026-11-10-arm-lift-response (e574d6f: ``ros2_control``
``velocity_limit`` 6.05 / reduction 40.2739 = 0.150 m/s for arm_lift; 1.0 for arm_flex / arm_roll):

* arm_lift 0.15 m/s, arm_roll 1.0 rad/s -- hardware plateau confirmed (arm_lift / arm_roll studies);
* arm_flex 1.0 rad/s -- confirmed (arm_flex study, a898378);
* wrist_flex 1.0 rad/s -- servo configuration, hardware saturation NOT confirmed (1.23 rad/s transient, 4bc9a92);
* wrist_roll 1.0 rad/s -- servo configuration (``ros2_control``), never measured. The vendor URDF says 1.5; the lower
  value is used because it is the conservative one, not because it was validated.
"""

ARM_CHAIN_JOINTS: tuple[str, ...] = (
    "arm_lift_joint",
    "arm_flex_joint",
    "arm_roll_joint",
    "wrist_flex_joint",
    "wrist_roll_joint",
)
"""Arm-chain order, duplicated from :mod:`hsrlab.sim2real.obs_layout` to keep this module
import-free. internal file test_safety.py (not released) asserts the two agree."""

SAFE_STOP_BASE_VELOCITY: tuple[float, float, float] = (0.0, 0.0, 0.0)
"""The command a watchdog or abort publishes. Zero Twist, as ``hsr_measure.py`` publishes in
its ``finally`` block -- which is the idiom every piece of hardware code in this repository
follows and the reason none of the 16 recorded runs left the base moving."""


# ---------------------------------------------------------------------------
# Clamping
# ---------------------------------------------------------------------------


def clamp_joint(name: str, value: float, limits: Mapping[str, tuple[float, float]] | None = None) -> float:
    """Clamp one joint command into its HSR-C limit.

    Args:
        name: Joint name. Must be present in ``limits``.
        value: Commanded position, m or rad.
        limits: Limit table; defaults to :data:`HSR_C_JOINT_LIMITS`.

    Returns:
        The clamped value.

    Raises:
        KeyError: the joint is not in the table. Deliberately not a pass-through: an
            unknown joint name on the command path means either a typo or a joint whose
            real limits were never recorded, and sending it unclamped is the failure this
            function exists to prevent.
    """
    table = HSR_C_JOINT_LIMITS if limits is None else limits
    if name not in table:
        raise KeyError(
            f"No HSR-C limit recorded for {name!r}. Known joints: {sorted(table)}. Refusing to pass an "
            f"unclamped command through: an unrecognised joint name here is either a typo or a joint whose "
            f"real limits were never measured."
        )
    lo, hi = table[name]
    return lo if value < lo else (hi if value > hi else float(value))


def clamp_arm_positions(
    q: Sequence[float],
    joints: Sequence[str] = ARM_CHAIN_JOINTS,
    limits: Mapping[str, tuple[float, float]] | None = None,
) -> tuple[float, ...]:
    """Clamp the five arm-chain position targets into HSR-C's limits.

    Args:
        q: Commanded positions in ``joints`` order.
        joints: Joint names; defaults to :data:`ARM_CHAIN_JOINTS`.
        limits: Limit table; defaults to :data:`HSR_C_JOINT_LIMITS`.

    Returns:
        The clamped targets, same order and length.

    Raises:
        ValueError: length mismatch. A policy output of the wrong width must not be
            silently truncated onto a joint list.
    """
    if len(q) != len(joints):
        raise ValueError(f"{len(q)} commands for {len(joints)} joints {tuple(joints)}.")
    return tuple(clamp_joint(name, float(value), limits) for name, value in zip(joints, q))


def clamp_base_velocity(
    vx: float,
    vy: float,
    wz: float,
    limits: tuple[float, float, float] = BASE_VELOCITY_LIMIT_TRIAL,
) -> tuple[float, float, float]:
    """Clamp a base Twist into a symmetric per-axis envelope.

    Defaults to :data:`BASE_VELOCITY_LIMIT_TRIAL`, not to the hardware ceiling, because the
    hardware ceiling has never been commanded (§10.5) and the stopping distance at 0.5 m/s
    already consumes 73 % of the task's 6 cm base window (§10.4).

    Note what this *cannot* do. Clamping each axis independently is right for the
    controller's input, but it does not bound what the body does: a lateral command
    necessarily swings the turntable ~90 degrees and that swing reacts against the body for
    **+22.78 degrees of yaw even from a perfectly aligned start** (§10.1). A direction
    change costs ~19 degrees of yaw and ~0.4 s (§9.3). No per-axis clamp expresses that;
    the trial envelope exists partly because of it.
    """
    mx, my, mw = limits
    return (
        max(-mx, min(mx, float(vx))),
        max(-my, min(my, float(vy))),
        max(-mw, min(mw, float(wz))),
    )


# ---------------------------------------------------------------------------
# Aborts and gates
# ---------------------------------------------------------------------------


def effort_abort(
    effort_nm: float,
    seconds_since_close_command: float | None = None,
    threshold_nm: float = HAND_MOTOR_EFFORT_ABORT_NM,
    transient_s: float = GRIPPER_SETTLE_S,
) -> str | None:
    """Should the run abort on ``hand_motor_joint`` effort?

    Args:
        effort_nm: Reported effort at ``hand_motor_joint``, N*m. Sign is ignored: the
            measured stall peaks are negative (-8.09 N*m) and a positive excursion of the
            same magnitude is no more acceptable.
        seconds_since_close_command: Time since the gripper was last commanded to close, or
            ``None`` if it has not been commanded this episode. Within ``transient_s`` the
            check is suppressed, because the ~8 N*m stall peak is a property of the closing
            transient and occurs on *every* close, loaded or empty (§10.2). Pass ``None``
            to get the unsuppressed check -- which is what any non-gripper caller wants.
        threshold_nm: Abort above this. See :data:`HAND_MOTOR_EFFORT_ABORT_NM`.
        transient_s: Suppression window. See :data:`GRIPPER_SETTLE_S`.

    Returns:
        ``None`` if the effort is acceptable, otherwise a human-readable reason naming the
        value and the threshold. A string rather than a bool so the reason reaches the log
        and the operator, who is standing on the stop switch and needs to know *why*.

    .. warning::

        **The suppression window is a blind spot, not a solution, and it is worth being blunt
        about why no threshold fixes it.**

        Motor effort SATURATES at the stall peak. The four measured closes read -8.09, -7.90,
        -7.80 and -7.99 N*m, and those were an empty hand, a 35 mm cube at 15 mm over-closure, the
        same cube at 5 mm, and an empty hand again. The spread is 0.29 N*m and it does not order
        by load. So during a close the motor produces ~8 N*m whether it is squeezing air, the task
        cube, or something that should not be there -- and no choice of threshold can separate
        them, because the signal carries no information about what is between the fingers.

        Raising the threshold therefore does not help (nothing ever exceeds ~8.1 N*m) and lowering
        it aborts every normal grasp. Suppressing the check for the settling window is the least
        bad option, and it leaves exactly the interval in which a pinch would occur unguarded.

        Spring deflection is not a way out either. It separates *holding something* from *closed
        on nothing* -- 0.623/0.633 rad on the cube against 0.72-0.74 bottomed out -- but an
        unintended object deflects the springs the same way an intended one does.

        What WOULD discriminate is aperture consistency: command a close expecting a known object
        width and check the settled ``fingertip_distance`` against it. That cannot be calibrated
        yet. Only two points exist (-70.26 mm empty, -56.33 mm on a 35 mm cube), the task cube is
        5 cm and was never measured, and ``fingertip_distance`` is not a physical gap once the
        fingers contact. ``GripperCalibration`` raises rather than guessing.

        **Until that calibration exists, the protection during a close is the operator on the stop
        switch, not this function.** That is the concrete reason the >=20 scripted trials of gate
        G5 must run with a human present, and it should not be read as a formality.
    """
    magnitude = abs(float(effort_nm))
    if magnitude <= threshold_nm:
        return None
    if seconds_since_close_command is not None and seconds_since_close_command < transient_s:
        return None
    return (
        f"hand_motor_joint effort {magnitude:.2f} N*m exceeds the measured stall ceiling "
        f"{threshold_nm:.2f} N*m (measured peaks -8.09/-7.90/-7.80/-7.99 over four closes, "
        f"the lab hardware record 10.2)"
        + (
            ""
            if seconds_since_close_command is None
            else f", {seconds_since_close_command:.2f} s after the close command "
            f"(transient suppression window {transient_s:.1f} s)"
        )
    )


def bumper_abort(front: bool, back: bool) -> str | None:
    """Should the run abort on a base bumper contact?

    ``base_f_bumper`` and ``base_b_bumper`` are real contact sensors on HSR-C
    (``base_{f,b}_bumper_link``; the plan records them as usable as a collision abort).
    Unlike every other check here there is no threshold to get wrong: a bumper reading true
    means the base touched something.

    Returns:
        ``None``, or a reason naming which bumper(s).
    """
    if not (front or back):
        return None
    which = " and ".join(n for n, hit in (("front", front), ("back", back)) if hit)
    return f"base {which} bumper contact"


def is_stale(now_s: float, last_message_s: float | None, timeout_s: float = JOINT_STATES_STALE_S) -> str | None:
    """Has the observation gone stale?

    Args:
        now_s: Current monotonic time, seconds.
        last_message_s: Monotonic receive time of the last message, or ``None`` if none has
            arrived. ``None`` is stale by definition -- and it is the common case, because
            ``CYCLONEDDS_URI`` being unset makes DDS discovery fail *silently*: topics
            report publishers and no data ever arrives (§8).
        timeout_s: See :data:`JOINT_STATES_STALE_S`.

    Returns:
        ``None`` if fresh, otherwise a reason.
    """
    if last_message_s is None:
        return (
            f"no /joint_states message has arrived (timeout {timeout_s * 1e3:.0f} ms). If the topic lists a "
            f"publisher but nothing arrives, suspect CYCLONEDDS_URI / the DDS peer list before the robot."
        )
    age = float(now_s) - float(last_message_s)
    if age <= timeout_s:
        return None
    return f"/joint_states is {age * 1e3:.0f} ms stale (timeout {timeout_s * 1e3:.0f} ms)"


def rescale_span_step(step_m: float, source_hz: float = JOINT_STATES_NOMINAL_HZ, policy_hz: float = POLICY_HZ) -> float:
    """Rescale a measured step-to-step span change onto one policy step.

    ``/joint_states`` arrives at 100.3 Hz and :data:`SPAN_STALL_EPS` is per 60 Hz step, so a
    raw consecutive-sample difference is smaller than the gate's unit by 60/100.3. Comparing
    the two directly makes the gate look ~1.7x safer than it is. ``grip_object.py`` applies
    the identical rescale when it reports the measurement.

    Raises:
        ValueError: ``source_hz`` is not positive.
    """
    if source_hz <= 0.0:
        raise ValueError(f"source_hz must be positive, got {source_hz}.")
    return abs(float(step_m)) * (policy_hz / source_hz)


def span_still(
    span_m: float,
    prev_span_m: float | None,
    seconds_since_close_command: float | None,
    source_hz: float = JOINT_STATES_NOMINAL_HZ,
    eps: float = SPAN_STALL_EPS,
    settle_s: float = GRIPPER_SETTLE_S,
) -> bool:
    """The camera-free release gate's span-stall test, with the hardware settling gate.

    Two conditions, and the second is the one simulation does not have:

    1. The rescaled step-to-step span change is below ``eps``.
    2. At least ``settle_s`` has elapsed since the close command.

    Returning ``False`` during settling is not conservatism for its own sake. Between 0 and
    ~3 s after the close the span moves up to 0.7 mm per step, 3.5x the threshold, and
    91.8-98.4 % of steps happen to pass anyway (§10.3) -- so the gate *flickers* rather than
    staying cleanly false. A policy that lifts on the first ``holding`` would act on that
    flicker.

    Args:
        span_m: Current fingertip span, m.
        prev_span_m: Previous sample's span, or ``None`` on the first sample (not still).
        seconds_since_close_command: Time since the close command, or ``None`` if the
            gripper has not been commanded closed (not still -- there is nothing to hold).
        source_hz: Rate ``span_m`` is sampled at. See :func:`rescale_span_step`.
        eps: See :data:`SPAN_STALL_EPS`.
        settle_s: See :data:`GRIPPER_SETTLE_S`.

    Returns:
        Whether the span qualifies as still.
    """
    if prev_span_m is None or seconds_since_close_command is None:
        return False
    if seconds_since_close_command < settle_s:
        return False
    return rescale_span_step(span_m - prev_span_m, source_hz) < eps


# ---------------------------------------------------------------------------
# Aggregate
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SafetyVerdict:
    """The outcome of one full safety evaluation. Immutable, so it can be logged as-is."""

    aborts: tuple[str, ...] = field(default_factory=tuple)
    """Every reason to stop, not just the first. If the bumper fired *and* the effort spiked,
    the operator needs both -- a post-mortem on a single reason will blame the wrong thing."""

    @property
    def ok(self) -> bool:
        """No reason to stop."""
        return not self.aborts

    def __str__(self) -> str:  # pragma: no cover - formatting only
        return "ok" if self.ok else "; ".join(self.aborts)


def evaluate(
    now_s: float,
    last_joint_state_s: float | None,
    hand_motor_effort_nm: float,
    seconds_since_close_command: float | None = None,
    bumper_front: bool = False,
    bumper_back: bool = False,
    stale_timeout_s: float = JOINT_STATES_STALE_S,
    effort_threshold_nm: float = HAND_MOTOR_EFFORT_ABORT_NM,
) -> SafetyVerdict:
    """Run every abort check and collect the reasons. Pure; order is fixed for readability.

    Clamping is *not* part of this: a clamp is applied to a command and always succeeds,
    whereas these checks answer "stop or continue". Keeping them apart means a reviewer can
    see that nothing here silently modifies a command.
    """
    reasons = [
        is_stale(now_s, last_joint_state_s, stale_timeout_s),
        effort_abort(hand_motor_effort_nm, seconds_since_close_command, effort_threshold_nm),
        bumper_abort(bumper_front, bumper_back),
    ]
    return SafetyVerdict(tuple(r for r in reasons if r is not None))
