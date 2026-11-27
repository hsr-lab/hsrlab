#!/usr/bin/env python3
# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""The ROS 2 bridge: real HSR topics in, policy observation out, robot commands in.

**STATUS: SCAFFOLDING. This has never run against the robot.** It was written on
2026-10-09 from what was measured live that day (`the lab hardware record` §8-§11) and is
submitted for review *before* it is run. Every claim about the robot below is cited; every
design decision that is a choice rather than a measurement says so. Gate G5 -- at least 20
scripted open-loop trials with a human on the stop switch -- must pass before any policy
runs through this module. internal note hardware_control_path is the operational procedure.

WHAT IS ALREADY TRUE OF THE ROBOT
---------------------------------
* ``/omni_base_controller/cmd_vel`` takes a ``geometry_msgs/Twist`` and **has been driven
  successfully** -- 16 recorded manoeuvres on 2026-10-09.
* Every arm joint exposes a **direct ``position`` command interface** at the hardware level
  (``hsrb_robot_hardware/HsrbHW``), plus ``position``/``velocity``/``effort`` state. A
  policy can therefore stream 60 Hz joint targets **without** ``JointTrajectoryController``
  -- but claiming that interface requires **deactivating ``arm_trajectory_controller``**,
  because two controllers cannot claim the same interface. That is an operational step with
  a safety consequence; see :data:`ARM_CONTROLLER_PREREQUISITE`.
* ``/joint_states`` at **100.3 Hz**, with effort, for exactly 13 joints (§11.2).
* ``/gripper_controller/command_distance`` (``std_msgs/Float32``) commands the hand and
  ``/gripper_controller/fingertip_distance`` reports it.
* ``CYCLONEDDS_URI=/etc/opt/tmc/robot/cyclonedds_profile.xml`` is **mandatory**: without it
  discovery fails *silently*, topics list publishers and no data ever arrives (§8). This
  module refuses to start without it.

WHAT IS NOT TRUE, AND IS NOT PAPERED OVER
-----------------------------------------
* **No object pose exists on any topic.** The head camera produces no object estimate, and
  the hand camera published no ``camera_info`` at all during the capture window, so its
  intrinsics and mount pose are unknown (§11.1). Four of the policy's eight observation
  terms depend on it. That is an injected dependency with a ``NotImplementedError`` default
  (:class:`UnavailableSceneEstimator`) -- never a zero, because a zero object position is a
  policy reaching confidently for the origin of its own base frame, which looks like
  plausible motion on video and is not.
* **The fingertip span is uncalibrated on this robot.**
  ``/gripper_controller/fingertip_distance`` reads -56.33 mm holding a 35 mm cube and
  -70.26 mm bottomed out empty (§10.2): it is not a physical gap once the fingers contact.
  The policy's ``fingertip_span`` is a real distance, 0.0632-0.1432 m in simulation. The
  conversion therefore needs a calibration against the 5 cm task cube, which §10.3 records
  as still owed, and :class:`GripperCalibration` refuses to guess it.
* **``wheel_odom`` cannot confirm motion.** ``omni_base_controller`` runs
  ``open_loop_control: true``, so ``/omni_base_controller/wheel_odom`` reports what the
  controller intended (§9). It is subscribed here for logging only and is never used as a
  safety signal or an observation.
* **The bumper topic names were not recorded.** ``base_{f,b}_bumper`` contact sensors exist
  on HSR-C and are usable as a collision abort, but the exact topic names were not captured
  before shutdown. They are therefore configuration with no default, and the bridge logs
  loudly that it is running without a collision abort rather than inventing a name that
  silently never publishes -- which is indistinguishable from "no collision ever happened".
* **``torso_lift_joint`` is neither commanded nor observed.** On hardware it is
  mechanically slaved to ``arm_lift_joint`` at 0.5x (URDF ``<mimic>``), and it is absent
  from the 13 joints ``/joint_states`` publishes (§11.2). The software re-coupling
  ``mdp.HSRArmAction`` performs in simulation exists *because* PhysX ignores URDF mimics; on
  the robot, doing it again would fight the mechanism.

IMPORT SAFETY
-------------
Nothing in this module executes on import and no command is published as a side effect of
constructing anything. ``rclpy`` is imported lazily inside :meth:`HardwareBridge.start`, so
this file can be imported, inspected and partially tested on a machine without ROS (which
is where it was written). ``obs_layout`` and ``safety`` are ROS-free by construction.

The sibling imports below are written to work both as ``hsrlab.sim2real.hardware_bridge``
and as a bare script. That is not stylistic: ``hsrlab/__init__.py`` imports
``isaaclab_tasks``, so ``import hsrlab`` is impossible on the robot, which has no Isaac Lab.
On the robot this file is run as ``python3 hardware_bridge.py``.

SAFETY IDIOMS, COPIED FROM THE CODE THAT HAS ACTUALLY DRIVEN THIS ROBOT
-----------------------------------------------------------------------
internal file hsr_measure.py (not released) and ``grip_object.py`` are the only programs that have
ever commanded this robot. Three things they do, reproduced here:

1. **Assert the envelope before anything moves** -- they cap velocity and duration at the
   top of the file and exit on violation (``assert ... "velocity cap"``).
2. **Always publish a safe command in a ``finally`` block** -- a zero Twist, repeatedly, so
   a single dropped datagram cannot leave the base moving. :meth:`HardwareBridge.spin`
   does this on every exit path, including an exception and a watchdog abort.
3. **Settle before measuring** -- both spin for ~60 callbacks to collect a baseline before
   commanding. :meth:`HardwareBridge.spin` will not infer until it has a fresh observation.
"""

from __future__ import annotations

import argparse
import logging
import os
import sys
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol, Sequence

try:  # package import
    from . import obs_layout, safety
except ImportError:  # pragma: no cover - standalone/script use on the robot
    sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
    import obs_layout  # type: ignore[no-redef]
    import safety  # type: ignore[no-redef]


LOGGER = logging.getLogger("hsrlab.sim2real.hardware_bridge")

__all__ = [
    "ActionDecoder",
    "BridgeConfig",
    "GripperCalibration",
    "HardwareBridge",
    "RobotState",
    "SceneEstimator",
    "Topics",
    "UnavailableSceneEstimator",
    "build_observation",
    "main",
    "require_cyclonedds_uri",
]


# ---------------------------------------------------------------------------
# Environment
# ---------------------------------------------------------------------------

CYCLONEDDS_URI_PATH = "/etc/opt/tmc/robot/cyclonedds_profile.xml"
"""The profile the robot's own stack uses. MANDATORY -- see :func:`require_cyclonedds_uri`."""


def require_cyclonedds_uri(environ: dict[str, str] | None = None) -> str:
    """Return ``CYCLONEDDS_URI``, or fail loudly before anything else happens.

    This is the first thing the bridge does, because the failure it prevents is the worst
    kind: the profile sets ``<AllowMulticast>false</AllowMulticast>`` and relies on a static
    peer list, so without it DDS discovery does not error -- it silently finds nothing.
    ``ros2 topic echo`` returns nothing even on topics that report a live publisher (§8). A
    bridge started without it would sit in its watchdog forever and look like a robot fault.

    Raises:
        RuntimeError: the variable is unset or empty. The message carries the exact export
            line, because this is a thing the operator will hit at the robot and should not
            have to look up.
    """
    env = os.environ if environ is None else environ
    value = env.get("CYCLONEDDS_URI", "").strip()
    if not value:
        raise RuntimeError(
            "CYCLONEDDS_URI is not set. The HSR's DDS profile disables multicast and relies on a static "
            "peer list, so without it discovery fails SILENTLY -- topics report publishers and no data "
            "ever arrives (the lab hardware record 8). Refusing to start.\n"
            f"    export CYCLONEDDS_URI={CYCLONEDDS_URI_PATH}\n"
            "Note also that the shipped profile lists an unreachable static peer (<dds-peer-ip-2>) which "
            "floods the logs with 'ddsi_udp_conn_write ... retcode -3' across ~100 participant ports; the "
            "plan calls for removing that peer, which is a change to lab infrastructure and is the "
            "operator's decision, not this program's."
        )
    if not os.path.isfile(value):
        LOGGER.warning(
            "CYCLONEDDS_URI=%s does not exist on this host. Continuing, because the profile may be "
            "resolvable only inside the robot container -- but if no data arrives, this is the first "
            "thing to check.",
            value,
        )
    return value


ARM_CONTROLLER_PREREQUISITE = (
    "Streaming arm position targets needs a controller claiming the `position` command interface on the "
    "five arm-chain joints (a `forward_command_controller` is expected to suffice without writing C++). "
    "Two controllers cannot claim the same interface, so `arm_trajectory_controller` MUST be deactivated "
    "first. SAFETY CONSEQUENCE: with the trajectory controller gone, nothing between this program and the "
    "servos enforces a velocity profile, an acceleration limit or a smooth stop -- a single bad target is "
    "a step command straight to the hardware. See docs/hardware_control_path.md."
)
"""Stated as a constant so it can be logged at startup rather than only living in a doc."""


@dataclass(frozen=True)
class Topics:
    """Topic names. Every default was read off the running robot on 2026-10-09 except two.

    The two exceptions are called out in their own docstrings: :attr:`arm_command` (the
    controller does not exist yet) and the bumpers (names not captured).
    """

    joint_states: str = "/joint_states"
    """100.3 Hz, with effort, exactly 13 joints (§11.2). The bridge's only state source."""

    base_cmd_vel: str = "/omni_base_controller/cmd_vel"
    """``geometry_msgs/Twist``. Confirmed working: this is what drove the robot (§9)."""

    wheel_odom: str = "/omni_base_controller/wheel_odom"
    """``nav_msgs/Odometry``, OPEN LOOP (``open_loop_control: true``). Logged, never trusted."""

    gripper_command: str = "/gripper_controller/command_distance"
    """``std_msgs/Float32``, metres. Confirmed working (§10.2)."""

    fingertip_distance: str = "/gripper_controller/fingertip_distance"
    """``std_msgs/Float32``. Confirmed publishing, but uncalibrated -- see :class:`GripperCalibration`."""

    arm_command: str = "/arm_position_controller/commands"
    """``std_msgs/Float64MultiArray``. **This controller DOES NOT EXIST YET.**

    ``ARM_CONTROLLER_PREREQUISITE`` describes what has to be spawned. Note the hazard
    specific to this message type: a ``Float64MultiArray`` carries **no joint names**, so if
    the controller's own parameter file lists the joints in a different order than
    :data:`obs_layout.ARM_CHAIN_JOINTS`, this bridge cannot detect it and will move the
    wrong joint to the right number. Verify once, by hand, with a single-joint 1 cm move
    before anything else -- that check cannot be automated from this side.
    """

    bumper_front: str | None = None
    """Topic for ``base_f_bumper``. **Name not captured before the robot was shut down.**

    ``None`` disables the collision abort and the bridge says so, loudly, at startup. The
    alternative -- guessing a name -- produces a subscription that never fires, which is
    indistinguishable from "no collision has occurred" and would make the abort decorative.
    """

    bumper_back: str | None = None
    """Topic for ``base_b_bumper``. See :attr:`bumper_front`."""


# ---------------------------------------------------------------------------
# Action decoding
# ---------------------------------------------------------------------------

#: Joint limits the POLICY WAS TRAINED AGAINST, in :data:`obs_layout.ARM_CHAIN_JOINTS` order.
#: m for ``arm_lift_joint``, rad otherwise.
#:
#: These are **HSR-B**'s limits, and that is deliberate and load-bearing. The arm action is
#: ``EMAJointPositionToLimitsActionCfg(rescale_to_limits=True)``, so one action unit is an
#: affine map onto ``soft_joint_pos_limits`` -- Isaac Lab's ``unscale_transform``,
#: ``lower + 0.5 * (a + 1) * (upper - lower)``. The *meaning* of an action is therefore a
#: function of the limits present at training time. Decoding a frozen HSR-B checkpoint's
#: actions against HSR-C's limits would quietly rescale every target: HSR-C's ``arm_roll`` is
#: narrowed 0.17 rad at each end about the same midpoint (span 5.93 -> 5.59 rad), so the same
#: action unit would mean a 5.7 % smaller excursion on that joint and a different absolute
#: position everywhere except the midpoint -- a smooth, plausible, wrong trajectory that no
#: shape or width assertion catches.
#:
#: So: **decode with the training robot's limits, then clamp to the real robot's**
#: (:data:`safety.HSR_C_JOINT_LIMITS`). Those are two different tables doing two different
#: jobs and conflating them is the bug this comment exists to prevent.
#:
#: Not imported from ``sim2real/interface.py``. That file is being corrected in parallel
#: (its single ``HSRRobotSpec`` has already become ``HSR_B_SPEC`` and ``HSR_C_SPEC``, since
#: the declared contract would otherwise command the real robot past its limits on two
#: joints), and the module-level ``HSR_SPEC`` alias is the kind of thing that legitimately
#: flips from one robot to the other. A decode map that silently followed that alias would
#: silently change the meaning of every frozen checkpoint's actions. A pinned copy is the
#: right coupling here; a reviewer who wants the dependency may bind it explicitly to
#: ``interface.HSR_B_SPEC.arm_limits``, never to ``HSR_SPEC``.
TRAINING_ARM_LIMITS: tuple[tuple[float, float], ...] = (
    (0.0, 0.69),     # arm_lift_joint
    (-2.62, 0.0),    # arm_flex_joint
    (-2.09, 3.84),   # arm_roll_joint   -- HSR-B; HSR-C is (-1.92, 3.67)
    (-1.92, 1.22),   # wrist_flex_joint -- HSR-B; HSR-C is (-1.75, 1.22)
    (-1.92, 3.67),   # wrist_roll_joint
)

ARM_ACTION_EMA_ALPHA = 0.3
"""Low-pass weight on the arm joint targets: ``target = 0.3 * new + 0.7 * previous``.

``grasp_env_cfg.ARM_ACTION_EMA_ALPHA``, and the value every deployment-path PickPlace
config uses. At 60 Hz that is a ~40 ms time constant against motions of about a second. It
is part of the *action interface the policy was trained with*, so the bridge must reproduce
it: without the filter, 76.6 % of raw arm actions fall outside the [-1, 1] clamp and the
commanded trajectory is a square wave whose only smoothing is the arm's own mechanics.
"""


class ActionDecoder:
    """Policy action vector -> base Twist, arm position targets, gripper command.

    Pure: no ROS, no publishing. Holds the EMA state, which is the only reason it is a class.

    Reproduces the simulation's action interface exactly, because a policy's output means
    nothing except with respect to the interface it was trained on:

    * arm, 5 numbers: clamp to [-1, 1], affine-map onto :data:`TRAINING_ARM_LIMITS`
      (Isaac Lab ``unscale_transform``), then EMA with :data:`ARM_ACTION_EMA_ALPHA` against
      the previously *applied* target, then clamp to :data:`safety.HSR_C_JOINT_LIMITS`.
    * gripper, 1 number: ``>= 0`` is open, ``< 0`` is close. This is Isaac Lab's
      ``BinaryJointPositionAction`` threshold, as read by
      ``LatchedOpenBinaryJointPositionAction.process_actions`` (``mdp/actions.py:179``).
    * the base is **not** part of this 6-D action. The deployment policy is the fixed-base
      29-D/23-D arm; the base is driven by the scripted/modular component. :meth:`base_twist`
      exists so that component has one clamped place to go through.

    **Untested against hardware.** The EMA reset semantics are the one place this differs
    subtly from simulation and it is worth knowing: Isaac Lab initialises the previous
    applied action to *the current joint positions* on reset. :meth:`reset` does the same,
    which is why it takes the measured arm position rather than defaulting to zeros.
    """

    def __init__(
        self,
        alpha: float = ARM_ACTION_EMA_ALPHA,
        decode_limits: Sequence[tuple[float, float]] = TRAINING_ARM_LIMITS,
        joints: Sequence[str] = obs_layout.ARM_CHAIN_JOINTS,
    ) -> None:
        if not 0.0 <= alpha <= 1.0:
            raise ValueError(f"alpha must be in [0, 1], got {alpha}.")
        if len(decode_limits) != len(joints):
            raise ValueError(f"{len(decode_limits)} limit pairs for {len(joints)} joints.")
        self.alpha = float(alpha)
        self.decode_limits = tuple((float(lo), float(hi)) for lo, hi in decode_limits)
        self.joints = tuple(joints)
        self._prev_target: tuple[float, ...] | None = None

    def reset(self, measured_arm_position: Sequence[float]) -> None:
        """Seed the EMA from the arm's measured pose, as Isaac Lab does on episode reset."""
        if len(measured_arm_position) != len(self.joints):
            raise ValueError(f"{len(measured_arm_position)} positions for {len(self.joints)} joints.")
        self._prev_target = tuple(float(q) for q in measured_arm_position)

    def arm_targets(self, action: Sequence[float]) -> tuple[float, ...]:
        """Decode the 5 arm action units into clamped absolute joint position targets.

        Raises:
            RuntimeError: :meth:`reset` has not been called. The EMA has no defined starting
                point before the arm has been observed, and starting it from zeros would
                command a 70 %-of-travel step on the first control cycle.
        """
        if self._prev_target is None:
            raise RuntimeError(
                "ActionDecoder.reset(measured_arm_position) must be called before the first decode: the "
                "EMA's previous applied target is the measured arm pose, and seeding it with zeros would "
                "make the first command a large step."
            )
        if len(action) != len(self.joints):
            raise ValueError(f"{len(action)} arm actions for {len(self.joints)} joints.")
        decoded = []
        for a, (lo, hi) in zip(action, self.decode_limits):
            clipped = max(-1.0, min(1.0, float(a)))
            decoded.append(lo + 0.5 * (clipped + 1.0) * (hi - lo))
        smoothed = tuple(
            self.alpha * new + (1.0 - self.alpha) * prev for new, prev in zip(decoded, self._prev_target)
        )
        clamped = safety.clamp_arm_positions(smoothed, self.joints)
        # The EMA state is the APPLIED target, i.e. post-clamp. Carrying the pre-clamp value
        # would let the filter integrate toward a position the robot cannot reach and then
        # take many steps to come back -- a wind-up on the command path.
        self._prev_target = clamped
        return clamped

    @property
    def is_seeded(self) -> bool:
        """Has :meth:`reset` been called? The EMA has no defined start before it has."""
        return self._prev_target is not None

    @property
    def last_arm_target(self) -> tuple[float, ...] | None:
        """The last APPLIED (post-clamp) arm target, or ``None`` before the first decode.

        This is what a safe stop re-publishes to hold the arm: see
        :meth:`HardwareBridge.safe_stop` for why it is the commanded target and not the
        measured pose.
        """
        return self._prev_target

    @staticmethod
    def gripper_open(action_value: float) -> bool:
        """Is the gripper action a command to open? ``>= 0`` is open (Isaac Lab's threshold)."""
        return float(action_value) >= 0.0

    @staticmethod
    def base_twist(
        vx: float, vy: float, wz: float, limits: tuple[float, float, float] = safety.BASE_VELOCITY_LIMIT_TRIAL
    ) -> tuple[float, float, float]:
        """Clamp a base velocity command. Thin, but it is the single place it happens."""
        return safety.clamp_base_velocity(vx, vy, wz, limits)


# ---------------------------------------------------------------------------
# The gripper, and the calibration that does not exist yet
# ---------------------------------------------------------------------------



# ---------------------------------------------------------------------------
# command_distance, calibrated with a ruler (2026-10-15)
# ---------------------------------------------------------------------------
#
# `/gripper_controller/command_distance` is NOT metres of opening. Measured on the robot with
# nothing in the hand, six commands, the operator reading the PAD gap
# (internal file m5_command_distance.py (not released), raw in an internal data folder (2026-10-15)):
#
#     command   pad gap
#      0.000     33 mm   <-- mechanical floor
#      0.030     33 mm   <-- mechanical floor
#      0.040     47 mm
#      0.050     60 mm
#      0.060     70 mm
#      0.072     83 mm
#
# Above the knee the relation is linear to within 1.11 mm over four points.

COMMAND_GAP_SCALE: float = 1.1119
"""Metres of pad gap per metre of ``command_distance``. MEASURED, 2026-10-15.

Not 1.0: the command is about 11 % compressed relative to real opening. Four responsive points,
worst residual **1.11 mm**, so this is a fit with genuine evidence rather than a two-point line.
"""

COMMAND_GAP_OFFSET_M: float = 0.00329
"""Additive offset, metres, in ``gap = COMMAND_GAP_SCALE * command + COMMAND_GAP_OFFSET_M``."""

COMMAND_CALIBRATED_RANGE_M: tuple[float, float] = (0.040, 0.072)
"""Command range the fit was measured over. Outside it, the conversion is extrapolation."""

PAD_GAP_FLOOR_M: float = 0.033
"""Smallest pad gap an EMPTY hand reaches, metres. MEASURED, 2026-10-15.

Commands 0.000 and 0.030 both produce 33 mm while ``hand_motor_joint`` moves 0.226 rad: the
fingers meet each other and further closing compresses the springs instead of narrowing the pads.

Two consequences. The hand **cannot pad-grip an object narrower than ~33 mm** -- the 5 cm task cube
is well clear, but 2026-10-09's 35 mm cube sat only just above it. And commanding *below* the floor
is still meaningful **when an object is present**, because the object stops the fingers first; that
is exactly how a firm grasp is produced.
"""

COMMAND_KNEE_M: tuple[float, float] = (0.030, 0.040)
"""The knee is bracketed between these commands; it was not localised further."""


# ---------------------------------------------------------------------------
# The grasp detector, calibrated 2026-10-16
# ---------------------------------------------------------------------------
#
# `grasp_min_span`'s 0.06 m threshold is written as a width and this hand gives no width (N27).
# What it does give, at a PINNED close command, is an enormous separation between holding the task
# cube and closing on nothing. Measured over 8 closes (4 each, alternating so session drift could
# not masquerade as the effect) at command 0.0375 -- a real 45 mm pad gap, i.e. 5 mm of over-closure
# on the 50 mm cube -- internal file m6_grasp_detector.py (not released):
#
#     signal                mean grasp   mean empty   pooled sd     d'
#     spring_r_pos             0.81783      0.56978    0.001538   161.3   <-- ADOPTED
#     spring_l_pos             0.79639      0.57195    0.001410   159.2
#     motor_pos               -0.50000     -0.27652    0.001424   157.0   (CLAMPED, see below)
#     fingertip_m             -0.07026     -0.04136    0.000192   150.5   (CLAMPED, see below)
#     spring_effort_mean       2.48696      1.22180    0.008417   150.2
#
# TWO OF THOSE d' VALUES ARE ARTEFACTS, and the distinction matters. `motor_pos` sits at its -0.500
# limit and `fingertip_m` at its -0.0703 floor whenever the hand grips: their grasp-class standard
# deviation is ~1e-6, which is a CLAMP, not precision, so their d' is inflated by quantisation
# rather than earned. The adopted signal has genuine variation in both classes (grasp range
# 0.00146 rad), so its d' is real.
#
# ROBUST TO THE SMALL SAMPLE. d' from n=4 per class rests on an sd with 3 degrees of freedom, which
# is a poor estimate. It does not matter here: the separation is 0.2481 rad against a pooled sd of
# 0.0015, so even a fivefold underestimate of the sd leaves d' above 32.

GRASP_SIGNAL: str = "hand_r_spring_proximal_joint"
"""The joint whose position is the adopted grasp signal. Pre-registered as the highest d'."""

GRASP_THRESHOLD_RAD: float = 0.693805
"""Grasp iff :data:`GRASP_SIGNAL` position exceeds this. MEASURED midpoint, 2026-10-16.

Grasp sits 80.6 pooled sd above it and empty 80.6 below. The pre-registered rule asked for d' >= 6.
"""

GRASP_THRESHOLDS_BOTH_RAD: dict[str, float] = {
    "hand_l_spring_proximal_joint": 0.684254,
    "hand_r_spring_proximal_joint": 0.693805,
}
"""Per-side midpoints, for the stricter both-springs test. Each is 79.6 / 80.6 pooled sd clear.

Requiring BOTH is strictly safer than the adopted single-signal test, because a one-sided grasp --
the cube caught by one finger -- fails it where the right-hand signal alone could pass. It was NOT
pre-registered, so it is offered rather than substituted: choosing it is a design decision and
belongs in the trial record.
"""

GRASP_DETECTOR_SCOPE: str = (
    "Calibrated for the 50 mm task cube at command 0.0375 (a 45 mm real pad gap), fully held or "
    "fully absent. It does NOT cover a partially-held object, an object dropped mid-trial, or a "
    "different object width -- none of those were measured, because all three need arm motion and "
    "m6_grasp_detector.py never commands the arm."
)
"""What the detector was and was not validated on. Quote this in any trial record that uses it."""

@dataclass(frozen=True)
class GripperCalibration:
    """How to command the hand, and how to read a policy-comparable span back.

    Commanding is measured. Reading back is **not calibrated on this robot** and this class
    refuses to invent the conversion; see :meth:`span_from_fingertip_distance`.
    """

    open_command_m: float = 0.072
    """Open command, metres. The value internal file grip_object.py (not released) used on the robot
    (``OPEN_M``) across all four recorded closes, so it is known to work. Measured 2026-10-15 to
    produce **83 mm** of real pad gap -- see :data:`COMMAND_GAP_SCALE`."""

    object_width_m: float | None = None
    """Width of the object to be grasped, metres. Required to form a close command."""

    close_margin_m: float = 0.005
    """Command this much *under* the object width, metres. MEASURED, §10.2.

    The distinguishing variable turned out to be over-closure: commanding 15 mm tighter than
    the object drives the springs to their stop and makes a real grasp *indistinguishable
    from an empty close* (spring positions 0.714/0.733 rad vs 0.726/0.728 empty).
    Commanding 5 mm tighter leaves them partially deflected -- 0.623/0.633 rad -- which is
    the real holding condition and separates cleanly from empty. 5 mm is also
    ``grip_object.py``'s own default.
    """

    span_offset_m: float | None = None
    """Additive offset from ``fingertip_distance`` to the policy's ``fingertip_span``, metres.

    ``None`` means uncalibrated, which is the honest state today. The topic reads
    **-56.33 mm** holding a 35 mm cube and **-70.26 mm** bottomed out empty (§10.2) -- both
    negative, so it is not a physical gap once the fingers contact. The policy's span is a
    real distance (simulation: 0.0632 m closed to 0.1432 m open, ``robots/hsr.py:245-246``,
    and measured on *HSR-B* geometry, whose fingers sit +-4 mm narrower per side at a 45
    rather than 40 degree distal angle). §10.3: *"grasp_min_span has no calibrated meaning
    on this robot yet"*, and calibrating it needs the 5 cm cube the task actually uses.

    Supplying a number here is a claim that the calibration was done. It belongs in the
    trial record, not in a default.
    """

    def close_command_m(self) -> float:
        """The close command for :attr:`object_width_m`.

        Raises:
            ValueError: no object width was given. There is no sensible default: the whole
                finding of §10.2 is that the command must be referenced to the object.
        """
        if self.object_width_m is None:
            raise ValueError(
                "GripperCalibration.object_width_m is required to form a close command: the lab hardware record "
                "10.2 measured that the command must be 5 mm under the OBJECT's width (15 mm under bottoms "
                "the springs out and makes a real grasp indistinguishable from an empty close)."
            )
        target_gap_m = float(self.object_width_m) - float(self.close_margin_m)
        return self.command_for_gap(target_gap_m)

    def gap_for_command(self, command_m: float) -> float:
        """Real pad gap, metres, that ``command_m`` produces on an EMPTY hand."""
        return COMMAND_GAP_SCALE * float(command_m) + COMMAND_GAP_OFFSET_M

    def command_for_gap(self, gap_m: float) -> float:
        """The ``command_distance`` value that produces ``gap_m`` of real pad gap.

        This is the correction that makes the margin in :attr:`close_margin_m` mean what it says.
        Before 2026-10-15 this class returned ``object_width_m - close_margin_m`` **as the
        command**, treating the topic as metres of opening. It is not: commanding 0.045 for a
        50 mm cube yields a **53.3 mm** gap -- 3.3 mm *wider* than the cube rather than 5 mm
        tighter -- which is why that grasp was slack, and why the operator could see it was
        closing too lightly when the numbers alone did not say so.

        Commanding below :data:`PAD_GAP_FLOOR_M` is permitted, not clamped: with an object between
        the fingers the object stops them first, and over-closing onto it is how a firm grasp is
        made. Clamping here would silently weaken every grasp.
        """
        command = (float(gap_m) - COMMAND_GAP_OFFSET_M) / COMMAND_GAP_SCALE
        return max(0.0, command)

    def is_grasping(self, spring_positions: dict[str, float], require_both: bool = False) -> bool:
        """True if the hand is holding the task object, from spring deflection.

        This replaces the span test for the GRASP GATE only. It does not supply the policy's
        ``fingertip_span`` observation, which is a different quantity and still uncalibrated --
        see :meth:`span_from_fingertip_distance`.

        Args:
            spring_positions: joint name -> position, rad. Must contain the keys this checks.
            require_both: use the stricter both-springs test. Catches a one-sided grasp, which the
                adopted single-signal test can pass. Record which you used.

        Raises:
            KeyError: a required spring joint is absent. Deliberately fatal: a missing signal must
                not read as "not grasping", because a grasp gate that silently answers False on
                bad input stops a trial and looks like a failed grasp.
        """
        if require_both:
            return all(float(spring_positions[j]) > t
                       for j, t in GRASP_THRESHOLDS_BOTH_RAD.items())
        return float(spring_positions[GRASP_SIGNAL]) > GRASP_THRESHOLD_RAD

    def command_is_extrapolated(self, command_m: float) -> bool:
        """True if ``command_m`` lies outside the range the calibration was measured over.

        Not an error -- a firm grasp legitimately commands below it -- but a caller writing a
        trial record should say so rather than quote the conversion as measured.
        """
        lo, hi = COMMAND_CALIBRATED_RANGE_M
        return not (lo <= float(command_m) <= hi)

    def span_from_fingertip_distance(self, distance_m: float) -> float:
        """Convert the reported fingertip distance into the policy's ``fingertip_span``.

        Raises:
            NotImplementedError: :attr:`span_offset_m` is unset. Deliberately fatal rather
                than a fallback: ``fingertip_span`` is one of the policy's eight inputs, and
                feeding it a raw -0.056 m where training only ever saw +0.063 to +0.143 m
                would put that input ~0.12 m outside its own distribution on every single
                step while every shape and width check still passed.
        """
        if self.span_offset_m is None:
            raise NotImplementedError(
                "fingertip_span is not calibrated on this robot. /gripper_controller/fingertip_distance reads "
                "-56.33 mm on a 35 mm cube and -70.26 mm empty (the lab hardware record 10.2), while the "
                "policy's span is a real 0.0632-0.1432 m distance. The 2026-10-15 ruler sweep did NOT fix "
                "this: against the true pad gap on an EMPTY hand the relation is non-linear (scale 0.33, "
                "worst residual 6.05 mm over four points) and it cannot transfer to the holding case at all, "
                "because with an object the fingers stop while the motor keeps travelling, so the reading "
                "moves while the gap does not. An ADDITIVE offset is the wrong model. Calibrate against the "
                "5 cm task cube in the holding condition and pass GripperCalibration(span_offset_m=...), "
                "recording it in the trial log. Refusing to guess."
            )
        return float(distance_m) + float(self.span_offset_m)


# ---------------------------------------------------------------------------
# The missing scene estimate
# ---------------------------------------------------------------------------


class SceneEstimator(Protocol):
    """The object/target/palm geometry the policy needs and no topic provides.

    An injected dependency on purpose. Four of the eight observation terms --
    ``object_position``, ``object_ee_offset``, ``target_position``,
    ``object_target_offset`` -- are functions of these three points, so this protocol is
    exactly the hardware gap, made explicit and typed.

    **Frame contract, and it has a trap in it.** All three return metres as ``(x, y, z)``
    where ``x`` and ``y`` are in the base frame (rotated by the base yaw, origin at the base)
    but **``z`` is height above the FLOOR**, not height above the base frame's origin. That
    is what ``mobile._to_base`` does: it rotates ``x``/``y`` about the base but takes ``z``
    straight from the world, relative to the environment origin
    (``mdp/mobile.py:46-51``). Getting this wrong is a constant z offset on three terms.

    Implementations of record (none exist yet):

    * a head-camera object detector plus ``/tf``;
    * a hand-camera detector -- blocked, since the hand camera published no ``camera_info``
      and its mount pose is unmeasured (§11.1);
    * a scripted estimator for gate G5, where the object is placed at a measured pose and
      the geometry is therefore known without perception. **This is the one to write
      first**, because G5 must pass before any policy runs anyway.
    """

    def object_position_base(self) -> tuple[float, float, float]:
        """Object position. See the frame contract above."""
        ...

    def palm_position_base(self) -> tuple[float, float, float]:
        """``hand_palm_link`` origin, i.e. the frame ``ee_frame`` tracks in simulation.

        Obtainable on hardware without perception: ``robot_state_publisher`` publishes the
        full ``/tf`` chain from ``/joint_states``, so a ``tf2`` lookup of
        ``base_link -> hand_palm_link`` gives this. Left in this protocol rather than
        implemented here because the HSR-C ``hand_palm_joint`` origin is (0, 0, 0.155)
        against HSR-B's (0.012, 0, 0.1405) -- a +14.5 mm z, -12 mm x difference against a
        50 mm success threshold -- so whether to use the robot's own TF or the training
        robot's FK is a decision the reviewer should make explicitly, not a default.
        """
        ...

    def target_position_base(self) -> tuple[float, float, float]:
        """Placement target. Task specification plus localisation; not needed by a 23-D policy."""
        ...


class UnavailableSceneEstimator:
    """The default: every scene quantity raises. This is the Phase 5 gap, in code.

    Not an abstract base class with abstract methods, because the point is that the bridge
    is *constructible and runnable in ``--dry-run``* with this installed -- an operator can
    bring the node up, confirm DDS, confirm ``/joint_states`` resolves 13 joints by name,
    confirm the watchdog fires, and see precisely which terms are missing -- without a
    perception stack existing.
    """

    _WHY = (
        "No object pose is available from any topic on this robot. The head camera produces no object "
        "estimate, and the hand camera published no camera_info during the 2026-10-09 capture window, so "
        "its intrinsics and mount pose are unknown (the lab hardware record 11.1). Inject a SceneEstimator: "
        "for gate G5's scripted trials the object is placed at a measured pose, so a scripted estimator is "
        "both sufficient and the right thing to write first. A zero is NOT an acceptable default -- a zero "
        "object position is a policy reaching confidently for the origin of its own base frame."
    )

    def object_position_base(self) -> tuple[float, float, float]:
        raise NotImplementedError(f"object_position_base: {self._WHY}")

    def palm_position_base(self) -> tuple[float, float, float]:
        raise NotImplementedError(
            "palm_position_base: available in principle from a tf2 lookup of base_link -> hand_palm_link "
            "(robot_state_publisher publishes the chain from /joint_states), but not implemented here "
            "because the HSR-B/HSR-C hand_palm_joint origins differ by +14.5 mm in z and -12 mm in x "
            "against a 50 mm success threshold, and which one to use is a reviewer's decision."
        )

    def target_position_base(self) -> tuple[float, float, float]:
        raise NotImplementedError(f"target_position_base: {self._WHY}")


# ---------------------------------------------------------------------------
# Robot state and observation assembly
# ---------------------------------------------------------------------------


@dataclass
class RobotState:
    """The latest thing each subscription saw. Plain data, so assembly stays testable.

    Timestamps are ``time.monotonic()`` *receive* times, not message stamps. That matches
    ``hsr_measure.py``, which recorded ``time.time()`` on arrival, and it is the right clock
    for a watchdog: a message stamp cannot detect a publisher that has stopped publishing.
    """

    arm_position: tuple[float, ...] | None = None
    """``obs_layout.ARM_CHAIN_JOINTS`` order, resolved by NAME out of ``/joint_states``."""

    arm_velocity: tuple[float, ...] | None = None
    hand_motor_effort_nm: float = 0.0
    fingertip_distance_m: float | None = None
    prev_fingertip_distance_m: float | None = None
    last_joint_state_s: float | None = None
    last_close_command_s: float | None = None
    bumper_front: bool = False
    bumper_back: bool = False
    missing_joints: tuple[str, ...] = ()
    """Arm joints absent from the last ``/joint_states``. Non-empty is fatal, not a warning:
    the 13 published joints are exactly the policy's 13 (§11.2), so a missing one means the
    control stack is not the one that was measured."""


def build_observation(
    state: RobotState,
    estimator: SceneEstimator,
    calibration: GripperCalibration,
    prev_action: Sequence[float],
    dim: int,
) -> list[float]:
    """Assemble the flat policy observation from robot state plus an injected scene estimate.

    ROS-free on purpose: this is the function that has to be *right*, so it is a pure
    function of a data object and is unit-testable without a robot. It mirrors
    ``PolicyArm.observation()`` (internal file validate_mobile_pickplace_modular.py (not released):377-417``)
    term for term, and delegates ordering and width checking to
    :func:`obs_layout.assemble` so that the order cannot drift from the declared layout.

    The term-by-term correspondences that are easy to get wrong, all verified against
    ``mdp/mobile.py`` and ``mdp/observations.py``:

    * ``joint_pos`` is ``joint_pos_rel`` = measured minus :data:`obs_layout.ARM_HOME_POSITION`
      (only ``arm_flex_joint`` is non-zero there, at -0.05 rad).
    * ``joint_vel`` is ``joint_vel_rel``, and the default velocity is zero, so no offset.
    * ``object_ee_offset`` is ``object - palm``: *from* the palm *to* the object.
    * ``object_target_offset`` is ``target - object``: *from* the object *to* the target. It
      is a difference of positions, so it is **rotated** into base axes, not re-origined --
      which is automatic here because the estimator already returns base-frame points.
    * ``actions`` is the policy's own previous 6-D output. Note ``mdp.last_action`` reports
      the *applied* (delayed) command, which under ``DelayedAction`` is not what the policy
      last emitted; with no delay term in the deployment config this is the same thing, but
      the plan's Phase 3 adds a pending-queue observation and this is the line that would
      have to change with it.

    Args:
        state: Latest robot state. Must have an arm position and velocity.
        estimator: Supplies the scene geometry. Raises ``NotImplementedError`` by default.
        calibration: Supplies ``fingertip_span``. Raises if uncalibrated.
        prev_action: The 6-D previous policy output; zeros before the first step.
        dim: Observation width, from the policy's own first linear layer.

    Returns:
        ``dim`` floats in layout order.

    Raises:
        RuntimeError: no ``/joint_states`` has been received yet, or arm joints were missing
            from it.
        NotImplementedError: the scene estimate or the span calibration is unavailable.
        ValueError: a width mismatch, raised by :func:`obs_layout.assemble`.
    """
    if state.arm_position is None or state.arm_velocity is None:
        raise RuntimeError("No /joint_states received yet; refusing to assemble an observation.")
    if state.missing_joints:
        raise RuntimeError(
            f"/joint_states did not contain {list(state.missing_joints)}. The robot publishes exactly 13 "
            f"joints and they are exactly the policy's 13 (the lab hardware record 11.2), so a missing one "
            f"means this is not the control stack that was measured."
        )
    if state.fingertip_distance_m is None:
        raise RuntimeError("No message on the fingertip distance topic yet; fingertip_span is unavailable.")

    terms = obs_layout.layout_for(dim)
    names = {t.name for t in terms}

    obj = estimator.object_position_base()
    palm = estimator.palm_position_base()
    parts: dict[str, Sequence[float] | float] = {
        "joint_pos": [q - q0 for q, q0 in zip(state.arm_position, obs_layout.ARM_HOME_POSITION)],
        "joint_vel": list(state.arm_velocity),
        "object_position": list(obj),
        "object_ee_offset": [o - p for o, p in zip(obj, palm)],
        "fingertip_span": calibration.span_from_fingertip_distance(state.fingertip_distance_m),
        "actions": list(prev_action),
    }
    if "target_position" in names:
        target = estimator.target_position_base()
        parts["target_position"] = list(target)
        parts["object_target_offset"] = [t - o for t, o in zip(target, obj)]
    return obs_layout.assemble(parts, dim)


# ---------------------------------------------------------------------------
# Policy
# ---------------------------------------------------------------------------


class PolicyRunner(Protocol):
    """A loaded policy, reduced to the two things the bridge needs."""

    @property
    def obs_dim(self) -> int:
        """Observation width, taken from the policy's own first linear layer."""
        ...

    def act(self, observation: Sequence[float]) -> list[float]:
        """One deterministic forward pass. Returns the raw action vector."""
        ...


def _mlp_input_width(state_dict) -> int:
    """Input width of an rsl-rl ``MLPModel`` state dict.

    The same derivation as ``validate_mobile_pickplace_modular.py:261-264``
    (``_mlp_io_dims``), which is the assembly that has actually been run against the frozen
    checkpoints. The first ``mlp.N.weight`` by numeric index is the input layer, and its
    second dimension is the observation width. **This is the authority on the layout** --
    not a flag, not a config, not this repository's documentation.
    """
    indices = sorted(int(k.split(".")[1]) for k in state_dict if k.startswith("mlp.") and k.endswith(".weight"))
    if not indices:
        raise ValueError(
            "No 'mlp.N.weight' entries in the state dict, so the observation width cannot be read from the "
            "policy itself. Pass --obs-dim only if you can state why the policy's own first layer is "
            "unreadable -- the width assertion is the reason this pipeline is trustworthy."
        )
    return int(state_dict[f"mlp.{indices[0]}.weight"].shape[1])


class TorchScriptPolicy:
    """A TorchScript-exported policy, with its observation normaliser applied explicitly.

    **Why the normaliser is required rather than optional.** rsl-rl's actor consumes
    *normalised* observations: the checkpoint carries the empirical per-dimension mean and
    standard deviation of every observation seen in training, and
    ``runner.get_inference_policy()`` wires that in. Only upstream ONNX/JIT boilerplate
    exists in this repository (``scripts/rsl_rl/play.py:188-213``) and **it does not export
    the normaliser**, so a naively exported module fed raw SI observations sees the wrong
    input scale on every dimension. That is not a degradation, it is a different function.
    So: statistics are mandatory unless the caller explicitly declares the export already
    contains them.

    **Untested.** No exporter that emits these statistics exists yet (approved plan, Phase 5
    item 4). This class defines the artefact the exporter has to produce: a file loadable by
    ``torch.load`` containing ``mean``, ``std`` and optionally ``eps``.
    """

    def __init__(self, module, obs_dim: int, mean=None, std=None, eps: float = 1.0e-2) -> None:
        self._module = module
        self._obs_dim = int(obs_dim)
        self._mean, self._std, self._eps = mean, std, float(eps)

    @property
    def obs_dim(self) -> int:
        return self._obs_dim

    def act(self, observation: Sequence[float]) -> list[float]:
        import torch  # local: the robot may not have torch at import time

        with torch.no_grad():
            x = torch.tensor([list(observation)], dtype=torch.float32)
            if self._mean is not None and self._std is not None:
                x = (x - self._mean) / (self._std + self._eps)
            return [float(v) for v in self._module(x).reshape(-1)]


def load_policy(
    path: str,
    normaliser_path: str | None,
    obs_dim: int | None = None,
    allow_unnormalised: bool = False,
) -> PolicyRunner:
    """Load a TorchScript policy and its observation normaliser.

    Args:
        path: TorchScript module, as ``torch.jit.load`` consumes it.
        normaliser_path: File with ``mean``/``std`` tensors, or ``None``.
        obs_dim: Override for the observation width. Avoid: the policy's own first layer is
            the authority, and overriding it defeats the width assertion.
        allow_unnormalised: Explicitly run without normalisation. For a module that already
            contains the normaliser internally, and for nothing else.

    Raises:
        RuntimeError: no normaliser and ``allow_unnormalised`` not set, or the width cannot
            be determined.
    """
    import torch

    module = torch.jit.load(path, map_location="cpu")
    module.eval()

    width = obs_dim
    if width is None:
        try:
            width = _mlp_input_width(module.state_dict())
        except (ValueError, KeyError, IndexError) as exc:
            raise RuntimeError(
                f"Could not read the observation width from {path}: {exc} Pass --obs-dim, and record in the "
                f"trial log why the policy's own first layer was unreadable."
            ) from exc

    mean = std = None
    eps = 1.0e-2
    if normaliser_path is not None:
        stats = torch.load(normaliser_path, map_location="cpu", weights_only=False)
        try:
            mean, std = stats["mean"], stats["std"]
        except (TypeError, KeyError) as exc:
            raise RuntimeError(
                f"{normaliser_path} does not contain 'mean' and 'std'. The exporter must emit the "
                f"observation normaliser's empirical statistics; see TorchScriptPolicy's docstring."
            ) from exc
        eps = float(stats.get("eps", eps)) if hasattr(stats, "get") else eps
        if len(mean.reshape(-1)) != width:
            raise RuntimeError(
                f"Normaliser statistics are {len(mean.reshape(-1))}-D but the policy consumes {width}-D. "
                f"They are not from this checkpoint."
            )
    elif not allow_unnormalised:
        raise RuntimeError(
            "No observation normaliser given. rsl-rl's actor consumes NORMALISED observations and the "
            "repository's only export path (scripts/rsl_rl/play.py:188-213) does not export the "
            "normaliser, so a module fed raw SI observations sees the wrong input scale on every "
            "dimension. Pass --normaliser, or --allow-unnormalised if the exported module already applies "
            "it internally -- and say which in the trial log."
        )
    return TorchScriptPolicy(module, width, mean, std, eps)


# ---------------------------------------------------------------------------
# The node
# ---------------------------------------------------------------------------


@dataclass
class BridgeConfig:
    """Everything the bridge needs that is not a topic name or a safety threshold."""

    topics: Topics = field(default_factory=Topics)
    calibration: GripperCalibration = field(default_factory=GripperCalibration)
    control_hz: float = 60.0
    """Policy rate, matching simulation (decimation 2 at 120 Hz physics).

    Note the measured context: command-to-motion latency is ~53 ms (§9.1), i.e. 3.2 control
    steps at 60 Hz. The simulation's ``ACTION_DELAY_STEPS = 2`` (33 ms) already cost 0.345
    success, so this rate is not generous -- it is the rate the policy was trained at, and
    the latency gap is the subject of the plan's Phase 3/G4, not of this bridge.
    """

    base_velocity_limits: tuple[float, float, float] = safety.BASE_VELOCITY_LIMIT_TRIAL
    dry_run: bool = True
    """Default TRUE. A bridge that publishes nothing unless explicitly told to is the only
    safe default for a module that has never run against the robot."""

    settle_callbacks: int = 60
    """Spins to collect a baseline before commanding, as both hardware scripts do."""

    node_name: str = "hsrlab_hardware_bridge"


class HardwareBridge:
    """The ROS 2 node: subscribe, assemble, infer, publish -- with a watchdog.

    Composition rather than subclassing ``rclpy.node.Node``, so that ``rclpy`` is imported
    in :meth:`start` and this class can be constructed and inspected on a machine without
    ROS. Nothing is published by ``__init__``.

    Lifecycle::

        bridge = HardwareBridge(cfg, policy, estimator)   # no ROS, no I/O
        bridge.start()                                    # DDS check, node, pubs, subs
        try:
            bridge.spin(duration_s=...)                   # settle, then control
        finally:
            bridge.safe_stop(); bridge.shutdown()         # always, as hsr_measure.py does

    :meth:`spin` itself wraps its loop in ``try/finally`` and calls :meth:`safe_stop`, so the
    outer ``finally`` is belt and braces -- which is the correct number of belts for a
    program that moves a 37 kg robot.
    """

    def __init__(
        self,
        config: BridgeConfig | None = None,
        policy: PolicyRunner | None = None,
        estimator: SceneEstimator | None = None,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cfg = config or BridgeConfig()
        self.policy = policy
        self.estimator: SceneEstimator = estimator or UnavailableSceneEstimator()  # type: ignore[assignment]
        self.clock = clock
        self.state = RobotState()
        self.decoder = ActionDecoder()
        self.obs_dim = policy.obs_dim if policy is not None else obs_layout.FULL_OBS_DIM
        self.prev_action = [0.0] * 6
        self.aborts: list[str] = []
        self._width_checked = False
        self._node = None
        self._pubs: dict[str, object] = {}
        self._rclpy = None

    # -- startup ---------------------------------------------------------

    def start(self) -> None:
        """Check the environment, then create the node, publishers and subscriptions.

        The order matters: :func:`require_cyclonedds_uri` runs before ``rclpy.init`` so the
        operator gets the DDS message instead of a node that comes up and sees nothing.
        """
        require_cyclonedds_uri()
        LOGGER.warning("%s", ARM_CONTROLLER_PREREQUISITE)
        if self.cfg.dry_run:
            LOGGER.warning("DRY RUN: observations will be assembled and logged; NO command will be published.")
        for side, topic in (("front", self.cfg.topics.bumper_front), ("back", self.cfg.topics.bumper_back)):
            if topic is None:
                LOGGER.warning(
                    "No %s bumper topic configured: running WITHOUT a collision abort. The base_%s_bumper "
                    "sensor exists on HSR-C but its topic name was not captured on 2026-10-09, and guessing "
                    "one would give a subscription that never fires -- indistinguishable from no collision.",
                    side,
                    side[0],
                )

        import rclpy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from sensor_msgs.msg import JointState
        from std_msgs.msg import Float32, Float64MultiArray

        self._rclpy = rclpy
        rclpy.init()
        node = rclpy.create_node(self.cfg.node_name)
        self._node = node
        self._msg_twist, self._msg_f32, self._msg_f64a = Twist, Float32, Float64MultiArray

        t = self.cfg.topics
        self._pubs["base"] = node.create_publisher(Twist, t.base_cmd_vel, 10)
        self._pubs["arm"] = node.create_publisher(Float64MultiArray, t.arm_command, 10)
        self._pubs["gripper"] = node.create_publisher(Float32, t.gripper_command, 10)

        node.create_subscription(JointState, t.joint_states, self._on_joint_states, 100)
        node.create_subscription(Float32, t.fingertip_distance, self._on_fingertip, 50)
        node.create_subscription(Odometry, t.wheel_odom, self._on_odom, 10)
        if t.bumper_front is not None or t.bumper_back is not None:
            from std_msgs.msg import Bool

            if t.bumper_front is not None:
                node.create_subscription(Bool, t.bumper_front, self._on_bumper_front, 10)
            if t.bumper_back is not None:
                node.create_subscription(Bool, t.bumper_back, self._on_bumper_back, 10)

    # -- callbacks -------------------------------------------------------

    def _on_joint_states(self, msg) -> None:
        """Resolve the arm chain and the hand motor BY NAME. Never by index.

        ``/joint_states`` publishes its own ordering of 13 joints and that ordering is not
        the policy's; ``hsr_measure.py`` and ``grip_object.py`` both build a name index for
        exactly this reason. Positional indexing here would be the single highest-leverage
        mistake available in this file.
        """
        index = {name: i for i, name in enumerate(msg.name)}
        wanted = obs_layout.ARM_CHAIN_JOINTS
        missing = tuple(j for j in wanted if j not in index)
        self.state.missing_joints = missing
        if missing:
            return
        has_vel = bool(msg.velocity)
        has_eff = bool(msg.effort)
        self.state.arm_position = tuple(float(msg.position[index[j]]) for j in wanted)
        self.state.arm_velocity = tuple(float(msg.velocity[index[j]]) if has_vel else 0.0 for j in wanted)
        if has_eff and "hand_motor_joint" in index:
            self.state.hand_motor_effort_nm = float(msg.effort[index["hand_motor_joint"]])
        self.state.last_joint_state_s = self.clock()

    def _on_fingertip(self, msg) -> None:
        self.state.prev_fingertip_distance_m = self.state.fingertip_distance_m
        self.state.fingertip_distance_m = float(msg.data)

    def _on_odom(self, msg) -> None:
        """Logged only. ``open_loop_control: true`` means this reports intent, not motion (§9)."""

    def _on_bumper_front(self, msg) -> None:
        self.state.bumper_front = bool(msg.data)

    def _on_bumper_back(self, msg) -> None:
        self.state.bumper_back = bool(msg.data)

    # -- the control step ------------------------------------------------

    def assemble(self) -> list[float]:
        """Assemble one observation, and on the first call assert its width against the policy.

        The assertion is the reason the modular validation pipeline is trustworthy: the
        checkpoint's first linear layer selects the layout, the layout drives the assembly,
        and the assembled width is then checked against that same number before any
        inference happens. A policy whose width is neither 29 nor 23 is rejected rather than
        fed a vector of the wrong shape -- which would otherwise run, produce finite
        actions, and move the robot smoothly to the wrong place.
        """
        obs = build_observation(self.state, self.estimator, self.cfg.calibration, self.prev_action, self.obs_dim)
        if not self._width_checked:
            if self.policy is not None and len(obs) != self.policy.obs_dim:
                raise RuntimeError(
                    f"Assembled observation is {len(obs)}-D, but the policy's first linear layer consumes "
                    f"{self.policy.obs_dim}-D. Layout: "
                    f"[{', '.join(f'{t.name} {t.width}' for t in obs_layout.layout_for(self.obs_dim))}]."
                )
            LOGGER.info(
                "Observation width check passed: %d-D, terms [%s]. Missing-on-hardware terms supplied by the "
                "injected estimator: %s",
                len(obs),
                ", ".join(f"{t.name}:{t.width}" for t in obs_layout.layout_for(self.obs_dim)),
                list(obs_layout.unavailable_terms(self.obs_dim)),
            )
            self._width_checked = True
        return obs

    def check_safety(self) -> safety.SafetyVerdict:
        """Run the safety layer against current state."""
        since_close = (
            None
            if self.state.last_close_command_s is None
            else self.clock() - self.state.last_close_command_s
        )
        return safety.evaluate(
            now_s=self.clock(),
            last_joint_state_s=self.state.last_joint_state_s,
            hand_motor_effort_nm=self.state.hand_motor_effort_nm,
            seconds_since_close_command=since_close,
            bumper_front=self.state.bumper_front,
            bumper_back=self.state.bumper_back,
        )

    def step(self) -> bool:
        """One control cycle: safety, observe, infer, publish. Returns whether to continue.

        A failed safety check publishes a safe stop and returns ``False``. It does not raise:
        the caller's ``finally`` would publish the stop anyway, but returning lets the reason
        be logged and the trial recorded before unwinding.
        """
        verdict = self.check_safety()
        if not verdict.ok:
            self.aborts.extend(verdict.aborts)
            for reason in verdict.aborts:
                LOGGER.error("ABORT: %s", reason)
            self.safe_stop()
            return False

        obs = self.assemble()
        if self.policy is None:
            LOGGER.info("obs[%d] = %s", len(obs), ["%.4f" % v for v in obs])
            return True

        action = self.policy.act(obs)
        if len(action) != 6:
            raise RuntimeError(
                f"Policy produced a {len(action)}-D action; the PickPlace interface is 6-D (5 arm + 1 "
                f"gripper). A mismatch here means the loaded policy is not the one this bridge decodes."
            )
        if self.state.arm_position is not None and not self.decoder.is_seeded:
            self.decoder.reset(self.state.arm_position)
        arm = self.decoder.arm_targets(action[:5])
        open_hand = ActionDecoder.gripper_open(action[5])
        self.publish_arm(arm)
        self.publish_gripper(open_hand)
        self.prev_action = [float(v) for v in action]
        return True

    def spin(self, duration_s: float, max_duration_s: float = 120.0) -> int:
        """Settle, then run the control loop for at most ``duration_s``. Returns an exit code.

        Args:
            duration_s: Run length, seconds.
            max_duration_s: Hard cap. ``hsr_measure.py`` caps duration at 3 s and
                ``assert``s it before anything moves; a closed-loop episode legitimately
                needs longer (the simulated mean episode is ~22 s), but an *unbounded* loop
                is not something to hand a supervised trial. 120 s is a choice, not a
                measurement.

        Raises:
            ValueError: the duration is non-positive or over the cap. Asserted before any
                command, in the style of the two scripts that have driven this robot.
            RuntimeError: :meth:`start` was not called.
        """
        if not 0.0 < duration_s <= max_duration_s:
            raise ValueError(f"duration {duration_s} s outside (0, {max_duration_s}] s.")
        if self._node is None or self._rclpy is None:
            raise RuntimeError("start() must be called before spin().")
        rclpy = self._rclpy

        for _ in range(self.cfg.settle_callbacks):
            rclpy.spin_once(self._node, timeout_sec=0.02)
        if self.state.last_joint_state_s is None:
            self.safe_stop()
            raise RuntimeError(
                f"No /joint_states after {self.cfg.settle_callbacks} spins. Check CYCLONEDDS_URI, then "
                f"whether robot.launch.py is running at all -- on 2026-10-09 the stack was down and "
                f"/joint_states did not exist, with hsrb_robot_service blocked on 'Waiting until servo is "
                f"not ready', a physical interlock (the lab hardware record 8)."
            )
        if self.state.arm_position is not None:
            self.decoder.reset(self.state.arm_position)

        period = 1.0 / self.cfg.control_hz
        deadline = self.clock() + duration_s
        steps = 0
        try:
            while self.clock() < deadline:
                cycle = self.clock()
                if not self.step():
                    return 2
                steps += 1
                rclpy.spin_once(self._node, timeout_sec=max(0.0, period - (self.clock() - cycle)))
        finally:
            self.safe_stop()
            LOGGER.info("Ran %d control steps; aborts: %s", steps, self.aborts or "none")
        return 0

    # -- publishing ------------------------------------------------------

    def publish_arm(self, targets: Sequence[float]) -> None:
        """Publish arm position targets as a ``Float64MultiArray``.

        See :attr:`Topics.arm_command` for the unverifiable-ordering hazard this carries.
        """
        if self.cfg.dry_run:
            LOGGER.info("[dry-run] arm <- %s", ["%.4f" % v for v in targets])
            return
        msg = self._msg_f64a()
        msg.data = [float(v) for v in targets]
        self._pubs["arm"].publish(msg)

    def publish_gripper(self, open_hand: bool) -> None:
        """Publish a gripper distance command, and record when a close was commanded.

        The close timestamp is what gates both the effort abort's transient suppression and
        the ~4 s span-settling gate, so it is recorded here rather than by the caller: there
        must be exactly one place that knows when the hand was told to close.
        """
        distance = (
            self.cfg.calibration.open_command_m if open_hand else self.cfg.calibration.close_command_m()
        )
        if not open_hand:
            self.state.last_close_command_s = self.clock()
        if self.cfg.dry_run:
            LOGGER.info("[dry-run] gripper <- %.4f m (%s)", distance, "open" if open_hand else "close")
            return
        msg = self._msg_f32()
        msg.data = float(distance)
        self._pubs["gripper"].publish(msg)

    def publish_base(self, vx: float, vy: float, wz: float) -> None:
        """Publish a clamped base Twist. For the scripted base component, not the arm policy."""
        cvx, cvy, cwz = self.decoder.base_twist(vx, vy, wz, self.cfg.base_velocity_limits)
        if self.cfg.dry_run:
            LOGGER.info("[dry-run] base <- (%.3f, %.3f, %.3f)", cvx, cvy, cwz)
            return
        msg = self._msg_twist()
        msg.linear.x, msg.linear.y, msg.angular.z = cvx, cvy, cwz
        self._pubs["base"].publish(msg)

    def safe_stop(self, repeats: int = 25) -> None:
        """Publish a zero Twist repeatedly, and hold the arm where it is.

        ``repeats`` follows ``hsr_measure.py``, which publishes its zero Twist 25 times in
        its ``finally`` block. Once is not enough: this is best-effort UDP over a DDS stack
        that was observed failing to write to an unreachable static peer across ~100
        participant ports (§8).

        The arm is held by **re-publishing its last commanded target**, not by publishing
        nothing: with ``arm_trajectory_controller`` deactivated there is no controller
        holding a trajectory, so "stop" has to be expressed as a position command. It is
        also not the *measured* pose, because commanding the current pose of an arm that is
        still moving adds the tracking error to the target.
        """
        if self._node is None:
            LOGGER.info("Safe stop requested with no node: nothing was ever published, so nothing to stop.")
            return
        if self.cfg.dry_run:
            LOGGER.info("[dry-run] safe stop (zero Twist x%d, arm held)", repeats)
            return
        zero = self._msg_twist()
        held = self.decoder.last_arm_target
        arm_msg = None
        if held is not None:
            arm_msg = self._msg_f64a()
            arm_msg.data = [float(v) for v in held]
        for _ in range(repeats):
            self._pubs["base"].publish(zero)
            if arm_msg is not None:
                self._pubs["arm"].publish(arm_msg)
            if self._rclpy is not None:
                self._rclpy.spin_once(self._node, timeout_sec=0.01)

    def shutdown(self) -> None:
        """Destroy the node and shut ``rclpy`` down. Idempotent."""
        if self._node is not None:
            self._node.destroy_node()
            self._node = None
        if self._rclpy is not None:
            try:
                self._rclpy.shutdown()
            except Exception:  # pragma: no cover - rclpy raises if already down
                pass
            self._rclpy = None


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def build_arg_parser() -> argparse.ArgumentParser:
    """The CLI. ``--dry-run`` is the default and ``--execute`` is the opt-in."""
    p = argparse.ArgumentParser(
        prog="hardware_bridge",
        description=(
            "HSRLab sim-to-real bridge. SCAFFOLDING: never run against the robot. Gate G5 (>=20 scripted "
            "open-loop trials, human on the stop switch) must pass before any policy runs through it."
        ),
    )
    p.add_argument("--policy", default=None, help="TorchScript policy. Omitted: observation-only mode.")
    p.add_argument("--normaliser", default=None, help="Observation normaliser statistics (mean/std).")
    p.add_argument("--allow-unnormalised", action="store_true", help="Only if the export normalises internally.")
    p.add_argument("--obs-dim", type=int, default=None, help="Override the policy's own first-layer width. Avoid.")
    p.add_argument("--duration", type=float, default=5.0, help="Seconds to run.")
    p.add_argument("--object-width", type=float, default=None, help="Grasped object width, metres (e.g. 0.05).")
    p.add_argument(
        "--span-offset",
        type=float,
        default=None,
        help="fingertip_distance -> fingertip_span offset, metres. UNCALIBRATED on HSR-C; supplying it is a "
        "claim that the 5 cm cube calibration was done and recorded.",
    )
    p.add_argument("--bumper-front", default=None, help="Front bumper topic. Name not captured on 2026-10-09.")
    p.add_argument("--bumper-back", default=None, help="Back bumper topic.")
    p.add_argument(
        "--execute",
        action="store_true",
        help="Actually publish commands. Without it the bridge is a dry run: it assembles and logs "
        "observations and publishes nothing.",
    )
    p.add_argument("--log-level", default="INFO")
    return p


def main(argv: Sequence[str] | None = None) -> int:
    """Run the bridge. Returns a process exit code; publishes a safe stop on every path."""
    args = build_arg_parser().parse_args(argv)
    logging.basicConfig(
        level=getattr(logging, args.log_level.upper(), logging.INFO), format="%(levelname)s %(message)s"
    )

    policy = None
    if args.policy is not None:
        policy = load_policy(args.policy, args.normaliser, args.obs_dim, args.allow_unnormalised)

    cfg = BridgeConfig(
        topics=Topics(bumper_front=args.bumper_front, bumper_back=args.bumper_back),
        calibration=GripperCalibration(object_width_m=args.object_width, span_offset_m=args.span_offset),
        dry_run=not args.execute,
    )
    bridge = HardwareBridge(cfg, policy)
    try:
        bridge.start()
        return bridge.spin(args.duration)
    finally:
        bridge.safe_stop()
        bridge.shutdown()


if __name__ == "__main__":
    raise SystemExit(main())
