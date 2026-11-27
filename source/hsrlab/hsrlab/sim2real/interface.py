# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""The normalised HSR policy interface.

Plain dataclasses over NumPy arrays: no torch, no Isaac Lab, no ROS. That is
deliberate. The moment this module imports a simulator, the interface stops
being a contract and becomes an implementation detail of one side.

Every field below carries an explicit unit and frame, because the failure mode
this package exists to prevent is not a crash — it is a policy that runs on
hardware and moves smoothly to the wrong place because someone assumed radians
where the sender meant degrees, or WXYZ where the sender meant XYZW.

    policy ──► HSRAction ──┬──► IsaacLabAdapter   (to be written)
                           └──► RealHSRAdapter    (to be written; hardware-gated)

Two robots, two specs. HSRLab simulates an HSR-B; the lab's robot is an HSR-C, and
two arm joints have different limits. :data:`HSR_B_SPEC` and :data:`HSR_C_SPEC` are both
declared here, :data:`HSR_SPEC` is a backward-compatible alias for the HSR-B one, and
anything that talks to the physical robot uses :data:`HSR_C_SPEC` by name.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

# ---------------------------------------------------------------------------
# Robot specification
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class HSRRobotSpec:
    """Names, ordering, limits and rates that both sides must agree on.

    Joint ORDER is fixed here rather than inherited from the simulator. PhysX's
    DOF ordering is neither the URDF's order nor stable across asset rebuilds,
    so any serialised observation or action that relies on it is silently
    version-dependent.

    ONE SPEC IS NOT ENOUGH, and that is the whole reason ``model`` exists.
    Everything HSRLab simulates is an **HSR-B** (``hsrb4s``); the lab's first
    robot was an **HSR-C** (``hsrc1s``, ``ROBOT_VERSION=HSRC-PHASE1``; an HSR-B since 2026-11-09). Two arm joints have
    different limits on the two robots, and on both of them the HSR-C window is
    strictly INSIDE the HSR-B one -- so the HSR-B contract is never conservative
    about HSR-C, it is wrong in the one direction that reaches the hardware. The
    fix is not to overwrite the HSR-B numbers: published HSR-B results were
    measured against them, and a silently-redefined contract is how a frozen
    result stops meaning what it says. Both robots are declared, side by side,
    and an adapter names the one it is talking to.
    """

    model: str = "hsrb4s"
    """Which HSR this spec describes: ``hsrb4s`` (simulated) or ``hsrc1s`` (the lab robot)."""

    arm_joints: tuple[str, ...] = (
        "arm_lift_joint", "arm_flex_joint", "arm_roll_joint",
        "wrist_flex_joint", "wrist_roll_joint",
    )
    head_joints: tuple[str, ...] = ("head_pan_joint", "head_tilt_joint")
    torso_joint: str = "torso_lift_joint"
    gripper_joint: str = "hand_motor_joint"

    # (lower, upper) in rad, or m for prismatic joints.
    # DEFAULTS ARE HSR-B, read from third_party/hsr_description/robots/hsrb4s.urdf.
    # The HSR-C values live in HSR_C_SPEC below; do not edit these in place.
    arm_limits: tuple[tuple[float, float], ...] = (
        (0.0, 0.69), (-2.62, 0.0), (-2.09, 3.84), (-1.92, 1.22), (-1.92, 3.67),
    )
    head_limits: tuple[tuple[float, float], ...] = ((-3.84, 1.75), (-1.57, 0.52))
    torso_limits: tuple[float, float] = (0.0, 0.345)
    gripper_limits: tuple[float, float] = (-0.798, 1.24)

    # torso_lift_joint = TORSO_LIFT_RATIO * arm_lift_joint on hardware.
    torso_lift_ratio: float = 0.5

    # Base velocity envelope, m/s and rad/s. HSR-B: UNCITED since commit acd5e5e.
    # internal note hsr_base_audit could corroborate 0.8 only as 0.040 m * 20.8 rad/s = 0.832,
    # and found nothing at all behind 1.5 rad/s. Kept because HSR-B results were trained
    # and evaluated against it; measured HSR-C numbers are in HSR_C_SPEC.
    base_velocity_limits: tuple[float, float, float] = (0.8, 0.8, 1.5)

    control_hz: float = 60.0
    """Policy rate. Matches sim: decimation 2 at a 120 Hz physics step."""

    quaternion_order: str = "xyzw"
    """Isaac Lab 3.0 convention. Isaac Lab 2.x and the predecessor project are WXYZ."""

    def clip_arm(self, q: np.ndarray) -> np.ndarray:
        lo = np.array([a for a, _ in self.arm_limits])
        hi = np.array([b for _, b in self.arm_limits])
        return np.clip(q, lo, hi)

    def clip_head(self, q: np.ndarray) -> np.ndarray:
        lo = np.array([a for a, _ in self.head_limits])
        hi = np.array([b for _, b in self.head_limits])
        return np.clip(q, lo, hi)


HSR_B_SPEC = HSRRobotSpec()
"""The simulated robot (``hsrb4s``). Every HSRLab asset, and every published HSR-B number."""


HSR_C_SPEC = HSRRobotSpec(
    model="hsrc1s",
    # VERIFIED FROM LAB SYSTEM (2026-10-09): third_party/hsrc1s_robot_description.urdf,
    # the fully expanded URDF the running robot's robot_state_publisher actually published
    # (the lab hardware record 11.3). Only two of the five arm joints differ from HSR-B:
    #   arm_roll_joint    (-2.09, 3.84) -> (-1.92, 3.67)   BOTH ends pulled in by 0.17 rad
    #                                                      (9.74 deg); span 5.93 -> 5.59 rad,
    #                                                      midpoint unchanged at +0.875 rad
    #   wrist_flex_joint  (-1.92, 1.22) -> (-1.75, 1.22)   lower end pulled in by 0.17 rad;
    #                                                      span 3.14 -> 2.97 rad
    # arm_lift, arm_flex and wrist_roll are byte-identical between the two URDFs, as are the
    # head, torso and gripper limits -- re-read, not assumed, and asserted in
    # tests/test_sim2real_interface.py against the URDF rather than against a second copy
    # of these literals.
    #
    # arm_roll is the dangerous one and the reason this spec exists. Its MIDPOINT is identical
    # on the two robots, so nothing about the joint's centre or its symmetry looks wrong; what
    # moved is 9.74 deg at EACH end of travel, which is exactly where a reaching policy
    # saturates. The HSR-B contract would command the real robot 0.17 rad past BOTH of its
    # limits and would clip nothing, because 3.84 > 3.67 is still "inside the limits" as far as
    # the declared contract knows.
    #
    # NOTE, against an internal data folder (staged) plan Phase 3 and the lab hardware record 2's table, which read
    # this as "rotated 9.74 deg, span identical": the span is NOT identical, 5.93 vs 5.59 rad.
    # The window is narrowed symmetrically, not rotated. The consequence is more one-sided than
    # the rotation reading suggested -- HSR-C's travel is a strict subset of HSR-B's on every
    # arm joint, so there is no 0.17 rad of extra HSR-C travel a policy fails to explore, and a
    # command admissible on HSR-C is always admissible on HSR-B.
    arm_limits=(
        (0.0, 0.69), (-2.62, 0.0), (-1.92, 3.67), (-1.75, 1.22), (-1.92, 3.67),
    ),
    # VERIFIED FROM LAB SYSTEM: the robot's own controller configuration, read on 2026-10-09
    # (hsrb_bringup/config/controllers_hsrc.yaml, recorded in the lab hardware record 3; the
    # file itself stayed on the robot, so that section is the citable record).
    #   vx, vy: wheel_velocity_limit 20.8 rad/s * r 0.0445 m = 0.9256 m/s. Both numbers are
    #           HSR-C's: the COMMON controllers.yaml says 8.5 rad/s and the HSR-C override
    #           wins (ROS 2, last parameter file in the list), and r = 0.0445 is HSR-C's
    #           drive wheel against HSR-B's 0.040. Taking either wrong number lands at
    #           0.378 or 0.832 m/s instead.
    #   yaw:    yaw_velocity_limit 1.8 rad/s, declared by the controller. This CLOSES the
    #           N8 provenance gap: HSR-B's 1.5 was INFERRED and matched neither the
    #           counter-rotation geometry (6.26) nor the turntable ceiling (2.5), because the
    #           real limit is a controller parameter, not a geometric one.
    # MEASURED 2026-10-16 (the lab hardware record 12.9), superseding this comment's earlier
    # "nothing above 0.5 m/s was ever commanded":
    #   the base reaches **at least 0.827 m/s**, confirmed by drive-wheel velocity x r = 0.0445
    #   and corroborated geometrically by a LiDAR displacement of 1.064 m against a predicted
    #   1.062 -- 2 mm apart. At a 0.8 m/s command it returned 0.827, a ratio of 1.034, i.e. it
    #   OVER-delivers and nothing saturated. So 0.827 is a floor on the capability, not a
    #   ceiling, and the declared 0.9256 here remains CONSISTENT with the hardware rather than
    #   tested against it: 0.827 is 89 % of it.
    #
    # A CAVEAT THAT CHANGES WHAT ANY SUCH CEILING MEANS (N29). `omni_base_controller` does not
    # own the wheels: it writes into `motion_command_limitter_controller`'s reference interfaces,
    # which hold the real hardware interfaces. So every base velocity command passes through a
    # LIMITER, and any ceiling measured at the base is the limiter's -- configuration that might
    # be raised -- not the motors'. An envelope derived from `wheel_velocity_limit` is therefore
    # a statement about the controller stack, which is the right thing for a contract to declare,
    # but it is not a statement about what the hardware can physically do.
    #
    # The yaw limit of 1.8 rad/s is still only DECLARED; nothing has commanded a yaw rate near it.
    base_velocity_limits=(0.9256, 0.9256, 1.8),
)
"""The lab's robot (``hsrc1s``). The spec a hardware adapter must use.

Not yet the default anywhere, deliberately: ``HSR_SPEC`` must keep meaning what it meant
when the HSR-B results were produced. A real-robot adapter names this spec explicitly, and
:meth:`HSRAction.clipped` is the one place that becomes a physically admissible command.
"""


HSR_SPEC = HSR_B_SPEC
"""Backward-compatible alias, and an alias only: it still resolves to the HSR-B spec.

Re-pointing it at HSR-C would silently change the robot under every existing reader, which is
the failure this module exists to prevent. Verified when the two specs were split (2026-10-09):
nothing anywhere imports it. ``sim2real/__init__.py`` re-exports it, the sibling bridge modules
keep deliberately PINNED copies of the limit tables rather than importing them -- so that
correcting this file cannot move a frozen checkpoint's decode map -- and every remaining hit is
prose in ``docs/``.
"""


_SPECS_BY_MODEL = {HSR_B_SPEC.model: HSR_B_SPEC, HSR_C_SPEC.model: HSR_C_SPEC}


def spec_for_model(model: str) -> HSRRobotSpec:
    """The spec for a robot model name, raising rather than defaulting.

    A bridge reads its robot model from the environment (``ROBOT_VERSION``) or from a config;
    the one thing it must not do on an unrecognised name is fall back to a spec with another
    robot's limits in it.
    """
    try:
        return _SPECS_BY_MODEL[model]
    except KeyError:
        raise ValueError(
            f"no HSR spec for model {model!r}; known models: {sorted(_SPECS_BY_MODEL)}"
        ) from None


# ---------------------------------------------------------------------------
# Observation
# ---------------------------------------------------------------------------


@dataclass
class HSRObservation:
    """One timestep of HSR state, in SI units.

    Only fields a real HSR can actually produce. Simulator ground truth belongs
    in the environment's ``privileged`` observation group, not here -- if it
    appears in this dataclass, some adapter will eventually be asked to supply
    it on hardware.
    """

    arm_position: np.ndarray            # (5,) rad / m, HSR_SPEC.arm_joints order
    arm_velocity: np.ndarray            # (5,) rad/s, m/s
    torso_position: float               # m
    head_position: np.ndarray           # (2,) rad
    gripper_position: float             # rad, hand_motor_joint
    base_pose: np.ndarray               # (3,) x [m], y [m], yaw [rad], odom frame
    base_velocity: np.ndarray           # (3,) vx, vy [m/s], omega [rad/s], BASE frame

    rgb_head: np.ndarray | None = None      # (H, W, 3) uint8
    depth_head: np.ndarray | None = None    # (H, W) float32, metres
    wrist_wrench: np.ndarray | None = None  # (6,) N, N*m -- not yet produced in sim

    timestamp: float = 0.0              # seconds since episode start

    def validate(self) -> None:
        """Fail loudly on a shape or unit mistake rather than at the robot."""
        assert self.arm_position.shape == (5,), self.arm_position.shape
        assert self.arm_velocity.shape == (5,), self.arm_velocity.shape
        assert self.head_position.shape == (2,), self.head_position.shape
        assert self.base_pose.shape == (3,), self.base_pose.shape
        assert self.base_velocity.shape == (3,), self.base_velocity.shape
        if self.depth_head is not None:
            assert self.depth_head.ndim == 2, "depth must be (H, W) metres, not an image"


# ---------------------------------------------------------------------------
# Action
# ---------------------------------------------------------------------------


@dataclass
class HSRAction:
    """One HSR command, in SI units.

    ``torso_command`` is intentionally absent as an independent field. On
    hardware the torso is mechanically slaved to the arm lift at 0.5x; exposing
    it separately would invite a policy to command a configuration the robot
    physically cannot adopt. Use :meth:`torso_target`.
    """

    base_velocity: np.ndarray           # (3,) vx, vy [m/s], omega [rad/s], BASE frame
    arm_position: np.ndarray            # (5,) absolute targets, rad / m
    gripper_command: float              # rad, hand_motor_joint; higher = more open
    head_command: np.ndarray | None = None   # (2,) rad; None leaves the head as is

    spec: HSRRobotSpec = field(default=HSR_SPEC, repr=False)
    """Which robot's limits :meth:`clipped` enforces. Defaults to HSR-B, the simulated robot.

    A hardware adapter MUST pass ``HSR_C_SPEC``: on the default the two differing arm joints
    would be clipped to HSR-B's window, which extends 9.74 deg beyond the real robot's travel at
    both ends of ``arm_roll_joint`` and at the lower end of ``wrist_flex_joint``. The field
    is also what a simulated rollout checks itself against, and those rollouts are HSR-B.
    """

    def torso_target(self) -> float:
        """The torso lift implied by this action's arm lift (hardware mimic)."""
        return self.spec.torso_lift_ratio * float(self.arm_position[0])

    def clipped(self) -> "HSRAction":
        """A copy with every field clamped into the robot's real limits.

        Call this in every adapter before sending anything anywhere. It is the
        one place a policy's unbounded output becomes a physically admissible
        command.
        """
        vmax = np.array(self.spec.base_velocity_limits)
        return HSRAction(
            base_velocity=np.clip(self.base_velocity, -vmax, vmax),
            arm_position=self.spec.clip_arm(self.arm_position),
            gripper_command=float(np.clip(self.gripper_command, *self.spec.gripper_limits)),
            head_command=(None if self.head_command is None
                          else self.spec.clip_head(self.head_command)),
            spec=self.spec,
        )

    def validate(self) -> None:
        assert self.base_velocity.shape == (3,), self.base_velocity.shape
        assert self.arm_position.shape == (5,), self.arm_position.shape
        if self.head_command is not None:
            assert self.head_command.shape == (2,), self.head_command.shape
