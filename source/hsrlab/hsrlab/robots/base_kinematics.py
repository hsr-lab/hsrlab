# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Kinematics of the HSR base: a differential drive carried on a steerable turntable.

The HSR base is NOT an omnidirectional platform with three independent actuators. The official
URDF (``third_party/hsr_description/robots/hsrb4s.urdf``) gives it exactly three actuated degrees
of freedom below the torso -- ``base_roll_joint`` (a continuous z rotation of the whole drive unit)
and the two drive wheels ``base_{r,l}_drive_wheel_joint`` -- and the two wheels share one axle that
is offset from the turntable axis. That offset is the entire story: the base can reach any body
twist instantaneously, but a lateral velocity is only obtainable *through* turntable rotation, so
sideways motion is a transient, not a steady state. A planner or policy that treats
``(vx, vy, omega)`` as three free channels is modelling a robot Toyota did not build.

Everything here is derived from that URDF geometry and from the rolling / no-side-slip constraints.
It is deliberately **not** a reimplementation of Toyota's ``/hsrb/omni_base_controller`` command
allocation, which is closed and not knowable from any file in this repository. What this module
claims is the kinematics the URDF implies; what the real controller does with a twist command on top
of those kinematics (its own limits, filters and slew rates) is outside it.

Frames
------
``B`` is ``base_link``, with origin ``O`` on the turntable axis. ``R`` is ``base_roll_link``:
rotated from ``B`` by ``phi = base_roll_joint`` about z, with the **same origin** (the joint's
``<origin xyz="0 0 0"/>``). The wheel ground contacts lie at ``p_r = (-d, -b)`` and
``p_l = (-d, +b)`` in ``R``.

Derivation
----------
With body twist ``(vx, vy, omega)`` expressed in ``B``, let ``Omega = omega + phidot`` be the drive
unit's absolute yaw rate and ``(u, w) = Rot(-phi) @ (vx, vy)`` be ``O``'s velocity in ``R``
components. The velocity of contact ``i`` is ``(u, w) + Omega x p_i``, so:

* no side slip at either contact (both are the same constraint, since the wheels share an axle):
  ``w = Omega * d``;
* rolling without longitudinal slip: ``r * thetadot_r = u + Omega * b`` and
  ``r * thetadot_l = u - Omega * b``.

Three equations, three actuators, one exactly invertible linear map for each fixed ``phi`` -- see
:func:`inverse` and :func:`forward`, which are exact algebraic inverses of each other.

All functions are pure PyTorch, batched over a leading env dimension, ``float32`` and
device-agnostic. Nothing here imports ``isaaclab``, ``omni`` or ``gymnasium``, so the module is unit
testable in a plain interpreter with no simulator (``tests/test_base_kinematics.py``) -- the same
reason the URDF patcher stays upstream of the USD conversion.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch

__all__ = [
    "HSR_BASE_GEOM",
    "HSR_BASE_LIMITS",
    "BaseGeometry",
    "BaseLimits",
    "feasible_scale",
    "forward",
    "inverse",
]


@dataclass(frozen=True)
class BaseGeometry:
    """Metric geometry of the HSR drive unit. Defaults are VERIFIED from the official URDF."""

    #: Drive wheel radius [m]. VERIFIED: ``<cylinder radius="0.04">`` of ``base_r_drive_wheel_link``
    #: and ``base_l_drive_wheel_link`` in ``hsrb4s.urdf``.
    wheel_radius: float = 0.040
    #: Half tread [m], i.e. the wheel y offset. VERIFIED: ``base_{r,l}_drive_wheel_joint`` origins
    #: at ``xyz="-0.11 -0.133 0.04"`` / ``"-0.11 0.133 0.04"``; full tread is 0.266 m.
    half_tread: float = 0.133
    #: Turntable axis -> wheel axle offset [m], the magnitude of the wheel x offset. VERIFIED: the
    #: ``-0.11`` in the same two joint origins, measured in ``base_roll_link`` whose own origin
    #: coincides with ``base_link``'s (``base_roll_joint`` has ``xyz="0 0 0"``).
    axle_offset: float = 0.110

    def __post_init__(self) -> None:
        # ``axle_offset == 0`` would make the platform holonomic and :func:`inverse` singular; it is
        # also not this robot. Guard rather than silently emit infinities.
        for field, value in (
            ("wheel_radius", self.wheel_radius),
            ("half_tread", self.half_tread),
            ("axle_offset", self.axle_offset),
        ):
            if not value > 0.0:
                raise ValueError(f"BaseGeometry.{field} must be > 0 (got {value})")


@dataclass(frozen=True)
class BaseLimits:
    """Actuator limits, plus an optional body twist envelope.

    The two actuator limits are VERIFIED from the URDF and are hardware; the twist envelope is a
    policy/task choice (e.g. the ``max_lin_vel`` / ``max_ang_vel`` of an action term) and defaults
    to unbounded so that the hardware limits alone decide.
    """

    #: Wheel joint velocity limit [rad/s]. VERIFIED: ``<limit velocity="20.8">`` on
    #: ``base_{r,l}_drive_wheel_joint``. With ``wheel_radius = 0.04`` this caps straight-line speed
    #: at ``r * 20.8 = 0.832`` m/s.
    wheel_vel: float = 20.8
    #: Turntable velocity limit [rad/s]. VERIFIED: ``<limit velocity="2.5">`` on
    #: ``base_roll_joint``. This is the limit a lateral command binds first: ``phidot = vy / d``
    #: from rest, so it saturates at ``vy = 2.5 * 0.110 = 0.275`` m/s.
    turntable_vel: float = 2.5
    #: Optional cap on ``|(vx, vy)|`` [m/s]. ``None`` disables it.
    max_lin_vel: float | None = None
    #: Optional cap on ``|omega|`` [rad/s]. ``None`` disables it.
    max_ang_vel: float | None = None

    def __post_init__(self) -> None:
        for field, value in (
            ("wheel_vel", self.wheel_vel),
            ("turntable_vel", self.turntable_vel),
            ("max_lin_vel", self.max_lin_vel),
            ("max_ang_vel", self.max_ang_vel),
        ):
            if value is not None and not value > 0.0:
                raise ValueError(f"BaseLimits.{field} must be > 0 or None (got {value})")


#: The real HSR-B: URDF geometry and URDF joint velocity limits, no task envelope.
HSR_BASE_GEOM = BaseGeometry()
HSR_BASE_LIMITS = BaseLimits()


def _as_batch(*values: torch.Tensor | float) -> tuple[torch.Tensor, ...]:
    """Broadcast the arguments to a common shape as ``float32`` on the first tensor's device.

    Python scalars are accepted for convenience (a constant command over a batch), but at least one
    argument must be a tensor: the device has to come from the caller, never from a global default.
    """
    ref = next((v for v in values if isinstance(v, torch.Tensor)), None)
    if ref is None:
        raise TypeError("at least one argument must be a torch.Tensor (the device comes from it)")
    return torch.broadcast_tensors(
        *(torch.as_tensor(v, dtype=torch.float32, device=ref.device) for v in values)
    )


def inverse(
    vx: torch.Tensor | float,
    vy: torch.Tensor | float,
    omega: torch.Tensor | float,
    phi: torch.Tensor | float,
    *,
    geom: BaseGeometry = HSR_BASE_GEOM,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Body twist in ``base_link`` plus the measured turntable angle -> actuator velocities.

    ``phi`` is a *measurement*, not a command: the map depends on where the drive unit currently
    points, so this must be re-evaluated every control step against the current
    ``base_roll_joint`` position. Feeding it a stale or commanded ``phi`` rotates the achieved twist
    by the error.

    The solution is exact and unique -- no least squares, no pseudo-inverse. It may of course be
    unreachable; :func:`feasible_scale` is how that is handled.

    Args:
        vx: Forward velocity of ``O`` in ``base_link`` [m/s].
        vy: Lateral velocity of ``O`` in ``base_link`` [m/s]. Available IMMEDIATELY and in full --
            the turntable yaws (``phidot ~ vy / d`` near ``phi = 0``) while the chassis does not, so
            the body translates sideways on the first step with ``omega`` exactly zero. The cost is
            not a delay but a CEILING: sustaining it needs ``phidot = vy*cos(phi)/d <= 2.5``, so a
            forward-facing drive unit caps lateral speed at ``2.5 * d = 0.275`` m/s, rising to the
            wheel limit ``r * 20.8 = 0.832`` m/s once the unit already points sideways.
        omega: Yaw rate of ``base_link`` [rad/s].
        phi: Measured ``base_roll_joint`` position [rad].
        geom: Drive unit geometry.

    Returns:
        ``(thetadot_r, thetadot_l, phidot)``: right and left wheel joint velocities [rad/s] and
        ``base_roll_joint`` velocity [rad/s], each broadcast to the common input shape.
    """
    vx, vy, omega, phi = _as_batch(vx, vy, omega, phi)
    c, s = torch.cos(phi), torch.sin(phi)
    u = vx * c + vy * s  # O's velocity along the drive unit's forward axis
    # w = -vx*s + vy*c is O's lateral velocity in R, and the no-side-slip constraint w = Omega*d
    # turns it directly into the drive unit's absolute yaw rate. d > 0 is enforced by BaseGeometry.
    Omega = (-vx * s + vy * c) / geom.axle_offset
    phidot = Omega - omega  # the turntable moves only by the difference: Omega = omega + phidot
    thetadot_r = (u + Omega * geom.half_tread) / geom.wheel_radius
    thetadot_l = (u - Omega * geom.half_tread) / geom.wheel_radius
    return thetadot_r, thetadot_l, phidot


def forward(
    thetadot_r: torch.Tensor | float,
    thetadot_l: torch.Tensor | float,
    phidot: torch.Tensor | float,
    phi: torch.Tensor | float,
    *,
    geom: BaseGeometry = HSR_BASE_GEOM,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Actuator velocities plus the turntable angle -> achieved body twist in ``base_link``.

    The exact algebraic inverse of :func:`inverse` (round-tripped to float32 tolerance in the
    tests). Use it to report what the base *did*, and to check that a saturated command still
    points where it was aimed -- the property :func:`feasible_scale` exists to preserve.

    Note that ``vy`` is not a free output: the constraint ``w = Omega * d`` means the lateral
    component is fixed by the wheel-speed difference, so any (thetadot_r, thetadot_l, phidot) maps
    to a twist on a 3-DoF manifold that happens to be all of R^3 for fixed ``phi`` -- the
    restriction lives in the *time evolution* of ``phi``, not in the instantaneous map.

    Args:
        thetadot_r: Right wheel joint velocity [rad/s].
        thetadot_l: Left wheel joint velocity [rad/s].
        phidot: ``base_roll_joint`` velocity [rad/s].
        phi: Measured ``base_roll_joint`` position [rad].
        geom: Drive unit geometry.

    Returns:
        ``(vx, vy, omega)`` in ``base_link``, broadcast to the common input shape.
    """
    thetadot_r, thetadot_l, phidot, phi = _as_batch(thetadot_r, thetadot_l, phidot, phi)
    u = geom.wheel_radius * (thetadot_r + thetadot_l) / 2.0
    Omega = geom.wheel_radius * (thetadot_r - thetadot_l) / (2.0 * geom.half_tread)
    w = Omega * geom.axle_offset
    omega = Omega - phidot
    c, s = torch.cos(phi), torch.sin(phi)
    vx = u * c - w * s
    vy = u * s + w * c
    return vx, vy, omega


def feasible_scale(
    vx: torch.Tensor | float,
    vy: torch.Tensor | float,
    omega: torch.Tensor | float,
    phi: torch.Tensor | float,
    *,
    geom: BaseGeometry = HSR_BASE_GEOM,
    limits: BaseLimits = HSR_BASE_LIMITS,
) -> torch.Tensor:
    """Largest ``scale`` in ``(0, 1]`` such that ``scale * (vx, vy, omega)`` is within all limits.

    Scale the **whole twist by one scalar**; never clamp the three actuators independently. Repo
    precedent, and the reason this function returns a scalar rather than clipped commands:
    ``source/hsrlab/hsrlab/validation/scripted_pickplace.py`` lines 244-250 records that per-joint
    clamping of an IK step *bent the commanded direction* (the lift joint's bound is 15x tighter
    than the controller's own step) and swept the hand into the cube on 29 of 100 trials, and that
    uniform scaling fixed it. The same failure is worse here: per-actuator clipping of
    ``(thetadot_r, thetadot_l, phidot)`` changes the *direction* of the achieved body motion, so a
    navigation policy asking to go forward-left while over limit would be driven somewhere it never
    commanded -- and it would see a plausible-looking velocity in its observations while doing it.
    Uniform scaling only ever makes the base slower along the commanded direction.

    Closed form, no iteration. For a fixed ``phi`` the map in :func:`inverse` is linear and
    *homogeneous* in the command -- every term is degree 1 in ``(vx, vy, omega)`` with no constant
    offset -- so replacing the command by ``scale *`` it multiplies ``u``, ``Omega``,
    ``thetadot_{r,l}`` and ``phidot`` each by exactly ``scale``. The subtle one is
    ``phidot = Omega - omega``: it stays homogeneous only because ``omega`` scales *too*. Scaling
    just the linear part of the twist (a tempting shortcut) would leave ``omega`` fixed, make
    ``phidot`` affine rather than linear, and destroy both the closed form and the direction
    guarantee. Since every constrained quantity is ``scale`` times its unscaled value, each
    constraint ``|q| <= q_max`` is simply ``scale <= q_max / |q|``, and the feasible scale is the
    minimum over those ratios, capped at 1:

        ``scale = 1 / max(1, max_i |q_i| / q_i_max)``

    Written as a reciprocal of a ``clamp(min=1.0)``-ed ratio -- the same shape as the precedent
    above -- so a zero command yields ratio 0, clamps to 1 and returns exactly 1.0 with no division
    by zero.

    Args:
        vx: Forward velocity command [m/s].
        vy: Lateral velocity command [m/s].
        omega: Yaw rate command [rad/s].
        phi: Measured ``base_roll_joint`` position [rad].
        geom: Drive unit geometry.
        limits: Wheel and turntable velocity limits, plus the optional body twist envelope.

    Returns:
        ``scale`` in ``(0, 1]``, broadcast to the common input shape. ``1.0`` when the command is
        already feasible (and for a zero command).
    """
    vx, vy, omega, phi = _as_batch(vx, vy, omega, phi)
    thetadot_r, thetadot_l, phidot = inverse(vx, vy, omega, phi, geom=geom)
    # Both wheels share one limit, so their binding ratio is the larger magnitude.
    ratio = torch.maximum(thetadot_r.abs(), thetadot_l.abs()) / limits.wheel_vel
    ratio = torch.maximum(ratio, phidot.abs() / limits.turntable_vel)
    if limits.max_lin_vel is not None:
        # The linear speed is homogeneous in the command as well, so it joins the same minimum.
        ratio = torch.maximum(ratio, torch.sqrt(vx * vx + vy * vy) / limits.max_lin_vel)
    if limits.max_ang_vel is not None:
        ratio = torch.maximum(ratio, omega.abs() / limits.max_ang_vel)
    return 1.0 / ratio.clamp(min=1.0)
