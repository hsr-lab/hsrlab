# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Configs for the base action tiers. See :mod:`hsrlab.mdp.base_actions`."""

from __future__ import annotations

from dataclasses import MISSING
from typing import TYPE_CHECKING

from isaaclab.managers import ActionTermCfg
from isaaclab.utils.configclass import configclass

from .actions_cfg import HSRBaseVelocityActionCfg

if TYPE_CHECKING:
    from hsrlab.robots.base_kinematics import BaseGeometry, BaseLimits

    from .base_actions import AbstractPlanarBaseV1, ConstrainedPlanarBaseV2


@configclass
class AbstractPlanarBaseV1Cfg(ActionTermCfg):
    """V1's plant, wrapped. See :class:`~hsrlab.mdp.base_actions.AbstractPlanarBaseV1`.

    V1's own task configs use :class:`~hsrlab.mdp.actions_cfg.HSRBaseVelocityActionCfg` directly and
    must continue to -- ``tests/test_v1_frozen.py`` asserts it. This config is for tasks that select a
    tier rather than hard-coding one.
    """

    class_type: type["AbstractPlanarBaseV1"] | str = "hsrlab.mdp.base_actions:AbstractPlanarBaseV1"

    asset_name: str = MISSING
    """Unused by the wrapper; the inner term names its own asset. Required by ``ActionTermCfg``."""

    planar: HSRBaseVelocityActionCfg = MISSING
    """The unmodified V1 term this delegates to."""

    max_lin_vel: float = 0.3
    max_ang_vel: float = 0.6
    """Reporting scale for :attr:`commanded_twist`. The inner term applies its own, so these should
    match ``planar``'s to keep the reported command and the applied one in the same units."""


@configclass
class ConstrainedPlanarBaseV2Cfg(ActionTermCfg):
    """The real mechanism's constraints on V1's planar plant.

    See :class:`~hsrlab.mdp.base_actions.ConstrainedPlanarBaseV2` for the per-step sequence.
    """

    class_type: type["ConstrainedPlanarBaseV2"] | str = (
        "hsrlab.mdp.base_actions:ConstrainedPlanarBaseV2"
    )

    asset_name: str = MISSING
    planar: HSRBaseVelocityActionCfg = MISSING
    """The V1 term the feasible twist is handed to, so the plant-facing path is V1's."""

    max_lin_vel: float = 0.3
    max_ang_vel: float = 0.6
    """Policy command scale. Kept at V1's values by default so a V1 checkpoint can be evaluated under
    this tier without its action distribution meaning something different."""

    geometry: "BaseGeometry | None" = None
    limits: "BaseLimits | None" = None
    """Mechanism geometry and actuator limits; ``None`` uses the HSR defaults, every value of which is
    VERIFIED from the official URDF (``configs/robot/hsr_realistic_base.yaml``)."""

    turntable_lag: float = 0.0
    """First-order time constant for the turntable servo [s]. **INFERRED** -- Toyota's controller
    response is not knowable from any local file (``docs/hsr_base_audit.md`` §7). ``0.0`` is a perfect
    tracker, which is the optimistic end and the honest default for a value nobody has measured: it
    makes the tier a lower bound on the mapping's cost rather than a guess at it."""

    max_lin_accel: float | None = None
    max_ang_accel: float | None = None
    """Command acceleration limits [m/s^2, rad/s^2]. **UNKNOWN** -- these are controller properties,
    not mechanism ones: the mechanism's traction ceiling (~5 m/s^2) and torque ceiling (~16 m/s^2) are
    both far above any plausible controller limit. ``None`` disables rate limiting rather than
    inventing a number. Measure on the physical robot (``docs/hsr_base_audit.md`` §8, item 1)."""
