# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Base action terms: one policy interface, two plants.

The policy always emits the same thing -- a body-frame ``(vx, vy, omega)`` in ``[-1, 1]``. What
differs is what that command is allowed to do:

* :class:`AbstractPlanarBaseV1` writes it straight onto three virtual planar joints. This is the
  V1 plant, frozen (``docs/v1_abstract_base.md``). The class exists so the hierarchy is real and so
  a task can select a tier by configuration; it changes nothing about V1's behaviour, because it
  delegates to the unmodified :class:`~hsrlab.mdp.actions.HSRBaseVelocityAction`.
* :class:`ConstrainedPlanarBaseV2` passes it through the REAL mechanism's kinematics
  (``hsrlab.robots.base_kinematics``) before writing the *feasible* twist onto the same planar
  joints. Same plant, different command path.

Keeping the policy interface fixed is the point. A command that survives this layer is one the
physical robot's controller can accept, so a policy trained here does not need a new architecture to
be deployed -- which is what ``hsrlab/sim2real/interface.py`` has promised since it was written.

Why a constrained tier at all, when the wheel-contact model is the eventual benchmark
---------------------------------------------------------------------------------------
It isolates one factor. The wheel model differs from V1 in *two* ways at once: the command mapping
and contact physics (slip, load transfer, tipping, wheel and caster dynamics). This tier changes only
the first, on V1's own asset, so::

    ConstrainedV2 - V1       = the command mapping
    WheelV2 - ConstrainedV2  = contact

It is also the cheapest informative experiment available on the whole V2 programme: because it runs on
V1's asset with V1's observation and action spaces, the FROZEN V1 checkpoints can be evaluated under
it directly, with no training at all.

What it does not model
----------------------
No wheel-ground contact, so no slip, no traction limit, no load transfer and no tipping. The
turntable angle is an internal integrator rather than a measured joint, so it cannot be fought by
contact forces. Those are exactly what the wheel model adds, and the difference between the tiers is
the measurement of what they are worth.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.managers.action_manager import ActionTerm

from hsrlab.robots import base_kinematics as bk

if TYPE_CHECKING:
    from .base_actions_cfg import AbstractPlanarBaseV1Cfg, ConstrainedPlanarBaseV2Cfg


class HSRBaseInterface(ActionTerm):
    """Common base-command scaling, clipping and reporting for every base tier.

    Holds only what every tier shares: the ``[-1, 1]`` -> SI scaling, the raw action buffer, and an
    accessor for the commanded twist. Subclasses decide what reaches the robot.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self._raw = torch.zeros(self.num_envs, 3, device=self.device)
        self._commanded = torch.zeros(self.num_envs, 3, device=self.device)
        self._scale = torch.tensor(
            [cfg.max_lin_vel, cfg.max_lin_vel, cfg.max_ang_vel], device=self.device
        )

    @property
    def action_dim(self) -> int:
        return 3

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._commanded

    @property
    def commanded_twist(self) -> torch.Tensor:
        """The policy's request in SI units, before any feasibility limiting. Shape ``(N, 3)``."""
        return self._commanded

    def process_actions(self, actions: torch.Tensor):
        self._raw[:] = actions
        self._commanded[:] = actions.clamp(-1.0, 1.0) * self._scale


class AbstractPlanarBaseV1(HSRBaseInterface):
    """V1: the commanded twist is written directly to the virtual planar joints.

    Delegates to :class:`~hsrlab.mdp.actions.HSRBaseVelocityAction` rather than reimplementing it.
    That term's arithmetic -- including the ``hold_position`` pose integration and its anti-windup
    clamp -- is part of the plant V1's frozen checkpoints were trained against, so it is wrapped,
    not copied. The wrapping pattern follows ``LatchedOpenBinaryJointPositionAction`` and
    ``DelayedAction`` in :mod:`hsrlab.mdp.actions`.

    V1 task configs do not use this class; they use ``HSRBaseVelocityActionCfg`` directly, and
    ``tests/test_v1_frozen.py`` asserts they still do. This exists for tasks that want to select a
    tier by configuration.
    """

    cfg: AbstractPlanarBaseV1Cfg

    def __init__(self, cfg: AbstractPlanarBaseV1Cfg, env):
        super().__init__(cfg, env)
        inner_cfg = cfg.planar
        inner_cls = inner_cfg.class_type
        if isinstance(inner_cls, str):
            from isaaclab.utils.string import string_to_callable

            inner_cls = string_to_callable(inner_cls)
        self._inner = inner_cls(inner_cfg, env)

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        # The inner term applies its own scaling, so it takes the normalised action unchanged.
        self._inner.process_actions(actions)

    def apply_actions(self):
        self._inner.apply_actions()

    def reset(self, env_ids=None) -> None:
        self._raw[:] = 0.0
        self._commanded[:] = 0.0
        self._inner.reset(env_ids)


class ConstrainedPlanarBaseV2(HSRBaseInterface):
    """V2, constrained tier: the real mechanism's kinematics, on V1's planar plant.

    Per control step:

    1. Scale and clip the policy's command (:class:`HSRBaseInterface`).
    2. Rate-limit the commanded twist, if an acceleration limit is configured. This is an
       INFERRED controller property, not a mechanism one -- the mechanism's traction and torque
       ceilings are both far above any plausible controller limit -- so it is off unless set.
    3. Compute the actuator commands the real mechanism would need, from the INTERNAL turntable
       angle, with :func:`hsrlab.robots.base_kinematics.inverse`.
    4. Scale the whole twist by one scalar if any actuator limit is exceeded, rather than clipping
       actuators independently. Direction is preserved; only magnitude is lost. See
       :func:`~hsrlab.robots.base_kinematics.feasible_scale` for why that matters.
    5. Recover the twist the mechanism would actually produce, with
       :func:`~hsrlab.robots.base_kinematics.forward`.
    6. Advance the internal turntable angle through a first-order servo lag.
    7. Hand that feasible twist to the planar term, so the plant-facing code path is literally V1's.

    The turntable angle is a per-environment buffer, not a physics DOF. That is what makes this tier
    runnable on V1's unmodified asset: the real ``base_roll_joint`` exists there but is passive, and
    this term does not touch it. A task that wants the rendered robot to steer visibly can drive that
    joint from :attr:`turntable_angle`; the arithmetic does not depend on it.
    """

    cfg: ConstrainedPlanarBaseV2Cfg

    def __init__(self, cfg: ConstrainedPlanarBaseV2Cfg, env):
        super().__init__(cfg, env)
        inner_cfg = cfg.planar
        inner_cls = inner_cfg.class_type
        if isinstance(inner_cls, str):
            from isaaclab.utils.string import string_to_callable

            inner_cls = string_to_callable(inner_cls)
        self._inner = inner_cls(inner_cfg, env)

        self._geom = cfg.geometry or bk.HSR_BASE_GEOM
        self._limits = cfg.limits or bk.HSR_BASE_LIMITS
        self._phi = torch.zeros(self.num_envs, device=self.device)
        self._feasible = torch.zeros(self.num_envs, 3, device=self.device)
        self._prev = torch.zeros(self.num_envs, 3, device=self.device)
        # Normalised units for the inner term, which re-applies its own scaling.
        self._inner_scale = torch.tensor(
            [inner_cfg.max_lin_vel, inner_cfg.max_lin_vel, inner_cfg.max_ang_vel],
            device=self.device,
        )

    @property
    def turntable_angle(self) -> torch.Tensor:
        """Internal ``base_roll_joint`` angle [rad], shape ``(N,)``. Integrated, not measured."""
        return self._phi

    @property
    def feasible_twist(self) -> torch.Tensor:
        """The twist the mechanism would actually produce this step. Shape ``(N, 3)``."""
        return self._feasible

    def process_actions(self, actions: torch.Tensor):
        super().process_actions(actions)
        dt = self._env.step_dt
        cmd = self._commanded

        # (2) Acceleration limit, if configured. INFERRED; see the class docstring.
        if self.cfg.max_lin_accel is not None or self.cfg.max_ang_accel is not None:
            lo = torch.empty_like(cmd)
            lim = torch.tensor(
                [
                    self.cfg.max_lin_accel or float("inf"),
                    self.cfg.max_lin_accel or float("inf"),
                    self.cfg.max_ang_accel or float("inf"),
                ],
                device=self.device,
            ) * dt
            lo = torch.clamp(cmd - self._prev, -lim, lim)
            cmd = self._prev + lo
        self._prev[:] = cmd

        # (3)-(4) Feasibility against the real actuator limits, direction preserved.
        scale = bk.feasible_scale(
            cmd[:, 0], cmd[:, 1], cmd[:, 2], self._phi,
            geom=self._geom, limits=self._limits,
        )
        cmd = cmd * scale.unsqueeze(-1)

        tr, tl, phidot = bk.inverse(
            cmd[:, 0], cmd[:, 1], cmd[:, 2], self._phi, geom=self._geom
        )

        # (6) First-order turntable servo lag. tau = 0 is a perfect tracker.
        tau = self.cfg.turntable_lag
        if tau and tau > 0.0:
            alpha = dt / (tau + dt)
            phidot = phidot * alpha

        # (5) What the mechanism actually produces, given the angle it is at now.
        vx, vy, omega = bk.forward(tr, tl, phidot, self._phi, geom=self._geom)
        self._feasible[:, 0], self._feasible[:, 1], self._feasible[:, 2] = vx, vy, omega

        # Advance the turntable AFTER computing this step's twist, so the twist and the angle it was
        # produced at stay consistent. Wrapped to (-pi, pi]: base_roll_joint is continuous on
        # hardware, so the wrap is a bookkeeping choice, not a limit.
        self._phi = torch.atan2(
            torch.sin(self._phi + phidot * dt), torch.cos(self._phi + phidot * dt)
        )

        # (7) Hand the feasible twist to V1's own planar term, in its normalised units.
        self._inner.process_actions(self._feasible / self._inner_scale)

    def apply_actions(self):
        self._inner.apply_actions()

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self._phi[:] = 0.0
            self._prev[:] = 0.0
            self._feasible[:] = 0.0
            self._raw[:] = 0.0
            self._commanded[:] = 0.0
        else:
            self._phi[env_ids] = 0.0
            self._prev[env_ids] = 0.0
            self._feasible[env_ids] = 0.0
            self._raw[env_ids] = 0.0
            self._commanded[env_ids] = 0.0
        self._inner.reset(env_ids)
