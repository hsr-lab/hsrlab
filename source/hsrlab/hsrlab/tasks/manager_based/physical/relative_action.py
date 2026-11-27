# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Bounded relative arm joint targets for HSR-PickPlace-Physical-Relative-v1 (DEV02-RELACT).

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Pre-registration:
the internal DEV02-RELACT plan. Per arm joint i, per control step::

    q_cmd_i[t] = clip( q_cmd_i[t-1] + clip(a_i, -1, 1) * delta_i ,
                       min(lo_i + m_i, q_cmd_i[t-1]) ,  max(hi_i - m_i, q_cmd_i[t-1]) )     (Amendment 1, A1.1)
    delta_i    = v_max_i * step_dt            (v_max from hsrlab.profiles.physical_v1.ARM_VELOCITY_LIMITS)
    m_i        = 0.01 * (hi_i - lo_i)         (soft joint limits of the live articulation)
    q_cmd_i    = q_i (measured) at every env reset

The reference is the previous COMMAND (integrated), not the measured q: a = 0 holds the command. No EMA,
no lead bound, no action delay. Amendment 1 (A1.1): the clip is relative to the previous command, so a command
that starts inside the margin (arm_lift resets at q = 0 = its soft lower limit) never jumps to lo + m; it can only
move inward, through actions. Per-step change <= delta always; once inside [lo + m, hi - m] it never leaves.

Import discipline: the pure function and the cfg import no Isaac Lab action module (the cfg resolves before
the app starts, like ``hsrlab.mdp.actions_cfg``). The ActionTerm class is built on first attribute access
(module ``__getattr__``), i.e. when the action manager resolves ``class_type`` after the app has started.
"""

from __future__ import annotations

from dataclasses import MISSING

import torch

from isaaclab.managers import ActionTermCfg
from isaaclab.utils.configclass import configclass

from hsrlab.profiles.physical_v1 import ARM_VELOCITY_LIMITS

LABEL = "EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE"

#: Margin as a fraction of each joint's soft-limit range (plan: 1 %, fixed, never tuned).
MARGIN_FRACTION = 0.01


# ---------------------------------------------------------------------------------------------- pure logic
def relative_update(q_prev: torch.Tensor, a: torch.Tensor, delta: torch.Tensor,
                    lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """``clip(q_prev + clip(a, -1, 1) * delta, min(lo, q_prev), max(hi, q_prev))`` (Amendment 1, A1.1).

    ``lo``/``hi`` are the COMMANDABLE bounds (soft -+ m). Relative to ``q_prev``: a command inside the margin is
    never pulled to the bound, so the per-step change is <= delta always."""
    q = q_prev + a.clamp(-1.0, 1.0) * delta
    lo_t = torch.minimum(lo, q_prev)
    hi_t = torch.maximum(hi, q_prev)
    return torch.maximum(torch.minimum(q, hi_t), lo_t)


def delta_table(joint_names, velocity_limits: dict[str, float], step_dt: float) -> list[float]:
    """Per-joint Δ = v_max * step_dt, in ``joint_names`` order. Raises if a joint has no entry (no default)."""
    missing = [j for j in joint_names if j not in velocity_limits]
    if missing:
        raise ValueError(f"BoundedRelativeJointPositionAction: no velocity limit for {missing}; there is no "
                         "default step (plan DEV02-RELACT)")
    out = [float(velocity_limits[j]) * float(step_dt) for j in joint_names]
    bad = [j for j, d in zip(joint_names, out) if not d > 0.0]
    if bad:
        raise ValueError(f"BoundedRelativeJointPositionAction: non-positive step for {bad}")
    return out


def commandable_bounds(soft_lo: torch.Tensor, soft_hi: torch.Tensor,
                       margin_fraction: float = MARGIN_FRACTION) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """(lo + m, hi - m, m) with m = margin_fraction * (hi - lo)."""
    m = margin_fraction * (soft_hi - soft_lo)
    return soft_lo + m, soft_hi - m, m


class RelativeCommand:
    """The term's state without Isaac: q_cmd, Δ and the commandable bounds (unit-tested directly)."""

    def __init__(self, q0: torch.Tensor, delta: torch.Tensor, soft_lo: torch.Tensor, soft_hi: torch.Tensor,
                 margin_fraction: float = MARGIN_FRACTION):
        self.delta = delta
        self.cmd_lo, self.cmd_hi, self.margin = commandable_bounds(soft_lo, soft_hi, margin_fraction)
        self.q_cmd = torch.zeros_like(q0)
        self.reset(q0)

    def step(self, a: torch.Tensor) -> torch.Tensor:
        self.q_cmd[:] = relative_update(self.q_cmd, a, self.delta, self.cmd_lo, self.cmd_hi)
        return self.q_cmd

    def reset(self, q_meas: torch.Tensor, env_ids=None) -> None:
        """q_cmd = measured q (no jump at reset). Not clipped: at reset the command IS the measured pose."""
        if env_ids is None:
            self.q_cmd[:] = q_meas
        else:
            self.q_cmd[env_ids] = q_meas


# ---------------------------------------------------------------------------------------------- cfg
@configclass
class BoundedRelativeJointPositionActionCfg(ActionTermCfg):
    """Bounded relative (integrated) joint position targets. See the module docstring for the equation.

    EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE."""

    class_type: type | str = (
        "hsrlab.tasks.manager_based.physical.relative_action:BoundedRelativeJointPositionAction")
    asset_name: str = MISSING
    joint_names: list[str] = MISSING
    velocity_limits: dict[str, float] = dict(ARM_VELOCITY_LIMITS)
    """v_max per joint (rad/s or m/s): the Physical-v1 table (also the PhysX ``velocity_limit_sim``)."""
    margin_fraction: float = MARGIN_FRACTION
    """m_i = margin_fraction x soft-limit range of joint i (plan: 0.01)."""


# ---------------------------------------------------------------------------------------------- term
def _term_class():
    from isaaclab.managers.action_manager import ActionTerm

    class BoundedRelativeJointPositionAction(ActionTerm):
        """[-1, 1] per arm joint -> q_cmd += a * Δ, clipped to [min(lo + m, q_cmd), max(hi - m, q_cmd)] (A1.1).

        Exposed for controllers and recorders: ``q_cmd`` (num_envs, n), ``delta`` (n,), ``cmd_lo`` / ``cmd_hi``
        (num_envs, n), ``margin`` (num_envs, n), ``joint_names``."""

        cfg: BoundedRelativeJointPositionActionCfg
        is_bounded_relative = True

        def __init__(self, cfg: BoundedRelativeJointPositionActionCfg, env):
            super().__init__(cfg, env)
            self._asset = env.scene[cfg.asset_name]
            self._joint_ids, names = self._asset.find_joints(cfg.joint_names, preserve_order=True)
            self.joint_names = list(names)
            n = len(self._joint_ids)
            delta = torch.tensor(delta_table(names, cfg.velocity_limits, env.step_dt), device=self.device)
            lim = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
            q0 = self._asset.data.joint_pos.torch[:, self._joint_ids].clone()
            self._state = RelativeCommand(q0, delta, lim[..., 0].clone(), lim[..., 1].clone(), cfg.margin_fraction)
            self._raw = torch.zeros(self.num_envs, n, device=self.device)

        # exposed state
        @property
        def q_cmd(self) -> torch.Tensor:
            return self._state.q_cmd

        @property
        def delta(self) -> torch.Tensor:
            return self._state.delta

        @property
        def cmd_lo(self) -> torch.Tensor:
            return self._state.cmd_lo

        @property
        def cmd_hi(self) -> torch.Tensor:
            return self._state.cmd_hi

        @property
        def margin(self) -> torch.Tensor:
            return self._state.margin

        # ActionTerm interface
        @property
        def action_dim(self) -> int:
            return len(self._joint_ids)

        @property
        def raw_actions(self) -> torch.Tensor:
            return self._raw

        @property
        def processed_actions(self) -> torch.Tensor:
            return self._state.q_cmd

        def process_actions(self, actions: torch.Tensor):
            # Once per env step (apply_actions runs every physics substep): Δ is a per-control-step bound.
            self._raw[:] = actions
            self._state.step(actions)

        def apply_actions(self):
            self._asset.set_joint_position_target_index(target=self._state.q_cmd, joint_ids=self._joint_ids)

        def reset(self, env_ids=None):
            if env_ids is None:
                env_ids = slice(None)
            self._raw[env_ids] = 0.0
            self._state.reset(self._asset.data.joint_pos.torch[env_ids][:, self._joint_ids], env_ids)

    return BoundedRelativeJointPositionAction


_CLS = None


def __getattr__(name):
    global _CLS
    if name == "BoundedRelativeJointPositionAction":
        if _CLS is None:
            _CLS = _term_class()
        return _CLS
    raise AttributeError(name)
