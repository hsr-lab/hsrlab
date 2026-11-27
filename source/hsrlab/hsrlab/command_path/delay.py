# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Zero-dimension action term: a per-joint extra servo delay after the emulated JTC (HSR-B calibrated arm_flex).

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Used by the calibrated-arm v2-dev candidate profile (arm_flex
1/120 s, fitted in ``experiments/real_sim/2026-11-11-arm-flex-response/``). Additive: the JTC term
(``hsrlab.command_path.action``) and its emulator are unchanged.

Semantics -- those of the calibration replay (``sim_batch.py``): the servo target applied in the physics substep at
time t is the controller reference at the last 100 Hz tick at or before (t - delay), zero-order hold. The JTC term,
which runs just before this one, writes the reference at the last tick at or before t. With ``delay`` = n physics
substeps, this term therefore writes, for its joints, the value the JTC term wrote n substeps earlier (a ring buffer).
Before the first n substeps after a reset (or :meth:`resync`), the buffer holds the measured joint positions, as the
replay holds the start position before the first tick.

It must sit right after ``arm_command_path`` and before ``torso_coupling`` in ``env_cfg.actions``.
"""

from __future__ import annotations

from dataclasses import MISSING

import torch

from isaaclab.managers import ActionTermCfg
from isaaclab.utils.configclass import configclass

LABEL = "EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE"
#: Name of the term in ``env_cfg.actions``.
TERM_NAME = "arm_servo_delay"


@configclass
class ServoTargetDelayActionCfg(ActionTermCfg):
    """Per-joint extra delay of the position target (zero action dimension). See the module docstring."""

    class_type: type | str = "hsrlab.command_path.delay:ServoTargetDelayAction"
    asset_name: str = "robot"
    joint_names: list[str] = MISSING
    delay_s: float = MISSING
    """Must be a whole number (>= 1) of physics substeps."""


def delay_substeps(delay_s: float, physics_dt: float) -> int:
    n = delay_s / physics_dt
    k = int(round(n))
    if k < 1 or abs(n - k) > 1e-6:
        raise ValueError(f"delay {delay_s} s is not a whole number (>= 1) of physics substeps of {physics_dt} s")
    return k


def _term_class():
    from isaaclab.managers.action_manager import ActionTerm

    def _t(x) -> torch.Tensor:
        return x.torch if hasattr(x, "torch") else x

    class ServoTargetDelayAction(ActionTerm):
        """No action input. Exposed: ``n_substeps``, ``buffer`` (n, num_envs, J)."""

        cfg: ServoTargetDelayActionCfg
        is_servo_target_delay = True

        def __init__(self, cfg: ServoTargetDelayActionCfg, env):
            super().__init__(cfg, env)
            self._asset = env.scene[cfg.asset_name]
            self._joint_ids, names = self._asset.find_joints(cfg.joint_names, preserve_order=True)
            self.joint_names = list(names)
            self.n_substeps = delay_substeps(cfg.delay_s, float(env.physics_dt))
            q0 = _t(self._asset.data.joint_pos)[:, self._joint_ids]
            self.buffer = q0[None].repeat(self.n_substeps, 1, 1).clone()
            self._head = 0
            self._raw = torch.zeros(self.num_envs, 0, device=self.device)

        @property
        def action_dim(self) -> int:
            return 0

        @property
        def raw_actions(self) -> torch.Tensor:
            return self._raw

        @property
        def processed_actions(self) -> torch.Tensor:
            return self._raw

        def process_actions(self, actions: torch.Tensor):
            if actions.shape[-1] != 0:
                raise ValueError(f"ServoTargetDelayAction takes no action input, got {tuple(actions.shape)}")

        def apply_actions(self):
            cur = _t(self._asset.data.joint_pos_target)[:, self._joint_ids].clone()   # the JTC reference, now
            out = self.buffer[self._head].clone()                                       # written n substeps ago
            self.buffer[self._head] = cur
            self._head = (self._head + 1) % self.n_substeps
            self._asset.set_joint_position_target_index(target=out, joint_ids=self._joint_ids)

        def resync(self, env_ids=None):
            """Restart the delay line of ``env_ids`` from the measured state (env reset, benchmark injection)."""
            if env_ids is None:
                env_ids = torch.arange(self.num_envs, device=self.device)
            elif not torch.is_tensor(env_ids):
                env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            q = _t(self._asset.data.joint_pos)[env_ids][:, self._joint_ids]
            self.buffer[:, env_ids] = q[None]

        def reset(self, env_ids=None):
            self.resync(env_ids)

    return ServoTargetDelayAction


_CLS = None


def __getattr__(name):
    global _CLS
    if name == "ServoTargetDelayAction":
        if _CLS is None:
            _CLS = _term_class()
        return _CLS
    raise AttributeError(name)
