# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Zero-dimension action term: the HSR-B arm trajectory controller (JTC 2.52.1) between the policy and the servo.

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Used by the calibrated-arm candidate profile
(``hsrlab.profiles.candidates.hsrb_calibrated_arm_v0_dev``).

Rate crossing (all on one simulation clock, t = substep index x physics_dt, shared by every env):

* **policy, 60 Hz** (``env.step``): the arm action term before this one integrates the policy's command q_cmd and
  writes it as the arm joints' position target. :meth:`process_actions` counts policy steps.
* **sender, ``60 / send_every`` Hz**: on every ``send_every``-th policy step, at the first physics substep of that
  step (time t_k), the term reads the command just written and queues ONE message: a single-point trajectory,
  positions only, ``time_from_start`` = ``time_from_start_s``, arrival t_k + ``latency_s``.
* **controller, 100 Hz**: before each physics substep at time t, every controller tick k / 100 + phase <= t not yet
  run is run (:class:`~hsrlab.command_path.jtc_batched.BatchedJTC`): pickup of the newest arrived message, then
  sampling. Between ticks the reference is held (zero-order hold), as the servo receives it.
* **physics, 120 Hz** (decimation 2): the arm joints' position targets are overwritten with the controller
  reference, velocity targets stay 0 (the HSR-B writes position goals only; no velocity feed-forward). The torso
  coupling term, which runs after this one, therefore couples the torso to the REFERENCE, as on the robot.

With the 60 / 100 / 120 Hz clocks, ticks fall at 0 or 1 per physics substep (a substep is 8.33 ms, a tick 10 ms).

On an env reset the controller restarts from the measured joint positions with no trajectory and an empty queue
(:meth:`reset`; also :meth:`resync` after a benchmark state injection).
"""

from __future__ import annotations

from dataclasses import MISSING

import torch

from isaaclab.managers import ActionTermCfg
from isaaclab.utils.configclass import configclass

LABEL = "EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE"
#: Name of the term in ``env_cfg.actions``.
TERM_NAME = "arm_command_path"


@configclass
class JTCCommandPathActionCfg(ActionTermCfg):
    """Emulated HSR-B arm trajectory controller (zero action dimension). See the module docstring."""

    class_type: type | str = "hsrlab.command_path.action:JTCCommandPathAction"
    asset_name: str = "robot"
    joint_names: list[str] = MISSING
    """The controller's joints (the HSR-B arm_trajectory_controller: arm_lift, arm_flex, arm_roll, wrist_flex,
    wrist_roll)."""
    send_every: int = 3
    """Policy steps per message (3 = 20 Hz at a 60 Hz policy)."""
    time_from_start_s: float = 0.05
    latency_s: float = 0.0005
    controller_rate_hz: float = 100.0
    phase_s: float = 0.0
    """Controller tick phase against the policy clock."""
    semantics: str = ""
    """Name of the deployment semantics (``hsrlab.command_path.semantics``), recorded only."""
    record_ticks: bool = False
    """Keep every tick's reference (diagnostics; memory grows with the run)."""


def _term_class():
    from isaaclab.managers.action_manager import ActionTerm

    from .jtc_batched import BatchedJTC

    def _t(x) -> torch.Tensor:
        return x.torch if hasattr(x, "torch") else x

    class JTCCommandPathAction(ActionTerm):
        """No action input. Exposed: ``ref_q`` / ``ref_v`` (num_envs, J) float32, ``last_goal`` (the last message's
        point), ``jtc`` (the emulator and its counters), ``sim_time``, ``ticks`` (history if ``record_ticks``)."""

        cfg: JTCCommandPathActionCfg
        is_jtc_command_path = True

        def __init__(self, cfg: JTCCommandPathActionCfg, env):
            super().__init__(cfg, env)
            self._asset = env.scene[cfg.asset_name]
            self._joint_ids, names = self._asset.find_joints(cfg.joint_names, preserve_order=True)
            self.joint_names = list(names)
            if cfg.send_every < 1 or cfg.time_from_start_s <= 0.0:
                raise ValueError("JTCCommandPathAction: send_every >= 1 and time_from_start_s > 0 required "
                                 "(header-stamp-0 forms the hardware study exercised)")
            self.physics_dt = float(env.physics_dt)
            self.jtc = BatchedJTC(self.num_envs, len(self._joint_ids), self.device, max_points=1, capacity=8,
                                  rate=cfg.controller_rate_hz, phase=cfg.phase_s)
            q0 = _t(self._asset.data.joint_pos)[:, self._joint_ids]
            self.jtc.reset(None, q0)
            self.last_goal = q0.clone()
            self._raw = torch.zeros(self.num_envs, 0, device=self.device)
            self._substeps = 0
            self._policy_steps = 0
            self._send_pending = False
            self.messages_sent = 0
            self.ticks: list[tuple[float, torch.Tensor]] = []

        @property
        def action_dim(self) -> int:
            return 0

        @property
        def raw_actions(self) -> torch.Tensor:
            return self._raw

        @property
        def processed_actions(self) -> torch.Tensor:
            return self._raw

        @property
        def ref_q(self) -> torch.Tensor:
            return self.jtc.ref_q.to(torch.float32)

        @property
        def ref_v(self) -> torch.Tensor:
            return self.jtc.ref_v.to(torch.float32)

        @property
        def sim_time(self) -> float:
            return self._substeps * self.physics_dt

        def process_actions(self, actions: torch.Tensor):
            if actions.shape[-1] != 0:
                raise ValueError(f"JTCCommandPathAction takes no action input, got {tuple(actions.shape)}")
            if self._policy_steps % self.cfg.send_every == 0:
                self._send_pending = True
            self._policy_steps += 1

        def apply_actions(self):
            t = self.sim_time
            if self._send_pending:
                goal = _t(self._asset.data.joint_pos_target)[:, self._joint_ids].clone()
                self.jtc.submit(None, t + self.cfg.latency_s, [self.cfg.time_from_start_s], goal[:, None, :])
                self.last_goal = goal
                self._send_pending = False
                self.messages_sent += 1
            while self.jtc.tick_time(self.jtc.next_tick) <= t + 1e-9:
                tt = self.jtc.tick_time(self.jtc.next_tick)
                self.jtc.tick(tt)
                self.jtc.next_tick += 1
                if self.cfg.record_ticks:
                    self.ticks.append((tt, self.jtc.ref_q.to(torch.float32).clone()))
            self._asset.set_joint_position_target_index(target=self.ref_q, joint_ids=self._joint_ids)
            self._substeps += 1

        def resync(self, env_ids=None):
            """Restart the controller of ``env_ids`` from the measured state (env reset, benchmark injection)."""
            if env_ids is None:
                env_ids = torch.arange(self.num_envs, device=self.device)
            elif not torch.is_tensor(env_ids):
                env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
            q = _t(self._asset.data.joint_pos)[env_ids][:, self._joint_ids]
            self.jtc.reset(env_ids, q)
            self.last_goal[env_ids] = q

        def reset(self, env_ids=None):
            self.resync(env_ids)

    return JTCCommandPathAction


_CLS = None


def __getattr__(name):
    global _CLS
    if name == "JTCCommandPathAction":
        if _CLS is None:
            _CLS = _term_class()
        return _CLS
    raise AttributeError(name)
