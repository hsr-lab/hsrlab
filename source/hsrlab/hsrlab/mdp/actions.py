# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Action terms. See :mod:`hsrlab.mdp.actions_cfg`."""

from __future__ import annotations

from typing import TYPE_CHECKING

import torch

from isaaclab.envs.mdp.actions.joint_actions_to_limits import (
    EMAJointPositionToLimitsAction,
)
from isaaclab.managers.action_manager import ActionTerm

if TYPE_CHECKING:
    from .actions_cfg import DeltaJointPositionActionCfg, HSRBaseVelocityActionCfg, LatchedOpenBinaryJointPositionActionCfg


class HSRBaseVelocityAction(ActionTerm):
    """Body-frame (vx, vy, wz) in [-1, 1] -> world-frame velocity targets on the odom joints."""

    cfg: HSRBaseVelocityActionCfg

    def __init__(self, cfg: HSRBaseVelocityActionCfg, env):
        super().__init__(cfg, env)
        self._asset = env.scene[cfg.asset_name]
        self._joint_ids, _ = self._asset.find_joints(cfg.joint_names, preserve_order=True)
        self._raw = torch.zeros(self.num_envs, 3, device=self.device)
        self._processed = torch.zeros(self.num_envs, 3, device=self.device)
        self._scale = torch.tensor([cfg.max_lin_vel, cfg.max_lin_vel, cfg.max_ang_vel], device=self.device)
        self._pose_target = self._asset.data.joint_pos.torch[:, self._joint_ids].clone()

    @property
    def action_dim(self) -> int:
        return 3

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._processed

    def process_actions(self, actions: torch.Tensor):
        self._raw[:] = actions
        self._processed[:] = actions.clamp(-1.0, 1.0) * self._scale

    def apply_actions(self):
        yaw = self._asset.data.joint_pos.torch[:, self._joint_ids[2]]
        c, s = torch.cos(yaw), torch.sin(yaw)
        vx, vy, wz = self._processed[:, 0], self._processed[:, 1], self._processed[:, 2]
        target = torch.stack([c * vx - s * vy, s * vx + c * vy, wz], dim=1)
        self._asset.set_joint_velocity_target_index(target=target, joint_ids=self._joint_ids)
        if self.cfg.hold_position:
            self._pose_target += target * self._env.physics_dt
            # Never let the target run away from a base that is blocked.
            cur = self._asset.data.joint_pos.torch[:, self._joint_ids]
            self._pose_target = torch.maximum(torch.minimum(self._pose_target, cur + 0.05), cur - 0.05)
            self._asset.set_joint_position_target_index(target=self._pose_target, joint_ids=self._joint_ids)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._raw[env_ids] = 0.0
        self._processed[env_ids] = 0.0
        self._pose_target[env_ids] = self._asset.data.joint_pos.torch[env_ids][:, self._joint_ids]


class DeltaJointPositionAction(ActionTerm):
    """[-1, 1] per joint -> bounded increment of an integrated joint position target."""

    cfg: DeltaJointPositionActionCfg

    def __init__(self, cfg: DeltaJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._asset = env.scene[cfg.asset_name]
        self._joint_ids, names = self._asset.find_joints(cfg.joint_names, preserve_order=True)
        missing = [n for n in names if n not in cfg.step]
        if missing:
            raise ValueError(f"DeltaJointPositionActionCfg.step has no entry for {missing}")
        n = len(self._joint_ids)
        self._step = torch.tensor([cfg.step[j] for j in names], device=self.device)
        self._raw = torch.zeros(self.num_envs, n, device=self.device)
        self._processed = torch.zeros(self.num_envs, n, device=self.device)
        self._target = self._asset.data.joint_pos.torch[:, self._joint_ids].clone()

    @property
    def action_dim(self) -> int:
        return len(self._joint_ids)

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._raw

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._target

    def process_actions(self, actions: torch.Tensor):
        # Once per env step (apply_actions runs every physics substep), so the step bound is per env step.
        self._raw[:] = actions
        limits = self._asset.data.soft_joint_pos_limits.torch[:, self._joint_ids]
        cur = self._asset.data.joint_pos.torch[:, self._joint_ids]
        t = self._target + actions.clamp(-1.0, 1.0) * self._step
        t = torch.maximum(torch.minimum(t, cur + self.cfg.max_lead), cur - self.cfg.max_lead)
        self._target[:] = torch.maximum(torch.minimum(t, limits[..., 1]), limits[..., 0])

    def apply_actions(self):
        self._asset.set_joint_position_target_index(target=self._target, joint_ids=self._joint_ids)

    def reset(self, env_ids=None):
        if env_ids is None:
            env_ids = slice(None)
        self._raw[env_ids] = 0.0
        self._target[env_ids] = self._asset.data.joint_pos.torch[env_ids][:, self._joint_ids]


def _binary_joint_position_action_cls():
    # Imported on first use: Isaac Lab's action modules must not load before the app starts (see mdp/__init__.py).
    from isaaclab.envs.mdp.actions.binary_joint_actions import BinaryJointPositionAction

    return BinaryJointPositionAction


class LatchedOpenBinaryJointPositionAction(ActionTerm):
    """Isaac Lab's binary joint position gripper with the open command latched. See the config for why.

    Delegates to ``BinaryJointPositionAction`` for joint resolution and command values; only the mask differs.
    ``raw_actions`` stays the policy's own output, so observations of the last action and diagnostics see what
    the policy chose, not the latch.
    """

    cfg: LatchedOpenBinaryJointPositionActionCfg

    def __init__(self, cfg: LatchedOpenBinaryJointPositionActionCfg, env):
        super().__init__(cfg, env)
        self._inner = _binary_joint_position_action_cls()(cfg, env)
        self._open_left = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._released = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._freeze_ids = None
        if cfg.freeze_joint_names:
            self._freeze_ids, _ = self._inner._asset.find_joints(cfg.freeze_joint_names, preserve_order=True)
            self._freeze_targets = torch.zeros(self.num_envs, len(self._freeze_ids), device=self.device)

    @property
    def action_dim(self) -> int:
        return 1

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._inner.raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._inner.processed_actions

    def _grasp_flag(self, t) -> torch.Tensor:
        """Which grasp detector gates the release: privileged by default, deployable when configured.

        One accessor rather than two call sites reading the tracker directly, so the gate cannot end up
        privileged in one place and deployable in the other -- which would be invisible in any metric.
        """
        mode = getattr(self.cfg, "grasp_gate", "privileged")
        if mode == "proprioceptive":
            return t.secure_grasp_proprioceptive
        if mode == "perceived":
            return t.secure_grasp_deployable
        if mode != "privileged":
            raise ValueError(f"grasp_gate must be privileged, proprioceptive or perceived, not {mode!r}")
        return t.secure_grasp

    @property
    def is_latched_open(self) -> torch.Tensor:
        """Per env: the hand is being held open by an earlier command (not by this step's action alone)."""
        return self._open_left > 0

    def process_actions(self, actions: torch.Tensor):
        self._inner.process_actions(actions)
        opened = actions[:, 0] >= 0
        may_latch = opened & (self._open_left == 0)
        if not self.cfg.latch_before_grasp:
            t = getattr(self._env, "_pickplace_tracker", None)
            may_latch = may_latch & (self._grasp_flag(t) if t is not None else torch.zeros_like(may_latch))
        self._open_left = torch.where(may_latch, self.cfg.open_hold_steps, self._open_left)
        force_open = self._open_left > 0
        if self.cfg.permanent_after_grasp:
            t = getattr(self._env, "_pickplace_tracker", None)  # last step's stages; absent before the first step
            if t is not None:
                newly = opened & self._grasp_flag(t) & ~self._released
                if self._freeze_ids is not None and newly.any():
                    # The ACHIEVED pose, not `joint_pos_target`. Under JointPositionToLimitsAction(rescale_to_limits)
                    # the target is an absolute command mapped onto the joint limits, so a saturated action reads as
                    # the limit itself: measured a median 3.6 rad from the actual pose at the capture instant, and
                    # holding it drove the arm a median 0.67 rad AFTER the "freeze", sweeping the object it had just
                    # placed (audit 2026-09-18: 25.8 % of the best arm's successes ended displaced, 6 of 8 traced
                    # displacements reached object speeds of 2.9-5.6 m/s). Holding the achieved pose is the hold the
                    # config documents, and it also removes the one-step staleness a code review flagged.
                    q = self._inner._asset.data.joint_pos.torch[:, self._freeze_ids]
                    self._freeze_targets[newly] = q[newly]
                self._released |= newly
            force_open = force_open | self._released
        self._inner._processed_actions = torch.where(
            force_open[:, None], self._inner._open_command, self._inner._processed_actions
        )
        self._open_left = (self._open_left - 1).clamp(min=0)

    def apply_actions(self):
        self._inner.apply_actions()
        if self._freeze_ids is not None and self._released.any():
            ids = self._released.nonzero(as_tuple=False).squeeze(-1)
            self._inner._asset.set_joint_position_target_index(
                target=self._freeze_targets[ids], joint_ids=self._freeze_ids, env_ids=ids)

    def reset(self, env_ids=None) -> None:
        self._inner.reset(env_ids)
        if env_ids is None:
            self._open_left.zero_()
            self._released.zero_()
        else:
            self._open_left[env_ids] = 0
            self._released[env_ids] = False


def _delay_bounds(delay_steps) -> tuple[int, int]:
    """``delay_steps`` as an inclusive ``(min, max)`` range, validated.

    Rejects rather than clamps: a delay of 0 is "no latency", which the wrapper cannot express
    (its shortest ring is one step), and silently turning a typo into 1 step would publish a
    plant nobody configured.
    """
    if isinstance(delay_steps, int) and not isinstance(delay_steps, bool):
        if delay_steps < 1:
            raise ValueError(f"delay_steps must be >= 1 (got {delay_steps}); omit the wrapper for no delay")
        return delay_steps, delay_steps
    if not isinstance(delay_steps, (tuple, list)) or len(delay_steps) != 2:
        raise ValueError(
            f"delay_steps must be an int or a (min, max) pair of ints, got {delay_steps!r}"
        )
    lo, hi = delay_steps
    if not isinstance(lo, int) or not isinstance(hi, int):
        raise ValueError(f"delay_steps bounds must be whole policy steps, got {delay_steps!r}")
    if lo < 1:
        raise ValueError(f"delay_steps minimum must be >= 1 (got {lo}); omit the wrapper for no delay")
    if hi < lo:
        raise ValueError(f"delay_steps must be (min, max) with max >= min, got {delay_steps!r}")
    return lo, hi


class DelayedAction(ActionTerm):
    """Wrap another action term so the policy's command reaches the robot ``delay_steps`` later.

    The latency gap (``docs/sim_to_real.md``, "Measured, 2026-09-27: latency is the worst gap
    found, by a distance"): the simulated loop applies an action in the same step the policy
    emitted it. On hardware the command crosses a ROS transport, a controller and a servo bus, so
    it lands tens of milliseconds late -- one to three steps at this task's 60 Hz. A policy that
    has only ever been trained against a zero-latency plant can rely on immediate feedback, and
    that reliance is invisible until it meets real hardware. Measured cost of 33 ms, trained
    against: **-0.345 success, t = -3.52 on 6 of 6 seeds** -- larger than any perception
    perturbation on the ladder.

    The delay is a ring buffer on the RAW action, applied before the wrapped term sees it, so a
    wrapped filter or latch behaves exactly as it does undelayed -- just on older commands. Both
    ``raw_actions`` and ``processed_actions`` report the wrapped term's view, i.e. the DELAYED
    command that was actually applied, because that is what the robot did; the observation term
    ``last_action`` therefore also sees what was applied rather than what the policy wished for.

    The buffer starts each episode filled with zeros, which is the honest analogue of a controller
    that has not yet received a command.

    FIXED OR RANDOMISED (``delay_steps`` an int, or a ``(min, max)`` tuple). A fixed integer was
    all this term supported until the robot was driven, and it cannot represent what was measured:
    on 2026-10-09 the lab's HSR-C showed command-to-motion onset spread across roughly 17-60 ms
    depending on the manoeuvre and on which signal you trigger from -- actuator (joint velocity)
    earlier, body (IMU yaw rate) later, and ~53 ms reproducible to +-0.7 ms on the three cleanly
    rotating runs (``docs/hardware_facts.md`` 9.1, with the detector caveat in 10.6). That is
    1-3.5 steps at 60 Hz, not one number. A tuple samples the delay per environment on episode
    reset, so a policy meets the spread rather than one point in it, and the ring buffer is sized
    for the maximum.

    ``delay_steps=2`` keeps the EXACT behaviour it had before the tuple existed: the same ring
    arithmetic on the same buffer depth, and -- because the randomised branch is the only caller of
    ``torch.randint`` here -- not one draw taken from the RNG stream. The two published latency
    arms (``HSR-PickPlace-EMA-Latency-v0`` at 2 steps, ``-Latency1-v0`` at 1) are measured results;
    they must keep reproducing, so the fixed path is the old path, not a special case of the new
    one that happens to agree.
    """

    cfg: DelayedActionCfg

    def __init__(self, cfg: DelayedActionCfg, env):
        super().__init__(cfg, env)
        self._delay_min, self._delay_max = _delay_bounds(cfg.delay_steps)
        inner_cfg = cfg.wrapped
        # ``class_type`` may be a class or an "module:Name" string (both conventions are in use in
        # this package and in Isaac Lab), so resolve it the same way the action manager does.
        inner_cls = inner_cfg.class_type
        if isinstance(inner_cls, str):
            from isaaclab.utils.string import string_to_callable

            inner_cls = string_to_callable(inner_cls)
        self._inner = inner_cls(inner_cfg, env)
        # Depth is the MAXIMUM delay: every env reads out of the same ring, at its own offset.
        self._buf = torch.zeros(self._delay_max, self.num_envs, self._inner.action_dim, device=self.device)
        # Write slot for this step, i.e. t % delay_max. Global, because every env is written at
        # the same step; only the READ offset is per-env.
        self._head = 0
        self._randomised = self._delay_min != self._delay_max
        if self._randomised:
            self._delay = torch.full(
                (self.num_envs,), self._delay_max, dtype=torch.long, device=self.device
            )
            self._env_ids = torch.arange(self.num_envs, device=self.device)
            # Sample before the first step rather than relying on the manager's startup reset:
            # an unsampled term would run the whole first episode at delay_max.
            self._resample_delay(slice(None))

    @property
    def action_dim(self) -> int:
        return self._inner.action_dim

    @property
    def raw_actions(self) -> torch.Tensor:
        return self._inner.raw_actions

    @property
    def processed_actions(self) -> torch.Tensor:
        return self._inner.processed_actions

    @property
    def delay_steps(self) -> torch.Tensor:
        """The delay currently in force, per environment, in policy steps.

        A tensor even when the delay is fixed, so a diagnostic or an observation term does not
        have to care which configuration it is looking at -- and a COPY either way, so reading
        the plant cannot accidentally rewrite it.
        """
        if self._randomised:
            return self._delay.clone()
        return torch.full((self.num_envs,), self._delay_max, dtype=torch.long, device=self.device)

    def _resample_delay(self, env_ids) -> None:
        """Draw a new per-env delay, uniform over the inclusive configured range.

        Shape comes from the indexed slice so this accepts whatever the action manager passes:
        a tensor of ids, a list, or ``slice(None)``.
        """
        selected = self._delay[env_ids]
        self._delay[env_ids] = torch.randint(
            self._delay_min, self._delay_max + 1, selected.shape, dtype=torch.long, device=self.device
        )

    def process_actions(self, actions: torch.Tensor):
        # Take the oldest command, then overwrite that slot with the newest: a ring buffer whose
        # depth is the delay. At depth 1 this is "apply the previous step's action".
        if self._randomised:
            # The command issued d steps ago sits at (t - d) % depth, and is still intact: the
            # slot about to be overwritten is t % depth, which is exactly where d == depth reads
            # from -- hence read-then-write, as in the fixed case.
            due = self._buf[(self._head - self._delay) % self._buf.shape[0], self._env_ids]
        else:
            due = self._buf[self._head].clone()
        self._buf[self._head] = actions
        self._head = (self._head + 1) % self._buf.shape[0]
        self._inner.process_actions(due)

    def apply_actions(self):
        self._inner.apply_actions()

    def reset(self, env_ids=None) -> None:
        if env_ids is None:
            self._buf.zero_()
        else:
            self._buf[:, env_ids] = 0.0
        if self._randomised:
            # Per episode, per env: the robot's latency is not resampled mid-episode, and a
            # policy that could watch it change within an episode would be learning against a
            # plant no robot has.
            self._resample_delay(slice(None) if env_ids is None else env_ids)
        self._inner.reset(env_ids)


class TorsoCoupledEMAJointPositionToLimitsAction(EMAJointPositionToLimitsAction):
    """The deployment arm action, plus the torso target the task path has never written.

    WHY THIS EXISTS (N32). ``torso_lift_joint`` is coupled to ``arm_lift_joint`` at 0.5 by the
    URDF's ``<mimic>`` relation, and that coupling survives conversion into the USD -- measured
    0.4999 on both assets and on the real robot. But the torso also carries its own position
    actuator, and nothing in the task action path ever writes its target: ``hsr.torso_target()`` is
    called only by ``HOME_JOINT_POS`` (as ``torso_target(0.0)``) and by ``scripts/validate_robot.py``.

    So in every trained task the torso actuator holds **0.0** while the mimic drags the joint toward
    ``0.5 * arm_lift``, and the two fight. Measured cost, with the posture held fixed and settling
    verified: the arm settles **20-48 mm below its commanded height**, worst at low arm heights --
    which is exactly where a tabletop grasp happens -- against a 50 mm success threshold and a
    measured -0.360 cost for a 20 mm one-shot pose error. Writing the target removes the height
    dependence entirely and leaves a constant 6.67 mm. The real robot tracks the same joint to
    0.03 mm.

    This subclass changes NOTHING else: it calls the parent's ``apply_actions`` and then writes one
    extra target. The published plant is untouched, because no published task selects this class --
    it is reached only through the variant that pre-registers the question.
    """

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        from ..robots import hsr as _H

        if _H.ARM_LIFT_JOINT not in self._joint_names:
            raise ValueError(
                f"{type(self).__name__} requires {_H.ARM_LIFT_JOINT} among its joints, got "
                f"{self._joint_names}. Without it there is no arm-lift command to couple from."
            )
        self._lift_col = self._joint_names.index(_H.ARM_LIFT_JOINT)
        self._torso_ids, torso_names = self._asset.find_joints([_H.TORSO_LIFT_JOINT])
        if len(self._torso_ids) != 1:
            raise ValueError(
                f"expected exactly one {_H.TORSO_LIFT_JOINT} in the articulation, found "
                f"{torso_names}. Refusing to guess which joint to couple."
            )
        self._torso_ratio = float(_H.TORSO_LIFT_RATIO)

    def apply_actions(self):
        super().apply_actions()
        target = self._torso_ratio * self.processed_actions[:, self._lift_col].unsqueeze(-1)
        self._asset.set_joint_position_target_index(target=target, joint_ids=self._torso_ids)
