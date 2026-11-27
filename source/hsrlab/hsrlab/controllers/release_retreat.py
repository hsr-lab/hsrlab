# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Release-and-retreat: a batched, pure-torch state machine for the end of a place.

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE.

    PLACE -> OPEN -> CONFIRM_RELEASE -> RETREAT -> CONFIRM_CLEARANCE -> HOLD

One controller instance drives ``num_envs`` environments; every input and output is a tensor with a
leading ``num_envs`` dimension and nothing here imports Isaac, so it is unit-testable on synthetic
tensors and reusable on hardware-shaped data.

* **PLACE** -- hold the arm at the pose it was engaged with, gripper closed, until ``placed`` (if the
  caller provides it) or for ``place_hold_steps``.
* **OPEN** -- command the gripper open, arm held; leaves once the finger span reaches ``open_span``.
* **CONFIRM_RELEASE** -- the release is confirmed only after ``release_confirm_steps`` CONSECUTIVE
  steps with the span open AND no fingertip-object contact. Retreating before that drags the object.
* **RETREAT** -- raise ``arm_lift`` by ``retreat_dz`` above max(held command, measured position), with a target that moves at most
  ``retreat_speed`` per second (validated <= 0.2 m/s, arm_lift's vendor limit), optionally retracting
  ``wrist_flex`` by ``wrist_retract`` at ``wrist_speed``; both ramps complete before leaving.
* **CONFIRM_CLEARANCE** -- hold until the fingertip-object distance exceeds ``clearance`` for
  ``clearance_confirm_steps`` consecutive steps.
* **HOLD** -- terminal; arm held, gripper open (unless the release never confirmed).

Every non-terminal state after PLACE has a timeout; a timeout goes to HOLD with a failure code
(:data:`FAIL_NAMES`), it never proceeds optimistically.

Per-episode metrics (:meth:`ReleaseRetreatController.metrics`): placement error, object displacement
after the confirmed release, fingertip contact duration and peak fingertip force from OPEN onward, and
success = release confirmed AND clearance confirmed AND displacement <= ``max_displacement`` AND (when a
target is given) placement error <= ``placement_tolerance``.

Integration with the scripted PickPlace controller (v0 behaviour untouched):
``hsrlab.controllers.release_retreat.ScriptedPickPlaceReleaseRetreat`` subclasses
``hsrlab.validation.scripted_pickplace.ScriptedPickPlace`` and hands an environment to this controller
the step the parent enters its RELEASE phase. It is resolved lazily (module ``__getattr__``) so this
module stays importable without Isaac.

Thresholds are ENGINEERING DEFAULTS for the 5 cm cube task, not hardware data; on hardware the grip
needs ~4 s to settle before span-based checks are meaningful (``docs/hardware_facts.md`` §10.3).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

PLACE, OPEN, CONFIRM_RELEASE, RETREAT, CONFIRM_CLEARANCE, HOLD = range(6)
STATE_NAMES = ("place", "open", "confirm_release", "retreat", "confirm_clearance", "hold")

FAIL_NONE, FAIL_OPEN_TIMEOUT, FAIL_RELEASE_TIMEOUT, FAIL_CLEARANCE_TIMEOUT = range(4)
FAIL_NAMES = ("none", "open_timeout", "release_timeout", "clearance_timeout")

#: Arm joint order of every q tensor here; equals ``hsrlab.robots.hsr.ARM_CHAIN_JOINTS`` (restated, not
#: imported, so this module needs no Isaac; ``tests/test_physical_v1_profile.py`` checks they agree).
ARM_JOINT_ORDER = ("arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint")
ARM_LIFT, WRIST_FLEX = 0, 3
#: arm_lift's vendor velocity limit, m/s (hsrb4s.urdf:840). Equals ``arm_lift_v1.ARM_LIFT_VELOCITY_LIMIT``.
ARM_LIFT_VELOCITY_LIMIT = 0.2
#: arm_lift's upper position limit, m (hsrb4s.urdf:840).
ARM_LIFT_UPPER = 0.69


@dataclass
class ReleaseRetreatCfg:
    """Thresholds. Defaults are engineering choices for the 5 cm cube on the HSR-B gripper."""

    dt: float = 1.0 / 60.0
    """Control period, s (the tasks' 60 Hz)."""
    place_hold_steps: int = 3
    """Steps held closed in PLACE when no ``placed`` signal is given."""
    open_span: float = 0.08
    """Finger span (pad-centre distance), m, at or above which the hand counts as open around a 5 cm cube."""
    contact_force_threshold: float = 0.5
    """N; a fingertip force above this is contact (the PickPlace detector's ``contact_force``)."""
    release_confirm_steps: int = 10
    """Consecutive open-and-no-contact steps that confirm the release."""
    retreat_dz: float = 0.10
    """m of arm_lift rise in RETREAT (clipped at :data:`ARM_LIFT_UPPER`)."""
    retreat_speed: float = 0.2
    """m/s of the arm_lift target ramp; must not exceed :data:`ARM_LIFT_VELOCITY_LIMIT`."""
    wrist_retract: float = 0.0
    """rad added to wrist_flex over the retreat (signed; 0 disables)."""
    wrist_speed: float = 0.5
    """rad/s of the wrist_flex ramp (below its 1.5 rad/s vendor limit)."""
    clearance: float = 0.02
    """m; fingertip-to-object-surface distance that counts as clear."""
    clearance_confirm_steps: int = 5
    open_timeout_s: float = 2.0
    release_timeout_s: float = 2.0
    clearance_timeout_s: float = 3.0
    placement_tolerance: float = 0.03
    """m, xy; the PickPlace success detector's ``place_xy_tolerance``."""
    max_displacement: float = 0.01
    """m; object motion after the confirmed release above this fails the episode (knocked)."""

    def validate(self) -> None:
        if not (0.0 < self.retreat_speed <= ARM_LIFT_VELOCITY_LIMIT + 1e-12):
            raise ValueError(f"retreat_speed {self.retreat_speed} must be in (0, {ARM_LIFT_VELOCITY_LIMIT}] m/s "
                             "(arm_lift's vendor velocity limit)")
        if self.dt <= 0 or self.wrist_speed <= 0:
            raise ValueError("dt and wrist_speed must be positive")
        if self.retreat_dz < 0:
            raise ValueError("retreat_dz must be >= 0")
        for n in ("release_confirm_steps", "clearance_confirm_steps", "place_hold_steps"):
            if getattr(self, n) < 0:
                raise ValueError(f"{n} must be >= 0")


def quat_xyzw_to_matrix(q: torch.Tensor) -> torch.Tensor:
    """(n, 4) XYZW (Isaac Lab 3.0 convention) -> (n, 3, 3)."""
    q = torch.nn.functional.normalize(q, dim=-1)
    x, y, z, w = q.unbind(-1)
    return torch.stack([
        torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)], -1),
        torch.stack([2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)], -1),
        torch.stack([2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)], -1),
    ], -2)


def box_distance(points: torch.Tensor, box_pos: torch.Tensor, box_quat_xyzw: torch.Tensor,
                 half_extent: float | torch.Tensor) -> torch.Tensor:
    """Euclidean distance from points (n, k, 3) or (n, 3) to an oriented box surface (0 inside). Returns (n, k) / (n,)."""
    squeeze = points.dim() == 2
    if squeeze:
        points = points[:, None, :]
    R = quat_xyzw_to_matrix(box_quat_xyzw)
    local = torch.einsum("nji,nkj->nki", R, points - box_pos[:, None, :])
    d = torch.linalg.norm((local.abs() - half_extent).clamp(min=0.0), dim=-1)
    return d[:, 0] if squeeze else d


class ReleaseRetreatController:
    """Batched release-and-retreat. See the module docstring for the state machine."""

    def __init__(self, num_envs: int, device: str | torch.device = "cpu", cfg: ReleaseRetreatCfg | None = None):
        self.cfg = cfg or ReleaseRetreatCfg()
        self.cfg.validate()
        self.n, self.device = int(num_envs), torch.device(device)
        c = self.cfg
        self._open_timeout = max(1, math.ceil(c.open_timeout_s / c.dt))
        self._release_timeout = max(1, math.ceil(c.release_timeout_s / c.dt))
        self._clear_timeout = max(1, math.ceil(c.clearance_timeout_s / c.dt))
        self.reset()

    # ------------------------------------------------------------------ bookkeeping
    def _z(self, dtype=torch.float32, fill=0.0, shape=()):
        return torch.full((self.n, *shape), fill, dtype=dtype, device=self.device)

    def reset(self, env_ids: torch.Tensor | None = None) -> None:
        """Disengage environments (all if ``env_ids`` is None) and clear their metrics."""
        if env_ids is None or not hasattr(self, "state"):
            self.state = self._z(torch.long, PLACE)
            self.engaged = self._z(torch.bool, False)
            self.t_state = self._z(torch.long, 0)
            self.ctr = self._z(torch.long, 0)
            self.q_target = self._z(shape=(5,))
            self.lift_goal = self._z()
            self.wrist_goal = self._z()
            self.fail = self._z(torch.long, FAIL_NONE)
            self.released = self._z(torch.bool, False)
            self.cleared = self._z(torch.bool, False)
            self.obj_at_release = self._z(fill=float("nan"), shape=(3,))
            self.placement_error = self._z(fill=float("nan"))
            self.placement_error_at_release = self._z(fill=float("nan"))
            self.displacement = self._z()
            self.contact_steps = self._z(torch.long, 0)
            self.peak_force = self._z(fill=float("nan"))
            self.steps_engaged = self._z(torch.long, 0)
            return
        ids = env_ids
        self.state[ids] = PLACE
        self.engaged[ids] = False
        self.t_state[ids] = 0
        self.ctr[ids] = 0
        self.q_target[ids] = 0.0
        self.lift_goal[ids] = 0.0
        self.wrist_goal[ids] = 0.0
        self.fail[ids] = FAIL_NONE
        self.released[ids] = False
        self.cleared[ids] = False
        self.obj_at_release[ids] = float("nan")
        self.placement_error[ids] = float("nan")
        self.placement_error_at_release[ids] = float("nan")
        self.displacement[ids] = 0.0
        self.contact_steps[ids] = 0
        self.peak_force[ids] = float("nan")
        self.steps_engaged[ids] = 0

    def engage(self, mask: torch.Tensor, q_arm: torch.Tensor) -> None:
        """Hand the masked, not-yet-engaged environments to the controller, holding ``q_arm`` (n, 5)."""
        new = mask.to(self.device, torch.bool) & ~self.engaged
        if not new.any():
            return
        ids = new.nonzero(as_tuple=True)[0]
        self.reset(ids)
        self.engaged[ids] = True
        self.q_target[ids] = q_arm.to(self.device, torch.float32)[ids]

    @property
    def done(self) -> torch.Tensor:
        return self.engaged & (self.state == HOLD)

    def _enter(self, mask: torch.Tensor, state: int) -> None:
        self.state[mask] = state
        self.t_state[mask] = 0
        self.ctr[mask] = 0

    # ------------------------------------------------------------------ step
    def step(self, q_arm: torch.Tensor, finger_span: torch.Tensor, fingertip_obj_dist: torch.Tensor,
             obj_pos: torch.Tensor, contact: torch.Tensor | None = None, contact_force: torch.Tensor | None = None,
             target_pos: torch.Tensor | None = None, placed: torch.Tensor | None = None
             ) -> tuple[torch.Tensor, torch.Tensor]:
        """Advance one control step.

        Args:
            q_arm: (n, 5) measured arm joint positions, :data:`ARM_JOINT_ORDER`. Hold targets come from
                :meth:`engage`; the measured arm_lift rebases the RETREAT ramp start (never downward).
            finger_span: (n,) distance between the finger pads, m.
            fingertip_obj_dist: (n,) smallest fingertip-to-object-surface distance, m.
            obj_pos: (n, 3) object position (world), m.
            contact: (n,) bool fingertip-object contact. If None, derived from ``contact_force``.
            contact_force: (n,) or (n, k) fingertip-object force magnitudes, N. Optional.
            target_pos: (n, 3) placement target (world). Optional; enables placement error.
            placed: (n,) bool; if given, PLACE waits for it instead of ``place_hold_steps``.

        Returns:
            ``(q_target (n, 5), gripper_open (n,) bool)``. Only meaningful where :attr:`engaged`.
        """
        c, dev = self.cfg, self.device
        span = finger_span.to(dev).reshape(self.n)
        dist = fingertip_obj_dist.to(dev).reshape(self.n)
        obj = obj_pos.to(dev).reshape(self.n, 3)
        force = None
        if contact_force is not None:
            force = contact_force.to(dev, torch.float32).reshape(self.n, -1).amax(dim=1)
        if contact is None:
            contact = force > c.contact_force_threshold if force is not None else torch.zeros(self.n, dtype=torch.bool, device=dev)
        contact = contact.to(dev, torch.bool).reshape(self.n)
        eng = self.engaged
        # Snapshots: every transition below is decided on the state at the START of the step, so an
        # environment advances at most one state per step even though _enter mutates in place.
        st = self.state.clone()
        self.t_state[eng] += 1
        self.steps_engaged[eng] += 1
        t = self.t_state.clone()

        # ---- metrics from OPEN onward (contact and force while the hand lets go and leaves)
        watching = eng & (st >= OPEN) & (st <= CONFIRM_CLEARANCE)
        self.contact_steps += (watching & contact).long()
        if force is not None:
            f = torch.where(watching, force, torch.full_like(force, float("nan")))
            self.peak_force = torch.fmax(self.peak_force, f)
        after = eng & self.released
        if after.any():
            disp = torch.linalg.norm(obj - self.obj_at_release, dim=1)
            self.displacement = torch.where(after, torch.fmax(self.displacement, disp), self.displacement)
        if target_pos is not None:
            perr = torch.linalg.norm(obj[:, :2] - target_pos.to(dev).reshape(self.n, 3)[:, :2], dim=1)
            live = eng & (st != HOLD)
            self.placement_error = torch.where(live, perr, self.placement_error)
        else:
            perr = None

        # ---- transitions, evaluated on the state at the start of the step
        m = eng & (st == PLACE)
        go = m & (placed.to(dev, torch.bool).reshape(self.n) if placed is not None else (t > c.place_hold_steps))
        self._enter(go, OPEN)

        m = eng & (st == OPEN)
        self._enter(m & (span >= c.open_span), CONFIRM_RELEASE)
        to = m & (span < c.open_span) & (t >= self._open_timeout)
        self.fail[to] = FAIL_OPEN_TIMEOUT
        self._enter(to, HOLD)

        m = eng & (st == CONFIRM_RELEASE)
        ok = m & (span >= c.open_span) & ~contact
        self.ctr = torch.where(ok, self.ctr + 1, torch.where(m, torch.zeros_like(self.ctr), self.ctr))
        conf = m & (self.ctr >= c.release_confirm_steps)
        if conf.any():
            self.released |= conf
            self.obj_at_release[conf] = obj[conf]
            if perr is not None:
                self.placement_error_at_release[conf] = perr[conf]
            # Rebase on the MEASURED lift when the held command sits below it: at a place the command is
            # typically pressing the hand down onto the object (the scripted LOWER aims 2 mm into it and
            # the arm settles up to ~0.14 m above its command), so ramping from the command would spend the
            # first centimetres only unloading that press. Measured on HSR-PickPlace-Physical-Play-v1
            # without the rebase: median actual rise 7.6 mm for a 0.10 m retreat. Never rebased downward.
            q_meas = q_arm.to(dev, torch.float32).reshape(self.n, -1)[:, ARM_LIFT]
            start = torch.maximum(self.q_target[:, ARM_LIFT], q_meas)
            self.q_target[conf, ARM_LIFT] = start[conf]
            self.lift_goal[conf] = (start[conf] + c.retreat_dz).clamp(max=ARM_LIFT_UPPER)
            self.wrist_goal[conf] = self.q_target[conf, WRIST_FLEX] + c.wrist_retract
            self._enter(conf, RETREAT)
        to = m & ~conf & (t >= self._release_timeout)
        self.fail[to] = FAIL_RELEASE_TIMEOUT
        self._enter(to, HOLD)

        m = eng & (st == RETREAT)
        if m.any():
            dl = c.retreat_speed * c.dt
            dw = c.wrist_speed * c.dt
            lift = self.q_target[:, ARM_LIFT]
            new_lift = torch.minimum(lift + dl, self.lift_goal)
            w = self.q_target[:, WRIST_FLEX]
            new_w = w + (self.wrist_goal - w).clamp(-dw, dw)
            self.q_target[:, ARM_LIFT] = torch.where(m, new_lift, lift)
            self.q_target[:, WRIST_FLEX] = torch.where(m, new_w, w)
            arrived = m & (self.q_target[:, ARM_LIFT] >= self.lift_goal - 1e-9) & (
                (self.q_target[:, WRIST_FLEX] - self.wrist_goal).abs() <= 1e-9)
            self._enter(arrived, CONFIRM_CLEARANCE)

        m = eng & (st == CONFIRM_CLEARANCE)
        clear = m & (dist > c.clearance)
        self.ctr = torch.where(clear, self.ctr + 1, torch.where(m, torch.zeros_like(self.ctr), self.ctr))
        done = m & (self.ctr >= c.clearance_confirm_steps)
        self.cleared |= done
        self._enter(done, HOLD)
        to = m & ~done & (t >= self._clear_timeout)
        self.fail[to] = FAIL_CLEARANCE_TIMEOUT
        self._enter(to, HOLD)

        # PLACE closed; afterwards open -- except a HOLD reached because the hand never opened, where
        # opening is still the right command (an open timeout is a fault, not a reason to re-grip).
        gripper_open = eng & (self.state != PLACE)
        return self.q_target.clone(), gripper_open

    # ------------------------------------------------------------------ metrics
    def metrics(self) -> dict[str, torch.Tensor]:
        c = self.cfg
        within = torch.where(torch.isnan(self.placement_error), torch.ones_like(self.released),
                             self.placement_error <= c.placement_tolerance)
        success = self.engaged & self.released & self.cleared & (self.displacement <= c.max_displacement) & within
        return {
            "state": self.state.clone(),
            "engaged": self.engaged.clone(),
            "released": self.released.clone(),
            "cleared": self.cleared.clone(),
            "failure": self.fail.clone(),
            "placement_error": self.placement_error.clone(),
            "placement_error_at_release": self.placement_error_at_release.clone(),
            "object_displacement_after_release": self.displacement.clone(),
            "fingertip_contact_duration_s": self.contact_steps.float() * c.dt,
            "fingertip_peak_force": self.peak_force.clone(),
            "success": success,
        }


# ----------------------------------------------------------------------------------------------
# Driving a filtered, rate-limited position interface (pure torch; used by the integration below)
# ----------------------------------------------------------------------------------------------
def ema_alpha_from_cfg(cfg, joint_names) -> torch.Tensor | None:
    """Per-joint EMA weight from an action cfg's ``alpha`` (float, or dict of regex -> float), or None
    when the cfg has no ``alpha`` (not an EMA interface). Never assumed: read from the task's own cfg."""
    import re

    alpha = getattr(cfg, "alpha", None)
    if alpha is None:
        return None
    if isinstance(alpha, (int, float)):
        return torch.full((len(joint_names),), float(alpha))
    if isinstance(alpha, dict):
        out = torch.ones(len(joint_names))  # Isaac Lab's default for joints no key matches
        for k, j in enumerate(joint_names):
            for expr, val in alpha.items():
                if re.fullmatch(expr, j):
                    out[k] = float(val)
        return out
    raise TypeError(f"unsupported EMA alpha {alpha!r}")


def ema_inverse(q_des: torch.Tensor, prev_applied: torch.Tensor, alpha: torch.Tensor) -> torch.Tensor:
    """The pre-filter target that makes ``alpha * x + (1 - alpha) * prev_applied == q_des``.

    An EMA interface applies ``alpha * new + (1 - alpha) * previous`` to whatever it is sent, so a
    controller that sends its desired target directly gets only ``alpha`` of each correction per step --
    a lag the scripted constants (tuned on the unfiltered interface) were never designed for. Sending
    the inverse makes the APPLIED target equal the controller's command, as on the unfiltered interface.
    """
    return (q_des - (1.0 - alpha) * prev_applied) / alpha


def rate_limit(q_des: torch.Tensor, prev_target: torch.Tensor, max_step: torch.Tensor) -> torch.Tensor:
    """Move ``prev_target`` toward ``q_des`` with no joint exceeding ``max_step`` (a commanded-velocity cap).

    The whole joint step is scaled UNIFORMLY by the most-limited joint, so the motion keeps its direction.
    Clamping joints one by one bends an IK motion (``scripted_pickplace``: the per-joint clamp of the
    rate-bounded interface swept the hand into the cube on 29 of 100 trials)."""
    d = q_des - prev_target
    ratio = (d.abs() / max_step.clamp(min=1e-9)).amax(dim=-1, keepdim=True).clamp(min=1.0)
    return prev_target + d / ratio


def encode_to_limits(q: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    """Joint target -> rescale-to-limits action in [-1, 1] (clamped)."""
    return (2.0 * (q - lo) / (hi - lo) - 1.0).clamp(-1.0, 1.0)


def decode_from_limits(a: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor) -> torch.Tensor:
    return lo + (a + 1.0) * 0.5 * (hi - lo)


# ----------------------------------------------------------------------------------------------
# Integration with the scripted PickPlace controller (needs Isaac; resolved lazily)
# ----------------------------------------------------------------------------------------------
_SCRIPTED_CLS = None


def _scripted_class():
    """Build ``ScriptedPickPlaceReleaseRetreat`` on first use (imports Isaac Lab via scripted_pickplace)."""
    global _SCRIPTED_CLS
    if _SCRIPTED_CLS is not None:
        return _SCRIPTED_CLS

    from hsrlab.validation import scripted_pickplace as sp

    class ScriptedPickPlaceReleaseRetreat(sp.ScriptedPickPlace):
        """``ScriptedPickPlace`` whose final phase (from RELEASE on) is a :class:`ReleaseRetreatController`.

        The parent is unchanged and still used for everything up to the moment it enters RELEASE (the
        object lowered onto the target). From then on the release-retreat state machine owns the arm
        targets and the gripper of that environment. Constructing the parent class keeps the v0 behaviour.

        Signals: finger span and fingertip positions from the pad centres (``_pad_positions``, the same
        points the PickPlace tracker uses); fingertip-object distance to the oriented cube surface
        (``object_half_extent``); contact force from the PickPlace tracker (object-filtered, N) when the
        task has one.

        Note: tasks whose gripper term freezes the arm after release (``freeze_arm=True``, e.g. the
        canonical v0 EMA PickPlace) hold the arm targets after the hand opens, so RETREAT cannot move the
        arm there. HSR-PickPlace-Physical-v1 removes the freeze for exactly this reason.
        """

        def __init__(self, env, rest_z: float, *args, release_retreat_cfg: ReleaseRetreatCfg | None = None,
                     object_half_extent: float = 0.025, ema_compensation: str = "auto",
                     command_rate_limit: str = "auto", lower_max_joint_step: float | None = None,
                     lower_hold_at_rest: bool = False, ready_lift_first: bool = True,
                     ready_lift_first_max_s: float = 4.0, ready_hold_clock: bool = True,
                     ready_flex_budget_s: float | None = 1.3, stall_exit: bool = True,
                     stall_window_s: float = 0.5, **kwargs):
            """Interface shaping, applied to the final arm target every step (the parent is untouched):

            * ``ema_compensation`` ("auto" | "off"): when the task's arm term is an EMA filter, send its
              inverse so the APPLIED target equals the command (alpha read from the action cfg).
            * ``command_rate_limit`` ("auto" | "off"): never command a joint target to move faster than the
              plant's active per-joint velocity limit (``joint_vel_limits``, i.e. the profile's
              ``velocity_limit_sim`` where set), so the controller's COMMANDED velocity respects the limit.
            * ``lower_max_joint_step`` (rad|m per step, None = off) and ``lower_hold_at_rest``: a softer
              LOWER -- smaller target steps while the gripped cube is brought down, and no further pushing
              once it is within 3 mm of its rest height.
            * ``ready_lift_first``: in READY, raise arm_lift to within 5 cm of Q_READY before any other joint
              moves (at most ``ready_lift_first_max_s``), holding READY's 2.5 s clock meanwhile
              (``ready_hold_clock``). Measured: without the hold, READY times out with the wrist still at
              home (palm up, where the IK orientation error has no gradient) and scripted success was 0/20.
              From the low home pose the parent flexes the arm forward while it is still below the table
              top and leaves READY pinned (|arm_flex - Q_READY| ~ 1 rad at the time-out, every trial); once
              commands respect the plant's velocity limits the approach then sweeps the cube.
            * ``ready_flex_budget_s``: once the lift is up, READY gets at most this long for the other joints
              (1.52 rad of arm_flex at its 1.2 rad/s limit is 1.27 s). Q_READY is not reached in simulation
              (arm_flex stays ~0.7 rad short, every trial, both profiles), so READY otherwise always burns
              its whole 2.5 s fallback.
            * ``stall_exit``: TRANSPORT and ALIGN advance as soon as their own error (object-target xy) has
              stopped improving (< 1 mm over ``stall_window_s``) while already near the goal (< 2 cm /
              < 8 mm), instead of waiting out the parent's 5 / 2.5 s fallbacks with the same result. With
              commands capped at the plant's velocity limits those fallbacks fired in 17/20 trials and the
              24 s episode ran out (median release 23.3 s). NOT applied to APPROACH: measured, ending a
              stalled APPROACH at < 3 cm made DESCEND knock the cube (every grasp failure of that run).
            """
            self._rr_ready = False
            super().__init__(env, rest_z, *args, **kwargs)
            term = env.action_manager.get_term("arm_action")
            if hasattr(term.cfg, "step") and isinstance(term.cfg.step, dict):
                raise NotImplementedError("ReleaseRetreat integration supports the rescale-to-limits arm interface only")
            cfg = release_retreat_cfg or ReleaseRetreatCfg(dt=float(env.step_dt))
            self.rr = ReleaseRetreatController(self.n, self.dev, cfg)
            self.object_half_extent = object_half_extent
            self.arm_term = term
            if ema_compensation not in ("auto", "off") or command_rate_limit not in ("auto", "off"):
                raise ValueError("ema_compensation / command_rate_limit must be 'auto' or 'off'")
            alpha = ema_alpha_from_cfg(term.cfg, list(ARM_JOINT_ORDER)) if ema_compensation == "auto" else None
            self.ema_alpha = None if alpha is None else alpha.to(self.dev)
            vlim = self.robot.data.joint_vel_limits.torch[:, self.joint_ids]
            self.cmd_max_step = (vlim * float(env.step_dt)) if command_rate_limit == "auto" else None
            self.lower_max_joint_step = lower_max_joint_step
            self.lower_hold_at_rest = lower_hold_at_rest
            self.ready_lift_first = ready_lift_first
            self.ready_lift_first_max_s = ready_lift_first_max_s
            self.ready_hold_clock = ready_hold_clock
            self.ready_flex_budget_s = ready_flex_budget_s
            self.stall_exit = stall_exit
            self.stall_window_s = stall_window_s
            self._was_lifting = torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            self._stall_phase = torch.full((self.n,), -1, dtype=torch.long, device=self.dev)
            self._stall_best = torch.full((self.n,), float("inf"), device=self.dev)
            self._stall_t = torch.zeros(self.n, device=self.dev)
            self.stall_exits = torch.zeros(self.n, 16, dtype=torch.long, device=self.dev)
            self.t_lift_first = torch.zeros(self.n, device=self.dev)
            self._rr_ready = True

        def reset_all(self):
            super().reset_all()
            if getattr(self, "_rr_ready", False):
                self.rr.reset()
                self.t_lift_first.zero_()
                self._was_lifting.zero_()
                self._stall_phase.fill_(-1)
                self.stall_exits.zero_()

        def _lifting_first(self) -> torch.Tensor:
            """READY envs still raising arm_lift (lift-first), within the time cap."""
            if not self.ready_lift_first:
                return torch.zeros(self.n, dtype=torch.bool, device=self.dev)
            lift = self.robot.data.joint_pos.torch[:, self.joint_ids[0]]
            low = lift < self.q_ready[:, 0] - 0.05
            return (self.phase == sp.READY) & low & (self.t_lift_first < self.ready_lift_first_max_s)

        def _rr_signals(self):
            from hsrlab.mdp.rewards import _pad_positions

            left, right = _pad_positions(self.env, None)
            span = torch.linalg.norm(left - right, dim=1)
            pos = self.obj.data.root_pos_w.torch
            quat = self.obj.data.root_quat_w.torch
            dist = box_distance(torch.stack([left, right], 1), pos, quat, self.object_half_extent).amin(dim=1)
            force = None
            if getattr(self.env.cfg, "pickplace_criteria", None) is not None:
                from hsrlab.mdp.pickplace import tracker

                t = tracker(self.env)
                force = torch.stack([t.force_l, t.force_r], dim=1)
            return span, dist, pos, force

        def _stall(self, target_w):
            """Force the parent's fallback now for envs whose phase error has stalled near the goal."""
            if not self.stall_exit:
                return
            ph = self.phase
            obj = self.obj.data.root_pos_w.torch
            xy = torch.linalg.norm(obj[:, :2] - target_w[:, :2], dim=1)
            err = torch.where(ph == sp.APPROACH, self.pos_err, xy)
            thr = torch.where(ph == sp.APPROACH, torch.full_like(xy, 0.03),
                              torch.where(ph == sp.TRANSPORT, torch.full_like(xy, 0.02), torch.full_like(xy, 0.008)))
            watched = (ph == sp.TRANSPORT) | (ph == sp.ALIGN)  # not APPROACH: see the docstring
            new = ph != self._stall_phase
            self._stall_phase = ph.clone()
            self._stall_best = torch.where(new, torch.full_like(err, float("inf")), self._stall_best)
            self._stall_t = torch.where(new, torch.zeros_like(self._stall_t), self._stall_t)
            improved = err < self._stall_best - 0.001
            self._stall_best = torch.where(improved, err, self._stall_best)
            self._stall_t = torch.where(improved, torch.zeros_like(self._stall_t), self._stall_t + self.dt)
            go = watched & (self._stall_t >= self.stall_window_s) & (err < thr) & (self.t_phase > self.stall_window_s)
            if go.any():
                self.t_phase[go] = 1.0e3  # the parent's own time-out branch advances this step
                self.stall_exits[go.nonzero(as_tuple=True)[0], ph[go]] += 1

        def step(self, target_w, start_gate=None, carry_gate=None):
            lifting = self._lifting_first()
            if lifting.any():
                if self.ready_hold_clock:  # READY's clock does not run while arm_lift is still coming up
                    self.t_phase[lifting] -= self.dt
                self.t_lift_first[lifting] += self.dt
            if self.ready_flex_budget_s is not None:
                done_lift = self._was_lifting & ~lifting & (self.phase == sp.READY)
                if done_lift.any():  # READY's remaining budget for the flex joints
                    self.t_phase[done_lift] = torch.clamp(self.t_phase[done_lift],
                                                          min=2.5 * self.timeout_scale - self.ready_flex_budget_s)
            self._was_lifting = lifting
            self._stall(target_w)
            arm_action, grip_close = self._step_rr(target_w, start_gate, carry_gate)
            return self._shape(arm_action, lifting), grip_close

        def _shape(self, arm_action, lifting=None):
            """Final arm target -> action, through lift-first READY, the LOWER softening, the command rate
            limit and the EMA inversion."""
            if self.ema_alpha is None and self.cmd_max_step is None and self.lower_max_joint_step is None \
                    and not self.lower_hold_at_rest and (lifting is None or not lifting.any()):
                return arm_action
            q_des = decode_from_limits(arm_action, self.lo, self.hi)
            prev = self.robot.data.joint_pos_target.torch[:, self.joint_ids]
            if lifting is not None and lifting.any():
                held = prev.clone()
                held[:, 0] = q_des[:, 0]                       # only arm_lift moves
                q_des = torch.where(lifting[:, None], held, q_des)
            lower = (self.phase == sp.LOWER) & ~self.rr.engaged
            if self.lower_max_joint_step is not None and lower.any():
                soft = rate_limit(q_des, prev, torch.full_like(prev, self.lower_max_joint_step))
                q_des = torch.where(lower[:, None], soft, q_des)
            if self.lower_hold_at_rest and lower.any():
                at_rest = lower & (self.obj.data.root_pos_w.torch[:, 2] < self.rest_z + 0.003)
                q_des = torch.where(at_rest[:, None], prev, q_des)
            if self.cmd_max_step is not None:
                q_des = rate_limit(q_des, prev, self.cmd_max_step)
            q_des = torch.maximum(torch.minimum(q_des, self.hi), self.lo)
            eng = self.rr.engaged
            self.q_cmd = torch.where(eng[:, None], self.q_cmd, q_des)  # no wind-up beyond what is sent
            if self.ema_alpha is not None:
                prev_applied = getattr(self.arm_term, "_prev_applied_actions", prev)
                q_des = ema_inverse(q_des, prev_applied, self.ema_alpha)
            return encode_to_limits(q_des, self.lo, self.hi)

        def _step_rr(self, target_w, start_gate=None, carry_gate=None):
            arm_action, grip_close = super().step(target_w, start_gate, carry_gate)
            newly = (self.phase == sp.RELEASE) & ~self.rr.engaged
            if newly.any():
                self.rr.engage(newly, self.q_cmd)
            eng = self.rr.engaged
            if not eng.any():
                return arm_action, grip_close
            q = self.robot.data.joint_pos.torch[:, self.joint_ids]
            span, dist, pos, force = self._rr_signals()
            q_t, opened = self.rr.step(q, span, dist, pos, contact_force=force, target_pos=target_w)
            q_t = torch.maximum(torch.minimum(q_t, self.hi), self.lo)
            self.q_cmd = torch.where(eng[:, None], q_t, self.q_cmd)
            rr_action = 2.0 * (q_t - self.lo) / (self.hi - self.lo) - 1.0
            arm_action = torch.where(eng[:, None], rr_action, arm_action)
            grip_close = torch.where(eng, ~opened, grip_close)
            return arm_action, grip_close

    _SCRIPTED_CLS = ScriptedPickPlaceReleaseRetreat
    return _SCRIPTED_CLS


def __getattr__(name):
    if name == "ScriptedPickPlaceReleaseRetreat":
        return _scripted_class()
    raise AttributeError(name)


__all__ = ["decode_from_limits", "ema_alpha_from_cfg", "ema_inverse", "encode_to_limits", "rate_limit",
           "ARM_JOINT_ORDER", "CONFIRM_CLEARANCE", "CONFIRM_RELEASE", "FAIL_NAMES", "HOLD", "OPEN", "PLACE",
           "RETREAT", "STATE_NAMES", "ReleaseRetreatCfg", "ReleaseRetreatController", "box_distance",
           "quat_xyzw_to_matrix"]
