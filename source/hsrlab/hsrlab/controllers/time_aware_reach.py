# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""A time-aware scripted Reach reference for the speed-limited Physical-v1 / v1.1 plants.

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Pre-registered in
the internal DEV02-REFS plan (its rules bind this module). The purpose is a
COMPLIANT reference trajectory (every commanded joint rate <= 90 % of its Physical-v1 limit), not success.

Built from the DEV02-CTRL machinery of :mod:`hsrlab.controllers.time_aware_pickplace` (imported, not copied):

* **Scored point.** HSR-Reach scores the ``ee_frame`` target (hand_palm_link: :data:`REACH_POINT_PALM` = the
  palm origin) against the ``ee_pose`` command. The command is expressed in the robot ROOT frame
  (``odom_root_link``, welded to the env origin: ``hsrlab.mdp.rewards._desired_pose_w``); the planner works in
  ``base_link``, so the command is taken root -> world -> base every step.
* **IK once per command** (:func:`reach_ik`): position only (the task has no orientation term), on the pure-torch
  HSR-B chain, from the current posture and the hand-down ready seeds; the candidate with the shortest
  synchronized move (at 90 % of each limit) among the exact fits is kept.
* **One synchronized, acceleration-limited, lag-compensated trapezoid** to that configuration
  (:func:`~hsrlab.controllers.time_aware_pickplace.plan_segment`, planned in TARGET space with the plant's
  servo model -- the arm_lift gain is 0.889 on Physical-v1 and 1.0 on v1.1, selected automatically from the
  action manager; :func:`~hsrlab.controllers.time_aware_pickplace.torso_target_coupled`).
* **FK clearance** of the planned joint line. The Reach scene has NO table (ground, light, robot); the only
  obstacle is the ground plane, checked as an infinite "table" at the floor (+ margin). When the direct line
  does not clear, the lowest lift-only via point is used
  (:func:`~hsrlab.controllers.time_aware_pickplace.approach_via`). Every accepted plan whose clearance is still
  below the margin is COUNTED (``clearance_violations``; expected 0).
* **Replan** when the command changes (Play ids: resampling 1e6 s, i.e. never within an episode).
* At arrival, the static joint offset (gravity, the lift's residual) is re-measured and, if the palm is more
  than ``reach_tol`` off the command, the same joint waypoint is re-targeted with it -- the PickPlace
  pre-grasp correction, budgeted (``max_corrections``). Then HOLD at the goal.
* The per-step rate guard and the encoding (EMA inverse when the task's arm term is an EMA; the plain
  rescale-to-limits otherwise -- Reach's own term) are the PickPlace controller's
  (``TimeAwarePickPlace._guard_and_encode``). The gripper, if the task's action set has one, is held open.

The planning helpers are pure torch and unit tested in ``tests/test_time_aware_reach.py``.
"""

from __future__ import annotations

import torch

from .time_aware_pickplace import (
    IKWeights,
    Obstacles,
    TimeAwareCfg,
    approach_via,
    fk_chain,
    ready_seeds,
    segment_target_raw,
    solve_ik,
)

REACH_POINT_PALM = (0.0, 0.0, 0.0)
"""The scored point in the ``ee_frame`` (palm) frame: the frame origin itself (the reward, the success metric and
``ReachEpisodeCollector`` all read ``ee_frame.target_pos_w``)."""

IK_REACH = IKWeights(pos=10.0, tilt=0.0, yaw=1e-9)
"""Position only. Orientation is neither commanded nor scored on HSR-Reach (``reach_env_cfg.RewardsCfg``)."""

MOVE, CORRECT, HOLD = range(3)
PHASE_NAMES = ["move", "correct", "hold"]
TIMED_PHASES = PHASE_NAMES[:2]


def reach_seeds(q_from: torch.Tensor, p_des: torch.Tensor) -> torch.Tensor:
    """(n, 1 + len(FLEX_SEEDS), 5) IK seeds: the current posture, then the hand-down ready seeds (wrist roll kept)."""
    rs = ready_seeds(p_des)
    rs[..., 4] = q_from[:, None, 4]
    return torch.cat([q_from[:, None, :], rs], dim=1)


def reach_ik(p_des: torch.Tensor, q_from: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor, vlim: torch.Tensor,
             lift_headroom: float = 0.03, gp_palm=REACH_POINT_PALM) -> tuple[torch.Tensor, torch.Tensor]:
    """Position IK for the scored point at ``p_des`` (n, 3), base frame, within ``[lo, hi]`` (n, 5).

    Ranked like :func:`~hsrlab.controllers.time_aware_pickplace.candidate_score` without its orientation terms:
    synchronized move time from ``q_from`` at ``vlim`` (n, 5), + 100 s per m of position error beyond 3 mm and per
    m of arm_lift inside ``lift_headroom`` of its top. Returns ``(q (n, 5), position error (n,))``.
    """
    n = p_des.shape[0]
    seeds = reach_seeds(q_from, p_des)
    m = seeds.shape[1]
    seeds = torch.maximum(torch.minimum(seeds, hi[:, None]), lo[:, None]).reshape(-1, 5)
    face = torch.zeros(n * m, 3, dtype=p_des.dtype, device=p_des.device)
    face[:, 0] = 1.0
    q, info = solve_ik(p_des.repeat_interleave(m, 0), face, seeds, lo.repeat_interleave(m, 0),
                       hi.repeat_interleave(m, 0), IK_REACH, gp_palm=gp_palm)
    q = q.reshape(n, m, 5)
    perr = info["pos_err"].reshape(n, m)
    t_move = ((q - q_from[:, None, :]).abs() / vlim[:, None, :]).amax(-1)
    score = (t_move + 100.0 * (perr - 0.003).clamp(min=0)
             + 100.0 * (q[..., 0] - (hi[:, None, 0] - lift_headroom)).clamp(min=0))
    best = score.argmin(-1)
    ar = torch.arange(n, device=p_des.device)
    return q[ar, best], perr[ar, best]


def floor_obstacles(floor_z_base: float, margin: float = 0.015) -> Obstacles:
    """The Reach scene's only obstacle, the ground plane, as an unbounded "table" top at ``floor_z_base``."""
    return Obstacles(table_x=(-1e3, 1e3), table_y=(-1e3, 1e3), table_top=floor_z_base, margin=margin)


def command_changed(prev: torch.Tensor, cmd: torch.Tensor, tol: float = 1e-5) -> torch.Tensor:
    """(n,) True where the commanded position moved by more than ``tol`` (m) since the last plan."""
    return torch.linalg.norm(cmd - prev, dim=-1) > tol


def palm_point(q: torch.Tensor) -> torch.Tensor:
    """The scored point (palm origin) for joint positions ``q`` (..., 5), base frame."""
    return fk_chain(q)["palm_pos"]


# ------------------------------------------------------------------------------------------------
# Integration (needs Isaac; resolved lazily)
# ------------------------------------------------------------------------------------------------
_REACH_CLS = None


def _time_aware_reach_class():
    global _REACH_CLS
    if _REACH_CLS is not None:
        return _REACH_CLS

    from isaaclab.utils.math import quat_apply

    from hsrlab.validation.scripted_pickplace import _ee_parent_body_from_scene

    from .time_aware_pickplace import _time_aware_class

    Base = _time_aware_class()

    class TimeAwareReach(Base):
        """Planned Reach for Physical-v1 / v1.1. ``step() -> arm action`` (plus an open gripper column if the
        task has a gripper term: :attr:`has_gripper`).

        Reuses the PickPlace controller's joint model, segment machinery, rate guard and encoding; only the
        phase logic (move -> correct -> hold, replan on a new command) is its own.
        """

        names = PHASE_NAMES

        def __init__(self, env, cfg: TimeAwareCfg | None = None, command_name: str = "ee_pose",
                     reach_tol: float = 0.004):
            # Deliberately not Base.__init__: Reach has no object, no table and (usually) no gripper.
            self.env, self.cfg = env, cfg or TimeAwareCfg()
            self.dev, self.n, self.dt = env.device, env.num_envs, float(env.step_dt)
            self.robot = env.scene["robot"]
            self.command_name, self.reach_tol = command_name, reach_tol
            if _ee_parent_body_from_scene(env) != "wrist_roll_link":
                raise NotImplementedError("the time-aware planner's kinematic model is HSR-B (hsrb4s) only")
            self._init_joint_model()
            self.has_gripper = "gripper_action" in env.action_manager.active_terms
            self.gp_palm = torch.tensor(REACH_POINT_PALM, device=self.dev)
            p_b0, _ = self._base_pose()
            # the ground plane (world z = env origin z) in base_link coordinates (base_link is not rotated)
            floor_b = float((self.env.scene.env_origins[:, 2] - p_b0[:, 2]).mean())
            self.obs = floor_obstacles(floor_b)
            self.reset_all()

        # ------------------------------------------------------------------ state
        def reset_all(self):
            n, dev, P = self.n, self.dev, len(PHASE_NAMES)
            z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=dev)  # noqa: E731
            self.phase = torch.full((n,), MOVE, dtype=torch.long, device=dev)
            self.phase_reached = z(n, P, dt=torch.bool)
            self.t_phase = z(n)
            self.planned = z(n, P)
            self.planned_entry = z(n, P)
            self.actual = z(n, P)
            self.timed_out = z(n, P, dt=torch.bool)
            self.corrections = z(n, P, dt=torch.long)
            self.goal = z(n, 5)
            self.p_goal = z(n, 3)
            self.offset = z(n, 5)
            self.has_via = z(n, dt=torch.bool)
            self.via_used = z(n, dt=torch.bool)
            self.via_goal = z(n, 5)
            self.plan_clearance = torch.full((n,), float("inf"), device=dev)
            self.clearance_violations = z(n, dt=torch.long)
            self.replans = z(n, dt=torch.long)
            self.ik_pos_err = z(n)
            self.fk_err = z(n)
            self.final_err = torch.full((n,), float("nan"), device=dev)
            self.guard_clips = z(n, dt=torch.long)
            self.guard_by_phase = z(n, P, dt=torch.long)
            self.q_t = self.robot.data.joint_pos_target.torch[:, self.joint_ids].clone()
            self.k_seg = z(n, dt=torch.long)
            self._seg_q0 = self.q_t.clone()
            self._seg_dq = z(n, 5)
            self._seg_law = torch.ones(n, 5, 1, device=dev)
            self._seg_steps = z(n, dt=torch.long)
            self.cmd_root = torch.full((n, 3), float("nan"), device=dev)
            self.plan_total = z(n)
            self._plan(torch.ones(n, dtype=torch.bool, device=dev), self._command_root(), initial=True)

        # ------------------------------------------------------------------ frames
        def _command_root(self):
            return self.env.command_manager.get_command(self.command_name)[:, :3].clone()

        def _command_base(self, cmd_root):
            r = self.robot
            p_w = r.data.root_pos_w.torch + quat_apply(r.data.root_quat_w.torch, cmd_root)
            p_b0, R_b = self._base_pose()
            return self._to_base(p_w, p_b0, R_b)

        # ------------------------------------------------------------------ planning
        def _plan(self, m, cmd_root, initial: bool = False):
            """(Re)plan the move to the command for envs ``m``: IK, FK clearance (+ via), one segment."""
            if not m.any():
                return
            self.cmd_root = torch.where(m[:, None], cmd_root, self.cmd_root)
            p = self._command_base(cmd_root)
            q_now = self.robot.data.joint_pos.torch[:, self.joint_ids]
            qlo, qhi = self._q_limits()
            q_goal, perr = reach_ik(p, q_now, qlo, qhi, self.cfg.vel_frac * self.vmax * self.gain,
                                    self.cfg.lift_headroom)
            via, has_via, clr = approach_via(q_now, q_goal, self.obs)
            self.p_goal = torch.where(m[:, None], p, self.p_goal)
            self.ik_pos_err = torch.where(m, perr, self.ik_pos_err)
            self.plan_clearance = torch.where(m, torch.minimum(self.plan_clearance, clr), self.plan_clearance)
            self.clearance_violations += (m & (clr < 0)).long()
            blocked = m & has_via
            self.via_goal = torch.where(blocked[:, None], q_goal, self.via_goal)
            self.has_via = torch.where(m, blocked, self.has_via)
            self.via_used |= blocked
            T = self._start_segment(m, torch.where(blocked[:, None], via, q_goal))
            if blocked.any():
                b = blocked.nonzero(as_tuple=True)[0]
                T[b] = T[b] + self._seg_time(via[b], q_goal[b], b)[1]
            if not initial:
                self.replans += m.long()
            else:
                self.planned[:, MOVE] = T
                self.plan_total = T.clone()
            self.corrections[m] = 0
            self._enter(m, MOVE, T)

        def _palm_b(self):
            gp_w, _ = self._gp_world()
            p_b0, R_b = self._base_pose()
            return self._to_base(gp_w, p_b0, R_b)

        # ------------------------------------------------------------------ step
        def step(self) -> torch.Tensor:
            c, dt = self.cfg, self.dt
            ar = torch.arange(self.n, device=self.dev)
            q = self.robot.data.joint_pos.torch[:, self.joint_ids]
            palm_b = self._palm_b()
            self.fk_err = torch.maximum(self.fk_err, torch.linalg.norm(palm_point(q) - palm_b, dim=-1))
            cmd = self._command_root()
            changed = command_changed(self.cmd_root, cmd)
            if changed.any():
                self._plan(changed, cmd)

            self.t_phase += dt
            ph = self.phase.clone()
            live = ph < HOLD
            self.actual[ar[live], ph[live]] += dt
            over = self.t_phase > self._timeout(ph.clamp(max=CORRECT))
            done = self._seg_done()
            arrived = self._arrived(q)
            ended = arrived | (done & over)
            err = torch.linalg.norm(self.p_goal - palm_b, dim=-1)

            via_next = (ph == MOVE) & self.has_via & done
            if via_next.any():
                self.has_via &= ~via_next
                self._start_segment(via_next, self.via_goal)
            m = (((ph == MOVE) & ~via_next & ~self.has_via) | (ph == CORRECT)) & ended
            if m.any():
                self.timed_out[m & ~arrived, ph[m & ~arrived]] = True
                self._update_offset(m, q)
                fix = m & (err > self.reach_tol) & (self.corrections[:, CORRECT] < c.max_corrections)
                if fix.any():
                    self.corrections[fix, CORRECT] += 1
                    first = fix & (ph == MOVE)
                    self._enter(first, CORRECT, 0.0)
                    self._add_planned(fix, CORRECT, self._start_segment(fix, self.goal.clone()))
                hold = m & ~fix
                if hold.any():
                    self._enter(hold, HOLD, 0.0)
            self.final_err = err

            self.k_seg += 1
            q_t = segment_target_raw(self._seg_q0, self._seg_dq, self._seg_law, self._seg_steps, self.k_seg)
            arm = self._guard_and_encode(q_t, ar)
            if self.has_gripper:
                arm = torch.cat([arm, torch.ones(self.n, 1, device=self.dev)], dim=1)   # open
            return arm

        # ------------------------------------------------------------------ reporting
        def describe(self, i: int) -> dict:
            P = len(PHASE_NAMES)
            seen = [k for k in range(HOLD) if self.phase_reached[i, k]]
            return {
                "last_phase": PHASE_NAMES[int(self.phase[i])],
                "phases_reached": [PHASE_NAMES[k] for k in range(P) if self.phase_reached[i, k]],
                "planned_s": {PHASE_NAMES[k]: round(float(self.planned[i, k]), 3) for k in range(HOLD)},
                "planned_at_entry_s": {PHASE_NAMES[k]: round(float(self.planned_entry[i, k]), 3) for k in seen},
                "actual_s": {PHASE_NAMES[k]: round(float(self.actual[i, k]), 3) for k in seen},
                "phase_timeouts": [PHASE_NAMES[k] for k in range(HOLD) if self.timed_out[i, k]],
                "corrections": {PHASE_NAMES[k]: int(self.corrections[i, k]) for k in range(P)
                                if int(self.corrections[i, k])},
                "planned_total_s": round(float(self.plan_total[i]), 3),
                "approach_line_clearance_m": round(float(self.plan_clearance[i]), 4),
                "approach_via_point": bool(self.via_used[i]),
                "clearance_violations": int(self.clearance_violations[i]),
                "clearance_obstacle": "ground plane (Reach has no table)",
                "replans": int(self.replans[i]),
                "ik_pos_err_m": round(float(self.ik_pos_err[i]), 4),
                "palm_err_last_m": round(float(self.final_err[i]), 4),
                "lift_offset_m": round(float(self.offset[i, 0]), 4),
                "fk_model_err_max_m": round(float(self.fk_err[i]), 5),
                "rate_guard_clips": int(self.guard_clips[i]),
                "rate_guard_clips_by_phase": {PHASE_NAMES[k]: int(self.guard_by_phase[i, k]) for k in range(P)
                                              if int(self.guard_by_phase[i, k])},
                "tau_s": [round(float(v), 3) for v in self.tau[i]],
                "gain": [round(float(v), 3) for v in self.gain[i]],
                "torso_target_coupled": bool(self.torso_target_coupled),
            }

    _REACH_CLS = TimeAwareReach
    return _REACH_CLS


def __getattr__(name):
    if name == "TimeAwareReach":
        return _time_aware_reach_class()
    raise AttributeError(name)


__all__ = ["CORRECT", "HOLD", "IK_REACH", "MOVE", "PHASE_NAMES", "REACH_POINT_PALM", "TIMED_PHASES",
           "command_changed", "floor_obstacles", "palm_point", "reach_ik", "reach_seeds"]
