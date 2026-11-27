# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""A time-aware scripted Grasp reference for the speed-limited Physical-v1 / v1.1 plants.

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Pre-registered in
the internal DEV02-REFS plan (its rules bind this module). The purpose is a
COMPLIANT reference trajectory, not success.

:class:`TimeAwareGrasp` IS :class:`~hsrlab.controllers.time_aware_pickplace.TimeAwarePickPlace` (a subclass:
same IK, waypoints, synchronized lag-compensated segments, servo model with the v1 / v1.1 lift gain, approach
FK clearance + lift-only via point, pre-grasp correction, pre-close, proprioceptive close, rate guard and
encoding), with its phase sequence cut after LIFT:

    approach -> pre_grasp -> descend -> close -> lift -> HOLD (gripper closed, arm at the lift waypoint)

* **Lift height.** The old Grasp reference (``validation.scripted_pickplace`` variant ``lift_high``, used by the
  validator's phase ``GraspDriver``) carries the cube to world z = :data:`LIFT_Z_WORLD` (1.20 m). Here the
  grasp point is raised by ``LIFT_Z_WORLD - rest_z`` (0.575 m), CLIPPED TO REACHABILITY (:func:`clip_lift`):
  the highest raise -- arm_lift first, then continuation with arm_lift pinned (:func:`clip_lift`) -- whose
  held-orientation IK fits the grasp point within
  :data:`REACH_POS_TOL` without tilting the palm more than :data:`REACH_TILT_SLACK` beyond its tilt at the grasp
  (the arm_lift range ends first; above it the IK would tilt the hand to gain height). [Dev fix, seed 101: the
  first definition, an ABSOLUTE tilt <= 0.2 rad, was inconsistent with the grasp waypoints the PickPlace IK
  accepts (palm tilt 0.17-0.82 rad there), so the bisection returned a zero raise on 13/16 trials -- a
  degenerate, not a clipped, lift. The first solver, a bisection of independent IK solves from the grasp
  seed, also stalled: at the grasp arm_lift is usually already at (or within cm of) its top, and the projected
  LM step does not leave the active bound.]
* **Clearance.** The approach line is checked (FK, table + cube, margin) exactly as in PickPlace; the lift line
  is checked against the table (the cube is in the hand). Every executed segment whose planned clearance is
  below the margin is counted (``clearance_violations``; expected 0). The lift STARTS at the grasp pose, which is
  in the margin band by design (a grasp phase), so a lift line counts only if it goes LOWER than its start while
  below the margin (:func:`lift_violates`). DESCEND / CLOSE are the grasp phases and,
  as in PickPlace, are not clearance-checked (the fingers straddle the cube by design).
* **Measured hand-table proximity.** Every step outside the grasp phases (descend, close) the controller
  evaluates the same FK hand points at the MEASURED joint positions -- the two fingertip points at the MEASURED
  finger opening (distal-link span; the model's points are the fully open hand) -- against the table top (no
  margin): a
  negative value means the modelled hand geometry is inside the table -- a geometric finger-table contact
  proxy (``table_contact_steps``). The Grasp scene has no finger contact sensors (only PickPlace adds them) and
  task configs are out of scope, so this is the minimal measurable stand-in.
* HSR-B only (the kinematic model), like the PickPlace controller.

Pure helpers are unit tested in ``tests/test_time_aware_grasp.py``.
"""

from __future__ import annotations

import torch

from .time_aware_pickplace import (
    APPROACH,
    CLOSE,
    DESCEND,
    DONE,
    IK_HOLD,
    LIFT,
    PHASE_NAMES as PP_PHASE_NAMES,
    PRE_GRASP,
    TimeAwareCfg,
    fk_chain,
    fk_grasp_point,
    hand_points,
    line_clearance,
    min_clearance,
    solve_ik,
)

LIFT_Z_WORLD = 1.20
"""Cube-centre height the old Grasp reference lifts to (``scripted_pickplace`` ``lift_high``: ``1.20 - rest_z``)."""
REACH_POS_TOL = 0.003
"""A lift waypoint is reachable when the held IK fits the grasp point within this (m) ..."""
REACH_TILT_SLACK = 0.1
"""... without tilting the palm more than this (rad) beyond its tilt at the grasp waypoint (the lift holds the
grasp orientation)."""

HOLD = DONE
"""The Grasp sequence ends in HOLD: TimeAwarePickPlace's terminal phase index, with the gripper kept closed."""
PHASE_NAMES = PP_PHASE_NAMES[:LIFT + 1] + ["transport", "place", "release", "retreat", "hold"]
"""Index-compatible with the PickPlace phases (transport..retreat are never entered); ``hold`` at :data:`DONE`."""
TIMED_PHASES = PHASE_NAMES[:LIFT + 1]
GRASP_PHASES = (DESCEND, CLOSE)
"""Phases in which the fingers are meant to be at the cube, next to the table (no table-proximity check)."""


def clip_lift(p_grasp: torch.Tensor, face: torch.Tensor, q_seed: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor,
              dz_max: torch.Tensor | float, step: float = 0.01, pos_tol: float = REACH_POS_TOL,
              tilt_slack: float = REACH_TILT_SLACK, gp_palm=None) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Highest vertical raise ``dz`` in ``[0, dz_max]`` of the grasp point ``p_grasp`` (n, 3) from the grasp
    configuration ``q_seed`` (n, 5), within ``[lo, hi]``.

    arm_lift is an exact vertical translation, so the raise is taken on it first, up to its top. Any remainder
    is then followed by continuation (``step`` m at a time, each solve seeded from the last) with the HELD IK
    (:data:`~hsrlab.controllers.time_aware_pickplace.IK_HOLD`, palm y on ``face``) and arm_lift PINNED at its
    top (``solve_ik(free=...)``: a projected LM step stalls against the active bound). It stops at the first
    height the IK does not fit within ``pos_tol`` or that tilts the palm more than ``tilt_slack`` beyond its
    tilt at the grasp. Returns ``(dz (n,), q (n, 5), pos_err (n,))``.
    """
    kw = {} if gp_palm is None else {"gp_palm": gp_palm}
    n, dev, dty = p_grasp.shape[0], p_grasp.device, p_grasp.dtype
    dmax = torch.as_tensor(dz_max, dtype=dty, device=dev).expand(n).clone().clamp(min=0.0)
    _, R0 = fk_grasp_point(q_seed, **kw)
    tilt_max = torch.acos((-R0[..., 2, 2]).clamp(-1, 1)) + tilt_slack
    q = q_seed.clone()
    d1 = torch.minimum(dmax, (hi[:, 0] - q[:, 0]).clamp(min=0.0))
    q[:, 0] = q[:, 0] + d1
    best = d1.clone()
    err = torch.zeros(n, dtype=dty, device=dev)
    live = best < dmax - 1e-9
    free = torch.tensor([0.0, 1.0, 1.0, 1.0, 1.0], dtype=dty, device=dev)
    while bool(live.any()):
        dz = torch.minimum(best + step, dmax)
        p = p_grasp.clone()
        p[:, 2] = p[:, 2] + dz
        qn, info = solve_ik(p, face, q, lo, hi, IK_HOLD, free=free, **kw)
        ok = live & (info["pos_err"] <= pos_tol) & (info["tilt"] <= tilt_max)
        q = torch.where(ok[:, None], qn, q)
        best = torch.where(ok, dz, best)
        err = torch.where(ok, info["pos_err"], err)
        live = ok & (best < dmax - 1e-9)
    return best, q, err


def approach_via_ext(q0: torch.Tensor, q1: torch.Tensor, obs, cube_pos: torch.Tensor | None, lift_top: torch.Tensor,
                     lift_steps: int = 14, extra_steps: int = 8) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """:func:`~hsrlab.controllers.time_aware_pickplace.approach_via` with two failure-path fixes (DEV02-REFS dev,
    seed 202: on 2/16 trials no lift-only via up to the GOAL's lift cleared -- the best missed by 1 mm, in the
    cube's margin window -- and approach_via then fell back to the DIRECT line, which sweeps the upper arm 7.6 cm
    into the table; measured hand-table proximity -4 cm during APPROACH):

    1. the lift-only via may also go ABOVE the goal's lift, up to ``lift_top`` (n,) (``extra_steps`` levels), the
       lowest clearing via still preferred;
    2. if still nothing clears, the candidate (direct line or via) with the LARGEST clearance is taken, never
       an arbitrary one. Its clearance is returned, so a remaining shortfall is still counted.

    Identical to ``approach_via`` whenever the direct line or a via up to the goal's lift clears.
    Returns ``(via (n, 5), has_via (n,), clearance of the chosen plan (n,))``.
    """
    from .time_aware_pickplace import line_clearance as lc

    clr_direct = lc(q0, q1, obs, cube_pos)
    top = torch.maximum(q0[:, 0], q1[:, 0])
    hi = torch.maximum(top, lift_top)
    levels = [q0[:, 0] + f * (top - q0[:, 0]) for f in torch.linspace(1.0 / lift_steps, 1.0, lift_steps).tolist()]
    levels += [top + f * (hi - top) for f in torch.linspace(1.0 / extra_steps, 1.0, extra_steps).tolist()]
    via = q1.clone()
    found = torch.zeros_like(clr_direct, dtype=torch.bool)
    clr_via = torch.full_like(clr_direct, -1.0)
    best_v, best_c = q1.clone(), clr_direct.clone()
    for lv in levels:
        v = q0.clone()
        v[:, 0] = lv
        c = torch.minimum(lc(q0, v, obs, cube_pos), lc(v, q1, obs, cube_pos))
        take = ~found & (c >= 0)
        via = torch.where(take[:, None], v, via)
        clr_via = torch.where(take, c, clr_via)
        found |= take
        better = c > best_c
        best_v = torch.where(better[:, None], v, best_v)
        best_c = torch.where(better, c, best_c)
    blocked = clr_direct < 0
    # blocked and found: the lowest clearing via; blocked, none found: the best candidate (maybe the direct line)
    use_best = blocked & ~found
    via = torch.where(use_best[:, None], best_v, via)
    clr = torch.where(blocked, torch.where(found, clr_via, best_c), clr_direct)
    has_via = blocked & ~(use_best & (best_c <= clr_direct))
    via = torch.where(has_via[:, None], via, q1)
    return via, has_via, clr


def approach_plan(q0: torch.Tensor, q1: torch.Tensor, obs, cube_pos: torch.Tensor | None, lift_top: torch.Tensor,
                  levels: int = 12):
    """The Grasp reference's approach: a plan whose every segment clears the FK margin, or none.

    1. :func:`approach_via_ext` (direct line, or one lift-only via point; identical to it whenever it clears);
    2. if that still does not clear (DEV02-REFS gate pass 1: 4 held-out trials executed a best-but-sub-margin
       approach), a THREE-leg plan at a lift level ``L`` (lowest first, from the higher of the two lifts up to
       ``lift_top``): lift-only ``q0 -> v`` (q0 at L), the arm move ``v -> w`` at L (q1 at L), then the lift-only
       descent ``w -> q1``. Every leg is FK-checked;
    3. otherwise ``feasible`` is False: the caller must NOT execute any of it.

    Returns ``(via (n, 5), has_via (n,), w (n, 5), three_leg (n,), clearance (n,), feasible (n,))``; for a
    two-leg plan ``w == q1``.
    """
    from .time_aware_pickplace import line_clearance as lc

    via, has_via, clr = approach_via_ext(q0, q1, obs, cube_pos, lift_top)
    w = q1.clone()
    three = torch.zeros_like(has_via)
    need = clr < 0
    if bool(need.any()):
        top = torch.maximum(q0[:, 0], q1[:, 0])
        hi = torch.maximum(top, lift_top)
        found = torch.zeros_like(need)
        for f in torch.linspace(0.0, 1.0, levels).tolist():
            lv = top + f * (hi - top)
            v, ww = q0.clone(), q1.clone()
            v[:, 0], ww[:, 0] = lv, lv
            c = torch.minimum(torch.minimum(lc(q0, v, obs, cube_pos), lc(v, ww, obs, cube_pos)),
                              lc(ww, q1, obs, cube_pos))
            take = need & ~found & (c >= 0)
            via = torch.where(take[:, None], v, via)
            w = torch.where(take[:, None], ww, w)
            clr = torch.where(take, c, clr)
            found |= take
        three = found
        has_via = has_via | found
    return via, has_via, w, three, clr, clr >= 0


OPEN_SPAN = 0.18
"""Distal-link span of the fully open hand, the opening
:data:`~hsrlab.controllers.time_aware_pickplace.HAND_POINTS_PALM` models (fingertip points at palm y = +/-0.09)."""


def lift_violates(clr_line: torch.Tensor, clr_start: torch.Tensor, tol: float = 1e-4) -> torch.Tensor:
    """A lift line accepted below the margin: its clearance is negative AND lower than at its start (the grasp
    pose, which sits in the margin band by design)."""
    return clr_line < torch.minimum(clr_start, torch.zeros_like(clr_start)) - tol


def table_proximity(q: torch.Tensor, obs, span: torch.Tensor | None = None) -> torch.Tensor:
    """(n,) smallest height of the FK hand points (with their radii) above the table top, NO margin, at joint
    positions ``q`` (n, 5); the two fingertip points are moved to the finger opening ``span`` (n,) (measured
    distal-link distance; default: fully open). Negative = the modelled hand is inside the table (contact proxy)."""
    from dataclasses import replace

    pts = hand_points(q)
    if span is not None:
        # fingertip points (last two) sit at palm y = +/-0.09 open: pull them toward the palm axis with the span
        f = fk_chain(q)
        s = (span / OPEN_SPAN).clamp(0.0, 1.0)[:, None]
        y = f["palm_rot"][..., :, 1]                                   # palm y axis, base frame
        for k, sgn in ((-2, 1.0), (-1, -1.0)):
            pts[:, k] = pts[:, k] - sgn * 0.09 * (1.0 - s) * y
    return min_clearance(pts[:, None], replace(obs, margin=0.0))


# ------------------------------------------------------------------------------------------------
# Integration (needs Isaac; resolved lazily)
# ------------------------------------------------------------------------------------------------
_GRASP_CLS = None


def _time_aware_grasp_class():
    global _GRASP_CLS
    if _GRASP_CLS is not None:
        return _GRASP_CLS

    from .time_aware_pickplace import _time_aware_class

    Base = _time_aware_class()

    class TimeAwareGrasp(Base):
        """Planned Grasp (TimeAwarePickPlace through LIFT, then HOLD). ``step(target_w=None) -> (arm, close)``."""

        names = PHASE_NAMES

        def __init__(self, env, rest_z: float, cfg: TimeAwareCfg | None = None, object_half_extent: float = 0.025,
                     lift_z_world: float = LIFT_Z_WORLD):
            self.lift_z_world = lift_z_world
            super().__init__(env, rest_z, cfg, object_half_extent)

        # ------------------------------------------------------------------ state
        def reset_all(self):
            n, dev = self.n, self.dev
            self.lift_dz = torch.zeros(n, device=dev)
            self.lift_dz_wanted = torch.zeros(n, device=dev)
            self.lift_clearance = torch.full((n,), float("nan"), device=dev)
            self.clearance_violations = torch.zeros(n, dtype=torch.long, device=dev)
            self.table_contact_steps = torch.zeros(n, dtype=torch.long, device=dev)
            self.table_proximity_min = torch.full((n,), float("inf"), device=dev)
            self.table_contact_by_phase = torch.zeros(n, len(PHASE_NAMES), dtype=torch.long, device=dev)
            self.obj_home_w = self.obj.data.root_pos_w.torch.clone()
            self.infeasible = torch.zeros(n, dtype=torch.bool, device=dev)
            self.three_leg = torch.zeros(n, dtype=torch.bool, device=dev)
            self.leg_pending = torch.zeros(n, dtype=torch.bool, device=dev)
            self.leg_w = torch.zeros(n, 5, device=dev)
            super().reset_all()
            # an infeasible approach is never executed (held instead), so it is not a violation
            self.clearance_violations += ((self.approach_clearance < 0) & ~self.infeasible).long()
            # the pre-grasp waypoint alone (diagnostic: a blocked approach whose END is inside the margin)
            q_goal = torch.where(self.has_via[:, None], self.via_goal, self.goal)
            p_b0, R_b = self._base_pose()
            obj_b = self._to_base(self.obj.data.root_pos_w.torch, p_b0, R_b)
            self.approach_goal_clearance = min_clearance(hand_points(q_goal)[:, None], self.obs, obj_b)

        def _approach_via(self, q0, q1, cube_pos):
            """The approach plan (:func:`approach_plan`): the second via point of a three-leg plan and the
            feasibility are kept for :meth:`_enter_approach` / :meth:`_initial_plan`."""
            _, qhi = self._q_limits()
            via, has_via, w, three, clr, ok = approach_plan(q0, q1, self.obs, cube_pos, qhi[:, 0])
            self._plan_w, self._plan_three, self._plan_ok = w, three, ok
            return via, has_via, clr

        def _candidate_penalty(self, q, p_des):
            """Pre-grasp candidates whose waypoint itself is inside the FK clearance margin (table + cube) are
            ranked last (+1000): no approach to them can clear. Changes nothing when the best one clears."""
            n, m = q.shape[0], q.shape[1]
            cube = p_des - torch.tensor([0.0, 0.0, self.cfg.above], device=p_des.device)
            c = min_clearance(hand_points(q.reshape(-1, 5))[:, None], self.obs, cube.repeat_interleave(m, 0))
            return 1000.0 * (c.reshape(n, m) < 0).float()

        def _enter_approach(self, m):
            """TimeAwarePickPlace's approach entry, plus the three-leg plan's middle via point, and NO motion at
            all when no compliant approach exists (the trial is then infeasible for the reference: HOLD, open)."""
            super()._enter_approach(m)
            three, ok, w = self._plan_three & m, self._plan_ok | ~m, self._plan_w
            if three.any():
                b = three.nonzero(as_tuple=True)[0]
                via_q = self.goal[b]                     # the segment just started goes to the first via
                extra = (self._seg_time(via_q, w[b], b)[1] + self._seg_time(w[b], self.via_goal[b], b)[1]
                         - self._seg_time(via_q, self.via_goal[b], b)[1])
                T = torch.zeros(self.n, device=self.dev)
                T[b] = extra
                self._add_planned(three, APPROACH, T)
                self.leg_w = torch.where(three[:, None], w, self.leg_w)
                self.leg_pending |= three
                self.three_leg |= three
            bad = m & ~ok
            if bad.any():
                self.infeasible |= bad
                self.has_via &= ~bad
                self.leg_pending &= ~bad
                self._start_segment(bad, self.q_t.clone())        # hold the current target: nothing executed
                self._enter(bad, HOLD, 0.0)

        def _lift_raise(self):
            """Requested raise of the grasp point: the cube from its rest height to ``lift_z_world``."""
            return torch.full((self.n,), self.lift_z_world - self.rest_z, device=self.dev)

        # ------------------------------------------------------------------ the reset-time plan (through LIFT)
        def _initial_plan(self):
            c, dz = self.cfg, lambda v: torch.tensor([0.0, 0.0, v], device=self.dev)  # noqa: E731
            p_b0, R_b = self._base_pose()
            obj_b = self._to_base(self.obj.data.root_pos_w.torch, p_b0, R_b)
            q0 = self.robot.data.joint_pos.torch[:, self.joint_ids]
            q_above, face, _, _ = self._ik_best_face(obj_b + dz(c.above), self._cube_faces_base(R_b), q0)
            q_grasp, _, _ = self._ik(obj_b + dz(c.grasp_dz), face, q_above, False)
            qlo, qhi = self._q_limits()
            _, q_lift, _ = clip_lift(obj_b + dz(c.grasp_dz), face, q_grasp, qlo, qhi, self._lift_raise())
            via, has_via, _ = self._approach_via(q0, q_above, obj_b)
            w, three = self._plan_w, self._plan_three
            pl = self.planned
            pl[:, APPROACH] = torch.where(has_via, self._seg_time(q0, via)[1] + self._seg_time(via, q_above)[1],
                                          self._seg_time(q0, q_above)[1])
            pl[:, APPROACH] = torch.where(three, self._seg_time(q0, via)[1] + self._seg_time(via, w)[1]
                                          + self._seg_time(w, q_above)[1], pl[:, APPROACH])
            pl[:, PRE_GRASP] = 0.0
            pl[:, DESCEND] = self._seg_time(q_above, q_grasp)[1]
            pl[:, CLOSE] = c.close_time_s - c.pre_close_s
            pl[:, LIFT] = self._seg_time(q_grasp, q_lift)[1]
            self.plan_total = pl[:, :LIFT + 1].sum(-1)

        # ------------------------------------------------------------------ phase entries
        def _enter_lift(self, m):
            """As TimeAwarePickPlace._enter_lift (hold the closing palm yaw, IK_HOLD), but to the clipped
            ``lift_high`` raise; the lift line is FK-checked against the table."""
            gp_w, R_w = self._gp_world()
            _, R_b = self._base_pose()
            y = torch.einsum("nji,nj->ni", R_b, R_w[:, :, 1])
            self.face = torch.where(m[:, None], y, self.face)
            qlo, qhi = self._q_limits()
            want = self._lift_raise()
            dz, q_goal, perr = clip_lift(self.p_goal, self.face, self.goal, qlo, qhi, want)
            p = self.p_goal.clone()
            p[:, 2] = p[:, 2] + dz
            q_from = self.goal
            clr = line_clearance(q_from, q_goal, self.obs, None)
            clr0 = line_clearance(q_from, q_from, self.obs, None)
            self.lift_clearance = torch.where(m, clr, self.lift_clearance)
            self.clearance_violations += (m & lift_violates(clr, clr0)).long()
            self.lift_dz = torch.where(m, dz, self.lift_dz)
            self.lift_dz_wanted = torch.where(m, want, self.lift_dz_wanted)
            self.p_goal = torch.where(m[:, None], p, self.p_goal)
            self.ik_pos_err[:, LIFT] = torch.where(m, perr, self.ik_pos_err[:, LIFT])
            self._enter(m, LIFT, self._start_segment(m, q_goal))

        def _enter_transport(self, m):
            """LIFT is over: HOLD (no transport in Grasp)."""
            self._enter(m, HOLD, 0.0)

        # ------------------------------------------------------------------ step
        def step(self, target_w: torch.Tensor | None = None):
            from hsrlab.mdp.rewards import _pad_positions

            q = self.robot.data.joint_pos.torch[:, self.joint_ids]
            left, right = _pad_positions(self.env, None)
            prox = table_proximity(q, self.obs, torch.linalg.norm(left - right, dim=1))
            outside = (self.phase != DESCEND) & (self.phase != CLOSE)
            self.table_proximity_min = torch.where(outside, torch.minimum(self.table_proximity_min, prox),
                                                   self.table_proximity_min)
            self.table_contact_steps += (outside & (prox < 0)).long()
            ar = torch.arange(self.n, device=self.dev)
            self.table_contact_by_phase[ar, self.phase] += (outside & (prox < 0)).long()
            # three-leg approach: the middle via point once the first leg is done (the base then runs via -> goal)
            nxt = (self.phase == APPROACH) & self.leg_pending & self._seg_done()
            if nxt.any():
                self.leg_pending &= ~nxt
                self._start_segment(nxt, self.leg_w)
            arm, close = super().step(self.obj_home_w if target_w is None else target_w)
            return arm, close | ((self.phase == HOLD) & ~self.infeasible)

        # ------------------------------------------------------------------ reporting
        def describe(self, i: int) -> dict:
            out = super().describe(i)
            out["last_phase"] = PHASE_NAMES[int(self.phase[i])]
            out["phases_reached"] = [PHASE_NAMES[k] for k in range(len(PHASE_NAMES)) if self.phase_reached[i, k]]
            for k in ("planned_s",):
                out[k] = {p: v for p, v in out[k].items() if p in TIMED_PHASES}
            pm = float(self.table_proximity_min[i])
            out.update({
                "lift_raise_m": round(float(self.lift_dz[i]), 4),
                "lift_raise_wanted_m": round(float(self.lift_dz_wanted[i]), 4),
                "lift_line_table_clearance_m": (None if self.lift_clearance[i].isnan()
                                                else round(float(self.lift_clearance[i]), 4)),
                "clearance_violations": int(self.clearance_violations[i]),
                "table_contact_steps": int(self.table_contact_steps[i]),
                "table_proximity_min_m": None if pm == float("inf") else round(pm, 4),
                "table_contact_steps_by_phase": {PHASE_NAMES[k]: int(c) for k, c in
                                                 enumerate(self.table_contact_by_phase[i].tolist()) if c},
                "approach_goal_clearance_m": round(float(self.approach_goal_clearance[i]), 4),
                "approach_three_leg": bool(self.three_leg[i]),
                "reference_infeasible": bool(self.infeasible[i]),
                "torso_target_coupled": bool(self.torso_target_coupled),
            })
            return out

    _GRASP_CLS = TimeAwareGrasp
    return _GRASP_CLS


def __getattr__(name):
    if name == "TimeAwareGrasp":
        return _time_aware_grasp_class()
    raise AttributeError(name)


__all__ = ["GRASP_PHASES", "HOLD", "LIFT_Z_WORLD", "OPEN_SPAN", "PHASE_NAMES", "REACH_POS_TOL", "REACH_TILT_SLACK",
           "TIMED_PHASES", "approach_plan", "approach_via_ext", "clip_lift", "lift_violates", "table_proximity"]
