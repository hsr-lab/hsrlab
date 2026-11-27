# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""A time-aware scripted PickPlace controller for the speed-limited Physical-v1 plant.

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Pre-registered in
the internal DEV02-CTRL plan (its rules bind this module).

The v0 phase controller (``hsrlab.validation.scripted_pickplace``, untouched) steers a grasp point with
damped-least-squares IK every step and leaves each phase on a convergence test or a FIXED fall-back.
On Physical-v1 (arm_lift 0.2 m/s, 60 Hz, EMA arm action) most of its 24 s went to waiting those
fall-backs out. This controller instead PLANS every phase:

1. **Waypoints, IK once each.** The pre-grasp, grasp, lift, carry and place configurations are solved
   once per waypoint from the object / target pose, with the v0 IK objective (grasp point position
   first; soft palm tilt toward straight down; palm y onto a cube face before the grasp, held after
   it -- the v0 weights' ratios), on the HSR-B kinematic chain of ``hsrb4s.urdf``, to convergence.
   The yaw branch (four cube faces) is the one whose motion is fastest.
2. **Synchronized, acceleration-limited, lag-compensated motion.** Between waypoints all five joints
   follow ONE normalized time law (a straight line in joint space, so they all finish together). Its
   rate is the slowest joint's at <= ``vel_frac`` (90 %) of its velocity limit and its acceleration is
   bounded (trapezoidal velocity). The arm drives are heavily over-damped position servos
   (``damping / stiffness`` = 0.45-0.47 s per joint), i.e. a first-order lag: a joint commanded on a
   plain trapezoid arrives ~1 s after the target does. The law therefore carries the target slightly
   PAST the waypoint and back (still at <= 90 % of the limit), sized so the lag model puts the joint on
   the waypoint, at rest, when the target returns to it (see :func:`lag_compensated_law`). The joint
   itself does not overshoot in the model; the commanded rate never exceeds the 90 % rate.
   arm_lift is different (measured): the torso follows it through the mimic while the EMA arm action
   never drives the torso target, so the lift settles at ~0.89 of its target with tau ~0.42 s
   (:func:`lift_servo_model`); segments are therefore planned in TARGET space, and a per-joint static
   offset (``q - gain * target``) is re-measured whenever the arm settles in free space.
3. **Obstacle-aware sequencing.** Every planned joint-space line is checked with forward kinematics
   (upper arm, wrist, palm and open fingertips, each with a link radius) against the table top and
   the cube (:func:`min_clearance`). The approach from the home pose is a single synchronized line
   when that clears; otherwise the LOWEST arm_lift-only via point from which the line clears
   (:func:`approach_via`; in practice the upper arm would otherwise pass the table's front edge).
4. **Explicit time budget.** At reset the whole episode is planned (each phase's duration), and each
   phase is re-planned once at entry with the measured state. Per phase the controller logs planned
   (reset plan), planned at entry, and actual time; every time-out is ``timeout_factor`` x the
   phase's plan at entry, never a fixed constant. Short closed-loop corrections at the pre-grasp and
   before lowering at the place are budgeted (``max_corrections`` each, each a planned segment).
5. **EMA compensation.** The arm action is an EMA filter; the controller sends ``ema_inverse`` so the
   APPLIED target equals the planned profile. A final per-step rate guard at ``guard_frac`` of the
   limit only counts and clips anything that would still exceed it (expected 0).
6. Release and retreat reuse :class:`~hsrlab.controllers.release_retreat.ReleaseRetreatController`
   with its time-outs derived from the plan.

The kinematics, the IK, the time law and the clearance check are pure torch (no Isaac) and are unit
tested in ``tests/test_time_aware_pickplace.py``. :class:`TimeAwarePickPlace` (needs Isaac) is
resolved lazily, like ``release_retreat.ScriptedPickPlaceReleaseRetreat``.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch

from .release_retreat import (
    CONFIRM_CLEARANCE,
    CONFIRM_RELEASE,
    HOLD,
    OPEN,
    PLACE as RR_PLACE,
    RETREAT as RR_RETREAT,
    ReleaseRetreatCfg,
    ReleaseRetreatController,
    box_distance,
    ema_alpha_from_cfg,
    ema_inverse,
    encode_to_limits,
)

# ------------------------------------------------------------------------------------------------
# Phases
# ------------------------------------------------------------------------------------------------
APPROACH, PRE_GRASP, DESCEND, CLOSE, LIFT, TRANSPORT, PLACE, RELEASE, RETREAT, DONE = range(10)
PHASE_NAMES = ["approach", "pre_grasp", "descend", "close", "lift", "transport", "place", "release",
               "retreat", "done"]
TIMED_PHASES = PHASE_NAMES[:-1]

ARM_JOINT_ORDER = ("arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint")

# ------------------------------------------------------------------------------------------------
# HSR-B kinematics (third_party/hsr_description/robots/hsrb4s.urdf; identical in the generated
# assets/hsr/generated/hsrb4s_hsrlab_mipj.urdf). Frame: base_link.
# ------------------------------------------------------------------------------------------------
ARM_LIFT_ORIGIN = (0.0, 0.0, 0.340)      # arm_lift_joint, prismatic +z
ARM_FLEX_ORIGIN = (0.141, 0.078, 0.0)    # arm_flex_joint, axis -y
ARM_ROLL_ORIGIN = (0.005, 0.0, 0.345)    # arm_roll_joint, axis +z
#                                          wrist_flex_joint at the roll origin, axis -y; wrist_roll +z
PALM_ORIGIN = (0.012, 0.0, 0.1405)       # hand_palm_joint, rpy (0, 0, pi) == hsr.EE_OFFSET_POS / _ROT
GRASP_POINT_PALM = (-0.0168, 0.0, 0.045)
"""The v0 controlled point in the palm (``ee_frame``) frame -- restated from
``validation.scripted_pickplace.GRASP_POINT_PALM`` (HSR-B), which needs Isaac to import."""

# Points of the hand, palm frame, checked for clearance: palm origin, palm face, the two OPEN fingertips
# (the distal links sit 0.18 m apart open, hsr._pad_positions; the region between them is empty).
HAND_POINTS_PALM = ((0.0, 0.0, 0.0), (0.0, 0.0, 0.02), (0.0, 0.09, 0.06), (0.0, -0.09, 0.06))
#: Radius (m) around each :func:`hand_points` point: upper arm (mid, wrist) and palm are links a few cm
#: thick; the finger points are on the fingers.
POINT_RADII = (0.05, 0.05, 0.03, 0.02, 0.0, 0.0)


def _rot_y(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([torch.stack([c, z, s], -1), torch.stack([z, o, z], -1), torch.stack([-s, z, c], -1)], -2)


def _rot_z(a: torch.Tensor) -> torch.Tensor:
    c, s = torch.cos(a), torch.sin(a)
    o, z = torch.ones_like(a), torch.zeros_like(a)
    return torch.stack([torch.stack([c, -s, z], -1), torch.stack([s, c, z], -1), torch.stack([z, z, o], -1)], -2)


def fk_chain(q: torch.Tensor) -> dict[str, torch.Tensor]:
    """Forward kinematics of the arm chain, base_link frame. ``q`` (..., 5) in :data:`ARM_JOINT_ORDER`.

    Returns ``flex_pos``, ``wrist_pos`` (the roll / wrist-flex origin), ``palm_pos`` and ``palm_rot``
    (the ``ee_frame``: hand_palm_link).
    """
    lift, flex, roll, wflex, wroll = q.unbind(-1)
    t = lambda v: torch.tensor(v, dtype=q.dtype, device=q.device)  # noqa: E731
    p_flex = t(ARM_FLEX_ORIGIN) + t(ARM_LIFT_ORIGIN) + torch.stack(
        [torch.zeros_like(lift), torch.zeros_like(lift), lift], -1)
    R1 = _rot_y(-flex)
    p_wrist = p_flex + (R1 @ t(ARM_ROLL_ORIGIN)[:, None])[..., 0]
    R4 = R1 @ _rot_z(roll) @ _rot_y(-wflex) @ _rot_z(wroll)
    p_palm = p_wrist + (R4 @ t(PALM_ORIGIN)[:, None])[..., 0]
    R_palm = R4 @ _rot_z(torch.full_like(lift, math.pi))
    return {"flex_pos": p_flex, "wrist_pos": p_wrist, "palm_pos": p_palm, "palm_rot": R_palm, "upper_rot": R1}


def fk_grasp_point(q: torch.Tensor, gp_palm=GRASP_POINT_PALM) -> tuple[torch.Tensor, torch.Tensor]:
    """(grasp point (..., 3), palm rotation (..., 3, 3)) in the base_link frame."""
    f = fk_chain(q)
    g = torch.as_tensor(gp_palm, dtype=q.dtype, device=q.device)
    return f["palm_pos"] + (f["palm_rot"] @ g[:, None])[..., 0], f["palm_rot"]


def hand_points(q: torch.Tensor) -> torch.Tensor:
    """(..., K, 3) points on the arm and hand used for clearance: mid upper arm, wrist, hand points."""
    f = fk_chain(q)
    hp = torch.as_tensor(HAND_POINTS_PALM, dtype=q.dtype, device=q.device)
    pts = f["palm_pos"][..., None, :] + torch.einsum("...ij,kj->...ki", f["palm_rot"], hp)
    mid = f["flex_pos"] + 0.5 * (f["wrist_pos"] - f["flex_pos"])
    return torch.cat([mid[..., None, :], f["wrist_pos"][..., None, :], pts], dim=-2)


# ------------------------------------------------------------------------------------------------
# IK: the v0 objective, solved to convergence on the model
# ------------------------------------------------------------------------------------------------
@dataclass
class IKWeights:
    """Residual weights: the v0 controller's tilt : yaw ratio (w_tilt 0.08, 0.04 holding; w_yaw 0.15, over
    its k_pos 3), with position made a (near-)strict priority (x10): solved to convergence, v0's own
    weights trade up to 2 mm of grasp-point position for palm tilt, which the per-step v0 loop never
    converged far enough to show."""

    pos: float = 10.0
    tilt: float = 0.08 / 3.0
    yaw: float = 0.15 / 3.0


IK_FREE = IKWeights()
IK_HOLD = IKWeights(tilt=0.04 / 3.0)


def ik_residual(q: torch.Tensor, p_des: torch.Tensor, face: torch.Tensor, w: IKWeights,
                gp_palm=GRASP_POINT_PALM) -> torch.Tensor:
    """(n, 7): weighted [grasp-point error (3), palm tilt from straight down (3), palm-y yaw onto ``face`` (1)]."""
    gp, R = fk_grasp_point(q, gp_palm)
    down = torch.zeros_like(gp)
    down[..., 2] = -1.0
    e_tilt = torch.cross(R[..., :, 2], down, dim=-1)
    y_h = R[..., :, 1].clone()
    y_h[..., 2] = 0.0
    y_h = torch.nn.functional.normalize(y_h, dim=-1)
    f_h = face.clone()
    f_h[..., 2] = 0.0
    f_h = torch.nn.functional.normalize(f_h, dim=-1)
    e_yaw = (y_h[..., 0] * f_h[..., 1] - y_h[..., 1] * f_h[..., 0])[..., None]
    return torch.cat([w.pos * (gp - p_des), w.tilt * e_tilt, w.yaw * e_yaw], dim=-1)


def solve_ik(p_des: torch.Tensor, face: torch.Tensor, q_seed: torch.Tensor, lo: torch.Tensor, hi: torch.Tensor,
             w: IKWeights = IK_FREE, iters: int = 80, gp_palm=GRASP_POINT_PALM, free: torch.Tensor | None = None
             ) -> tuple[torch.Tensor, dict]:
    """Levenberg-Marquardt on :func:`ik_residual`, joint limits by projection. Batched; float64 inside.

    ``free`` (optional, (n, 5) or (5,) of 0/1): joints the solver may move; the others stay at ``q_seed``
    (their Jacobian columns are zeroed). Used by the Grasp reference (DEV02-REFS) to raise the hand with
    arm_lift pinned at its top, where the projected step would otherwise stall. ``None`` (every caller in
    this module) leaves the solver exactly as before.

    Returns ``(q (n, 5), info)`` with ``info`` = position error (m), tilt (rad), yaw error (rad).
    """
    dev, dt_ = q_seed.device, q_seed.dtype
    q = q_seed.detach().to(torch.float64).clone()
    p, f = p_des.to(torch.float64), face.to(torch.float64)
    lo64, hi64 = lo.to(torch.float64).expand_as(q), hi.to(torch.float64).expand_as(q)
    q = torch.maximum(torch.minimum(q, hi64), lo64)
    lam = torch.full((q.shape[0], 1, 1), 1e-3, dtype=torch.float64, device=dev)
    eye = torch.eye(5, dtype=torch.float64, device=dev)
    eps = 1e-6
    r = ik_residual(q, p, f, w, gp_palm)
    cost = (r * r).sum(-1)
    for _ in range(iters):
        qq = q[:, None, :] + eps * eye[None]                                  # (n, 5, 5)
        rr = ik_residual(qq.reshape(-1, 5), p.repeat_interleave(5, 0), f.repeat_interleave(5, 0), w, gp_palm)
        J = ((rr.reshape(-1, 5, rr.shape[-1]) - r[:, None, :]) / eps).transpose(1, 2)   # (n, 7, 5)
        if free is not None:
            J = J * free.to(torch.float64).expand(q.shape[0], 5)[:, None, :]
        Jt = J.transpose(1, 2)
        dq = -torch.linalg.solve(Jt @ J + lam * eye, Jt @ r[..., None])[..., 0]
        q_new = torch.maximum(torch.minimum(q + dq, hi64), lo64)
        r_new = ik_residual(q_new, p, f, w, gp_palm)
        c_new = (r_new * r_new).sum(-1)
        better = c_new < cost
        q = torch.where(better[:, None], q_new, q)
        r = torch.where(better[:, None], r_new, r)
        cost = torch.where(better, c_new, cost)
        lam = torch.where(better[:, None, None], lam * 0.3, lam * 10.0).clamp(1e-9, 1e3)
    gp, R = fk_grasp_point(q, gp_palm)
    info = {"pos_err": torch.linalg.norm(gp - p, dim=-1).to(dt_),
            "tilt": torch.acos((-R[..., 2, 2]).clamp(-1, 1)).to(dt_),
            "yaw_err": torch.asin((r[:, -1] / w.yaw).clamp(-1, 1)).abs().to(dt_)}
    return q.to(dt_), info


def palm_y_heading(q: torch.Tensor) -> torch.Tensor:
    """Heading (rad) of the palm y axis projected on the horizontal plane."""
    _, R = fk_grasp_point(q)
    return torch.atan2(R[..., 1, 1], R[..., 0, 1])


def face_candidates(obj_rot: torch.Tensor) -> torch.Tensor:
    """(n, 4, 3) horizontal unit directions of the cube's four side-face normals (+x, +y, -x, -y)."""
    fx, fy = obj_rot[..., :, 0].clone(), obj_rot[..., :, 1].clone()
    fx[..., 2] = 0.0
    fy[..., 2] = 0.0
    fx, fy = torch.nn.functional.normalize(fx, dim=-1), torch.nn.functional.normalize(fy, dim=-1)
    return torch.stack([fx, fy, -fx, -fy], dim=-2)


def wrap(a: torch.Tensor) -> torch.Tensor:
    return torch.atan2(torch.sin(a), torch.cos(a))


def roll_seed_for_heading(q_seed: torch.Tensor, heading: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """wrist_roll value that points the palm y axis along ``heading`` at the seed posture (in limits if any is)."""
    q0 = q_seed.clone()
    q0[..., 4] = 0.0
    h0 = palm_y_heading(q0)
    q1 = q0.clone()
    q1[..., 4] = 0.1
    sgn = torch.sign(wrap(palm_y_heading(q1) - h0))
    base = wrap((heading - h0) * sgn)
    best = base.clone()
    for k in (-1, 1):
        alt = base + 2 * math.pi * k
        inside_alt = (alt >= lo) & (alt <= hi)
        inside_best = (best >= lo) & (best <= hi)
        best = torch.where(inside_alt & ~inside_best, alt, best)
    return best.clamp(lo, hi)


FLEX_SEEDS = (-1.57, -1.9, -2.2)
"""Shoulder seeds for the top-down IK. arm_flex = -pi/2 (arm horizontal) is the fold of the reach, where
the solver can stall on the wrong side; the better solutions usually point the upper arm slightly down."""


def ready_seeds(p_des: torch.Tensor) -> torch.Tensor:
    """(n, len(FLEX_SEEDS), 5) hand-down seeds whose arm_lift puts the grasp point at ``p_des``'s height."""
    n = p_des.shape[0]
    f = torch.tensor(FLEX_SEEDS, dtype=p_des.dtype, device=p_des.device)
    q = torch.zeros(n, len(FLEX_SEEDS), 5, dtype=p_des.dtype, device=p_des.device)
    q[..., 1] = f
    q[..., 3] = (-math.pi - f).clamp(min=-1.92)
    gp, _ = fk_grasp_point(q)
    q[..., 0] = (p_des[:, None, 2] - gp[..., 2]).clamp(0.0, 0.69)
    return q


def candidate_score(q: torch.Tensor, q_from: torch.Tensor, info: dict, vlim: torch.Tensor, n: int, m: int
                    ) -> torch.Tensor:
    """Rank IK candidates (n, m): synchronized move time from ``q_from`` at ``vlim`` + 3 s per rad of palm
    tilt, with large penalties for a grasp point off by > 3 mm or a yaw off its face by > 0.05 rad."""
    t_move = ((q - q_from[:, None, :]).abs() / vlim[:, None, :]).amax(-1)
    perr, tilt, yaw = (info[k].reshape(n, m) for k in ("pos_err", "tilt", "yaw_err"))
    return t_move + 5.0 * tilt + 100.0 * (perr - 0.003).clamp(min=0) + 100.0 * (yaw - 0.05).clamp(min=0)


def lift_servo_model(k_lift, d_lift, k_torso, d_torso, ratio: float = 0.5, torso_target_coupled: bool = False):
    """Static gain and time constant of arm_lift on this plant.

    ``torso_target_coupled=False`` (Physical-v1, the plant described below) and ``True`` (Physical-v1.1,
    DEV02-V11 (internal plan): the task writes torso target = ``ratio`` x lift target every physics
    substep). Coupled, both springs pull toward the same target -- lift force ``k_lift (t - q) + ratio k_torso
    (ratio t - ratio q) = (k_lift + ratio^2 k_torso)(t - q)`` -- so the static gain is exactly 1.0 and ``tau`` is
    the same formula. Re-derived analytically, not tuned; the residual load sag (~6.8 mm, N32) is left to the
    controller's measured-offset correction. The uncoupled branch is unchanged bit-for-bit.

    MEASURED (dev scratch, HSR-PickPlace-Physical-Play-v1): the torso follows arm_lift at ``ratio`` (the
    URDF mimic, torso q = 0.50 x lift q in every hold), but the task's EMA arm action never writes the
    torso target, which stays at its reset value 0. The torso servo therefore pulls back through the
    coupling as an extra spring ``ratio^2 k_torso`` (and damper ``ratio^2 d_torso``) on the lift:
    lift settles at ``k_lift / (k_lift + ratio^2 k_torso)`` = 0.889 of its target (measured 0.871-0.904),
    with ``tau = (d_lift + ratio^2 d_torso) / (k_lift + ratio^2 k_torso)`` = 0.42 s (measured ~0.40 s).
    """
    k_eff = k_lift + ratio * ratio * k_torso
    tau = (d_lift + ratio * ratio * d_torso) / k_eff
    if torso_target_coupled:
        return (torch.ones_like(k_eff) if isinstance(k_eff, torch.Tensor) else 1.0), tau
    return k_lift / k_eff, tau


def torso_target_coupled(env) -> bool:
    """Whether ``env``'s action path writes the torso target from the lift target (the Physical-v1.1 coupling term,
    ``hsrlab.tasks.manager_based.physical.torso_coupling``), detected from its action manager."""
    from hsrlab.tasks.manager_based.physical.torso_coupling import has_torso_coupling

    return has_torso_coupling(env.action_manager)


# ------------------------------------------------------------------------------------------------
# Time law
# ------------------------------------------------------------------------------------------------
def trapezoid_time(D: torch.Tensor, r: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Rest-to-rest duration over distance ``D`` at rate ``r`` and acceleration ``A`` (triangular if short)."""
    tri = D < r * r / A
    return torch.where(D <= 0, torch.zeros_like(D),
                       torch.where(tri, 2 * torch.sqrt(D.clamp(min=0) / A), D / r + r / A))


def trapezoid_pos(t: torch.Tensor, D: torch.Tensor, r: torch.Tensor, A: torch.Tensor) -> torch.Tensor:
    """Position at times ``t`` (B, N) of the rest-to-rest profile of ``D, r, A`` (B,)."""
    D, r, A = D[:, None], r[:, None], A[:, None]
    T = trapezoid_time(D, r, A)
    tri = D < r * r / A
    ta = torch.where(tri, T / 2, r / A)
    vp = A * ta
    tc = t.clamp(min=0)
    acc = 0.5 * A * tc * tc
    cru = 0.5 * A * ta * ta + vp * (tc - ta)
    dec = D - 0.5 * A * (T - tc) ** 2
    out = torch.where(tc < ta, acc, torch.where(tc < T - ta, cru, dec))
    out = torch.where(tc >= T, D.expand_as(out), out)
    return torch.where(D <= 0, torch.zeros_like(out), out)


def _law_samples(o: torch.Tensor, r: torch.Tensor, A: torch.Tensor, dt: float, n_max: int):
    """Target samples s_k, k = 1..N (padded to ``n_max`` with 1): out to 1 + o and back to 1."""
    T1 = trapezoid_time(1 + o, r, A)
    T2 = trapezoid_time(o, r, A)
    N = torch.ceil((T1 + T2) / dt - 1e-9).clamp(min=1).long()
    k = torch.arange(1, n_max + 1, device=o.device, dtype=o.dtype)[None, :]
    t = k * dt
    fwd = trapezoid_pos(t, 1 + o, r, A)
    back = 1 + o[:, None] - trapezoid_pos(t - T1[:, None], o, r, A)
    s = torch.where(t <= T1[:, None], fwd, back)
    s = torch.where(k >= N[:, None].to(o.dtype), torch.ones_like(s), s)
    return s, N


def _lag_response(s: torch.Tensor, rho: torch.Tensor) -> torch.Tensor:
    """First-order (zero-order-hold) joint response to targets ``s`` (B, N) from rest at 0."""
    out = torch.empty_like(s)
    y = torch.zeros_like(s[:, 0])
    for k in range(s.shape[1]):
        y = (1 - rho) * s[:, k] + rho * y
        out[:, k] = y
    return out


def lag_compensated_law(r: torch.Tensor, A: torch.Tensor, tau: torch.Tensor, dt: float, o_max: float = 1.0,
                        iters: int = 40) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Normalized target law (0 -> 1) for a first-order joint of time constant ``tau``.

    The target follows a rest-to-rest trapezoid (rate ``r``, acceleration ``A``) out to ``1 + o`` and a
    second one back to 1. ``o`` is bisected so the modelled joint is at 1 exactly when the target
    returns there; with ``tau = 0`` it is a plain trapezoid. Batched over (B,).

    Returns ``(s (B, N_max) with s[:, k] the target applied at step k+1 (1 after the end), N (B,),
    sigma (B, N_max) the modelled joint)``.
    """
    B = r.shape[0]
    dev, dty = r.device, torch.float64
    r, A, tau = r.to(dty), A.to(dty), tau.to(dty)
    rho = torch.where(tau > 0, torch.exp(-dt / tau.clamp(min=1e-9)), torch.zeros_like(tau))
    lo = torch.zeros(B, dtype=dty, device=dev)
    hi = torch.where(tau > 0, torch.full_like(lo, o_max), torch.zeros_like(lo))
    n_max = int(torch.ceil((trapezoid_time(1 + hi, r, A) + trapezoid_time(hi, r, A)).max() / dt).item()) + 2
    for _ in range(iters if bool((tau > 0).any()) else 0):
        mid = 0.5 * (lo + hi)
        s, N = _law_samples(mid, r, A, dt, n_max)
        # sigma_N = sum_k (1 - rho) rho^(N - k) s_k (from rest), evaluated at each element's own N
        k = torch.arange(1, n_max + 1, device=dev, dtype=dty)[None, :]
        expo = (N[:, None].to(dty) - k).clamp(min=0)
        wgt = torch.where(k <= N[:, None].to(dty), (1 - rho[:, None]) * rho[:, None] ** expo, torch.zeros_like(s))
        sig_N = (wgt * s).sum(-1)
        under = sig_N < 1.0
        lo = torch.where(under, mid, lo)
        hi = torch.where(under, hi, mid)
    o = hi
    s, N = _law_samples(o, r, A, dt, n_max)
    sigma = _lag_response(s, rho)
    return s.to(torch.float32), N, sigma.to(torch.float32)


def segment_scaling(dq: torch.Tensor, vmax: torch.Tensor, amax: torch.Tensor, vel_frac: float = 0.9
                    ) -> tuple[torch.Tensor, torch.Tensor]:
    """Normalized rate and acceleration of a synchronized segment ``dq`` (n, 5): the slowest joint at
    ``vel_frac`` of its velocity limit and within its acceleration limit."""
    mag = dq.abs()
    big = torch.full_like(mag, float("inf"))
    r = torch.where(mag > 1e-9, vel_frac * vmax / mag.clamp(min=1e-12), big).amin(-1)
    A = torch.where(mag > 1e-9, amax / mag.clamp(min=1e-12), big).amin(-1)
    return r, A


@dataclass
class Segment:
    q0: torch.Tensor      # (n, 5) start target
    dq: torch.Tensor      # (n, 5)
    law: torch.Tensor     # (n, 5, L) normalized target per joint per step
    steps: torch.Tensor   # (n,) long, steps until every joint's law is done
    sigma: torch.Tensor   # (n, 5, L) modelled joint (normalized)


def plan_segment(q0: torch.Tensor, q1: torch.Tensor, vmax: torch.Tensor, amax: torch.Tensor, tau: torch.Tensor,
                 dt: float, vel_frac: float = 0.9, o_max: float = 1.0) -> Segment:
    """Synchronized, acceleration-limited, lag-compensated joint motion ``q0 -> q1`` (n, 5).

    One normalized rate / acceleration for all joints (the slowest joint's), so the joint path is the
    straight line q0 -> q1; each joint gets the overshoot its own ``tau`` needs. ``steps`` is the
    segment duration in control steps (all joints done)."""
    n = q0.shape[0]
    dq = q1 - q0
    r, A = segment_scaling(dq, vmax, amax, vel_frac)
    still = ~torch.isfinite(r)
    r = torch.where(still, torch.ones_like(r), r)
    A = torch.where(still, torch.ones_like(A), A)
    tau = tau.expand(n, 5)
    law, N, sig = lag_compensated_law(r.repeat_interleave(5), A.repeat_interleave(5), tau.reshape(-1), dt, o_max)
    L = law.shape[1]
    law, sig, N = law.reshape(n, 5, L), sig.reshape(n, 5, L), N.reshape(n, 5)
    law = torch.where(still[:, None, None], torch.ones_like(law), law)
    sig = torch.where(still[:, None, None], torch.ones_like(sig), sig)
    steps = torch.where(still, torch.zeros_like(N[:, 0]), N.amax(-1))
    return Segment(q0.clone(), dq, law.to(q0.device), steps.to(q0.device), sig.to(q0.device))


def segment_target(seg: Segment, k: torch.Tensor) -> torch.Tensor:
    """Target at step ``k`` (n,) (k >= 1 is the first commanded step; beyond the end: q1)."""
    return segment_target_raw(seg.q0, seg.dq, seg.law, seg.steps, k)


# ------------------------------------------------------------------------------------------------
# Clearance
# ------------------------------------------------------------------------------------------------
@dataclass
class Obstacles:
    """Base-frame table top and cube, as boxes the hand must stay above."""

    table_x: tuple[float, float] = (0.20, 0.70)
    table_y: tuple[float, float] = (-0.22, 0.38)
    table_top: float = 0.60
    margin: float = 0.015
    cube_half: float = 0.025


def min_clearance(points: torch.Tensor, obs: Obstacles, cube_pos: torch.Tensor | None = None) -> torch.Tensor:
    """Smallest height margin of ``points`` (n, S, K, 3), each with its :data:`POINT_RADII`, above the table
    top (inside its footprint, expanded by the margin) and above the cube top (within 3 cm of its
    footprint). Negative = collision. K must match :func:`hand_points`."""
    x, y, z = points[..., 0], points[..., 1], points[..., 2]
    rad = torch.as_tensor(POINT_RADII, dtype=points.dtype, device=points.device)
    z = z - rad                                   # the lowest point of each link section
    m = obs.margin
    over_tbl = (x > obs.table_x[0] - m) & (x < obs.table_x[1] + m) & (y > obs.table_y[0] - m) & (y < obs.table_y[1] + m)
    big = torch.full_like(z, 1e3)
    c = torch.where(over_tbl, z - (obs.table_top + m), big)
    if cube_pos is not None:
        cp = cube_pos[:, None, None, :]
        near = ((x - cp[..., 0]).abs() < obs.cube_half + 0.03) & ((y - cp[..., 1]).abs() < obs.cube_half + 0.03)
        c = torch.minimum(c, torch.where(near, z - (cp[..., 2] + obs.cube_half + m), big))
    return c.flatten(1).amin(-1)


def line_clearance(q0: torch.Tensor, q1: torch.Tensor, obs: Obstacles, cube_pos: torch.Tensor | None = None,
                   samples: int = 25) -> torch.Tensor:
    """Minimum clearance along the joint-space line q0 -> q1 (n,)."""
    s = torch.linspace(0, 1, samples, device=q0.device, dtype=q0.dtype)[None, :, None]
    q = q0[:, None, :] + s * (q1 - q0)[:, None, :]
    return min_clearance(hand_points(q), obs, cube_pos)


def approach_via(q0: torch.Tensor, q1: torch.Tensor, obs: Obstacles, cube_pos: torch.Tensor | None = None,
                 lift_steps: int = 14) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Obstacle-aware sequencing of a move that starts low (the home pose).

    If the synchronized line ``q0 -> q1`` clears, no via point. Otherwise the LOWEST arm_lift-only via
    point ``q0`` with lift raised to ``q0_lift + f (q1_lift' - q0_lift)`` (f on a grid, q1_lift' = the
    higher of the two lifts) from which BOTH the lift-only move and the line to ``q1`` clear. Returns
    ``(via (n, 5), has_via (n,), clearance of the chosen plan (n,))``.
    """
    clr_direct = line_clearance(q0, q1, obs, cube_pos)
    top = torch.maximum(q0[:, 0], q1[:, 0])
    via = q0.clone()
    found = torch.zeros_like(clr_direct, dtype=torch.bool)
    clr_via = torch.full_like(clr_direct, -1.0)
    for f in torch.linspace(1.0 / lift_steps, 1.0, lift_steps).tolist():
        v = q0.clone()
        v[:, 0] = q0[:, 0] + f * (top - q0[:, 0])
        c = torch.minimum(line_clearance(q0, v, obs, cube_pos), line_clearance(v, q1, obs, cube_pos))
        take = ~found & (c >= 0)
        via = torch.where(take[:, None], v, via)
        clr_via = torch.where(take, c, clr_via)
        found |= take
    has_via = clr_direct < 0
    clr = torch.where(has_via, clr_via, clr_direct)
    via = torch.where(has_via[:, None], via, q1)
    return via, has_via, clr


# ------------------------------------------------------------------------------------------------
# Plan configuration
# ------------------------------------------------------------------------------------------------
@dataclass
class TimeAwareCfg:
    vel_frac: float = 0.9
    """Planned joint-target rate as a fraction of each joint's velocity limit."""
    accel_time: float = 0.2
    """Acceleration limit = velocity limit / accel_time (s to reach the limit)."""
    guard_frac: float = 0.95
    """Last-resort per-step rate guard on the applied target (counts every clip)."""
    above: float = 0.07
    """Pre-grasp height of the grasp point above the cube centre, m."""
    grasp_dz: float = 0.02
    """Grasp point above the cube centre at the grasp (v0 ``grasp_dz``), m."""
    lift_dz: float = 0.05
    """Lift and carry height of the cube above its rest height, m."""
    place_dz: float = 0.003
    """Planned cube height above rest at the end of PLACE's lowering, m (contact is detected on the way)."""
    timeout_factor: float = 1.5
    """Every phase time-out is this times the phase's plan at entry (plus ``timeout_slack_s``)."""
    timeout_slack_s: float = 0.25
    pre_grasp_tol: float = 0.004
    """Grasp-point error (m) above which the pre-grasp correction re-targets the waypoint."""
    place_tol: float = 0.004
    """Object-target xy error (m) above which the place correction runs."""
    lower_contact_dz: float = 0.004
    """PLACE lowering is done once the cube's lowest corner is within this of the table top (else a
    lowering correction of the remaining height)."""
    max_corrections: int = 2
    """Budget of correction segments per corrected phase (pre-grasp; place xy; place lowering)."""
    settle_tol: tuple = (0.015, 0.03, 0.03, 0.03, 0.03)
    """|q - waypoint| per joint at which a finished segment counts as arrived (m, rad)."""
    close_time_s: float = 1.0
    """Gripper closing time from open to a stalled grip on the cube, once the open latch has expired
    (measured on the plant: span 0.173 -> 0.087 m in 0.85-0.9 s)."""
    pre_close_s: float = 0.3
    """The close command is issued this long before DESCEND's planned end (the fingers need ~0.75 s to
    reach the cube; at 0.3 s they are still > 3 cm clear of it on each side)."""
    open_time_s: float = 0.35
    """Gripper opening time to the release span (measured)."""
    retreat_dz: float = 0.06
    retreat_speed: float = 0.18
    """arm_lift target rate in RETREAT, m/s: 90 % of its 0.2 m/s limit."""
    lift_headroom: float = 0.03
    """IK candidates whose arm_lift is closer than this to its reachable top are penalised."""


# ------------------------------------------------------------------------------------------------
# Integration (needs Isaac; resolved lazily)
# ------------------------------------------------------------------------------------------------
_TA_CLS = None


def _time_aware_class():
    global _TA_CLS
    if _TA_CLS is not None:
        return _TA_CLS

    from isaaclab.utils.math import matrix_from_quat

    from hsrlab.mdp.rewards import _pad_positions
    from hsrlab.robots import hsr as H
    from hsrlab.validation.scripted_pickplace import _ee_parent_body_from_scene

    class TimeAwarePickPlace:
        """Planned PickPlace for Physical-v1. ``step(target_w) -> (arm_action, gripper_close)``.

        Joint model per env and joint: ``q = gain * target + offset`` at rest, first-order lag ``tau``.
        ``gain``/``tau`` come from the plant's servo gains (:func:`lift_servo_model` for arm_lift);
        ``offset`` is re-measured whenever the arm has settled in free space (it absorbs gravity and
        the lift's residual static error, ~1 cm). Segments are planned in TARGET space.
        """

        names = PHASE_NAMES

        def __init__(self, env, rest_z: float, cfg: TimeAwareCfg | None = None, object_half_extent: float = 0.025):
            self.env, self.cfg = env, cfg or TimeAwareCfg()
            self.dev, self.n, self.dt = env.device, env.num_envs, float(env.step_dt)
            self.robot, self.obj = env.scene["robot"], env.scene["object"]
            self.rest_z, self.half = rest_z, object_half_extent
            r = self.robot
            if _ee_parent_body_from_scene(env) != "wrist_roll_link":
                raise NotImplementedError("the time-aware planner's kinematic model is HSR-B (hsrb4s) only")
            self._init_joint_model()
            self.grip_term = env.action_manager.get_term("gripper_action")
            from hsrlab.tasks.manager_based.grasp import grasp_env_cfg as G

            cx, cy, cz = G.TABLE_CENTRE
            sx, sy, sz = G.TABLE_SIZE
            self.obs = Obstacles(table_x=(cx - sx / 2, cx + sx / 2), table_y=(cy - sy / 2, cy + sy / 2),
                                 table_top=cz + sz / 2)
            self.gp_palm = torch.tensor(GRASP_POINT_PALM, device=self.dev)
            self.reset_all()

        # ------------------------------------------------------------------ joint model (shared)
        def _init_joint_model(self):
            """Arm joint ids, limits, servo model (gain / tau, v1 vs v1.1 lift) and the arm action term's
            encoding. Shared with the Reach / Grasp references (DEV02-REFS); PickPlace behaviour unchanged."""
            env, r = self.env, self.robot
            self.joint_ids = r.find_joints(list(H.ARM_CHAIN_JOINTS), preserve_order=True)[0]
            self.base_idx = r.find_bodies("base_link")[0][0]
            lim = r.data.soft_joint_pos_limits.torch[:, self.joint_ids]
            self.lo, self.hi = lim[..., 0].clone(), lim[..., 1].clone()
            self.vmax = r.data.joint_vel_limits.torch[:, self.joint_ids].clone()
            self.amax = self.vmax / self.cfg.accel_time
            k = r.data.joint_stiffness.torch[:, self.joint_ids]
            d = r.data.joint_damping.torch[:, self.joint_ids]
            self.tau = (d / k.clamp(min=1e-6)).clone()
            """First-order lag of each position servo, read from the plant (damping / stiffness)."""
            self.gain = torch.ones_like(self.tau)
            """Static joint / target ratio: 1 except arm_lift (:func:`lift_servo_model`)."""
            tj = r.find_joints(H.TORSO_LIFT_JOINT)[0] if H.TORSO_LIFT_JOINT in r.joint_names else []
            self.torso_target_coupled = bool(tj) and torso_target_coupled(env)
            """Physical-v1.1 plant (torso target follows the lift; :func:`lift_servo_model` gain 1.0)."""
            if tj:
                g, ta = lift_servo_model(k[:, 0], d[:, 0], r.data.joint_stiffness.torch[:, tj[0]],
                                         r.data.joint_damping.torch[:, tj[0]], H.TORSO_LIFT_RATIO,
                                         torso_target_coupled=self.torso_target_coupled)
                self.gain[:, 0], self.tau[:, 0] = g, ta
            self.term = env.action_manager.get_term("arm_action")
            alpha = ema_alpha_from_cfg(self.term.cfg, list(ARM_JOINT_ORDER))
            self.alpha = None if alpha is None else alpha.to(self.dev)

        # ------------------------------------------------------------------ state
        def reset_all(self):
            n, dev, P = self.n, self.dev, len(PHASE_NAMES)
            z = lambda *s, dt=torch.float32: torch.zeros(*s, dtype=dt, device=dev)  # noqa: E731
            self.phase = torch.full((n,), APPROACH, dtype=torch.long, device=dev)
            self.phase_reached = z(n, P, dt=torch.bool)
            self.t_phase = z(n)
            self.planned = z(n, P)          # the reset-time plan (the episode budget), s
            self.planned_entry = z(n, P)    # the plan at phase entry incl. corrections, s (time-outs)
            self.actual = z(n, P)
            self.timed_out = z(n, P, dt=torch.bool)
            self.corrections = z(n, P, dt=torch.long)
            self.lower_corr = z(n, dt=torch.long)
            self.sub = z(n, dt=torch.long)  # PLACE: 0 = over the target (xy correction), 1 = lowering, 2 = unload
            self.face = z(n, 3)
            self.bias = z(n, 3)             # Cartesian correction (place), base frame
            self.off_palm = z(n, 3)         # grasp point - object, palm frame (measured after the lift)
            self.goal = z(n, 5)             # joint-space waypoint of the current segment
            self.p_goal = z(n, 3)           # grasp-point goal of the current waypoint, base frame
            self.offset = z(n, 5)           # q - gain * target at rest (re-measured in free space)
            self.via_used = z(n, dt=torch.bool)
            self.has_via = z(n, dt=torch.bool)
            self.via_goal = z(n, 5)
            self.approach_clearance = torch.full((n,), float("nan"), device=dev)
            self.ik_pos_err = z(n, P)
            self.ik_tilt = z(n, P)
            self.fk_err = z(n)
            self.guard_clips = z(n, dt=torch.long)
            self.guard_by_phase = z(n, P, dt=torch.long)
            self.stall_ctr = z(n, dt=torch.long)
            self.prev_span = z(n)
            self.close_cmd = z(n, dt=torch.bool)
            self.rr = ReleaseRetreatController(n, dev, self._rr_cfg())
            self.q_t = self.robot.data.joint_pos_target.torch[:, self.joint_ids].clone()
            self.k_seg = z(n, dt=torch.long)
            self._seg_q0 = self.q_t.clone()
            self._seg_dq = z(n, 5)
            self._seg_law = torch.ones(n, 5, 1, device=dev)
            self._seg_steps = z(n, dt=torch.long)
            self.plan_total = z(n)
            self._initial_plan()
            self._enter_approach(torch.ones(n, dtype=torch.bool, device=dev))

        def _rr_cfg(self) -> ReleaseRetreatCfg:
            c, f = self.cfg, self.cfg.timeout_factor
            retreat_s = c.retreat_dz / c.retreat_speed
            return ReleaseRetreatCfg(dt=self.dt, place_hold_steps=1, retreat_dz=c.retreat_dz,
                                     retreat_speed=c.retreat_speed,
                                     open_timeout_s=f * c.open_time_s + c.timeout_slack_s,
                                     release_timeout_s=f * (c.open_time_s + 10 * self.dt) + c.timeout_slack_s,
                                     clearance_timeout_s=f * (retreat_s + 3 * float(self.tau[0, 0])) + c.timeout_slack_s)

        # ------------------------------------------------------------------ frames
        def _base_pose(self):
            p = self.robot.data.body_pos_w.torch[:, self.base_idx]
            R = matrix_from_quat(self.robot.data.body_quat_w.torch[:, self.base_idx])
            return p, R

        def _to_base(self, p_w, p_b0, R_b):
            return torch.einsum("nji,nj->ni", R_b, p_w - p_b0)

        def _gp_world(self):
            f = self.env.scene["ee_frame"]
            pos = f.data.target_pos_w.torch[:, 0, :]
            R = matrix_from_quat(f.data.target_quat_w.torch[:, 0, :])
            return pos + (R @ self.gp_palm[:, None])[..., 0], R

        def _cube_faces_base(self, R_b):
            R_o = matrix_from_quat(self.obj.data.root_quat_w.torch)
            return face_candidates(torch.einsum("nji,njk->nik", R_b, R_o))

        # ------------------------------------------------------------------ joint model
        def _q_limits(self):
            """Joint-space range the waypoints may use: the joint's own limits AND what the target range
            reaches through the model (arm_lift settles ~0.07 m below its target limit)."""
            qlo = torch.maximum(self.lo, self.gain * self.lo + self.offset)
            qhi = torch.minimum(self.hi, self.gain * self.hi + self.offset) - 0.003
            return qlo, torch.maximum(qhi, qlo)

        def _to_target(self, q, idx=None):
            sl = slice(None) if idx is None else idx
            return (q - self.offset[sl]) / self.gain[sl]

        def _update_offset(self, m, q):
            """Re-measure the static offset where the arm has settled in free space."""
            m = m & self._seg_done()
            self.offset = torch.where(m[:, None], q - self.gain * self.q_t, self.offset)

        # ------------------------------------------------------------------ IK
        def _ik_best_face(self, p_des, faces, q_from):
            """IK for 4 cube faces x 3 shoulder seeds; keep the fastest motion from ``q_from`` among good fits."""
            n, S = p_des.shape[0], len(FLEX_SEEDS)
            m = 4 * S
            seeds = ready_seeds(p_des).reshape(n, S, 1, 5).expand(n, S, 4, 5).reshape(-1, 5).clone()
            fc = faces[:, None].expand(n, S, 4, 3).reshape(-1, 3)
            seeds[:, 4] = roll_seed_for_heading(seeds, torch.atan2(fc[:, 1], fc[:, 0]), float(self.lo[0, 4]),
                                                float(self.hi[0, 4]))
            qlo, qhi = self._q_limits()
            q, info = solve_ik(p_des.repeat_interleave(m, 0), fc, seeds, qlo.repeat_interleave(m, 0),
                               qhi.repeat_interleave(m, 0), IK_FREE)
            q = q.reshape(n, m, 5)
            score = candidate_score(q, q_from, info, self.cfg.vel_frac * self.vmax * self.gain, n, m)
            score = score + 100.0 * (q[..., 0] - (qhi[:, None, 0] - self.cfg.lift_headroom)).clamp(min=0)
            pen = self._candidate_penalty(q, p_des)
            if pen is not None:
                score = score + pen
            best = score.argmin(-1)
            ar = torch.arange(n, device=self.dev)
            return (q[ar, best], fc.reshape(n, m, 3)[ar, best], info["pos_err"].reshape(n, m)[ar, best],
                    info["tilt"].reshape(n, m)[ar, best])

        def _candidate_penalty(self, q, p_des):
            """Extra score for the (n, m, 5) pre-grasp IK candidates, or None. A hook for the Grasp reference
            (DEV02-REFS: candidates whose waypoint is inside the clearance margin); PickPlace: None (unchanged)."""
            return None

        def _ik(self, p_des, face, q_seed, hold: bool):
            qlo, qhi = self._q_limits()
            q, info = solve_ik(p_des, face, q_seed, qlo, qhi, IK_HOLD if hold else IK_FREE)
            return q, info["pos_err"], info["tilt"]

        def _ik_object(self, obj_goal, q_seed):
            """IK that puts the HELD object at ``obj_goal``: the grasp point goes where the palm-frame grip
            offset puts it for the palm orientation of the solution (two fixed-point passes)."""
            q = q_seed
            for _ in range(2):
                _, R = fk_grasp_point(q)
                p = obj_goal + (R @ self.off_palm[..., None])[..., 0]
                q, perr, tilt = self._ik(p + self.bias, self.face, q, True)
            return q, p, perr

        # ------------------------------------------------------------------ segments
        def _seg_time(self, q0, q1, idx=None, q0_is_target=False):
            """Plan a segment in TARGET space: the rates and the lag are the applied target's."""
            sl = slice(None) if idx is None else idx
            t0 = q0 if q0_is_target else self._to_target(q0, idx)
            seg = plan_segment(t0, self._to_target(q1, idx), self.vmax[sl], self.amax[sl], self.tau[sl], self.dt,
                               self.cfg.vel_frac)
            return seg, seg.steps.float() * self.dt

        def _start_segment(self, mask, q_goal):
            """Start the planned motion from the current target to joint waypoint ``q_goal`` (masked envs);
            returns a (n,) tensor of planned durations (0 elsewhere)."""
            Tn = torch.zeros(self.n, device=self.dev)
            if not mask.any():
                return Tn
            idx = mask.nonzero(as_tuple=True)[0]
            seg, T = self._seg_time(self.q_t[idx], q_goal[idx], idx, q0_is_target=True)
            L = seg.law.shape[-1]
            if self._seg_law.shape[-1] < L:
                pad = torch.ones(self.n, 5, L - self._seg_law.shape[-1], device=self.dev)
                self._seg_law = torch.cat([self._seg_law, pad], -1)
            law = torch.ones(len(idx), 5, self._seg_law.shape[-1], device=self.dev)
            law[..., :L] = seg.law
            self._seg_law[idx] = law
            self._seg_q0[idx] = self.q_t[idx]
            self._seg_dq[idx] = seg.dq
            self._seg_steps[idx] = seg.steps
            self.k_seg[idx] = 0
            self.goal[idx] = q_goal[idx]
            Tn[idx] = T
            return Tn

        def _seg_done(self):
            return self.k_seg >= self._seg_steps

        def _arrived(self, q):
            tol = torch.tensor(self.cfg.settle_tol, device=self.dev)
            return self._seg_done() & ((q - self.goal).abs() <= tol).all(-1)

        def _enter(self, mask, phase, planned_s):
            self.phase[mask] = phase
            self.t_phase[mask] = 0.0
            ps = planned_s if torch.is_tensor(planned_s) else torch.full((self.n,), float(planned_s), device=self.dev)
            self.planned_entry[mask, phase] = ps[mask]
            self.phase_reached[mask, phase] = True

        def _add_planned(self, mask, phase, T):
            pe = self.planned_entry[:, phase].clone()
            pe[mask] = pe[mask] + T[mask]
            self.planned_entry[:, phase] = pe

        def _timeout(self, phase: torch.Tensor) -> torch.Tensor:
            pe = self.planned_entry.gather(1, phase[:, None])[:, 0]
            return self.cfg.timeout_factor * pe + self.cfg.timeout_slack_s

        # ------------------------------------------------------------------ the reset-time plan
        def _initial_plan(self):
            """Plan every phase from the object and target poses at reset: the episode's time budget."""
            c, dz = self.cfg, lambda v: torch.tensor([0.0, 0.0, v], device=self.dev)  # noqa: E731
            p_b0, R_b = self._base_pose()
            obj_b = self._to_base(self.obj.data.root_pos_w.torch, p_b0, R_b)
            tgt_b = self._to_base(self.env.command_manager.get_term("place_target").target_pos_w, p_b0, R_b)
            q0 = self.robot.data.joint_pos.torch[:, self.joint_ids]
            q_above, face, _, _ = self._ik_best_face(obj_b + dz(c.above), self._cube_faces_base(R_b), q0)
            q_grasp, _, _ = self._ik(obj_b + dz(c.grasp_dz), face, q_above, False)
            q_lift, _, _ = self._ik(obj_b + dz(c.grasp_dz + c.lift_dz), face, q_grasp, True)
            q_carry, _, _ = self._ik(tgt_b + dz(c.grasp_dz + c.lift_dz), face, q_lift, True)
            q_place, _, _ = self._ik(tgt_b + dz(c.grasp_dz + c.place_dz), face, q_carry, True)
            via, has_via, _ = approach_via(q0, q_above, self.obs, obj_b)
            pl = self.planned
            pl[:, APPROACH] = torch.where(has_via, self._seg_time(q0, via)[1] + self._seg_time(via, q_above)[1],
                                          self._seg_time(q0, q_above)[1])
            pl[:, PRE_GRASP] = 0.0
            pl[:, DESCEND] = self._seg_time(q_above, q_grasp)[1]
            pl[:, CLOSE] = c.close_time_s - c.pre_close_s
            pl[:, LIFT] = self._seg_time(q_grasp, q_lift)[1]
            pl[:, TRANSPORT] = self._seg_time(q_lift, q_carry)[1]
            pl[:, PLACE] = self._seg_time(q_carry, q_place)[1]
            pl[:, RELEASE] = c.open_time_s + (1 + 10) * self.dt
            pl[:, RETREAT] = c.retreat_dz / c.retreat_speed + 2 * float(self.tau[0, 0])
            self.plan_total = pl[:, :DONE].sum(-1)

        # ------------------------------------------------------------------ phase entries
        def _approach_via(self, q0, q1, cube_pos):
            """Obstacle-aware sequencing of the approach (:func:`approach_via`). A hook so the Grasp reference
            (DEV02-REFS) can extend the via search; PickPlace's behaviour is :func:`approach_via` unchanged."""
            return approach_via(q0, q1, self.obs, cube_pos)

        def _enter_approach(self, m):
            c = self.cfg
            p_b0, R_b = self._base_pose()
            obj_b = self._to_base(self.obj.data.root_pos_w.torch, p_b0, R_b)
            p = obj_b + torch.tensor([0.0, 0.0, c.above], device=self.dev)
            q_now = self.robot.data.joint_pos.torch[:, self.joint_ids]
            q_goal, face, perr, tilt = self._ik_best_face(p, self._cube_faces_base(R_b), q_now)
            self.face = torch.where(m[:, None], face, self.face)
            self.p_goal = torch.where(m[:, None], p, self.p_goal)
            self.ik_pos_err[:, APPROACH] = torch.where(m, perr, self.ik_pos_err[:, APPROACH])
            self.ik_tilt[:, APPROACH] = torch.where(m, tilt, self.ik_tilt[:, APPROACH])
            # obstacle-aware: the synchronized line if it clears table and cube, else the LOWEST lift-only
            # via point from which the line to the goal clears
            via, has_via, clr = self._approach_via(q_now, q_goal, obj_b)
            self.approach_clearance = torch.where(m, clr, self.approach_clearance)
            blocked = m & has_via
            self.via_goal = torch.where(blocked[:, None], q_goal, self.via_goal)
            self.has_via = torch.where(m, blocked, self.has_via)
            self.via_used |= blocked
            T = self._start_segment(m, torch.where(blocked[:, None], via, q_goal))
            if blocked.any():
                b = blocked.nonzero(as_tuple=True)[0]
                T[b] = T[b] + self._seg_time(via[b], q_goal[b], b)[1]
            self._enter(m, APPROACH, T)

        def _enter_descend(self, m):
            c = self.cfg
            p_b0, R_b = self._base_pose()
            obj_b = self._to_base(self.obj.data.root_pos_w.torch, p_b0, R_b)
            p = obj_b + torch.tensor([0.0, 0.0, c.grasp_dz], device=self.dev)
            q_goal, perr, tilt = self._ik(p, self.face, self.goal, False)
            self.p_goal = torch.where(m[:, None], p, self.p_goal)
            self.ik_pos_err[:, DESCEND] = torch.where(m, perr, self.ik_pos_err[:, DESCEND])
            self.ik_tilt[:, DESCEND] = torch.where(m, tilt, self.ik_tilt[:, DESCEND])
            self._enter(m, DESCEND, self._start_segment(m, q_goal))

        def _enter_close(self, m):
            latch = getattr(self.grip_term, "_open_left", None)
            wait = latch.float() * self.dt if latch is not None else torch.zeros(self.n, device=self.dev)
            self.stall_ctr[m] = 0
            already = self.close_cmd.float() * self.cfg.pre_close_s
            self._enter(m, CLOSE, wait + (self.cfg.close_time_s - already).clamp(min=0.1))

        def _enter_lift(self, m):
            c = self.cfg
            gp_w, R_w = self._gp_world()
            _, R_b = self._base_pose()
            y = torch.einsum("nji,nj->ni", R_b, R_w[:, :, 1])   # hold the palm yaw it closed with (v0)
            self.face = torch.where(m[:, None], y, self.face)
            p = self.p_goal + torch.tensor([0.0, 0.0, c.lift_dz], device=self.dev)
            q_goal, perr, _ = self._ik(p, self.face, self.goal, True)
            self.p_goal = torch.where(m[:, None], p, self.p_goal)
            self.ik_pos_err[:, LIFT] = torch.where(m, perr, self.ik_pos_err[:, LIFT])
            self._enter(m, LIFT, self._start_segment(m, q_goal))

        def _target_b(self):
            p_b0, R_b = self._base_pose()
            return self._to_base(self.env.command_manager.get_term("place_target").target_pos_w, p_b0, R_b)

        def _enter_transport(self, m):
            p_b0, R_b = self._base_pose()
            gp_w, R_w = self._gp_world()
            gp_b = self._to_base(gp_w, p_b0, R_b)
            obj_b = self._to_base(self.obj.data.root_pos_w.torch, p_b0, R_b)
            R_pb = torch.einsum("nji,njk->nik", R_b, R_w)
            off = torch.einsum("nji,nj->ni", R_pb, gp_b - obj_b)
            self.off_palm = torch.where(m[:, None], off, self.off_palm)
            obj_goal = self._target_b() + torch.tensor([0.0, 0.0, self.cfg.lift_dz], device=self.dev)
            q_goal, p, perr = self._ik_object(obj_goal, self.goal)
            self.p_goal = torch.where(m[:, None], obj_goal, self.p_goal)   # PLACE/TRANSPORT: the OBJECT goal
            self.ik_pos_err[:, TRANSPORT] = torch.where(m, perr, self.ik_pos_err[:, TRANSPORT])
            self._enter(m, TRANSPORT, self._start_segment(m, q_goal))

        def _start_lower(self, m):
            obj_goal = self._target_b() + torch.tensor([0.0, 0.0, self.cfg.place_dz], device=self.dev)
            q_goal, _, perr = self._ik_object(obj_goal, self.goal)
            self.p_goal = torch.where(m[:, None], obj_goal, self.p_goal)
            self.ik_pos_err[:, PLACE] = torch.where(m, perr, self.ik_pos_err[:, PLACE])
            self._add_planned(m, PLACE, self._start_segment(m, q_goal))
            self.sub[m] = 1

        def _enter_release(self, m):
            self.rr.engage(m, self.q_t)
            self._enter(m, RELEASE, self.planned[:, RELEASE])

        # ------------------------------------------------------------------ step
        def step(self, target_w: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
            c, dt = self.cfg, self.dt
            ar = torch.arange(self.n, device=self.dev)
            q = self.robot.data.joint_pos.torch[:, self.joint_ids]
            p_b0, R_b = self._base_pose()
            gp_w, _ = self._gp_world()
            gp_b = self._to_base(gp_w, p_b0, R_b)
            obj_w = self.obj.data.root_pos_w.torch
            obj_b = self._to_base(obj_w, p_b0, R_b)
            tgt_b = self._to_base(target_w, p_b0, R_b)
            self.fk_err = torch.maximum(self.fk_err, torch.linalg.norm(fk_grasp_point(q)[0] - gp_b, dim=-1))
            left, right = _pad_positions(self.env, None)
            span = torch.linalg.norm(left - right, dim=1)

            self.t_phase += dt
            ph = self.phase.clone()
            live = ph < DONE
            self.actual[ar[live], ph[live]] += dt
            over = self.t_phase > self._timeout(ph.clamp(max=RETREAT))
            done = self._seg_done()
            arrived = self._arrived(q)
            ended = arrived | (done & over)          # a segment phase is over: arrived, or its time-out

            # APPROACH: lift-only via point first when the direct line would sweep the table
            via_next = (ph == APPROACH) & self.has_via & done
            if via_next.any():
                self.has_via &= ~via_next
                self._start_segment(via_next, self.via_goal)
            m = (ph == APPROACH) & ~via_next & ~self.has_via & ended
            self.timed_out[m & ~arrived, APPROACH] = True
            self._update_offset(m, q)
            self._enter(m, PRE_GRASP, 0.0)
            # PRE_GRASP: closed-loop check at the pre-grasp pose; re-target the waypoint with the measured
            # static offsets when the grasp point is off (budgeted), then DESCEND
            m = (ph == PRE_GRASP) & ended
            if m.any():
                self._update_offset(m, q)
                err = torch.linalg.norm(self.p_goal - gp_b, dim=-1)
                fix = m & (err > c.pre_grasp_tol) & (self.corrections[:, PRE_GRASP] < c.max_corrections)
                self.timed_out[m & ~arrived, PRE_GRASP] = True
                if fix.any():
                    self.corrections[fix, PRE_GRASP] += 1
                    self._add_planned(fix, PRE_GRASP, self._start_segment(fix, self.goal.clone()))
                go = m & ~fix
                if go.any():
                    self._enter_descend(go)
            # DESCEND (the close is commanded pre_close_s before its planned end) -> CLOSE
            m = (ph == DESCEND) & ended
            self.timed_out[m & ~arrived, DESCEND] = True
            if m.any():
                self._enter_close(m)
            # CLOSE -> LIFT: fingers stalled on something cube-sized (proprioceptive), or the time-out
            m = ph == CLOSE
            latch = getattr(self.grip_term, "_open_left", None)
            latched = (latch > 0) if latch is not None else torch.zeros_like(m)
            stalled = (span - self.prev_span).abs() < 2e-4
            self.stall_ctr = torch.where(m & stalled & ~latched & (span < 0.105), self.stall_ctr + 1,
                                         torch.zeros_like(self.stall_ctr))
            go = m & ((self.stall_ctr >= 3) | over)
            self.timed_out[go & (self.stall_ctr < 3), CLOSE] = True
            if go.any():
                self._enter_lift(go)
            # LIFT -> TRANSPORT
            m = (ph == LIFT) & ended
            self.timed_out[m & ~arrived, LIFT] = True
            if m.any():
                self._enter_transport(m)
            # TRANSPORT -> PLACE
            m = (ph == TRANSPORT) & ended
            self.timed_out[m & ~arrived, TRANSPORT] = True
            self._update_offset(m & arrived, q)
            self.sub[m] = 0
            self._enter(m, PLACE, 0.0)
            # PLACE, over the target: correct the OBJECT's xy (budgeted), then lower
            m = (ph == PLACE) & (self.sub == 0) & ended
            if m.any():
                err = torch.zeros(self.n, 3, device=self.dev)
                err[:, :2] = (tgt_b - obj_b)[:, :2]
                fix = m & (torch.linalg.norm(err, dim=-1) > c.place_tol) & (self.corrections[:, PLACE] < c.max_corrections)
                if fix.any():
                    self.corrections[fix, PLACE] += 1
                    self.bias = torch.where(fix[:, None], self.bias + err, self.bias)
                    q_goal, _, _ = self._ik_object(self.p_goal, self.goal)
                    self._add_planned(fix, PLACE, self._start_segment(fix, q_goal))
                go = m & ~fix
                if go.any():
                    self._start_lower(go)
            # PLACE, lowering: the cube is down once its LOWEST corner is within lower_contact_dz of the
            # table top (a cube held slightly tilted touches with an edge while its centre is still mm
            # above the rest height). Checked every step: on touch the target is brought back to the
            # measured pose (a short planned unload, so the arm never keeps pressing), then RELEASE. A
            # segment that ends with the cube still high lowers the remaining height (budgeted).
            R_o = matrix_from_quat(self.obj.data.root_quat_w.torch)
            low = obj_w[:, 2] - self.half * R_o[:, 2, :].abs().sum(-1)
            high = low - self.obs.table_top
            touch = (ph == PLACE) & (self.sub == 1) & (high < c.lower_contact_dz)
            if touch.any():
                q_hold = q.clone()
                self._add_planned(touch, PLACE, self._start_segment(touch, q_hold))
                self.sub[touch] = 2
            m = (ph == PLACE) & (self.sub == 1) & done & ~touch
            if m.any():
                more = m & (self.lower_corr < c.max_corrections)
                if more.any():
                    self.lower_corr[more] += 1
                    self.corrections[more, PLACE] += 1
                    self.bias[:, 2] = torch.where(more, self.bias[:, 2] - high, self.bias[:, 2])
                    q_goal, _, _ = self._ik_object(self.p_goal, self.goal)
                    self._add_planned(more, PLACE, self._start_segment(more, q_goal))
                rel = m & ~more
                self.timed_out[rel, PLACE] = True
                if rel.any():
                    self._enter_release(rel)
            m = (ph == PLACE) & (self.sub == 2) & done
            if m.any():
                self._enter_release(m)

            # ---------------- targets: the planned law, or the release-retreat controller
            self.k_seg += 1
            q_t = segment_target_raw(self._seg_q0, self._seg_dq, self._seg_law, self._seg_steps, self.k_seg)
            pre_close = (self.phase == DESCEND) & (self._seg_steps - self.k_seg <= round(c.pre_close_s / dt))
            grip_close = ((self.phase >= CLOSE) & (self.phase <= PLACE)) | pre_close
            eng = self.rr.engaged
            if eng.any():
                force = None
                if getattr(self.env.cfg, "pickplace_criteria", None) is not None:
                    from hsrlab.mdp.pickplace import tracker

                    t = tracker(self.env)
                    force = torch.stack([t.force_l, t.force_r], dim=1)
                dist = box_distance(torch.stack([left, right], 1), obj_w, self.obj.data.root_quat_w.torch,
                                    self.half).amin(dim=1)
                q_rr, opened = self.rr.step(q, span, dist, obj_w, contact_force=force, target_pos=target_w)
                q_t = torch.where(eng[:, None], q_rr, q_t)
                grip_close = torch.where(eng, ~opened, grip_close)
                st = self.rr.state
                to_ret = eng & (self.phase == RELEASE) & (st >= RR_RETREAT) & (st != HOLD)
                self._enter(to_ret, RETREAT, self.planned[:, RETREAT])
                fin = eng & (st == HOLD) & (self.phase < DONE)
                failed = fin & (self.rr.fail != 0)
                if failed.any():
                    ids = failed.nonzero(as_tuple=True)[0]
                    self.timed_out[ids, self.phase[ids]] = True
                self._enter(fin, DONE, 0.0)
            self.close_cmd = grip_close
            self.prev_span = span
            return self._guard_and_encode(q_t, ar), grip_close

        def _guard_and_encode(self, q_t, ar):
            """Applied target: joint limits, rate guard, EMA inversion / encoding (shared with DEV02-REFS)."""
            c, dt = self.cfg, self.dt
            # ---------------- applied target: joint limits, rate guard, EMA inversion
            prev_applied = self.robot.data.joint_pos_target.torch[:, self.joint_ids]
            q_t = torch.maximum(torch.minimum(q_t, self.hi), self.lo)
            step_cap = c.guard_frac * self.vmax * dt
            d = q_t - prev_applied
            clip = (d.abs() > step_cap + 1e-6).any(-1)
            self.guard_clips += clip.long()
            self.guard_by_phase[ar, self.phase] += clip.long()
            q_t = prev_applied + d.clamp(-step_cap, step_cap)
            self.q_t = q_t
            if getattr(self.term, "is_bounded_relative", False):
                # DEV02-RELACT: the relative term integrates q_cmd += a * delta; send the step to q_t.
                return ((q_t - self.term.q_cmd) / self.term.delta).clamp(-1.0, 1.0)
            x = q_t if self.alpha is None else ema_inverse(q_t, getattr(self.term, "_prev_applied_actions", prev_applied),
                                                           self.alpha)
            return encode_to_limits(x, self.lo, self.hi)

        # ------------------------------------------------------------------ reporting
        def describe(self, i: int) -> dict:
            P = len(PHASE_NAMES)
            seen = [k for k in range(DONE) if self.phase_reached[i, k]]
            return {
                "last_phase": PHASE_NAMES[int(self.phase[i])],
                "phases_reached": [PHASE_NAMES[k] for k in range(P) if self.phase_reached[i, k]],
                "planned_s": {PHASE_NAMES[k]: round(float(self.planned[i, k]), 3) for k in range(DONE)},
                "planned_at_entry_s": {PHASE_NAMES[k]: round(float(self.planned_entry[i, k]), 3) for k in seen},
                "actual_s": {PHASE_NAMES[k]: round(float(self.actual[i, k]), 3) for k in seen},
                "phase_timeouts": [PHASE_NAMES[k] for k in range(DONE) if self.timed_out[i, k]],
                "corrections": {PHASE_NAMES[k]: int(self.corrections[i, k]) for k in range(P)
                                if int(self.corrections[i, k])},
                "planned_total_s": round(float(self.plan_total[i]), 3),
                "approach_line_clearance_m": round(float(self.approach_clearance[i]), 4),
                "approach_via_point": bool(self.via_used[i]),
                "ik_pos_err_m": {PHASE_NAMES[k]: round(float(self.ik_pos_err[i, k]), 4) for k in seen
                                 if float(self.ik_pos_err[i, k]) > 0},
                "ik_tilt_rad": {PHASE_NAMES[k]: round(float(self.ik_tilt[i, k]), 3) for k in seen
                                if float(self.ik_tilt[i, k]) > 0},
                "lift_offset_m": round(float(self.offset[i, 0]), 4),
                "fk_model_err_max_m": round(float(self.fk_err[i]), 5),
                "rate_guard_clips": int(self.guard_clips[i]),
                "rate_guard_clips_by_phase": {PHASE_NAMES[k]: int(self.guard_by_phase[i, k]) for k in range(P)
                                              if int(self.guard_by_phase[i, k])},
                "tau_s": [round(float(v), 3) for v in self.tau[i]],
                "gain": [round(float(v), 3) for v in self.gain[i]],
            }

    _TA_CLS = TimeAwarePickPlace
    return _TA_CLS


def segment_target_raw(q0, dq, law, steps, k):
    """:func:`segment_target` on raw tensors (the integration keeps padded per-env laws)."""
    L = law.shape[-1]
    idx = (k - 1).clamp(0, L - 1)
    s = torch.gather(law, 2, idx[:, None, None].expand(-1, law.shape[1], 1))[..., 0]
    s = torch.where((k >= steps)[:, None], torch.ones_like(s), s)
    s = torch.where((k <= 0)[:, None], torch.zeros_like(s), s)
    return q0 + dq * s


def __getattr__(name):
    if name == "TimeAwarePickPlace":
        return _time_aware_class()
    raise AttributeError(name)


__all__ = ["APPROACH", "CLOSE", "DESCEND", "DONE", "GRASP_POINT_PALM", "IKWeights", "IK_FREE", "IK_HOLD", "LIFT",
           "Obstacles", "PHASE_NAMES", "PLACE", "PRE_GRASP", "RELEASE", "RETREAT", "Segment", "TRANSPORT",
           "TimeAwareCfg", "face_candidates", "fk_chain", "fk_grasp_point", "hand_points", "ik_residual",
           "lag_compensated_law", "line_clearance", "min_clearance", "plan_segment", "segment_scaling",
           "segment_target", "segment_target_raw", "solve_ik", "trapezoid_pos", "trapezoid_time"]
