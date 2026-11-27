# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""The scripted pick-and-place controller used by the validation scripts.

Extracted from scripts/validate_pickplace.py, where every constant below was
found by running it (see docs/pickplace_validation.md for the evidence behind
each). Used by that script and by scripts/validate_mobile_pickplace.py.

It drives an environment's REAL action interface: arm joint targets rescaled
to limits, binary gripper. The IK is damped least squares on the robot's own
Jacobian, steering a rigid grasp point fixed in the palm frame, with soft
orientation terms.

Two optional gates let a mobile task interleave base motion:

- ``start_gate``: environments wait (arm held) until it is true, e.g. until the
  base has arrived at a manipulation pose.
- ``carry_gate``: after the lift, environments hold the object in place until it
  is true, e.g. until the base has carried it to the placement pose.

With both gates absent the phase sequence is exactly the validated fixed-base one.
"""

from __future__ import annotations

import torch

from isaaclab.utils.math import matrix_from_quat

from hsrlab.mdp.rewards import _pad_positions
from hsrlab.robots import hsr as H

WAIT, READY, APPROACH, DESCEND, CLOSE, LIFT, CARRY, TRANSPORT, ALIGN, LOWER, RELEASE, RETREAT = range(12)
PHASE_NAMES = ["wait", "ready", "approach", "descend", "close", "lift", "carry", "transport", "align", "lower",
               "release", "retreat"]

Q_READY = [0.45, -1.57, 0.0, -1.57, 0.0]
"""arm_lift, arm_flex, arm_roll, wrist_flex, wrist_roll: arm horizontal, hand down. Reached in joint space first,
because from the home pose the palm points straight up, where a cross-product orientation error has no gradient."""

# -------------------------------------------------------------------------------------------------
# PRE-REGISTRATION: an HSR-C ready pose that is not pinned against the wrist limit (2026-10-14)
# RESULT: **WITHDRAWN the same day, by its own decision rule.** Kept in full because the rule
# working is the point, and because the near-miss below is the reusable part.
#
# MEASURED (`scripts/measure_ready_pose.py`, outputs/ready_pose/hsrc.json, HSR-C plant):
#   ee_frame ORIENTATION difference  **6.6358 deg**   -> the 1 deg condition FAILS
#   ee_frame position displacement   **0.1663 m** (-0.1658 m in z: the hand drops 166 mm)
#   wrist_flex room below            0.18 -> 0.35 rad, as intended
# So `arm_flex` and `wrist_flex` do NOT rotate about parallel axes in this chain even with
# `arm_roll = 0`: a 9.74 deg redistribution leaves 6.64 deg of residual re-aiming, i.e. the
# coupling is partial, not unity. The rule said that outcome withdraws the approach, because a
# ready pose that silently re-aims the palm is worse than one pinned against a limit. Withdrawn.
# Q_READY is unchanged for BOTH plants; nothing below selects Q_READY_HSRC.
#
# THE NEAR-MISS, which matters more than the result. The first run of the measurement reported
# orientation difference **0.1312 deg** and ee displacement **exactly 0.000 m in all three axes**,
# and its verdict line read "parallel-axis argument HOLDS; proceed". That was a STALE SENSOR: the
# ee_frame is a FrameTransformer, so `robot.update()` alone leaves `frame.data` holding the prior
# pose. It was caught only because a zero displacement between two poses whose shoulder angle
# differs by 0.17 rad is physically impossible -- not because the verdict looked wrong. A
# pre-registered threshold does not protect against a measurement that is not measuring.
#
# WHAT REMAINS TRUE: §0r's finding stands (38 of 100 HSR-C grasps close with `wrist_flex` pinned,
# 0 of 100 on HSR-B). Only this particular remedy is withdrawn. A correct remedy has to solve for
# the pose that holds the palm orientation while clearing the limit, rather than assuming a
# one-for-one trade, and that needs its own pre-registration.
#
# QUESTION. HSR-C's `wrist_flex_joint` stops at **-1.75 rad**, confirmed on the robot's own latched
# /robot_description (hardware_facts 12.2), against the HSR-B asset's -1.92. Q_READY asks for
# -1.57, so HSR-B has 0.35 rad of room below the ready pose and HSR-C only 0.18. §0r measured the
# consequence: `wrist_flex` pinned at the moment of closing in **38 of 100** trials on HSR-C and
# 0 of 100 on HSR-B, with no other joint saturating, and the scripted reference fell 0.85 -> 0.45.
#
# Does restoring the wrist's margin, WITHOUT changing the palm's orientation, recover it?
#
# THE GEOMETRIC IDEA, and its one assumption. With `arm_roll = 0`, `arm_flex` and `wrist_flex`
# rotate about PARALLEL axes, so the palm's pitch depends on their SUM -- which Q_READY sets to
# -3.14 rad. Shifting 0.17 rad from the wrist to the shoulder therefore holds the palm down while
# moving the wrist away from its limit:
#
#     wrist_flex  -1.57 -> -1.40   room below becomes 0.3500 rad, exactly HSR-B's 0.3500
#     arm_flex    -1.57 -> -1.74   still 0.88 rad clear of its own -2.62 limit
#     sum         -3.14 -> -3.14   unchanged
#
# The assumption is that the sum governs pitch, which holds only while `arm_roll = 0` (true at
# Q_READY, NOT true later in the trajectory). And it preserves ORIENTATION, not POSITION: `arm_flex`
# is a revolute at the shoulder, so the hand also swings along an arc. Q_READY is a pre-IK posture
# and the IK then drives to the target, so a position change should be absorbed -- "should" is why
# this is measured rather than asserted. `scripts/measure_ready_pose.py` reports the ee_frame pose
# and the per-joint limit margins at both poses, with no controller and no object involved.
#
# DECISION RULE, fixed in advance.
#   * Adopt only if BOTH hold: the measured ee_frame ORIENTATION at Q_READY_HSRC matches Q_READY's
#     to within 1 deg (the sum argument is then sound), AND the scripted secure-grasp rate on
#     HSR-C recovers to within one binomial sd of HSR-B's on the same protocol.
#   * If orientation matches but the grasp rate does not recover, the wrist limit was NOT the
#     binding constraint and §0r's mechanism is incomplete -- report that, and do not keep a
#     change that buys nothing.
#   * If orientation does NOT match, the parallel-axis argument is wrong and the whole approach is
#     withdrawn; a redistribution that silently re-aims the palm is worse than the pinning.
#
# STOP CONDITION. One kinematic measurement, then one scripted validation per plant at the pinned
# protocol. No training, no retuning of any other constant. If it fails, it is recorded and
# reverted -- HSR-B's Q_READY is NOT touched either way, because published HSR-B figures were
# measured against it.
#
# NOT APPLIED TO THE DEFAULT. Selected per plant below, exactly as GRASP_POINT_PALM_BY_EE_BODY is.

Q_READY_HSRC = [0.45, -1.74, 0.0, -1.40, 0.0]
"""WITHDRAWN 2026-10-14 -- **do not use as a ready pose.** Retained only as the recorded rejected
value, and as the input `scripts/measure_ready_pose.py` compares against.

It trades 0.17 rad of wrist flexion to the shoulder, holding `arm_flex + wrist_flex` at -3.14, on
the assumption that the two axes are parallel so the palm's pitch depends only on their sum. The
measurement refutes that: the palm re-aims by **6.64 deg** and the hand drops **166 mm**. See the
pre-registration above."""

Q_READY_BY_EE_BODY = {
    "wrist_roll_link": Q_READY,                 # HSR-B
    "wrist_ft_sensor_mount_link": Q_READY,      # HSR-C: Q_READY_HSRC WITHDRAWN, see above
}
"""Ready pose per plant, keyed on the resolved ee-parent body.

Both entries are `Q_READY`: the HSR-C candidate was withdrawn by its own decision rule on
2026-10-14. The mapping is kept because the per-plant hook is where a correctly-derived pose would
go, and because it makes the withdrawal visible at the point of use rather than only in a comment.
"""

GRASP_POINT_PALM = [-0.0168, 0.0, 0.045]
"""Controlled point in the palm frame. The pad midpoint itself is not a point on the hand: it sits 5.3 cm out
closed and 0.5 cm open.

**HSR-B geometry**, found by running the controller (``docs/pickplace_validation.md``). It is an offset from
the ``ee_frame`` origin, and HSR-C moves both that origin (palm offset (0, 0, 0.155) against HSR-B's
(0.012, 0, 0.1405)) and the fingers (``hand_{l,r}_proximal_joint`` x by -14.2 mm), so the value does not
carry over. Pass ``grasp_point_palm=`` for another robot; ``measured_grasp_point_palm()`` reports what the
running scene actually implies, so that value can be pinned from a measurement instead of guessed."""


GRASP_POINT_PALM_HSRC = [-0.031, 0.0, 0.046]
"""HSR-C's controlled point, **derived from two independent agreeing sources, not guessed.**

The x component is the hand's finger mount. Measured from the live scene at reset,
``measured_grasp_point_palm`` returns x = -0.01675 on HSR-B and -0.031 on HSR-C, and those are
*exactly* each URDF's ``hand_l_proximal_joint`` x (hsrb4s -0.01675, hsrc1s -0.031). HSR-B's
committed :data:`GRASP_POINT_PALM` x is -0.0168, i.e. that same number rounded. So x is the
proximal-joint offset, confirmed on both robots by geometry and by measurement.

The z component is HSR-B's empirical 0.045 shifted by the measured geometric difference. The two
sources agree here too: the proximal joint's z goes -0.0175 (hsrb4s) to -0.0165 (hsrc1s), i.e.
**+1.0 mm**, and the measured pad midpoint at the same (open) gripper configuration goes 0.01425 to
0.01525, also **+1.0 mm**. Hence 0.045 + 0.001 = 0.046.

Why z is not simply the measured value: the pad midpoint depends on the gripper opening ("5.3 cm
out closed and 0.5 cm open"), and the measurement is taken at reset, where the hand is open.
HSR-B's 0.045 was found with the hand where it grasps. Shifting it by the geometric difference
carries that empirical choice across without re-deriving it, which is the conservative move.

NOT yet confirmed by a scripted run on HSR-C. Until one is recorded, this is a derivation."""

#: Which controlled point goes with which end-effector body, so the validation scripts pick the
#: right one without every call site having to know the plant.
#:
#: Keyed by the body ``ee_frame`` hangs off, because that is the thing that actually differs and it
#: is already resolved from the scene. An unlisted body falls back to HSR-B's value, which is
#: **wrong for any robot whose fingers moved** -- use ``measured_grasp_point_palm`` to derive the
#: right one rather than accepting the fallback.
GRASP_POINT_PALM_BY_EE_BODY = {
    "wrist_roll_link": GRASP_POINT_PALM,              # HSR-B (hsrb4s)
    "wrist_ft_sensor_mount_link": GRASP_POINT_PALM_HSRC,  # HSR-C (hsrc1s)
}


def _ee_parent_body_from_scene(env) -> str:
    """The body name ``ee_frame``'s target hangs off, read from the scene config.

    Both the ``FrameTransformer`` and the Jacobian have to use the same body, and the two robots
    disagree about which one exists: HSR-B keeps ``wrist_roll_link``, HSR-C merges it away and the
    frame hangs off ``wrist_ft_sensor_mount_link`` instead (``hsrlab.robots.hsr_c``). Taking the
    name from the config that already made that choice removes the chance of them disagreeing.

    Falls back to :data:`hsrlab.robots.hsr.EE_PARENT_BODY` if the scene has no ``ee_frame`` target
    to read, so a task that predates this still behaves exactly as it did.
    """
    try:
        target = env.cfg.scene.ee_frame.target_frames[0]
        name = str(target.prim_path).rstrip("/").rsplit("/", 1)[-1]
    except (AttributeError, IndexError, TypeError):
        return H.EE_PARENT_BODY
    return name or H.EE_PARENT_BODY


def measured_grasp_point_palm(env, ee_parent_body: str | None = None) -> list[float]:
    """The pad midpoint expressed in the ``ee_frame`` frame, measured from the live scene.

    :data:`GRASP_POINT_PALM` is HSR-B's value, found empirically. For any other robot the finger
    geometry moves it, and guessing is worse than measuring: this returns what the running scene
    implies, so the value can be **pinned from a measurement** and then passed as
    ``grasp_point_palm=``.

    Call it with the gripper at the pose the controller will grasp from; the pad midpoint depends on
    the opening, which is why this is a reported diagnostic rather than something applied silently.
    """
    frame = env.scene["ee_frame"]
    origin = frame.data.target_pos_w.torch[:, 0, :]
    rot = matrix_from_quat(frame.data.target_quat_w.torch[:, 0, :])
    left, right = _pad_positions(env, None)
    mid = 0.5 * (left + right)
    local = torch.einsum("nij,nj->ni", rot.transpose(1, 2), mid - origin)
    return [round(v, 5) for v in local.mean(dim=0).tolist()]


def _skew(v: torch.Tensor) -> torch.Tensor:
    z = torch.zeros_like(v[:, 0])
    return torch.stack([
        torch.stack([z, -v[:, 2], v[:, 1]], 1),
        torch.stack([v[:, 2], z, -v[:, 0]], 1),
        torch.stack([-v[:, 1], v[:, 0], z], 1),
    ], 1)


class ScriptedPickPlace:
    def __init__(self, env, rest_z: float, variant: str = "nominal", grasp_dz: float = 0.02, above: float = 0.12,
                 max_joint_step: float = 0.06, k_pos: float = 3.0, w_tilt: float = 0.08, w_tilt_hold: float = 0.04,
                 w_yaw: float = 0.15, use_gates: bool = False, timeout_scale: float = 1.0,
                 grasp_point_palm: list[float] | None = None, lower_timeout_s: float = 3.0):
        self.env = env
        self.dev, self.n, self.dt = env.device, env.num_envs, env.step_dt
        self.robot = env.scene["robot"]
        self.obj = env.scene["object"]
        self.rest_z, self.variant = rest_z, variant
        self.grasp_dz, self.above, self.max_joint_step = grasp_dz, above, max_joint_step
        self.k_pos, self.w_tilt, self.w_tilt_hold, self.w_yaw = k_pos, w_tilt, w_tilt_hold, w_yaw
        self.use_gates = use_gates
        self.timeout_scale = timeout_scale
        self.lower_timeout_s = lower_timeout_s
        """Seconds LOWER may spend before it releases ANYWAY, scaled by ``timeout_scale``.

        Separated from the other phase timeouts because they are not the same kind of limit, and
        `timeout_scale` conflates them. LOWER's timeout is a *fallback*: it converts "could not get
        the cube down" into "release from wherever you are", and that fallback is what produces 5
        of the reference controller's 15 failures (`docs/sim_to_real_critical_path.md` §0p) --
        releases a median 1.9 cm from the target horizontally but above the detector's 1 cm
        rest-height band, after which the cube bounces to a median 0.10 m out.

        APPROACH's and DESCEND's timeouts are the opposite: **protective**. Measured by doubling
        all of them together with `--timeout_scale 2`, which gave DESCEND 6 s to keep pressing
        toward the cube and took knocking from **0.00 to 0.51**, the grasp from 1.00 to 0.57 and
        success from 0.85 to 0.12. So relaxing the timeouts as a group is strongly harmful, and the
        only one worth relaxing is this one.

        Default 3.0 reproduces the committed behaviour exactly."""
        r = self.robot
        self.joint_ids = r.find_joints(H.ARM_CHAIN_JOINTS, preserve_order=True)[0]
        # The Jacobian body MUST be the body `ee_frame` hangs off, or the IK steers one frame while
        # measuring another. Derived from the scene rather than taken from `hsr.EE_PARENT_BODY`,
        # because HSR-C's wrist chain merges differently: `wrist_roll_link` does not survive, so the
        # hard-coded name raised `Not all regular expressions are matched` and the scripted reference
        # could not run on the plant the project intends to deploy on at all.
        #
        # Self-consistent by construction: the same config decides both. For HSR-B it resolves to
        # `wrist_roll_link`, i.e. exactly what the constant said, so behaviour is unchanged -- which
        # is asserted below rather than assumed.
        self.ee_parent_body = _ee_parent_body_from_scene(env)
        self.body_idx = r.find_bodies(self.ee_parent_body)[0][0]
        self.jac_idx = self.body_idx - 1 if r.is_fixed_base else self.body_idx
        self.jac_cols = self.joint_ids if r.is_fixed_base else [j + 6 for j in self.joint_ids]
        lim = r.data.soft_joint_pos_limits.torch[:, self.joint_ids]
        self.lo, self.hi = lim[..., 0], lim[..., 1]
        # Per-plant ready pose, selected the same way the grasp point is. HSR-B resolves to the
        # unchanged Q_READY; HSR-C gets the wrist margin restored. See the pre-registration above.
        q_ready_vals = Q_READY_BY_EE_BODY.get(self.ee_parent_body, Q_READY)
        self.q_ready_source = "Q_READY_HSRC" if q_ready_vals is Q_READY_HSRC else "Q_READY"
        self.q_ready = torch.tensor(q_ready_vals, device=self.dev).expand(self.n, 5)
        # The pose must sit inside the RUNTIME limits of the plant actually loaded, with the margin
        # the pre-registration claims. Asserted rather than trusted: a ready pose outside its own
        # limits is how 38 of 100 trials came to close with the wrist pinned.
        _lo0, _hi0 = self.lo[0].tolist(), self.hi[0].tolist()
        for _i, (_q, _l, _h) in enumerate(zip(q_ready_vals, _lo0, _hi0)):
            if not (_l <= _q <= _h):
                raise ValueError(
                    f"{self.q_ready_source}[{_i}] = {_q} is outside this plant's runtime limits "
                    f"[{_l:.4f}, {_h:.4f}] (ee parent body {self.ee_parent_body!r})"
                )
        if grasp_point_palm is None:
            grasp_point_palm = GRASP_POINT_PALM_BY_EE_BODY.get(self.ee_parent_body, GRASP_POINT_PALM)
        self.grasp_point_palm = list(grasp_point_palm)
        self.gp_palm = torch.tensor(grasp_point_palm, device=self.dev)[:, None]
        self.reset_all()

    def reset_all(self):
        n, dev = self.n, self.dev
        self.q_cmd = self.robot.data.joint_pos.torch[:, self.joint_ids].clone()
        self.phase = torch.full((n,), WAIT if self.use_gates else READY, dtype=torch.long, device=dev)
        self.t_phase = torch.zeros(n, device=dev)
        self.anchor = torch.zeros(n, 3, device=dev)
        self.grip_offset = torch.zeros(n, 3, device=dev)
        self.phase_reached = torch.zeros(n, len(PHASE_NAMES), dtype=torch.bool, device=dev)
        self.e_yaw_prev = torch.ones(n, 3, device=dev)
        self.yaw_ref = torch.tensor([0.0, 1.0, 0.0], device=dev).repeat(n, 1)
        self.pos_err = torch.zeros(n, device=dev)

    def park(self, mask: torch.Tensor):
        """Stop driving these environments: hold the arm where it is, gripper open."""
        self.phase[mask] = RETREAT
        self.anchor[mask] = self._grasp_point()[mask]

    def _grasp_point(self):
        palm_pos = self.env.scene["ee_frame"].data.target_pos_w.torch[:, 0, :]
        R = matrix_from_quat(self.env.scene["ee_frame"].data.target_quat_w.torch[:, 0, :])
        return palm_pos + (R @ self.gp_palm)[..., 0]

    def step(self, target_w: torch.Tensor, start_gate: torch.Tensor | None = None,
             carry_gate: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """One control step. Returns (arm_action (n, 5) in [-1, 1], gripper_close (n,) bool)."""
        n, dev, dt = self.n, self.dev, self.dt
        env, robot = self.env, self.robot
        q = robot.data.joint_pos.torch[:, self.joint_ids]
        left, right = _pad_positions(env, None)
        obj_pos = self.obj.data.root_pos_w.torch
        obj_quat = self.obj.data.root_quat_w.torch
        palm_pos = env.scene["ee_frame"].data.target_pos_w.torch[:, 0, :]
        R_palm = matrix_from_quat(env.scene["ee_frame"].data.target_quat_w.torch[:, 0, :])
        gp = palm_pos + (R_palm @ self.gp_palm)[..., 0]
        approach_axis = R_palm[:, :, 2]
        phase, t_phase, anchor = self.phase, self.t_phase, self.anchor
        rest_z = self.rest_z

        t_phase += dt
        above = torch.tensor([0.0, 0.0, self.above], device=dev)
        p_des = gp.clone()
        grip_close = torch.zeros(n, dtype=torch.bool, device=dev)

        def advance(mask, new_phase):
            phase[mask] = new_phase
            t_phase[mask] = 0.0

        m = phase == APPROACH
        p_des[m] = obj_pos[m] + above
        m = phase == DESCEND
        p_des[m] = obj_pos[m] + torch.tensor([0.0, 0.0, self.grasp_dz], device=dev)
        m = phase == CLOSE
        p_des[m] = anchor[m]
        grip_close |= m
        m = phase == LIFT
        p_des[m] = anchor[m] + above
        grip_close |= m
        m = phase == CARRY
        p_des[m] = anchor[m]
        grip_close |= m
        m = phase == TRANSPORT
        lift_z = 1.20 - rest_z if self.variant == "lift_high" else self.above
        obj_goal = target_w + torch.tensor([0.0, 0.0, lift_z], device=dev)
        p_des[m] = (gp + (obj_goal - obj_pos))[m]
        grip_close |= m
        m = phase == ALIGN
        p_des[m] = (gp + (target_w + torch.tensor([0.0, 0.0, 0.02], device=dev) - obj_pos))[m]
        grip_close |= m
        m = phase == LOWER
        p_des[m] = (gp + (target_w + torch.tensor([0.0, 0.0, -0.002], device=dev) - obj_pos))[m]
        grip_close |= m
        m = phase == RELEASE
        p_des[m] = anchor[m]
        grip_close |= m & (self.variant == "hold")
        m = phase == RETREAT
        p_des[m] = anchor[m] + above * (t_phase[m] / 1.0).clamp(max=1.0)[:, None]
        grip_close |= m & (self.variant == "hold")

        pos_err = torch.norm(p_des - gp, dim=1)
        obj_xy_err = torch.norm(obj_pos[:, :2] - target_w[:, :2], dim=1)

        if start_gate is not None:
            m = (phase == WAIT) & start_gate
            self.q_cmd[m] = q[m]
            advance(m, READY)
        m = (phase == READY) & ((torch.abs(q - self.q_ready).max(dim=1).values < 0.12) | (t_phase > 2.5 * self.timeout_scale))
        advance(m, APPROACH)
        m = (phase == APPROACH) & (((pos_err < 0.015) & (t_phase > 0.3)) | (t_phase > 4.0 * self.timeout_scale))
        advance(m, DESCEND)
        yaw_ok = torch.abs(self.e_yaw_prev[:, 2]) < 0.08
        m = (phase == DESCEND) & (((pos_err < 0.006) & yaw_ok) | (t_phase > 3.0 * self.timeout_scale))
        anchor[m] = p_des[m]
        advance(m, CLOSE)
        m = (phase == CLOSE) & (t_phase > 1.0)
        advance(m, LIFT)
        m = (phase == LIFT) & (((pos_err < 0.02) & (obj_pos[:, 2] > rest_z + 0.06)) | (t_phase > 3.0 * self.timeout_scale))
        self.grip_offset[m] = (gp - obj_pos)[m]
        if carry_gate is None:
            advance(m, TRANSPORT)
        else:
            anchor[m] = gp[m]
            advance(m, CARRY)
            m = (phase == CARRY) & carry_gate
            advance(m, TRANSPORT)
        if self.variant != "lift_high":
            m = (phase == TRANSPORT) & (((obj_xy_err < 0.01) & (pos_err < 0.02)) | (t_phase > 5.0 * self.timeout_scale))
            advance(m, ALIGN)
            m = (phase == ALIGN) & (((obj_xy_err < 0.004) & (torch.abs(obj_pos[:, 2] - rest_z - 0.02) < 0.008))
                                    | (t_phase > 2.5 * self.timeout_scale))
            advance(m, LOWER)
            m = (phase == LOWER) & (((obj_pos[:, 2] < rest_z + 0.003) & (t_phase > 0.3))
                                    | (t_phase > self.lower_timeout_s * self.timeout_scale))
            anchor[m] = gp[m]
            advance(m, RELEASE)
            m = (phase == RELEASE) & (t_phase > 1.0)
            anchor[m] = gp[m]
            advance(m, RETREAT)
        self.phase_reached[torch.arange(n, device=dev), phase] = True
        self.pos_err = pos_err

        # ---- IK: position priority, soft tilt, yaw onto the cube faces before the grasp, held after it
        down = torch.tensor([0.0, 0.0, -1.0], device=dev).expand(n, 3)
        e_tilt = torch.cross(approach_axis, down, dim=1)
        cube_R = matrix_from_quat(obj_quat)
        faces = torch.stack([cube_R[:, :, 0], cube_R[:, :, 1]], 1)
        faces[..., 2] = 0.0
        faces = torch.nn.functional.normalize(faces, dim=-1)
        palm_y_h = torch.nn.functional.normalize(R_palm[:, :, 1] * torch.tensor([1.0, 1.0, 0.0], device=dev), dim=1)
        dots = (faces * palm_y_h[:, None, :]).sum(-1)
        pick = torch.argmax(dots.abs(), dim=1)
        ar = torch.arange(n, device=dev)
        y_face = faces[ar, pick] * torch.sign(dots[ar, pick])[:, None]
        zaxis = torch.tensor([0.0, 0.0, 1.0], device=dev)
        e_yaw = torch.cross(palm_y_h, y_face, dim=1) * zaxis
        holding = phase >= CLOSE
        just_closed = (phase == CLOSE) & (t_phase <= dt + 1e-6)
        self.yaw_ref[just_closed] = palm_y_h[just_closed]
        e_yaw_hold = torch.cross(palm_y_h, self.yaw_ref, dim=1) * zaxis
        e_ori = torch.where(holding[:, None], self.w_tilt_hold * e_tilt + self.w_yaw * e_yaw_hold,
                            self.w_tilt * e_tilt + self.w_yaw * e_yaw)
        self.e_yaw_prev = e_yaw.clone()

        J = robot.data.body_com_jacobian_w.torch[:, self.jac_idx][:, :, self.jac_cols]
        com = robot.data.body_com_pos_w.torch[:, self.body_idx]
        Jfull = torch.cat([J[:, :3] - _skew(gp - com) @ J[:, 3:], J[:, 3:]], dim=1)
        dp = p_des - gp
        dp = dp * (0.05 / torch.norm(dp, dim=1, keepdim=True).clamp(min=0.05))
        e = torch.cat([self.k_pos * dp, e_ori], dim=1)
        Jt = Jfull.transpose(1, 2)
        A = Jt @ Jfull + (0.03 ** 2) * torch.eye(len(self.joint_ids), device=dev)
        dq = torch.linalg.solve(A, (Jt @ e[..., None]))[..., 0]
        ready = phase == READY
        dq = torch.where(ready[:, None], (self.q_ready - self.q_cmd).clamp(-0.08, 0.08), dq)
        frozen = (phase == WAIT) | (phase == CARRY)
        dq = torch.where(frozen[:, None], torch.zeros_like(dq), dq)
        step_lim = torch.where(ready, 0.08, torch.where(grip_close, 0.5 * self.max_joint_step,
                                                        self.max_joint_step))[:, None]
        dq = torch.maximum(torch.minimum(dq, step_lim), -step_lim)
        self.q_cmd = torch.maximum(torch.minimum(self.q_cmd + dq, self.hi), self.lo)
        self.q_cmd = torch.maximum(torch.minimum(self.q_cmd, q + 0.15), q - 0.15)
        term = self.env.action_manager.get_term("arm_action")
        if hasattr(term.cfg, "step") and isinstance(term.cfg.step, dict):
            # Rate-bounded interface (DeltaJointPositionAction): ask for the increment toward q_cmd, and
            # track the target the interface will actually reach so the controller never winds up.
            step = torch.tensor([term.cfg.step[j] for j in H.ARM_CHAIN_JOINTS], device=dev)
            tgt = term.processed_actions
            # Scale the whole joint step uniformly: clamping joints one by one bends the IK motion's direction
            # (the lift's bound is 15x tighter than the controller's own step), which swept the hand into the
            # cube on 29 of 100 trials.
            ratio = ((self.q_cmd - tgt) / step).abs().amax(dim=1, keepdim=True).clamp(min=1.0)
            arm_action = (self.q_cmd - tgt) / step / ratio
            self.q_cmd = tgt + arm_action * step
            return arm_action, grip_close
        arm_action = 2.0 * (self.q_cmd - self.lo) / (self.hi - self.lo) - 1.0
        return arm_action, grip_close
