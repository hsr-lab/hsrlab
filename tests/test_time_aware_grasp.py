"""Unit tests of the time-aware Grasp reference (DEV02-REFS). No Isaac Sim, no environment.

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Covers: the phase sequence (TimeAwarePickPlace's, cut after
LIFT, ending in a HOLD with the gripper closed), the lift_high raise clipped to reachability, the lift segment
within 90 % of every limit, the table-proximity (finger-table contact proxy) geometry, and the v1 / v1.1 lift gain.
"""

from __future__ import annotations

import math

import pytest
import torch

from hsrlab.controllers import time_aware_grasp as G
from hsrlab.controllers import time_aware_pickplace as T

DT = 1.0 / 60.0
VMAX = torch.tensor([[0.2, 1.2, 2.0, 1.5, 1.5]])
TAU = torch.tensor([[0.422, 0.45, 0.45, 0.467, 0.467]])
LO = torch.tensor([[0.0, -2.62, -2.09, -1.92, -1.92]])
HI_V1 = torch.tensor([[0.613, 0.0, 3.84, 1.22, 3.67]])      # arm_lift reachable top through the 0.889 gain
REST_Z = 0.625


def _grasp_waypoint(x=0.45, y=0.08, yaw=0.4):
    """The time-aware grasp waypoint (grasp point 2 cm above the cube centre) from the PickPlace IK path."""
    p = torch.tensor([[x, y, REST_Z + 0.02]])
    Ro = torch.tensor([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0, 0, 1.0]])[None]
    faces = T.face_candidates(Ro)
    S = len(T.FLEX_SEEDS)
    seeds = T.ready_seeds(p).reshape(1, S, 1, 5).expand(1, S, 4, 5).reshape(-1, 5).clone()
    fc = faces[:, None].expand(1, S, 4, 3).reshape(-1, 3)
    seeds[:, 4] = T.roll_seed_for_heading(seeds, torch.atan2(fc[:, 1], fc[:, 0]), -1.92, 3.67)
    q, info = T.solve_ik(p.repeat(4 * S, 1), fc, seeds, LO.expand(4 * S, 5), HI_V1.expand(4 * S, 5))
    b = int(T.candidate_score(q.reshape(1, 4 * S, 5), torch.zeros(1, 5), info, 0.9 * VMAX, 1, 4 * S).argmin())
    return p, fc[b:b + 1], q[b:b + 1]


def test_phase_sequence_ends_in_hold_after_lift():
    names = G.PHASE_NAMES
    assert names[:T.LIFT + 1] == ["approach", "pre_grasp", "descend", "close", "lift"]
    assert G.TIMED_PHASES == ["approach", "pre_grasp", "descend", "close", "lift"]
    assert G.HOLD == T.DONE and names[G.HOLD] == "hold"
    assert len(names) == len(T.PHASE_NAMES)            # index-compatible with the PickPlace phase tensor
    assert G.GRASP_PHASES == (T.DESCEND, T.CLOSE)


def test_lift_high_raise_is_clipped_to_reachability():
    p, face, q_grasp = _grasp_waypoint()
    want = 1.20 - REST_Z
    dz, q_lift, perr = G.clip_lift(p, face, q_grasp, LO, HI_V1, want)
    assert 0.0 < dz.item() < want                      # 0.575 m is beyond the hand-down envelope: clipped
    assert perr.item() <= G.REACH_POS_TOL
    gp, Rp = T.fk_grasp_point(q_lift)
    assert gp[0, 2].item() == pytest.approx(p[0, 2].item() + dz.item(), abs=G.REACH_POS_TOL)
    _, R0 = T.fk_grasp_point(q_grasp)
    tilt0 = math.acos(max(-1.0, min(1.0, -R0[0, 2, 2].item())))
    assert math.acos(max(-1.0, min(1.0, -Rp[0, 2, 2].item()))) <= tilt0 + G.REACH_TILT_SLACK + 1e-2
    # a little higher is NOT reachable within the same tolerances (the bisection found the top, to ~1 mm)
    dz2, _, _ = G.clip_lift(p, face, q_grasp, LO, HI_V1, dz.item() + 0.01)
    assert dz2.item() < dz.item() + 0.01
    # a reachable request is kept as is
    dz3, _, _ = G.clip_lift(p, face, q_grasp, LO, HI_V1, 0.05)
    assert dz3.item() == pytest.approx(0.05)


def test_lift_segment_within_90_percent_and_mostly_arm_lift():
    p, face, q_grasp = _grasp_waypoint(0.50, 0.15, -1.0)
    dz, q_lift, _ = G.clip_lift(p, face, q_grasp, LO, HI_V1, 1.20 - REST_Z)
    seg = T.plan_segment(q_grasp, q_lift, VMAX, VMAX / 0.2, TAU, DT, 0.9)
    n = int(seg.steps[0])
    tgt = torch.stack([T.segment_target(seg, torch.tensor([k]))[0] for k in range(0, n + 3)])
    rate = tgt.diff(dim=0).abs() / DT
    assert (rate <= 0.9 * VMAX[0] * (1 + 1e-3) + 1e-6).all()
    assert tgt[n].tolist() == pytest.approx(q_lift[0].tolist(), abs=1e-6)
    # arm_lift is the slowest joint of the lift: the move takes ~ its distance at 0.18 m/s (+ ramps, lag overshoot)
    t_lift = (q_lift[0, 0] - q_grasp[0, 0]).abs().item() / (0.9 * 0.2)
    assert n * DT >= t_lift


def test_table_proximity_is_the_unmargined_clearance():
    obs = T.Obstacles()
    low = torch.tensor([[0.40, -1.57, 0.0, -1.57, 0.0]])       # grasp point at 0.55 m: hand inside the table
    high = torch.tensor([[0.60, -1.57, 0.0, -1.57, 0.0]])
    assert G.table_proximity(low, obs).item() < 0
    hp = G.table_proximity(high, obs).item()
    assert hp > 0
    assert hp == pytest.approx(T.min_clearance(T.hand_points(high)[:, None], obs).item() + obs.margin, abs=1e-6)


def test_lift_raise_with_a_tilted_grasp_is_not_degenerate():
    """Dev regression (seed 101): grasp waypoints tilted 0.2-0.8 rad must still get a real (clipped) lift."""
    for x, y, yaw in [(0.40, -0.03, 0.9), (0.54, 0.19, -2.4), (0.36, 0.17, 2.2)]:
        p, face, q_grasp = _grasp_waypoint(x, y, yaw)
        dz, _, perr = G.clip_lift(p, face, q_grasp, LO, HI_V1, 1.20 - REST_Z)
        assert dz.item() >= 0.03, (x, y, yaw, dz.item())   # a real raise (the first definition gave 0 here)
        assert perr.item() <= G.REACH_POS_TOL
        assert q_lift_top(p, face, q_grasp)


def q_lift_top(p, face, q_grasp):
    """The raise takes arm_lift to its top first (exact vertical translation), then the other joints."""
    _, q, _ = G.clip_lift(p, face, q_grasp, LO, HI_V1, 1.20 - REST_Z)
    return q[0, 0].item() == pytest.approx(HI_V1[0, 0].item())


def test_lift_violation_is_relative_to_the_grasp_start():
    clr_line = torch.tensor([-0.010, -0.012, 0.004, -0.002])
    clr_start = torch.tensor([-0.010, -0.010, 0.010, 0.010])
    assert G.lift_violates(clr_line, clr_start).tolist() == [False, True, False, True]


def test_table_proximity_follows_the_measured_finger_opening():
    obs = T.Obstacles()
    # hand down, rolled so the finger axis is tilted: an OPEN fingertip dips lower than a closed one
    q = torch.tensor([[0.47, -1.57, 0.0, -1.57, 0.0], [0.47, -1.57, 0.6, -1.57, 0.0]])
    open_ = G.table_proximity(q, obs, torch.full((2,), G.OPEN_SPAN))
    assert open_.tolist() == pytest.approx(G.table_proximity(q, obs).tolist(), abs=1e-6)
    closed = G.table_proximity(q, obs, torch.full((2,), 0.087))
    assert (closed >= open_ - 1e-6).all()
    assert closed[1].item() > open_[1].item()


# A blocked approach recorded on a dev seed (202, trial 5): home pose, the pre-grasp waypoint, the cube (base frame).
BLOCKED_Q0 = [0.0, -0.053, 0.0, 0.0, 0.0]
BLOCKED_Q1 = [0.513, -1.556, -0.425, -1.433, -1.161]
BLOCKED_CUBE = [0.503, -0.022, 0.625]


def test_extended_via_clears_where_the_goal_lift_via_does_not():
    obs = T.Obstacles()
    q0, q1, cube = torch.tensor([BLOCKED_Q0]), torch.tensor([BLOCKED_Q1]), torch.tensor([BLOCKED_CUBE])
    assert T.line_clearance(q0, q1, obs, cube).item() < -0.05            # the direct line sweeps the table
    via0, has0, clr0 = T.approach_via(q0, q1, obs, cube)
    assert bool(has0[0]) and clr0.item() < 0                               # nothing up to the goal's lift clears ...
    assert via0[0].tolist() == pytest.approx(BLOCKED_Q0)                   # ... so it fell back to the direct line
    via, has, clr = G.approach_via_ext(q0, q1, obs, cube, HI_V1[:, 0])
    assert bool(has[0]) and clr.item() >= 0
    assert via[0, 0].item() > q1[0, 0].item()                              # a via above the goal's lift
    assert via[0, 1:].tolist() == pytest.approx(BLOCKED_Q0[1:])            # lift-only
    assert T.line_clearance(q0, via, obs, cube).item() >= 0 and T.line_clearance(via, q1, obs, cube).item() >= 0


def test_extended_via_equals_approach_via_when_that_clears():
    obs = T.Obstacles()
    cube = torch.tensor([[0.5, 0.078, 0.625]])
    q0 = torch.tensor([[0.0, -0.055, 0.0, 0.0, 0.0], [0.6, -1.57, 0.0, -1.57, 0.0]])
    q1 = torch.tensor([[0.58, -1.67, 0.0, -1.48, 0.0], [0.6, -1.57, 0.0, -1.57, 0.5]])
    a = T.approach_via(q0, q1, obs, cube)
    b = G.approach_via_ext(q0, q1, obs, cube, HI_V1[:, 0].expand(2))
    if bool((a[2] >= 0).all()):
        for x, y in zip(a, b):
            assert torch.equal(x, y)


# Safety-compliance regression (DEV02-REFS gate pass 1: 4 held-out trials executed an approach whose FK clearance
# was below the margin). The gate JSONs do not record joint configurations, so these are configurations of the SAME
# two kinds, found by an offline pure-torch sweep of the pick region (dev seed 0; the controller's own pre-grasp
# IK): (a) the pre-grasp waypoint is clear but no direct / one-via approach clears; (b) the waypoint itself is
# inside the margin (an open fingertip of a tilted hand in the cube's window; cf. the -0.041 m gate trial).
# They test compliance only (never execute a sub-margin segment), not success.
CASE_A = [  # (q0, q1, cube, lift_top)
    ([0.0, -0.0532, 0.0, 0.0, 0.0], [0.5071, -1.5563, 0.4169, -1.2715, 1.314], [0.536, 0.1761, 0.625], 0.6104),
    ([0.0, -0.0523, 0.0, 0.0, 0.0], [0.492, -1.5563, 0.5218, -1.2046, 1.363], [0.5489, 0.1898, 0.625], 0.6104),
    ([0.0, -0.0496, 0.0, 0.0, 0.0], [0.4944, -1.5563, -0.552, -1.24, -1.0609], [0.535, -0.0378, 0.625], 0.687),
    ([0.0, -0.0483, 0.0, 0.0, 0.0], [0.4927, -1.5563, -0.547, -1.1999, -1.0883], [0.5428, -0.0363, 0.625], 0.687),
]
# (c) waypoint clear, but its arm_lift is already at the top, so no higher level exists: infeasible (held). 1 of 4000
# sweep configurations (v1.1).
CASE_C = ([0.0, -0.0473, 0.0, 0.0, 0.0], [0.687, -2.1317, 0.6249, -1.1203, 0.7352], [0.4125, 0.1968, 0.625], 0.687)
CASE_B = [
    ([0.0, -0.0538, 0.0, 0.0, 0.0], [0.6104, -1.91, -0.4907, -1.7477, 0.5437], [0.3563, 0.0071, 0.625], 0.6104),
    ([0.0, -0.0521, 0.0, 0.0, 0.0], [0.5205, -1.5563, -0.3151, -1.2668, -0.9229], [0.5274, -0.0003, 0.625], 0.687),
]


def _legs_clearance(q0, q1, via, has, w, three, obs, cube):
    if not bool(has[0]):
        return T.line_clearance(q0, q1, obs, cube).item()
    if bool(three[0]):
        return min(T.line_clearance(q0, via, obs, cube).item(), T.line_clearance(via, w, obs, cube).item(),
                   T.line_clearance(w, q1, obs, cube).item())
    return min(T.line_clearance(q0, via, obs, cube).item(), T.line_clearance(via, q1, obs, cube).item())


@pytest.mark.parametrize("case", CASE_A)
def test_blocked_approach_gets_a_compliant_plan(case):
    obs = T.Obstacles()
    q0, q1, cube = (torch.tensor([x]) for x in case[:3])
    top = torch.tensor([case[3]])
    assert G.approach_via_ext(q0, q1, obs, cube, top)[2].item() < 0      # the gate-pass-1 planner executed this
    via, has, w, three, clr, ok = G.approach_plan(q0, q1, obs, cube, top)
    assert bool(ok[0]) and clr.item() >= 0
    assert _legs_clearance(q0, q1, via, has, w, three, obs, cube) >= 0    # every executed leg clears the margin
    if bool(three[0]):
        assert via[0, 1:].tolist() == pytest.approx(q0[0, 1:].tolist())  # lift-only up
        assert w[0, 1:].tolist() == pytest.approx(q1[0, 1:].tolist())    # lift-only down onto the waypoint
        assert via[0, 0].item() == pytest.approx(w[0, 0].item())


@pytest.mark.parametrize("case", CASE_B)
def test_waypoint_inside_the_margin_is_never_executed(case):
    obs = T.Obstacles()
    q0, q1, cube = (torch.tensor([x]) for x in case[:3])
    assert T.min_clearance(T.hand_points(q1)[:, None], obs, cube).item() < 0
    *_, clr, ok = G.approach_plan(q0, q1, obs, cube, torch.tensor([case[3]]))
    assert not bool(ok[0]) and clr.item() < 0    # infeasible: the controller holds instead (and the IK ranks such
    #                                              waypoints last, so a clear candidate is used when one exists)


def test_no_compliant_approach_is_reported_infeasible_not_executed():
    obs = T.Obstacles()
    q0, q1, cube = (torch.tensor([x]) for x in CASE_C[:3])
    assert T.min_clearance(T.hand_points(q1)[:, None], obs, cube).item() >= 0
    *_, clr, ok = G.approach_plan(q0, q1, obs, cube, torch.tensor([CASE_C[3]]))
    assert not bool(ok[0]) and clr.item() < 0


def test_approach_plan_never_returns_a_sub_margin_feasible_plan():
    """Invariant over random start / waypoint / cube triples: feasible => every leg clears the margin."""
    g = torch.Generator().manual_seed(1)
    obs = T.Obstacles()
    n = 64
    q0 = torch.zeros(n, 5)
    q0[:, 1] = -0.05
    q1 = torch.stack([0.40 + 0.21 * torch.rand(n, generator=g), -1.55 - 0.6 * torch.rand(n, generator=g),
                      1.2 * torch.rand(n, generator=g) - 0.6, -1.0 - 0.9 * torch.rand(n, generator=g),
                      3.0 * torch.rand(n, generator=g) - 1.5], -1)
    cube = torch.stack([0.35 + 0.2 * torch.rand(n, generator=g), -0.04 + 0.24 * torch.rand(n, generator=g),
                        torch.full((n,), 0.625)], -1)
    top = torch.full((n,), 0.6104)
    via, has, w, three, clr, ok = G.approach_plan(q0, q1, obs, cube, top)
    for i in range(n):
        if bool(ok[i]):
            sl = slice(i, i + 1)
            assert _legs_clearance(q0[sl], q1[sl], via[sl], has[sl], w[sl], three[sl], obs, cube[sl]) >= -1e-6


def test_lift_gain_selection_v1_vs_v1_1():
    """The Grasp reference uses TimeAwarePickPlace's servo model unchanged: 0.889 uncoupled (v1), 1.0 coupled
    (v1.1), same tau (the selection itself, from the action manager, is exercised in test_time_aware_reach)."""
    k, d, kt, dt_ = torch.tensor(1e4), torch.tensor(4.5e3), torch.tensor(5e3), torch.tensor(1e3)
    g1, t1 = T.lift_servo_model(k, d, kt, dt_, 0.5, torso_target_coupled=False)
    g11, t11 = T.lift_servo_model(k, d, kt, dt_, 0.5, torso_target_coupled=True)
    assert g1.item() == pytest.approx(0.8889, abs=1e-4) and g11.item() == pytest.approx(1.0)
    assert t1.item() == pytest.approx(t11.item())


def test_grasp_class_is_a_time_aware_pickplace():
    try:
        cls = G._time_aware_grasp_class()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"integration class unavailable here: {e}")
    assert issubclass(cls, T._time_aware_class())
    # only the phase entries / plan that differ are overridden; motion, IK, guard and encoding are inherited
    own = {k for k in vars(cls) if not k.startswith("__")}
    assert own <= {"names", "reset_all", "_approach_via", "_candidate_penalty", "_enter_approach", "_lift_raise",
                   "_initial_plan", "_enter_lift", "_enter_transport", "step", "describe"}
    for inherited in ("_start_segment", "_seg_time", "_ik_best_face", "_enter_descend",
                      "_enter_close", "_guard_and_encode", "_init_joint_model"):
        assert inherited not in vars(cls)


# ------------------------------------------------------------------------------------------------ stub plant
def _stub_grasp_env(cube, yaw, q0, coupled=False):
    """Just what TimeAwareGrasp reads (one env): HSR-B arm + torso, distal links, the cube, ee_frame."""
    from types import SimpleNamespace

    from hsrlab.tasks.manager_based.physical.torso_coupling import COUPLING_TERM

    t_ = lambda x: SimpleNamespace(torch=x)  # noqa: E731
    jn = ["arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_flex_joint", "wrist_roll_joint",
          "torso_lift_joint"]
    st = {"q": torch.tensor([q0]), "target": torch.tensor([q0])}
    lim = torch.tensor([[[0.0, 0.69], [-2.62, 0.0], [-2.09, 3.84], [-1.92, 1.22], [-1.92, 3.67], [0.0, 0.345]]])

    class Robot:
        joint_names = jn

        @property
        def data(self):
            q, tg = st["q"], st["target"]
            f = T.fk_chain(q)
            body = torch.stack([torch.zeros(1, 3), f["palm_pos"] + f["palm_rot"][..., :, 1] * 0.09,
                                f["palm_pos"] - f["palm_rot"][..., :, 1] * 0.09], 1)
            return SimpleNamespace(
                joint_pos=t_(torch.cat([q, 0.5 * q[:, :1]], 1)), joint_pos_target=t_(torch.cat([tg, torch.zeros(1, 1)], 1)),
                soft_joint_pos_limits=t_(lim), joint_vel_limits=t_(torch.tensor([[0.2, 1.2, 2.0, 1.5, 1.5, 0.1]])),
                joint_stiffness=t_(torch.tensor([[1e4, 1e3, 1e3, 3e2, 3e2, 5e3]])),
                joint_damping=t_(torch.tensor([[4.5e3, 450.0, 450.0, 140.0, 140.0, 1e3]])),
                body_names=["base_link", "hand_l_distal_link", "hand_r_distal_link"], body_pos_w=t_(body),
                body_quat_w=t_(torch.tensor([[[0.0, 0, 0, 1.0]] * 3])))  # xyzw (Isaac Lab 3)

        def find_joints(self, names, preserve_order=False):
            names = [names] if isinstance(names, str) else list(names)
            return [jn.index(x) for x in names], names

        def find_bodies(self, name):
            return [0], [name]

    robot = Robot()
    obj = SimpleNamespace(data=SimpleNamespace(
        root_pos_w=t_(torch.tensor([cube])),
        root_quat_w=t_(torch.tensor([[0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)]]))))
    terms = {"arm_action": SimpleNamespace(cfg=SimpleNamespace()), "gripper_action": SimpleNamespace()}
    if coupled:
        terms[COUPLING_TERM] = SimpleNamespace(is_torso_lift_coupling=True)

    class Env:
        device, num_envs, step_dt = "cpu", 1, 1.0 / 60.0
        cfg = SimpleNamespace(scene=SimpleNamespace(ee_frame=SimpleNamespace(
            target_frames=[SimpleNamespace(prim_path="/x/wrist_roll_link")])))
        action_manager = SimpleNamespace(active_terms=list(terms), get_term=terms.__getitem__)

        @property
        def scene(self):
            f = T.fk_chain(st["q"])
            from isaaclab.utils.math import quat_from_matrix

            ee = SimpleNamespace(data=SimpleNamespace(target_pos_w=t_(f["palm_pos"][:, None]),
                                                      target_quat_w=t_(quat_from_matrix(f["palm_rot"])[:, None])))
            return {"robot": robot, "object": obj, "ee_frame": ee}

    return Env(), st


def _grasp_cls_or_skip():
    try:
        return G._time_aware_grasp_class()
    except Exception as e:  # noqa: BLE001
        pytest.skip(f"integration class unavailable here: {e}")


def _drive(ctrl, st, steps):
    """Ideal plant: applied target = decoded action, joint = first-order lag (tau 0.45 s)."""
    goals = []
    for _ in range(steps):
        a, _ = ctrl.step()
        st["target"] = ctrl.lo + (a + 1.0) * 0.5 * (ctrl.hi - ctrl.lo)
        st["q"] = st["q"] + (st["target"] - st["q"]) * (1 - math.exp(-(1.0 / 60.0) / 0.45))
        if not goals or not torch.equal(goals[-1], ctrl.goal[0]):
            goals.append(ctrl.goal[0].clone())
    return goals


def test_controller_runs_a_three_leg_approach_and_every_leg_clears():
    """Integration on a stub plant: a CASE_A cube (v1). The approach executes lift-up, move, lift-down; every
    executed approach segment clears the FK margin; no violation is counted."""
    cls = _grasp_cls_or_skip()
    q0, _, cube, _ = CASE_A[0]
    env, st = _stub_grasp_env(cube, -3.0000927448272705, q0)
    ctrl = cls(env, 0.625)
    assert not bool(ctrl.infeasible[0])
    assert int(ctrl.clearance_violations[0]) == 0
    assert float(ctrl.approach_clearance[0]) >= 0
    goals = _drive(ctrl, st, 400)
    obs, c = ctrl.obs, torch.tensor([cube])
    approach = [torch.tensor(q0)] + goals[:3 if bool(ctrl.three_leg[0]) else 2]
    for a, b in zip(approach[:-1], approach[1:]):
        assert T.line_clearance(a[None], b[None], obs, c).item() >= 0
    if bool(ctrl.three_leg[0]):
        assert goals[0][1:].tolist() == pytest.approx(q0[1:], abs=1e-6)     # lift-only first leg
        assert goals[1][0].item() == pytest.approx(goals[0][0].item())      # the arm moves at that lift


def test_infeasible_approach_holds_and_opens():
    """If no compliant approach exists the controller holds its start target with the gripper open (HOLD,
    flagged infeasible) -- nothing is executed. Forced here by a planner that finds nothing."""
    cls = _grasp_cls_or_skip()
    q0, _, cube, _ = CASE_A[0]
    env, st = _stub_grasp_env(cube, -3.0000927448272705, q0)
    orig = G.approach_plan

    def none_clear(*a, **k):
        via, has, w, three, clr, ok = orig(*a, **k)
        return via, has, w, three, torch.full_like(clr, -0.01), torch.zeros_like(ok)

    G.approach_plan = none_clear
    try:
        ctrl = cls(env, 0.625)
    finally:
        G.approach_plan = orig
    assert bool(ctrl.infeasible[0]) and int(ctrl.phase[0]) == G.HOLD
    assert int(ctrl.clearance_violations[0]) == 0
    t0 = st["target"].clone()
    for _ in range(30):
        a, close = ctrl.step()
        assert not bool(close[0])
        st["target"] = ctrl.lo + (a + 1.0) * 0.5 * (ctrl.hi - ctrl.lo)
    assert torch.allclose(st["target"], t0, atol=1e-5)
    assert ctrl.describe(0)["reference_infeasible"] is True
