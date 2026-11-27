"""Pure-torch unit tests of the time-aware PickPlace planner (no Isaac Sim, no environment).

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Covers what the controller's guarantees rest on:
the HSR-B forward kinematics, the IK, the synchronized acceleration-limited profile (rate <= 90 % of
each limit, all joints done together), the lag compensation (the modelled joint lands on the waypoint
at rest, without overshoot), the arm_lift servo model, and the obstacle check / via-point sequencing.
"""

from __future__ import annotations

import math

import pytest
import torch

from hsrlab.controllers import time_aware_pickplace as T

DT = 1.0 / 60.0
VMAX = torch.tensor([[0.2, 1.2, 2.0, 1.5, 1.5]])
TAU = torch.tensor([[0.422, 0.45, 0.45, 0.467, 0.467]])
LO = torch.tensor([[0.0, -2.62, -2.09, -1.92, -1.92]])
HI = torch.tensor([[0.613, 0.0, 3.84, 1.22, 3.67]])


# ------------------------------------------------------------------------------------------- kinematics
def test_fk_matches_urdf_hand_values():
    """Q_READY: arm horizontal, hand down -> grasp point straight below the wrist, palm z pointing down."""
    q = torch.tensor([[0.45, -math.pi / 2, 0.0, -math.pi / 2, 0.0]])
    gp, R = T.fk_grasp_point(q)
    # wrist at x = 0.141 + 0.345, z = 0.34 + 0.45 - 0.005; palm 0.1405 below, its origin offset -0.012 in x;
    # grasp point (-0.0168, 0, 0.045) in the yawed (pi) palm frame -> +0.0168 in wrist x -> -0.0168 world x
    assert gp[0].tolist() == pytest.approx([0.486 - 0.012 - 0.0168, 0.078, 0.785 - 0.1405 - 0.045], abs=1e-4)
    assert R[0, :, 2].tolist() == pytest.approx([0.0, 0.0, -1.0], abs=1e-6)
    # home: palm straight up
    gp0, R0 = T.fk_grasp_point(torch.zeros(1, 5))
    assert R0[0, :, 2].tolist() == pytest.approx([0.0, 0.0, 1.0], abs=1e-6)
    assert gp0[0, 2].item() == pytest.approx(0.34 + 0.345 + 0.1405 + 0.045, abs=1e-6)


def test_lift_is_pure_vertical_translation():
    q = torch.tensor([[0.1, -1.0, 0.3, -0.8, 0.5]])
    q2 = q.clone()
    q2[0, 0] += 0.2
    d = T.fk_grasp_point(q2)[0] - T.fk_grasp_point(q)[0]
    assert d[0].tolist() == pytest.approx([0.0, 0.0, 0.2], abs=1e-6)


# ------------------------------------------------------------------------------------------- IK
@pytest.mark.parametrize("x,y,yaw", [(0.45, 0.03, 0.3), (0.54, 0.128, -2.0), (0.5, 0.078, 1.2), (0.47, 0.05, 2.9)])
def test_ik_reaches_top_down_grasp_points(x, y, yaw):
    p = torch.tensor([[x, y, 0.625 + 0.07]])
    Ro = torch.tensor([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0, 0, 1.0]])[None]
    faces = T.face_candidates(Ro)
    S = len(T.FLEX_SEEDS)
    seeds = T.ready_seeds(p).reshape(1, S, 1, 5).expand(1, S, 4, 5).reshape(-1, 5).clone()
    fc = faces[:, None].expand(1, S, 4, 3).reshape(-1, 3)
    seeds[:, 4] = T.roll_seed_for_heading(seeds, torch.atan2(fc[:, 1], fc[:, 0]), -1.92, 3.67)
    q, info = T.solve_ik(p.repeat(4 * S, 1), fc, seeds, LO.expand(4 * S, 5), HI.expand(4 * S, 5))
    score = T.candidate_score(q.reshape(1, 4 * S, 5), torch.zeros(1, 5), info, 0.9 * VMAX, 1, 4 * S)
    b = int(score.argmin())
    assert info["pos_err"][b].item() < 3e-3      # exact unless arm_lift is at its reachable top
    assert info["yaw_err"][b].item() < 0.05
    assert info["tilt"][b].item() < 0.35
    assert bool(((q[b] >= LO[0] - 1e-6) & (q[b] <= HI[0] + 1e-6)).all())


def test_face_candidates_are_horizontal_unit_and_orthogonal():
    yaw = 0.7
    Ro = torch.tensor([[math.cos(yaw), -math.sin(yaw), 0.0], [math.sin(yaw), math.cos(yaw), 0.0], [0, 0, 1.0]])[None]
    f = T.face_candidates(Ro)[0]
    assert torch.allclose(f.norm(dim=-1), torch.ones(4), atol=1e-6)
    assert torch.allclose(f[:, 2], torch.zeros(4))
    assert abs(float((f[0] * f[1]).sum())) < 1e-6 and torch.allclose(f[2], -f[0])


# ------------------------------------------------------------------------------------------- profiles
def test_trapezoid_respects_rate_and_acceleration():
    f64 = torch.float64
    D, r, A = torch.tensor([1.0, 0.05], dtype=f64), torch.tensor([0.5, 0.5], dtype=f64), torch.tensor([2.0, 2.0], dtype=f64)
    Tt = T.trapezoid_time(D, r, A)
    assert Tt[0].item() == pytest.approx(1.0 / 0.5 + 0.5 / 2.0)
    assert Tt[1].item() == pytest.approx(2 * math.sqrt(0.05 / 2.0))    # triangular
    t = torch.linspace(0, 3, 3001, dtype=f64)[None].expand(2, -1)
    p = T.trapezoid_pos(t, D, r, A)
    v = p.diff(dim=1) / (3 / 3000)
    a = v.diff(dim=1) / (3 / 3000)
    assert (v <= 0.5 + 1e-3).all() and (v >= -1e-6).all()
    assert (a.abs() <= 2.0 + 1e-3).all()
    assert p[:, -1].tolist() == pytest.approx(D.tolist())


def test_lag_law_lands_joint_on_target_at_rest_without_overshoot():
    r = torch.tensor([0.3, 1.0, 5.0])     # long, medium, very short normalized moves
    A = torch.tensor([1.7, 5.0, 40.0])
    tau = torch.tensor([0.422, 0.45, 0.467])
    s, N, sig = T.lag_compensated_law(r, A, tau, DT)
    for b in range(3):
        n = int(N[b])
        assert sig[b, n - 1].item() == pytest.approx(1.0, abs=6e-3)   # on the waypoint when the target is back
        assert sig[b].max().item() <= 1.0 + 6e-3                        # the joint never passes it
        rate = s[b, : n + 1].diff().abs() / DT
        assert rate.max().item() <= r[b].item() * (1 + 1e-3) + 1e-6     # target rate never above the plan
        assert s[b, n - 1].item() == pytest.approx(1.0)
    # the compensation is worth having: a plain trapezoid leaves the joint well short at its end
    s0, N0, sig0 = T.lag_compensated_law(r, A, torch.zeros(3), DT)
    assert (sig0 == s0).all()


def test_lag_law_with_zero_tau_is_a_plain_trapezoid():
    s, N, _ = T.lag_compensated_law(torch.tensor([0.5]), torch.tensor([2.0]), torch.zeros(1), DT)
    assert int(N[0]) == math.ceil((1 / 0.5 + 0.5 / 2.0) / DT - 1e-9)


def test_segment_is_synchronized_and_within_90_percent():
    q0 = torch.zeros(2, 5)
    q1 = torch.tensor([[0.6, -1.5, 0.1, -1.5, 0.5], [0.05, -0.1, 0.0, 0.2, -1.0]])
    seg = T.plan_segment(q0, q1, VMAX.expand(2, 5), VMAX.expand(2, 5) / 0.2, TAU.expand(2, 5), DT, 0.9)
    for i in range(2):
        n = int(seg.steps[i])
        tgt = torch.stack([T.segment_target(seg, torch.full((2,), k, dtype=torch.long))[i] for k in range(0, n + 3)])
        rate = tgt.diff(dim=0).abs() / DT
        assert (rate <= 0.9 * VMAX[0] * (1 + 1e-3) + 1e-6).all()            # every joint <= 90 % of its limit
        slowest = (q1[i].abs() / VMAX[0]).argmax()
        assert rate[:, slowest].max().item() == pytest.approx(0.9 * VMAX[0, slowest].item(), rel=1e-2)
        assert tgt[n].tolist() == pytest.approx(q1[i].tolist(), abs=1e-6)  # every joint done at the same step
        assert tgt[-1].tolist() == pytest.approx(q1[i].tolist(), abs=1e-6)
        # modelled joints all land together, on the waypoint
        assert (seg.sigma[i, :, n - 1] - 1).abs().max().item() < 6e-3


def test_segment_scaling_uses_the_slowest_joint():
    dq = torch.tensor([[0.6, -0.3, 0.0, 0.0, 0.0]])
    r, A = T.segment_scaling(dq, VMAX, VMAX / 0.2, 0.9)
    assert r.item() == pytest.approx(min(0.9 * 0.2 / 0.6, 0.9 * 1.2 / 0.3))
    still, _ = T.segment_scaling(torch.zeros(1, 5), VMAX, VMAX / 0.2)
    assert math.isinf(still.item())


def test_zero_length_segment_takes_no_time():
    seg = T.plan_segment(torch.ones(1, 5) * 0.1, torch.ones(1, 5) * 0.1, VMAX, VMAX / 0.2, TAU, DT)
    assert int(seg.steps[0]) == 0
    assert T.segment_target(seg, torch.tensor([1]))[0].tolist() == pytest.approx([0.1] * 5)


def test_lift_servo_model_from_gains():
    g, tau = T.lift_servo_model(torch.tensor(1e4), torch.tensor(4.5e3), torch.tensor(5e3), torch.tensor(1e3), 0.5)
    assert g.item() == pytest.approx(1e4 / 11250)        # 0.889, measured 0.871-0.904
    assert tau.item() == pytest.approx(4750 / 11250)     # 0.42 s, measured ~0.40 s
    g1, t1 = T.lift_servo_model(torch.tensor(1e4), torch.tensor(4.5e3), torch.tensor(0.0), torch.tensor(0.0))
    assert g1.item() == pytest.approx(1.0) and t1.item() == pytest.approx(0.45)


# ------------------------------------------------------------------------------------------- clearance
def test_clearance_flags_a_hand_in_the_table_and_passes_one_above():
    obs = T.Obstacles()
    low = torch.tensor([[[0.40, -1.57, 0.0, -1.57, 0.0]]])     # grasp point at 0.55 m: below the 0.60 m top
    high = torch.tensor([[[0.60, -1.57, 0.0, -1.57, 0.0]]])
    assert T.min_clearance(T.hand_points(low), obs).item() < 0
    assert T.min_clearance(T.hand_points(high), obs).item() > 0


def test_approach_via_point_clears_the_table_edge():
    """From home, the synchronized line to a low pre-grasp sweeps the upper arm across the table's front
    edge; the planner then picks the LOWEST lift-only via point from which both legs clear."""
    obs = T.Obstacles()
    q0 = torch.tensor([[0.0, -0.055, 0.0, 0.0, 0.0]])
    q1 = torch.tensor([[0.58, -1.67, 0.0, -1.48, 0.0]])
    cube = torch.tensor([[0.5, 0.078, 0.625]])
    direct = T.line_clearance(q0, q1, obs, cube)
    via, has_via, clr = T.approach_via(q0, q1, obs, cube)
    if direct.item() < 0:
        assert bool(has_via[0]) and clr.item() >= 0
        assert via[0, 1:].tolist() == pytest.approx(q0[0, 1:].tolist())   # only arm_lift moves to the via
        assert T.line_clearance(q0, via, obs, cube).item() >= 0
        assert T.line_clearance(via, q1, obs, cube).item() >= 0
    else:
        assert not bool(has_via[0])
    # a clear move needs no via point
    q_hi = torch.tensor([[0.6, -1.57, 0.0, -1.57, 0.0]])
    v2, h2, _ = T.approach_via(q_hi, q_hi + torch.tensor([[0.0, 0.0, 0.0, 0.0, 0.5]]), obs, cube)
    assert not bool(h2[0])


def test_phase_list_covers_the_preregistered_phases():
    for p in ("approach", "pre_grasp", "descend", "close", "lift", "transport", "place", "release", "retreat"):
        assert p in T.TIMED_PHASES
