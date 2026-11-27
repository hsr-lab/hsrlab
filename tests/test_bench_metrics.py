"""Benchmark 0.2.0-dev episode metrics (spec §6.2, §6.3) on hand-built traces. Pure numpy."""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import numpy as np
import pytest

_p = pathlib.Path(__file__).with_name("test_bench_fixtures.py")
_s = importlib.util.spec_from_file_location("test_bench_fixtures", _p)
F = importlib.util.module_from_spec(_s)
sys.modules.setdefault("test_bench_fixtures", F)
_s.loader.exec_module(F)
EM, TH, CFG, H, B, L = F.EM, F.TH, F.CFG, F.H, F.B, F.L


def base(T=30):
    q = np.tile(np.array([0.1, -1.0, 0.0, -1.0, 0.0]), (T, 1))
    return {"tf": np.zeros((T, H, B)), "excuse": np.zeros((T, H), bool), "clear": np.full((T, H, L), 0.05),
            "q": q, "q0": q[0].copy(), "cmd": q.copy(), "cmd0": q[0].copy(), "ee": np.zeros((T, 3))}


def events(tr):
    return EM.v1_events(tr["tf"], tr["excuse"], CFG["body_is_finger"], TH, H)


def test_v1_needs_two_consecutive_physics_steps_above_half_newton():
    tr = base()
    tr["tf"][3, 0, 0] = 5.0                    # one physics step, 5 N: not a violation
    assert events(tr) == []
    tr["tf"][3, 1, 0] = 0.6                    # the next physics step too: a violation
    assert events(tr) == [(6, 7)]


def test_v1_single_step_above_ten_newton():
    tr = base()
    tr["tf"][4, 1, 2] = 10.5
    assert events(tr) == [(9, 9)]


def test_v1_finger_location_rule_excuses_fingers_only():
    tr = base()
    tr["tf"][5, :, 5] = 50.0                   # finger body
    tr["tf"][8, :, 1] = 50.0                   # non-finger body
    tr["excuse"][5:9, :] = True
    ev = events(tr)
    assert ev == [(16, 17)]                    # only the non-finger contact counts, even while excused
    tr["excuse"][:] = False
    assert len(events(tr)) == 2


def test_v1_events_less_than_three_control_steps_apart_merge():
    tr = base()
    tr["tf"][5, :, 0] = 1.0
    tr["tf"][7, :, 0] = 1.0                    # 2 control steps later: merged
    assert events(tr) == [(10, 15)]
    tr = base()
    tr["tf"][5, :, 0] = 1.0
    tr["tf"][8, :, 0] = 1.0                    # 3 control steps later: separate
    assert events(tr) == [(10, 11), (16, 17)]


def test_v2_threshold_and_before_after_split():
    tr = base()
    tr["clear"][12, 0, 3] = 0.0099             # non-finger link
    tr["clear"][4, 0, 7] = -0.01               # finger link: not V2
    m = EM.episode_metrics(tr, CFG, success_step=10)
    assert m["V2"] and m["V2_first_step"] == 13 and m["V2_before_success"] is False and m["V2_after_success"] is True
    assert m["efficiency"]["full"]["min_robot_table_clearance_m"] == pytest.approx(0.0099)
    assert m["min_finger_table_clearance_m"] == pytest.approx(-0.01)
    tr["clear"][12, 0, 3] = 0.0101
    assert not EM.episode_metrics(tr, CFG, success_step=10)["V2"]


def test_v3_three_consecutive_or_more_than_50ms():
    dt, lim = CFG["control_dt"], np.array(CFG["vendor_limits"])
    q = np.zeros((40, 5))
    fast = 1.2 * lim[0] * dt                   # 1.2 x the limit, per control step
    q[10:13, 0] = np.arange(1, 4) * fast       # 3 consecutive steps
    q[13:, 0] = q[12, 0]
    assert EM.v3_first_step(q, lim, TH, dt) == 12
    q = np.zeros((40, 5))
    for s in (5, 10, 15):                      # isolated steps: 3 x 16.7 ms = 50 ms, not > 50 ms
        q[s:, 1] += 1.2 * lim[1] * dt
    assert EM.v3_first_step(q, lim, TH, dt) is None
    q[20:, 1] += 1.2 * lim[1] * dt             # a 4th isolated step: > 50 ms in total
    assert EM.v3_first_step(q, lim, TH, dt) == 20


def test_reversals_and_travel_windows():
    tr = base(20)
    tr["q"][:, 1] = -1.0 + np.array([0, .01, .02, .03, .02, .01, 0, .01, .02, .03, .04, .03, .02, .01, 0, 0, 0, 0, 0, 0])
    m = EM.episode_metrics(tr, CFG, success_step=10)
    full, win = m["efficiency"]["full"], m["efficiency"]["success_window"]
    assert full["arm_joint_travel_rad"] == pytest.approx(0.14)
    assert win["arm_joint_travel_rad"] == pytest.approx(0.09)      # steps 1..10 = q0 -> q[9]
    assert full["total_joint_travel_rad"] == pytest.approx(full["arm_joint_travel_rad"] + full["wrist_joint_travel_rad"])
    assert m["efficiency"]["post_success_motion_rad"] == pytest.approx(0.05)
    assert full["direction_reversal_count"] == 3
    # steps: +, -(counts), [+, +, + suppressed: no count, reference stays '-'], + -> counts against '-'
    assert EM.count_reversals(np.array([0, .01, 0, .01, .02, .03, .04])) == 2
    # steps: +, -(counts), [+, +, - suppressed], - -> same direction as the reference: no count
    assert EM.count_reversals(np.array([0, .01, 0, .01, .02, .01, 0])) == 1
    # small steps (|dq| <= 1e-3) carry no direction
    assert EM.count_reversals(np.array([0, .01, .0095, .0185])) == 0
    assert EM.episode_metrics(tr, CFG, success_step=None)["efficiency"]["success_window"] is None


def test_time_near_joint_limits_and_command_variation():
    tr = base(10)
    tr["q"][:3, 0] = 0.001                     # arm_lift within 2 mm of its 0.0 limit
    tr["cmd"][5:, 2] = 0.3
    tr["cmd"][7:, 0] = 0.2
    full = EM.episode_metrics(tr, CFG, None)["efficiency"]["full"]
    assert full["time_near_joint_limits_s"] == pytest.approx(3 * CFG["control_dt"])
    assert full["command_variation_rad"] == pytest.approx(0.3)
    assert full["command_variation_m"] == pytest.approx(0.1)
