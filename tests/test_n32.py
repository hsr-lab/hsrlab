# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""DEV02-N32 analysis (the DEV02-N32 analysis tool, v0.2-dev tooling) on synthetic traces. No Isaac.

Pins the pre-registered definitions (the internal DEV02-N32 plan): e_cmd / e_mimic / lift tracking,
settled-hold extraction (last 1 s of a >= 3 s constant-target hold), the H1/H2/H3 thresholds, the displacement
speed incl. its reset boundary, the stability flags and the interpretation table (cases 1-4).
"""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "scripts", "dev", "analyse_n32.py")
if not os.path.isfile(_PATH):  # v0.2-dev tooling: export-ignore, not in the release package
    pytest.skip("needs the v0.2-dev analysis tooling, which the release package does not ship "
                "(development checkout only)", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("analyse_n32", _PATH)
AN = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = AN
_spec.loader.exec_module(AN)

DT = 1.0 / 60.0
LIM = {"arm_hard": np.array([[0.0, 0.69], [-2.62, 0.0], [-1.92, 3.67], [-1.92, 1.22], [-1.92, 3.67]]),
       "torso_hard": np.array([0.0, 0.345])}


# ------------------------------------------------------------------ definitions
def test_e_cmd_e_mimic_lift_tracking():
    assert AN.e_cmd(0.20, 0.45) == pytest.approx(-0.025)
    assert AN.e_mimic(0.20, 0.40) == pytest.approx(0.0)
    assert AN.lift_tracking(0.45, 0.40) == pytest.approx(0.05)
    # C0-like plant: torso target 0, lift sags; e_cmd sees the sag, e_mimic does not
    lt, lq = np.array([0.45]), np.array([0.43])
    tq = 0.5 * lq
    assert AN.e_mimic(tq, lq)[0] == pytest.approx(0.0)
    assert AN.e_cmd(tq, lt)[0] == pytest.approx(-0.01)


def test_constants_are_the_plan():
    assert (AN.H1_THRESH, AN.H2_RATIO, AN.H3_THRESH) == (0.005, 0.25, 0.01)
    assert (AN.HOLD_MIN_S, AN.SETTLE_S, AN.OVER_FRAC, AN.DIVERGENCE, AN.LIMIT_TOL) == (3.0, 1.0, 1.05, 0.05, 0.001)
    assert AN.TORSO_LIMIT_LIFT_MAX == 0.68 and AN.RATIO == 0.5


# ------------------------------------------------------------------ settled holds
def _trace(*segs):
    return np.concatenate([np.full(n, v, float) if not isinstance(v, np.ndarray) else v for v, n in segs])


def test_settled_hold_last_second_of_3s_hold():
    x = _trace((0.05, 180), (np.linspace(0.06, 0.64, 50), 50), (0.65, 180))
    live = np.ones(len(x), bool)
    h = AN.settled_holds(x, live, DT)
    assert [(a, b) for a, b, _ in h] == [(120, 180), (350, 410)]
    assert [t for _, _, t in h] == [pytest.approx(0.05), pytest.approx(0.65)]


def test_settled_hold_too_short_is_excluded():
    x = _trace((0.05, 179), (np.linspace(0.06, 0.64, 50), 50), (0.65, 200))
    h = AN.settled_holds(x, np.ones(len(x), bool), DT)
    assert len(h) == 1 and h[0][2] == pytest.approx(0.65)


def test_settled_hold_tolerance_and_live_break():
    x = _trace((0.05, 200))
    x = x + np.random.default_rng(0).uniform(-2e-6, 2e-6, len(x))  # float32 EMA-inverse noise is within tolerance
    assert len(AN.settled_holds(x, np.ones(len(x), bool), DT)) == 1
    live = np.ones(len(x), bool)
    live[100] = False  # a non-live step (reset) splits the run: 100 + 99 steps, neither >= 180
    assert AN.settled_holds(x, live, DT) == []
    y = x.copy()
    y[150:] += 1e-3  # a real target change splits it too
    assert AN.settled_holds(y, np.ones(len(y), bool), DT) == []


def test_settled_mask_2d():
    x = np.stack([_trace((0.05, 200)), _trace((0.05, 100), (0.1, 100))], 1)
    m = AN.settled_mask(x, np.ones_like(x, bool), DT)
    assert m[:, 0].sum() == 60 and m[140:, 0].all() and m[:, 1].sum() == 0


# ------------------------------------------------------------------ hypotheses
def test_h1_threshold():
    assert AN.hypotheses(0.005, None, None, None, None)["H1"] is True
    assert AN.hypotheses(0.00499, None, None, None, None)["H1"] is False


def test_h2_parts():
    h = AN.hypotheses(0.02, 0.005, 0, 0, None)
    assert h["H2a"] and h["H2b"] and h["H2"]
    h = AN.hypotheses(0.02, 0.0051, 0, 0, None)
    assert h["H2a"] is False and h["H2"] is False
    h = AN.hypotheses(0.02, 0.001, 1, 0, None)
    assert h["H2b"] is False and h["H2"] is False
    h = AN.hypotheses(0.02, 0.001, 0, 3, None)
    assert h["H2b"] is False


def test_h3_threshold():
    assert AN.hypotheses(0.02, 0.001, 0, 0, 0.01)["H3"] is True
    assert AN.hypotheses(0.02, 0.001, 0, 0, 0.0099)["H3"] is False


# ------------------------------------------------------------------ verdict cases 1-4
def test_verdict_case1():
    v = AN.verdict(AN.hypotheses(0.02, 0.001, 0, 0, 0.02))
    assert v["case"] == 1 and "MATERIAL CONTROL-PATH DEFECT" in v["verdict"]


def test_verdict_case2():
    v = AN.verdict(AN.hypotheses(0.02, 0.001, 0, 0, 0.002))
    assert v["case"] == 2 and v["verdict"] == "NON-MATERIAL INCONSISTENCY"


def test_verdict_case3_not_h1_precedes_case4():
    assert AN.verdict(AN.hypotheses(0.001, 0.0001, 0, 0, 0.02))["case"] == 3
    v = AN.verdict(AN.hypotheses(0.001, 0.0001, 5, 0, 0.02))  # H2(b) fails too: H1 alone decides
    assert v["case"] == 3 and v["verdict"] == "NOT SUPPORTED" and v["c1_adopted"] is False


def test_verdict_case4():
    v = AN.verdict(AN.hypotheses(0.02, 0.001, 2, 0, 0.02))
    assert v["case"] == 4 and v["verdict"].startswith("INCONCLUSIVE") and v["c1_adopted"] is False
    v = AN.verdict(AN.hypotheses(0.02, 0.001, 0, 1, 0.0))
    assert v["case"] == 4


def test_verdict_no_row_for_h2a_failure():
    v = AN.verdict(AN.hypotheses(0.02, 0.019, 0, 0, 0.02))
    assert v["case"] is None and "NO PRE-REGISTERED CASE" in v["verdict"]


# ------------------------------------------------------------------ displacement speed
def test_disp_speed_and_reset_boundary():
    q = np.array([0.0, 0.003, 0.006, 0.300, 0.0, 0.003])
    live = np.array([1, 1, 1, 0, 1, 1], bool)  # step 3 is a done step (state = next episode's reset)
    v = AN.disp_speed(q, live, DT)
    assert np.isnan(v[0])                       # first recorded step: undefined
    assert v[1] == pytest.approx(0.18) and v[2] == pytest.approx(0.18)
    assert np.isnan(v[3]) and np.isnan(v[4])    # the non-live step and the step after it
    assert v[5] == pytest.approx(0.18)
    assert AN.exceedances(v, 0.2) == 0
    assert AN.exceedances(np.array([0.21, 0.2101, np.nan]), 0.2) == 1  # > 1.05 x 0.2 = 0.21 strictly


def test_disp_speed_broadcasts_live_over_envs():
    q = np.zeros((4, 2))
    q[:, 1] = [0, 0.01, 0.02, 0.03]
    v = AN.disp_speed(q, np.ones((4, 2), bool), DT)
    assert np.isnan(v[0]).all() and v[1, 1] == pytest.approx(0.6) and v[1, 0] == 0


# ------------------------------------------------------------------ stability flags
def _flag_input(T=5, lift=0.3, torso=0.15, lift_t=0.3):
    return {"live": np.ones((T, 1), bool), "q_arm": np.tile([lift, -0.05, 0, 0, 0], (T, 1, 1)),
            "tgt_arm": np.tile([lift_t, -0.05, 0, 0, 0], (T, 1, 1)), "q_torso": np.full((T, 1), torso),
            "tgt_torso": np.full((T, 1), 0.5 * lift_t), "palm_pos": np.ones((T, 1, 3)),
            "palm_quat": np.tile([0, 0, 0, 1.0], (T, 1, 1))}


def test_flags_clean():
    f = AN.stability_flags(_flag_input(), LIM)
    assert f["any"] == 0 and f["live_samples"] == 5


def test_flag_nonfinite():
    d = _flag_input()
    d["palm_pos"][2, 0, 1] = np.nan
    f = AN.stability_flags(d, LIM)
    assert f["nonfinite"] == 1 and f["any"] == 1


def test_flag_out_of_limits_1mm():
    d = _flag_input()
    d["q_arm"][1, 0, 1] = 0.0009  # flex 0.9 mm above its 0 upper limit: inside the tolerance
    d["q_arm"][2, 0, 1] = 0.0011
    f = AN.stability_flags(d, LIM)
    assert f["out_of_limits"] == 1


def _pin_input(T, lift, torso, lift_t):
    d = _flag_input(T=T, lift=lift, torso=0.0, lift_t=lift_t)
    d["q_torso"] = np.asarray(torso, float).reshape(T, 1)
    return d


def test_flag_torso_reset_pose_not_flagged():
    # reset pose held for 2 s: lift = 0 -> torso = 0 is the coupling itself (target at the limit)
    f = AN.stability_flags(_flag_input(T=120, lift=0.0, torso=0.0, lift_t=0.0), LIM, DT)
    assert f["torso_at_limit"] == 0 and f["any"] == 0
    assert f["torso_at_limit_literal"] == 120  # the original wording flags it (descriptive only)


def test_flag_torso_transient_under_1s_not_flagged():
    # leaving the lower stop after a reset: torso at the limit 0.98 s while 0.5 x target is >= 5 mm away
    T = 120
    tq = np.full(T, 0.02)
    tq[:59] = 0.0005
    f = AN.stability_flags(_pin_input(T, 0.04, tq, 0.04), LIM, DT)
    assert f["torso_at_limit"] == 0 and f["torso_at_limit_events"] == 0
    tq[:60] = 0.0005  # exactly 1.0 s -> flagged
    f = AN.stability_flags(_pin_input(T, 0.04, tq, 0.04), LIM, DT)
    assert f["torso_at_limit"] == 60 and f["torso_at_limit_events"] == 1


def test_flag_torso_transient_split_by_non_live_not_flagged():
    T = 100
    d = _flag_input(T=T, lift=0.002, torso=0.0005, lift_t=0.05)
    d["live"][50] = False
    assert AN.stability_flags(d, LIM, DT)["torso_at_limit"] == 0


def test_flag_torso_persistent_pin_lower_flagged():
    # C0-like: torso pinned at 0 for 2 s while 0.5 x target = 25 mm
    f = AN.stability_flags(_flag_input(T=120, lift=0.002, torso=0.0005, lift_t=0.05), LIM, DT)
    assert f["torso_at_limit"] == 120 and f["torso_at_limit_events"] == 1 and f["any"] == 120


def test_flag_torso_persistent_pin_upper_flagged():
    f = AN.stability_flags(_flag_input(T=120, lift=0.60, torso=0.345, lift_t=0.60), LIM, DT)
    assert f["torso_at_limit"] == 120 and f["torso_at_upper_limit_tooling"] == 120


def test_flag_torso_upper_pin_with_target_at_limit_not_flagged():
    # 0.5 x 0.69 = 0.345: the target itself is at the limit (|.| < 5 mm), even with arm_lift < 0.68
    f = AN.stability_flags(_flag_input(T=120, lift=0.67, torso=0.345, lift_t=0.69), LIM, DT)
    assert f["torso_at_limit"] == 0 and f["any"] == 0
    assert f["torso_at_upper_limit_tooling"] == 120 and f["torso_at_limit_literal"] == 120
    # 4.9 mm away: still "at" the limit for A1.1
    f = AN.stability_flags(_flag_input(T=120, lift=0.67, torso=0.345, lift_t=0.6802), LIM, DT)
    assert f["torso_at_limit"] == 0


def test_flag_divergence():
    d = _flag_input(lift=0.3, torso=0.1999, lift_t=0.3)  # e_cmd = e_mimic = 0.0499: not > 0.05
    assert AN.stability_flags(d, LIM)["divergence"] == 0
    d = _flag_input(lift=0.3, torso=0.2001, lift_t=0.3)
    assert AN.stability_flags(d, LIM)["divergence"] == 5
    d = _flag_input(lift=0.3, torso=0.15, lift_t=0.42)  # e_cmd -0.06, e_mimic 0
    assert AN.stability_flags(d, LIM)["divergence"] == 5


def test_flags_ignore_non_live():
    d = _flag_input()
    d["palm_pos"][:] = np.nan
    d["live"][:] = False
    assert AN.stability_flags(d, LIM)["any"] == 0


# ------------------------------------------------------------------ misc
def test_quat_angle():
    q0 = np.array([0, 0, 0, 1.0])
    a = np.pi / 3
    q1 = np.array([0, 0, np.sin(a / 2), np.cos(a / 2)])
    assert AN.quat_angle(q0, q1) == pytest.approx(a)
    assert AN.quat_angle(q1, -q1) == pytest.approx(0.0, abs=1e-6)


def test_stats_abs_and_empty():
    s = AN.stats([-3.0, 1.0, 2.0])
    assert s["median"] == 2.0 and s["max"] == 3.0
    assert AN.stats([])["median"] is None


def test_held_segment():
    T = 20
    v = {"tr_secure_grasp": np.zeros((T, 1)), "phase": np.full((T, 1), 4.0)}
    v["tr_secure_grasp"][5:] = 1
    v["phase"][12:] = AN.RELEASE_PHASE
    assert AN.held_segment(v, 0, 0, T) == (5, 12)
    v["phase"][:] = 4
    assert AN.held_segment(v, 0, 0, T) == (5, T)
    v["tr_secure_grasp"][:] = 0
    assert AN.held_segment(v, 0, 0, T) is None
