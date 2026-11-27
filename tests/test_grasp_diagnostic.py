# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""DEV02-GDIAG analysis (the DEV02-GDIAG analysis tool, v0.2-dev tooling) on synthetic traces. No Isaac.

The thresholds are the pre-registered ones (the internal DEV02-GDIAG plan); these
tests pin each measure, the H1/H2/H3 rules, every DECISION branch and empty-population handling.
"""

from __future__ import annotations

import importlib.util
import json
import math
import os
import sys

import numpy as np
import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "scripts", "dev", "analyse_grasp_diagnostic.py")
if not os.path.isfile(_PATH):  # v0.2-dev tooling: export-ignore, not in the release package
    pytest.skip("needs the v0.2-dev analysis tooling, which the release package does not ship "
                "(development checkout only)", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("analyse_grasp_diagnostic", _PATH)
D = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = D
_spec.loader.exec_module(D)

DT = 1.0 / 60.0


def trace(T=200, contact=100, grip_closed_from=None, secure_from=None, bilateral_from=None):
    """Static arm at q=0 with q_cmd=q (no lead), open gripper unless closed from ``grip_closed_from``."""
    t = np.arange(T)
    grip = np.ones(T, np.float32)
    if grip_closed_from is not None:
        grip[grip_closed_from:] = -1.0
    f = np.zeros(T, np.float32)
    if contact is not None:
        f[contact:] = 1.0
    return {
        "grip_cmd": grip, "force_l": f.copy(), "force_r": np.zeros(T, np.float32),
        "bilateral": (t >= bilateral_from).astype(np.float32) if bilateral_from is not None else np.zeros(T, np.float32),
        "secure_grasp": (t >= secure_from).astype(np.float32) if secure_from is not None else np.zeros(T, np.float32),
        "reached": np.zeros(T, np.float32),
        "q_arm": np.zeros((T, 5), np.float32), "q_cmd": np.zeros((T, 5), np.float32),
        "qd_arm": np.zeros((T, 5), np.float32), "raw_arm": np.zeros((T, 5), np.float32),
        "obj_pos": np.zeros((T, 3), np.float32), "palm_pos": np.zeros((T, 3), np.float32),
        "obj_in_palm": np.tile([0.0, 0.0, 0.10], (T, 1)).astype(np.float32),
        "padmid_in_palm": np.tile([0.0, 0.0, 0.07], (T, 1)).astype(np.float32),
        "span": np.full(T, 0.08, np.float32),
    }


# ------------------------------------------------------------------------------------------ gripper
def test_closed_at_first_contact():
    assert D.closed_at_first_contact(trace(contact=100, grip_closed_from=100)) is True
    assert D.closed_at_first_contact(trace(contact=100, grip_closed_from=101)) is False
    assert D.closed_at_first_contact(trace(contact=100)) is False
    tr = trace(contact=100)
    tr["force_l"][:] = 0
    tr["force_r"][50:] = 0.6  # either finger, > 0.5 N
    tr["grip_cmd"][50] = -1
    assert D.first_contact(tr) == 50 and D.closed_at_first_contact(tr) is True
    tr["force_r"][50:] = 0.5  # not > 0.5
    assert D.first_contact(tr) is None and D.closed_at_first_contact(tr) is None


def test_precontact_closed_fraction():
    tr = trace(contact=100, grip_closed_from=20)
    assert D.precontact_closed_fraction(tr) == pytest.approx(0.8)
    assert D.precontact_closed_fraction(trace(contact=100)) == 0.0
    assert D.precontact_closed_fraction(trace(contact=None)) is None
    assert D.precontact_closed_fraction(trace(contact=0)) is None
    m = D.episode_measures(tr, DT)
    assert m["precontact_closed_time_s"] == pytest.approx(80 * DT)


def test_pad_object_distance_is_rotation_invariant():
    tr = trace()
    assert D.pad_obj_dist(tr) == pytest.approx(np.full(200, 0.03), abs=1e-6)


# ------------------------------------------------------------------------------------------ stalled integration
def _stall_case(T=100, moving=False, runaway=True):
    tr = trace(T=T, contact=None)
    j = 1
    d = D.DELTA[j]
    # command runs away at 0.55 Δ per step from step 0 while the joint stays at 0 (lead = 0.55 t)
    tr["q_cmd"][:, j] = np.arange(T) * 0.55 * d if runaway else 20 * d
    if moving:
        tr["qd_arm"][:, j] = 0.5 * D.VMAX[j]
    return tr, j


def test_stalled_integration_runaway_while_stalled():
    tr, j = _stall_case()
    cnt, n = D.stalled_counts(tr)
    # lead = 0.55 t > 5 for t >= 10; lead[t] > lead[t-10] always; t >= 10 required -> steps 10..99 = 90
    assert n == 100 and cnt[j] == 90
    assert cnt[0] == 0 and cnt[3] == 0


def test_stalled_integration_zero_when_joint_moves():
    tr, j = _stall_case(moving=True)
    assert D.stalled_counts(tr)[0][j] == 0


def test_stalled_integration_zero_when_lead_constant():
    tr, j = _stall_case(runaway=False)  # lead = 20 > 5, stationary, but not growing
    assert D.stalled_counts(tr)[0][j] == 0


def test_stalled_stops_at_secure_grasp_latch():
    tr, j = _stall_case()
    tr["secure_grasp"][50:] = 1
    cnt, n = D.stalled_counts(tr)
    assert n == 50 and cnt[j] == 40  # 10..49


def test_qd_threshold_five_percent_of_vmax():
    tr, j = _stall_case()
    tr["qd_arm"][:, j] = 0.051 * D.VMAX[j]  # float32 trace: test just above the strict bound
    assert D.stalled_counts(tr)[0][j] == 0
    tr["qd_arm"][:, j] = 0.049 * D.VMAX[j]
    assert D.stalled_counts(tr)[0][j] == 90


def test_p95_lead():
    tr = trace(T=100, contact=None)
    tr["q_cmd"][:, 0] = np.arange(100) * D.DELTA[0]  # lead_0 = t
    p = D.p95_lead(tr)
    assert p[0] == pytest.approx(np.percentile(np.arange(100), 95))
    assert p[1] == 0.0
    tr["secure_grasp"][:] = 1
    assert D.p95_lead(tr) is None


# ------------------------------------------------------------------------------------------ geometry / timing
def test_pregrasp_object_displacement_and_approach_speed():
    tr = trace(T=100, contact=60, bilateral_from=80)
    tr["obj_pos"][:, 0] = np.linspace(0, 0.099, 100)
    assert D.pregrasp_obj_disp(tr) == pytest.approx(0.079, abs=1e-6)  # obj_xy[79] - obj_xy[0]
    tr["bilateral"][:] = 0
    assert D.pregrasp_obj_disp(tr) == pytest.approx(0.099, abs=1e-6)
    tr["bilateral"][:] = 1
    assert D.pregrasp_obj_disp(tr) is None
    tr["palm_pos"][:, 1] = np.arange(100) * 0.001  # 0.06 m/s
    assert D.approach_speed(tr, DT) == pytest.approx(0.06)
    assert D.approach_speed(trace(contact=None), DT) is None


# ------------------------------------------------------------------------------------------ Amendment 1 A1.2
def test_unwind_cost_descriptive():
    assert D.ABS_EMA_UNWIND_STEPS == 9  # ceil(ln 0.05 / ln 0.7)
    tr = trace(T=100, contact=None)
    tr["q_cmd"][:, 1] = (np.arange(100) * 0.5 + 0.25) * D.DELTA[1]  # lead = 0.5 t + 0.25 -> ceil
    tr["secure_grasp"][80:] = 1  # pre-grasp = steps 0..79
    u = D.unwind_cost([tr])
    c = np.ceil(np.arange(80) * 0.5 + 0.25)
    assert u["steps"] == 80
    assert u["median"][1] == pytest.approx(np.median(c)) and u["p95"][1] == pytest.approx(np.percentile(c, 95))
    assert u["median"][0] == 0.0
    tr["secure_grasp"][:] = 1
    assert D.unwind_cost([tr])["median"] == [None] * 5
    # never part of a criterion: the DECISION ignores it
    assert D.decide({"dominant": False}, {"strong": False}, {"consistent": False})["row"] == "NONE"


# ------------------------------------------------------------------------------------------ H3
def test_h3_displacement_ratio_formula():
    sa, sr = [1.0] * 5, [0.1] * 5
    ranges = [0.69, 2.62, 5.93, 3.14, 5.59]
    rel, ab, ratio = D.h3_displacements(sa, sr, ranges)
    j = 1
    exp_rel = 0.1 * (1.2 / 60) * math.sqrt(60)
    exp_abs = 1.0 * (2.62 / 2) * math.sqrt(0.3 / 1.7)
    assert rel[j] == pytest.approx(exp_rel) and ab[j] == pytest.approx(exp_abs)
    assert ratio[j] == pytest.approx(exp_rel / exp_abs)


def _log(vals):
    return {i: {"grasped": v, "std": 0.1} for i, v in enumerate(vals)}


def test_h3_consistency():
    lost = _log([0.0] * 100 + [0.5] * 100 + [0.0] * 600)
    kept = _log([0.0] * 100 + [0.5] * 700)
    never = _log([0.05] * 800)
    r = [0.69, 2.62, 5.93, 3.14, 5.59]
    assert D.test_h3(D.ABS_STD_KNOWN, D.REL_STD_KNOWN, r, lost)["consistent"] is True
    assert D.test_h3(D.ABS_STD_KNOWN, D.REL_STD_KNOWN, r, kept)["consistent"] is False
    assert D.test_h3(D.ABS_STD_KNOWN, D.REL_STD_KNOWN, r, never)["consistent"] is False
    assert D.test_h3(D.ABS_STD_KNOWN, D.ABS_STD_KNOWN, r, lost)["consistent"] is False  # ratio not < 0.1
    assert D.test_h3(D.ABS_STD_KNOWN, D.REL_STD_KNOWN, r, None)["consistent"] is None


def test_parse_train_log(tmp_path):
    p = tmp_path / "log"
    p.write_text("\x1b[1m Learning iteration 0/3 \x1b[0m\nMean action std: 1.00\nEpisode_Reward/grasped: 0.0000\n"
                 "  Learning iteration 1/3\nMean action std: 0.50\nEpisode_Reward/grasped: 0.2500\n")
    L = D.parse_train_log(str(p))
    assert L == {0: {"std": 1.0, "grasped": 0.0}, 1: {"std": 0.5, "grasped": 0.25}}


# ------------------------------------------------------------------------------------------ H1 / H2 / DECISION
def _agg(cac=0.9, pcf=0.9, sec=0.0, S=(0.0,) * 5, p95=(0.0,) * 5):
    return {"closed_at_first_contact_rate": cac, "median_precontact_closed_fraction": pcf,
            "secure_grasp_rate": sec, "S": list(S), "median_p95_lead": list(p95)}


H3_YES = {"consistent": True}
H3_NO = {"consistent": False}


def test_h1_rules():
    A = _agg(cac=0.5, pcf=0.5)
    assert D.test_h1(A, _agg(cac=0.8, pcf=0.8), _agg(sec=0.2))["dominant"] is True
    assert D.test_h1(A, _agg(cac=0.8, pcf=0.8), _agg(sec=0.19))["dominant"] is False
    h = D.test_h1(A, _agg(cac=0.79, pcf=0.9), _agg(sec=0.5))
    assert h["a"] is False and h["supported"] is False and h["dominant"] is False
    h = D.test_h1(_agg(cac=0.6, pcf=0.5), _agg(cac=0.85, pcf=0.9), _agg(sec=0.5))  # diff 0.25
    assert h["a"] is False
    h = D.test_h1(_agg(cac=0.5, pcf=0.65), _agg(cac=0.9, pcf=0.9), _agg(sec=0.5))  # (b) diff 0.25
    assert h["a"] is True and h["b"] is False


def test_h2_rules():
    A = _agg(S=(0.05, 0.0, 0.5, 0.0, 0.0))
    h = D.test_h2(A, _agg(S=(0.10, 0.0, 0.9, 0.0, 0.0), p95=(12.0, 0, 0, 0, 0)))
    assert h["per_joint"]["arm_lift"]["supported"] is True and h["strong"] is True
    h = D.test_h2(A, _agg(S=(0.10, 0.0, 0.9, 0.0, 0.0), p95=(9.9, 0, 0, 0, 0)))
    assert h["supported"] is True and h["strong"] is False
    h = D.test_h2(A, _agg(S=(0.09, 0.0, 0.9, 0.0, 0.0), p95=(50, 50, 50, 50, 50)))  # arm_roll not an H2 joint
    assert h["supported"] is False and h["strong"] is False
    h = D.test_h2(_agg(S=(0.06,) * 5), _agg(S=(0.11,) * 5, p95=(50,) * 5))  # < 2x ABS
    assert h["supported"] is False


def _decide(h1dom, h2strong, h3):
    return D.decide({"dominant": h1dom}, {"strong": h2strong}, h3)["row"]


def test_decision_branches():
    assert _decide(True, True, H3_YES) == "H1"       # H2 strong but dominated by H1
    assert _decide(True, False, H3_NO) == "H1"
    assert _decide(False, True, H3_YES) == "H2"
    assert _decide(False, False, H3_YES) == "H3"
    assert _decide(False, False, H3_NO) == "NONE"


def test_decision_not_measurable():
    assert _decide(None, True, H3_YES) == "NM"
    assert _decide(False, None, H3_YES) == "NM"
    assert _decide(False, False, {"consistent": None}) == "NM"
    assert _decide(True, None, {"consistent": None}) == "H1"  # a higher row already decides


# ------------------------------------------------------------------------------------------ empty populations
def test_empty_populations_not_measurable():
    no_contact = [D.episode_measures(trace(contact=None), DT) for _ in range(3)]
    agg = D.run_aggregate(no_contact)
    assert agg["contact_episodes"] == 0
    assert agg["closed_at_first_contact_rate"] is None
    assert agg["median_precontact_closed_fraction"] is None
    assert agg["median_approach_speed_mps"] is None
    h1 = D.test_h1(agg, agg, D.run_aggregate([]))
    assert h1["a"] is None and h1["supported"] is None and h1["dominant"] is None
    # a measured forced-open secure-grasp rate below 0.20 already rules DOMINANT out
    assert D.test_h1(agg, agg, agg)["dominant"] is False
    all_grasped = []
    for _ in range(2):
        tr = trace(contact=None)
        tr["secure_grasp"][:] = 1
        all_grasped.append(D.episode_measures(tr, DT))
    g = D.run_aggregate(all_grasped)
    assert g["pregrasp_steps"] == 0 and g["S"] == [None] * 5 and g["median_p95_lead"] == [None] * 5
    h2 = D.test_h2(g, g)
    assert h2["supported"] is None and h2["strong"] is None
    empty = D.run_aggregate([])
    assert empty["secure_grasp_rate"] is None and empty["closed_at_first_contact_rate"] is None
    assert "NOT MEASURABLE" in D._f(None)


def test_end_to_end_on_synthetic_runs(tmp_path):
    def write(d, traces, override):
        os.makedirs(d / "traces")
        eps = []
        for i, tr in enumerate(traces):
            rel = f"traces/ep_{i:04d}.npz"
            np.savez_compressed(d / rel, **tr)
            eps.append({"episode": i, "env": i, "trace": rel, "stage_secure_grasp": bool(tr["secure_grasp"].any())})
        meta = {"step_dt": DT, "seed": 101, "task": "x", "gripper_override": override,
                "recorder": {"arm_joints": D.ARM_JOINTS, "soft_pos_limits": [[0, 0.69], [-2.62, 0], [-1.92, 3.67],
                                                                             [-1.92, 1.22], [-1.92, 3.67]]}}
        (d / "meta.json").write_text(json.dumps(meta))
        (d / "episodes.json").write_text(json.dumps(eps))
    A = [trace(contact=100, grip_closed_from=150, secure_from=120) for _ in range(4)]
    R = [trace(contact=100, grip_closed_from=0) for _ in range(4)]
    F = [trace(contact=100, grip_closed_from=110, secure_from=150) for _ in range(4)]
    for name, tr, ov in (("a", A, "none"), ("r", R, "none"), ("f", F, "open_until_reached")):
        write(tmp_path / name, tr, ov)
    out = tmp_path / "out"
    assert D.main(["--abs", str(tmp_path / "a"), "--rel", str(tmp_path / "r"), "--rel_forced", str(tmp_path / "f"),
                   "--abs_train_log", "", "--rel_train_log", "", "--out", str(out), "--no_figures"]) == 0
    res = json.loads((out / "gdiag_result.json").read_text())
    assert res["H1"]["supported"] is True and res["H1"]["dominant"] is True
    assert res["DECISION"]["row"] == "H1"
    assert (out / "gdiag_per_episode.json").exists() and (out / "gdiag_summary.txt").exists()
