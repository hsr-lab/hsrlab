# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""DEV02-CHAT analysis (the DEV02-CHAT analysis tool, v0.2-dev tooling) on synthetic substep traces. No Isaac.

The definitions and thresholds are the pre-registered ones (the internal DEV02-CHAT plan);
these tests pin the contact-state rule, event extraction (runs, onset state), the finite-difference
velocities, rate normalisation, the validator view, and every decision-rule branch incl. multiple-apply,
INCONCLUSIVE and A0 precedence.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "scripts", "dev", "analyse_contact_chatter.py")
if not os.path.isfile(_PATH):  # v0.2-dev tooling: export-ignore, not in the release package
    pytest.skip("needs the v0.2-dev analysis tooling, which the release package does not ship "
                "(development checkout only)", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("analyse_contact_chatter", _PATH)
AC = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = AC
_spec.loader.exec_module(AC)

DT = 1.0 / 120.0
DEC = 2
VLIM = np.array([0.2, 1.2, 2.0, 1.5, 1.5], np.float32)


def chunk(C=10, n=1, dec=DEC):
    """A static, contact-free chunk: q = 0, qd = 0, every control step active, none done."""
    T = C * dec
    z = {}
    for k, w in AC.SUB_FIELDS:
        z["sub_" + k] = np.zeros((T, n, w), np.float32)
    z["sub_vlim"][:] = VLIM
    z["sub_obj_clear"][:] = np.nan
    for k, w in AC.CTRL_FIELDS:
        z["ctrl_" + k] = np.zeros((C, n, w or 7), np.float32)
    z["ctrl_active"][:] = 1.0
    return z


def series(z, e=0, dec=DEC):
    return AC.env_series(z, e, dec)


# ------------------------------------------------------------------ contact state
def test_contact_state_rule():
    cs = AC.contact_state
    nan = np.nan
    assert cs(0, 0, 0, 0, nan) == AC.NONE
    assert cs(0.6, 0, 0.6, 0, nan) == AC.OBJECT          # one finger > 0.5 N on the object
    assert cs(0.5, 0, 0.5, 0, nan) == AC.NONE            # strictly greater
    assert cs(0, 0, 5.1, 0, nan) == AC.TABLE             # net - object > 5 N
    assert cs(0, 0, 5.0, 0, nan) == AC.NONE
    assert cs(1.0, 0, 6.5, 0, nan) == AC.TABLE | AC.OBJECT  # both: 6.5 - 1.0 > 5
    assert cs(1.0, 0, 6.0, 0, nan) == AC.OBJECT          # 6.0 - 1.0 = 5, not > 5
    # lowest corner <= 2 mm above the top while held (bilateral)
    assert cs(1.0, 1.0, 1.0, 1.0, 0.002) == AC.BOTH
    assert cs(1.0, 1.0, 1.0, 1.0, 0.0021) == AC.OBJECT
    assert cs(1.0, 0.0, 1.0, 0.0, 0.001) == AC.OBJECT    # not held (one finger only)
    assert cs(0, 0, 0, 0, 0.0) == AC.NONE                # resting on the table, not held
    assert cs(1.0, 1.0, 1.0, 1.0, nan) == AC.OBJECT      # off the footprint
    assert AC.STATES[AC.BOTH] == "both"


def test_validator_contact():
    vc = AC.validator_contact
    assert not vc(0, 0, 0, 0)
    assert vc(0.6, 0, 0.6, 0)
    assert vc(0, 0, 0, 5.1)
    assert not vc(0.5, 0.5, 5.5, 5.5)


# ------------------------------------------------------------------ runs and events
def test_runs():
    assert AC.runs([]) == []
    assert AC.runs([0, 1, 1, 0, 1]) == [(1, 3), (4, 5)]
    assert AC.runs([1, 1, 1]) == [(0, 3)]


def test_event_extraction_run_and_onset_state():
    z = chunk(C=10)
    j = 2
    z["sub_qd"][5:9, 0, j] = 1.06 * VLIM[j]
    z["sub_qd"][7, 0, j] = -1.5 * VLIM[j]                 # |qd| counts; peak at substep 7
    z["sub_f_obj_l"][5, 0, 0] = 0.7                       # onset in object contact
    z["sub_f_net_l"][5, 0, 0] = 0.7
    z["sub_f_obj_l"][6:9, 0, 0] = 0.0
    z["sub_f_net_l"][6:9, 0, 0] = 9.0                     # later substeps: table (not the onset)
    ev = AC.extract_events(series(z), DT, DEC, ["a", "b", "c", "d", "e"])
    assert len(ev) == 1
    e = ev[0]
    assert e["joint"] == "c" and e["joint_index"] == j
    assert e["onset_substep"] == 5 and e["len_substeps"] == 4
    assert e["onset_ctrl"] == 2 and e["onset_substep_in_ctrl"] == 1
    assert e["len_ctrl"] == 3                             # substeps 5..8 -> control steps 2, 3, 4
    assert e["state"] == "object"
    assert e["peak_ratio"] == pytest.approx(1.5, rel=1e-6)
    assert e["f_obj_l"] == pytest.approx(0.7)


def test_threshold_is_strict_and_per_joint():
    z = chunk(C=4)
    z["sub_qd"][2, 0, 0] = 1.05 * VLIM[0]                 # == 1.05 x limit: not over
    z["sub_qd"][3, 0, 1] = 1.0501 * VLIM[1]
    z["sub_qd"][3, 0, 3] = 2.0 * VLIM[3]                  # same substep, other joint: separate event
    ev = AC.extract_events(series(z), DT, DEC)
    assert sorted(e["joint_index"] for e in ev) == [1, 3]


def test_inactive_breaks_runs_and_is_not_counted():
    z = chunk(C=6)
    z["sub_qd"][:, 0, 1] = 2.0 * VLIM[1]                  # over everywhere
    z["ctrl_active"][2, 0, 0] = 0.0                       # control step 2 (substeps 4, 5) inactive
    ev = AC.extract_events(series(z), DT, DEC)
    assert [(e["onset_substep"], e["len_substeps"]) for e in ev] == [(0, 4), (6, 6)]
    t = AC.state_time(series(z), DT)
    assert t["none"] == pytest.approx(10 * DT)


# ------------------------------------------------------------------ finite differences
def test_fd_velocities_and_commanded_speed():
    C = 5
    z = chunk(C=C)
    v = 0.15                                              # m/s on arm_lift
    q = v * DT * np.arange(1, C * DEC + 1)
    z["sub_q"][:, 0, 0] = q
    z["ctrl_q_start"][:, 0, 0] = v * DT * DEC * np.arange(C)
    # target: steps of 0.003 per control step -> 0.18 m/s commanded
    tg = 0.003 * np.arange(1, C + 1)
    z["sub_tgt"][:, 0, 0] = np.repeat(tg, DEC)
    z["ctrl_tgt_start"][:, 0, 0] = 0.003 * np.arange(C)
    s = series(z)
    fd_s = AC.fd_substep(s["sub"], s["ctrl"], DT)
    fd_c = AC.fd_control(s["sub"], s["ctrl"], DT, DEC)
    cmd = AC.cmd_speed(s["sub"], s["ctrl"], DT, DEC)
    assert np.allclose(fd_s[:, 0], v, rtol=1e-4)
    assert np.allclose(fd_c[:, 0], v, rtol=1e-4)
    assert np.allclose(cmd[:, 0], 0.18, rtol=1e-4)


def test_fd_uses_control_start_at_first_substep_and_event_fields():
    """A velocity spike with no displacement (the M signature) vs a real jump."""
    z = chunk(C=4)
    z["sub_qd"][4, 0, 1] = 1.5 * VLIM[1]                  # spike, q static -> fd 0
    ev = AC.extract_events(series(z), DT, DEC)
    assert ev[0]["fd_onset_ratio"] == 0.0 and ev[0]["fd_ctrl_ratio"] == 0.0
    z = chunk(C=4)
    z["sub_qd"][4, 0, 1] = 1.5 * VLIM[1]
    jump = 1.5 * VLIM[1] * DT
    z["sub_q"][4:, 0, 1] = jump                           # substep 4 is the FIRST of control step 2
    z["ctrl_q_start"][3, 0, 1] = jump
    ev = AC.extract_events(series(z), DT, DEC)
    assert ev[0]["onset_substep_in_ctrl"] == 0
    assert ev[0]["fd_onset_ratio"] == pytest.approx(1.5, rel=1e-4)   # vs ctrl_q_start[2] = 0
    assert ev[0]["fd_ctrl_ratio"] == pytest.approx(0.75, rel=1e-4)   # over 2 substeps


def test_fd_ctrl_is_max_over_spanned_control_steps():
    z = chunk(C=4)
    z["sub_qd"][3:6, 0, 4] = 1.2 * VLIM[4]                # substeps 3..5 -> control steps 1, 2
    z["sub_q"][4:, 0, 4] = 2.0 * VLIM[4] * DT * DEC       # control step 2 moves at 2 x limit
    z["ctrl_q_start"][3, 0, 4] = 2.0 * VLIM[4] * DT * DEC
    ev = AC.extract_events(series(z), DT, DEC)
    assert ev[0]["fd_ctrl_onset_ratio"] == 0.0
    assert ev[0]["fd_ctrl_ratio"] == pytest.approx(2.0, rel=1e-4)


def test_substep_count_must_match_decimation():
    z = chunk(C=4)
    z["sub_q"] = z["sub_q"][:-1]
    with pytest.raises(ValueError):
        AC.env_series(z, 0, DEC)


# ------------------------------------------------------------------ validator view and rates
def test_validator_view_samples_last_substep_and_skips_done():
    z = chunk(C=4)
    z["sub_qd"][2, 0, 0] = 2 * VLIM[0]                    # first substep of control 1: invisible to the validator
    z["sub_qd"][5, 0, 0] = 2 * VLIM[0]                    # last substep of control 2: counted
    z["sub_f_obj_l"][5, 0, 0] = 1.0
    z["sub_qd"][7, 0, 1] = 2 * VLIM[1]                    # last substep of control 3, which is done: skipped
    z["ctrl_done"][3, 0, 0] = 1.0
    v = AC.validator_view(series(z), DEC)
    assert v["samples"] == 3
    assert v["over"] == [1, 0, 0, 0, 0]
    assert v["over_in_contact"] == [1, 0, 0, 0, 0]


def test_rate_normalisation():
    ev = [{"state": "object"}] * 3 + [{"state": "both"}] + [{"state": "none"}]
    agg = {"events": ev, "time": {"none": 100.0, "object": 6.0, "table": 0.0, "both": 2.0}}
    r = AC.rates(agg)
    assert r["object"]["rate"] == pytest.approx(0.5)
    assert r["both"]["rate"] == pytest.approx(0.5)
    assert r["table"]["rate"] is None                     # no time in state: undefined, not 0
    assert r["none"]["rate"] == pytest.approx(0.01)
    assert r["contact"]["events"] == 4 and r["contact"]["rate"] == pytest.approx(0.5)


def test_merge_pools_runs_with_the_same_key():
    def res(n_ev, t):
        return {"key": ("task", 1, False), "events": [{"state": "object"}] * n_ev,
                "time": {"none": 0.0, "object": t, "table": 0.0, "both": 0.0},
                "validator": {"samples": 10, "over": [1, 0, 0, 0, 0], "over_in_contact": [1, 0, 0, 0, 0],
                              "peak_ratio": [1.1, 0, 0, 0, 0]}, "meta": {}}
    m = AC.merge([res(2, 4.0), res(1, 2.0)])
    a = m[("task", 1, False)]
    assert len(a["events"]) == 3 and a["time"]["object"] == 6.0
    assert a["validator"]["samples"] == 20 and a["validator"]["over"][0] == 2


# ------------------------------------------------------------------ decision rules
def agg(n_contact=0, t_contact=10.0, fd=None, n_free=0):
    """Aggregate with ``n_contact`` object-contact events (fd_ctrl ratios ``fd``) in ``t_contact`` s."""
    fd = fd if fd is not None else [0.5] * n_contact
    ev = [{"state": "object", "fd_ctrl_ratio": f, "joint": "x"} for f in fd]
    ev += [{"state": "none", "fd_ctrl_ratio": 0.5, "joint": "x"}] * n_free
    return {"events": ev, "time": {"none": 50.0, "object": t_contact, "table": 0.0, "both": 0.0},
            "validator": None, "runs": []}


def study(rates_by_dt, fd_base, free_events=0, dts=(1, 2, 4), ext=None):
    """task + table_press per dt, rates_by_dt[d] contact events in 10 s of contact (all in task). The baseline
    events' fd_ctrl ratios are ``fd_base`` tiled to that count (fractions kept when it divides it)."""
    a = {("free_space", 1, False): agg(n_free=free_events)}
    for d in dts:
        n = rates_by_dt[d]
        fd = (list(fd_base) * (n // max(1, len(fd_base)) + 1))[:n] if d == 1 else None  # tiled to n events
        a[("task", d, False)] = agg(n_contact=n, t_contact=5.0, fd=fd)
        a[("table_press", d, False)] = agg(n_contact=0, t_contact=5.0)
    if ext is not None:
        a[("task", 1, True)] = agg(n_contact=ext, t_contact=5.0)
        a[("table_press", 1, True)] = agg(n_contact=0, t_contact=5.0)
    return a


def test_M_supported_at_exactly_90_percent():
    d = AC.decide(study({1: 10, 2: 9, 4: 8}, [0.5] * 9 + [1.2]))
    assert d["rules"]["M"]["status"] == AC.SUPPORTED
    assert d["frac_fd_ctrl_le_limit"] == pytest.approx(0.9)


def test_M_not_supported_below_90_percent():
    d = AC.decide(study({1: 10, 2: 9, 4: 8}, [0.5] * 8 + [1.2] * 2))
    assert d["rules"]["M"]["status"] == AC.NOT_SUPPORTED


def test_D_supported_and_each_condition_can_fail_it():
    fd = [0.5] * 5 + [1.2] * 5                            # M no, A's fraction yes
    d = AC.decide(study({1: 20, 2: 10, 4: 5}, fd))        # 5 <= 0.25 x 20, monotone
    assert d["rules"]["D"]["status"] == AC.SUPPORTED
    assert d["verdict"] == "D"
    d = AC.decide(study({1: 20, 2: 10, 4: 6}, fd))        # 6 > 5
    assert d["rules"]["D"]["status"] == AC.NOT_SUPPORTED and not d["rules"]["D"]["r480_le_25pct_r120"]
    d = AC.decide(study({1: 20, 2: 21, 4: 1}, fd))        # 1/240 above 1/120
    assert d["rules"]["D"]["status"] == AC.NOT_SUPPORTED and not d["rules"]["D"]["r240_le_r120"]
    d = AC.decide(study({1: 20, 2: 2, 4: 4}, fd))         # 1/480 above 1/240
    assert d["rules"]["D"]["status"] == AC.NOT_SUPPORTED and not d["rules"]["D"]["r480_le_r240"]


def test_A_supported_and_its_two_conditions():
    fd = [1.2] * 5 + [0.5] * 5                            # exactly 50 % > 1.05
    d = AC.decide(study({1: 20, 2: 18, 4: 15}, fd))       # 15 >= 0.75 x 20
    assert d["rules"]["A"]["status"] == AC.SUPPORTED and d["verdict"] == "A"
    d = AC.decide(study({1: 20, 2: 18, 4: 14}, fd))       # 14 < 15
    assert d["rules"]["A"]["status"] == AC.NOT_SUPPORTED
    d = AC.decide(study({1: 20, 2: 18, 4: 15}, [1.2] * 4 + [0.5] * 6))  # 40 %
    assert d["rules"]["A"]["status"] == AC.NOT_SUPPORTED


def test_multiple_rules_apply():
    d = AC.decide(study({1: 20, 2: 10, 4: 2}, [0.5] * 20))
    assert d["rules"]["M"]["status"] == AC.SUPPORTED and d["rules"]["D"]["status"] == AC.SUPPORTED
    assert d["verdict"] == "M+D"


def test_inconclusive_when_none_applies():
    d = AC.decide(study({1: 20, 2: 15, 4: 10}, [0.5] * 7 + [1.2] * 3))
    assert all(d["rules"][k]["status"] == AC.NOT_SUPPORTED for k in "MDA")
    assert d["verdict"] == "INCONCLUSIVE"


def test_no_baseline_contact_events_is_inconclusive():
    d = AC.decide(study({1: 0, 2: 0, 4: 0}, []))
    assert all(d["rules"][k]["status"] == AC.NO_EVENTS for k in "MDA")
    assert d["verdict"] == "INCONCLUSIVE"


def test_missing_runs_make_D_A_incomplete_but_M_evaluable():
    d = AC.decide(study({1: 10}, [1.2] * 10, dts=(1,)))
    assert d["rules"]["M"]["status"] == AC.NOT_SUPPORTED
    assert d["rules"]["D"]["status"] == AC.MISSING and d["rules"]["A"]["status"] == AC.MISSING
    assert d["verdict"] == "INCOMPLETE"
    d = AC.decide(study({1: 10}, [0.5] * 10, dts=(1,)))
    assert d["verdict"] == "M"                            # a supported rule stands without the other dts
    a = study({1: 10, 2: 9, 4: 8}, [0.5] * 10)
    del a[("table_press", 2, False)]                      # a contact condition missing at one dt
    assert AC.decide(a)["rules"]["D"]["status"] == AC.MISSING


def test_A0_precedence_and_sanity():
    d = AC.decide(study({1: 20, 2: 10, 4: 2}, [0.5] * 20, free_events=2))
    assert d["A0"]["status"] == "FINDING" and d["A0"]["events"] == 2
    assert d["headline"].startswith("A0 FINDING")
    assert d["verdict"] == "M+D"                          # still evaluated, reported after A0
    assert d["headline"].index("A0") < d["headline"].index("M+D")
    d = AC.decide(study({1: 20, 2: 10, 4: 2}, [0.5] * 20))
    assert d["A0"]["status"] == "SANITY_HOLDS" and not d["headline"].startswith("A0")
    a = study({1: 20, 2: 10, 4: 2}, [0.5] * 20)
    del a[("free_space", 1, False)]
    assert AC.decide(a)["A0"]["status"] == AC.MISSING


def test_A0_counts_any_free_space_event_regardless_of_state():
    a = study({1: 20, 2: 10, 4: 2}, [0.5] * 20)
    a[("free_space", 1, False)]["events"].append({"state": "object", "fd_ctrl_ratio": 0.1, "joint": "y"})
    assert AC.decide(a)["A0"]["events"] == 1


def test_secondary_flag_comparison_is_descriptive():
    d = AC.decide(study({1: 20, 2: 10, 4: 2}, [0.5] * 20, ext=10))
    sec = d["secondary"]["pooled_contact"]
    assert sec["off"]["rate"] == pytest.approx(2.0) and sec["on"]["rate"] == pytest.approx(1.0)
    assert sec["ratio_on_off"] == pytest.approx(0.5)
    assert d["verdict"] == "M+D"                          # the flag runs never enter M / D / A
    assert "task" in d["secondary"] and "free_space" not in d["secondary"]
