# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""DEV02-LIFT tooling (the internal DEV02-LIFT plan). EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE.

Pure tests of the DEV02-LIFT classifier (dev tooling; loaded by path, no Isaac): the plan's constants, the per-trial
summary arithmetic and the ordered classification rules (F-drop, T-timing, H-height with H-cmd / H-sag / H-slip /
H-low, G-predicate, Unclassified) on synthetic traces with known answers, and the cross-run aggregation
(recurring failures, extra failures at S / P, isolation inputs).
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_LM_PATH = ROOT / "scripts" / "dev" / "lift_margin_classify.py"
if not _LM_PATH.is_file():  # v0.2-dev tooling: export-ignore, not in the release package
    pytest.skip("needs the v0.2-dev lift-margin classifier, which the release package does not ship "
                "(development checkout only)", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("lift_margin_classify_t", _LM_PATH)
lm = importlib.util.module_from_spec(_spec)
sys.modules["lift_margin_classify_t"] = lm
_spec.loader.exec_module(lm)

LH, GT, MS, DT = 0.70, 0.07, 0.105, 1.0 / 60.0
REST = 0.645  # object centre at rest (table 0.62 + 0.025)


def make_trace(n_close=10, n_lift=40, n_hold=60, rise=0.10, obj_follow=1.0, offset=0.0, mid=0.02, span=0.09,
               slip_z=0.0, drop_at=None, drop_fall=0.0, sag=0.0, end_rate=0.0, lift_unfinished=False,
               step0=300, mid_after_peak=None):
    """A synthetic close -> lift -> hold trace. The arm_lift target rises by ``rise`` over the lift phase, the
    achieved q by ``rise - sag``; the object follows the palm (``obj_follow``), sits ``offset`` above the pads."""
    tr = {k: [] for k in lm.TRACE_FIELDS}
    n = n_close + n_lift + (0 if lift_unfinished else n_hold)
    palm0, cmd0 = 0.80, 0.30
    z_obj = REST
    for k in range(n):
        if k < n_close:
            ph, f = "close", 0.0
        elif k < n_close + n_lift:
            ph, f = "lift", (k - n_close + 1) / n_lift
        else:
            ph, f = "hold", 1.0
        cmd = cmd0 + rise * f
        q = cmd0 + (rise - sag) * f
        palm = palm0 + (q - cmd0)
        if k >= n_close + n_lift + n_hold - 6 and end_rate:
            palm += end_rate * DT * (k - (n_close + n_lift + n_hold - 7))
        z_obj = REST + obj_follow * (q - cmd0)
        sz = 0.0
        if k >= n_close:
            sz = slip_z * f
            z_obj -= sz
        d = mid
        if drop_at is not None and k >= drop_at:
            d = 0.12
            z_obj -= drop_fall * min(1.0, (k - drop_at + 1) / 5)
        if mid_after_peak is not None and k >= n_close + n_lift:
            d = mid_after_peak
        tr["step"].append(step0 + k)
        tr["phase"].append(ph)
        tr["obj_z"].append(z_obj)
        tr["palm_z"].append(palm)
        tr["padmid_z"].append(z_obj - offset)
        tr["lift_cmd"].append(cmd)
        tr["lift_q"].append(q)
        tr["torso_q"].append(0.5 * q)
        tr["mid_dist"].append(d)
        tr["span"].append(span)
        tr["obj_palm_x"].append(0.0)
        tr["obj_palm_y"].append(0.0)
        tr["obj_palm_z"].append(0.10 + sz)
        tr["force_l"].append(None)
        tr["force_r"].append(None)
    return tr


def summ(tr):
    return lm.summarize(tr, LH, GT, MS, DT, episode_steps=600)


def cls(tr):
    c = lm.classify(summ(tr))
    return c["class"], c["sub_label"]


# ------------------------------------------------------------------ constants restated from the plan
def test_plan_constants():
    assert lm.LIFT_CLEARANCE_M == 0.08 and lm.DROP_M == 0.010 and lm.RISE_RATE_MPS == 0.005
    assert lm.SAG_M == 0.005 and lm.SLIP_M == 0.005 and lm.ISOLATION_SHARE == 0.80
    assert lm.CLASSES == ("F-drop", "T-timing", "H-height", "G-predicate", "Unclassified")
    assert lm.H_SUBS == ("H-cmd", "H-sag", "H-slip", "H-low")


# ------------------------------------------------------------------ summary arithmetic
def test_summary_numbers():
    s = summ(make_trace(rise=0.04, sag=0.002, offset=0.01))
    assert s["cmd_lift_rise_m"] == pytest.approx(0.04, abs=1e-6)
    assert s["ach_lift_rise_m"] == pytest.approx(0.038, abs=1e-6)
    assert s["lift_shortfall_m"] == pytest.approx(0.002, abs=1e-6)
    assert s["peak_margin_m"] == pytest.approx(REST + 0.038 - LH, abs=1e-6)
    assert s["grasp_height_offset_m"] == pytest.approx(0.01, abs=1e-9)
    assert s["h_cmd_required_rise_m"] == pytest.approx(0.09, abs=1e-9)
    assert s["palm_rise_from_close_m"] == pytest.approx(0.038, abs=1e-6)
    assert s["lift_finished"] and s["held_all_lift_steps"] and s["last_phase"] == "hold"
    assert s["t_close_start_s"] == pytest.approx(300 * DT, abs=1e-4)
    assert s["t_lift_start_s"] == pytest.approx(310 * DT, abs=1e-4)
    assert s["t_lift_end_s"] == pytest.approx(350 * DT, abs=1e-4)
    assert s["t_height_cross_s"] is None
    assert s["predicate_terms_false_at_peak"] == ["height"]
    assert s["slip_palm_z_m"] == pytest.approx(0.0)
    assert not s["forces_measurable"]


def test_empty_trace_is_unclassified():
    s = summ({k: [] for k in lm.TRACE_FIELDS})
    assert s["empty"]
    assert lm.classify(s)["class"] == "Unclassified"


# ------------------------------------------------------------------ ordered rules
def test_h_cmd():
    # commanded 4 cm < 8 cm + offset: H-cmd regardless of sag / slip
    assert cls(make_trace(rise=0.04)) == ("H-height", "H-cmd")
    assert cls(make_trace(rise=0.04, sag=0.01)) == ("H-height", "H-cmd")


def test_h_cmd_threshold_includes_offset():
    # rise 0.085 m: sufficient against 0.08 + 0 (not H-cmd), insufficient against 0.08 + 0.01; peak below 0 needs
    # the object to lag the palm (obj_follow), so it stays H
    t0 = make_trace(rise=0.085, obj_follow=0.5, offset=0.0)
    t1 = make_trace(rise=0.085, obj_follow=0.5, offset=0.01)
    assert cls(t0) == ("H-height", "H-low")
    assert cls(t1) == ("H-height", "H-cmd")


def test_h_cmd_cartesian_sensitivity():
    # arm_lift pinned (target rise 0) while the controller planned a 4 cm Cartesian raise: H-cmd on both; with a
    # 10 cm planned raise the sensitivity label falls through to the next sub-label
    s = summ(make_trace(rise=0.0))
    s["controller_lift_raise_m"] = 0.04
    c = lm.classify(s)
    assert c["sub_label"] == "H-cmd" and c["sub_label_cartesian_cmd"] == "H-cmd"
    s["controller_lift_raise_m"] = 0.10
    c = lm.classify(s)
    assert c["sub_label"] == "H-cmd" and c["sub_label_cartesian_cmd"] == "H-low"
    assert lm.classify(summ(make_trace(rise=0.04)))["sub_label_cartesian_cmd"] is None


def test_h_sag():
    assert cls(make_trace(rise=0.10, sag=0.05)) == ("H-height", "H-sag")
    # 5 mm exactly is not "more than 5 mm"
    s = summ(make_trace(rise=0.10, sag=0.005, obj_follow=0.5))
    assert lm.classify(s)["sub_label"] != "H-sag"


def test_h_slip():
    c = cls(make_trace(rise=0.10, slip_z=0.05))
    assert c == ("H-height", "H-slip")


def test_h_low():
    assert cls(make_trace(rise=0.10, obj_follow=0.4)) == ("H-height", "H-low")


def test_f_drop_first():
    # the hold breaks during lift and the object falls 3 cm: F-drop wins over T / H
    tr = make_trace(rise=0.04, drop_at=30, drop_fall=0.03)
    assert cls(tr) == ("F-drop", None)
    # a 5 mm fall after the break is not a drop (and not held through lift -> not H): unclassified
    tr = make_trace(rise=0.04, drop_at=30, drop_fall=0.005)
    assert cls(tr)[0] == "Unclassified"


def test_t_timing_unfinished_lift():
    assert cls(make_trace(rise=0.04, lift_unfinished=True)) == ("T-timing", None)


def test_t_timing_palm_still_rising():
    assert cls(make_trace(rise=0.04, end_rate=0.02)) == ("T-timing", None)
    # below 5 mm/s: not T
    assert cls(make_trace(rise=0.04, end_rate=0.004))[0] == "H-height"


def test_t_needs_negative_margin():
    # lift unfinished but the object already above the threshold: not T (and all terms true at some step, so not G
    # either -- a success-shaped trace that only the validator's success flag would exclude)
    s = summ(make_trace(rise=0.10, lift_unfinished=True))
    assert s["peak_margin_m"] > 0 and not s["lift_finished"]
    assert lm.classify(s)["class"] == "Unclassified"


def test_g_predicate():
    # object high enough but the pad midpoint is > 7 cm from it throughout (held never true) -> G, midpoint failing
    tr = make_trace(rise=0.10, mid=0.08)
    s = summ(tr)
    c = lm.classify(s)
    assert c["class"] == "G-predicate"
    assert c["failing_terms"] == {"midpoint": s["steps_margin_ge_0"]}


def test_g_span():
    tr = make_trace(rise=0.10, span=0.11)
    c = lm.classify(summ(tr))
    assert c["class"] == "G-predicate" and set(c["failing_terms"]) == {"span"}


def test_labels_and_grouping():
    assert lm.label({"class": "H-height", "sub_label": "H-cmd"}) == "H-cmd"
    assert lm.label({"class": "G-predicate", "sub_label": None}) == "G-predicate"
    assert lm.grouped("H-slip") == lm.grouped("F-drop")
    assert lm.grouped("H-cmd") == lm.grouped("T-timing") == lm.grouped("H-sag")
    assert lm.grouped("H-low") == lm.grouped("G-predicate")


# ------------------------------------------------------------------ aggregation
def _rows(fail: dict[int, tuple[str, str | None]], n=20):
    return [{"trial": i, "success": i not in fail, "class": fail.get(i, (None, None))[0],
             "sub_label": fail.get(i, (None, None))[1]} for i in range(n)]


def test_aggregate_isolation_inputs():
    H = ("H-height", "H-cmd")
    G = ("G-predicate", None)
    runs = {("none", 1): _rows({0: H, 6: H}), ("S", 1): _rows({0: H, 6: H, 15: G}),
            ("P", 1): _rows({0: H, 6: H, 14: G, 15: G}),
            ("none", 2): _rows({3: H}), ("S", 2): _rows({3: H}), ("P", 2): _rows({3: G})}
    a = lm.aggregate(runs)
    assert a["per_level"]["S"]["label"]["counts"] == {"G-predicate": 1, "H-cmd": 3}
    assert a["per_level"]["S"]["label"]["top"] == "H-cmd"
    assert a["per_level"]["S"]["label"]["top_share"] == 0.75
    iso = a["isolation_inputs"]
    assert [(r["seed"], r["trial"]) for r in iso["recurring_trials"]] == [(1, 0), (1, 6), (2, 3)]
    # 9 recurring instances, 8 H-cmd, 1 G
    assert iso["recurring_all_levels"]["label"]["counts"] == {"G-predicate": 1, "H-cmd": 8}
    assert iso["S_top_label"] == {"top": "H-cmd", "S_share": 0.75, "recurring_share_of_same": round(8 / 9, 4)}
    assert iso["extra_failures_vs_none"]["S"]["n"] == 1
    assert iso["extra_failures_vs_none"]["P"]["n"] == 2
    assert {x["trial"] for x in iso["extra_failures_vs_none"]["P"]["trials"]} == {14, 15}
    assert a["per_run"]["S_s1"]["success_string"][15] == "0"


def test_aggregate_skips_missing_levels_for_recurrence():
    runs = {("none", 1): _rows({0: ("H-height", "H-low")}), ("S", 1): _rows({0: ("H-height", "H-low")})}
    a = lm.aggregate(runs)
    assert a["isolation_inputs"]["recurring_trials"] == []
    assert "P" not in a["per_level"]
