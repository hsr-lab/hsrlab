# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Classifier and derived quantities of the DEV02-TAUDIT transport audit, on synthetic traces. No Isaac.

The thresholds are the pre-registered ones (the internal DEV02-TAUDIT plan); these
tests pin each category, the earliest-event precedence and the hypothesis/decision rules.
"""

from __future__ import annotations

import importlib.util
import os
import sys

import numpy as np
import pytest

_PATH = os.path.join(os.path.dirname(__file__), "..", "scripts", "dev", "analyse_transport_audit.py")
if not os.path.isfile(_PATH):  # v0.2-dev tooling: export-ignore, not in the release package
    pytest.skip("needs the v0.2-dev analysis tooling, which the release package does not ship "
                "(development checkout only)", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("analyse_transport_audit", _PATH)
A = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = A
_spec.loader.exec_module(A)

DT = 1.0 / 60.0
P = A.Params(dt=DT, place_tol=0.03, episode_steps=1440)
TG = 100


def trace(T=600, tg=TG, dxy0=0.30, rate=0.02):
    """Held from tg on, dxy shrinking at ``rate`` m/s (no stall), nothing saturated, clear of the table."""
    t = np.arange(T)
    dxy = np.where(t <= tg, dxy0, dxy0 - (t - tg) * DT * rate)
    sg = (t >= tg).astype(np.float32)
    return {
        "secure_grasp": sg,
        "bilateral": (t >= tg - 10).astype(np.float32),
        "dxy": dxy.astype(np.float32),
        "obj_in_palm": np.tile([0.0, 0.0, 0.05], (T, 1)).astype(np.float32),
        "padmid_in_palm": np.tile([0.0, 0.0, 0.05], (T, 1)).astype(np.float32),
        "force_l": np.full(T, 10.0, np.float32), "force_r": np.full(T, 10.0, np.float32),
        "span": np.full(T, 0.086, np.float32),
        "obj_h": np.where(t >= tg - 10, 0.08, 0.0).astype(np.float32),
        "arm_lift": np.full(T, 0.3, np.float32),
        "table_clearance": np.where(t >= tg - 10, 0.055, 0.0).astype(np.float32),
        "over_table": np.ones(T, np.float32),
        "drops": np.zeros(T, np.float32),
        "grip_cmd": np.full(T, -1.0, np.float32),  # closed
        "qd_arm": np.full((T, 5), 0.1, np.float32),
        "sat_vel": np.zeros((T, 5), np.float32), "sat_pos": np.zeros((T, 5), np.float32),
        "sat_act": np.zeros((T, 5), np.float32),
    }


def cat(tr):
    return A.classify(tr, P)


# ------------------------------------------------------------------------------------------ categories
def test_no_grasp_has_no_category():
    tr = trace()
    tr["secure_grasp"][:] = 0
    assert cat(tr)["category"] is None
    assert A.derive(tr, P)["t_g"] is None


def test_dropped_by_drop_counter():
    tr = trace()
    tr["drops"][250:] = 1
    c = cat(tr)
    assert c["category"] == "dropped" and c["event_step"] == 250


def test_dropped_by_bilateral_loss_and_fall():
    tr = trace()
    tr["bilateral"][300:] = 0
    tr["obj_in_palm"][300:310, 2] = 0.05 + np.linspace(0.0, 0.05, 10)  # falls 5 cm in the palm frame
    tr["obj_in_palm"][310:, 2] = 0.10
    c = cat(tr)
    assert c["category"] == "dropped"
    assert 300 < c["event_step"] < 310


def test_bilateral_loss_without_fall_is_not_a_drop():
    tr = trace(T=400)
    tr["bilateral"][300:] = 0
    tr["obj_in_palm"][300:, 2] = 0.06  # 1 cm only
    c = cat(tr)
    assert c["events"]["dropped"] is None
    assert c["category"] == A.UNCLASSIFIED  # ended early, not held: no pre-registered event


def test_table_collision():
    tr = trace()
    tr["table_clearance"][200:220] = 0.004
    c = cat(tr)
    assert c["category"] == "table collision" and c["event_step"] == 200


def test_table_contact_off_footprint_or_near_target_does_not_count():
    tr = trace()
    tr["table_clearance"][200:220] = 0.004
    tr["over_table"][200:220] = 0
    assert cat(tr)["events"]["table collision"] is None
    tr = trace()
    tr["table_clearance"][200:220] = 0.004
    tr["dxy"][200:220] = 0.02  # within place_xy_tolerance
    assert cat(tr)["events"]["table collision"] is None


def test_robot_collision_not_measurable_without_field():
    tr = trace()
    assert cat(tr)["events"]["robot collision"] is None
    tr["obj_robot_contact"] = np.zeros(len(tr["dxy"]), np.float32)
    tr["obj_robot_contact"][150] = 1
    c = cat(tr)
    assert c["category"] == "robot collision" and c["event_step"] == 150


def test_slip_but_held():
    tr = trace()
    tr["obj_in_palm"][180:, 1] = 0.02  # 2 cm lateral slip, still bilateral
    c = cat(tr)
    assert c["category"] == "slip-but-held" and c["event_step"] == 180


def test_slip_under_threshold_is_not_slip():
    tr = trace()
    tr["obj_in_palm"][180:, 1] = 0.014
    assert cat(tr)["events"]["slip-but-held"] is None


def test_saturated_needs_one_second_far_from_target():
    tr = trace()
    tr["sat_pos"][150:150 + 60, 0] = 1  # exactly 1 s at 60 Hz
    c = cat(tr)
    assert c["category"] == "unreachable / saturated" and c["event_step"] == 150 + 59
    assert c["saturated_joint"] == 0
    tr = trace()
    tr["sat_pos"][150:150 + 59, 0] = 1  # 1 step short
    assert cat(tr)["events"]["unreachable / saturated"] is None
    tr = trace()
    tr["sat_vel"][150:250, 2] = 1
    tr["dxy"][150:250] = 0.04  # not > 0.05
    assert cat(tr)["events"]["unreachable / saturated"] is None


def test_action_clip_alone_is_not_the_saturated_category():
    tr = trace()
    tr["sat_act"][TG:, :] = 1
    assert cat(tr)["events"]["unreachable / saturated"] is None


def test_stall_and_oscillation():
    tr = trace(T=800)
    tr["dxy"][TG:] = 0.20  # no progress at all
    c = cat(tr)
    assert c["category"] == "oscillation / stall" and c["sub_label"] == "stall"
    assert c["event_step"] == TG + 1 + 180
    tr = trace(T=800)
    tr["dxy"][TG:] = 0.20
    tr["qd_arm"][TG:, 1] = np.where((np.arange(800 - TG) // 20) % 2 == 0, 0.3, -0.3)
    c = cat(tr)
    assert c["category"] == "oscillation / stall" and c["sub_label"] == "oscillation"


def test_steady_progress_is_not_a_stall():
    tr = trace(T=800, rate=0.004)  # 1.2 cm per 3 s
    assert cat(tr)["events"]["oscillation / stall"] is None


def test_timeout_residual():
    tr = trace(T=1440, dxy0=0.6)
    c = cat(tr)
    assert c["category"] == "timeout" and c["event_step"] == 1439
    tr["bilateral"][-1] = 0
    assert cat(tr)["category"] == A.UNCLASSIFIED


# ------------------------------------------------------------------------------------------ precedence
def test_earliest_event_wins():
    tr = trace()
    tr["obj_in_palm"][180:, 1] = 0.02      # slip at 180
    tr["drops"][250:] = 1                   # drop at 250
    c = cat(tr)
    assert c["category"] == "slip-but-held"
    assert c["events"]["dropped"] == 250 and c["events"]["slip-but-held"] == 180


def test_tie_goes_to_lower_category_number():
    tr = trace()
    tr["drops"][200:] = 1
    tr["table_clearance"][200:] = 0.0
    c = cat(tr)
    assert c["events"]["dropped"] == 200 and c["events"]["table collision"] == 200
    assert c["category"] == "dropped"


def test_drop_inside_a_stall_window_beats_the_stall():
    tr = trace(T=800)
    tr["dxy"][TG:] = 0.20
    tr["drops"][TG + 120:] = 1   # 2 s after t_g, before the 3 s window completes
    c = cat(tr)
    assert c["category"] == "dropped"
    assert c["events"]["oscillation / stall"] is not None


def test_events_before_tg_are_ignored():
    tr = trace()
    tr["drops"][50:] = 1  # increments before t_g only
    tr["table_clearance"][40:60] = 0.0
    c = cat(tr)
    assert c["events"]["dropped"] is None and c["events"]["table collision"] is None


def _release(tr, t0, open_grip):
    tr["bilateral"][t0:] = 0
    tr["obj_in_palm"][t0 + 5:, 2] = 0.10  # 5 cm from the last held position
    if open_grip:
        tr["grip_cmd"][t0 - 2:] = 1.0


def test_open_gripper_loss_is_released_outside_success():
    tr = trace()
    _release(tr, 300, open_grip=True)
    c = cat(tr)
    assert c["category"] == "released outside success" and c["event_step"] == 300
    assert c["events"]["dropped"] is None  # clause 2 does not apply while the command is open


def test_closed_gripper_loss_and_fall_is_still_dropped():
    tr = trace()
    _release(tr, 300, open_grip=False)
    c = cat(tr)
    assert c["category"] == "dropped" and c["drop_clause"].startswith("bilateral lost")
    assert c["gripper_open_cmd_at_event"] is False
    assert c["events"]["released outside success"] is None


def test_drops_counter_beats_release_on_the_same_step():
    tr = trace()
    _release(tr, 300, open_grip=True)
    tr["drops"][300:] = 1
    c = cat(tr)
    assert c["category"] == "dropped" and c["drop_clause"] == "drops counter"
    assert c["gripper_open_cmd_at_event"] is True  # reported at the drops-counter event


def test_release_beats_clause_two_and_later_events():
    tr = trace()
    # closed-gripper loss + fall at 300 would be clause 2 ...
    tr["bilateral"][300:] = 0
    tr["obj_in_palm"][300:, 2] = 0.10
    # ... but the gripper opened on the same step: released outside success (rank 1) wins over clause 2 (rank 2)
    tr["grip_cmd"][300:] = 1.0
    c = cat(tr)
    assert c["category"] == "released outside success"
    # an earlier slip still wins over a later release
    tr = trace()
    tr["obj_in_palm"][200:, 1] = 0.02
    _release(tr, 300, open_grip=True)
    assert cat(tr)["category"] == "slip-but-held"


# ------------------------------------------------------------------------------------------ derived
def test_derived_quantities():
    tr = trace()
    tr["obj_in_palm"][:, 1] = 0.007
    tr["obj_in_palm"][:, 0] = -0.002
    tr["force_l"][TG], tr["force_r"][TG] = 30.0, 10.0
    tr["span"][TG] = 0.087
    tr["arm_lift"][:] = np.linspace(0.1, 0.6, len(tr["dxy"]))
    d = A.derive(tr, P)
    assert d["t_g"] == TG
    assert d["lateral_offset_m"] == pytest.approx(0.007)
    assert d["abs_lateral_offset_m"] == pytest.approx(0.007)
    assert d["depth_offset_x_m"] == pytest.approx(-0.002)
    assert d["force_asymmetry"] == pytest.approx(0.5)
    assert d["span_m"] == pytest.approx(0.087)
    # dxy falls 0.02 m/s -> 2 cm below its t_g value after 1 s = 60 steps
    assert d["lateral_start_step"] == pytest.approx(TG + 60, abs=1)
    assert d["obj_h_at_lateral_start_m"] == pytest.approx(0.08)
    assert d["arm_lift_at_lateral_start_m"] == pytest.approx(tr["arm_lift"][d["lateral_start_step"]])
    # reaches 0.03 at (0.30 - 0.03)/0.02 = 13.5 s > trace length -> NaN
    assert np.isnan(d["grasp_to_target_s"])
    assert d["max_slip_m"] == pytest.approx(0.0)
    assert d["post_sat_frac"] == [0.0] * 5
    assert d["min_table_clearance_transport_m"] == pytest.approx(0.055)


def test_max_slip_only_while_bilateral_holds_and_sat_fraction():
    tr = trace()
    tr["obj_in_palm"][150:200, 1] = 0.01
    tr["bilateral"][300:] = 0
    tr["obj_in_palm"][300:, 2] = 0.5
    tr["sat_act"][TG + 1:TG + 1 + 100, 3] = 1
    d = A.derive(tr, P)
    assert d["max_slip_m"] == pytest.approx(0.01)
    n_post = len(tr["dxy"]) - TG - 1
    assert d["post_sat_frac"][3] == 0.0  # A1.1: action clip is not physical saturation
    assert d["post_sat_frac_act"][3] == pytest.approx(100 / n_post)
    assert d["post_sat_frac_pos"][3] == 0.0


def test_grasp_to_target_time():
    tr = trace(dxy0=0.05, rate=0.02)  # reaches 0.03 after 1 s
    d = A.derive(tr, P)
    assert d["grasp_to_target_s"] == pytest.approx(1.0, abs=2 * DT)


# ------------------------------------------------------------------------------------------ statistics
def test_roc_auc():
    assert A.roc_auc([2, 3, 4], [0, 1]) == 1.0
    assert A.roc_auc([0, 1], [2, 3]) == 0.0
    assert A.roc_auc([1, 1], [1, 1]) == 0.5
    assert np.isnan(A.roc_auc([], [1]))


def _d(lat=0.0, asym=0.0, h=0.08, lift=0.3, sat=None):
    return {"abs_lateral_offset_m": lat, "force_asymmetry": asym, "obj_h_at_lateral_start_m": h,
            "arm_lift_at_lateral_start_m": lift, "post_sat_frac": sat or [0.0] * 5,
            "post_sat_frac_vel": [0.0] * 5, "post_sat_frac_pos": [0.0] * 5, "post_sat_frac_act": sat or [0.0] * 5}


def test_h1_rule():
    F = [_d(lat=0.02 + 0.001 * i) for i in range(10)]
    S = [_d(lat=0.001 * i) for i in range(10)]
    R = [_d(lat=0.002 + 0.001 * i) for i in range(10)]
    h = A.test_h1(F, S, R)
    assert h["supported"] and h["measures"]["abs_lateral_offset_m"]["supported"]
    assert not h["measures"]["force_asymmetry"]["supported"]  # all equal: AUC 0.5
    # separates F from S but F median inside the R IQR -> not supported
    R2 = [_d(lat=0.0 + 0.005 * i) for i in range(10)]
    assert not A.test_h1(F, S, R2)["supported"]
    assert A.test_h1(F, [], R)["status"] == "NOT MEASURABLE"


def test_h2_rule():
    F = [_d(h=0.03)] * 6 + [_d(h=0.07)] * 4
    R = [_d(h=0.06)] * 5
    h = A.test_h2(F, [], R)
    assert h["supported"] and h["share_F_low_at_lateral_start"] == pytest.approx(0.6)
    assert not A.test_h2(F, [], [_d(h=0.04)] * 5)["supported"]       # R median < 0.05
    F2 = [_d(h=0.03)] * 4 + [_d(h=float("nan"))] * 6                 # no lateral start counts as not low
    assert not A.test_h2(F2, [], R)["supported"]


def test_h3_rule():
    J = list("abcde")
    F = [_d(sat=[0.0, 0.2, 0, 0, 0])] * 4
    S = [_d(sat=[0.0, 0.1, 0, 0, 0])] * 4
    R = [_d(sat=[0.0, 0.1, 0, 0, 0])] * 4
    h = A.test_h3(F, S, R, {}, J)
    v = h["per_joint_post_grasp_physical_saturation"]["b"]
    assert h["supported"] and v["F_ge_2x_R"] and v["F_ge_1.5x_S"]
    h = A.test_h3([_d()] * 4, [_d()] * 4, [_d()] * 4, {}, J)
    assert not h["supported"]  # 0 >= 2 x 0 is not support
    h = A.test_h3([_d()] * 10, [_d()] * 2, [_d()] * 4, {"unreachable / saturated": 4}, J)
    assert h["supported"] and h["saturated_category_share"] == pytest.approx(0.4)


def test_h3_action_clip_only_is_not_supported():
    """A1.1: a policy at the action clip on every step, with no physical saturation, does not support H3."""
    J = list("abcde")

    def clip_only():
        d = _d()
        d["post_sat_frac_act"] = [0.9] * 5
        return d
    h = A.test_h3([clip_only()] * 6, [clip_only()] * 2, [_d()] * 4, {}, J)
    assert not h["supported"]
    assert h["action_clip_fraction_descriptive_not_a_test"]["F"] == pytest.approx([0.9] * 5)


def test_h3_needs_failures_to_saturate_more_than_successes():
    """A1.1: F >= 2 x R but S saturates as much as F -> not supported."""
    J = list("abcde")
    F = [_d(sat=[0.0, 0.3, 0, 0, 0])] * 6
    S = [_d(sat=[0.0, 0.3, 0, 0, 0])] * 3
    R = [_d(sat=[0.0, 0.05, 0, 0, 0])] * 4
    h = A.test_h3(F, S, R, {}, J)
    v = h["per_joint_post_grasp_physical_saturation"]["b"]
    assert v["F_ge_2x_R"] and not v["F_ge_1.5x_S"] and not h["supported"]
    assert not A.test_h3(F, [], R, {}, J)["ratio_clause_measurable"]


def test_h3_physical_saturation_counted_in_derive():
    tr = trace()
    tr["sat_pos"][TG + 1:TG + 1 + 50, 1] = 1
    tr["sat_vel"][TG + 1 + 25:TG + 1 + 75, 1] = 1
    d = A.derive(tr, P)
    assert d["post_sat_frac"][1] == pytest.approx(75 / (len(tr["dxy"]) - TG - 1))


def test_decision_table():
    no = {"supported": False, "share_explained": 0.0}
    yes = lambda s: {"supported": True, "share_explained": s}  # noqa: E731
    d = A.decide(yes(0.3), yes(0.6), no, {}, 10)
    assert "H2" in d["finding"] and d["also_supported"] == ["H1"]
    d = A.decide(no, no, no, {"slip-but-held": 4, "dropped": 3}, 10)
    assert "slip-but-held" in d["proposal"]
    d = A.decide(no, no, no, {"slip-but-held": 3, "dropped": 3}, 10)
    assert d["proposal"].startswith("mixed")
    d = A.decide(no, no, no, {A.UNCLASSIFIED: 9}, 10)
    assert d["proposal"].startswith("mixed")


def test_consistency_gate():
    meta = {"task": "HSR-PickPlace-Physical-Play-v1", "episodes_collected": 100, "num_envs": 16, "seed": 1000,
            "summary": {"success_rate": 0.17, "stages": {"reached": 0.95, "secure_grasp": 0.63,
                                                         "transported": 0.25, "released_in_target": 0.20}}}
    assert A.consistency_gate(meta)["pass"]
    meta["summary"]["stages"]["transported"] = 0.31
    assert not A.consistency_gate(meta)["pass"]
    meta["summary"]["stages"]["transported"] = 0.27
    meta["seed"] = 101
    g = A.consistency_gate(meta)
    assert not g["pass"] and not g["pre_registered_protocol"]


def test_module_does_not_import_isaac():
    src = open(_PATH).read()
    assert "isaaclab" not in src.replace("isaaclab.sh", "")
    assert "import torch" not in src
