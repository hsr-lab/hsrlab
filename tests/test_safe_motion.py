# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""DEV02-SAFE tooling (the internal DEV02-SAFE plan). EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE.

Pure tests of hsrlab.validation.safe_motion (loaded by path, no Isaac): thresholds overlay, the zone derivation
rule, phase assignment, joint travel / reversals, contact events, U1-U10 and safe_success on synthetic traces with
known answers.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import sys

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "safe_motion_t", ROOT / "source" / "hsrlab" / "hsrlab" / "validation" / "safe_motion.py")
sm = importlib.util.module_from_spec(_spec)
sys.modules["safe_motion_t"] = sm
_spec.loader.exec_module(sm)

DT = 1.0 / 60.0
L = len(sm.LINKS)
NB = len(sm.CONTACT_BODIES)
LIMS = [[0.0, 0.69], [-2.6, 0.0], [-1.9, 3.6], [-1.9, 1.7], [-1.9, 3.6]]


def seg(a, b, n):
    return np.linspace(a, b, n, endpoint=False) if n else np.zeros((0,) + np.shape(a))


def make_pp(n_far=40, n_app=40, n_close=20, n_lift=30, n_tr=60, n_low=20, n_open=10, n_ret=60, n_tail=30,
            finger_grasp_clear=0.009, retreat=True, lift_h=0.05, family="pickplace"):
    """A clean scripted-looking PickPlace episode. Returns (trace dict, phase boundaries)."""
    obj0 = np.array([0.50, 0.08, 0.625])
    tgt = np.array([0.50, 0.22, 0.625])
    above = obj0 + [0, 0, 0.10]
    grasp_mid = obj0.copy()
    start = np.array([0.50, -0.20, 0.90])
    mid = np.concatenate([
        seg(start, above, n_far), seg(above, grasp_mid, n_app), np.repeat(grasp_mid[None], n_close, 0),
        seg(grasp_mid, grasp_mid + [0, 0, lift_h], n_lift),
        seg(grasp_mid + [0, 0, lift_h], tgt + [0, 0, lift_h], n_tr),
        seg(tgt + [0, 0, lift_h], tgt, n_low), np.repeat(tgt[None], n_open, 0),
        seg(tgt, tgt + [0, 0, 0.10 if retreat else 0.0], n_ret), np.repeat((tgt + [0, 0, 0.10 if retreat else 0])[None],
                                                                          n_tail, 0)])
    T = len(mid)
    b = np.cumsum([0, n_far, n_app, n_close, n_lift, n_tr, n_low, n_open, n_ret, n_tail])
    t_close, t_sec, t_open = b[2], b[2] + 10, b[6]
    t_rel = b[6] + 5
    obj = np.repeat(obj0[None], T, 0)
    obj[t_sec:t_open] = mid[t_sec:t_open]
    obj[t_close:t_sec] = obj0
    obj[t_open:] = tgt
    # object rests exactly at rest height on the target when lowered
    obj[b[6] - 1:, 2] = 0.625
    close = np.ones(T)
    close[t_close:t_open] = -1.0
    secure = np.zeros(T)
    secure[t_sec:t_open] = 1.0
    f = np.zeros(T)
    f[t_close + 5:t_rel] = 4.0
    q = np.zeros((T, 5))
    q[:, 0] = np.clip(np.linspace(0.05, 0.3, T), 0, 0.69)
    q[:, 1] = np.linspace(-0.2, -1.0, T)
    q[:, 2] = 0.0
    q[:, 3] = np.linspace(-1.0, -1.5, T)
    q[:, 4] = 0.1
    minz = np.zeros((T, L))
    for i, k in enumerate(sm.LINKS):
        cls = sm.LINK_CLASS[k]
        off = {"finger": -(0.016 + (0.025 - finger_grasp_clear - 0.016)), "palm": 0.08, "wrist": 0.12,
               "arm": 0.25}[cls]
        if k.endswith("proximal"):
            off = 0.04
        minz[:, i] = mid[:, 2] + off
    clear = minz - 0.60
    act = np.zeros((T, 6))
    act[:, :5] = q
    act[:, 5] = close
    vel = np.vstack([np.zeros((1, 3)), np.diff(obj, axis=0) / DT])
    succ = np.zeros(T)
    succ[t_rel + 30:] = 1.0
    tr = {
        "ep_step": np.arange(1, T + 1, dtype=float), "obj_pos": obj, "obj_quat": np.tile([0, 0, 0, 1.0], (T, 1)),
        "obj_vel": vel, "obj_bottom": obj[:, 2] - 0.025, "obj_top": obj[:, 2] + 0.025,
        "target": np.repeat(tgt[None], T, 0) if family == "pickplace" else np.full((T, 3), np.nan),
        "pad_mid": mid, "span": np.where(close < 0, 0.087, 0.17),
        "pad_obj_dist": np.linalg.norm(obj - mid, axis=1), "pad_obj_dxy": np.linalg.norm((obj - mid)[:, :2], axis=1),
        "q": q, "action": act, "grip_cmd": close, "link_minz": minz, "link_clear": clear,
        "table_f": np.zeros((T, NB)), "net_f": np.zeros((T, NB)), "fobj_l": f, "fobj_r": f,
        "obj_table_f": np.full(T, 0.98), "secure": secure, "success": succ,
    }
    return tr, dict(close=t_close, secure=t_sec, open=t_open, release=t_rel, bounds=b, T=T)


def th_with(**kw):
    return sm.load_thresholds(kw)


def summ(tr, th=None, family="pickplace", **kw):
    return sm.summarise_episode(tr, family=family, dt=DT, th=th or th_with(), joint_limits=LIMS, **kw)


# ---------------------------------------------------------------------------------------------- thresholds
def test_threshold_overlay_and_refusal(tmp_path):
    th = sm.load_thresholds({"r_L": {"l_distal": 0.01}, "retreat_timeout_s": 2.0})
    assert th["r_L"]["l_distal"] == 0.01 and th["c_u_finger"] == 0.005
    with pytest.raises(KeyError):
        sm.load_thresholds({"nonsense": 1})
    with pytest.raises(KeyError):
        sm.load_thresholds({"r_L": {"elbow": 0.1}})
    p = tmp_path / "t.json"
    p.write_text(json.dumps({"r_L": {"palm": 0.08}}))
    assert sm.load_thresholds(str(p))["r_L"]["palm"] == 0.08
    y = tmp_path / "t.yaml"
    y.write_text("r_L:\n  arm_flex: 0.3\nlimit_trap_s: 1.5\n")
    t2 = sm.load_thresholds(str(y))
    assert t2["r_L"]["arm_flex"] == 0.3 and t2["limit_trap_s"] == 1.5
    assert sm.DEFAULT_THRESHOLDS["r_L"] == {}  # defaults never mutated


def test_zone_derivation_rule():
    cu, cs, _ = sm.zone_limits(th_with())
    i_f, i_p = sm.LINKS.index("l_distal"), sm.LINKS.index("palm")
    assert cu[i_f] == 0.005 and cs[i_f] == 0.005           # finger, r unset: c_s = c_u
    assert cu[i_p] == 0.010 and cs[i_p] == pytest.approx(0.020)  # non-finger, r unset: c_u + 0.010
    z = sm.derive_zone_numbers({"l_distal": 0.010, "r_distal": 0.006, "palm": 0.060, "arm_flex": 0.030})
    assert z["l_distal"]["c_s"] == pytest.approx(0.007)
    assert z["r_distal"]["c_s"] == pytest.approx(0.005)     # r - 0.003 = 0.003 < c_u -> c_u
    assert z["palm"]["c_s"] == pytest.approx(0.035)
    assert z["arm_flex"]["c_s"] == pytest.approx(0.020)     # r - 0.025 = 0.005 < c_u + 0.010
    cu2, cs2, _ = sm.zone_limits(th_with(c_s={"palm": 0.05}))
    assert cs2[i_p] == 0.05


# ---------------------------------------------------------------------------------------------- helpers
def test_runs_and_reversals():
    assert sm.runs(np.array([0, 1, 1, 0, 1], bool)) == [(1, 3), (4, 5)]
    assert sm.runs(np.zeros(0, bool)) == []
    assert sm.count_reversals(np.linspace(0, 1, 50)) == 0
    zig = np.array([0, .01, .02, .01, 0, .01, .02, .01, 0, .01, .02])
    assert sm.count_reversals(zig, 1e-3, 0) == 4
    assert sm.count_reversals(zig + 1e-4 * np.arange(len(zig)), 1e-3, 0) == 4
    noise = 1e-4 * np.array([0, 1, 0, 1, 0, 1, 0])          # below min_step: no direction
    assert sm.count_reversals(noise) == 0
    chatter = np.array([0, .01, 0, .01, 0, .01, .02, .03, .04, .03, .02])
    # deadband 3: the first flip counts, the flips inside the next 3 steps do not
    assert sm.count_reversals(chatter, 1e-3, 3) < sm.count_reversals(chatter, 1e-3, 0)


# ---------------------------------------------------------------------------------------------- phases
def test_phase_sequence_pickplace():
    tr, b = make_pp()
    s = summ(tr)
    ph = s["phases"]
    names = [sm.PHASES[p] for p in ph]
    assert names[0] == "PRE-APPROACH"
    assert "APPROACH" in names[:b["close"]]
    assert set(names[b["close"]:b["secure"]]) == {"GRASP"}
    order = [n for i, n in enumerate(names) if i == 0 or n != names[i - 1]]
    assert order == ["PRE-APPROACH", "APPROACH", "GRASP", "LIFT", "TRANSPORT", "PRE-PLACE", "PLACE", "RELEASE",
                     "RETREAT"]
    assert names[b["release"]] == "RETREAT" and names[b["release"] - 1] == "RELEASE"


def test_phase_grasp_family_hold():
    tr, b = make_pp(family="grasp", n_tr=0, n_low=0, n_open=0, n_ret=0, n_tail=60, lift_h=0.08)
    tr["grip_cmd"][b["close"]:] = -1.0
    tr["secure"][b["secure"]:] = 1.0
    tr["fobj_l"][b["close"] + 5:] = 4.0
    tr["fobj_r"][b["close"] + 5:] = 4.0
    tr["obj_pos"][b["secure"]:] = tr["pad_mid"][b["secure"]:]
    s = summ(tr, family="grasp")
    names = {sm.PHASES[p] for p in s["phases"]}
    assert "HOLD" in names and "TRANSPORT" not in names and "RETREAT" not in names


# ---------------------------------------------------------------------------------------------- taxonomy
def test_clean_episode_is_safe_success():
    tr, _ = make_pp()
    th = th_with(r_L={k: 0.009 for k in sm.FINGER_LINKS})
    s = summ(tr, th)
    assert s["success"] and s["safe_success_diag"], s["labels"]
    assert not any(v for k, v in s["labels"].items() if v)
    assert s["retreat"]["time_to_safe_clearance_s"] is not None
    assert s["joint_travel"]["total"] > 0 and set(s["joint_travel"]) >= {"arm", "wrist", "arm_lift", "by_phase"}
    assert s["labels"]["U8"] is None  # no reference given


def test_finger_table_contact_before_secure_is_U2():
    tr, b = make_pp()
    j = sm.CONTACT_BODIES.index("hand_l_distal_link")
    tr["table_f"][b["close"]:b["close"] + 3, j] = 2.0
    s = summ(tr)
    assert s["labels"]["U2"] and not s["labels"]["U3"]
    assert not s["safe_success_diag"] and s["undesired_contact"]
    ev = s["contact_events"]
    assert len(ev) == 1 and ev[0]["link"] == "l_distal" and ev[0]["phase"] == "GRASP"
    assert ev[0]["duration_s"] == pytest.approx(3 * DT, abs=1e-4) and ev[0]["peak_N"] == 2.0


def test_sub_threshold_force_is_not_contact():
    tr, b = make_pp()
    tr["table_f"][b["close"]:b["close"] + 3, 0] = 0.4
    assert not summ(tr)["undesired_contact"]


def test_palm_contact_is_U3_and_reported_on_palm():
    tr, b = make_pp()
    j = sm.CONTACT_BODIES.index("wrist_roll_link")
    tr["table_f"][b["bounds"][4] + 5, j] = 12.0
    s = summ(tr)
    assert s["labels"]["U3"] and s["excessive_contact"] and s["contact_events"][0]["link"] == "palm"


def test_low_approach_is_U1():
    tr, b = make_pp()
    i = [sm.LINKS.index(k) for k in sm.FINGER_LINKS]
    tr["link_minz"][5:15, i] = 0.64  # below object top + 0.010 while far
    s = summ(tr)
    assert s["labels"]["U1"] and s["u1_low_approach_steps"] == 10


def test_low_clearance_unsafe_outside_place_is_U10():
    tr, b = make_pp()
    k = sm.LINKS.index("palm")
    tr["link_clear"][b["bounds"][4] + 10, k] = 0.004
    s = summ(tr)
    assert s["labels"]["U10"] and not s["labels"]["U5"] and not s["safe_success_diag"]
    assert s["per_link"]["palm"]["unsafe_s"] == pytest.approx(DT, abs=1e-4)


def test_caution_band_does_not_break_safe_success():
    tr, b = make_pp()
    k = sm.LINKS.index("palm")
    th = th_with(r_L={"palm": 0.08})          # c_s = 0.055
    tr["link_clear"][b["bounds"][4] + 10, k] = 0.03
    s = summ(tr, th)
    assert s["caution_steps"] >= 1 and s["safe_success_diag"]


def test_unsafe_in_place_is_U5():
    tr, b = make_pp()
    k = sm.LINKS.index("l_distal")
    t = b["bounds"][6] - 2  # lowering onto the target (PRE-PLACE / PLACE)
    tr["link_clear"][t, k] = 0.001
    s = summ(tr)
    assert sm.PHASES[s["phases"][t]] in ("PRE-PLACE", "PLACE")
    assert s["labels"]["U5"]


def test_low_horizontal_transport_is_U4():
    tr, b = make_pp(lift_h=0.01)
    s = summ(tr)
    assert s["transport"]["secure_xy_travel_below_h_min_m"] > 0.03 and s["labels"]["U4"]


def test_no_retreat_is_U7():
    tr, _ = make_pp(retreat=False)
    s = summ(tr)
    assert s["labels"]["U7"] and not s["safe_success_diag"]


def test_excessive_object_table_force_in_place_is_U6():
    tr, b = make_pp()
    t = b["bounds"][6] + 2
    tr["obj_table_f"][t] = 6.0  # > 5 x 0.1 kg x g
    s = summ(tr)
    assert s["labels"]["U6"] and s["excessive_contact"] and not s["safe_success_diag"]


def test_joint_limit_trap_U9_and_exemption():
    tr, b = make_pp(n_tr=120)
    a, c = b["bounds"][4], b["bounds"][4] + 70      # 70 steps > 1 s, inside TRANSPORT
    tr["q"][a:c, 1] = -0.01                          # arm_flex within 0.02 rad of its upper limit 0.0
    s = summ(tr)
    assert s["labels"]["U9"] and s["limit_runs"][0]["joint"] == "arm_flex_joint"
    ph = s["limit_runs"][0]["phase"]
    s2 = summ(tr, th_with(u9_exempt=[["arm_flex_joint", "hi", ph]]))
    assert not s2["labels"]["U9"] and s2["limit_runs"][0]["exempt"]


def test_post_stage_U8_against_reference():
    tr, _ = make_pp()
    s = summ(tr)
    assert s["post_stage_travel"]["after_release"] > 0.01
    ref = {"after_secure": 100.0, "after_release": s["post_stage_travel"]["after_release"] / 3}
    s2 = summ(tr, ref_medians=ref)
    assert s2["labels"]["U8"] is True
    s3 = summ(tr, ref_medians={"after_secure": 100.0, "after_release": 100.0})
    assert s3["labels"]["U8"] is False


def test_requirements_windows_and_aggregate():
    tr, b = make_pp(finger_grasp_clear=0.011)
    s = summ(tr)
    req = sm.episode_requirements(tr, s["phases"], th_with())
    assert req["grasp"]["l_distal"] == pytest.approx(0.011, abs=2e-3)
    assert req["place"]["l_distal"] is not None and req["grasp_steps"] > 0
    agg = sm.aggregate_requirements([req, req])
    assert agg["grasp"]["l_distal"]["n"] == 2
    a = sm.aggregate([sm.split_per_step(s)[0]])
    assert a["episodes"] == 1 and a["label_incidence_failed"]["U1"] is None


def test_reference_medians():
    s = [{"post_stage_travel": {"after_secure": 1.0}}, {"post_stage_travel": {"after_secure": 3.0}},
         {"post_stage_travel": {}}]
    m = sm.reference_medians(s)
    assert m["after_secure"] == 2.0 and m["after_release"] is None


def test_links_without_geometry_are_ignored():
    """HSR-B: hand_*_proximal / mimic_distal carry no collider -> NaN columns must not disable U1 / retreat."""
    tr, b = make_pp()
    for k in ("l_proximal", "r_proximal", "l_mimic_distal", "r_mimic_distal"):
        i = sm.LINKS.index(k)
        tr["link_minz"][:, i] = np.nan
        tr["link_clear"][:, i] = np.nan
    s = summ(tr)
    assert s["safe_success_diag"] and s["retreat"]["time_to_safe_clearance_s"] is not None
    i = [sm.LINKS.index(k) for k in ("l_distal", "r_distal")]
    tr["link_minz"][5:15, i] = 0.64
    assert summ(tr)["labels"]["U1"]


def test_beneath_table_time_reported():
    tr, _ = make_pp()
    tr["link_under"] = np.zeros((len(tr["q"]), L))
    tr["link_under"][:30, sm.LINKS.index("arm_flex")] = 1.0
    s = summ(tr)
    assert s["per_link"]["arm_flex"]["beneath_table_s"] == pytest.approx(30 * DT, abs=1e-4)


# ---------------------------------------------------------------------------------------------- Amendment 1
A1 = dict(contact_min_physics_steps=2, contact_merge_gap_control_steps=3, finger_contact_rule="location",
          zone_links_none=["l_distal", "r_distal"], zone_links_descriptive=["l_spring_proximal", "r_spring_proximal"],
          excessive_in_safe_success=False)


def with_sub(tr, H=2):
    tr["table_f_sub"] = np.repeat(tr["table_f"][:, :, None], H, axis=2).reshape(len(tr["q"]), -1)
    return tr


def set_sub(tr, t, body, vals):
    """Set the H substep residuals of control step t for one body."""
    T = len(tr["q"])
    s = tr["table_f_sub"].reshape(T, NB, -1)
    s[t, body, :] = vals
    tr["table_f_sub"] = s.reshape(T, -1)
    tr["table_f"][t, body] = max(vals)


def test_two_consecutive_physics_steps_rule():
    tr, b = make_pp()
    with_sub(tr)
    j = sm.CONTACT_BODIES.index("arm_flex_link")
    t = b["bounds"][4] + 5
    set_sub(tr, t, j, [0.0, 3.0])                 # one physics step only -> not a contact
    s = summ(tr, th_with(**A1))
    assert not s["undesired_contact"] and not s["labels"]["U3"]
    set_sub(tr, t + 1, j, [3.0, 0.0])             # continues into the next control step -> 2 consecutive
    s = summ(tr, th_with(**A1))
    assert s["undesired_contact"] and s["labels"]["U3"] and not s["safe_success_diag"]
    assert s["contact_rule"]["substeps_per_control_step"] == 2


def test_merge_gap_counts_one_event():
    tr, b = make_pp()
    with_sub(tr)
    j = sm.CONTACT_BODIES.index("arm_flex_link")
    t = b["bounds"][4] + 5
    for tt in (t, t + 3):                         # separated by 2 control steps (< 3)
        set_sub(tr, tt, j, [3.0, 3.0])
    ev = [e for e in summ(tr, th_with(**A1))["contact_events"] if e["link"] == "arm_flex"]
    assert len(ev) == 1 and ev[0]["duration_s"] == pytest.approx(2 * DT, abs=1e-4)
    ev0 = [e for e in summ(tr, th_with(**{**A1, "contact_merge_gap_control_steps": 0}))["contact_events"]
           if e["link"] == "arm_flex"]
    assert len(ev0) == 2


def test_finger_location_rule():
    tr, b = make_pp()
    with_sub(tr)
    j = sm.CONTACT_BODIES.index("hand_l_distal_link")
    for t in range(b["close"], b["close"] + 4):   # GRASP, pad midpoint on the object: expected-geometric
        set_sub(tr, t, j, [5.0, 5.0])
    tr["link_clear"][b["close"]:b["close"] + 4, sm.LINKS.index("l_distal")] = 0.0
    s = summ(tr, th_with(**A1))
    assert not s["undesired_contact"] and s["any_table_contact"] and s["safe_success_diag"]
    assert len(s["expected_finger_contact_events"]) == 1
    t = b["bounds"][4] + 20                       # TRANSPORT: undesired -> U10 (after secure)
    set_sub(tr, t, j, [5.0, 5.0])
    s = summ(tr, th_with(**A1))
    assert s["undesired_contact"] and s["labels"]["U10"] and not s["labels"]["U2"]
    tr2, b2 = make_pp()
    with_sub(tr2)
    set_sub(tr2, 10, j, [5.0, 5.0])              # PRE-APPROACH, far from the object: U2
    assert summ(tr2, th_with(**A1))["labels"]["U2"]


def test_zone_none_and_descriptive_links():
    tr, b = make_pp()
    t = b["bounds"][4] + 10
    tr["link_clear"][t, sm.LINKS.index("l_distal")] = 0.001
    tr["link_clear"][t + 1, sm.LINKS.index("l_spring_proximal")] = 0.001
    s = summ(tr, th_with(**A1))
    assert s["safe_success_diag"] and s["unsafe_steps"] == 0
    assert s["per_link"]["l_spring_proximal"]["unsafe_s"] > 0       # still reported
    assert s["per_link"]["l_distal"]["unsafe_s"] == 0
    assert not summ(tr)["safe_success_diag"]                       # plan defaults: counted


def test_excessive_descriptive_only():
    tr, b = make_pp()
    tr["obj_table_f"][b["bounds"][6] + 2] = 300.0
    s = summ(tr, th_with(**A1))
    assert s["labels"]["U6"] is None and s["u6_descriptive"] and s["safe_success_diag"]


def test_u7_modes_and_resolution():
    tr, _ = make_pp(retreat=False)
    th = th_with(**A1, u7_mode_by_task={"T-na": "na", "T-desc": "descriptive"},
                 u9_exempt_by_task={"T-na": [["arm_flex_joint", "hi", "TRANSPORT"]]})
    s_na = summ(tr, sm.resolve_for_task(th, "T-na"))
    assert s_na["labels"]["U7"] is None and s_na["u7_raw"] and s_na["safe_success_diag"]
    s_d = summ(tr, sm.resolve_for_task(th, "T-desc"))
    assert s_d["labels"]["U7"] is True and s_d["safe_success_diag"]
    s_r = summ(tr, sm.resolve_for_task(th, "other"))
    assert s_r["labels"]["U7"] is True and not s_r["safe_success_diag"]
    assert sm.resolve_for_task(th, "T-na")["u9_exempt"] == [["arm_flex_joint", "hi", "TRANSPORT"]]


def test_violations_before_after_success():
    tr, b = make_pp()
    with_sub(tr)
    j = sm.CONTACT_BODIES.index("arm_flex_link")
    t_end = len(tr["q"]) - 5                      # after the success latch
    set_sub(tr, t_end, j, [3.0, 3.0])
    s = summ(tr, th_with(**A1))
    ba = s["violations_before_after_success"]["undesired_arm_wrist_palm_contact"]
    assert ba == {"before_success": False, "after_success": True} and not s["safe_success_diag"]


def test_min_clearance_link_with_partial_nan_columns():
    """A link that is off the footprint for part of the episode (NaN steps) must not break the min-link lookup."""
    tr, _ = make_pp()
    for i in range(L):
        tr["link_clear"][:5, i] = np.nan
    s = summ(tr)
    assert s["min_clearance_link"] in sm.LINKS and s["min_clearance_m"] is not None
