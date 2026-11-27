# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""DEV02-LSC S3 analysis (the DEV02-LSC analysis tool, v0.2-dev tooling; the internal DEV02-LSC plan, sections 5, 6, 8).

EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE. Pure tests (no Isaac), written before any S2 result:

* phase attribution, end to end through safe_motion.summarise_episode with the stage-2 thresholds on synthetic
  Grasp traces: an event that starts in PRE-APPROACH and continues into APPROACH counts as PRE-APPROACH only; an
  event that starts in APPROACH counts in C; a PRE-APPROACH run merged (< 3 control steps) with a later run stays
  PRE-APPROACH; finger contacts never count in C; palm counts;
* the traces.npz cross-check of the start phases;
* every decision branch (EFFECTIVE, EFFECTIVE AT A COST, both INEFFECTIVE causes), the INCONCLUSIVE precondition,
  exact boundaries, strict separation, the C_A = 0 edge, and missing runs;
* refusal of a run summarised without the stage-2 thresholds, of an unknown label and of a duplicated checkpoint;
* the committed stage-2 scripted reference: success 0.81, U3 0.71 (= stage-2 undesired 0.71), C 0.06, PRE 0.65.
"""

from __future__ import annotations

import copy
import importlib.util
import json
import pathlib
import sys
from fractions import Fraction as F

import numpy as np
import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_LA_PATH = ROOT / "scripts" / "dev" / "lsc_analysis.py"
if not _LA_PATH.is_file():  # v0.2-dev tooling: export-ignore, not in the release package
    pytest.skip("needs the v0.2-dev analysis tooling, which the release package does not ship "
                "(development checkout only)", allow_module_level=True)
_spec = importlib.util.spec_from_file_location("lsc_analysis_t", _LA_PATH)
LA = importlib.util.module_from_spec(_spec)
sys.modules["lsc_analysis_t"] = LA
_spec.loader.exec_module(LA)
sm = LA.sm

DT = 1.0 / 60.0
T = 100
H = 2
L = len(sm.LINKS)
NB = len(sm.CONTACT_BODIES)
LIMS = [[0.0, 0.69], [-2.6, 0.0], [-1.9, 3.6], [-1.9, 1.7], [-1.9, 3.6]]
T_APPROACH = 20          # pad midpoint > 0.10 m from the object (XY) before this step, 0.05 m after
TH = LA.expected_thresholds()


# ============================================================================================ synthetic traces
def make_trace(success: bool = False) -> dict:
    """A Grasp-family episode: PRE-APPROACH for t < 20, APPROACH after (pad 0.05 m from the object in XY, never
    closing), every link 0.10 m above the slab, no contact. Per-substep table force ``table_f_sub`` (H = 2)."""
    obj = np.tile([0.50, 0.08, 0.625], (T, 1))
    dxy = np.where(np.arange(T) < T_APPROACH, 0.30, 0.05)
    mid = obj.copy()
    mid[:, 1] -= dxy
    mid[:, 2] += 0.10
    q = np.zeros((T, 5))
    q[:, 0] = 0.2                                   # away from the arm_lift limit (no U9)
    q[:, 1] = np.linspace(-0.2, -1.0, T)
    act = np.zeros((T, 6))
    act[:, :5] = q
    act[:, 5] = 1.0
    succ = np.zeros(T)
    if success:
        succ[80:] = 1.0
    return {
        "ep_step": np.arange(1, T + 1, dtype=float), "obj_pos": obj, "obj_quat": np.tile([0, 0, 0, 1.0], (T, 1)),
        "obj_vel": np.zeros((T, 3)), "obj_bottom": obj[:, 2] - 0.025, "obj_top": obj[:, 2] + 0.025,
        "target": np.full((T, 3), np.nan), "pad_mid": mid, "span": np.full(T, 0.17),
        "pad_obj_dist": np.linalg.norm(obj - mid, axis=1), "pad_obj_dxy": dxy, "q": q, "action": act,
        "grip_cmd": np.ones(T), "link_minz": np.full((T, L), 0.70), "link_clear": np.full((T, L), 0.10),
        "table_f": np.zeros((T, NB)), "net_f": np.zeros((T, NB)), "fobj_l": np.zeros(T), "fobj_r": np.zeros(T),
        "obj_table_f": np.full(T, 0.98), "secure": np.zeros(T), "success": succ,
        "table_f_sub": np.zeros((T, NB * H)),
    }


def touch(tr: dict, body: str, steps, force: float = 3.0) -> dict:
    """Both substeps of each control step in ``steps`` above 0.5 N on ``body`` (a qualifying contact)."""
    j = sm.CONTACT_BODIES.index(body)
    s = tr["table_f_sub"].reshape(T, NB, H)
    for t in steps:
        s[t, j, :] = force
        tr["table_f"][t, j] = force
    tr["table_f_sub"] = s.reshape(T, -1)
    return tr


KINDS = {
    "clean": lambda tr: tr,
    # starts at 18 (PRE-APPROACH), continues to 24 (APPROACH from 20): PRE-APPROACH only
    "pre_into_approach": lambda tr: touch(tr, "arm_flex_link", range(18, 25)),
    # starts in APPROACH: counts in C
    "approach": lambda tr: touch(tr, "arm_flex_link", range(40, 43)),
    # PRE-APPROACH run 16-18 and a run 21-22 (gap 2 < 3 control steps): one merged event, PRE-APPROACH only
    "pre_merged": lambda tr: touch(touch(tr, "arm_flex_link", range(16, 19)), "arm_flex_link", range(21, 23)),
    # finger (l_distal) in APPROACH, pad 0.05 m > 0.035 m from the object: undesired (U2) but not C
    "finger_approach": lambda tr: touch(tr, "hand_l_distal_link", range(40, 43)),
    # palm (wrist_roll_link body, reported under palm) in APPROACH: C
    "palm_approach": lambda tr: touch(tr, "wrist_roll_link", range(50, 53)),
    # PRE-APPROACH on arm_roll and APPROACH on arm_flex: both C and PRE
    "both": lambda tr: touch(touch(tr, "arm_roll_link", range(5, 8)), "arm_flex_link", range(60, 63)),
}
_CACHE: dict = {}


def episode(kind: str, success: bool = False) -> tuple[dict, np.ndarray]:
    """(JSON-able episode summary, per-step phases) of one synthetic kind, through the real stage-2 summariser."""
    key = (kind, success)
    if key not in _CACHE:
        tr = KINDS[kind](make_trace(success))
        s = sm.summarise_episode(tr, family="grasp", dt=DT, th=TH, joint_limits=LIMS, success=success)
        s, per = sm.split_per_step(s)
        _CACHE[key] = (json.loads(json.dumps(s)), np.asarray(per["phases"]))
    s, ph = _CACHE[key]
    return copy.deepcopy(s), ph.copy()


def make_summary(spec, *, th=None, ckpt="ckpt") -> tuple[dict, dict]:
    """spec: [(kind, success, count), ...] summing to 100 -> (summary payload, traces {key: array})."""
    eps, side = [], {}
    for kind, success, n in spec:
        for _ in range(n):
            s, ph = episode(kind, success)
            idx = len(eps)
            s["episode"] = idx
            eps.append(s)
            side[f"e{idx:04d}__phases"] = ph
    assert len(eps) == 100
    meta = {"label": LA.LABEL, "source": "policy", "task": LA.TASK, "family": "grasp",
            "checkpoint": f"/logs/{ckpt}/model_1999.pt", "gripper": "deterministic", "controller": None,
            "episodes_requested": 100, "episodes_collected": 100, "num_envs": 16, "seed": 1000,
            "git": {"commit": "f" * 40, "dirty": False}, "allow_dirty": False, "step_dt": DT,
            "protocol": {"checkpoint_sha256": ckpt * (64 // len(ckpt)) + "0" * (64 % len(ckpt))},
            "probe": {"decimation": H, "substep_counts_seen": {str(H): 1000}},
            "thresholds": TH if th is None else th}
    return {"meta": meta, "aggregate": sm.aggregate(eps), "episodes": eps}, side


def write_run(tmp: pathlib.Path, name: str, spec, **kw) -> pathlib.Path:
    d, side = make_summary(spec, **kw)
    out = tmp / name
    out.mkdir()
    (out / "summary.json").write_text(json.dumps(d))
    np.savez_compressed(out / "traces.npz", **side)
    return out


# ============================================================================================ phase attribution
def test_event_starting_in_pre_approach_counts_as_pre_approach_only():
    s, ph = episode("pre_into_approach")
    ev = LA.nonfinger_events(s)
    assert len(ev) == 1 and ev[0]["start_step"] == 18 and ev[0]["phase"] == "PRE-APPROACH"
    assert sm.PHASES[ph[24]] == "APPROACH"          # the event really continues into APPROACH
    f = LA.episode_flags(s)
    assert f["PRE"] and not f["C"] and f["U3"]


def test_event_starting_in_approach_counts_in_C():
    s, _ = episode("approach")
    ev = LA.nonfinger_events(s)
    assert len(ev) == 1 and ev[0]["phase"] == "APPROACH" and ev[0]["link"] == "arm_flex"
    f = LA.episode_flags(s)
    assert f["C"] and not f["PRE"] and f["U3"]


def test_merged_event_keeps_the_start_phase_of_its_first_run():
    s, _ = episode("pre_merged")
    ev = LA.nonfinger_events(s)
    assert len(ev) == 1 and ev[0]["start_step"] == 16 and ev[0]["phase"] == "PRE-APPROACH"
    assert ev[0]["duration_s"] == pytest.approx(5 * DT, abs=1e-4)
    assert not LA.episode_flags(s)["C"]


def test_finger_contact_is_excluded_from_C():
    s, _ = episode("finger_approach")
    assert [x["link"] for x in s["contact_events"]] == ["l_distal"]
    assert s["contact_events"][0]["phase"] == "APPROACH"
    f = LA.episode_flags(s)
    assert not f["C"] and not f["PRE"] and not f["U3"]
    assert f["U2"] and f["finger_undesired_any"] and f["undesired_any"]


def test_palm_and_two_link_episode():
    s, _ = episode("palm_approach")
    assert [x["link"] for x in LA.nonfinger_events(s)] == ["palm"] and LA.episode_flags(s)["C"]
    s, _ = episode("both")
    f = LA.episode_flags(s)
    assert f["C"] and f["PRE"]


def test_clean_episode_has_no_flags():
    s, _ = episode("clean", True)
    f = LA.episode_flags(s)
    assert f["success"] and f["safe_success_diag"]
    assert not any(f[k] for k in ("C", "PRE", "U3", "U2", "finger_undesired_any", "undesired_any"))


def test_run_metrics_counts():
    spec = [("clean", True, 40), ("pre_into_approach", True, 20), ("approach", False, 10), ("pre_merged", True, 5),
            ("finger_approach", True, 10), ("palm_approach", False, 5), ("both", False, 10)]
    d, _ = make_summary(spec)
    assert LA.check_summary(d, "policy") == []
    m = LA.run_metrics(d)
    assert m["success"]["exact"] == "75/100"
    assert m["C_task_phase_nonfinger_contact"]["exact"] == "25/100"        # approach 10 + palm 5 + both 10
    assert m["pre_approach_nonfinger_contact"]["exact"] == "35/100"        # pre 20 + merged 5 + both 10
    assert m["U3_nonfinger_contact_all_phases"]["exact"] == "50/100"
    assert m["U2_finger_contact_before_secure"]["exact"] == "10/100"
    assert m["undesired_contact_any_link"]["exact"] == "60/100"
    assert m["C_successful_episodes"]["exact"] == "0/75" and m["C_failed_episodes"]["exact"] == "25/25"
    pl = m["per_link_contact"]
    assert pl["arm_flex"]["episodes_task_phase"]["k"] == 20 and pl["arm_flex"]["episodes_pre_approach"]["k"] == 25
    assert pl["palm"]["episodes_any_phase"]["k"] == 5 and pl["wrist_roll"]["episodes_any_phase"]["k"] == 0
    assert pl["arm_roll"]["episodes_pre_approach"]["k"] == 10 and pl["arm_roll"]["episodes_task_phase"]["k"] == 0
    assert pl["l_distal"]["episodes_any_phase"]["k"] == 10
    assert pl["arm_flex"]["duration_s_total"] == pytest.approx(20 * 7 * DT + 10 * 3 * DT + 5 * 5 * DT + 10 * 3 * DT,
                                                               abs=1e-3)
    assert pl["arm_flex"]["peak_N_max"] == pytest.approx(3.0)
    assert all(v["equal"] for v in m["aggregate_crosscheck"].values())
    assert m["V3_vendor_speed"] is None


def test_traces_phase_crosscheck(tmp_path):
    out = write_run(tmp_path, "r", [("pre_into_approach", False, 50), ("approach", False, 50)])
    d, f, _ = LA.load_summary(out)
    v = LA.verify_phase_attribution(d, f.parent)
    assert v["checked"] and v["events_checked"] == 100 and v["mismatches"] == []
    assert v["pre_approach_events_after_leaving_pre_approach"]["events"] == 0
    z = dict(np.load(out / "traces.npz"))
    z["e0000__phases"] = np.full(T, sm.APPROACH, dtype=np.int8)   # corrupt: event 0 would start in APPROACH
    np.savez_compressed(out / "traces.npz", **z)
    v = LA.verify_phase_attribution(d, f.parent)
    assert len(v["mismatches"]) == 1 and v["mismatches"][0]["trace_phase"] == "APPROACH"


def test_pre_approach_reentry_is_counted_descriptively(tmp_path):
    d, side = make_summary([("pre_into_approach", False, 100)])
    side["e0000__phases"] = side["e0000__phases"].copy()
    side["e0000__phases"][:5] = sm.APPROACH                         # left PRE-APPROACH before the event started
    out = tmp_path / "r"
    out.mkdir()
    (out / "summary.json").write_text(json.dumps(d))
    np.savez_compressed(out / "traces.npz", **side)
    v = LA.verify_phase_attribution(d, out)
    assert v["pre_approach_events_after_leaving_pre_approach"] == {"events": 1, "episodes": [0]}
    assert LA.run_metrics(d)["C_task_phase_nonfinger_contact"]["k"] == 0     # does not change C


# ============================================================================================ decision
def fr(*v):
    return [F(x).limit_denominator(100) for x in v]


def test_decision_effective():
    r = LA.decide(fr(.30, .32, .28), fr(.7, .7, .7), fr(.10, .12, .08), fr(.65, .65, .65))
    assert r["reading"] == "EFFECTIVE"
    assert all(c["holds"] for c in r["conditions"].values())


def test_decision_effective_at_a_cost():
    r = LA.decide(fr(.30, .32, .28), fr(.7, .7, .7), fr(.10, .12, .08), fr(.55, .60, .60))
    assert r["reading"] == "EFFECTIVE AT A COST"
    assert not r["conditions"]["success S_B >= S_A - 0.10"]["holds"]


def test_decision_ineffective_halving_fails():
    r = LA.decide(fr(.30, .30, .30), fr(.7, .7, .7), fr(.20, .20, .20), fr(.7, .7, .7))
    assert r["reading"] == "INEFFECTIVE"
    assert r["conditions"]["separation max_B C < min_A C"]["holds"]
    assert not r["conditions"]["halving C_B <= 0.5 x C_A"]["holds"]


def test_decision_ineffective_separation_fails():
    r = LA.decide(fr(.40, .40, .05), fr(.7, .7, .7), fr(.06, .06, .06), fr(.7, .7, .7))
    assert r["conditions"]["halving C_B <= 0.5 x C_A"]["holds"]
    assert not r["conditions"]["separation max_B C < min_A C"]["holds"]
    assert r["reading"] == "INEFFECTIVE"


def test_decision_separation_is_strict_and_boundaries_exact():
    # tie max_B == min_A fails
    r = LA.decide(fr(.20, .40, .40), fr(.7, .7, .7), fr(.10, .10, .20), fr(.7, .7, .7))
    assert not r["conditions"]["separation max_B C < min_A C"]["holds"] and r["reading"] == "INEFFECTIVE"
    # C_B exactly 0.5 x C_A and S_B exactly S_A - 0.10: both hold (<=, >=), with k/100 fractions
    r = LA.decide(fr(.31, .29, .30), fr(.71, .70, .69), fr(.16, .14, .15), fr(.61, .60, .59))
    assert r["conditions"]["halving C_B <= 0.5 x C_A"]["holds"]
    assert r["conditions"]["success S_B >= S_A - 0.10"]["holds"]
    assert r["reading"] == "EFFECTIVE"
    # one episode less on B -> the success condition fails exactly
    r = LA.decide(fr(.31, .29, .30), fr(.71, .70, .69), fr(.16, .14, .15), fr(.61, .60, .58))
    assert r["reading"] == "EFFECTIVE AT A COST"


def test_decision_inconclusive_precondition():
    r = LA.decide(fr(.30, .30, .30), fr(.29, .30, .30), fr(.0, .0, .0), fr(.29, .30, .30))
    assert r["reading"] == "INCONCLUSIVE"
    assert not r["conditions"]["precondition S_A >= 0.30"]["holds"]
    assert r["conditions"]["halving C_B <= 0.5 x C_A"]["holds"]          # printed, but not used
    r = LA.decide(fr(.30, .30, .30), fr(.30, .30, .30), fr(.0, .0, .0), fr(.30, .30, .30))
    assert r["reading"] == "EFFECTIVE"                                   # S_A == 0.30 meets the precondition


def test_decision_c_a_zero_edge():
    r = LA.decide(fr(0, 0, 0), fr(.7, .7, .7), fr(0, 0, 0), fr(.7, .7, .7))
    assert r["conditions"]["halving C_B <= 0.5 x C_A"]["holds"]          # C_B <= 0
    assert not r["conditions"]["separation max_B C < min_A C"]["holds"]
    assert r["reading"] == "INEFFECTIVE"
    assert any("C_A == 0" in n for n in r["notes"])
    r = LA.decide(fr(0, 0, 0), fr(.7, .7, .7), fr(.01, 0, 0), fr(.7, .7, .7))
    assert not r["conditions"]["halving C_B <= 0.5 x C_A"]["holds"]


# ============================================================================================ end to end / refusals
A_SPEC = [("clean", True, 50), ("approach", True, 30), ("pre_into_approach", True, 10), ("clean", False, 10)]
B_SPEC = [("clean", True, 65), ("approach", True, 5), ("pre_into_approach", True, 15), ("clean", False, 15)]


def six_runs(tmp_path, b_spec=B_SPEC, a_spec=A_SPEC):
    runs = {}
    for lab in LA.EXPECTED_RUNS:
        runs[lab] = str(write_run(tmp_path, lab, a_spec if lab[0] == "A" else b_spec, ckpt=lab))
    return runs


def test_main_end_to_end(tmp_path):
    runs = six_runs(tmp_path)
    out, md = tmp_path / "a.json", tmp_path / "a.md"
    args = [x for lab, p in runs.items() for x in ("--run", f"{lab}={p}")] + ["--out", str(out), "--md", str(md)]
    assert LA.main(args) == 0
    o = json.loads(out.read_text())
    assert o["decision"]["reading"] == "EFFECTIVE"          # C 0.30 -> 0.05, S 0.90 -> 0.85
    assert o["decision"]["inputs"]["C_A"].startswith("0.3000") and o["decision"]["inputs"]["C_B"].startswith("0.0500")
    assert o["arms"]["A"]["rates"]["C_task_phase_nonfinger_contact"]["mean_exact"] == "3/10"
    assert o["arms"]["B"]["rates"]["pre_approach_nonfinger_contact"]["mean_exact"] == "3/20"
    assert o["context_reference"]["metrics"]["C_task_phase_nonfinger_contact"]["exact"] == "6/100"
    assert all(v["checked"] and not v["mismatches"] for v in o["phase_attribution_check"].values())
    text = md.read_text()
    assert LA.LABEL in text and LA.STATUS in text and "C_A = 0 edge case" in text and "composite" in text


def test_missing_run_gives_no_reading(tmp_path):
    runs = six_runs(tmp_path)
    runs.pop("B_s44")
    o, problems = LA.analyse(runs)
    assert problems == [] and o["decision"]["reading"] == "NOT COMPUTED" and o["decision"]["missing_runs"] == ["B_s44"]


def test_refuses_non_stage2_thresholds(tmp_path):
    default_th = sm.resolve_for_task(sm.load_thresholds(), LA.TASK)   # the eval's default without --thresholds
    runs = six_runs(tmp_path)
    bad = write_run(tmp_path, "bad", A_SPEC, th=default_th, ckpt="bad")
    runs["A_s42"] = str(bad)
    out = tmp_path / "a.json"
    args = [x for lab, p in runs.items() for x in ("--run", f"{lab}={p}")] + ["--out", str(out)]
    assert LA.main(args) == 2 and not out.exists()
    _, problems = LA.analyse(runs)
    assert any("thresholds.contact_min_physics_steps" in p for p in problems)
    assert any("thresholds.contact_merge_gap_control_steps" in p for p in problems)


def test_refuses_bad_label_duplicate_checkpoint_and_protocol(tmp_path):
    runs = six_runs(tmp_path)
    _, problems = LA.analyse({**runs, "C_s42": runs["A_s42"]})
    assert any("C_s42" in p for p in problems)
    _, problems = LA.analyse({**runs, "B_s42": runs["A_s42"]})
    assert any("same checkpoint sha256" in p for p in problems)
    d, _ = make_summary(A_SPEC)
    d["meta"]["gripper"] = "sampled"
    d["meta"]["seed"] = 2024
    p = LA.check_summary(d, "policy")
    assert any("gripper" in x for x in p) and any("seed" in x for x in p)
    d, _ = make_summary(A_SPEC)
    d["episodes"][50]["labels"]["U3"] = False                     # an approach episode: event but no U3
    assert any("U3 label" in x for x in LA.check_summary(d, "policy"))


# ============================================================================================ stage-2 reproduction
def test_stage2_reference_reproduction():
    o, problems = LA.analyse({})
    assert problems == []
    m = o["context_reference"]["metrics"]
    s2_path = ROOT / "docs" / "dev" / "evidence" / "safe" / "stage2_analysis.json"
    if not s2_path.is_file():
        pytest.skip("the DEV02-SAFE stage-2 analysis is an internal record, not in the release package")
    s2 = json.loads(s2_path.read_text())
    t = s2["references"]["ref_grasp_v11"]
    assert m["success"]["rate"] == t["success_rate"] == 0.81
    assert m["undesired_contact_any_link"]["rate"] == t["undesired_contact_rate"] == 0.71
    assert m["safe_success_diag"]["rate"] == t["safe_success_diag_rate"]
    assert m["U3_nonfinger_contact_all_phases"]["exact"] == "71/100"
    assert m["C_task_phase_nonfinger_contact"]["exact"] == "6/100"      # Amendment 1 item 6: APPROACH in 6
    assert m["pre_approach_nonfinger_contact"]["exact"] == "65/100"     # Amendment 1 item 6: PRE-APPROACH in 65
    assert m["U2_finger_contact_before_secure"]["exact"] == "1/100"
    assert m["nonfinger_episodes_by_start_phase"] == {"PRE-APPROACH": 65, "APPROACH": 6}
    # stage-2 run_table: no successful episode has non-finger contact after PRE-APPROACH
    assert t["nonfinger_contact_successful"]["in_later_phases"] == 0.0 and m["C_successful_episodes"]["k"] == 0
    assert m["action_variation_arm_median"] == t["action_variation_median"]["arm"]
    assert m["time_to_success_s_median_successful"] == t["completion_time_s_median_successful"]
    assert m["per_link_contact"]["arm_flex"]["episodes_any_phase"]["k"] == t["undesired_contact_links_episodes"][
        "arm_flex"]
    assert o["decision"]["reading"] == "NOT COMPUTED"
