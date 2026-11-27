# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""DEV02-HAND H0 tooling (the internal DEV02-HAND plan). EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE.

* condition / level mapping (A: Stage B finger caps incl. S/2 0.9 / 0.25; B / C: motor caps 1.8 / 3.6 / 7.2 / 20),
  spring k fixed at 5.0 (2.5 / 10 only for the H2 sensitivity), refusals (ids, held-out seeds in the dev runner, k);
* the per-joint drive plan of every condition; the cfg override touches only the two gripper actuator groups and
  the robot spawn func (hook), and v11 / registered keeps every numeric value;
* the F-hat predictor, coupling error, limit flags, accumulator and summary on synthetic data with known answers;
* the CLI refusals of scripts/validate_task.py --diag_hand and of the DEV02-HAND probe (v0.2-dev tooling) before boot.

Pure tests load hand_structure by path (no Isaac); the cfg / CLI tests need Isaac Lab importable (no app).
"""

from __future__ import annotations

import importlib
import importlib.util
import math
import pathlib
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "hand_structure_diag", ROOT / "source" / "hsrlab" / "hsrlab" / "validation" / "hand_structure.py")
hs = importlib.util.module_from_spec(_spec)
sys.modules["hand_structure_diag"] = hs
_spec.loader.exec_module(hs)

PP, GR = "HSR-PickPlace-Physical-Play-v1.1", "HSR-Grasp-Physical-Play-v1.1"


# ================================================================================ plan constants
def test_plan_values_restated():
    assert hs.FINGER_CAPS == {"S/2": (0.9, 0.25), "S": (1.8, 0.5), "P": (3.6, 1.0), "registered": None}
    assert hs.MOTOR_CAPS == {"S/2": 1.8, "S": 3.6, "P": 7.2, "registered": 20.0}
    assert hs.SPRING_K == 5.0 and hs.SPRING_K_SENSITIVITY == (2.5, 10.0) and hs.SPRING_Q0 == 0.0
    assert hs.PASSIVE_DAMPING == 0.5 and hs.MOTOR_GAINS == (500.0, 100.0)
    assert hs.DISTAL_OFFSET == -0.087 and hs.CRANK_L == 0.070 and hs.LIMIT_TOL == 0.02
    assert hs.COUPLING_TOL == 0.01 and hs.HELD_OUT_SEEDS == (2024, 7, 4242)
    assert len(hs.HAND_JOINTS) == 9 and len(set(hs.HAND_JOINTS)) == 9


def test_couplings_per_condition():
    assert hs.couplings_for("v11") == {}
    a = hs.couplings_for("A")
    assert a == {"hand_l_mimic_distal_joint": ("hand_l_spring_proximal_joint", -1.0, 0.0),
                 "hand_r_mimic_distal_joint": ("hand_r_spring_proximal_joint", -1.0, 0.0)}
    b = hs.couplings_for("B")
    assert b == {"hand_l_proximal_joint": ("hand_motor_joint", 1.0, 0.0),
                 "hand_r_proximal_joint": ("hand_motor_joint", 1.0, 0.0),
                 "hand_l_distal_joint": ("hand_motor_joint", -1.0, -0.087),
                 "hand_r_distal_joint": ("hand_motor_joint", -1.0, -0.087)}
    assert hs.couplings_for("C") == {**a, **b}
    assert hs.mimic_coef0_authored(-0.087) == pytest.approx(-4.98473, abs=1e-4)  # degrees (H0 measurement)


# ================================================================================ request resolution
@pytest.mark.parametrize("level,prox,dist", [("S/2", 0.9, 0.25), ("S", 1.8, 0.5), ("P", 3.6, 1.0)])
@pytest.mark.parametrize("cond", ["v11", "A"])
def test_finger_cap_levels(cond, level, prox, dist):
    spec, err = hs.hand_request(cond, level, PP, 2024)
    assert err is None and spec["finger_caps"] == {"proximal": prox, "distal": dist} and spec["motor_cap"] is None
    assert spec["spring_k"] == (5.0 if cond == "A" else None)


@pytest.mark.parametrize("level,cap", [("S/2", 1.8), ("S", 3.6), ("P", 7.2), ("registered", 20.0)])
@pytest.mark.parametrize("cond", ["B", "C"])
def test_motor_cap_levels(cond, level, cap):
    spec, err = hs.hand_request(cond, level, GR, 7)
    assert err is None and spec["motor_cap"] == cap and spec["finger_caps"] is None
    assert spec["spring_k"] == (5.0 if cond == "C" else None)


def test_registered_and_none():
    spec, _ = hs.hand_request("A", "registered", PP, 101)
    assert spec["finger_caps"] is None
    assert hs.hand_request("none", "S", "HSR-Reach-Play-v0", 2024) == (None, None)
    assert hs.level_from_diag_grip("none") == "registered" and hs.level_from_diag_grip("S/2") == "S/2"


@pytest.mark.parametrize("task", ["HSR-PickPlace-Physical-Play-v1", "HSR-PickPlace-Physical-v1.1",
                                  "HSR-Grasp-Physical-v1.1", "HSR-Reach-Physical-Play-v1.1", "HSR-PickPlace-Play-v0"])
@pytest.mark.parametrize("cond", ["v11", "A", "B", "C"])
def test_refused_off_the_v11_play_ids(task, cond):
    spec, err = hs.hand_request(cond, "S", task, 101)
    assert spec is None and "refused" in err


def test_spring_k_rules():
    assert hs.hand_request("A", "S", PP, 101, 2.5)[0] is None  # sensitivity only where the caller allows it (H2)
    for k in (2.5, 5.0, 10.0):
        spec, err = hs.hand_request("A", "S", PP, 101, k, allow_k_sensitivity=True)
        assert err is None and spec["spring_k"] == k
    assert hs.hand_request("C", "S", PP, 101, 7.0, allow_k_sensitivity=True)[0] is None
    assert hs.hand_request("B", "S", PP, 101, 5.0, allow_k_sensitivity=True)[0] is None  # B has no spring k
    assert hs.hand_request("X", "S", PP, 101)[0] is None and hs.hand_request("A", "Q", PP, 101)[0] is None


def test_held_out_refusal_for_dev_runners():
    for s in (2024, 7, 4242):
        assert "refused" in hs.refuse_held_out(s)
    assert hs.refuse_held_out(101) is None and hs.refuse_held_out(None) is None


def test_label():
    spec, _ = hs.hand_request("B", "S", PP, 2024)
    lab = hs.label(spec)
    assert lab.startswith("DIAGNOSTIC") and "TASK MODIFIED, NOT A GATE RUN" in lab and "motor cap 3.6" in lab
    assert hs.label(None) == ""


# ================================================================================ drive plan
BASE = {**{j: {"stiffness": 500.0, "damping": 100.0, "effort_limit": 20.0}
           for j in (hs.MOTOR, *hs.PROX, *hs.DISTAL)},
        **{j: {"stiffness": 0.0, "damping": 0.5, "effort_limit": 20.0} for j in (*hs.SPRING, *hs.MIMIC)}}


def _plan(cond, level, k=None):
    return hs.joint_plan(hs.hand_request(cond, level, PP, 101, k, allow_k_sensitivity=True)[0], BASE)


def test_plan_v11_registered_is_base():
    assert _plan("v11", "registered") == BASE


def test_plan_A():
    p = _plan("A", "S")
    for j in hs.SPRING:
        assert p[j] == {"stiffness": 5.0, "damping": 0.5, "effort_limit": 20.0}
    for j in hs.MIMIC:
        assert p[j] == BASE[j]
    assert all(p[j]["effort_limit"] == 1.8 and p[j]["stiffness"] == 500.0 for j in hs.PROX)
    assert all(p[j]["effort_limit"] == 0.5 for j in hs.DISTAL)
    assert p[hs.MOTOR] == BASE[hs.MOTOR]
    assert _plan("A", "S", 10.0)[hs.SPRING[0]]["stiffness"] == 10.0


def test_plan_B_and_C():
    p = _plan("B", "S/2")
    assert p[hs.MOTOR] == {"stiffness": 500.0, "damping": 100.0, "effort_limit": 1.8}
    for j in hs.PROX + hs.DISTAL:
        assert p[j]["stiffness"] == 0.0 and p[j]["damping"] == 0.5
    for j in hs.SPRING + hs.MIMIC:
        assert p[j] == BASE[j]
    c = _plan("C", "P")
    assert c[hs.MOTOR]["effort_limit"] == 7.2 and all(c[j]["stiffness"] == 5.0 for j in hs.SPRING)
    assert all(c[j]["stiffness"] == 0.0 for j in hs.PROX + hs.DISTAL)


def test_verify_drive_params():
    p = _plan("B", "S")
    row = [p[j][k] for j in hs.HAND_JOINTS for k in ("stiffness",)]
    eff = {src: {k: ([[p[j][k] for j in hs.HAND_JOINTS]] * 2 if src == "physx" else [p[j][k] for j in hs.HAND_JOINTS])
                 for k in ("stiffness", "damping", "effort_limit")} for src in ("data", "physx")}
    assert hs.verify_drive_params(p, eff) == (True, []) and len(row) == 9
    eff["physx"]["effort_limit"][1][0] = 20.0
    ok, bad = hs.verify_drive_params(p, eff)
    assert not ok and any("hand_motor_joint" in b for b in bad)
    ok, bad = hs.verify_drive_params(p, {"data": eff["data"], "physx_error": "x"})
    assert not ok and "physx" in bad[0]


# ================================================================================ predictor / metrics
def test_r_vw_and_fhat():
    assert hs.r_vw(-0.087) == pytest.approx(0.070)
    assert hs.r_vw(0.297) == pytest.approx(0.070 * math.cos(0.384))
    assert hs.r_vw(0.396) == pytest.approx(0.0620, abs=1e-4) and hs.r_vw(0.279) == pytest.approx(0.0654, abs=1e-4)
    assert hs.f_hat(1.8, 0.297) == pytest.approx(1.8 / (0.070 * math.cos(0.384)))
    assert hs.f_hat(-1.8, 0.297) == hs.f_hat(1.8, 0.297)
    assert hs.f_hat(1.0, math.pi / 2) is None
    assert hs.crank_angle(-0.4, 0.698) == pytest.approx(0.298)


def _q9(motor=-0.4, sl=0.3, sr=0.3, ml=None, mr=None, dl=None, dr=None, pl=None, pr=None):
    pl = motor if pl is None else pl
    pr = motor if pr is None else pr
    ml = -sl if ml is None else ml
    mr = -sr if mr is None else mr
    dl = -motor - 0.087 if dl is None else dl
    dr = -motor - 0.087 if dr is None else dr
    return [motor, pl, sl, ml, dl, pr, sr, mr, dr]


def test_tau_variants_and_coupling_errors():
    q = _q9(motor=-0.4, sl=0.4, sr=0.2)
    app = [-3.6, -1.0, 0, 0, 0.5, -2.0, 0, 0, 0.5]
    prj = [0, 0, -2.0, 0, 0, 0, -1.5, 0, 0]
    v = hs.tau_crank_variants(0, q, app, prj, 5.0)
    assert v == {"spring": pytest.approx(2.0), "motor_half": 1.8, "prox_drive": 1.0, "spring_proj": 2.0}
    v = hs.tau_crank_variants(1, q, app, None, None)
    assert v == {"spring": None, "motor_half": 1.8, "prox_drive": 2.0, "spring_proj": None}
    assert max(hs.coupling_errors(q).values()) == pytest.approx(0.0, abs=1e-12)
    e = hs.coupling_errors(_q9(motor=-0.4, dl=0.4 - 0.0015, pr=-0.39))
    assert e["hand_l_distal_joint"] == pytest.approx(0.0855) and e["hand_r_proximal_joint"] == pytest.approx(0.01)


def test_limit_flags():
    assert hs.at_limit(0.69, 0.0, 0.698) and hs.at_limit(0.0199, 0.0, 0.698) and not hs.at_limit(0.3, 0.0, 0.698)
    assert hs.passive_limit_flags(_q9(sl=0.3, sr=0.69)) == (False, True)
    assert hs.passive_limit_flags(_q9(sl=0.3, ml=-0.69, sr=0.3)) == (True, False)  # mimic_distal alone counts
    assert hs.passive_limit_flags(_q9(sl=0.0, sr=0.3)) == (True, False)           # the q0 = 0 rest is a limit


def test_accumulator_known_answers():
    a = hs.HandAccumulator(1, spring_k=5.0)
    caps = [3.6] + [20.0] * 8
    # step 0: live, not included; 1-4: included (held); step 5: not included (hold lost)
    seq = [
        (False, _q9(sl=0.0, sr=0.0), [-3.6] + [0] * 8, (0, 0), (0, 0, 0)),
        (True, _q9(sl=0.30, sr=0.30), [-3.6] + [0] * 8, (20, 22), (0, 0, 0)),
        (True, _q9(sl=0.30, sr=0.69), [-3.6] + [0] * 8, (20, 22), (0, 0.003, 0.004)),
        (True, _q9(sl=0.30, sr=0.30), [-3.0] + [0] * 8, (24, 26), (0, 0, 0.001)),
        (True, _q9(sl=0.30, sr=0.30, pr=-0.385), [-3.6] + [0] * 8, (24, 26), (0, 0, 0)),
        (False, _q9(sl=0.0, sr=0.0), [0] * 9, (0, 0), (1, 1, 1)),
    ]
    for inc, q, app, (fl, fr), pos in seq:
        prj = [0, 0, -5.0 * q[2], 0, 0, 0, -5.0 * q[6], 0, 0]
        a.update([True], [inc], [q], [app], [prj], [caps], force_l=[fl], force_r=[fr], obj_palm=[pos])
    r = a.row(0)
    assert r["steps"] == 4 and r["live_steps"] == 6
    assert r["limit_occupancy"] == {"l": 0.0, "r": 0.25, "any": 0.25}
    assert r["saturation_frac"]["hand_motor_joint"] == 0.75
    assert r["force_median_N"] == [22.0, 24.0]
    alpha = -0.4 + 0.30
    fh = 5.0 * 0.30 / hs.r_vw(alpha)
    assert r["fhat_median_N"]["spring"][0] == pytest.approx(fh, abs=1e-3)
    assert r["eq_ratio"]["spring"]["l"] == pytest.approx(22.0 / fh, abs=1e-3)
    assert r["eq_ratio"]["spring_proj"]["l"] == pytest.approx(r["eq_ratio"]["spring"]["l"], abs=1e-3)
    assert r["fhat_median_N"]["motor_half"][0] == pytest.approx(1.8 / hs.r_vw(alpha), abs=1e-3)
    assert r["slip_max_m"] == pytest.approx(0.005)
    assert r["coupling_error_max_rad"]["hand_r_proximal_joint"] == pytest.approx(0.015, abs=1e-5)
    assert r["q_median"]["hand_l_spring_proximal_joint"] == pytest.approx(0.30)


def test_accumulator_no_steps_and_summary():
    a = hs.HandAccumulator(2)
    caps = [20.0] * 9
    for _ in range(3):
        a.update([True, False], [True, True], [_q9(sl=0.698, sr=0.698)] * 2, [[-20.0] * 9] * 2, None, [caps] * 2)
    r0, r1 = a.row(0), a.row(1)
    assert r0["steps"] == 3 and r0["limit_occupancy"]["any"] == 1.0 and r0["force_median_N"] is None
    assert r0["projected_median_Nm"] is None and r0["eq_ratio"]["motor_half"] is None
    assert r1["steps"] == 0 and r1["limit_occupancy"] is None and r1["live_steps"] == 0
    sm = hs.hand_summary([r0, r1, None], primary="motor_half")
    assert sm["trials"] == 2 and sm["trials_with_steps"] == 1 and sm["limit_occupancy_any"]["median"] == 1.0
    assert sm["force_per_finger_N"]["n"] == 0 and sm["eq_ratio"]["motor_half"]["n"] == 0
    assert sm["saturation_frac"]["hand_motor_joint"]["median"] == 1.0


def test_summary_force_and_ratio():
    rows = []
    for f in (10.0, 20.0, 30.0):
        a = hs.HandAccumulator(1, spring_k=5.0)
        q = _q9(sl=0.3, sr=0.3)
        for _ in range(2):
            a.update([True], [True], [q], [[-3.6] + [0] * 8], [[0.0] * 9], [[3.6] + [20.0] * 8],
                     force_l=[f], force_r=[f + 2], obj_palm=[(0, 0, 0)])
        rows.append(a.row(0))
    sm = hs.hand_summary(rows, "spring")
    assert sm["force_per_finger_N"]["median"] == 21.0 and sm["force_left_N"]["max"] == 30.0
    fh = 1.5 / hs.r_vw(-0.1)
    assert sm["eq_ratio"]["spring"]["median"] == pytest.approx(21.0 / fh, abs=1e-3)


def test_coupling_selection_rule():
    req = ["hand_l_distal_joint", "hand_r_distal_joint"]
    s = hs.coupling_selection({"hand_l_distal_joint": 0.004, "hand_r_distal_joint": 0.0099}, req)
    assert s["method"] == "physx_mimic" and s["physx_mimic_holds"] and s["worst_error_rad"] == 0.0099
    s = hs.coupling_selection({"hand_l_distal_joint": 0.0855, "hand_r_distal_joint": 0.0}, req)
    assert s["method"] == "software" and s["physx_mimic_holds"] is False
    assert hs.coupling_selection({"hand_l_distal_joint": 0.0}, req)["method"] == "software"  # missing = not shown
    assert hs.coupling_selection({}, [])["method"].startswith("n/a")


# ================================================================================ cfg (Isaac Lab importable, no app)
def _cfg(task_id):
    gym = pytest.importorskip("gymnasium")
    pytest.importorskip("isaaclab")
    import hsrlab.tasks  # noqa: F401

    mod, cls = gym.registry[task_id].kwargs["env_cfg_entry_point"].split(":")
    return getattr(importlib.import_module(mod), cls)()


def _hs_pkg():
    return importlib.import_module("hsrlab.validation.hand_structure")


GROUPS = ("gripper", "gripper_passive")


def _strip(d):
    for g in GROUPS:
        for k in ("stiffness", "damping", "effort_limit_sim"):
            d["scene"]["robot"]["actuators"][g].pop(k)
    d["scene"]["robot"]["spawn"].pop("func")
    return d


@pytest.mark.parametrize("task", [PP, GR])
@pytest.mark.parametrize("cond,level", [("v11", "registered"), ("v11", "S/2"), ("A", "S"), ("B", "P"), ("C", "S")])
def test_override_touches_only_gripper_groups_and_spawn(task, cond, level):
    H = _hs_pkg()
    a, b = _cfg(task), _cfg(task)
    spec, err = H.hand_request(cond, level, task, 101)
    assert err is None
    rec = H.apply_hand_condition(a, spec)
    assert a.scene.robot.spawn.func is not b.scene.robot.spawn.func
    assert getattr(a.scene.robot.spawn.func, "_hsrlab_hand_hook", False)
    plan = rec["plan"]
    for g in GROUPS:
        act = a.scene.robot.actuators[g]
        for k, attr in (("stiffness", "stiffness"), ("damping", "damping"), ("effort_limit", "effort_limit_sim")):
            assert getattr(act, attr) == {j: plan[j][k] for j in act.joint_names_expr}
    assert _strip(a.to_dict()) == _strip(b.to_dict())  # nothing else moved
    if (cond, level) == ("v11", "registered"):
        assert plan == rec["base"]  # numeric no-op
    with pytest.raises(RuntimeError):
        H.install_mimic_spawn_hook(a.scene.robot.spawn, {})


@pytest.mark.parametrize("task", [PP, GR])
def test_none_is_no_override(task):
    H = _hs_pkg()
    a, b = _cfg(task), _cfg(task)
    assert H.apply_hand_condition(a, H.hand_request("none", "S", task, 101)[0]) is None
    assert a.to_dict() == b.to_dict()


@pytest.mark.parametrize("task", [PP, GR])
def test_v11_base_values(task):
    rec = _hs_pkg().apply_hand_condition(_cfg(task), _hs_pkg().hand_request("v11", "registered", task, 101)[0])
    assert rec["base"] == BASE


# ================================================================================ CLI refusals before boot
def _run(script, *extra):
    pytest.importorskip("isaaclab")
    return subprocess.run([sys.executable, str(ROOT / script), *extra], capture_output=True, text=True, timeout=300,
                          stdin=subprocess.DEVNULL)


def test_validate_task_refuses_before_boot():
    r = _run("scripts/validate_task.py", "--task", "HSR-Reach-Physical-Play-v1.1", "--diag_hand", "A")
    assert r.returncode == 2 and "refused on HSR-Reach-Physical-Play-v1.1" in r.stderr
    r = _run("scripts/validate_task.py", "--task", PP, "--diag_hand", "B", "--diag_grip_caps", "1.8,0.5")
    assert r.returncode == 2 and "cannot be combined with --diag_hand" in r.stderr
    r = _run("scripts/validate_task.py", "--task", PP, "--diag_grip", "S/2")  # S/2 exists only with --diag_hand
    assert r.returncode == 2 and "expected none, S or P" in r.stderr


def test_probe_refuses_before_boot():
    p = str(pathlib.PurePosixPath("scripts", "dev", "hand_structure_probe.py"))
    if not (ROOT / p).is_file():  # v0.2-dev tooling: export-ignore, not in the release package
        pytest.skip("needs the v0.2-dev hand-structure probe, which the release package does not ship")
    for seed in ("2024", "7", "4242"):
        r = _run(p, "--phase", "H2", "--condition", "A", "--level", "S", "--seed", seed, "--out", "/nonexistent/x")
        assert r.returncode == 2 and "held-out" in r.stderr
    r = _run(p, "--phase", "H2", "--condition", "A", "--level", "S", "--spring_k", "7", "--out", "/nonexistent/x")
    assert r.returncode == 2 and "spring k 7 refused" in r.stderr
    r = _run(p, "--phase", "H1", "--condition", "A", "--level", "S", "--spring_k", "2.5", "--out", "/nonexistent/x")
    assert r.returncode == 2 and "H2 only" in r.stderr
    r = _run(p, "--phase", "H2", "--condition", "B", "--level", "S", "--spring_k", "5", "--out", "/nonexistent/x")
    assert r.returncode == 2 and "no spring stiffness" in r.stderr
