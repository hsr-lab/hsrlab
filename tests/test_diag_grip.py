# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""DEV02-GRIP Stage B tooling: ``scripts/validate_task.py --diag_grip {none,S,P}`` / ``--diag_grip_caps``
(the internal DEV02-GRIP plan, Amendment 1). EXPERIMENTAL / V0.2-DEV / NOT A BENCHMARK BASELINE.

* the cap mapping per level (S 1.8 / 0.5, P 3.6 / 1.0 N.m on hand_{l,r}_proximal / distal; hand_motor_joint kept);
* refusal on every id but the two Physical-Play-v1.1 ids, of S/P + free caps together, of free caps on held-out
  seeds -- in the helper and end to end through the script's argument parser (before the simulator boots);
* none leaves the cfg unchanged (cfg equality); S changes exactly one attribute of the gripper group;
* the grip-diagnostic accumulator and summary on synthetic data with known answers.

Pure tests load task_checks by path (no Isaac); the cfg tests need Isaac Lab importable (no app).
"""

from __future__ import annotations

import importlib
import importlib.util
import pathlib
import shutil
import subprocess
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "task_checks_diag", ROOT / "source" / "hsrlab" / "hsrlab" / "validation" / "task_checks.py")
tc = importlib.util.module_from_spec(_spec)
sys.modules["task_checks_diag"] = tc
_spec.loader.exec_module(tc)

PP, GR = "HSR-PickPlace-Physical-Play-v1.1", "HSR-Grasp-Physical-Play-v1.1"
GROUP = ["hand_motor_joint", "hand_l_proximal_joint", "hand_r_proximal_joint", "hand_l_distal_joint",
         "hand_r_distal_joint"]


# ================================================================================ mapping
@pytest.mark.parametrize("level,prox,dist", [("S", 1.8, 0.5), ("P", 3.6, 1.0)])
def test_cap_mapping_per_level(level, prox, dist):
    spec, err = tc.diag_grip_request(level, None, PP, 2024)
    assert err is None and spec == {"level": level, "caps": {"proximal": prox, "distal": dist}}
    caps = tc.diag_grip_joint_caps(spec)
    assert caps == {"hand_l_proximal_joint": prox, "hand_r_proximal_joint": prox,
                    "hand_l_distal_joint": dist, "hand_r_distal_joint": dist}
    table = tc.diag_grip_effort_table(20.0, GROUP, caps)
    assert table == {"hand_motor_joint": 20.0, **caps} and list(table) == GROUP


def test_amendment_levels_restated():
    assert tc.DIAG_GRIP_LEVELS == {"S": (1.8, 0.5), "P": (3.6, 1.0)}
    assert tc.DIAG_GRIP_C1_RANGE_N == (9.3, 41.3)


def test_effort_table_keeps_regex_dict_values():
    cur = {"hand_motor_joint": 7.0, "hand_.*_(proximal|distal)_joint": 20.0}
    t = tc.diag_grip_effort_table(cur, GROUP, tc.diag_grip_joint_caps(tc.diag_grip_request("S", None, GR)[0]))
    assert t["hand_motor_joint"] == 7.0 and t["hand_l_distal_joint"] == 0.5
    with pytest.raises(ValueError):  # a cap joint outside the group
        tc.diag_grip_effort_table(20.0, GROUP[:3], {"hand_l_distal_joint": 0.5})


def test_none_is_no_override():
    assert tc.diag_grip_request("none", None, PP, 2024) == (None, None)
    assert tc.diag_grip_request("none", None, "HSR-Reach-Play-v0", 2024) == (None, None)  # none never refuses
    assert tc.apply_diag_grip(object(), None) is None


def test_free_caps_custom_level():
    spec, err = tc.diag_grip_request("none", "1.8, 0.25", PP, 101)
    assert err is None and spec == {"level": "custom", "caps": {"proximal": 1.8, "distal": 0.25}}


# ================================================================================ refusal
@pytest.mark.parametrize("task", ["HSR-PickPlace-Physical-Play-v1", "HSR-PickPlace-Physical-v1.1",
                                  "HSR-Grasp-Physical-v1.1", "HSR-Reach-Physical-Play-v1.1", "HSR-PickPlace-Play-v0",
                                  "HSR-Grasp-Physical-Play-v1"])
@pytest.mark.parametrize("level,caps", [("S", None), ("P", None), ("none", "1.8,0.5")])
def test_refused_off_the_v11_play_ids(task, level, caps):
    spec, err = tc.diag_grip_request(level, caps, task, 101)
    assert spec is None and "refused" in err


@pytest.mark.parametrize("args", [("S", "1.8,0.5", PP, 101), ("X", None, PP, 101), ("none", "1.8", PP, 101),
                                  ("none", "1.8,-1", PP, 101), ("none", "1.8,nan", PP, 101),
                                  ("none", "1.8,0.5", PP, 2024), ("none", "1.8,0.5", GR, 7),
                                  ("none", "1.8,0.5", PP, 4242)])
def test_refused_requests(args):
    spec, err = tc.diag_grip_request(*args)
    assert spec is None and err


def _script(*extra):
    return subprocess.run([sys.executable, str(ROOT / "scripts" / "validate_task.py"), *extra],
                          capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)


def test_script_refuses_before_boot():
    pytest.importorskip("isaaclab")
    r = _script("--task", "HSR-Reach-Physical-Play-v1.1", "--diag_grip", "S")
    assert r.returncode == 2 and "refused on HSR-Reach-Physical-Play-v1.1" in r.stderr
    r = _script("--task", PP, "--diag_grip_caps", "1.8,0.25")  # default seed 2024 is held out
    assert r.returncode == 2 and "held-out seed 2024" in r.stderr


def test_diag_lift_refused_without_its_classifier(tmp_path):
    """Release package: the DEV02-LIFT classifier is v0.2-dev tooling (export-ignore), so --diag_lift is refused
    before boot with a clear message. Simulated here with validate_task.py copied into a tree without it."""
    pytest.importorskip("isaaclab")
    (tmp_path / "scripts").mkdir()
    shutil.copy2(ROOT / "scripts" / "validate_task.py", tmp_path / "scripts" / "validate_task.py")
    (tmp_path / "source").symlink_to(ROOT / "source", target_is_directory=True)
    r = subprocess.run([sys.executable, str(tmp_path / "scripts" / "validate_task.py"), "--task",
                        "HSR-Grasp-Physical-Play-v1.1", "--controller", "time_aware", "--diag_lift"],
                       capture_output=True, text=True, timeout=300, stdin=subprocess.DEVNULL)
    assert r.returncode == 2 and "release package does not ship" in r.stderr, r.stderr


# ================================================================================ cfg (Isaac Lab importable, no app)
def _cfg(task_id):
    gym = pytest.importorskip("gymnasium")
    pytest.importorskip("isaaclab")
    import hsrlab.tasks  # noqa: F401

    mod, cls = gym.registry[task_id].kwargs["env_cfg_entry_point"].split(":")
    return getattr(importlib.import_module(mod), cls)()


@pytest.mark.parametrize("task", [PP, GR])
def test_none_leaves_cfg_unchanged(task):
    a, b = _cfg(task), _cfg(task)
    assert tc.apply_diag_grip(a, tc.diag_grip_request("none", None, task)[0]) is None
    assert a.to_dict() == b.to_dict()


@pytest.mark.parametrize("task", [PP, GR])
@pytest.mark.parametrize("level", ["S", "P"])
def test_level_changes_only_the_gripper_effort_limit(task, level):
    a, b = _cfg(task), _cfg(task)
    spec = tc.diag_grip_request(level, None, task)[0]
    rec = tc.apply_diag_grip(a, spec)
    ga = a.scene.robot.actuators["gripper"]
    assert rec["before"] == 20.0 and ga.effort_limit_sim == rec["after"]
    assert ga.effort_limit_sim == {"hand_motor_joint": 20.0, **tc.diag_grip_joint_caps(spec)}
    da, db = a.to_dict(), b.to_dict()
    assert da["scene"]["robot"]["actuators"]["gripper"].pop("effort_limit_sim") == rec["after"]
    db["scene"]["robot"]["actuators"]["gripper"].pop("effort_limit_sim")
    assert da == db  # nothing else moved: passive group, gains, armature, every other group and term


# ================================================================================ metrics on synthetic data
def _acc(n=1, dt=0.1):
    return tc.GripDiagAccumulator(n, dt, ["p", "d"], [1.0, 0.5], ["s"])


def test_accumulator_known_answers():
    a = _acc()
    # step 0: open, free; 1: close cmd; 2: still closing; 3-5: held (bilateral), 4 also 'both'; 6: lost hold
    steps = [
        dict(close=0, held=0, pos=(0, 0, 0), eff=(0.0, 0.0), fl=0, fr=0, both=0, sec=0),
        dict(close=1, held=0, pos=(0, 0, 0), eff=(1.0, 0.1), fl=0, fr=0, both=0, sec=0),
        dict(close=1, held=0, pos=(0, 0, 0), eff=(1.0, 0.5), fl=0, fr=0, both=0, sec=0),
        dict(close=1, held=1, pos=(0.10, 0, 0), eff=(1.0, 0.40), fl=10, fr=20, both=0, sec=0),
        dict(close=1, held=1, pos=(0.10, 0.003, 0.004), eff=(0.97, 0.5), fl=30, fr=40, both=1, sec=1),
        dict(close=1, held=1, pos=(0.10, 0.001, 0), eff=(1.0, 0.5), fl=20, fr=30, both=0, sec=1),
        dict(close=1, held=0, pos=(0.5, 0, 0), eff=(1.0, 0.5), fl=0, fr=0, both=0, sec=0),
    ]
    for k, s in enumerate(steps):
        a.update([True], [s["close"]], [s["held"]], [s["pos"]], [[0.1 * k]], [s["eff"]], secure=[s["sec"]],
                 force_l=[s["fl"]], force_r=[s["fr"]], both=[s["both"]])
    r = a.row(0)
    assert r["held_steps"] == 3 and r["held_segments"] == 1 and r["close_cmd_steps"] == 6
    assert r["time_to_close_s"] == pytest.approx(0.3)   # close at k=1, held at k=3: (3 - 1 + 1) x 0.1
    assert r["time_to_secure_s"] == pytest.approx(0.4)
    assert r["held_mean_force_N"] == [20.0, 30.0]
    assert r["both_steps"] == 1 and r["both_mean_force_N"] == [30.0, 40.0] and r["both_peak_force_N"] == [30.0, 40.0]
    assert r["saturation_frac_held"] == {"p": pytest.approx(2 / 3, abs=1e-4), "d": pytest.approx(2 / 3, abs=1e-4)}
    assert r["saturation_frac_close_cmd"] == {"p": pytest.approx(5 / 6, abs=1e-4), "d": pytest.approx(4 / 6, abs=1e-4)}
    assert r["passive_q_median_held_rad"] == {"s": pytest.approx(0.4)}
    assert r["slip_max_m"] == pytest.approx(0.005)  # (0, 0.003, 0.004) from the segment start
    assert r["effort_peak_Nm"] == {"p": 1.0, "d": 0.5}


def test_accumulator_segments_live_and_unmeasurable_forces():
    a = _acc(n=2)
    seq = [  # env 0 holds, loses it, re-holds; env 1 never live
        ((0, 0, 0), 1), ((0.002, 0, 0), 1), ((0.9, 0, 0), 0), ((0.5, 0, 0), 1), ((0.5, 0.001, 0), 1)]
    for p, h in seq:
        a.update([True, False], [1, 1], [h, 1], [p, (9, 9, 9)], [[0.0], [0.0]], [(0, 0), (9, 9)])
    r0, r1 = a.row(0, forces_measurable=False), a.row(1, forces_measurable=False)
    assert r0["held_segments"] == 2 and r0["slip_max_m"] == pytest.approx(0.002)  # the jump between segments is no slip
    assert r0["time_to_close_s"] == pytest.approx(0.1)
    assert r0["held_mean_force_N"] is None and r0["both_steps"] is None and r0["both_mean_force_N"] is None
    assert r1["held_steps"] == 0 and r1["time_to_close_s"] is None and r1["slip_max_m"] is None
    assert r1["saturation_frac_held"] is None and r1["passive_q_median_held_rad"] is None


def test_summary_and_spread():
    assert tc.spread([]) == {"n": 0, "median": None, "p95": None, "max": None}
    s = tc.spread(list(range(1, 21)) + [None, float("nan")])
    assert s == {"n": 20, "median": 10.5, "p95": 20, "max": 20}
    rows = []
    for k, (fl, fr) in enumerate([(10, 20), (30, 50), (700, 680)]):
        rows.append({"held_steps": 10, "held_mean_force_N": [fl, fr], "both_mean_force_N": [fl, fr] if k else None,
                     "both_peak_force_N": [fl + 1, fr + 1] if k else None,
                     "saturation_frac_held": {"p": 1.0, "d": 0.5 * k}, "passive_q_median_held_rad": {"s": 0.1 * k},
                     "time_to_close_s": 0.2 * (k + 1), "time_to_secure_s": None, "slip_max_m": 0.001 * k})
    rows.append(None)
    sm = tc.grip_diag_summary(rows, True)
    assert sm["trials"] == 3 and sm["trials_held"] == 3
    assert sm["held_mean_force_per_finger_N"]["median"] == 40.0          # (15, 40, 690)
    assert sm["held_mean_force_left_N"]["max"] == 700 and sm["held_mean_force_pooled_fingers_N"]["n"] == 6
    assert sm["median_per_finger_held_mean_in_c1_range"] is True
    assert sm["both_trials"] == 2 and sm["both_peak_force_max_finger_N"]["max"] == 701
    assert sm["saturation_frac_held_pooled"] == {"p": 1.0, "d": 0.5}
    assert sm["time_to_secure_s"]["n"] == 0 and sm["slip_max_m"]["max"] == pytest.approx(0.002)
    g = tc.grip_diag_summary(rows, False)
    assert "held_mean_force_per_finger_N" not in g and g["forces_measurable"] is False


def test_verify_caps():
    exp = {"hand_l_distal_joint": 0.5, "hand_motor_joint": 20.0}
    ok = {"src": {"hand_l_distal_joint": [0.5, 0.5], "hand_motor_joint": [20.0, 20.0]}}
    assert tc.diag_grip_verify(exp, ok)[0] == tc.PASS
    bad = {"src": {"hand_l_distal_joint": [0.5, 20.0], "hand_motor_joint": [20.0, 20.0]}}
    st, msg = tc.diag_grip_verify(exp, bad)
    assert st == tc.FAIL and "hand_l_distal_joint" in msg
    assert tc.diag_grip_verify(exp, {"src": {"hand_motor_joint": [20.0]}})[0] == tc.FAIL
