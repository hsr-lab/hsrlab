# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""m20 (wrist_flex) plan caps: every pre-registered plan passes, everything else is refused before any ROS import."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/hsrlab/hsrlab/calibration/arm"))      # jtc.py, as staged on the robot
spec = importlib.util.spec_from_file_location("m20_t", ROOT / "scripts/hardware/m20_wrist_flex_response.py")
M = importlib.util.module_from_spec(spec)
sys.modules["m20_t"] = M
spec.loader.exec_module(M)


def test_joint_and_held_set():
    assert M.JOINT == "wrist_flex_joint" and {"arm_lift_joint", "arm_flex_joint", "arm_roll_joint", "wrist_roll_joint"} == set(M.HELD)
    assert M.ENVELOPE[0] >= -1.92 + 0.30   # well inside the lower limit


@pytest.mark.parametrize("name", [k for k, v in M.PROFILES.items() if not v.get("probe")])
def test_registered_plans_within_caps(name):
    p = M.PROFILES[name]
    for q0 in p.get("q0s", (-1.1,)):
        for mode in p["modes"]:
            for d in (1, -1):
                s = M.validate_plan(name, mode, d, q0, clamp_probe=False)
                assert s["v_max_commanded"] <= M.V_CAP + 1e-6 and s["delta"] <= M.MAX_DELTA + 1e-9
                assert M.ENVELOPE[0] <= s["envelope"][0] and s["envelope"][1] <= M.ENVELOPE[1]


def test_probe_flag_and_cap():
    with pytest.raises(M.PlanError):
        M.validate_plan("W12", "T", 1, -1.1, clamp_probe=False)
    assert M.validate_plan("W12", "T", -1, -1.1, clamp_probe=True)["v_max_commanded"] <= M.V_CAP_PROBE + 1e-6


def test_split_is_disjoint_and_complete():
    sets = {k: v["set"] for k, v in M.PROFILES.items()}
    assert {k for k, s in sets.items() if s == "calibration"} == {"W1", "W2", "W4", "W6", "W10"}
    assert {k for k, s in sets.items() if s == "heldout"} == {"W2h", "W3", "W5a", "W5b", "W7", "W8a", "W8b", "W9", "W11",
                                                              "WB1", "WB2"}
    assert all(M.PROFILES[k]["q0s"] == (-0.75,) for k in ("WB1", "WB2"))


def test_unregistered_q0_refused(capsys):
    assert M.main(["--profile", "W1", "--q0", "-0.75", "--dry-run"]) == 2
    assert M.main(["--profile", "WB1", "--q0", "-1.1", "--dry-run"]) == 2
