# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""m18 (arm_roll) plan caps: every pre-registered plan passes, everything else is refused before any ROS import."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "source/hsrlab/hsrlab/calibration/arm"))      # jtc.py, as staged on the robot
spec = importlib.util.spec_from_file_location("m18_t", ROOT / "scripts/hardware/m18_arm_roll_response.py")
M = importlib.util.module_from_spec(spec)
sys.modules["m18_t"] = M
spec.loader.exec_module(M)


def test_joint_and_held_set():
    assert M.JOINT == "arm_roll_joint" and "arm_lift_joint" in M.HELD and M.JOINT not in M.HELD


@pytest.mark.parametrize("name", [k for k, v in M.PROFILES.items() if not v.get("probe")])
def test_registered_plans_within_caps(name):
    p = M.PROFILES[name]
    for q0 in p.get("q0s", (0.0,)):
        for mode in p["modes"]:
            for d in (1, -1):
                s = M.validate_plan(name, mode, d, q0, clamp_probe=False)
                assert s["v_max_commanded"] <= M.V_CAP + 1e-6 and s["delta"] <= M.MAX_DELTA + 1e-9
                assert M.ENVELOPE[0] <= s["envelope"][0] and s["envelope"][1] <= M.ENVELOPE[1]


def test_probe_flag_and_cap():
    with pytest.raises(M.PlanError):
        M.validate_plan("R11", "T", 1, 0.0, clamp_probe=False)
    assert M.validate_plan("R11", "T", 1, 0.0, clamp_probe=True)["v_max_commanded"] <= M.V_CAP_PROBE + 1e-6


def test_split_is_disjoint_and_complete():
    sets = {k: v["set"] for k, v in M.PROFILES.items()}
    assert {k for k, s in sets.items() if s == "calibration"} == {"R1", "R3", "R4", "R6", "R8"}
    assert {k for k, s in sets.items() if s == "heldout"} == {"R2", "R3h", "R5a", "R5b", "R6h", "R7a", "R7b", "R7R",
                                                              "R9", "R10"}


def test_unregistered_q0_refused(capsys):
    assert M.main(["--profile", "R1", "--q0", "0.5", "--dry-run"]) == 2
    assert M.main(["--profile", "R10", "--q0", "0.0", "--dry-run"]) == 2
