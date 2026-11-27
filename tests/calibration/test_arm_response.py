# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Arm response metrics and fits (``hsrlab/calibration/arm/response.py``) and the m17 plan caps.

The metrics must recover a known first-order lag, delay and velocity clamp on synthetic traces, and the robot script
must refuse every plan outside the pre-registered caps before any ROS import.
"""

from __future__ import annotations

import importlib.util
import math
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).resolve().parents[2]


def _load(name, rel):
    spec = importlib.util.spec_from_file_location(name, ROOT / rel)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


R = _load("hsrlab_calibration_arm_response", "source/hsrlab/hsrlab/calibration/arm/response.py")
M17 = _load("m17_arm_joint_response", "scripts/hardware/m17_arm_joint_response.py")


def synth(model, delay, v=0.08, T=1.5, q0=0.30, kind="ramp", direction=1, dt=0.01, noise=0.0, seed=0):
    knots = [(0.0, q0), (T, q0 + direction * v * T)]
    t = np.arange(-1.0, T + 3.0, dt)
    q = R.simulate_model(t, knots, q0, model, delay, dt=0.0005)
    if noise:
        q = q + np.random.default_rng(seed).normal(0, noise, len(q))
    return {"id": f"synth-{kind}-{direction}", "profile": "LX", "mode": "T", "direction": "up" if direction > 0 else "down",
            "kind": kind, "v": v, "T_ramp": T, "knots": knots, "hold": 3.0, "t": t, "t_hdr": t, "q": q,
            "qd": np.gradient(q, t), "t_return": None}


def test_first_order_fraction_matches_reach_audit():
    for H, f in R.F_SIM_REPORTED.items():
        assert abs(R.first_order_ramp_fraction(0.45, H) - f) <= 0.015, H


def test_metrics_recover_first_order_ramp_fraction():
    tr = synth(R.first_order(0.45), 0.0, v=0.03, T=2.0)
    m = R.trial_metrics(tr)
    for H in (0.25, 0.5, 1.0, 2.0):
        assert abs(m["ramp_fraction"][str(H)] - R.first_order_ramp_fraction(0.45, H)) < 0.01
    assert abs(m["lead_mean"] - 0.03 * 0.45 * (1 - math.exp(-1.5 / 0.45))) < 0.004
    assert m["overshoot_pct"] < 0.5


def test_fit_recovers_tau_and_delay():
    trs = [synth(R.first_order(0.12), 0.03, v=0.08, T=1.5), synth(R.first_order(0.12), 0.03, v=0.03, T=2.0, direction=-1)]
    f = R.fit_models(trs, delays=np.arange(0.0, 0.081, 0.01), taus=np.array([0.05, 0.08, 0.1, 0.12, 0.15, 0.2, 0.45]),
                     kps=np.array([5.0, 10.0]), vsats=np.array([0.15]))
    assert f["first_order_delay"]["tau"] == pytest.approx(0.12)
    assert f["first_order_delay"]["delay"] == pytest.approx(0.03, abs=1e-9)
    assert max(f["first_order_delay"]["nrmse"]) < 0.01


def test_fit_recovers_velocity_clamp():
    tr = synth(R.rate_limited_p(80.0, 0.15), 0.02, v=0.18, T=0.08 / 0.18)
    f = R.fit_models([tr], delays=np.array([0.0, 0.02, 0.04]), taus=np.array([0.05, 0.1]),
                     kps=np.array([20.0, 80.0, 150.0]), vsats=np.array([0.12, 0.15, 0.18, 1.0]))
    assert f["rate_limited_p_delay"]["vsat"] == pytest.approx(0.15)
    m = R.trial_metrics(tr)
    assert m["peak_velocity_fd"] == pytest.approx(0.15, abs=0.005)


def test_verdict_rules():
    fast = [R.trial_metrics(synth(R.first_order(0.02), 0.02, v=0.03, T=2.0))]
    fits = {"first_order_delay": {"tau": 0.02, "nrmse": [0.01]}}
    assert R.tau_verdict(fast, fits)["label"] == "SUBSTANTIALLY FASTER"
    sim = [R.trial_metrics(synth(R.first_order(0.45), 0.0, v=0.03, T=2.0))]
    v = R.tau_verdict(sim, {"first_order_delay": {"tau": 0.45, "nrmse": [0.01]}})
    assert v["label"] == "CONSISTENT WITH 0.45 S LAG" and v["hypothesis"] == "SUPPORTED"


def test_compare_identical_is_zero():
    a = synth(R.first_order(0.1), 0.02)
    c = R.compare_traces(a, a)
    assert c["traj_rmse"] < 1e-9 and abs(c["t50_err"]) < 1e-9


# ---- m17 plan caps ----------------------------------------------------------------------------

@pytest.mark.parametrize("prof,modes", [(k, v["modes"]) for k, v in M17.PROFILES.items() if not v.get("probe")])
def test_every_registered_plan_is_within_caps(prof, modes):
    for mode in modes:
        for d in (1, -1):
            s = M17.validate_plan(prof, mode, d, 0.30, clamp_probe=False)
            assert s["v_max_commanded"] <= M17.V_CAP + 1e-6
            assert s["delta"] <= M17.MAX_DELTA + 1e-9
            lo, hi = s["envelope"]
            assert lo >= M17.ENVELOPE[0] and hi <= M17.ENVELOPE[1]


def test_probe_needs_flag_and_is_capped():
    with pytest.raises(M17.PlanError):
        M17.validate_plan("L6", "T", 1, 0.30, clamp_probe=False)
    s = M17.validate_plan("L6", "T", 1, 0.30, clamp_probe=True)
    assert s["v_max_commanded"] <= M17.V_CAP_PROBE + 1e-6
    # the probe flag does not lift the cap for other profiles
    M17.PROFILES["LZ"] = {"kind": "ramp", "v": 0.17, "T": 0.5, "modes": "T", "set": "x"}
    try:
        with pytest.raises(M17.PlanError):
            M17.validate_plan("LZ", "T", 1, 0.30, clamp_probe=True)
    finally:
        del M17.PROFILES["LZ"]


def test_unregistered_mode_and_envelope_refused():
    with pytest.raises(M17.PlanError):
        M17.validate_plan("L2", "S", 1, 0.30, clamp_probe=False)
    with pytest.raises(M17.PlanError):
        M17.validate_plan("L3", "T", 1, 0.45, clamp_probe=False)   # 0.45 + 0.12 > 0.50
    with pytest.raises(M17.PlanError):
        M17.validate_plan("L3", "T", -1, 0.20, clamp_probe=False)  # 0.20 - 0.12 < 0.15


def test_stream_mode_samples_ramp():
    msgs, knots = M17.build_messages("L1", "S", 1, 0.30)
    assert len(msgs) == 60 and all(len(m["points"]) == 1 for m in msgs)
    assert msgs[-1]["points"][0][1] == pytest.approx(0.36)
    msgs, _ = M17.build_messages("L3", "V", -1, 0.30)
    pts = msgs[0]["points"]
    assert pts[0][2] == pytest.approx(-0.08) and pts[-1][2] == 0.0


def test_dry_run_imports_no_ros(capsys):
    assert M17.main(["--profile", "L1", "--dry-run"]) == 0
    assert "publishes NOTHING" in capsys.readouterr().out
