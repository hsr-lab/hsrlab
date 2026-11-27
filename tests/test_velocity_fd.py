"""ACHIEVED velocity from displacement (control-step finite difference of joint_pos) vs PhysX joint_vel.

Pure python, no Isaac Sim: ``hsrlab.validation.task_checks`` is loaded straight from its file.
``velocity_verdict`` judges the FD figure; PhysX ``joint_vel`` is a diagnostic only
(the internal DEV02-CHAT plan, Outcome: M SUPPORTED).
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location(
    "task_checks", ROOT / "source" / "hsrlab" / "hsrlab" / "validation" / "task_checks.py")
tc = importlib.util.module_from_spec(_spec)
sys.modules["task_checks"] = tc
_spec.loader.exec_module(tc)

DT = 1.0 / 60.0
LIM = 0.2  # arm_lift_joint m/s


def _verdict_from(acc, cmd=0.1, k=0, env=0, profile_limit=True):
    return tc.velocity_verdict(acc.fd_peak[env][k], cmd, LIM, 0.05, acc.fd_over[env][k], acc.fd_over_contact[env][k],
                               profile_limit, physx_peak=acc.px_peak[env][k], physx_over_steps=acc.px_over[env][k],
                               physx_over_steps_in_contact=acc.px_over_contact[env][k])


# ------------------------------------------------------------------ 1. PhysX spike, displacement within limit
def test_physx_spike_with_fd_within_limit_passes_with_diagnostic():
    acc = tc.FDVelocityAccumulator(1, [LIM], DT)
    q = 0.30
    for t in range(20):
        q += 0.1 * DT                                     # 0.1 m/s = 0.5 x limit of real motion
        qd = 0.24 if t in (10, 11, 12) else 0.1           # PhysX reports 1.20 x limit on 3 steps
        acc.update([[q]], [[qd]], [True], contact=[t >= 5])
    assert acc.fd_peak[0][0] == pytest.approx(0.1, rel=1e-6)
    assert acc.fd_over[0][0] == 0 and acc.px_over[0][0] == 3 and acc.px_over_contact[0][0] == 3
    st, msg, info = _verdict_from(acc)
    assert st == tc.PASS
    d = info["diagnostic"]
    assert d.startswith("DIAGNOSTIC: PhysX joint_vel spike (1.20×limit, 3 steps, 100% in contact)")
    assert d.endswith("displacement speed within limit")
    assert "PhysX joint_vel peak 0.240" in msg


def test_physx_alone_never_warns_or_fails_even_out_of_contact():
    st, _, info = tc.velocity_verdict(0.15, 0.15, LIM, physx_peak=5.0, physx_over_steps=40,
                                      physx_over_steps_in_contact=0)
    assert st == tc.PASS and info["diagnostic"] and "0% in contact" in info["diagnostic"]


# ------------------------------------------------------------------ 2. displacement overspeed
def _fd_over_run(contact_steps):
    acc = tc.FDVelocityAccumulator(1, [LIM], DT)
    q = 0.0
    for t in range(10):
        q += (0.3 if 3 <= t < 7 else 0.1) * DT           # 4 steps at 1.5 x limit
        acc.update([[q]], [[0.1]], [True], contact=[t in contact_steps])
    return acc


def test_fd_overspeed_out_of_contact_fails():
    acc = _fd_over_run(contact_steps=())
    assert acc.fd_over[0][0] == 4 and acc.fd_run_max[0][0] == 4 and acc.fd_peak[0][0] == pytest.approx(0.3)
    st, msg, info = _verdict_from(acc)
    assert st == tc.FAIL and "ACHIEVED displacement overspeed not explained by contact" in msg
    assert info["diagnostic"] is None                  # PhysX within the cap
    # non-profile limit: FAIL -> WARN
    st, msg, _ = _verdict_from(acc, cmd=None, profile_limit=False)
    assert st == tc.WARN and "no profile limit" in msg


def test_fd_overspeed_in_contact_warns():
    acc = _fd_over_run(contact_steps=range(10))
    st, msg, _ = _verdict_from(acc)
    assert st == tc.WARN and "contact-induced displacement overspeed, not commanded" in msg


def test_commanded_overspeed_still_fails():
    acc = _fd_over_run(contact_steps=range(10))
    st, msg, _ = _verdict_from(acc, cmd=0.5)
    assert st == tc.FAIL and "COMMANDED exceeds" in msg


def test_no_diagnostic_when_fd_itself_is_over():
    acc = tc.FDVelocityAccumulator(1, [LIM], DT)
    q = 0.0
    for _ in range(5):
        q += 0.3 * DT
        acc.update([[q]], [[0.3]], [True], contact=[True])
    st, _, info = _verdict_from(acc)
    assert st == tc.WARN and info["diagnostic"] is None


# ------------------------------------------------------------------ 3. both within
def test_both_within_limit_pass():
    acc = tc.FDVelocityAccumulator(1, [LIM], DT)
    q = 0.0
    for _ in range(10):
        q += 0.205 * DT                                  # within the 5 % tolerance
        acc.update([[q]], [[0.205]], [True])
    st, _, info = _verdict_from(acc)
    assert st == tc.PASS and info["diagnostic"] is None and acc.px_over[0][0] == 0 and acc.fd_over[0][0] == 0


# ------------------------------------------------------------------ 4. no previous sample
def test_first_recorded_step_has_no_fd():
    acc = tc.FDVelocityAccumulator(2, [LIM, 1.2], DT)
    out = acc.update([[0.5, -1.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]], [True, True])
    assert out == [[None, None], [None, None]]
    assert acc.fd_samples == [[0, 0], [0, 0]] and acc.fd_peak == [[0.0, 0.0], [0.0, 0.0]]
    out = acc.update([[0.5 + 0.1 * DT, -1.0], [0.0, 0.0]], [[0.0, 0.0], [0.0, 0.0]], [True, True])
    assert out[0][0] == pytest.approx(0.1) and out[0][1] == 0.0 and acc.fd_samples[0] == [1, 1]


def test_step_after_non_live_step_has_no_fd():
    acc = tc.FDVelocityAccumulator(1, [LIM], DT)
    acc.update([[0.0]], [[0.0]], [True])
    acc.update([[0.3]], [[9.9]], [False])                # not scored: no PhysX stats, no FD, sample dropped
    assert acc.px_peak[0][0] == 0.0
    out = acc.update([[0.6]], [[0.0]], [True])           # 0.3 m in one step vs a stale sample: must not count
    assert out == [[None]] and acc.fd_samples[0][0] == 0


# ------------------------------------------------------------------ 5. reset boundary
def test_reset_boundary_gives_no_false_spike():
    acc = tc.FDVelocityAccumulator(1, [LIM], DT)
    q = 0.40
    for _ in range(5):
        q += 0.1 * DT
        acc.update([[q]], [[0.1]], [True])
    # done step: the env auto-reset inside step(); its state is the next episode's (q jumps back to 0)
    out = acc.update([[0.0]], [[0.0]], [True], reset=[True])
    assert out == [[None]]
    out = acc.update([[0.1 * DT]], [[0.1]], [True])      # first step of the new episode: no previous sample
    assert out == [[None]]
    out = acc.update([[0.2 * DT]], [[0.1]], [True])
    assert out[0][0] == pytest.approx(0.1)
    assert acc.fd_over[0][0] == 0 and acc.fd_peak[0][0] == pytest.approx(0.1)


def test_reset_clears_the_over_run():
    acc = tc.FDVelocityAccumulator(1, [LIM], DT)
    for q in (0.0, 0.01, 0.02):                          # 0.6 m/s steps: 2 over in a row
        acc.update([[q]], [[0.0]], [True])
    acc.update([[0.0]], [[0.0]], [False], reset=[True])
    for q in (0.0, 0.01):
        acc.update([[q]], [[0.0]], [True])
    assert acc.fd_over[0][0] == 3 and acc.fd_run_max[0][0] == 2


def test_dt_and_limits_validation():
    with pytest.raises(ValueError):
        tc.FDVelocityAccumulator(1, [LIM], 0.0)
    acc = tc.FDVelocityAccumulator(1, [None, float("inf")], DT)
    acc.update([[0.0, 0.0]], [[50.0, 50.0]], [True])
    acc.update([[1.0, 1.0]], [[50.0, 50.0]], [True])
    assert acc.fd_over == [[0, 0]] and acc.px_over == [[0, 0]]
