# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`hsrlab.sim2real.safety`.

Several of these are written directly from the numbers recorded on the robot on 2026-10-09
(`the lab hardware record` §9-§11), so they are not only logic tests -- they check that the
layer behaves correctly *on the data that was actually measured*:

* the four measured stall peaks (-8.09, -7.90, -7.80, -7.99 N*m) against the 8 N*m abort;
* the measured settled span steps (p95 0.0393 mm raw -> 0.0235 mm rescaled) against the
  0.2 mm gate, which is where the "~8.5x margin" in §10.3 comes from;
* the pre-settle 0.7 mm/step transient, which must NOT read as a held grasp;
* HSR-C's ``arm_roll`` window, which is NARROWED 0.17 rad at each end against HSR-B's about
  an unchanged midpoint (§2, which corrects an earlier "rotated, span identical" claim) --
  so an HSR-B-trained policy overshoots at both ends and the clamp is what catches it.

No ROS, no numpy, no simulator. That is deliberate: a threshold that can only be exercised
by standing in front of the robot is a threshold nobody checks.
"""

from __future__ import annotations

import os
import sys

import pytest

_SIM2REAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SIM2REAL not in sys.path:
    sys.path.insert(0, _SIM2REAL)

import obs_layout as OL  # noqa: E402
import safety as S  # noqa: E402

#: The four ``hand_motor_joint`` peaks measured over four closes, N*m (§10.2). Negative as
#: reported. The largest exceeds the 8.0 threshold and the other three sit within 0.2 N*m of
#: it, which is the whole reason :func:`safety.effort_abort` has a transient-suppression
#: argument: an unscoped 8 N*m abort would fire on a normal close.
MEASURED_STALL_PEAKS = (-8.09, -7.90, -7.80, -7.99)

#: Settled step-to-step |d span| while holding the 35 mm cube, metres (§10.3, t > 4.5 s).
MEASURED_SETTLED_STEP_MEDIAN_M = 0.0
MEASURED_SETTLED_STEP_P95_M = 0.0393e-3
MEASURED_SETTLED_STEP_MAX_M = 0.0554e-3

#: Worst observed step in the first ~3 s after the close command, metres (§10.3).
MEASURED_TRANSIENT_STEP_M = 0.7e-3


# ---------------------------------------------------------------------------
# The constants, and where they come from
# ---------------------------------------------------------------------------


def test_the_effort_ceiling_is_the_measured_stall_not_the_urdfs_100_nm():
    assert S.HAND_MOTOR_EFFORT_ABORT_NM == 8.0
    # The URDF's 100 N*m is 12x the realised value; the simulation's 226-926 N contact
    # forces are 7-20x what this hand can produce. Neither may leak in here.
    assert S.HAND_MOTOR_EFFORT_ABORT_NM < 10.0


def test_the_settling_delay_is_the_measured_four_seconds():
    assert S.GRIPPER_SETTLE_S == 4.0


def test_the_joint_state_rate_is_the_measured_one_not_a_round_100():
    assert S.JOINT_STATES_NOMINAL_HZ == pytest.approx(100.3)


def test_the_hsr_c_limits_are_hsr_cs_and_not_hsr_bs():
    """``arm_roll`` is NARROWED, not rotated -- the correction recorded in §2.

    An earlier draft of that section said the span was unchanged and the window merely
    rotated 9.74 degrees. Both halves were wrong, and they were caught by a test written to
    pin the claim; this is that test, restated on this side of the code. HSR-B spans
    5.93 rad, HSR-C 5.59 rad, with 0.17 rad pulled in at EACH end about an unchanged
    midpoint of +0.875 rad.
    """
    assert S.HSR_C_JOINT_LIMITS["arm_roll_joint"] == (-1.92, 3.67)
    assert S.HSR_C_JOINT_LIMITS["wrist_flex_joint"] == (-1.75, 1.22)
    lo, hi = S.HSR_C_JOINT_LIMITS["arm_roll_joint"]
    assert hi - lo == pytest.approx(5.59, abs=1e-9)
    assert (hi + lo) / 2.0 == pytest.approx(0.875, abs=1e-9)   # HSR-B's midpoint, unchanged
    # So a SPAN check does catch it; a midpoint or symmetry check does not. The weaker guard
    # is the one to distrust.
    assert hi - lo < 3.84 - (-2.09)


def test_hsr_c_travel_is_a_strict_subset_of_hsr_bs_on_every_arm_joint():
    """§2, verified: so an HSR-B-trained policy can only ever OVERSHOOT, never under-explore.

    That is the safer of the two failure modes and it is exactly what a clamp catches, which
    is why :func:`safety.clamp_arm_positions` is sufficient protection on the command path
    rather than merely a backstop.
    """
    hsr_b = {
        "arm_lift_joint": (0.0, 0.69),
        "arm_flex_joint": (-2.62, 0.0),
        "arm_roll_joint": (-2.09, 3.84),
        "wrist_flex_joint": (-1.92, 1.22),
        "wrist_roll_joint": (-1.92, 3.67),
        "hand_motor_joint": (-0.798, 1.24),
    }
    for joint, (b_lo, b_hi) in hsr_b.items():
        c_lo, c_hi = S.HSR_C_JOINT_LIMITS[joint]
        assert b_lo <= c_lo and c_hi <= b_hi, joint


def test_the_default_base_envelope_is_the_measured_trial_one_not_the_hardware_ceiling():
    assert S.BASE_VELOCITY_LIMIT_TRIAL == (0.2, 0.2, 0.3)
    assert S.BASE_VELOCITY_LIMIT_HARDWARE == (0.9256, 0.9256, 1.8)
    # The default clamp must be the one with measured stopping behaviour.
    import inspect

    default = inspect.signature(S.clamp_base_velocity).parameters["limits"].default
    assert default == S.BASE_VELOCITY_LIMIT_TRIAL


def test_the_arm_chain_order_agrees_with_obs_layout():
    assert S.ARM_CHAIN_JOINTS == OL.ARM_CHAIN_JOINTS
    assert all(j in S.HSR_C_JOINT_LIMITS for j in OL.ARM_CHAIN_JOINTS)


# ---------------------------------------------------------------------------
# Clamping
# ---------------------------------------------------------------------------


def test_clamp_joint_clamps_both_ends_and_passes_an_interior_value_through():
    assert S.clamp_joint("arm_lift_joint", -1.0) == 0.0
    assert S.clamp_joint("arm_lift_joint", 2.0) == 0.69
    assert S.clamp_joint("arm_lift_joint", 0.3) == pytest.approx(0.3)


def test_clamp_joint_refuses_an_unknown_joint_instead_of_passing_it_through():
    with pytest.raises(KeyError):
        S.clamp_joint("elbow_joint", 0.0)


def test_an_hsr_b_trained_command_past_hsr_cs_arm_roll_limit_is_clamped():
    """This is the failure mode the HSR-C table exists for, in one assertion.

    A policy trained against HSR-B's (-2.09, 3.84) can saturate its action and ask for
    3.84 rad. HSR-C's upper limit is 3.67. 0.17 rad = 9.74 degrees.
    """
    assert S.clamp_joint("arm_roll_joint", 3.84) == 3.67
    assert S.clamp_joint("arm_roll_joint", -2.09) == -1.92


def test_clamp_arm_positions_preserves_order_and_length():
    out = S.clamp_arm_positions([5.0, 5.0, 5.0, 5.0, 5.0])
    assert out == (0.69, 0.0, 3.67, 1.22, 3.67)
    assert len(out) == len(OL.ARM_CHAIN_JOINTS)


def test_clamp_arm_positions_refuses_a_wrong_width_command():
    with pytest.raises(ValueError):
        S.clamp_arm_positions([0.0, 0.0, 0.0])


def test_clamp_base_velocity_is_symmetric_and_per_axis():
    assert S.clamp_base_velocity(5.0, -5.0, 5.0) == (0.2, -0.2, 0.3)
    assert S.clamp_base_velocity(0.1, -0.1, 0.2) == pytest.approx((0.1, -0.1, 0.2))


def test_the_hardware_ceiling_can_be_requested_explicitly():
    assert S.clamp_base_velocity(5.0, 0.0, 0.0, S.BASE_VELOCITY_LIMIT_HARDWARE) == (0.9256, 0.0, 0.0)


# ---------------------------------------------------------------------------
# The effort abort, against the measured peaks
# ---------------------------------------------------------------------------


def test_sustained_grasp_torque_never_trips_the_abort():
    """Once stalled, sustained motor torque collapses to under 0.4 N*m (§10.2)."""
    for value in (0.384, -0.325, 1.5, -1.5):
        assert S.effort_abort(value) is None


def test_every_measured_stall_peak_would_abort_if_not_time_scoped():
    """The largest of the four measured peaks exceeds 8.0 N*m; the check is sign-agnostic.

    This is not a bug in the threshold: 8.09 N*m is the most this hand was ever observed to
    produce, so a higher threshold would never fire at all. It is why the abort is scoped to
    exclude the closing transient.
    """
    exceeded = [p for p in MEASURED_STALL_PEAKS if S.effort_abort(p) is not None]
    assert [round(p, 2) for p in exceeded] == [-8.09]
    # And the other three sit within 0.2 N*m of the threshold, which is why 8.0 N*m cannot be
    # applied during the closing transient and still allow a normal grasp.
    assert all(abs(p) > 7.7 for p in MEASURED_STALL_PEAKS)


def test_the_closing_transient_suppresses_the_abort_and_settling_restores_it():
    peak = -8.09
    assert S.effort_abort(peak, seconds_since_close_command=0.7) is None    # grips
    assert S.effort_abort(peak, seconds_since_close_command=2.4) is None    # springs bottom out
    assert S.effort_abort(peak, seconds_since_close_command=3.9) is None
    reason = S.effort_abort(peak, seconds_since_close_command=4.1)
    assert reason is not None and "8.09" in reason and "stall ceiling" in reason


def test_the_abort_is_sign_agnostic():
    assert S.effort_abort(9.0) is not None
    assert S.effort_abort(-9.0) is not None


def test_the_abort_reason_cites_the_measurement_so_the_operator_can_act_on_it():
    reason = S.effort_abort(12.0)
    assert "hand_motor_joint" in reason
    assert "stall ceiling" in reason and "-8.09" in reason  # the measurement, not a doc path


# ---------------------------------------------------------------------------
# Bumpers
# ---------------------------------------------------------------------------


def test_bumper_abort_reports_which_bumper():
    assert S.bumper_abort(False, False) is None
    assert "front" in S.bumper_abort(True, False)
    assert "back" in S.bumper_abort(False, True)
    both = S.bumper_abort(True, True)
    assert "front" in both and "back" in both


# ---------------------------------------------------------------------------
# Staleness
# ---------------------------------------------------------------------------


def test_never_having_received_a_message_is_stale_and_blames_dds_first():
    reason = S.is_stale(100.0, None)
    assert reason is not None and "CYCLONEDDS_URI" in reason


def test_a_fresh_message_is_not_stale_and_an_old_one_is():
    assert S.is_stale(100.0, 99.95) is None                     # 50 ms, within the 100 ms timeout
    assert S.is_stale(100.0, 99.9) is None                      # exactly at the timeout
    assert S.is_stale(100.0, 99.8) is not None                  # 200 ms


def test_the_watchdog_timeout_exceeds_the_measured_command_latency():
    """A stop command issued on expiry has to be able to reach the wheels."""
    assert S.JOINT_STATES_STALE_S > S.COMMAND_TO_MOTION_LATENCY_S
    assert S.JOINT_STATES_STALE_S >= 10.0 / S.JOINT_STATES_NOMINAL_HZ


# ---------------------------------------------------------------------------
# The span gate, against the measured hold
# ---------------------------------------------------------------------------


def test_the_rescale_reproduces_the_measured_p95():
    """§10.3: raw p95 0.0393 mm at 100.3 Hz rescales to 0.0235 mm per 60 Hz step."""
    assert S.rescale_span_step(MEASURED_SETTLED_STEP_P95_M) == pytest.approx(0.0235e-3, abs=1e-7)


def test_the_measured_margin_on_the_gate_is_about_eight_and_a_half_times():
    margin = S.SPAN_STALL_EPS / S.rescale_span_step(MEASURED_SETTLED_STEP_P95_M)
    assert margin == pytest.approx(8.5, abs=0.2)


def test_rescale_rejects_a_non_positive_rate():
    with pytest.raises(ValueError):
        S.rescale_span_step(1e-4, source_hz=0.0)


def test_a_settled_hold_reads_as_still_at_every_measured_statistic():
    span = 0.050
    for step in (MEASURED_SETTLED_STEP_MEDIAN_M, MEASURED_SETTLED_STEP_P95_M, MEASURED_SETTLED_STEP_MAX_M):
        assert S.span_still(span, span - step, seconds_since_close_command=4.6) is True


def test_the_pre_settle_transient_does_not_read_as_a_held_grasp():
    """0.7 mm per step is 3.5x the threshold, and it happens for the first ~3 s (§10.3)."""
    assert S.span_still(0.050, 0.050 - MEASURED_TRANSIENT_STEP_M, seconds_since_close_command=1.0) is False


def test_a_quiet_span_before_settling_is_still_refused():
    """The gate flickers during settling -- 91.8-98.4 % of steps pass by accident -- so the
    time condition is load-bearing, not belt-and-braces."""
    span = 0.050
    quiet = span - MEASURED_SETTLED_STEP_MEDIAN_M
    assert S.span_still(span, quiet, seconds_since_close_command=1.5) is False
    assert S.span_still(span, quiet, seconds_since_close_command=3.9) is False
    assert S.span_still(span, quiet, seconds_since_close_command=4.0) is True


def test_no_previous_sample_and_no_close_command_are_both_not_still():
    assert S.span_still(0.05, None, 5.0) is False
    assert S.span_still(0.05, 0.05, None) is False


# ---------------------------------------------------------------------------
# The aggregate
# ---------------------------------------------------------------------------


def test_a_clean_state_is_ok():
    verdict = S.evaluate(now_s=100.0, last_joint_state_s=99.99, hand_motor_effort_nm=-0.3)
    assert verdict.ok and verdict.aborts == ()


def test_every_reason_is_reported_not_just_the_first():
    verdict = S.evaluate(
        now_s=100.0,
        last_joint_state_s=99.0,       # stale
        hand_motor_effort_nm=-12.0,    # over the ceiling
        seconds_since_close_command=None,
        bumper_front=True,             # and a collision
    )
    assert not verdict.ok
    assert len(verdict.aborts) == 3
    joined = " ".join(verdict.aborts)
    assert "stale" in joined and "hand_motor_joint" in joined and "bumper" in joined


def test_the_verdict_is_immutable_so_it_can_be_logged_as_the_record():
    verdict = S.evaluate(now_s=100.0, last_joint_state_s=100.0, hand_motor_effort_nm=0.0)
    with pytest.raises(Exception):
        verdict.aborts = ("tampered",)  # type: ignore[misc]


def test_the_settled_grip_threshold_is_rate_independent_as_a_speed():
    """N23: the per-step threshold means different things at different control rates.

    `SPAN_STALL_EPS` is 0.2 mm per **control step** -- 12 mm/s at 60 Hz, 6 mm/s at 30 Hz. The
    simulation hit exactly this when the 30 Hz arms had to convert it to stop the release gate
    becoming twice as strict (internal note sim_to_real_critical_path 0h, 0s). The deployment contract
    needs the same conversion, because the planned rate is now 30 Hz.
    """
    assert S.SPAN_STALL_SPEED_M_PER_S == pytest.approx(0.012, abs=1e-9)
    # At 60 Hz the derivation must return the committed constant EXACTLY, or every published
    # figure measured against it is restated.
    assert S.span_stall_eps(60.0) == pytest.approx(S.SPAN_STALL_EPS, abs=1e-12)
    # At the deployment rate it doubles, holding the speed fixed.
    assert S.span_stall_eps(30.0) == pytest.approx(2.0 * S.SPAN_STALL_EPS, abs=1e-12)
    assert S.span_stall_eps() == pytest.approx(S.span_stall_eps(S.DEPLOYMENT_POLICY_HZ))
    # The speed is DERIVED from the per-step constant so the two cannot drift apart.
    assert S.SPAN_STALL_SPEED_M_PER_S == pytest.approx(S.SPAN_STALL_EPS * S.POLICY_HZ, abs=1e-12)
    with pytest.raises(ValueError):
        S.span_stall_eps(0.0)


def test_the_deployment_rate_is_recorded_and_differs_from_the_published_one():
    """0s moved the planned deployment rate to 30 Hz; POLICY_HZ stays at the published 60.

    Pinned because the gap between them is load-bearing: anything computing a per-step threshold
    for the DEPLOYED policy must use the deployment rate, and anything quoting a published figure
    must use 60. A single constant cannot serve both, which is how N23 happened.
    """
    assert S.POLICY_HZ == 60.0
    assert S.DEPLOYMENT_POLICY_HZ == 30.0
    assert S.DEPLOYMENT_POLICY_HZ != S.POLICY_HZ
