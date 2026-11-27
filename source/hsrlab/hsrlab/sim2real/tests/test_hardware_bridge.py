# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0

"""Tests for :mod:`hsrlab.sim2real.hardware_bridge`.

WHY THIS FILE WAS WRITTEN ON 2026-10-26, and why its absence was a problem.

The user chose the **modular** deployment path: a scripted base, a scripted place, and the
frozen target-free ``pi_arm`` policy doing the pick. Every one of those three pieces reaches
the robot through ``hardware_bridge.py``. That module is 69 KB and, until this file, had no
tests at all -- while its two ROS-free siblings, ``obs_layout`` (19 KB) and ``safety``
(26 KB), each had one. The untested module is the one that publishes commands.

So these tests are scoped to the properties that, if broken, move the real arm to the wrong
place while every shape and width check still passes:

* **the decode table is HSR-B's and the clamp table is HSR-C's**, and they are not the same
  table doing one job. A frozen checkpoint's action unit is an affine map onto the limits
  present at *training* time; decoding it against the deployment robot's narrower limits
  rescales every target into a smooth, plausible, wrong trajectory.
* **the EMA carries the post-clamp target**, so the filter cannot wind up toward a position
  the robot cannot reach.
* **the 23-D pick-only layout never asks for a place target.** This is the property that
  makes the modular path deployable at all, and it is asserted here with an estimator that
  *raises* if the target is requested, rather than one that quietly returns a number.
* **nothing substitutes a zero for a missing scene estimate.** A zero object position is a
  policy reaching confidently for the origin of its own base frame, which looks like
  plausible motion on video.
* **the two independent gripper calibrations agree.** The command the bridge forms for the
  50 mm task cube is the command the grasp detector's thresholds were measured at. Nothing
  in the module enforces that today; it is a coincidence of two measurements taken a day
  apart, and if either constant moves, the detector silently no longer applies to the
  command actually sent.

No ROS, no simulator, no robot. ``rclpy`` is imported lazily inside
``HardwareBridge.start``, so everything below this line is reachable on a laptop -- which is
the point: a command path that can only be exercised by standing in front of the robot is a
command path nobody checks.
"""

from __future__ import annotations

import os
import sys

import pytest

_SIM2REAL = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _SIM2REAL not in sys.path:
    sys.path.insert(0, _SIM2REAL)

import hardware_bridge as HB  # noqa: E402
import interface as IF  # noqa: E402
import obs_layout as OL  # noqa: E402
import safety as S  # noqa: E402


# ---------------------------------------------------------------------------
# What the robot measured, restated so a drifting constant fails a test
# ---------------------------------------------------------------------------

#: ``command_distance`` -> operator-read pad gap, metres. Six commands, one empty hand,
#: 2026-10-15 (internal file m5_command_distance.py (not released), an internal data folder (2026-10-15)).
#: The first two are the mechanical floor and are excluded from the fit; the other four are
#: what :data:`hardware_bridge.COMMAND_GAP_SCALE` was fitted to.
MEASURED_COMMAND_TO_GAP_M = {
    0.000: 0.033,
    0.030: 0.033,
    0.040: 0.047,
    0.050: 0.060,
    0.060: 0.070,
    0.072: 0.083,
}

#: Worst residual the fit is claimed to achieve over its four responsive points, metres.
#: The module's docstring says "1.11 mm"; the actual worst point (command 0.050) is
#: 1.115 mm, so the tolerance here is the unrounded value. Checked, not loosened to pass.
CLAIMED_WORST_RESIDUAL_M = 1.116e-3

#: The command the grasp detector's thresholds were measured at, 2026-10-16
#: (internal file m6_grasp_detector.py (not released)). A real 45 mm pad gap on the 50 mm cube.
GRASP_DETECTOR_COMMAND_M = 0.0375

#: The task cube, metres. §10.3.
TASK_CUBE_WIDTH_M = 0.050

#: Spring positions, rad, holding the cube and closing on nothing, at the detector's
#: command (§10.2 / the 8-close sweep). Keyed as ``/joint_states`` names them.
MEASURED_SPRINGS_GRASPING = {
    "hand_l_spring_proximal_joint": 0.79639,
    "hand_r_spring_proximal_joint": 0.81783,
}
MEASURED_SPRINGS_EMPTY = {
    "hand_l_spring_proximal_joint": 0.57195,
    "hand_r_spring_proximal_joint": 0.56978,
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


class _StubEstimator:
    """A scene estimate with known values, for assembly tests.

    ``target`` defaults to ``None``, which makes :meth:`target_position_base` *raise*. That
    is deliberate and is the whole point of the 23-D test: a stub that returned a number
    would pass whether or not the pick-only path asks for a target.
    """

    def __init__(self, obj=(0.60, 0.05, 0.70), palm=(0.50, 0.02, 0.75), target=None):
        self._obj, self._palm, self._target = obj, palm, target
        self.target_requested = False

    def object_position_base(self):
        return self._obj

    def palm_position_base(self):
        return self._palm

    def target_position_base(self):
        self.target_requested = True
        if self._target is None:
            raise AssertionError(
                "target_position_base() was called while assembling a layout that has no "
                "target term. That is the modular path's load-bearing property."
            )
        return self._target


def _ready_state(**overrides):
    """A :class:`RobotState` with everything :func:`build_observation` requires."""
    kwargs = dict(
        arm_position=(0.30, -0.80, 0.10, -1.20, 0.05),
        arm_velocity=(0.01, -0.02, 0.0, 0.03, 0.0),
        fingertip_distance_m=-0.056,
        last_joint_state_s=1.0,
    )
    kwargs.update(overrides)
    return HB.RobotState(**kwargs)


def _calibrated_gripper():
    """A gripper calibration with the span offset supplied, so assembly can proceed.

    The value is arbitrary and is NOT a calibration: it exists so that tests of *other*
    terms are not blocked by the span refusal. Tests of the refusal itself use the default.
    """
    return HB.GripperCalibration(object_width_m=TASK_CUBE_WIDTH_M, span_offset_m=0.13)


# ---------------------------------------------------------------------------
# CYCLONEDDS_URI -- the silent failure
# ---------------------------------------------------------------------------


def test_missing_cyclonedds_uri_refuses_rather_than_discovering_nothing():
    with pytest.raises(RuntimeError, match="CYCLONEDDS_URI"):
        HB.require_cyclonedds_uri({})


def test_empty_and_whitespace_cyclonedds_uri_are_both_refused():
    # Whitespace matters: `export CYCLONEDDS_URI=` followed by a stray space is a real way
    # to arrive at a silent no-discovery robot.
    for value in ("", "   ", "\t\n"):
        with pytest.raises(RuntimeError):
            HB.require_cyclonedds_uri({"CYCLONEDDS_URI": value})


def test_the_refusal_message_carries_the_export_line_the_operator_needs():
    with pytest.raises(RuntimeError) as excinfo:
        HB.require_cyclonedds_uri({})
    assert HB.CYCLONEDDS_URI_PATH in str(excinfo.value)


def test_a_set_uri_is_returned_even_when_the_file_is_absent_on_this_host():
    # The profile may only resolve inside the robot container, so a missing file warns and
    # continues. Returning it is correct; refusing would make the bridge unusable off-robot.
    assert HB.require_cyclonedds_uri({"CYCLONEDDS_URI": "/no/such/profile.xml"}) == "/no/such/profile.xml"


# ---------------------------------------------------------------------------
# Topics -- the names that were NOT captured
# ---------------------------------------------------------------------------


def test_bumper_topics_have_no_invented_default():
    # A guessed name produces a subscription that never fires, which is indistinguishable
    # from "no collision has occurred" and would make the abort decorative.
    topics = HB.Topics()
    assert topics.bumper_front is None
    assert topics.bumper_back is None


def test_the_confirmed_working_topics_are_the_ones_that_drove_the_robot():
    topics = HB.Topics()
    assert topics.base_cmd_vel == "/omni_base_controller/cmd_vel"
    assert topics.joint_states == "/joint_states"
    assert topics.gripper_command == "/gripper_controller/command_distance"


# ---------------------------------------------------------------------------
# The two limit tables, which are the bug this module's comment exists to prevent
# ---------------------------------------------------------------------------


def test_the_decode_table_is_hsr_bs_limits_because_that_is_what_training_saw():
    assert HB.TRAINING_ARM_LIMITS == IF.HSR_B_SPEC.arm_limits


def test_the_decode_table_is_not_the_clamp_table():
    # Two tables, two jobs. If this ever passes by equality, one of them has been
    # "unified" and every frozen checkpoint's actions have silently changed meaning.
    clamp = tuple(S.HSR_C_JOINT_LIMITS[j] for j in OL.ARM_CHAIN_JOINTS)
    assert HB.TRAINING_ARM_LIMITS != clamp


def test_decoding_against_the_wrong_robot_would_move_arm_roll_somewhere_else():
    # arm_roll is the dangerous joint: HSR-C is narrowed 0.17 rad at EACH end about an
    # unchanged midpoint, so action 0 decodes identically on both robots and only an
    # off-centre action reveals the error. At +0.5 the two tables differ by 0.085 rad.
    roll = OL.ARM_CHAIN_JOINTS.index("arm_roll_joint")
    lo_b, hi_b = HB.TRAINING_ARM_LIMITS[roll]
    lo_c, hi_c = S.HSR_C_JOINT_LIMITS["arm_roll_joint"]

    def decode(a, lo, hi):
        return lo + 0.5 * (a + 1.0) * (hi - lo)

    assert decode(0.0, lo_b, hi_b) == pytest.approx(decode(0.0, lo_c, hi_c), abs=1e-9)
    assert decode(0.5, lo_b, hi_b) - decode(0.5, lo_c, hi_c) == pytest.approx(0.085, abs=1e-3)


# ---------------------------------------------------------------------------
# ActionDecoder
# ---------------------------------------------------------------------------


def test_decoder_refuses_an_alpha_outside_the_unit_interval():
    for bad in (-0.1, 1.1):
        with pytest.raises(ValueError, match="alpha"):
            HB.ActionDecoder(alpha=bad)


def test_decoder_refuses_a_limit_table_of_the_wrong_length():
    with pytest.raises(ValueError):
        HB.ActionDecoder(decode_limits=((0.0, 1.0), (0.0, 1.0)))


def test_decoder_refuses_to_decode_before_it_has_seen_the_arm():
    # Seeding the EMA with zeros would make the first command a ~70%-of-travel step.
    decoder = HB.ActionDecoder()
    assert not decoder.is_seeded
    assert decoder.last_arm_target is None
    with pytest.raises(RuntimeError, match="reset"):
        decoder.arm_targets((0.0, 0.0, 0.0, 0.0, 0.0))


def test_reset_refuses_a_position_vector_of_the_wrong_length():
    with pytest.raises(ValueError):
        HB.ActionDecoder().reset((0.0, 0.0))


def test_decoder_refuses_an_action_vector_of_the_wrong_length():
    decoder = HB.ActionDecoder()
    decoder.reset((0.0, -0.05, 0.0, 0.0, 0.0))
    with pytest.raises(ValueError):
        decoder.arm_targets((0.0, 0.0, 0.0))


def test_the_affine_decode_maps_minus_one_to_lower_and_plus_one_to_upper():
    # alpha = 1 bypasses the EMA so the affine map alone is under test. Each target is then
    # clamped to HSR-C, so the comparison is against the clamped expectation.
    decoder = HB.ActionDecoder(alpha=1.0)
    decoder.reset((0.0, -0.05, 0.0, 0.0, 0.0))

    at_lower = decoder.arm_targets((-1.0,) * 5)
    expected_lower = S.clamp_arm_positions(
        tuple(lo for lo, _ in HB.TRAINING_ARM_LIMITS), OL.ARM_CHAIN_JOINTS
    )
    assert at_lower == pytest.approx(expected_lower)

    decoder.reset((0.0, -0.05, 0.0, 0.0, 0.0))
    at_upper = decoder.arm_targets((1.0,) * 5)
    expected_upper = S.clamp_arm_positions(
        tuple(hi for _, hi in HB.TRAINING_ARM_LIMITS), OL.ARM_CHAIN_JOINTS
    )
    assert at_upper == pytest.approx(expected_upper)


def test_an_action_beyond_the_unit_interval_is_clamped_not_extrapolated():
    decoder = HB.ActionDecoder(alpha=1.0)
    decoder.reset((0.0, -0.05, 0.0, 0.0, 0.0))
    far = decoder.arm_targets((5.0,) * 5)
    decoder.reset((0.0, -0.05, 0.0, 0.0, 0.0))
    at_one = decoder.arm_targets((1.0,) * 5)
    assert far == pytest.approx(at_one)


def test_the_ema_moves_the_target_only_alpha_of_the_way():
    # 76.6 % of raw arm actions fall outside [-1, 1]; without this filter the commanded
    # trajectory is a square wave whose only smoothing is the arm's own mechanics.
    #
    # ORDER OF OPERATIONS, which this test pins because getting it wrong is invisible:
    # decode -> EMA -> clamp. The filter runs on the DECODED (HSR-B) value and the HSR-C
    # clamp is the LAST step. Filtering toward the already-clamped value instead would
    # make every first command toward a joint's stop 4 % shorter on arm_roll -- small,
    # smooth, and wrong in the same direction every time.
    alpha = 0.3
    start = (0.30, -0.80, 0.10, -1.20, 0.05)
    decoder = HB.ActionDecoder(alpha=alpha)
    decoder.reset(start)
    first = decoder.arm_targets((1.0,) * 5)

    decoded = tuple(hi for _, hi in HB.TRAINING_ARM_LIMITS)  # action +1 -> the decode upper
    expected = S.clamp_arm_positions(
        tuple(alpha * d + (1.0 - alpha) * q0 for d, q0 in zip(decoded, start)),
        OL.ARM_CHAIN_JOINTS,
    )
    assert first == pytest.approx(expected, abs=1e-9)

    # And the distinction is observable, not academic: on arm_roll the two orders differ.
    roll = OL.ARM_CHAIN_JOINTS.index("arm_roll_joint")
    clamped_first = S.HSR_C_JOINT_LIMITS["arm_roll_joint"][1]
    wrong_order = alpha * clamped_first + (1.0 - alpha) * start[roll]
    assert first[roll] != pytest.approx(wrong_order, abs=1e-3)


def test_the_ema_state_is_the_applied_post_clamp_target_not_the_raw_one():
    # The wind-up guard. arm_lift's decode upper is 0.69, which is also HSR-C's upper, so
    # drive a joint whose decode range EXCEEDS the clamp: arm_roll decodes to 3.84 and
    # clamps to 3.67. With alpha = 1 the stored state must be 3.67; if it were 3.84, a
    # subsequent command away from the stop would start from a position the arm never had.
    roll = OL.ARM_CHAIN_JOINTS.index("arm_roll_joint")
    decoder = HB.ActionDecoder(alpha=1.0)
    decoder.reset((0.0, -0.05, 0.0, 0.0, 0.0))
    applied = decoder.arm_targets((1.0,) * 5)
    assert applied[roll] == pytest.approx(S.HSR_C_JOINT_LIMITS["arm_roll_joint"][1])
    assert decoder.last_arm_target == applied
    assert decoder.last_arm_target[roll] < HB.TRAINING_ARM_LIMITS[roll][1]


def test_repeated_identical_actions_converge_toward_the_target_and_do_not_overshoot():
    decoder = HB.ActionDecoder(alpha=0.3)
    decoder.reset((0.0, -0.05, 0.0, 0.0, 0.0))
    lift = OL.ARM_CHAIN_JOINTS.index("arm_lift_joint")
    upper = S.HSR_C_JOINT_LIMITS["arm_lift_joint"][1]
    previous = -1.0
    for _ in range(200):
        q = decoder.arm_targets((1.0,) * 5)[lift]
        assert q >= previous - 1e-12, "the EMA must be monotone toward a constant target"
        assert q <= upper + 1e-9, "the EMA must never exceed the clamp"
        previous = q
    assert previous == pytest.approx(upper, abs=1e-3)


def test_every_decoded_target_is_inside_hsr_cs_limits_for_arbitrary_actions():
    decoder = HB.ActionDecoder()
    decoder.reset((0.0, -0.05, 0.0, 0.0, 0.0))
    for action in ((-3.0,) * 5, (3.0,) * 5, (-1.0, 1.0, -1.0, 1.0, -1.0), (0.0,) * 5):
        for name, q in zip(OL.ARM_CHAIN_JOINTS, decoder.arm_targets(action)):
            lo, hi = S.HSR_C_JOINT_LIMITS[name]
            assert lo - 1e-9 <= q <= hi + 1e-9, f"{name} left its limits at action {action}"


def test_the_gripper_threshold_is_isaac_labs_and_zero_counts_as_open():
    assert HB.ActionDecoder.gripper_open(0.0) is True
    assert HB.ActionDecoder.gripper_open(1e-9) is True
    assert HB.ActionDecoder.gripper_open(-1e-9) is False


def test_base_twist_clamps_to_the_trial_envelope_not_the_hardware_ceiling():
    # 0.2 m/s stops in 8-9 mm; 0.5 m/s stops in 44 mm, which is 73 % of the task's 6 cm
    # base window. The default must be the measured-clean envelope.
    lim_x, lim_y, lim_w = S.BASE_VELOCITY_LIMIT_TRIAL
    assert HB.ActionDecoder.base_twist(5.0, -5.0, 5.0) == pytest.approx((lim_x, -lim_y, lim_w))
    assert HB.ActionDecoder.base_twist(-5.0, 5.0, -5.0) == pytest.approx((-lim_x, lim_y, -lim_w))
    assert lim_x == 0.2, "0.5 m/s stops in 44 mm, which is 73 % of the 6 cm base window"


def test_base_twist_passes_a_command_inside_the_envelope_through_unchanged():
    assert HB.ActionDecoder.base_twist(0.1, 0.0, -0.1) == pytest.approx((0.1, 0.0, -0.1))


# ---------------------------------------------------------------------------
# GripperCalibration -- commanding, which IS measured
# ---------------------------------------------------------------------------


def test_the_command_is_not_metres_of_opening():
    # The pre-2026-10-15 bug: treating the topic as metres made a 50 mm cube's "5 mm
    # tighter" command 0.045, which is a 53.3 mm gap -- 3.3 mm WIDER than the cube.
    cal = HB.GripperCalibration(object_width_m=TASK_CUBE_WIDTH_M)
    assert cal.gap_for_command(0.045) == pytest.approx(0.0533, abs=1e-4)
    assert cal.gap_for_command(0.045) > TASK_CUBE_WIDTH_M


def test_the_fit_reproduces_the_four_responsive_measured_points():
    cal = HB.GripperCalibration()
    responsive = {c: g for c, g in MEASURED_COMMAND_TO_GAP_M.items() if c >= 0.040}
    assert len(responsive) == 4
    for command, measured_gap in responsive.items():
        residual = abs(cal.gap_for_command(command) - measured_gap)
        assert residual <= CLAIMED_WORST_RESIDUAL_M + 1e-9, (
            f"command {command} predicts {cal.gap_for_command(command):.5f} m against a measured "
            f"{measured_gap:.3f} m: residual {residual * 1000:.2f} mm exceeds the claimed "
            f"{CLAIMED_WORST_RESIDUAL_M * 1000:.2f} mm"
        )


def test_the_two_floor_points_are_excluded_from_the_fit_and_the_fit_knows_it():
    # Commands 0.000 and 0.030 both give 33 mm while the motor moves 0.226 rad: the fingers
    # meet and further closing compresses springs. A fit through them would be wrong.
    lo, _hi = HB.COMMAND_CALIBRATED_RANGE_M
    assert lo == 0.040
    assert HB.GripperCalibration().command_is_extrapolated(0.030)
    assert HB.GripperCalibration().command_is_extrapolated(0.000)


def test_command_and_gap_round_trip():
    cal = HB.GripperCalibration()
    for command in (0.040, 0.050, 0.060, 0.072):
        assert cal.command_for_gap(cal.gap_for_command(command)) == pytest.approx(command, abs=1e-12)


def test_a_close_command_needs_the_object_width_and_will_not_default():
    with pytest.raises(ValueError, match="object_width_m"):
        HB.GripperCalibration().close_command_m()


def test_the_close_command_is_five_millimetres_under_the_object_in_REAL_gap():
    cal = HB.GripperCalibration(object_width_m=TASK_CUBE_WIDTH_M)
    gap = cal.gap_for_command(cal.close_command_m())
    assert gap == pytest.approx(TASK_CUBE_WIDTH_M - cal.close_margin_m, abs=1e-6)


def test_the_task_cubes_close_command_is_the_one_the_grasp_detector_was_calibrated_at():
    # Two measurements a day apart: the ruler sweep (2026-10-15) sets the command/gap fit,
    # and the 8-close detector sweep (2026-10-16) set its thresholds at command 0.0375.
    # They agree to 0.013 mm of command. NOTHING in the module enforces that, so if either
    # constant moves, GRASP_THRESHOLD_RAD silently stops applying to the command actually
    # sent -- and the grasp gate is the thing standing between a slack grasp and a trial
    # recorded as a success.
    cal = HB.GripperCalibration(object_width_m=TASK_CUBE_WIDTH_M)
    assert cal.close_command_m() == pytest.approx(GRASP_DETECTOR_COMMAND_M, abs=2e-5)


def test_commanding_below_the_pad_gap_floor_is_permitted_because_the_object_stops_the_fingers():
    # Clamping here would silently weaken every grasp.
    cal = HB.GripperCalibration(object_width_m=0.035)
    assert cal.gap_for_command(cal.close_command_m()) < HB.PAD_GAP_FLOOR_M
    assert cal.close_command_m() >= 0.0


def test_command_for_gap_never_returns_a_negative_command():
    assert HB.GripperCalibration().command_for_gap(-1.0) == 0.0


# ---------------------------------------------------------------------------
# GripperCalibration -- reading back, which is NOT calibrated
# ---------------------------------------------------------------------------


def test_the_span_conversion_refuses_rather_than_feeding_the_policy_a_negative_gap():
    # fingertip_distance reads -56.33 mm on a 35 mm cube; the policy's span is a real
    # 0.0632-0.1432 m. A raw pass-through puts one of eight inputs ~0.12 m outside its own
    # training distribution on every step while every width check still passes.
    with pytest.raises(NotImplementedError, match="not calibrated"):
        HB.GripperCalibration().span_from_fingertip_distance(-0.05633)


def test_the_span_refusal_names_the_calibration_that_would_fix_it():
    with pytest.raises(NotImplementedError) as excinfo:
        HB.GripperCalibration().span_from_fingertip_distance(-0.05633)
    message = str(excinfo.value)
    assert "span_offset_m" in message
    # The 2026-10-15 ruler sweep did NOT fix this and the message must not imply it did:
    # against the true pad gap the relation is non-linear (scale 0.33, worst residual
    # 6.05 mm) and cannot transfer to the holding case at all.
    assert "ADDITIVE offset is the wrong model" in message


def test_an_explicitly_supplied_span_offset_is_applied():
    cal = HB.GripperCalibration(span_offset_m=0.13)
    assert cal.span_from_fingertip_distance(-0.05633) == pytest.approx(0.07367)


# ---------------------------------------------------------------------------
# The grasp gate
# ---------------------------------------------------------------------------


def test_the_measured_grasp_and_empty_closes_fall_on_the_right_sides_of_the_threshold():
    cal = HB.GripperCalibration()
    assert cal.is_grasping(MEASURED_SPRINGS_GRASPING) is True
    assert cal.is_grasping(MEASURED_SPRINGS_EMPTY) is False
    assert cal.is_grasping(MEASURED_SPRINGS_GRASPING, require_both=True) is True
    assert cal.is_grasping(MEASURED_SPRINGS_EMPTY, require_both=True) is False


def test_the_adopted_signal_is_a_spring_and_not_one_of_the_two_clamped_artefacts():
    # motor_pos and fingertip_m both show d' > 150, but their grasp-class sd is ~1e-6
    # because they sit at a LIMIT whenever the hand grips. That d' is quantisation, not
    # precision, and adopting either would be adopting a clamp as a detector.
    assert HB.GRASP_SIGNAL == "hand_r_spring_proximal_joint"
    assert "spring" in HB.GRASP_SIGNAL


def test_the_both_springs_test_catches_a_one_sided_grasp_the_single_signal_passes():
    # The cube caught by the right finger alone: the adopted single-signal test says grasp.
    one_sided = {
        "hand_l_spring_proximal_joint": MEASURED_SPRINGS_EMPTY["hand_l_spring_proximal_joint"],
        "hand_r_spring_proximal_joint": MEASURED_SPRINGS_GRASPING["hand_r_spring_proximal_joint"],
    }
    cal = HB.GripperCalibration()
    assert cal.is_grasping(one_sided) is True
    assert cal.is_grasping(one_sided, require_both=True) is False


def test_a_missing_spring_signal_is_fatal_and_does_not_read_as_not_grasping():
    # A grasp gate that silently answers False on bad input stops a trial and looks like a
    # failed grasp -- which is then written up as a hardware result.
    with pytest.raises(KeyError):
        HB.GripperCalibration().is_grasping({})
    with pytest.raises(KeyError):
        HB.GripperCalibration().is_grasping(
            {"hand_r_spring_proximal_joint": 0.8}, require_both=True
        )


def test_the_detectors_scope_is_recorded_and_names_what_it_does_not_cover():
    scope = HB.GRASP_DETECTOR_SCOPE
    for uncovered in ("partially-held", "dropped", "different object width"):
        assert uncovered in scope


# ---------------------------------------------------------------------------
# The missing scene estimate -- never a zero
# ---------------------------------------------------------------------------


def test_the_default_estimator_raises_for_every_term_rather_than_returning_zeros():
    # A zero object position is a policy reaching confidently for the origin of its own
    # base frame, which looks like plausible motion on video and is not.
    estimator = HB.UnavailableSceneEstimator()
    for method in ("object_position_base", "palm_position_base", "target_position_base"):
        with pytest.raises(NotImplementedError):
            getattr(estimator, method)()


def test_build_observation_propagates_the_missing_estimate_instead_of_fabricating_one():
    with pytest.raises(NotImplementedError):
        HB.build_observation(
            _ready_state(),
            HB.UnavailableSceneEstimator(),
            _calibrated_gripper(),
            [0.0] * 6,
            OL.PICK_ONLY_OBS_DIM,
        )


# ---------------------------------------------------------------------------
# build_observation -- preconditions
# ---------------------------------------------------------------------------


def test_assembly_refuses_before_any_joint_state_has_arrived():
    with pytest.raises(RuntimeError, match="joint_states"):
        HB.build_observation(
            HB.RobotState(), _StubEstimator(), _calibrated_gripper(), [0.0] * 6, OL.PICK_ONLY_OBS_DIM
        )


def test_assembly_refuses_when_an_arm_joint_was_absent_from_joint_states():
    # The robot publishes exactly 13 joints and they are exactly the policy's 13, so a
    # missing one means this is not the control stack that was measured.
    state = _ready_state(missing_joints=("wrist_flex_joint",))
    with pytest.raises(RuntimeError, match="wrist_flex_joint"):
        HB.build_observation(
            state, _StubEstimator(), _calibrated_gripper(), [0.0] * 6, OL.PICK_ONLY_OBS_DIM
        )


def test_assembly_refuses_before_the_fingertip_topic_has_published():
    state = _ready_state(fingertip_distance_m=None)
    with pytest.raises(RuntimeError, match="fingertip"):
        HB.build_observation(
            state, _StubEstimator(), _calibrated_gripper(), [0.0] * 6, OL.PICK_ONLY_OBS_DIM
        )


def test_assembly_refuses_an_observation_width_that_is_not_a_known_layout():
    with pytest.raises(ValueError):
        HB.build_observation(
            _ready_state(), _StubEstimator(), _calibrated_gripper(), [0.0] * 6, 31
        )


# ---------------------------------------------------------------------------
# build_observation -- the terms, and the modular path's load-bearing property
# ---------------------------------------------------------------------------


def test_the_pick_only_layout_never_asks_for_a_place_target():
    # THIS is what makes the modular path deployable: pi_arm needs no target, so the
    # scripted place owns it and no localisation has to be wired up for the pick. The stub
    # RAISES if the target is requested, so this cannot pass by returning a plausible zero.
    estimator = _StubEstimator(target=None)
    obs = HB.build_observation(
        _ready_state(), estimator, _calibrated_gripper(), [0.0] * 6, OL.PICK_ONLY_OBS_DIM
    )
    assert len(obs) == OL.PICK_ONLY_OBS_DIM == 23
    assert estimator.target_requested is False


def test_the_full_layout_does_ask_for_a_place_target():
    estimator = _StubEstimator(target=(0.70, -0.20, 0.72))
    obs = HB.build_observation(
        _ready_state(), estimator, _calibrated_gripper(), [0.0] * 6, OL.FULL_OBS_DIM
    )
    assert len(obs) == OL.FULL_OBS_DIM == 29
    assert estimator.target_requested is True


def test_joint_pos_is_relative_to_the_home_pose_and_arm_flex_is_the_only_offset():
    # Isaac Lab's joint_pos_rel subtracts the articulation's init state. Only arm_flex is
    # non-zero there, at -0.05 rad, so a bridge that forgets the offset is wrong by 0.05 rad
    # on exactly one input and looks almost right.
    measured = (0.30, -0.80, 0.10, -1.20, 0.05)
    obs = HB.build_observation(
        _ready_state(arm_position=measured), _StubEstimator(), _calibrated_gripper(), [0.0] * 6,
        OL.PICK_ONLY_OBS_DIM,
    )
    block = obs[OL.slice_of("joint_pos", OL.PICK_ONLY_OBS_DIM)]
    expected = [q - q0 for q, q0 in zip(measured, OL.ARM_HOME_POSITION)]
    assert block == pytest.approx(expected)
    flex = OL.ARM_CHAIN_JOINTS.index("arm_flex_joint")
    assert block[flex] == pytest.approx(measured[flex] + 0.05)
    assert OL.ARM_HOME_POSITION[flex] == -0.05
    assert sum(1 for q0 in OL.ARM_HOME_POSITION if q0 != 0.0) == 1


def test_joint_vel_takes_no_offset_because_the_default_velocity_is_zero():
    measured = (0.01, -0.02, 0.0, 0.03, 0.0)
    obs = HB.build_observation(
        _ready_state(arm_velocity=measured), _StubEstimator(), _calibrated_gripper(), [0.0] * 6,
        OL.PICK_ONLY_OBS_DIM,
    )
    assert obs[OL.slice_of("joint_vel", OL.PICK_ONLY_OBS_DIM)] == pytest.approx(list(measured))


def test_object_ee_offset_points_from_the_palm_to_the_object():
    # Sign error here is a policy that reaches away from the object at exactly the same
    # speed it would have reached toward it.
    obj, palm = (0.60, 0.05, 0.70), (0.50, 0.02, 0.75)
    obs = HB.build_observation(
        _ready_state(), _StubEstimator(obj=obj, palm=palm), _calibrated_gripper(), [0.0] * 6,
        OL.PICK_ONLY_OBS_DIM,
    )
    offset = obs[OL.slice_of("object_ee_offset", OL.PICK_ONLY_OBS_DIM)]
    assert offset == pytest.approx([o - p for o, p in zip(obj, palm)])
    assert offset[0] > 0.0, "the object is 10 cm in FRONT of the palm here"


def test_object_target_offset_points_from_the_object_to_the_target():
    obj, target = (0.60, 0.05, 0.70), (0.70, -0.20, 0.72)
    obs = HB.build_observation(
        _ready_state(), _StubEstimator(obj=obj, target=target), _calibrated_gripper(), [0.0] * 6,
        OL.FULL_OBS_DIM,
    )
    offset = obs[OL.slice_of("object_target_offset", OL.FULL_OBS_DIM)]
    assert offset == pytest.approx([t - o for t, o in zip(target, obj)])


def test_the_previous_action_block_is_the_policys_own_last_output():
    prev = [0.1, -0.2, 0.3, -0.4, 0.5, -1.0]
    obs = HB.build_observation(
        _ready_state(), _StubEstimator(), _calibrated_gripper(), prev, OL.PICK_ONLY_OBS_DIM
    )
    assert obs[OL.slice_of("actions", OL.PICK_ONLY_OBS_DIM)] == pytest.approx(prev)


def test_a_previous_action_block_of_the_wrong_width_is_rejected():
    with pytest.raises(ValueError):
        HB.build_observation(
            _ready_state(), _StubEstimator(), _calibrated_gripper(), [0.0] * 5, OL.PICK_ONLY_OBS_DIM
        )


def test_the_span_term_goes_through_the_calibration_and_not_the_raw_topic_value():
    raw, offset = -0.05633, 0.13
    cal = HB.GripperCalibration(object_width_m=TASK_CUBE_WIDTH_M, span_offset_m=offset)
    obs = HB.build_observation(
        _ready_state(fingertip_distance_m=raw), _StubEstimator(), cal, [0.0] * 6,
        OL.PICK_ONLY_OBS_DIM,
    )
    span = obs[OL.slice_of("fingertip_span", OL.PICK_ONLY_OBS_DIM)]
    assert span == pytest.approx([raw + offset])
    assert span[0] > 0.0, "a span handed to the policy must be a positive distance"


def test_every_assembled_value_is_a_finite_float():
    obs = HB.build_observation(
        _ready_state(), _StubEstimator(target=(0.7, -0.2, 0.72)), _calibrated_gripper(),
        [0.0] * 6, OL.FULL_OBS_DIM,
    )
    assert all(isinstance(v, float) for v in obs)
    assert all(v == v and abs(v) != float("inf") for v in obs)


# ---------------------------------------------------------------------------
# The hardware-availability audit the modular decision rests on
# ---------------------------------------------------------------------------


def test_choosing_the_modular_path_halves_the_observation_width_with_no_hardware_source():
    # Recorded 2026-10-26 as the quantitative content of the modular decision. 29-D needs
    # 12 numbers the robot cannot produce; 23-D needs 6. The 6 that remain are both
    # camera-derived OBJECT terms -- so the decision removes the place target from the
    # critical path and does NOT remove the camera.
    def absent_width(dim):
        return sum(t.width for t in OL.layout_for(dim) if t.hardware_source is None)

    assert absent_width(OL.FULL_OBS_DIM) == 12
    assert absent_width(OL.PICK_ONLY_OBS_DIM) == 6
    remaining = [t.name for t in OL.layout_for(OL.PICK_ONLY_OBS_DIM) if t.hardware_source is None]
    assert remaining == ["object_position", "object_ee_offset"]


def test_the_terms_the_modular_decision_drops_are_exactly_the_target_terms():
    dropped = set(OL.term_names(OL.FULL_OBS_DIM)) - set(OL.term_names(OL.PICK_ONLY_OBS_DIM))
    assert dropped == set(OL.TARGET_TERM_NAMES)


def test_the_arm_controller_prerequisite_states_the_safety_consequence():
    # With arm_trajectory_controller deactivated, nothing between this program and the
    # servos enforces a velocity profile. That must be stated where it is logged, not only
    # in a doc.
    text = HB.ARM_CONTROLLER_PREREQUISITE
    assert "arm_trajectory_controller" in text
    assert "MUST be deactivated" in text
    assert "SAFETY CONSEQUENCE" in text


# ---------------------------------------------------------------------------
# N40 -- the hazard this file CANNOT cover, demonstrated rather than described
# ---------------------------------------------------------------------------


def test_the_arm_command_order_this_bridge_assumes_is_pinned():
    # Float64MultiArray carries no joint names, so the controller's parameter file decides
    # which joint each index is. All this side can do is pin the order it assumes, so a
    # change HERE is caught. The robot side needs five single-joint 1 cm moves (N40).
    assert OL.ARM_CHAIN_JOINTS == (
        "arm_lift_joint",
        "arm_flex_joint",
        "arm_roll_joint",
        "wrist_flex_joint",
        "wrist_roll_joint",
    )


def test_arm_roll_and_wrist_roll_have_IDENTICAL_limits_so_swapping_them_is_invisible():
    # N40, demonstrated rather than described, and sharper than the prose first assumed.
    #
    # Whether a permuted command vector is range-detectable depends entirely on WHICH two
    # indices the controller's parameter file swapped:
    #
    #   arm_lift <-> arm_flex     limits (0.0, 0.69) and (-2.62, 0.0): DISJOINT.
    #                             Always caught, at every pose but the shared endpoint 0.0.
    #   arm_roll <-> wrist_roll   limits (-1.92, 3.67) BOTH. Identical.
    #                             NEVER caught, at any pose, by any range check.
    #
    # The second is also the worse one physically: swapping them rotates the whole forearm
    # where the wrist was meant to turn, which is a large, smooth, entirely plausible
    # motion. This is why N40's remedy is five single-joint 1 cm moves and not a range
    # assertion -- and why the 60 tests above must not be read as covering the command path.
    roll = S.HSR_C_JOINT_LIMITS["arm_roll_joint"]
    wrist_roll = S.HSR_C_JOINT_LIMITS["wrist_roll_joint"]
    assert roll == wrist_roll == (-1.92, 3.67)

    lift = S.HSR_C_JOINT_LIMITS["arm_lift_joint"]
    flex = S.HSR_C_JOINT_LIMITS["arm_flex_joint"]
    assert min(lift[1], flex[1]) - max(lift[0], flex[0]) == pytest.approx(0.0), (
        "arm_lift and arm_flex must stay range-disjoint; that disjointness is the only "
        "reason one of the five possible adjacent swaps is self-detecting"
    )

    # Demonstrate: a roll/wrist_roll swap survives the clamp untouched, at an ordinary pose.
    decoder = HB.ActionDecoder(alpha=1.0)
    decoder.reset((0.0, -0.05, 0.0, 0.0, 0.0))
    i, j = OL.ARM_CHAIN_JOINTS.index("arm_roll_joint"), OL.ARM_CHAIN_JOINTS.index("wrist_roll_joint")
    correct = decoder.arm_targets((0.2, -0.3, 0.4, -0.1, -0.6))
    swapped = list(correct)
    swapped[i], swapped[j] = swapped[j], swapped[i]
    assert tuple(swapped) != correct
    assert S.clamp_arm_positions(tuple(swapped), OL.ARM_CHAIN_JOINTS) == pytest.approx(tuple(swapped)), (
        "the clamp cannot see this swap, which is the finding"
    )
