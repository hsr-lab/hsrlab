# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Calibrated-arm candidate lineage (hsrlab.profiles.candidates.lineage): v0-dev frozen; result identity; the v1-dev rule.

No Isaac Lab. Loads the modules by path.
"""

from __future__ import annotations

import dataclasses
import importlib.util
import os
import sys
import types
import unittest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))

def _released(errs):
    """In the public release the study records (internal studies) are not distributed: drop only the evidence-path
    errors that their absence causes, keep every other validation error."""
    if os.path.isdir(os.path.join(ROOT, "experiments")):
        return errs
    return [e for e in errs if not ("'experiments/" in e and "does not exist" in e)]

SRC = os.path.join(ROOT, "source", "hsrlab", "hsrlab")


def _load(name, rel):
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, os.path.join(SRC, rel))
    m = importlib.util.module_from_spec(spec)
    sys.modules[name] = m
    spec.loader.exec_module(m)
    return m


L = _load("hsrlab_profile_lineage", "profiles/candidates/lineage.py")
P0 = _load("hsrlab_cand_calarm", "profiles/candidates/hsrb_calibrated_arm_v0_dev.py")
C = P0._cands()


def _v1_module(**over):
    """A synthetic v1-dev module: v0-dev constants + a (made-up, test-only) arm_roll calibration."""
    m = types.SimpleNamespace(NAME=L.V1, BASE=P0.BASE, ARM_JOINTS=P0.ARM_JOINTS,
                              VENDOR_VELOCITY_LIMITS=dict(P0.VENDOR_VELOCITY_LIMITS),
                              FROZEN_DAMPING=dict(P0.FROZEN_DAMPING),
                              STIFFNESS=dict(P0.STIFFNESS), DAMPING=dict(P0.DAMPING, arm_roll_joint=123.0),
                              OPERATIONAL_VELOCITY_LIMITS_HSRB=dict(P0.OPERATIONAL_VELOCITY_LIMITS_HSRB,
                                                                    arm_roll_joint=1.0))
    for k, v in over.items():
        setattr(m, k, v)
    return m


def _v1_candidate(v0, extra=(), edit=None, status="heldout-validated"):
    changes = []
    ev = v0.changes[0].evidence
    for c in v0.changes:
        if c.key == "arm.actuator.damping":
            c = dataclasses.replace(c, proposed_value=dict(c.proposed_value, arm_roll_joint=123.0))
        if edit and c.key == edit[0]:
            c = dataclasses.replace(c, proposed_value=edit[1])
        changes.append(c)
    changes.append(C.ParameterChange("arm.operational_velocity_limit.arm_roll_joint.hsrb", None, 1.0, "rad/s", ev,
                                     new_parameter=True))
    for key in extra:
        changes.append(C.ParameterChange(key, None, 1.0, None, ev, new_parameter=True))
    return dataclasses.replace(v0, name=L.V1, status=status, changes=tuple(changes))


class TestV0Frozen(unittest.TestCase):
    def test_sources_match_pins(self):
        self.assertEqual(L.verify_frozen(L.V0), [])

    def test_record_matches_the_candidate_module(self):
        r = L.LINEAGE[L.V0]
        self.assertEqual(r["profile"], P0.NAME)
        self.assertEqual(r["base_profile"], P0.BASE)
        self.assertEqual(r["operational_velocity_limits_hsrb"], P0.OPERATIONAL_VELOCITY_LIMITS_HSRB)
        self.assertEqual(r["vendor_velocity_limits"], P0.VENDOR_VELOCITY_LIMITS)
        lift = r["calibrations"]["arm_lift_joint"]
        self.assertEqual((lift["stiffness"], lift["damping"], lift["operational_velocity_limit"]),
                         (P0.STIFFNESS["arm_lift_joint"], P0.DAMPING["arm_lift_joint"], 0.15))
        self.assertEqual(P0.VENDOR_VELOCITY_LIMITS["arm_lift_joint"], 0.2)
        self.assertEqual([j for j, c in r["calibrations"].items() if c], ["arm_lift_joint"])
        self.assertIsNone(r["calibrations"]["arm_roll_joint"])
        self.assertEqual(L.CONTROLLER_EMULATOR["deployment_semantics"],
                         _load("hsrlab_cp_semantics", "command_path/semantics.py").DEPLOYMENT.name)

    def test_not_public_not_eligible(self):
        r = L.LINEAGE[L.V0]
        self.assertFalse(r["public"] or r["training_eligible"] or r["deployment_ready"])
        self.assertEqual(len(C.all_candidates()), 0)       # public/shipped candidate registry stays empty

    def test_gaps_g1_to_g8(self):
        self.assertEqual(tuple(L.KNOWN_GAPS), tuple(f"G{i}" for i in range(1, 9)))
        self.assertEqual(L.LINEAGE[L.V0]["known_gaps"], tuple(L.KNOWN_GAPS))


P1 = _load("hsrlab_cand_calarm_v1", "profiles/candidates/hsrb_calibrated_arm_v1_dev.py")
ROLL_CAND = os.path.join(ROOT, "experiments/real_sim/2026-11-11-arm-roll-response/candidate_hsrb_arm_roll_drive.py")


class TestV1Dev(unittest.TestCase):
    """hsrb-candidate-calibrated-arm-v1-dev (2026-11-11): v0-dev + the ACCEPTED arm_roll study, nothing else."""

    def test_pins(self):
        self.assertEqual(L.verify_frozen(L.V1), [])

    def test_conforms_to_the_v1_rule(self):
        self.assertEqual(L.check_v1(P0, P1, P1.build(), P0.build()), [])
        self.assertEqual(_released(C.validate(P1.build())), [])

    def test_values(self):
        self.assertEqual(P1.NAME, L.V1)
        self.assertEqual(P1.PARENT, L.V0)
        self.assertEqual((P1.STIFFNESS["arm_roll_joint"], P1.DAMPING["arm_roll_joint"]), (2000.0, 30.0))
        self.assertEqual(P1.OPERATIONAL_VELOCITY_LIMITS_HSRB, {"arm_lift_joint": 0.15, "arm_roll_joint": 1.0})
        self.assertEqual(P1.VENDOR_VELOCITY_LIMITS["arm_roll_joint"], 2.0)
        self.assertEqual(P1.VENDOR_VELOCITY_LIMITS["arm_lift_joint"], 0.2)
        self.assertEqual(P1.EFFECTIVE_VELOCITY_LIMITS, {"arm_lift_joint": 0.15, "arm_flex_joint": 1.2,
                                                        "arm_roll_joint": 1.0, "wrist_flex_joint": 1.5,
                                                        "wrist_roll_joint": 1.5})
        self.assertAlmostEqual(P1.EFFECTIVE_VELOCITY_LIMITS["arm_lift_joint"] / 60, 0.0025)
        self.assertAlmostEqual(P1.EFFECTIVE_VELOCITY_LIMITS["arm_roll_joint"] / 60, 0.0166666667, places=9)

    def test_calibrated_and_uncalibrated_explicit(self):
        r = L.LINEAGE[L.V1]
        self.assertEqual(tuple(P1.CALIBRATED_JOINTS), r["calibrated_joints"])
        self.assertEqual(tuple(P1.UNCALIBRATED_JOINTS), r["uncalibrated_joints"])
        self.assertEqual(set(r["calibrated_joints"]) | set(r["uncalibrated_joints"]), set(P1.ARM_JOINTS))
        for j in P1.UNCALIBRATED_JOINTS:
            self.assertIn("UNCALIBRATED", P1.LIMIT_SOURCE[j])
            self.assertIn("UNCALIBRATED", P1.DRIVE_SOURCE[j])
            self.assertIsNone(r["calibrations"][j])
        self.assertEqual(L.LINEAGE[L.V0]["calibrated_joints"], ("arm_lift_joint",))
        self.assertFalse(r["public"] or r["training_eligible"] or r["deployment_ready"])
        self.assertEqual(tuple(P1.KNOWN_GAPS), tuple(f"G{i}" for i in range(1, 9)))

    @unittest.skipUnless(os.path.exists(ROLL_CAND), "study directory not in this package")
    def test_matches_the_accepted_study_candidate(self):
        K = _load("cand_roll_study", os.path.relpath(ROLL_CAND, SRC))
        self.assertEqual(K.STATUS, "heldout-validated")
        self.assertEqual((K.STIFFNESS, K.DAMPING, K.OPERATIONAL_VLIMIT, K.VENDOR_VLIMIT, K.DELAY),
                         (P1.STIFFNESS["arm_roll_joint"], P1.DAMPING["arm_roll_joint"],
                          P1.OPERATIONAL_VELOCITY_LIMITS_HSRB["arm_roll_joint"],
                          P1.VENDOR_VELOCITY_LIMITS["arm_roll_joint"], 0.0))

    def test_v0_v1_results_never_pool(self):
        a = L.result_identity(L.V0, "t0", None, "c", False)
        b = L.result_identity(L.V1, "t1", None, "c", False)
        self.assertEqual(b["calibration_versions"]["arm_roll_joint"], "arm-roll-cmdpath-2026-11-11")
        with self.assertRaises(L.LineageError):
            L.assert_single_identity([a, b])


P2 = _load("hsrlab_cand_calarm_v2", "profiles/candidates/hsrb_calibrated_arm_v2_dev.py")
FLEX_CAND = os.path.join(ROOT, "experiments/real_sim/2026-11-11-arm-flex-response/candidate_hsrb_arm_flex_drive.py")


class TestV2Dev(unittest.TestCase):
    """hsrb-candidate-calibrated-arm-v2-dev (2026-11-11): v1-dev + the ACCEPTED arm_flex study, nothing else."""

    def test_pins_whole_chain(self):
        self.assertEqual(L.verify_frozen(L.V2), [])
        for name in (L.V0, L.V1):
            self.assertEqual(L.verify_frozen(name), [])

    def test_conforms_to_the_v2_rule(self):
        self.assertEqual(L.check_v2(P1, P2, P2.build(), P1.build()), [])
        self.assertEqual(L.check_v1(P0, P1, P1.build(), P0.build()), [])
        self.assertEqual(_released(C.validate(P2.build())), [])
        self.assertEqual(P2.PARENT, L.V1)
        self.assertEqual(L.LINEAGE[L.V2]["parent_candidate"], L.V1)

    def test_rule_refuses_extra_changes(self):
        m = types.SimpleNamespace(**{k: getattr(P2, k) for k in dir(P2) if k.isupper()})
        m.DAMPING = dict(P2.DAMPING, wrist_flex_joint=1.0)
        self.assertTrue(L.check_v2(P1, m, P2.build(), P1.build()))
        m = types.SimpleNamespace(**{k: getattr(P2, k) for k in dir(P2) if k.isupper()})
        m.SERVO_DELAY_S = dict(P2.SERVO_DELAY_S, arm_roll_joint=0.01)
        self.assertTrue(L.check_v2(P1, m, P2.build(), P1.build()))

    def test_values_inherit(self):
        for j in ("arm_lift_joint", "arm_roll_joint"):
            self.assertEqual(P2.DAMPING[j], P1.DAMPING[j])
            self.assertEqual(P2.OPERATIONAL_VELOCITY_LIMITS_HSRB[j], P1.OPERATIONAL_VELOCITY_LIMITS_HSRB[j])
        self.assertEqual((P2.STIFFNESS["arm_flex_joint"], P2.DAMPING["arm_flex_joint"]), (4000.0, 640.0))
        self.assertAlmostEqual(P2.SERVO_DELAY_S["arm_flex_joint"], 1 / 120)
        self.assertEqual(P2.OPERATIONAL_VELOCITY_LIMITS_HSRB["arm_flex_joint"], 1.0)
        self.assertEqual(P2.VENDOR_VELOCITY_LIMITS["arm_flex_joint"], 1.2)
        self.assertAlmostEqual(P2.EFFECTIVE_VELOCITY_LIMITS["arm_flex_joint"] / 60, 0.0166666667, places=9)

    def test_limit_provenance(self):
        pv = P2.OPERATIONAL_LIMIT_PROVENANCE
        self.assertEqual(pv["arm_flex_joint"]["operational_limit_source"], "servo_configuration")
        self.assertIs(pv["arm_flex_joint"]["hardware_saturation_confirmed"], False)
        self.assertIs(pv["arm_roll_joint"]["hardware_saturation_confirmed"], True)
        self.assertIn("NOT hardware-confirmed", P2.LIMIT_SOURCE["arm_flex_joint"])
        idn = L.result_identity(L.V2, "t", None, "c", False)
        self.assertIs(idn["operational_limit_provenance"]["arm_flex_joint"]["hardware_saturation_confirmed"], False)
        self.assertEqual(idn["servo_delay_s"], {"arm_flex_joint": 1 / 120})
        self.assertEqual(idn["unresolved"], {"static_gravity_hold_fidelity": "unresolved",
                                             "joint_velocity_observation_fidelity": "unresolved"})
        self.assertEqual(P2.STATIC_GRAVITY_HOLD_FIDELITY["status"], "unresolved")
        self.assertEqual(P2.JOINT_VELOCITY_OBSERVATION_FIDELITY["status"], "unresolved")

    def test_calibrated_and_uncalibrated_explicit(self):
        r = L.LINEAGE[L.V2]
        self.assertEqual(r["calibrated_joints"], ("arm_lift_joint", "arm_roll_joint", "arm_flex_joint"))
        self.assertEqual(r["uncalibrated_joints"], ("wrist_flex_joint", "wrist_roll_joint"))
        self.assertEqual(tuple(P2.CALIBRATED_JOINTS), r["calibrated_joints"])
        self.assertEqual(tuple(P2.UNCALIBRATED_JOINTS), r["uncalibrated_joints"])
        for j in P2.UNCALIBRATED_JOINTS:
            self.assertIn("UNCALIBRATED", P2.LIMIT_SOURCE[j])
            self.assertIn("UNCALIBRATED", P2.DRIVE_SOURCE[j])
        self.assertFalse(r["public"] or r["training_eligible"] or r["deployment_ready"])
        self.assertEqual(len(C.all_candidates()), 0)

    @unittest.skipUnless(os.path.exists(FLEX_CAND), "study directory not in this package")
    def test_matches_the_accepted_study_candidate(self):
        K = _load("cand_flex_study", os.path.relpath(FLEX_CAND, SRC))
        self.assertEqual(K.STATUS, "heldout-validated")
        self.assertEqual((K.STIFFNESS, K.DAMPING, K.OPERATIONAL_VLIMIT, K.VENDOR_VLIMIT, K.DELAY),
                         (P2.STIFFNESS["arm_flex_joint"], P2.DAMPING["arm_flex_joint"],
                          P2.OPERATIONAL_VELOCITY_LIMITS_HSRB["arm_flex_joint"],
                          P2.VENDOR_VELOCITY_LIMITS["arm_flex_joint"], P2.SERVO_DELAY_S["arm_flex_joint"]))

    def test_versions_never_pool(self):
        a = L.result_identity(L.V1, "t1", None, "c", False)
        b = L.result_identity(L.V2, "t2", None, "c", False)
        with self.assertRaises(L.LineageError):
            L.assert_single_identity([a, b])


P3 = _load("hsrlab_cand_calarm_v3", "profiles/candidates/hsrb_calibrated_arm_v3_dev.py")
WFLEX_CAND = os.path.join(ROOT, "experiments/real_sim/2026-11-11-wrist-flex-response/candidate_hsrb_wrist_flex_drive.py")


class TestV3Dev(unittest.TestCase):
    """hsrb-candidate-calibrated-arm-v3-dev (2026-11-11): v2-dev + the ACCEPTED wrist_flex study, nothing else."""

    def test_pins_whole_chain(self):
        for name in (L.V0, L.V1, L.V2, L.V3):
            self.assertEqual(L.verify_frozen(name), [])

    def test_conforms_to_the_v3_rule(self):
        self.assertEqual(L.check_v3(P2, P3, P3.build(), P2.build()), [])
        self.assertEqual(L.check_v2(P1, P2, P2.build(), P1.build()), [])
        self.assertEqual(_released(C.validate(P3.build())), [])
        self.assertEqual(P3.PARENT, L.V2)
        self.assertEqual(L.LINEAGE[L.V3]["parent_candidate"], L.V2)

    def test_rule_refuses_extra_changes(self):
        def mod(**over):
            m = types.SimpleNamespace(**{k: getattr(P3, k) for k in dir(P3) if k.isupper()})
            for k, v in over.items():
                setattr(m, k, v)
            return m
        for m in (mod(DAMPING=dict(P3.DAMPING, wrist_roll_joint=1.0)),               # wrist_roll calibration
                  mod(DAMPING=dict(P3.DAMPING, arm_flex_joint=600.0)),               # parent value re-encoded
                  mod(SERVO_DELAY_S=dict(P3.SERVO_DELAY_S, arm_flex_joint=0.0)),
                  mod(OPERATIONAL_VELOCITY_LIMITS_HSRB=dict(P3.OPERATIONAL_VELOCITY_LIMITS_HSRB, wrist_roll_joint=1.0))):
            self.assertTrue(L.check_v3(P2, m, P3.build(), P2.build()))
        ev = P3.build().changes[0].evidence
        bad = dataclasses.replace(P3.build(), changes=P3.build().changes + (
            C.ParameterChange("arm.wrist_flex_wrist_roll_coupling", None, 1.0, None, ev, new_parameter=True),))
        self.assertTrue(L.check_v3(P2, P3, bad, P2.build()))

    def test_values_inherit(self):
        for j in ("arm_lift_joint", "arm_roll_joint", "arm_flex_joint"):
            self.assertEqual(P3.DAMPING[j], P2.DAMPING[j])
            self.assertEqual(P3.STIFFNESS[j], P2.STIFFNESS[j])
            self.assertEqual(P3.OPERATIONAL_VELOCITY_LIMITS_HSRB[j], P2.OPERATIONAL_VELOCITY_LIMITS_HSRB[j])
        self.assertEqual(P3.SERVO_DELAY_S, P2.SERVO_DELAY_S)
        self.assertEqual((P3.STIFFNESS["wrist_flex_joint"], P3.DAMPING["wrist_flex_joint"]), (1500.0, 18.75))
        self.assertAlmostEqual(P3.DAMPING["wrist_flex_joint"] / P3.STIFFNESS["wrist_flex_joint"], 0.0125)
        self.assertEqual(P3.WRIST_FLEX_EXTRA_DELAY_S, 0.0)
        self.assertNotIn("wrist_flex_joint", P3.SERVO_DELAY_S)
        self.assertEqual(P3.OPERATIONAL_VELOCITY_LIMITS_HSRB["wrist_flex_joint"], 1.0)
        self.assertEqual(P3.VENDOR_VELOCITY_LIMITS["wrist_flex_joint"], 1.5)
        self.assertEqual(P3.EFFECTIVE_VELOCITY_LIMITS["wrist_roll_joint"], 1.5)

    def test_limit_provenance_and_unresolved(self):
        pv = P3.OPERATIONAL_LIMIT_PROVENANCE["wrist_flex_joint"]
        self.assertEqual(pv["operational_limit_source"], "servo_configuration")
        self.assertIs(pv["hardware_saturation_confirmed"], False)
        self.assertIn("NOT hardware-confirmed", P3.LIMIT_SOURCE["wrist_flex_joint"])
        idn = L.result_identity(L.V3, "t", None, "c", False)
        self.assertIs(idn["operational_limit_provenance"]["wrist_flex_joint"]["hardware_saturation_confirmed"], False)
        self.assertEqual(idn["servo_delay_s"], {"arm_flex_joint": 1 / 120})
        self.assertEqual(idn["unresolved"], {"static_gravity_hold_fidelity": "unresolved",
                                             "joint_velocity_observation_fidelity": "unresolved",
                                             "wrist_flex_wrist_roll_dynamic_coupling": "unresolved"})
        self.assertEqual(P3.WRIST_FLEX_WRIST_ROLL_DYNAMIC_COUPLING["status"], "unresolved")
        self.assertIs(P3.WRIST_FLEX_WRIST_ROLL_DYNAMIC_COUPLING["modelled"], False)
        self.assertIn("wrist_flex_joint", P3.STATIC_GRAVITY_HOLD_FIDELITY)

    def test_calibrated_and_uncalibrated_explicit(self):
        r = L.LINEAGE[L.V3]
        self.assertEqual(r["calibrated_joints"],
                         ("arm_lift_joint", "arm_roll_joint", "arm_flex_joint", "wrist_flex_joint"))
        self.assertEqual(r["uncalibrated_joints"], ("wrist_roll_joint",))
        self.assertEqual(tuple(P3.CALIBRATED_JOINTS), r["calibrated_joints"])
        self.assertEqual(tuple(P3.UNCALIBRATED_JOINTS), r["uncalibrated_joints"])
        self.assertIn("UNCALIBRATED", P3.LIMIT_SOURCE["wrist_roll_joint"])
        self.assertIn("UNCALIBRATED", P3.DRIVE_SOURCE["wrist_roll_joint"])
        self.assertIsNone(r["calibrations"]["wrist_roll_joint"])
        self.assertFalse(r["public"] or r["training_eligible"] or r["deployment_ready"])
        self.assertEqual(len(C.all_candidates()), 0)

    @unittest.skipUnless(os.path.exists(WFLEX_CAND), "study directory not in this package")
    def test_matches_the_accepted_study_candidate(self):
        K = _load("cand_wflex_study", os.path.relpath(WFLEX_CAND, SRC))
        self.assertEqual(K.STATUS, "heldout-validated")
        self.assertEqual((K.STIFFNESS, K.DAMPING, K.OPERATIONAL_VLIMIT, K.VENDOR_VLIMIT, K.DELAY),
                         (P3.STIFFNESS["wrist_flex_joint"], P3.DAMPING["wrist_flex_joint"],
                          P3.OPERATIONAL_VELOCITY_LIMITS_HSRB["wrist_flex_joint"],
                          P3.VENDOR_VELOCITY_LIMITS["wrist_flex_joint"], P3.WRIST_FLEX_EXTRA_DELAY_S))

    def test_versions_never_pool(self):
        a = L.result_identity(L.V2, "t2", None, "c", False)
        b = L.result_identity(L.V3, "t3", None, "c", False)
        with self.assertRaises(L.LineageError):
            L.assert_single_identity([a, b])


class TestIdentity(unittest.TestCase):
    def test_fields(self):
        r = L.result_identity(L.V0, "HSRX-Reach-HSRB-CalArm-BInc-Play-v0-dev", {"path": "m.json", "sha256": "x"},
                              "abc", False)
        for k in ("profile", "profile_version", "controller_emulator", "calibration_versions",
                  "operational_velocity_limits_hsrb", "vendor_velocity_limits", "task_id", "manifest", "commit"):
            self.assertIn(k, r)
        self.assertEqual(r["calibration_versions"]["arm_lift_joint"], "arm-lift-cmdpath-s2-2026-11-10")
        self.assertIsNone(r["calibration_versions"]["arm_roll_joint"])

    def test_unknown_profile_refused(self):
        with self.assertRaises(L.LineageError):
            L.result_identity("hsrb-candidate-calibrated-arm-v4-dev", "t", None, "c", False)

    def test_pooling_refused_across_identities(self):
        a = L.result_identity(L.V0, "t", None, "c1", False)
        b = dict(a, profile=L.V1, profile_version="v1-dev",
                 calibration_versions=dict(a["calibration_versions"], arm_roll_joint="x"))
        self.assertEqual(L.assert_single_identity([a, dict(a, commit="c2")])["profile"], L.V0)
        with self.assertRaises(L.LineageError):
            L.assert_single_identity([a, b])


class TestV1Rule(unittest.TestCase):
    v0 = P0.build()

    def test_conforming_v1(self):
        self.assertEqual(L.check_v1(P0, _v1_module(), _v1_candidate(self.v0), self.v0), [])

    def test_needs_heldout_acceptance(self):
        self.assertTrue(L.check_v1(P0, _v1_module(), _v1_candidate(self.v0, status="fitted"), self.v0))

    def test_needs_arm_roll_limit(self):
        m = _v1_module(OPERATIONAL_VELOCITY_LIMITS_HSRB=dict(P0.OPERATIONAL_VELOCITY_LIMITS_HSRB))
        self.assertTrue(L.check_v1(P0, m, _v1_candidate(self.v0), self.v0))

    def test_forbidden_module_changes(self):
        for over in (dict(DAMPING=dict(P0.DAMPING, arm_roll_joint=1.0, arm_flex_joint=1.0)),   # arm_flex
                     dict(DAMPING={"arm_lift_joint": 1000.0, "arm_roll_joint": 1.0}),           # arm_lift altered
                     dict(OPERATIONAL_VELOCITY_LIMITS_HSRB={"arm_lift_joint": 0.2, "arm_roll_joint": 1.0}),
                     dict(VENDOR_VELOCITY_LIMITS=dict(P0.VENDOR_VELOCITY_LIMITS, arm_roll_joint=1.0)),
                     dict(BASE="physical-v1"),
                     dict(DEPLOYMENT_SEMANTICS="stream-60hz-tfs1of60")):
            with self.subTest(over=list(over)):
                self.assertTrue(L.check_v1(P0, _v1_module(**over), _v1_candidate(self.v0), self.v0))

    def test_forbidden_parameters(self):
        for key in ("arm.operational_velocity_limit.arm_flex_joint.hsrb", "arm.gravity_sag_correction",
                    "obs.joint_velocity_filter", "reach.reward.action_rate", "control.arm_command_send_rate"):
            with self.subTest(key=key):
                errs = L.check_v1(P0, _v1_module(), _v1_candidate(self.v0, extra=(key,)), self.v0)
                self.assertTrue(any(key in e for e in errs), errs)

    def test_v0_changes_kept(self):
        bad = _v1_candidate(self.v0, edit=("control.arm_command_interpolation", "something-else"))
        self.assertTrue(L.check_v1(P0, _v1_module(), bad, self.v0))


if __name__ == "__main__":
    unittest.main()
