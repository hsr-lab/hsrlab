# Copyright (c) 2026, HSRLab Developers.
# SPDX-License-Identifier: Apache-2.0
"""Candidate profile ``hsrb-candidate-calibrated-arm-v2-dev``: v1-dev (JTC + arm_lift + arm_roll) + the HSR-B arm_flex.

EXPERIMENTAL. NOT a public profile, NOT Physical-v1.2, NOT a baseline, no public Gym id. Created by the
maintainers on 2026-11-11 after the arm_flex study returned ACCEPTED on its own held-out session, including a held-out
second posture (internal study 2026-11-11-arm-flex-response, 8/8 gates; proposal
``docs/calibration/proposals/2026-11-11-hsrb-calibrated-arm-v2-dev.md``).

Lineage: physical-v1.1 -> v0-dev [JTC path, arm_lift] -> v1-dev [arm_roll] -> **v2-dev [arm_flex]**. It is
``hsrb-candidate-calibrated-arm-v1-dev`` applied UNCHANGED (its own ``apply``), then ONLY:

F. the calibrated arm_flex drive: stiffness 4000 (unchanged, asserted), damping 1800 -> 640 N*m*s/rad (d/k 0.16 s);
G. the arm_flex extra servo delay 1/120 s after the JTC reference (``hsrlab.command_path.delay``, one physics substep;
   inserted right after ``arm_command_path``);
H. the HSR-B arm_flex operational velocity limit 1.0 rad/s as the arm_flex ``velocity_limit_sim``. PROVENANCE: the
   servo configuration value. The diagnostic probe (F12) did NOT show a hard saturation at 1.0 rad/s
   (``hardware_saturation_confirmed = False``); it is not a measured ceiling. The vendor 1.2 rad/s is kept separately.

**Calibrated:** arm_lift, arm_roll, arm_flex. **Uncalibrated:** wrist_flex, wrist_roll (Physical-v1.1 drives, never
hardware validated; vendor limits used only because no HSR-B measurement exists). The arm is NOT fully calibrated.

Unresolved and NOT changed here: static gravity-hold fidelity (arm_lift sag about -7 mm, arm_flex -1.45 / -2.39 mrad
at the study's postures A / B, hardware about 0), joint-velocity observation fidelity, the wrists, the 20 Hz deployment
scheme, Reach exploration authority, the scripted controller's target-state assumption.

Pure Python at import; :func:`apply` imports Isaac Lab cfg classes lazily.
"""

from __future__ import annotations

import importlib.util
import os
import sys


def _v1():
    """The v1-dev module: the package module when importable, else loaded by path (pure-Python tests)."""
    try:
        from hsrlab.profiles.candidates import hsrb_calibrated_arm_v1_dev as m  # noqa: PLC0415
        return m
    except Exception:
        pass
    name = "hsrlab_cand_calarm_v1"
    if name not in sys.modules:
        path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "hsrb_calibrated_arm_v1_dev.py")
        spec = importlib.util.spec_from_file_location(name, path)
        mod = importlib.util.module_from_spec(spec)
        sys.modules[name] = mod
        spec.loader.exec_module(mod)
    return sys.modules[name]


P1 = _v1()
P0 = P1.P0

NAME = "hsrb-candidate-calibrated-arm-v2-dev"
BASE = P1.BASE                                   # physical-v1.1
PARENT = P1.NAME                                 # hsrb-candidate-calibrated-arm-v1-dev, applied unchanged
FLEX = "arm_flex_joint"
ARM_JOINTS = P1.ARM_JOINTS
CALIBRATED_JOINTS = P1.CALIBRATED_JOINTS + (FLEX,)
UNCALIBRATED_JOINTS = tuple(j for j in P1.UNCALIBRATED_JOINTS if j != FLEX)

#: F. drive (arm_flex study: C_dk0.16_dl1, frozen 4cc532e, held-out ACCEPTED a898378).
STIFFNESS = dict(P1.STIFFNESS, **{FLEX: 4000.0})
DAMPING = dict(P1.DAMPING, **{FLEX: 640.0})
FROZEN_DAMPING = dict(P1.FROZEN_DAMPING)
#: arm_flex values asserted on the cfg AFTER v1-dev's apply (Physical-v1.1's, untouched by v0/v1).
PARENT_ARM_FLEX = {"stiffness": 4000.0, "damping": 1800.0, "velocity_limit_sim": 1.2}
#: G. extra servo delay after the JTC reference, per joint (seconds). v0/v1 joints: none (fitted 0).
SERVO_DELAY_S = {FLEX: 1.0 / 120.0}

VENDOR_VELOCITY_LIMITS = dict(P1.VENDOR_VELOCITY_LIMITS)
OPERATIONAL_VELOCITY_LIMITS_HSRB = dict(P1.OPERATIONAL_VELOCITY_LIMITS_HSRB, **{FLEX: 1.0})
EFFECTIVE_VELOCITY_LIMITS = {j: OPERATIONAL_VELOCITY_LIMITS_HSRB.get(j, VENDOR_VELOCITY_LIMITS[j]) for j in ARM_JOINTS}
#: H. provenance of each operational limit (never merge "configured" with "measured").
OPERATIONAL_LIMIT_PROVENANCE = {
    "arm_lift_joint": {"operational_limit_source": "servo_configuration", "hardware_saturation_confirmed": True,
                       "evidence": "servo config 6.05 rad/s / 40.2739 rad/m; L6 plateau 0.150 m/s"},
    "arm_roll_joint": {"operational_limit_source": "servo_configuration", "hardware_saturation_confirmed": True,
                       "evidence": "servo config velocity_limit 1.0 (reduction 1.0); R11 plateau 1.000 / 1.001 rad/s"},
    "arm_flex_joint": {"operational_limit_source": "servo_configuration", "hardware_saturation_confirmed": False,
                       "evidence": "servo config 1.0 rad/s; F12 probe (1.2 rad/s x 0.25 s) peaked 0.91 rad/s, "
                                   "consistent with no clamp; ceiling NOT observed (amendment 3)"},
}
LIMIT_SOURCE = {j: (("hsrb-operational: servo configuration, saturation measured" if
                     OPERATIONAL_LIMIT_PROVENANCE[j]["hardware_saturation_confirmed"] else
                     "hsrb-operational: servo configuration, saturation NOT hardware-confirmed")
                    if j in OPERATIONAL_VELOCITY_LIMITS_HSRB else "vendor (UNCALIBRATED: not measured on the HSR-B)")
                for j in ARM_JOINTS}
DRIVE_SOURCE = dict(P1.DRIVE_SOURCE, **{FLEX: "calibrated (arm-flex-cmdpath-2026-11-11, held-out ACCEPTED, 2 postures)"})

#: Unresolved, carried in the cfg record (not part of the accepted transient calibration).
STATIC_GRAVITY_HOLD_FIDELITY = {
    "status": "unresolved",
    "arm_lift_joint": "sim sag about -7 mm (-6.7 at 0.30 m) vs hardware about 0",
    "arm_flex_joint": "sim sag -1.45 mrad at posture A (q -0.60), -2.39 mrad at posture B (q -1.10), scaling with "
                      "gravity torque; hardware steady-state error about 0 (<= 0.012 mrad)",
}
JOINT_VELOCITY_OBSERVATION_FIDELITY = {
    "status": "unresolved",
    "hardware_arm_flex_reported_velocity_std_rad_s": {"stationary": 3.0e-4, "slow_0.10": 3.7e-3, "moderate_0.35": 6.1e-3},
    "note": "simulated velocity observation fidelity not studied; no filtering added; Reach observations unchanged",
}
KNOWN_GAPS = {
    "G1": "static gravity-hold fidelity unresolved: arm_lift sag about -7 mm, arm_flex -1.45 / -2.39 mrad (hardware ~0)",
    "G2": "joint-velocity observation fidelity unresolved; observation unchanged, no filtering",
    "G3": "arm_flex calibrated in v2-dev (transient); its 1.0 rad/s ceiling is configuration-only, not hardware-confirmed",
    "G4": "wrist_flex uncalibrated",
    "G5": "wrist_roll uncalibrated",
    "G6": "deployment message timing (stream-20hz-tfs1of20) not validated on hardware for the learned-policy path",
    "G7": "Reach exploration scale failed E1 on v0-dev and v1-dev",
    "G8": "scripted Reach controller's target-state assumption differs from the command-path semantics",
}
ARM_FLEX_RESIDUALS = {
    "postures": "two arm_flex postures (A q -0.60, B q -1.10) at arm_lift 0.45, wrist_flex -1.57; combined-joint "
                "motion untested on hardware",
    "ceiling": "1.0 rad/s configuration value; no hardware trial reached it",
}

STUDY_FLEX = "experiments/real_sim/2026-11-11-arm-flex-response"
FLEX_MANIFEST = "data/hardware/2026-11-11/m19/manifest.json"


def apply(cfg):
    """v1-dev's apply (unchanged), then F + G + H on arm_flex only. Asserts every parent value it replaces."""
    from hsrlab.command_path.action import TERM_NAME as JTC_TERM  # noqa: PLC0415
    from hsrlab.command_path.delay import TERM_NAME as DELAY_TERM  # noqa: PLC0415
    from hsrlab.command_path.delay import ServoTargetDelayActionCfg  # noqa: PLC0415

    P1.apply(cfg)
    arm = cfg.scene.robot.actuators["arm"]
    stiff, damp, vlim = dict(arm.stiffness), dict(arm.damping), dict(arm.velocity_limit_sim)
    for k, have in (("stiffness", stiff.get(FLEX)), ("damping", damp.get(FLEX)), ("velocity_limit_sim", vlim.get(FLEX))):
        if have != PARENT_ARM_FLEX[k]:
            raise AssertionError(f"arm_flex {k} {have!r} != parent {PARENT_ARM_FLEX[k]}")
    if vlim != P1.EFFECTIVE_VELOCITY_LIMITS or damp != dict(damp, **P1.DAMPING):
        raise AssertionError("v1-dev's apply did not leave its own values; refusing")
    arm.damping = dict(damp, **{FLEX: DAMPING[FLEX]})
    arm.velocity_limit_sim = dict(EFFECTIVE_VELOCITY_LIMITS)
    acts = cfg.actions
    term = ServoTargetDelayActionCfg(asset_name=acts.arm_action.asset_name, joint_names=[FLEX],
                                     delay_s=SERVO_DELAY_S[FLEX])
    P0._insert_after(acts, JTC_TERM, DELAY_TERM, term)
    if list(acts.__dict__)[-1] != "torso_coupling":
        raise AssertionError("torso_coupling must stay the last action term")
    cp = dict(cfg.command_path)
    cp.update({"profile": NAME, "parent_candidate": PARENT,
               "servo_delay_s": dict(SERVO_DELAY_S),
               "operational_velocity_limits_hsrb": dict(OPERATIONAL_VELOCITY_LIMITS_HSRB),
               "operational_limit_provenance": {j: dict(v) for j, v in OPERATIONAL_LIMIT_PROVENANCE.items()},
               "vendor_velocity_limits": dict(VENDOR_VELOCITY_LIMITS),
               "effective_velocity_limits": dict(EFFECTIVE_VELOCITY_LIMITS),
               "limit_source": dict(LIMIT_SOURCE), "drive_source": dict(DRIVE_SOURCE),
               "calibrated_joints": list(CALIBRATED_JOINTS), "uncalibrated_joints": list(UNCALIBRATED_JOINTS),
               "static_gravity_hold_fidelity": dict(STATIC_GRAVITY_HOLD_FIDELITY),
               "joint_velocity_observation_fidelity": dict(JOINT_VELOCITY_OBSERVATION_FIDELITY),
               "known_gaps": dict(KNOWN_GAPS), "arm_flex_residuals": dict(ARM_FLEX_RESIDUALS)})
    cfg.command_path = cp
    return cfg


def build(root: str | None = None):
    """v1-dev's record (arm_flex entry added to the damping table) + the arm_flex limit + the arm_flex delay."""
    import dataclasses

    C = P0._cands()
    root = root or C.ROOT
    v1 = P1.build(root)
    fit_f, ho_f = P1._ids(FLEX_MANIFEST, "fit", root), P1._ids(FLEX_MANIFEST, "heldout", root)
    sc_f = ("scripts/hardware/m19_arm_flex_response.py",)

    def ev_flex(method, script, notes=""):
        return C.Evidence(fit_datasets=fit_f, heldout_datasets=ho_f, measurement_scripts=sc_f, fit_method=method,
                          fit_script=script, notes=notes)

    changes = []
    for c in v1.changes:
        if c.key == "arm.actuator.damping":
            e0 = c.evidence
            ev = C.Evidence(fit_datasets=e0.fit_datasets + fit_f, heldout_datasets=e0.heldout_datasets + ho_f,
                            measurement_scripts=e0.measurement_scripts + sc_f, fit_method=e0.fit_method,
                            fit_script=e0.fit_script,
                            notes=e0.notes + f"; arm_flex: batched sim grid on JTC-emulated references, {STUDY_FLEX}/"
                                  "score.py; held-out median RMSE 25.8 -> 0.55 mrad (posture B 25.7 -> 0.50)")
            c = dataclasses.replace(c, proposed_value=dict(c.proposed_value, **{FLEX: DAMPING[FLEX]}), evidence=ev)
        elif c.key == "control.arm_command_interpolation":
            e0 = c.evidence
            c = dataclasses.replace(c, evidence=dataclasses.replace(
                e0, notes=e0.notes + "; arm_flex: same emulator, held-out median 0.0006 mrad"))
        changes.append(c)
    changes.append(C.ParameterChange(
        "arm.operational_velocity_limit.arm_flex_joint.hsrb", None, OPERATIONAL_VELOCITY_LIMITS_HSRB[FLEX], "rad/s",
        ev_flex("servo configuration value; F12 probe inconclusive (no plateau within 0.25 s, tau 0.16 s)",
                f"{STUDY_FLEX}/results/f12_probe.json",
                "operational_limit_source=servo_configuration; hardware_saturation_confirmed=False; vendor "
                "arm.velocity_limit.arm_flex_joint 1.2 unchanged"), new_parameter=True))
    changes.append(C.ParameterChange(
        "control.arm_command_delay.arm_flex_joint.hsrb", None, SERVO_DELAY_S[FLEX], "s",
        ev_flex("selected on the calibration grid (delay in {0, 1/120, 2/120} x d/k)", f"{STUDY_FLEX}/score.py",
                "extra delay after the JTC reference; arm_lift and arm_roll fitted 0"), new_parameter=True))
    return C.CandidateProfile(name=NAME, base_profile=BASE, status="heldout-validated", changes=tuple(changes),
                              apply=apply,
                              proposer="orchestrator (from calibration/hsrb proposal 2026-11-11-hsrb-calibrated-arm-v2-dev)",
                              notes=f"{PARENT} unchanged + arm_flex ({STUDY_FLEX}); calibrated: arm_lift, arm_roll, "
                                    "arm_flex; UNCALIBRATED: wrist_flex, wrist_roll; EXPERIMENTAL, not public")
